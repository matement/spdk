#include "spdk_internal/gpu_qpair.h"
#include <stdio.h>
#include <chrono>
#include <assert.h>

/* Max spins on the CQ phase bit before the GPU gives up (timeout). */
#define GPU_POLL_LIMIT 1000000
/* Byte offset between consecutive commands' buffers in a batch (one page each). */
#define prpstride 4096
#define write_window (1024 + 8 * 0x1000)
/* Fill one NVMe submission entry (64B) for a read. */
__device__ void build_read_cmd(struct spdk_nvme_cmd *c, uint16_t cid,
                               uint64_t prp1, uint64_t lba, uint16_t opc, uint32_t nsid, uint32_t nblock)
{
	
        memset(c, 0, sizeof(*c));          	/* start from all zeros, so no stale fields */
        c->cid = cid;                   	/* the command ID */        
        c->dptr.prp.prp1 = prp1;        	/* the buffer's bus address */
        c->cdw10 = (uint32_t)lba;		/* low 32 bits of the LBA */
        c->cdw11 = (uint32_t)(lba>>32); 	/* high 32 bits of the LBA */
        c->cdw12 = nblock-1;			/* number of blocks minus 1 */
	c->opc = opc;    			/* the opcode, 0x02 */
        c->nsid = nsid;                 	/* the namespace */
}

/*
 * GPU kernel (1 thread, launched <<<1, 1>>> by gpu_read_one_host): submit one command
 * at sq_tail and ring the SQ tail doorbell. Batches go through gpu_read_batch instead.
 * q is passed by value, so sq_tail is NOT advanced here; the host does it.
 */
__global__ void gpu_read_one(struct gpu_qpair q, uint16_t cid, uint64_t prp1, uint64_t lba,
				uint16_t opc, uint32_t nsid, uint32_t nblock)
{
	uint64_t slot = q.sq_tail;
	if(q.cq_dead_flag == 1){
		printf("the cq is dead. Cannot continue\n");
		return;
	}
	struct spdk_nvme_cmd local;

	build_read_cmd(&local, cid, prp1, lba, opc, nsid, nblock);
	q.cmd[slot] = local;

	slot = (slot+1)%q.size;
	__threadfence_system();
	*q.gpu_sq_tdbl = slot;
}

/*
 * GPU kernel (batchsize threads, single block): thread i submits command i at
 * sq_tail+i, with cid/prp1/lba offset by i. Only the last thread rings the
 * SQ tail doorbell, once for the whole batch.
 * q is passed by value, so sq_tail is NOT advanced here; the host does it.
 */
__global__ void gpu_read_batch(struct gpu_qpair q, qargs_t args, int batchsize)
{
	uint64_t slot = q.sq_tail + threadIdx.x;
	if(q.cq_dead_flag == 1){
		printf("the cq is dead. Cannot continue\n");
		return;
	}
	struct spdk_nvme_cmd local;
	
	uint32_t nblock = args.nblock;

	uint16_t cid = args.cid + threadIdx.x;
	uint64_t prp1 = args.prp1 + threadIdx.x*prpstride;
	uint64_t lba = args.lba + threadIdx.x*nblock;

	uint16_t opc = args.opc;
	uint32_t nsid = args.nsid;

	/* build in registers, then copy the whole entry into the SQ slot */
	build_read_cmd(&local, cid, prp1, lba, opc, nsid, nblock);
	q.cmd[slot%q.size] = local;

	__threadfence_system();		/* SQ entry must be visible to the device before the doorbell */
	__syncthreads();		/* every thread's entry is written before the doorbell below */
	
	if(threadIdx.x == batchsize-1){
		slot = (q.sq_tail + batchsize)%q.size;
		*q.gpu_sq_tdbl = slot;	/* ring SQ tail doorbell -> controller fetches the command */
	}		
}

/*
 * GPU kernel (1 thread, launched <<<1, 1>>> by gpu_read_one_host with n = 1):
 * wait for one completion.
 * Spins on the CQ entry at cq_head until its phase bit flips, checks cid and
 * status, then rings the CQ head doorbell. Errors go back via *perrorCode
 * (host-mapped memory). cq_head/phase are advanced by the host afterwards.
 * The cid check accepts [cid, cid+n); batches use gpu_complete_batch instead.
 */
__global__ void gpu_complete_one(struct gpu_qpair q, uint16_t cid, uint64_t n, int* perrorCode){
	uint16_t head = q.cq_head;
	uint8_t phase = q.phase;
	/* CQE dword 3: cid[15:0] phase[16] sc[24:17] sct[27:25]; one volatile load
	 * so phase, cid and status all come from the same read */
	volatile uint32_t *dw3 = (volatile uint32_t *)&q.cpl[head] + 3;
	uint32_t v = 0;
	int i = 0;
	
	while(i < GPU_POLL_LIMIT){
		v = *dw3;
		if(((v >> 16) & 1) == phase){
			break;
		}
		i++;
	}
	if(i == GPU_POLL_LIMIT){
		printf("GPU timeout\n");
		*perrorCode = timeoutError;
		return;
	}
	__threadfence_system();

	uint16_t got_cid = v & 0xFFFF;
	uint32_t sc = (v >> 17) & 0xFF;
	uint32_t sct = (v >> 25) & 0x7;

	/* uint16_t subtraction keeps the range check correct when cids wrap */
	if((uint16_t)(got_cid - cid) >= n){
		printf("cid %u outside batch [%u, %u) head %u phase %u\n", got_cid, cid, cid + n, head, phase);
		*perrorCode = cidError;
		return;
	}


	if(sc != 0 || sct != 0){
		printf("status error sc %u sct %u\n", sc, sct);
		*perrorCode = statusError;
	}

	head = (head + 1) % q.size;
	*(q.gpu_cq_hdbl) = head;
}

__global__ void gpu_complete_batch(struct gpu_qpair q, uint16_t cid, uint32_t n, int* perrorCode){
	uint16_t head = q.cq_head;
	uint8_t phase = q.phase;
	
	int pos = head + threadIdx.x;
	int slot = pos % q.size;
	if(pos>=q.size)
		phase ^= 1;
	
	/* CQE dword 3: cid[15:0] phase[16] sc[24:17] sct[27:25]; one volatile load
	 * so phase, cid and status all come from the same read */
	volatile uint32_t *dw3 = (volatile uint32_t *)&q.cpl[slot] + 3;
	uint32_t v = 0;
	int i = 0;
	
	while(i < GPU_POLL_LIMIT){
		v = *dw3;
		if(((v >> 16) & 1) == phase){
			break;
		}
		i++;
	}
	
	__threadfence_system();

	uint16_t got_cid = v & 0xFFFF;
	uint32_t sc = (v >> 17) & 0xFF;
	uint32_t sct = (v >> 25) & 0x7;

	/* uint16_t subtraction keeps the range check correct when cids wrap */

	if(sc != 0 || sct != 0){
		printf("status error sc %u sct %u\n", sc, sct);
		perrorCode[threadIdx.x] = statusError;
	}
	if((uint16_t)(got_cid - cid) >= n){
		printf("cid %u outside batch [%u, %u) head %u phase %u\n", got_cid, cid, cid + n, head, phase);
		perrorCode[threadIdx.x] = cidError;
	}
	if(i == GPU_POLL_LIMIT){
		printf("GPU timeout\n");
		perrorCode[threadIdx.x] = timeoutError;
	}

	__syncthreads();
	if(threadIdx.x == 0){
        	*(q.gpu_cq_hdbl) = (q.cq_head + n) % q.size;
	}
}

/*
 * Make the host SQ/CQ rings accessible from the GPU:
 * pin + map them (cudaHostRegisterMapped) and swap q->cmd / q->cpl
 * to the device pointers. Returns 0 on success, -1 on failure (with cleanup).
 */
int translate_to_gpu(struct gpu_qpair *q){
	struct spdk_nvme_cmd *cmd = q->cmd;              
        volatile struct spdk_nvme_cpl *cpl = q->cpl;

	struct spdk_nvme_cmd *dev_cmd = NULL;
	struct spdk_nvme_cpl *dev_cpl = NULL;
	cudaError_t err = cudaHostRegister(cmd, (q->size)*sizeof(struct spdk_nvme_cmd), cudaHostRegisterMapped);
	if(err != cudaSuccess) {
		fprintf(stderr, "gpu_qpair: cudaHostRegister(SQ) failed: %s\n", cudaGetErrorString(err));
		return -1;
	}
	err = cudaHostGetDevicePointer((void **)&dev_cmd, cmd, 0);
	if(err != cudaSuccess) {
		fprintf(stderr, "gpu_qpair: cudaHostGetDevicePointer(SQ) failed: %s\n", cudaGetErrorString(err));
		cudaHostUnregister((void *)cmd);
		return -1;
	}
	err = cudaHostRegister((void *)cpl, (q->size)*sizeof(struct spdk_nvme_cpl), cudaHostRegisterMapped);
	if(err != cudaSuccess){ 
		fprintf(stderr, "gpu_qpair: cudaHostRegister(CQ) failed: %s\n", cudaGetErrorString(err));
		cudaHostUnregister((void *)cmd);
		return -1;
	}
	err = cudaHostGetDevicePointer((void **)&dev_cpl, (void *)cpl, 0);
	if(err != cudaSuccess) {
		fprintf(stderr, "gpu_qpair: cudaHostGetDevicePointer(CQ) failed: %s\n", cudaGetErrorString(err));
		cudaHostUnregister((void *)cmd);
		cudaHostUnregister((void *)cpl);
		return -1;
	
	}
	
	q->cmd = dev_cmd;
	q->cpl = (volatile spdk_nvme_cpl *)dev_cpl;
	

	return 0;
}

/*
 * Host entry point: do one synchronous read through the GPU.
 *  1. validate args (opcode, block count, LBA range)
 *  2. launch submit kernel, then completion kernel, and time both
 *  3. read back the error code from the GPU and update host-side queue state
 * *elapsed = submit+complete time in microseconds.
 * On cid mismatch / timeout the queue is marked dead (cq_dead_flag) and unusable.
 */
extern "C" int gpu_read_one_host(struct gpu_qpair *q, uint64_t cid, uint64_t prp1, uint64_t lba, double *elapsed,
				uint16_t opc, uint32_t nsid, uint32_t nblock)
{
	/* ---- argument checks ---- */
	if(q->cq_dead_flag == 1){
		printf("the cq is dead. Cannot continue\n");
		return -1;
	}

	if(opc>0xff){
		printf("opc>0xff\n");
		return driverError;
	}
	if(opc != SPDK_NVME_OPC_READ){
		printf("opc not read\n");
		return driverError;
	}
	if(nblock<=0){
		printf("wrong count of blocks\n");
		return driverError;
	}
	if(lba>=q->ns){
		printf("out of bounds sector\n");
		return outOfRangeError;
	}
	if(nblock > q->ns-lba){
		printf("not enough boxes left\n");
		return outOfRangeError;
	}


	/* error code shared between GPU and host (pinned + mapped) */
	int *hostErrorCode;
	int *devErrorCode;
	cudaHostAlloc((void**)&hostErrorCode, sizeof(int), cudaHostAllocMapped);
	*hostErrorCode = 0;
	cudaHostGetDevicePointer((void**)&devErrorCode, (void*)hostErrorCode, 0);
	//get sample timings

	/* both kernels run on the default stream, so complete_one starts after read_one */
	const auto start = std::chrono::steady_clock::now();
	gpu_read_one<<<1, 1>>>(*q, cid, prp1, lba, opc, nsid, nblock);
	cudaError_t err = cudaGetLastError();
	gpu_complete_one<<<1, 1>>>(*q, cid, 1, devErrorCode);
	cudaDeviceSynchronize();
	const auto end = std::chrono::steady_clock::now();
	(*elapsed) = std::chrono::duration<double, std::micro>(end-start).count();

	/* ---- check launch / kernel errors ---- */
	cudaError_t err2 = cudaGetLastError();
	if(err != cudaSuccess){
		fprintf(stderr, "Launch failure of read_one %s\n", cudaGetErrorString(err));
		cudaFreeHost(hostErrorCode);
		return -1;
	}
	if(err2 != cudaSuccess){
		fprintf(stderr, "Launch failure of complete_one %s\n", cudaGetErrorString(err2));
		cudaFreeHost(hostErrorCode);
		return -1;
	}
	err = cudaDeviceSynchronize();
	if(err != cudaSuccess){
		fprintf(stderr, "Kernel failure %s\n", cudaGetErrorString(err));
		cudaFreeHost(hostErrorCode);
		return -1;
	}
	/* ---- handle result reported by gpu_complete_one ---- */
	int errorcode = *hostErrorCode;
	cudaFreeHost(hostErrorCode);
	if(errorcode == cidError){
		printf("Cid mismatch\n");
		q->cq_dead_flag = 1;
		return -1;
	}
	else if(errorcode == timeoutError){
		/* command was submitted (tail doorbell rung) but no CQE was consumed */
		q->sq_tail = (q->sq_tail+1)%q->size;
		q->cq_dead_flag = 1;
		return -1;
	}
	/* mirror what the kernels did: advance SQ tail and CQ head;
	 * flip expected phase each time the CQ wraps around */
	q->sq_tail = (q->sq_tail+1)%q->size;
	q->cq_head = (q->cq_head+1)%q->size;
	if(q->cq_head == 0){
		q->phase ^= 1;
	}
	/* status error: CQE was consumed normally, queue is still usable */
	if(errorcode == statusError){
		printf("Something failed at completion\n");
		return -1;
	}
	return 0;
}

/*
 * Host entry point: synchronous batch of batchsize reads through the GPU.
 * One gpu_read_batch launch submits all commands, then one gpu_complete_one
 * launch per CQE (host advances cq_head/phase between launches, since q is by value).
 * Status errors don't stop the loop; cid mismatch / timeout mark the queue dead.
 */
extern "C" int gpu_read_host(struct gpu_qpair *q, qargs_t *qargs, double *elapsed, uint32_t batchsize){

	/* ---- argument checks ---- */
	if(q->cq_dead_flag == 1){
		printf("the cq is dead. Cannot continue\n");
		return -1;
	}

	if(qargs->opc>0xff){
		printf("opc>0xff\n");
		return driverError;
	}
	if(qargs->opc != SPDK_NVME_OPC_READ && qargs->opc != SPDK_NVME_OPC_WRITE && qargs->opc != SPDK_NVME_OPC_FLUSH){
		printf("opc not read or write or flush\n");
		return driverError;
	}
	if(qargs->nblock<=0){
		printf("wrong count of blocks\n");
		return driverError;
	}
	if(qargs->lba>=q->ns){
		printf("out of bounds sector\n");
		return outOfRangeError;
	}
	uint64_t total = (uint64_t)batchsize*qargs->nblock;

	if(total > q->ns-(qargs->lba)){
		printf("not enough boxes left\n");
		return outOfRangeError;
	}
	if(batchsize<1 || batchsize >= q->size){
		printf("wrong batchsize\n");
		return outOfRangeError;
	}
	if(qargs->opc == SPDK_NVME_OPC_WRITE){
		if(qargs->lba < 1024 || qargs->lba + total > write_window){
			printf("write out of bounds\n");
			return writeOutOfBoundsError;
		}
	}
	if(qargs->opc == SPDK_NVME_OPC_FLUSH){
		if(qargs->lba != 0 || qargs->prp1 != 0 || qargs->nblock != 1 || batchsize != 1){
			printf("wrong values of arguments when doing flush\n");
			return flushArgError;
		}
	}

	int *devErrorArray;
	cudaHostAlloc((void**)&devErrorArray, batchsize*sizeof(int), cudaHostAllocMapped);
	memset(devErrorArray, 0, batchsize*sizeof(int));

	/* both kernels run on the default stream, so complete_one starts after read_one */
	const auto start = std::chrono::steady_clock::now();
	int errorcode;
	gpu_read_batch<<<1, batchsize>>>(*q, (*qargs), batchsize);
	cudaError_t err = cudaGetLastError();

	if(err != cudaSuccess){
			fprintf(stderr, "Launch failure of read_one %s\n", cudaGetErrorString(err));
			cudaFreeHost(devErrorArray);
			return -1;
	}
	q->sq_tail = (q->sq_tail+batchsize)%q->size;

	int statusErrorFlag = 0; 
	
	gpu_complete_batch<<<1, batchsize>>>(*q, qargs->cid, batchsize, devErrorArray);
	cudaError_t err2 = cudaGetLastError();

	if(err2 != cudaSuccess){
			fprintf(stderr, "Launch failure of complete_one %s\n", cudaGetErrorString(err2));
			cudaFreeHost(devErrorArray);
			q->cq_dead_flag = 1;
			return -1;
	}
	err = cudaDeviceSynchronize();
	if(err != cudaSuccess){
		fprintf(stderr, "Kernel failure %s\n", cudaGetErrorString(err));
		cudaFreeHost(devErrorArray);
		q->cq_dead_flag = 1;

		return -1;
	}
	const auto end = std::chrono::steady_clock::now();
	(*elapsed) = std::chrono::duration<double, std::micro>(end-start).count();

	int new_head = (q->cq_head+batchsize)%q->size;
	if(new_head < q->cq_head){
		q->phase ^= 1;
	}
	q->cq_head = new_head;

	for(int i = 0; i<batchsize; ++i){
		errorcode = devErrorArray[i];
	
		if(errorcode == cidError){
			printf("Cid mismatch\n");
			q->cq_dead_flag = 1;
			cudaFreeHost(devErrorArray);

			return -1;
		}
		if(errorcode == timeoutError){
			/* command was submitted (tail doorbell rung) but no CQE was consumed */
			q->cq_dead_flag = 1;
			cudaFreeHost(devErrorArray);

			return -1;
		}
		if(errorcode == statusError){
			statusErrorFlag = 1;
		}
	}
	
	
	if(statusErrorFlag == 1){
		cudaFreeHost(devErrorArray);
		return -1;
	}
	
	cudaFreeHost(devErrorArray);
	return 0;
}	

