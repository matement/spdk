#include "spdk_internal/gpu_qpair.h"
#include <stdio.h>
#include <chrono>
#include <assert.h>

/* Max spins on the CQ phase bit before the GPU gives up (timeout). */
#define GPU_POLL_LIMIT 1000000
/* Byte offset between consecutive commands' buffers in a batch (one page each). */
#define prpstride 4096
/* CUDA's limit on threads per block, so also on commands per batch */
#define MAX_BLOCK_THREADS 1024
#define write_window (1024 + 8 * 0x1000)
/* Fill one NVMe submission entry (64B): read, write or flush. */
__device__ void build_cmd(struct spdk_nvme_cmd *c, uint16_t cid,
                               uint64_t prp1, uint64_t lba, uint16_t opc, uint32_t nsid, uint32_t nblock)
{
	
        memset(c, 0, sizeof(*c));          	/* start from all zeros, so no stale fields */
        c->cid = cid;                   	/* the command ID */        
        c->dptr.prp.prp1 = prp1;        	/* the buffer's bus address */
        c->cdw10 = (uint32_t)lba;		/* low 32 bits of the LBA */
        c->cdw11 = (uint32_t)(lba>>32); 	/* high 32 bits of the LBA */
        c->cdw12 = nblock-1;			/* number of blocks minus 1 */
	c->opc = opc;    			/* the opcode (read, write or flush) */
        c->nsid = nsid;                 	/* the namespace */
}

/*
 * GPU kernel (batchsize threads, single block): thread i submits command i at
 * sq_tail+i, with cid/prp1/lba offset by i. Only the last thread rings the
 * SQ tail doorbell, once for the whole batch.
 * q is passed by value, so sq_tail is NOT advanced here; the host does it.
 */
__global__ void gpu_submit_batch(struct gpu_qpair q, qargs_t args, int batchsize)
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
	build_cmd(&local, cid, prp1, lba, opc, nsid, nblock);
	q.cmd[slot%q.size] = local;

	__threadfence_system();		/* SQ entry must be visible to the device before the doorbell */
	__syncthreads();		/* every thread's entry is written before the doorbell below */
	
	if(threadIdx.x == batchsize-1){
		slot = (q.sq_tail + batchsize)%q.size;
		*q.gpu_sq_tdbl = slot;	/* ring SQ tail doorbell -> controller fetches the command */
	}		
}


/*
 * GPU kernel (n threads, single block): thread i waits for the completion at
 * cq_head+i (phase flips past the end of the ring), then checks its status and
 * that its cid is in [cid, cid+n). Errors go to perrorCode[i] (host-mapped memory).
 * Thread 0 rings the CQ head doorbell once for the whole batch, but not after a
 * cid error or timeout: those CQEs may not have been posted yet.
 * q is passed by value, so cq_head/phase are NOT advanced here; the host does it.
 */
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

	int bad = (uint16_t)(got_cid - cid) >= n || i == GPU_POLL_LIMIT;
	bad = __syncthreads_or(bad);
	if(threadIdx.x == 0 && !bad){
		*(q.gpu_cq_hdbl) = (q.cq_head + n) % q.size;
	}
}

/*
__device__ uint64_t gpu_now(){
	uint64_t t;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	return t;
}
*/

/*
 * GPU kernel (batchsize threads, single block): thread i submits command i at
 * sq_tail+i, with cid/prp1/lba offset by i. Only the last thread rings the
 * SQ tail doorbell, once for the whole batch.
 * q is passed by value, so sq_tail is NOT advanced here; the host does it.
 */
__global__ void gpu_submit_batch_concurrent(struct gpu_qpair *queue_arr, qargs_t *qargs_arr, int batchsize){
	struct gpu_qpair q = queue_arr[blockIdx.x];
	qargs_t args = qargs_arr[blockIdx.x];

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
	build_cmd(&local, cid, prp1, lba, opc, nsid, nblock);
	q.cmd[slot%q.size] = local;

	__threadfence_system();		/* SQ entry must be visible to the device before the doorbell */
	__syncthreads();		/* every thread's entry is written before the doorbell below */
	
	if(threadIdx.x == batchsize-1){
		slot = (q.sq_tail + batchsize)%q.size;
		*q.gpu_sq_tdbl = slot;	/* ring SQ tail doorbell -> controller fetches the command */
	}		
}



/*
 * GPU kernel (n threads, single block): thread i waits for the completion at
 * cq_head+i (phase flips past the end of the ring), then checks its status and
 * that its cid is in [cid, cid+n) and was not already returned by another thread's CQE
 * (n CQEs in range without duplicates = every command completed exactly once).
 * Errors go to perrorCode[i] (host-mapped memory).
 * Thread 0 rings the CQ head doorbell once for the whole batch, but not after a
 * cid error or timeout: those CQEs may not have been posted yet.
 * q is passed by value, so cq_head/phase are NOT advanced here; the host does it.
 */
__global__ void gpu_complete_batch_concurrent(struct gpu_qpair *queue_arr, qargs_t *qargs_arr, uint32_t n, int* perrorCode){
	struct gpu_qpair q = queue_arr[blockIdx.x];
	qargs_t args = qargs_arr[blockIdx.x];
	
	uint16_t cid = args.cid;
	uint16_t head = q.cq_head;
	uint8_t phase = q.phase;
	
	int pos = head + threadIdx.x;
	int slot = pos % q.size;
	int globalIdx = threadIdx.x + blockIdx.x*blockDim.x;
	if(pos>=q.size)
		phase ^= 1;
	
	__shared__ uint32_t seen[MAX_BLOCK_THREADS / 32];	/* one bit per cid of the batch */
	if(threadIdx.x < MAX_BLOCK_THREADS / 32)
		seen[threadIdx.x] = 0;
	__syncthreads();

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
		perrorCode[globalIdx] = statusError;
	}
	if((uint16_t)(got_cid - cid) >= n){
		printf("cid %u outside batch [%u, %u) head %u phase %u\n", got_cid, cid, cid + n, head, phase);
		perrorCode[globalIdx] = cidError;
	}
	int dup = 0;
	if((uint16_t)(got_cid - cid) < n && i < GPU_POLL_LIMIT){
		uint32_t idx = (uint16_t)(got_cid - cid);
		uint32_t bit = 1u << (idx % 32);
		if(atomicOr(&seen[idx / 32], bit) & bit){
			printf("cid %u completed twice, queue %u slot %d\n", got_cid, blockIdx.x, slot);
			perrorCode[globalIdx] = cidError;
			dup = 1;
		}
	}
	if(i == GPU_POLL_LIMIT){
		printf("GPU timeout\n");
		perrorCode[globalIdx] = timeoutError;
	}

	int bad = (uint16_t)(got_cid - cid) >= n || i == GPU_POLL_LIMIT || dup;
	bad = __syncthreads_or(bad);
	if(threadIdx.x == 0 && !bad){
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
 * Host entry point: synchronous batch of batchsize reads or writes (or one flush)
 * through the GPU. One gpu_submit_batch launch submits all commands, then one
 * gpu_complete_batch launch waits for all CQEs; the host then advances cq_head/phase.
 * *elapsed = submit+complete time in microseconds.
 * Status errors return -1 but the queue stays usable; cid mismatch / timeout mark it dead.
 */
extern "C" int gpu_io_host(struct gpu_qpair *q, qargs_t *qargs, double *elapsed, uint32_t batchsize){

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

	/* both kernels run on the default stream, so gpu_complete_batch starts after gpu_submit_batch */
	const auto start = std::chrono::steady_clock::now();
	int errorcode;
	gpu_submit_batch<<<1, batchsize>>>(*q, (*qargs), batchsize);
	cudaError_t err = cudaGetLastError();

	if(err != cudaSuccess){
			fprintf(stderr, "Launch failure of gpu_submit_batch %s\n", cudaGetErrorString(err));
			cudaFreeHost(devErrorArray);
			return -1;
	}
	q->sq_tail = (q->sq_tail+batchsize)%q->size;

	int statusErrorFlag = 0; 
	
	gpu_complete_batch<<<1, batchsize>>>(*q, qargs->cid, batchsize, devErrorArray);
	cudaError_t err2 = cudaGetLastError();

	if(err2 != cudaSuccess){
			fprintf(stderr, "Launch failure of gpu_complete_batch %s\n", cudaGetErrorString(err2));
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

extern "C" int gpu_io_host1(struct gpu_qpair *queue_arr, qargs_t *qargs_arr, double *elapsed, 
	uint32_t batchsize, uint32_t blockcount)
{

	/* ---- argument checks ---- */
	for(int i = 0; i<blockcount; ++i){
		struct gpu_qpair *q = &queue_arr[i];
		qargs_t *qargs = &qargs_arr[i];

		if(q->cq_dead_flag == 1){
			printf("the cq is dead. Cannot continue\n", i);
			return -1;
		}

		if(qargs->opc>0xff){
			printf("[%d]: opc>0xff\n", i);
			return driverError;
		}
		if(qargs->opc != SPDK_NVME_OPC_READ && qargs->opc != SPDK_NVME_OPC_WRITE && qargs->opc != SPDK_NVME_OPC_FLUSH){
			printf("[%d]: opc not read or write or flush\n", i);
			return driverError;
		}
		if(qargs->nblock<=0){
			printf("[%d]: wrong count of blocks\n", i);
			return driverError;
		}
		if(qargs->lba>=q->ns){
			printf("[%d]: out of bounds sector\n", i);
			return outOfRangeError;
		}
		uint64_t total = (uint64_t)batchsize*qargs->nblock;

		if(total > q->ns-(qargs->lba)){
			printf("[%d]: not enough boxes left\n", i);
			return outOfRangeError;
		}
		if(batchsize<1 || batchsize >= q->size){
			printf("[%d]: wrong batchsize\n", i);
			return outOfRangeError;
		}
		if(qargs->opc == SPDK_NVME_OPC_WRITE){
			if(qargs->lba < 1024 || qargs->lba + total > write_window){
				printf("[%d]: write out of bounds\n", i);
				return writeOutOfBoundsError;
			}
		}
		if(qargs->opc == SPDK_NVME_OPC_FLUSH){
			if(qargs->lba != 0 || qargs->prp1 != 0 || qargs->nblock != 1 || batchsize != 1){
				printf("[%d]: wrong values of arguments when doing flush\n", i);
				return flushArgError;
			}
		}
	}

	int *devErrorArray;
	cudaHostAlloc((void**)&devErrorArray, blockcount*batchsize*sizeof(int), cudaHostAllocMapped);
	memset(devErrorArray, 0, blockcount*batchsize*sizeof(int));

	/* both kernels run on the default stream, so gpu_complete_batch starts after gpu_submit_batch */
	const auto start = std::chrono::steady_clock::now();
	int errorcode;
	gpu_submit_batch_concurrent<<<blockcount, batchsize>>>(queue_arr, qargs_arr, batchsize);
	cudaError_t err = cudaGetLastError();

	gpu_complete_batch_concurrent<<<blockcount, batchsize>>>(queue_arr, qargs_arr, batchsize, devErrorArray);
	cudaError_t err2 = cudaGetLastError();

	cudaError_t err3 = cudaDeviceSynchronize();

	if(err != cudaSuccess){
			fprintf(stderr, "Launch failure of gpu_submit_batch %s\n", cudaGetErrorString(err));
			cudaFreeHost(devErrorArray);
			return -1;
	}
	for(int i = 0; i<blockcount; ++i){
		queue_arr[i].sq_tail = (queue_arr[i].sq_tail+batchsize)%queue_arr[i].size;
	}
	int statusErrorFlag = 0; 


	if(err2 != cudaSuccess){
			fprintf(stderr, "Launch failure of gpu_complete_batch %s\n", cudaGetErrorString(err2));
			cudaFreeHost(devErrorArray);
			for(int i = 0; i<blockcount; ++i){
				queue_arr[i].cq_dead_flag = 1;
			}
			return -1;
	}

	if(err3 != cudaSuccess){
		fprintf(stderr, "Kernel failure %s\n", cudaGetErrorString(err));
		cudaFreeHost(devErrorArray);
		for(int i = 0; i<blockcount; ++i){
				queue_arr[i].cq_dead_flag = 1;
		}
		return -1;
	}
	const auto end = std::chrono::steady_clock::now();
	(*elapsed) = std::chrono::duration<double, std::micro>(end-start).count();

	for(int i = 0; i<blockcount; i++){
		struct gpu_qpair *q = &queue_arr[i];
		int new_head = (q->cq_head+batchsize)%q->size;
		if(new_head < q->cq_head){
			q->phase ^= 1;
		}
		q->cq_head = new_head;

		for(int j = 0; j<batchsize; ++j){
			errorcode = devErrorArray[i * batchsize + j];
		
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
	}
	
	if(statusErrorFlag == 1){
		cudaFreeHost(devErrorArray);
		return -1;
	}
	
	cudaFreeHost(devErrorArray);
	return 0;
	
}


extern "C" int gpu_set_qpairs(struct spdk_nvme_ctrlr *ctrlr, struct gpu_qpair **queue_arr, uint32_t *queue_count, const uint32_t reserved){
	const struct spdk_nvme_ctrlr_opts * options = spdk_nvme_ctrlr_get_opts(ctrlr);	
	uint32_t nqueues = options->num_io_queues;
	assert(nqueues>0 && nqueues>reserved);
	uint32_t qsize = nqueues - reserved;

	struct gpu_qpair *host_queue_arr;
	struct gpu_qpair *dev_queue_arr;

	cudaError_t err = cudaHostAlloc((void **)&host_queue_arr, qsize*sizeof(struct gpu_qpair), cudaHostAllocMapped);
	if(err != cudaSuccess){
		printf("Coulndt allocate queue array\n");
		return driverError;
	}

	memset(host_queue_arr, 0, qsize*sizeof(struct gpu_qpair));

	err = cudaHostGetDevicePointer((void **)&dev_queue_arr, host_queue_arr, 0);
	if(err != cudaSuccess){
		printf("Coulndt pin queue array\n");
		cudaFreeHost(host_queue_arr);
		return driverError;
	}

	*(queue_arr) = host_queue_arr;
	*(queue_count) = qsize;

	return success;
}


extern "C" int gpu_set_qargs(qargs_t **qargs, uint32_t argcount){
	qargs_t *host_qargs_arr;
	qargs_t *dev_qargs_arr;

	cudaError_t err = cudaHostAlloc((void **)&host_qargs_arr, argcount*sizeof(qargs_t), cudaHostAllocMapped);
	if(err != cudaSuccess){
		printf("Couldnt allocate qargs array\n");
		return driverError;
	}

	err = cudaHostGetDevicePointer((void **)&dev_qargs_arr, host_qargs_arr, 0);
	if(err != cudaSuccess){
		printf("Coulndt pin qargs array\n");
		cudaFreeHost(host_qargs_arr);
		return driverError;
	}

	*(qargs) = host_qargs_arr;
	return success;
}