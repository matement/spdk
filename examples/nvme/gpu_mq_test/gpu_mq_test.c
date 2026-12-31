/*   SPDX-License-Identifier: BSD-3-Clause
 *   Copyright (C) 2016 Intel Corporation.
 *   All rights reserved.
 */

#include "spdk/stdinc.h"

#include "spdk/env.h"
#include "spdk/nvme.h"
#include "spdk_internal/gpu_qpair.h"

#include <cuda_runtime_api.h>

/* GPU queues to use at most; one more I/O queue is kept for the CPU */
#define MAX_GPU_QUEUES 15
#define CPU_QUEUES 1

/* rounds left out of the timing statistics */
#define WARMUP_ROUNDS 10

typedef struct gpu_queue {
	struct spdk_nvme_qpair		*qpair;
	struct gpu_qpair		*q;
	struct spdk_nvme_cmd		*host_cmd;
	volatile struct spdk_nvme_cpl	*host_cpl;
	bool				registered;
	void				*buf;		/* data buffer, one page per command */
	uint64_t			buf_phys;
	uint64_t			lba;		/* first LBA of this queue's batch */
	bool				is_write;
}gpu_queue_t;

static bool
probe_cb(void *cb_ctx, const struct spdk_nvme_transport_id *trid,
	 struct spdk_nvme_ctrlr_opts *opts)
{
	struct spdk_nvme_ctrlr **ctrlr = cb_ctx;

	return *ctrlr == NULL;
}

static void
attach_cb(void *cb_ctx, const struct spdk_nvme_transport_id *trid,
	  struct spdk_nvme_ctrlr *ctrlr, const struct spdk_nvme_ctrlr_opts *opts)
{
	struct spdk_nvme_ctrlr **out = cb_ctx;

	*out = ctrlr;
	printf("Attached to %s\n", trid->traddr);
}

static struct spdk_nvme_ns *
select_namespace(struct spdk_nvme_ctrlr *ctrlr)
{
	struct spdk_nvme_ns *ns;
	uint32_t nsid;

	nsid = spdk_nvme_ctrlr_get_first_active_ns(ctrlr);
	if (nsid == 0) {
		return NULL;
	}

	ns = spdk_nvme_ctrlr_get_ns(ctrlr, nsid);
	if (ns == NULL) {
		return NULL;
	}

	printf("Namespace ID: %" PRIu32 ", sector size: %" PRIu32 ", sector count: %" PRIu64 "\n",
	       spdk_nvme_ns_get_id(ns), spdk_nvme_ns_get_sector_size(ns),
	       spdk_nvme_ns_get_num_sectors(ns));

	return ns;
}

static int
comp(const void *a, const void *b)
{
	double x = *(const double *)a;
	double y = *(const double *)b;

	if (x < y) {
		return -1;
	}
	if (x > y) {
		return 1;
	}
	return 0;
}

static void
cmp_read_complete(void *arg, const struct spdk_nvme_cpl *completion)
{
	int *state = arg;
	*state = spdk_nvme_cpl_is_error(completion) ? 2 : 1;
}

static int
spdk_read_blocks(struct spdk_nvme_ns *ns, struct spdk_nvme_qpair *qpair, void *buf, uint64_t lba, uint32_t nblocks)
{
	int state = 0;
	int rc = spdk_nvme_ns_cmd_read(ns, qpair, buf, lba, nblocks, cmp_read_complete, &state, 0);
	if (rc != 0) {
		return rc;
	}
	while (state == 0) {
		spdk_nvme_qpair_process_completions(qpair, 0);
	}
	return state == 1 ? 0 : -1;
}

static int
spdk_write_blocks(struct spdk_nvme_ns *ns, struct spdk_nvme_qpair *qpair, void *buf, uint64_t lba, uint32_t nblocks)
{
	int state = 0;
	int rc = spdk_nvme_ns_cmd_write(ns, qpair, buf, lba, nblocks, cmp_read_complete, &state, 0);
	if (rc != 0) {
		return rc;
	}
	while (state == 0) {
		spdk_nvme_qpair_process_completions(qpair, 0);
	}
	return state == 1 ? 0 : -1;
}

/*
 * Unique number of one block. gen is 0 for the read area and round + 1 for GPU writes,
 * so no two blocks share a number and a block left over from another round is noticed.
 */
static uint64_t
block_stamp(uint32_t gen, uint32_t q, uint32_t j)
{
	return ((uint64_t)gen << 32) | (q << 16) | j;
}

/* fill len bytes with the number */
static void
fill_stamp(void *buf, uint64_t stamp, size_t len)
{
	uint64_t *p = buf;

	for (size_t i = 0; i < len / sizeof(*p); i++) {
		p[i] = stamp;
	}
}

static bool
check_stamp(const void *buf, uint64_t stamp, size_t len)
{
	const uint64_t *p = buf;

	for (size_t i = 0; i < len / sizeof(*p); i++) {
		if (p[i] != stamp) {
			return false;
		}
	}
	return true;
}

static int
setup_gpu_queue(struct spdk_nvme_ctrlr *ctrlr, struct spdk_nvme_ns *ns, struct gpu_queue *gq)
{
	int rc;

	gq->qpair = spdk_nvme_ctrlr_alloc_io_qpair(ctrlr, NULL, 0);
	if (gq->qpair == NULL) {
		fprintf(stderr, "spdk_nvme_ctrlr_alloc_io_qpair() failed\n");
		return -1;
	}

	rc = gpu_qpair_fill(gq->qpair, gq->q);
	if (rc != 0) {
		fprintf(stderr, "gpu_qpair_fill() failed: %d\n", rc);
		return rc;
	}

	gq->q->ns = spdk_nvme_ns_get_num_sectors(ns);
	gq->host_cmd = gq->q->cmd;
	gq->host_cpl = gq->q->cpl;

	rc = translate_to_gpu(gq->q);
	if (rc != 0) {
		fprintf(stderr, "translate_to_gpu() failed: %d\n", rc);
		return rc;
	}
	gq->registered = true;

	return 0;
}

static void
unregister_host_memory(void *ptr, const char *name)
{
	cudaError_t err;

	err = cudaHostUnregister(ptr);
	if (err != cudaSuccess) {
		fprintf(stderr, "cudaHostUnregister(%s) failed: %s\n", name, cudaGetErrorString(err));
	}
}

	static void
	cleanup_gpu_queue(struct gpu_queue *gq)
	{
		if (gq->registered) {
			unregister_host_memory(gq->host_cmd, "SQ");
			unregister_host_memory((void *)gq->host_cpl, "CQ");
			memset((void *)gq->host_cpl, 0, gq->q->size * sizeof(*gq->host_cpl));
			gq->registered = false;
		}

		if (gq->qpair != NULL) {
			spdk_nvme_ctrlr_free_io_qpair(gq->qpair);
			gq->qpair = NULL;
		}
	}

static void
run_test(struct spdk_nvme_ctrlr *ctrlr, struct spdk_nvme_ns *ns)
{
	struct gpu_qpair *queue_arr = NULL;
	uint32_t nqueues;
	uint32_t nsid = spdk_nvme_ns_get_id(ns);
	uint32_t batchsize = 255;
	uint64_t want = (uint64_t)batchsize*0x1000;
	gpu_queue_t gq[MAX_GPU_QUEUES] = {};
	struct spdk_nvme_qpair *cpu_qp = NULL;
	qargs_t *arg_arr = NULL;
	uint64_t write_lba = 20000;
	uint32_t ss = spdk_nvme_ns_get_sector_size(ns);
	char *ref_buff = NULL, *readback = NULL;
	int nrounds = 1000;
	double elapsed = 0.0;
	double *elapsed_arr = NULL;

	int error = gpu_set_qpairs(ctrlr, &queue_arr, &nqueues, CPU_QUEUES);
	if(error != success){
		printf("something went wrong\n");
		goto out;
	}

	/* the controller may offer fewer queues than we want */
	nqueues = spdk_min(nqueues, MAX_GPU_QUEUES);
	printf("Using %" PRIu32 " GPU queues and %d CPU queue\n", nqueues, CPU_QUEUES);

	/* even queues read, odd queues write; every queue has its own buffer and LBA range */
	for(uint32_t q = 0; q < nqueues; q++){
		uint64_t buffersize = want;

		gq[q].q = &queue_arr[q];
		if(setup_gpu_queue(ctrlr, ns, &gq[q]) != 0){
			printf("Couldnt set up gpu queue %" PRIu32 "\n", q);
			goto out;
		}

		gq[q].is_write = true;
		gq[q].lba = (gq[q].is_write ? write_lba : 0) + (uint64_t)q*batchsize;

		gq[q].buf = spdk_zmalloc(want, 0x1000, NULL, SPDK_ENV_NUMA_ID_ANY, SPDK_MALLOC_DMA);
		if(gq[q].buf == NULL){
			printf("Couldnt allocate buffer of queue %" PRIu32 "\n", q);
			goto out;
		}
		gq[q].buf_phys = spdk_vtophys(gq[q].buf, &buffersize);
		if(gq[q].buf_phys == SPDK_VTOPHYS_ERROR || buffersize < want){
			printf("Buffer of queue %" PRIu32 " is not physically contiguous\n", q);
			goto out;
		}
	}

	cpu_qp = spdk_nvme_ctrlr_alloc_io_qpair(ctrlr, NULL, 0);
	if(cpu_qp == NULL){
		printf("Couldnt allocate cpu qpair\n");
		goto out;
	}

	ref_buff = spdk_zmalloc(nqueues*want, 0x1000, NULL, SPDK_ENV_NUMA_ID_ANY, SPDK_MALLOC_DMA);
	readback = spdk_zmalloc(want, 0x1000, NULL, SPDK_ENV_NUMA_ID_ANY, SPDK_MALLOC_DMA);
	if(ref_buff == NULL || readback == NULL){
		printf("Couldnt allocate buffers\n");
		goto out;
	}

	/* same fill as the read buffers, so the bytes past each sector also match in the memcmp */
	memset(ref_buff, 0xaa, nqueues*want);

	error = gpu_set_qargs(&arg_arr, nqueues);
	if(error != success){
		printf("couldnt allocate argument array\n");
		goto out;
	}

	/*
	 * Give every block of the read area its own number through the CPU, then read the
	 * reference once. The GPU never writes these LBAs.
	 */
	for(uint32_t q = 0; q < nqueues; q++){
		if(gq[q].is_write){
			continue;
		}
		for(uint32_t j = 0; j < batchsize; j++){
			fill_stamp(readback, block_stamp(0, q, j), ss);
			if(spdk_write_blocks(ns, cpu_qp, readback, gq[q].lba + j, 1)){
				printf("couldnt write the pattern to LBA %" PRIu64 "\n", gq[q].lba + j);
				goto out;
			}
		}
	}
	for(uint32_t q = 0; q < nqueues; q++){
		if(gq[q].is_write){
			continue;
		}
		for(uint32_t j = 0; j < batchsize; j++){
			if(spdk_read_blocks(ns, cpu_qp, ref_buff + q*want + j*0x1000, gq[q].lba + j, 1)){
				printf("reference couldnt get data for read\n");
				goto out;
			}
			if(!check_stamp(ref_buff + q*want + j*0x1000, block_stamp(0, q, j), ss)){
				printf("reference of LBA %" PRIu64 " doesnt hold its number\n", gq[q].lba + j);
				goto out;
			}
		}
	}

	elapsed_arr = calloc(nrounds, sizeof(double));
	if(elapsed_arr == NULL){
		printf("Couldnt allocate elapsed array\n");
		goto out;
	}

	/* repeat so the SQ/CQ rings wrap around and the phase bit flips */
	for(int round = 0; round < nrounds; round++){
		for(uint32_t q = 0; q < nqueues; q++){
			/* every written block gets its own number, new in every round */
			if(gq[q].is_write){
				for(uint32_t j = 0; j < batchsize; j++){
					fill_stamp((char *)gq[q].buf + j*0x1000, block_stamp(round + 1, q, j), 0x1000);
				}
			} else {
				memset(gq[q].buf, 0xaa, want);
			}

			arg_arr[q] = (qargs_t){1 + round*batchsize, gq[q].buf_phys, gq[q].lba,
					       gq[q].is_write ? gpu_write : gpu_read, nsid, 1};
		}

		error = gpu_io_host1(queue_arr, arg_arr, &elapsed, batchsize, nqueues);
		if(error != success){
			printf("round %d: gpu_io_host1 failed: %d\n", round, error);
			goto out;
		}

		for(uint32_t q = 0; q < nqueues; q++){
			if(!gq[q].is_write){
				if(memcmp(ref_buff + q*want, gq[q].buf, want) != 0){
					printf("round %d: queue %" PRIu32 ": read fail\n", round, q);
					goto out;
				}
				continue;
			}

			/*
			 * Read the written blocks back with the CPU. Compare with the number and not
			 * with the DMA buffer, which the drive could have changed.
			 */
			for(uint32_t j = 0; j < batchsize; j++){
				char *r = readback + j*0x1000;
				uint64_t lba = gq[q].lba + j;

				if(spdk_read_blocks(ns, cpu_qp, r, lba, 1)){
					printf("round %d: queue %" PRIu32 ": read back of LBA %" PRIu64 " failed\n",
					       round, q, lba);
					goto out;
				}
				if(!check_stamp(r, block_stamp(round + 1, q, j), ss)){
					printf("round %d: queue %" PRIu32 ": write fail at LBA %" PRIu64 "\n",
					       round, q, lba);
					goto out;
				}
			}
		}
		elapsed_arr[round] = elapsed;
		//arg_arr[0] = (qargs_t){10000, 0, 0, gpu_flush, nsid, 1};
		//gpu_io_host(&queue_arr[0], &arg_arr[0], &elapsed, 1);
		elapsed = 0.0;
	}
	printf("all %d rounds pass on %" PRIu32 " GPU queues\n", nrounds, nqueues);

	/* ignore the warm up rounds */
	double *s = elapsed_arr + WARMUP_ROUNDS;
	int cnt = nrounds - WARMUP_ROUNDS;
	qsort(s, cnt, sizeof(double), comp);
	double median = (s[cnt/2-1] + s[cnt/2])/2;
	double p99 = s[(cnt*99)/100];
	double min = s[0];

	printf("batch cnt = %d, fastest = %.2lf microsec, median = %.2lf microsec, 99th%% = %.2lf microsec, median/IO = %.2lf microsec\n",
	       cnt, min, median, p99, median / (batchsize*nqueues));

	
	
	out:
	for(uint32_t q = 0; q < MAX_GPU_QUEUES; q++){
		cleanup_gpu_queue(&gq[q]);
		spdk_free(gq[q].buf);
	}
	spdk_nvme_ctrlr_free_io_qpair(cpu_qp);
	cudaFreeHost(queue_arr);
	cudaFreeHost(arg_arr);
	spdk_free(ref_buff);
	spdk_free(readback);
	free(elapsed_arr);
}

static void
usage(const char *program_name)
{
	fprintf(stderr, "Usage: %s <PCIe address>\n", program_name);
	fprintf(stderr, "Example: %s 0000:01:00.0\n", program_name);
}

int
main(int argc, char **argv)
{
	struct spdk_env_opts opts;
	struct spdk_nvme_transport_id trid = {};
	struct spdk_pci_addr pci_addr;
	struct spdk_nvme_ctrlr *ctrlr = NULL;
	struct spdk_nvme_ns *ns;
	int rc = 1;

	if (argc != 2 || spdk_pci_addr_parse(&pci_addr, argv[1]) != 0) {
		usage(argv[0]);
		return 1;
	}

	spdk_nvme_trid_populate_transport(&trid, SPDK_NVME_TRANSPORT_PCIE);
	spdk_pci_addr_fmt(trid.traddr, sizeof(trid.traddr), &pci_addr);

	opts.opts_size = sizeof(opts);
	spdk_env_opts_init(&opts);
	opts.name = "gpu_mq_test";
	if (spdk_env_init(&opts) < 0) {
		fprintf(stderr, "Unable to initialize SPDK env\n");
		return 1;
	}

	if (spdk_nvme_probe(&trid, &ctrlr, probe_cb, attach_cb, NULL) != 0) {
		fprintf(stderr, "spdk_nvme_probe() failed\n");
		goto exit;
	}

	if (ctrlr == NULL) {
		fprintf(stderr, "No NVMe controller found at %s\n", trid.traddr);
		goto exit;
	}

	ns = select_namespace(ctrlr);
	if (ns == NULL) {
		fprintf(stderr, "No active namespace found\n");
		goto exit;
	}

	run_test(ctrlr, ns);
	rc = 0;

exit:
	if (ctrlr != NULL) {
		spdk_nvme_detach(ctrlr);
	}
	spdk_env_fini();
	return rc;
}
