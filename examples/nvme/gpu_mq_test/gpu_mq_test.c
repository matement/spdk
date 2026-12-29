/*   SPDX-License-Identifier: BSD-3-Clause
 *   Copyright (C) 2016 Intel Corporation.
 *   All rights reserved.
 */

#include "spdk/stdinc.h"

#include "spdk/env.h"
#include "spdk/nvme.h"
#include "spdk_internal/gpu_qpair.h"

#include <cuda_runtime_api.h>

typedef struct gpu_queue {
	struct spdk_nvme_qpair		*qpair;
	struct gpu_qpair		*q;
	struct spdk_nvme_cmd		*host_cmd;
	volatile struct spdk_nvme_cpl	*host_cpl;
	bool				registered;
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
run_test(struct spdk_nvme_ctrlr *ctrlr, struct spdk_nvme_ns *ns, struct gpu_queue *gq)
{
	struct gpu_qpair *queue_arr;
	uint32_t nqueues;
	uint32_t nsid = spdk_nvme_ns_get_id(ns);
	int batchsize = 8;
	uint64_t want = (uint64_t)batchsize*0x1000;
	uint64_t buffersize = want;
	gpu_queue_t gq1 = {}, gq2 = {};
	struct spdk_nvme_qpair *cpu_qp = NULL;
	qargs_t *arg_arr = NULL;


	int error = gpu_set_qpairs(ctrlr, &queue_arr, &nqueues, 2);
	if(error != success){
		printf("something went wrong\n");
		goto out;
	}

	gq1.q = &queue_arr[0];
	gq2.q = &queue_arr[1];
	setup_gpu_queue(ctrlr, ns, &gq1);
	setup_gpu_queue(ctrlr, ns, &gq2);

	cpu_qp = spdk_nvme_ctrlr_alloc_io_qpair(ctrlr, NULL, 0);
	if(cpu_qp == NULL){
		printf("Couldnt allocate cpu qpair\n");
		goto out;
	}

	void* buff1 = spdk_zmalloc(want, 0x1000, NULL, SPDK_ENV_NUMA_ID_ANY, SPDK_MALLOC_DMA);
	void* ref_buff1 = spdk_zmalloc(want, 0x1000, NULL, SPDK_ENV_NUMA_ID_ANY, SPDK_MALLOC_DMA);

	void* buff2 = spdk_zmalloc(want, 0x1000, NULL, SPDK_ENV_NUMA_ID_ANY, SPDK_MALLOC_DMA);
	if(buff1 == NULL || buff2 == NULL){
		goto out;
	}

	memset(buff1, 0xaa, want);
	memset(ref_buff1, 0xaa, want);

	uint64_t buf_phys1 = spdk_vtophys(buff1, &buffersize);
	buffersize = want;
	uint64_t buf_phys2 = spdk_vtophys(buff2, &buffersize);
	if(buf_phys1 == SPDK_VTOPHYS_ERROR || buf_phys2 == SPDK_VTOPHYS_ERROR){
		goto out;
	}

	double elapsed1, elapsed2;
	elapsed1 = 0;
	elapsed2 = 0;
	
	error = gpu_set_qargs(&arg_arr, nqueues);
	if(error != success){
		printf("couldnt allocate argument array\n");
		goto out;
	}

	arg_arr[0] = (qargs_t){101, buf_phys1, 0, gpu_read, nsid, 1}; 
	arg_arr[1] = (qargs_t){201, buf_phys2, 1024, gpu_write, nsid, 1};

	int error_read = gpu_io_host(gq1.q, &arg_arr[0], &elapsed1, batchsize);
	int error_write = gpu_io_host(gq2.q, &arg_arr[1], &elapsed2, batchsize);

	for(int i = 0; i<batchsize; i++){
		if(spdk_read_blocks(ns, cpu_qp, (char *)ref_buff1 + i*0x1000, i, 1)){
			printf("reference couldnt get data for read\n");
			goto out;
		}
	}

	if(error_read == success){
		if(memcmp(ref_buff1, buff1, want) != 0){
			printf("Read fail\n");
			goto out;
		}
		printf("read pass\n");
	}

	printf(error_write == success ? "write pass\n" : "write fail\n");

	out:
	cleanup_gpu_queue(&gq1);
	cleanup_gpu_queue(&gq2);
	spdk_nvme_ctrlr_free_io_qpair(cpu_qp);
	cudaFreeHost(queue_arr);
	cudaFreeHost(arg_arr);
	
	return;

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
	struct gpu_queue gq = {};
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

	if (setup_gpu_queue(ctrlr, ns, &gq) != 0) {
		goto exit;
	}

	run_test(ctrlr, ns, &gq);
	rc = 0;

exit:
	cleanup_gpu_queue(&gq);
	if (ctrlr != NULL) {
		spdk_nvme_detach(ctrlr);
	}
	spdk_env_fini();
	return rc;
}
