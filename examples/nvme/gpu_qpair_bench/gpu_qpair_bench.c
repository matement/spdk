/*   SPDX-License-Identifier: BSD-3-Clause
 *   Copyright (C) 2016 Intel Corporation.
 *   All rights reserved.
 */

#include "spdk/config.h"
#include "spdk/stdinc.h"

#include "spdk/nvme.h"
#include "spdk_internal/nvme_util.h"
#include "spdk/vmd.h"
#include "spdk/env.h"
#include "spdk/string.h"
#include "spdk/log.h"
#include "spdk_internal/gpu_qpair.h"

#define MAX_BATCH 255
#define SLOT_STRIDE 4096
#define WRITE_LBA 1024	/* first LBA gpu_io_host allows writes to */

struct ctrlr_entry {
	struct spdk_nvme_ctrlr		*ctrlr;
	TAILQ_ENTRY(ctrlr_entry)	link;
	char				name[1024];
};

struct ns_entry {
	struct spdk_nvme_ctrlr	*ctrlr;
	struct spdk_nvme_ns	*ns;
	TAILQ_ENTRY(ns_entry)	link;
	struct spdk_nvme_qpair	*qpair;
};

static TAILQ_HEAD(, ctrlr_entry) g_controllers = TAILQ_HEAD_INITIALIZER(g_controllers);
static TAILQ_HEAD(, ns_entry) g_namespaces = TAILQ_HEAD_INITIALIZER(g_namespaces);
static struct spdk_nvme_transport_id g_trid = {};

static bool g_vmd = false;

int comp(const void *a, const void *b);

static void
register_ns(struct spdk_nvme_ctrlr *ctrlr, struct spdk_nvme_ns *ns)
{
	struct ns_entry *entry;

	if (!spdk_nvme_ns_is_active(ns)) {
		return;
	}

	entry = malloc(sizeof(struct ns_entry));
	if (entry == NULL) {
		perror("ns_entry malloc");
		exit(1);
	}

	entry->ctrlr = ctrlr;
	entry->ns = ns;
	TAILQ_INSERT_TAIL(&g_namespaces, entry, link);

	printf("  Namespace ID: %d size: %juGB\n", spdk_nvme_ns_get_id(ns),
	       spdk_nvme_ns_get_size(ns) / 1000000000);
}

int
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
spdk_read_blocks(struct ns_entry *ns_entry, void *buf, uint64_t lba, uint32_t nblocks)
{
	int state = 0;
	int rc = spdk_nvme_ns_cmd_read(ns_entry->ns, ns_entry->qpair, buf, lba, nblocks,
				       cmp_read_complete, &state, 0);
	if (rc != 0) {
		return rc;
	}
	while (state == 0) {
		spdk_nvme_qpair_process_completions(ns_entry->qpair, 0);
	}
	return state == 1 ? 0 : -1;
}

static int
spdk_write_blocks(struct ns_entry *ns_entry, void *buf, uint64_t lba, uint32_t nblocks)
{
	int state = 0;
	int rc = spdk_nvme_ns_cmd_write(ns_entry->ns, ns_entry->qpair, buf, lba, nblocks,
					cmp_read_complete, &state, 0);
	if (rc != 0) {
		return rc;
	}
	while (state == 0) {
		spdk_nvme_qpair_process_completions(ns_entry->qpair, 0);
	}
	return state == 1 ? 0 : -1;
}

#define NUM_RUNS 13
#define NUM_ITERS 1000

static int
run_batches(struct gpu_qpair *q, void *batch_buff, void *ref_buff, uint64_t batch_phys,
	    uint32_t nsid, uint32_t ss, int batchsize, int iters,
	    uint64_t *next_cid, double *samples, int run)
{
	int failed = 0;
	int rc;
	for (int iter = 0; iter < iters; iter++) {
		memset(batch_buff, 0x66, (size_t)batchsize * SLOT_STRIDE);

		qargs_t qargs = {*next_cid, batch_phys, 0, SPDK_NVME_OPC_READ, nsid, 1};
		*(next_cid) += batchsize;
		double num = 0;
		double *sample;
		if(samples == NULL){
			sample = &num;
		}
		else{
			sample = &samples[iter];
		}
		rc = gpu_io_host(q, &qargs, sample, batchsize);
		if (rc != 0) {
			printf("gpu_io_host failed at run %d (batch %d) iter %d: %d\n",
				run, batchsize, iter, rc);
			failed = 1;
			break;
		}

		for (int i = 0; i < batchsize; i++) {
			unsigned char *g = (unsigned char *)batch_buff + (size_t)i * SLOT_STRIDE;
			unsigned char *r = (unsigned char *)ref_buff + (size_t)i * SLOT_STRIDE;

			if (memcmp(g, r, ss) != 0) {
				printf("run %d (batch %d) iter %d slot %d wrong: got %02x %02x %02x %02x, want %02x %02x %02x %02x\n",
					run, batchsize, iter, i, g[0], g[1], g[2], g[3], r[0], r[1], r[2], r[3]);
				failed = 1;
				break;
			}
		}
		if (failed) {
			break;
		}
	}
	return failed;
}

/* Same as run_batches, but the GPU writes batch_buff to WRITE_LBA and the CPU
 * reads every block back into back_buff to check it. samples gets the GPU write time.
 * If flush_samples is not NULL, each batch is followed by a GPU flush and
 * flush_samples gets write + flush time. */
static int
run_write_batches(struct gpu_qpair *q, struct ns_entry *ns_entry, void *batch_buff, void *back_buff,
		  uint64_t batch_phys, uint32_t nsid, uint32_t ss, int batchsize, int iters,
		  uint64_t *next_cid, double *samples, double *flush_samples, int run)
{
	int failed = 0;
	int rc;
	for (int iter = 0; iter < iters; iter++) {
		/* unique stamp in every block, so data left by an older batch can't pass */
		for (int i = 0; i < batchsize; i++) {
			uint64_t stamp = *next_cid + i;
			memcpy((char *)batch_buff + (size_t)i * SLOT_STRIDE, &stamp, sizeof(stamp));
		}

		qargs_t qargs = {*next_cid, batch_phys, WRITE_LBA, SPDK_NVME_OPC_WRITE, nsid, 1};
		*(next_cid) += batchsize;
		double num = 0;
		double *sample;
		if(samples == NULL){
			sample = &num;
		}
		else{
			sample = &samples[iter];
		}
		rc = gpu_io_host(q, &qargs, sample, batchsize);
		if (rc != 0) {
			printf("gpu_io_host write failed at run %d (batch %d) iter %d: %d\n",
				run, batchsize, iter, rc);
			failed = 1;
			break;
		}

		if (flush_samples != NULL) {
			qargs_t flushargs = {*next_cid, 0, 0, SPDK_NVME_OPC_FLUSH, nsid, 1};
			*(next_cid) += 1;
			double flush_time = 0;
			rc = gpu_io_host(q, &flushargs, &flush_time, 1);
			if (rc != 0) {
				printf("gpu_io_host flush failed at run %d (batch %d) iter %d: %d\n",
					run, batchsize, iter, rc);
				failed = 1;
				break;
			}
			flush_samples[iter] = *sample + flush_time;
		}

		memset(back_buff, 0x77, (size_t)batchsize * SLOT_STRIDE);
		for (int i = 0; i < batchsize; i++) {
			unsigned char *w = (unsigned char *)batch_buff + (size_t)i * SLOT_STRIDE;
			unsigned char *r = (unsigned char *)back_buff + (size_t)i * SLOT_STRIDE;

			if (spdk_read_blocks(ns_entry, r, WRITE_LBA + i, 1) != 0) {
				printf("read back of LBA %d failed\n", WRITE_LBA + i);
				failed = 1;
				break;
			}
			if (memcmp(w, r, ss) != 0) {
				printf("write run %d (batch %d) iter %d slot %d wrong: got %02x %02x %02x %02x, want %02x %02x %02x %02x\n",
					run, batchsize, iter, i, r[0], r[1], r[2], r[3], w[0], w[1], w[2], w[3]);
				failed = 1;
				break;
			}
		}
		if (failed) {
			break;
		}
	}
	return failed;
}

static void
print_stats(const char *label, int batchsize, double *samples)
{
	double sum = 0;

	qsort(samples, NUM_ITERS, sizeof(samples[0]), comp);
	for (int i = 0; i < NUM_ITERS; i++) {
		sum += samples[i];
	}
	printf("%s %3d: min %9.2f  p50 %9.2f  p99 %9.2f  max %9.2f  mean %9.2f us\n",
	       label, batchsize, samples[0], samples[NUM_ITERS / 2],
	       samples[(NUM_ITERS * 99) / 100], samples[NUM_ITERS - 1], sum / NUM_ITERS);
}

/* opc picks the benchmark: SPDK_NVME_OPC_READ or SPDK_NVME_OPC_WRITE.
 * The write one overwrites ref_buff (used for the read back), so run it last. */
static void
run_benchmark(struct gpu_qpair *q, struct ns_entry *ns_entry, void *batch_buff, void *ref_buff,
	      uint64_t batch_phys, uint32_t nsid, uint32_t ss, uint16_t opc)
{
	static const int batchsizes[NUM_RUNS] = {1, 2, 4, 8, 16, 32, 60, 63, 64, 65, 128, 192, 255};
	static double samples[NUM_ITERS];
	static double flush_samples[NUM_ITERS];
	/* keeps increasing across every batch of every N, so no two batches
	 * share a CID range; uint16_t wrap is handled by the kernel's range check */
	uint64_t next_cid = 1;
	int failed = 0;
	int run, i;
	int failed2;
	bool write = opc == SPDK_NVME_OPC_WRITE;

	printf("---------- %s BENCHMARK ----------\n", write ? "WRITE" : "READ");

	if (write) {
		for (i = 0; i < MAX_BATCH; i++) {
			memset((char *)batch_buff + (size_t)i * SLOT_STRIDE, 0x10 + i, ss);
		}
		failed2 = run_write_batches(q, ns_entry, batch_buff, ref_buff, batch_phys, nsid, ss, 64, 5000, &next_cid, NULL, NULL, -1);
	} else {
		failed2 = run_batches(q, batch_buff, ref_buff, batch_phys, nsid, ss, 64, 5000, &next_cid, NULL, -1);
	}
	if(failed2) {
		printf("FAIL\n");	
		return;
	}


	for (run = 0; run < NUM_RUNS; run++) {
		int batchsize = batchsizes[run];

		if (write) {
			failed = run_write_batches(q, ns_entry, batch_buff, ref_buff, batch_phys, nsid, ss, batchsize, NUM_ITERS, &next_cid, samples, flush_samples, run);
		} else {
			failed = run_batches(q, batch_buff, ref_buff, batch_phys, nsid, ss, batchsize, NUM_ITERS, &next_cid, samples, run);
		}

		
		if (failed) {
			break;
		}

		print_stats("batch", batchsize, samples);
		if (write) {
			print_stats("batch+flush", batchsize, flush_samples);
		}
	}

	printf("loop stopped at run %d of %d\n", run, NUM_RUNS);
	printf(failed ? "FAIL\n" : "PASS\n");
}

static int
prepare_data(struct ns_entry *ns_entry, void *ref_buff, uint32_t ss)
{
	void *wbuf;
	int i, a, b;

	wbuf = spdk_zmalloc(ss, 0x1000, NULL, SPDK_ENV_NUMA_ID_ANY, SPDK_MALLOC_DMA);
	if (wbuf == NULL) {
		printf("pattern buffer alloc failed\n");
		return -1;
	}

	for (i = 1; i < MAX_BATCH; i++) {
		memset(wbuf, 0x10 + i, ss);
		if (spdk_write_blocks(ns_entry, wbuf, i, 1) != 0) {
			printf("pattern write %d failed\n", i);
			spdk_free(wbuf);
			return -1;
		}
	}
	spdk_free(wbuf);

	memset(ref_buff, 0x77, (size_t)MAX_BATCH * SLOT_STRIDE);
	for (i = 0; i < MAX_BATCH; i++) {
		if (spdk_read_blocks(ns_entry, (char *)ref_buff + i * SLOT_STRIDE, i, 1) != 0) {
			printf("reference read %d failed\n", i);
			return -1;
		}
	}

	for (a = 0; a < MAX_BATCH; a++) {
		for (b = a + 1; b < MAX_BATCH; b++) {
			if (memcmp((char *)ref_buff + a * SLOT_STRIDE, (char *)ref_buff + b * SLOT_STRIDE, ss) == 0) {
				printf("LBA %d and LBA %d are identical\n", a, b);
				return -1;
			}
		}
	}

	return 0;
}

static void
bench(void)
{
	struct ns_entry		*ns_entry;
	struct gpu_qpair	q;
	struct spdk_nvme_qpair	*gpu_qp;
	volatile struct spdk_nvme_cpl	*host_cpl;
	void			*batch_buff;
	void			*ref_buff;
	uint64_t		want;
	uint64_t		buffersize;
	uint64_t		batch_phys;
	uint32_t		ss;
	uint32_t		nsid;
	int			rc;

	TAILQ_FOREACH(ns_entry, &g_namespaces, link) {
		ns_entry->qpair = spdk_nvme_ctrlr_alloc_io_qpair(ns_entry->ctrlr, NULL, 0);
		if (ns_entry->qpair == NULL) {
			printf("ERROR: spdk_nvme_ctrlr_alloc_io_qpair() failed\n");
			return;
		}

		gpu_qp = spdk_nvme_ctrlr_alloc_io_qpair(ns_entry->ctrlr, NULL, 0);
		if (gpu_qp == NULL) {
			printf("ERROR: second qpair allocation failed\n");
			spdk_nvme_ctrlr_free_io_qpair(ns_entry->qpair);
			return;
		}

		memset(&q, 0, sizeof(q));
		rc = gpu_qpair_fill(gpu_qp, &q);
		if (rc != 0) {
			printf("gpu_qpair_fill failed: %d\n", rc);
			goto free_qpairs;
		}
		q.ns = spdk_nvme_ns_get_num_sectors(ns_entry->ns);

		/* translate_to_gpu swaps q.cpl for the device pointer; keep the CPU one */
		host_cpl = q.cpl;
		rc = translate_to_gpu(&q);
		if (rc != 0) {
			printf("translate_to_gpu failed: %d\n", rc);
			goto free_qpairs;
		}

		nsid = spdk_nvme_ns_get_id(ns_entry->ns);
		ss = spdk_nvme_ns_get_sector_size(ns_entry->ns);
		if (ss > SLOT_STRIDE) {
			printf("sector size %u larger than slot stride %u\n", ss, SLOT_STRIDE);
			goto free_qpairs;
		}

		want = (uint64_t)MAX_BATCH * SLOT_STRIDE;
		buffersize = want;
		batch_buff = spdk_zmalloc(want, 0x1000, NULL, SPDK_ENV_NUMA_ID_ANY, SPDK_MALLOC_DMA);
		ref_buff = spdk_zmalloc(want, 0x1000, NULL, SPDK_ENV_NUMA_ID_ANY, SPDK_MALLOC_DMA);
		if (batch_buff == NULL || ref_buff == NULL) {
			printf("batch alloc failed\n");
			goto free_buffers;
		}

		batch_phys = spdk_vtophys(batch_buff, &buffersize);
		if (batch_phys == SPDK_VTOPHYS_ERROR || buffersize < want) {
			printf("batch_buff not physically contiguous (got %" PRIu64 " of %" PRIu64 ")\n",
			       buffersize, want);
			goto free_buffers;
		}

		if (prepare_data(ns_entry, ref_buff, ss) != 0) {
			goto free_buffers;
		}

		run_benchmark(&q, ns_entry, batch_buff, ref_buff, batch_phys, nsid, ss, SPDK_NVME_OPC_READ);
		run_benchmark(&q, ns_entry, batch_buff, ref_buff, batch_phys, nsid, ss, SPDK_NVME_OPC_WRITE);

free_buffers:
		spdk_free(batch_buff);
		spdk_free(ref_buff);
		memset((void *)host_cpl, 0, q.size * sizeof(q.cpl[0]));
free_qpairs:
		spdk_nvme_ctrlr_free_io_qpair(gpu_qp);
		spdk_nvme_ctrlr_free_io_qpair(ns_entry->qpair);
	}
}

static bool
probe_cb(void *cb_ctx, const struct spdk_nvme_transport_id *trid,
	 struct spdk_nvme_ctrlr_opts *opts)
{
	printf("Attaching to %s\n", trid->traddr);

	return true;
}

static void
attach_cb(void *cb_ctx, const struct spdk_nvme_transport_id *trid,
	  struct spdk_nvme_ctrlr *ctrlr, const struct spdk_nvme_ctrlr_opts *opts)
{
	int nsid;
	struct ctrlr_entry *entry;
	struct spdk_nvme_ns *ns;
	const struct spdk_nvme_ctrlr_data *cdata;

	entry = malloc(sizeof(struct ctrlr_entry));
	if (entry == NULL) {
		perror("ctrlr_entry malloc");
		exit(1);
	}

	printf("Attached to %s\n", trid->traddr);

	cdata = spdk_nvme_ctrlr_get_data(ctrlr);

	snprintf(entry->name, sizeof(entry->name), "%-20.20s (%-20.20s)", cdata->mn, cdata->sn);

	entry->ctrlr = ctrlr;
	TAILQ_INSERT_TAIL(&g_controllers, entry, link);

	for (nsid = spdk_nvme_ctrlr_get_first_active_ns(ctrlr); nsid != 0;
	     nsid = spdk_nvme_ctrlr_get_next_active_ns(ctrlr, nsid)) {
		ns = spdk_nvme_ctrlr_get_ns(ctrlr, nsid);
		if (ns == NULL) {
			continue;
		}
		register_ns(ctrlr, ns);
	}
}

static void
cleanup(void)
{
	struct ns_entry *ns_entry, *tmp_ns_entry;
	struct ctrlr_entry *ctrlr_entry, *tmp_ctrlr_entry;
	struct spdk_nvme_detach_ctx *detach_ctx = NULL;

	TAILQ_FOREACH_SAFE(ns_entry, &g_namespaces, link, tmp_ns_entry) {
		TAILQ_REMOVE(&g_namespaces, ns_entry, link);
		free(ns_entry);
	}

	TAILQ_FOREACH_SAFE(ctrlr_entry, &g_controllers, link, tmp_ctrlr_entry) {
		TAILQ_REMOVE(&g_controllers, ctrlr_entry, link);
		spdk_nvme_detach_async(ctrlr_entry->ctrlr, &detach_ctx);
		free(ctrlr_entry);
	}

	if (detach_ctx) {
		spdk_nvme_detach_poll(detach_ctx);
	}
}

static void
usage(const char *program_name)
{
	printf("%s [options]", program_name);
	printf("\n");
	printf("options:\n");
	printf("\t-d, --hugemem-size <MB>     DPDK huge memory size in MB\n");
	printf("\t-g, --mem-single-seg        use single file descriptor for DPDK memory segments\n");
	printf("\t-i, --shmem-grp-id <id>     shared memory group ID\n");
	spdk_nvme_transport_id_usage(stdout, 0);
	printf("\t-V, --enable-vmd            enable VMD enumeration\n");
	spdk_log_usage(stdout, "\t-L");
	printf("\t-h, --help                  show this usage\n");
	printf("\t--iova-mode <mode>          specify DPDK IOVA mode: va|pa\n");
}

#define BENCH_GETOPT_SHORT "d:ghi:r:L:V"

static const struct option g_bench_cmdline_opts[] = {
#define BENCH_HUGEMEM_SIZE	'd'
	{"hugemem-size", required_argument, NULL, BENCH_HUGEMEM_SIZE},
#define BENCH_MEM_SINGLE_SEG	'g'
	{"mem-single-seg", no_argument, NULL, BENCH_MEM_SINGLE_SEG},
#define BENCH_HELP		'h'
	{"help", no_argument, NULL, BENCH_HELP},
#define BENCH_SHMEM_GROUP_ID	'i'
	{"shmem-grp-id", required_argument, NULL, BENCH_SHMEM_GROUP_ID},
#define BENCH_TRANSPORT		'r'
	{"transport", required_argument, NULL, BENCH_TRANSPORT},
#define BENCH_LOG_FLAG		'L'
	{"logflag", required_argument, NULL, BENCH_LOG_FLAG},
#define BENCH_ENABLE_VMD	'V'
	{"enable-vmd", no_argument, NULL, BENCH_ENABLE_VMD},
#define BENCH_IOVA_MODE		256
	{"iova-mode", required_argument, NULL, BENCH_IOVA_MODE},
	{0, 0, 0, 0}
};

static int
parse_args(int argc, char **argv, struct spdk_env_opts *env_opts)
{
	int op, long_idx, rc;

	spdk_nvme_trid_populate_transport(&g_trid, SPDK_NVME_TRANSPORT_PCIE);
	snprintf(g_trid.subnqn, sizeof(g_trid.subnqn), "%s", SPDK_NVMF_DISCOVERY_NQN);

	while ((op = getopt_long(argc, argv, BENCH_GETOPT_SHORT, g_bench_cmdline_opts, &long_idx)) != -1) {
		switch (op) {
		case BENCH_ENABLE_VMD:
#ifndef SPDK_CONFIG_VMD
			fprintf(stderr, "%s -V requires CONFIG_VMD=y\n", argv[0]);
			usage(argv[0]);
			g_vmd = false;
			return 1;
#else
			g_vmd = true;
#endif
			break;
		case BENCH_SHMEM_GROUP_ID:
			env_opts->shm_id = spdk_strtol(optarg, 10);
			if (env_opts->shm_id < 0) {
				fprintf(stderr, "Invalid shared memory ID\n");
				return env_opts->shm_id;
			}
			break;
		case BENCH_MEM_SINGLE_SEG:
			env_opts->hugepage_single_segments = true;
			break;
		case BENCH_TRANSPORT:
			if (spdk_nvme_transport_id_parse(&g_trid, optarg) != 0) {
				fprintf(stderr, "Error parsing transport address\n");
				return 1;
			}
			break;
		case BENCH_HUGEMEM_SIZE:
			env_opts->mem_size = spdk_strtol(optarg, 10);
			if (env_opts->mem_size < 0) {
				fprintf(stderr, "Invalid DPDK memory size\n");
				return env_opts->mem_size;
			}
			break;
		case BENCH_LOG_FLAG:
			rc = spdk_log_set_flag(optarg);
			if (rc < 0) {
				fprintf(stderr, "unknown flag\n");
				usage(argv[0]);
				exit(EXIT_FAILURE);
			}
#ifdef DEBUG
			spdk_log_set_print_level(SPDK_LOG_DEBUG);
#endif
			break;
		case BENCH_HELP:
			usage(argv[0]);
			exit(EXIT_SUCCESS);
		case BENCH_IOVA_MODE:
			env_opts->iova_mode = optarg;
			break;
		default:
			usage(argv[0]);
			return 1;
		}
	}

	return 0;
}

int
main(int argc, char **argv)
{
	int rc;
	struct spdk_env_opts opts;

	opts.opts_size = sizeof(opts);
	spdk_env_opts_init(&opts);
	rc = parse_args(argc, argv, &opts);
	if (rc != 0) {
		return rc;
	}

	opts.name = "gpu_qpair_bench";
	if (spdk_env_init(&opts) < 0) {
		fprintf(stderr, "Unable to initialize SPDK env\n");
		return 1;
	}

	printf("Initializing NVMe Controllers\n");
#ifdef SPDK_CONFIG_VMD
	if (g_vmd && spdk_vmd_init()) {
		fprintf(stderr, "Failed to initialize VMD."
			" Some NVMe devices can be unavailable.\n");
	}
#endif
	rc = spdk_nvme_probe(&g_trid, NULL, probe_cb, attach_cb, NULL);
	if (rc != 0) {
		fprintf(stderr, "spdk_nvme_probe() failed\n");
		rc = 1;
		goto exit;
	}

	if (TAILQ_EMPTY(&g_controllers)) {
		fprintf(stderr, "no NVMe controllers found\n");
		rc = 1;
		goto exit;
	}

	printf("Initialization complete.\n");
	bench();

exit:
	fflush(stdout);
	cleanup();
#ifdef SPDK_CONFIG_VMD
	if (g_vmd) {
		spdk_vmd_fini();
	}
#endif
	spdk_env_fini();
	return rc;
}
