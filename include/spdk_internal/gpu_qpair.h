#ifndef GPU_QPAIR
#define GPU_QPAIR

#include "spdk/nvme_spec.h"
#include <stdint.h>
struct spdk_nvme_qpair;

enum errorCodes{
	success = 0,
	statusError = -1,
	timeoutError = -2,
	cidError = -3,
	driverError = -4,
	outOfRangeError = -5,
	writeOutOfBoundsError = -6,
	flushArgError = -7
};

typedef struct qargs{
	uint64_t cid;
	uint64_t prp1; 
	uint64_t lba;
	uint16_t opc;
	uint32_t nsid;
	uint32_t nblock;
}qargs_t;

struct gpu_qpair{
	struct spdk_nvme_cmd *cmd;		//submition queue
	volatile struct spdk_nvme_cpl *cpl; 	//completion queue
	volatile uint32_t *gpu_sq_tdbl;		//sq doorbell register
	volatile uint32_t *gpu_cq_hdbl;		//cq doorbell register
	uint16_t size;				//the size of the queues
	uint16_t sq_tail;			//position we write into in the sq 
	uint16_t cq_head;			//position we write into in the cq
	uint8_t phase;				//tbh idk wth is this one
	uint8_t cq_dead_flag;			//becomes 1 of if the cq times out
	uint64_t ns;				//used to check if the lba is out of bounds 
};
#ifdef __cplusplus
extern "C"{
#endif
int gpu_qpair_fill(struct spdk_nvme_qpair *host_qpair, struct gpu_qpair *dev_qpair);
int translate_to_gpu(struct gpu_qpair *q);
int gpu_read_one_host(struct gpu_qpair *q, uint64_t cid, uint64_t prp1, uint64_t lba, double *elapsed, uint16_t opc, uint32_t nsid, uint32_t nblock);
int gpu_read_host(struct gpu_qpair *q, qargs_t *qargs, double *elapsed, uint32_t batchsize);
#ifdef __cplusplus
}
#endif
#endif /*GPU_QPAIR*/

