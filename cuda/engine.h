// C interface of the FP16 ModernBERT router engine. Not thread-safe: callers serialize per handle.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MbEngine MbEngine;

enum { MB_OK = 0, MB_ERR_INPUT = 1, MB_ERR_BROKEN = 2 };

// Loads weights.bin onto the current CUDA device. Returns NULL on failure (see mb_create_error).
MbEngine* mb_create(const char* weights_path, int max_len);
const char* mb_create_error(void);
int mb_num_labels(const MbEngine* engine);
int mb_max_len(const MbEngine* engine);
// Writes mb_num_labels() logits. MB_ERR_INPUT leaves the engine usable; MB_ERR_BROKEN does not.
int mb_classify(MbEngine* engine, const int32_t* ids, int len, float* logits_out);
const char* mb_last_error(const MbEngine* engine);
void mb_destroy(MbEngine* engine);

#ifdef __cplusplus
}
#endif
