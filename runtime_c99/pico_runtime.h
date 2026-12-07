/*
 * pico_runtime.h — Zero-dependency pure C99 inference runtime for .pico v1 models.
 *
 * Compatible with SONAPSE-PICO (.pico v1) by Kai Piper (kai9987kai):
 *   https://github.com/kai9987kai/SONAPSE-PICO
 *
 * Supports:
 *   - Built-in FIPS 180-4 SHA-256 file integrity verification
 *   - Tensor storage dtypes: i4 (packed signed nibbles + f16 per-row scale),
 *     i8 (signed int8 + f16 per-row scale), f16, f32
 *   - Model architectures: "gru" and "connectome"
 *   - Two memory modes:
 *       PICO_MODE_FP32   : dequantizes weights to FP32 at load (mirrors runtime.py)
 *       PICO_MODE_PACKED : keeps i4/i8/f16 weights packed in RAM with on-the-fly
 *                          dequantizing matvec (~4x-8x lower weight RAM)
 *   - Zero dynamic allocations during single-step and sequence inference
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PICO_RUNTIME_H
#define PICO_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PICO_MAGIC_0 'P'
#define PICO_MAGIC_1 'I'
#define PICO_MAGIC_2 'C'
#define PICO_MAGIC_3 'O'
#define PICO_VERSION 1u
#define PICO_MAX_HEADER 65536u
#define PICO_MAX_DIM 65536u

/* Runtime library version (distinct from the .pico file-format version above). */
#define PICO_RUNTIME_VERSION_MAJOR 1
#define PICO_RUNTIME_VERSION_MINOR 2
#define PICO_RUNTIME_VERSION_PATCH 0
#define PICO_RUNTIME_VERSION_STRING "1.2.0"

typedef enum {
    PICO_OK = 0,
    PICO_ERR_ARG = -1,
    PICO_ERR_IO = -2,
    PICO_ERR_FORMAT = -3,
    PICO_ERR_CHECKSUM = -4,
    PICO_ERR_UNSUPPORTED = -5,
    PICO_ERR_NOMEM = -6
} pico_status_t;

typedef enum {
    PICO_DTYPE_F32 = 0,
    PICO_DTYPE_F16 = 1,
    PICO_DTYPE_I8  = 2,
    PICO_DTYPE_I4  = 3
} pico_dtype_t;

typedef enum {
    PICO_KIND_GRU = 0,
    PICO_KIND_CONNECTOME = 1
} pico_kind_t;

typedef enum {
    PICO_MODE_FP32   = 0, /* Dequantize all weights to FP32 at load */
    PICO_MODE_PACKED = 1  /* Keep i4/i8/f16 packed; dequantize on the fly */
} pico_mode_t;

typedef struct {
    char name[32];
    pico_dtype_t dtype;
    uint32_t rows;
    uint32_t cols;
    size_t raw_nbytes;
    /* In PICO_MODE_FP32 (or when dtype == F32): f32 holds rows*cols floats. */
    float *f32;
    /* In PICO_MODE_PACKED (for i4/i8/f16): raw holds exact packed payload bytes,
     * and scales (for i4/i8) holds `rows` decoded float32 per-row scales. */
    uint8_t *raw;
    float *scales;
} pico_tensor_t;

typedef struct {
    uint32_t dst;
    uint32_t src;
} pico_edge_t;

typedef struct {
    pico_kind_t kind;
    pico_mode_t mode;
    uint32_t in_dim;
    uint32_t out_dim;
    /* GRU fields */
    uint32_t hidden;
    /* Connectome fields */
    uint32_t regions;
    uint32_t region_size;
    uint32_t n_edges;
    pico_edge_t *edges;
    /* Metadata */
    char meta_name[64];
    char meta_tag[64];
    size_t file_bytes;
    uint8_t sha256[32];
    /* All loaded tensors */
    uint32_t n_tensors;
    pico_tensor_t *tensors;
    /* Fast direct pointers into `tensors` */
    const pico_tensor_t *w_ih;
    const pico_tensor_t *w_hh;
    const pico_tensor_t *b_ih;
    const pico_tensor_t *b_hh;
    const pico_tensor_t *w_in;
    const pico_tensor_t *b_in;
    const pico_tensor_t **blk; /* length n_edges for connectome */
    const pico_tensor_t *head_w;
    const pico_tensor_t *head_b;
} pico_model_t;

typedef struct {
    const pico_model_t *model;
    uint32_t state_dim;
    float *h;
    /* Pre-allocated step scratch buffers (zero mallocs per step) */
    float *buf_a;
    float *buf_b;
    float *logits;
} pico_agent_t;

/* Utility functions */
const char *pico_strerror(pico_status_t st);
const char *pico_dtype_name(pico_dtype_t dt);
void pico_sha256(const uint8_t *data, size_t len, uint8_t out[32]);
float pico_f16_to_f32(uint16_t h);

/* Model lifecycle */
pico_status_t pico_load_buffer(const uint8_t *buf, size_t len,
                               pico_mode_t mode, int verify_sha256,
                               pico_model_t *out);
pico_status_t pico_load_file(const char *path,
                             pico_mode_t mode, int verify_sha256,
                             pico_model_t *out);
void pico_model_free(pico_model_t *m);
size_t pico_model_weight_bytes(const pico_model_t *m);
/* NULL-safe dimension accessors (return 0 for NULL); convenient for FFI bindings. */
uint32_t pico_model_in_dim(const pico_model_t *m);
uint32_t pico_model_out_dim(const pico_model_t *m);

/* Agent lifecycle & streaming step */
pico_status_t pico_agent_init(pico_agent_t *ag, const pico_model_t *m);
void pico_agent_reset(pico_agent_t *ag);
/* Returns the argmax action index, or -1 if the agent/obs arguments are invalid. */
int pico_agent_step(pico_agent_t *ag, const float *obs, float *logits_out);
/* Run n_steps consecutive observations from the agent's current state.
 * obs holds n_steps * in_dim floats in row-major order. Optional outputs hold
 * n_steps action indices and n_steps * out_dim row-major logits, respectively.
 * Buffers must have room for those elements and must not overlap each other or
 * the agent/model storage. Either output may be NULL, including both at once.
 * A zero-length call on an initialized agent succeeds with all buffers NULL.
 * Returns PICO_ERR_ARG for invalid arguments or overflowing buffer sizes before
 * advancing state or writing outputs. Like pico_agent_step(), allocates no memory. */
pico_status_t pico_agent_run_sequence(pico_agent_t *ag, const float *obs, size_t n_steps,
                                     int *actions_out, float *logits_out);
void pico_agent_free(pico_agent_t *ag);
size_t pico_agent_state_bytes(const pico_agent_t *ag);

/* Recurrent-state snapshot/restore (checkpointing, rollback, multi-session
 * hosting). `n` must equal pico_agent_state_dim(); otherwise PICO_ERR_ARG. */
size_t pico_agent_state_dim(const pico_agent_t *ag);
pico_status_t pico_agent_get_state(const pico_agent_t *ag, float *out, size_t n);
pico_status_t pico_agent_set_state(pico_agent_t *ag, const float *in, size_t n);

/* Runtime library version string, e.g. "1.2.0". */
const char *pico_version_string(void);

#ifdef __cplusplus
}
#endif

#endif /* PICO_RUNTIME_H */
