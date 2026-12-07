/*
 * prometheus_c99_bridge.c — Shared-library & Zero-Copy MMAP/ROM streaming bridge
 * over upstream sonapse-pico-c99 (MIT, including commit f1cea07 1D non-f32 bias fix).
 *
 * Supports three execution modes from C, Python ctypes, and WebAssembly:
 *   0 = PICO_MODE_FP32        (expanded float32 weights in heap)
 *   1 = PICO_MODE_PACKED      (packed i4/i8/f16 weights + decoded 1D float32 biases)
 *   2 = PROM_MODE_MMAP_STREAM (zero-copy packed tensor pointers directly into
 *                              caller-owned mmap/ROM buffer; zero weight heap copy)
 *
 * SPDX-License-Identifier: Apache-2.0 AND MIT
 */

#include "pico_runtime.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define PROM_API __declspec(dllexport)
#elif defined(__EMSCRIPTEN__) || defined(__wasm__)
#define PROM_API __attribute__((visibility("default")))
#else
#define PROM_API __attribute__((visibility("default")))
#endif

typedef struct {
    pico_model_t model;
    pico_agent_t agent;
    int is_zero_copy;
    const uint8_t *ext_buf;
    size_t ext_len;
} prom_pico_handle_t;

static uint16_t bridge_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

/* Convert an already-validated PICO_MODE_PACKED model to point its 2D raw weight
 * pointers directly into `buf` (zero-copy mmap/ROM streaming, freeing the heap copy). */
static void convert_packed_to_zerocopy(pico_model_t *m, const uint8_t *buf, size_t len) {
    uint32_t hlen = (uint32_t)buf[8] | ((uint32_t)buf[9] << 8) | ((uint32_t)buf[10] << 16) | ((uint32_t)buf[11] << 24);
    size_t p0 = ((12u + (size_t)hlen + 7u) / 8u) * 8u;
    const uint8_t *payload = buf + p0;
    size_t plen = (len - 32u) - p0;

    for (uint32_t i = 0; i < m->n_tensors; i++) {
        pico_tensor_t *t = &m->tensors[i];
        if (t->raw != NULL && t->raw_nbytes <= plen) {
            /* Locate exact slice inside immutable mmap payload */
            for (size_t off = 0; off + t->raw_nbytes <= plen; off++) {
                if (memcmp(payload + off, t->raw, t->raw_nbytes) == 0) {
                    free(t->raw);
                    t->raw = (uint8_t *)(uintptr_t)(payload + off);
                    break;
                }
            }
        }
    }
}

PROM_API prom_pico_handle_t *prom_pico_open_file(const char *path, int mode, int verify_sha256, int *status_out) {
    prom_pico_handle_t *h = (prom_pico_handle_t *)calloc(1, sizeof(prom_pico_handle_t));
    if (!h) {
        if (status_out) *status_out = PICO_ERR_NOMEM;
        return NULL;
    }
    pico_mode_t pmode = (mode == 0) ? PICO_MODE_FP32 : PICO_MODE_PACKED;
    pico_status_t st = pico_load_file(path, pmode, verify_sha256, &h->model);
    if (st != PICO_OK) {
        if (status_out) *status_out = (int)st;
        free(h);
        return NULL;
    }
    st = pico_agent_init(&h->agent, &h->model);
    if (st != PICO_OK) {
        if (status_out) *status_out = (int)st;
        pico_model_free(&h->model);
        free(h);
        return NULL;
    }
    if (status_out) *status_out = (int)PICO_OK;
    return h;
}

PROM_API prom_pico_handle_t *prom_pico_open_buffer(const uint8_t *buf, size_t len, int mode, int verify_sha256, int *status_out) {
    prom_pico_handle_t *h = (prom_pico_handle_t *)calloc(1, sizeof(prom_pico_handle_t));
    if (!h) {
        if (status_out) *status_out = PICO_ERR_NOMEM;
        return NULL;
    }
    pico_mode_t pmode = (mode == 0) ? PICO_MODE_FP32 : PICO_MODE_PACKED;
    pico_status_t st = pico_load_buffer(buf, len, pmode, verify_sha256, &h->model);
    if (st != PICO_OK) {
        if (status_out) *status_out = (int)st;
        free(h);
        return NULL;
    }
    if (mode == 2) {
        convert_packed_to_zerocopy(&h->model, buf, len);
        h->is_zero_copy = 1;
        h->ext_buf = buf;
        h->ext_len = len;
    }
    st = pico_agent_init(&h->agent, &h->model);
    if (st != PICO_OK) {
        if (status_out) *status_out = (int)st;
        if (h->is_zero_copy) {
            for (uint32_t i = 0; i < h->model.n_tensors; i++) {
                h->model.tensors[i].raw = NULL;
            }
        }
        pico_model_free(&h->model);
        free(h);
        return NULL;
    }
    if (status_out) *status_out = (int)PICO_OK;
    return h;
}

PROM_API void prom_pico_close(prom_pico_handle_t *h) {
    if (!h) return;
    pico_agent_free(&h->agent);
    if (h->is_zero_copy && h->model.tensors) {
        for (uint32_t i = 0; i < h->model.n_tensors; i++) {
            h->model.tensors[i].raw = NULL;
        }
    }
    pico_model_free(&h->model);
    free(h);
}

PROM_API void prom_pico_reset(prom_pico_handle_t *h) {
    if (!h) return;
    pico_agent_reset(&h->agent);
}

PROM_API int prom_pico_step(prom_pico_handle_t *h, const float *obs, float *logits_out) {
    if (!h) return -1;
    return pico_agent_step(&h->agent, obs, logits_out);
}

PROM_API int prom_pico_run_sequence(prom_pico_handle_t *h, const float *obs, size_t n_steps, int *actions_out, float *logits_out) {
    if (!h) return PICO_ERR_ARG;
    return (int)pico_agent_run_sequence(&h->agent, obs, n_steps, actions_out, logits_out);
}

PROM_API uint32_t prom_pico_in_dim(const prom_pico_handle_t *h) {
    return h ? pico_model_in_dim(&h->model) : 0u;
}

PROM_API uint32_t prom_pico_out_dim(const prom_pico_handle_t *h) {
    return h ? pico_model_out_dim(&h->model) : 0u;
}

PROM_API size_t prom_pico_state_dim(const prom_pico_handle_t *h) {
    return h ? pico_agent_state_dim(&h->agent) : 0u;
}

PROM_API int prom_pico_get_state(const prom_pico_handle_t *h, float *out, size_t n) {
    if (!h) return PICO_ERR_ARG;
    return (int)pico_agent_get_state(&h->agent, out, n);
}

PROM_API int prom_pico_set_state(prom_pico_handle_t *h, const float *in, size_t n) {
    if (!h) return PICO_ERR_ARG;
    return (int)pico_agent_set_state(&h->agent, in, n);
}

PROM_API size_t prom_pico_heap_weight_bytes(const prom_pico_handle_t *h) {
    if (!h) return 0u;
    if (h->is_zero_copy) {
        size_t total = 0;
        for (uint32_t i = 0; i < h->model.n_tensors; i++) {
            const pico_tensor_t *t = &h->model.tensors[i];
            if (t->f32)    total += (size_t)t->rows * (size_t)t->cols * sizeof(float);
            if (t->scales) total += (size_t)t->rows * sizeof(float);
        }
        return total;
    }
    return pico_model_weight_bytes(&h->model);
}

PROM_API size_t prom_pico_state_bytes(const prom_pico_handle_t *h) {
    return h ? pico_agent_state_bytes(&h->agent) : 0u;
}

/* Fast row-scaled INT4/INT8 matrix-vector kernel for disk-backed PROMPK01 experts */
PROM_API void prom_row_quant_matvec(
    const uint8_t *codes,
    const uint16_t *scales_f16,
    const float *bias_f32,
    const float *x,
    float *out,
    uint32_t rows,
    uint32_t cols,
    int bits
) {
    for (uint32_t r = 0; r < rows; r++) {
        float sc = pico_f16_to_f32(bridge_u16_le((const uint8_t *)&scales_f16[r]));
        float acc = 0.0f;
        size_t base = (size_t)r * (size_t)cols;
        if (bits == 8) {
            const int8_t *qr = (const int8_t *)codes + base;
            for (uint32_t c = 0; c < cols; c++) {
                acc += (float)qr[c] * x[c];
            }
        } else {
            for (uint32_t c = 0; c < cols; c++) {
                size_t idx = base + c;
                uint8_t byte = codes[idx >> 1];
                unsigned nib = (idx & 1u) ? (byte >> 4) : (byte & 0x0Fu);
                int q = ((int)(nib ^ 8u)) - 8;
                acc += (float)q * x[c];
            }
        }
        out[r] = acc * sc + (bias_f32 ? bias_f32[r] : 0.0f);
    }
}
