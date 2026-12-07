/*
 * pico_runtime.c — Zero-dependency pure C99 inference runtime for .pico v1 models.
 *
 * Compatible with SONAPSE-PICO (.pico v1) by Kai Piper (kai9987kai):
 *   https://github.com/kai9987kai/SONAPSE-PICO
 *
 * SPDX-License-Identifier: MIT
 */

#include "pico_runtime.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * 1. Utilities & IEEE-754 f16 -> f32
 * ========================================================================= */

const char *pico_strerror(pico_status_t st) {
    switch (st) {
        case PICO_OK:              return "ok";
        case PICO_ERR_ARG:         return "invalid argument";
        case PICO_ERR_IO:          return "file I/O error";
        case PICO_ERR_FORMAT:      return "invalid .pico format";
        case PICO_ERR_CHECKSUM:    return "SHA-256 checksum mismatch";
        case PICO_ERR_UNSUPPORTED: return "unsupported .pico version or model";
        case PICO_ERR_NOMEM:       return "out of memory";
        default:                   return "unknown error";
    }
}

const char *pico_dtype_name(pico_dtype_t dt) {
    switch (dt) {
        case PICO_DTYPE_F32: return "f32";
        case PICO_DTYPE_F16: return "f16";
        case PICO_DTYPE_I8:  return "i8";
        case PICO_DTYPE_I4:  return "i4";
        default:             return "unknown";
    }
}

static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static float read_f32_le(const uint8_t *p) {
    uint32_t bits = read_u32_le(p);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

float pico_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h >> 15)) << 31;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t e = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FFu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* =========================================================================
 * 2. Built-in FIPS 180-4 SHA-256
 * ========================================================================= */

static const uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_compress(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[4 * i] << 24)
             | ((uint32_t)block[4 * i + 1] << 16)
             | ((uint32_t)block[4 * i + 2] << 8)
             | ((uint32_t)block[4 * i + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void pico_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };

    size_t pos = 0;
    while (pos + 64u <= len) {
        sha256_compress(state, data + pos);
        pos += 64u;
    }

    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    size_t rem = len - pos;
    if (rem > 0) {
        memcpy(tail, data + pos, rem);
    }
    tail[rem] = 0x80u;

    size_t pad_blocks = (rem + 1u + 8u <= 64u) ? 1u : 2u;
    size_t total_tail = pad_blocks * 64u;
    uint64_t bit_len = (uint64_t)len * 8u;
    for (int i = 0; i < 8; i++) {
        tail[total_tail - 1u - (size_t)i] = (uint8_t)((bit_len >> (8 * i)) & 0xFFu);
    }

    sha256_compress(state, tail);
    if (pad_blocks == 2u) {
        sha256_compress(state, tail + 64);
    }

    for (int i = 0; i < 8; i++) {
        out[4 * i]     = (uint8_t)((state[i] >> 24) & 0xFFu);
        out[4 * i + 1] = (uint8_t)((state[i] >> 16) & 0xFFu);
        out[4 * i + 2] = (uint8_t)((state[i] >> 8) & 0xFFu);
        out[4 * i + 3] = (uint8_t)(state[i] & 0xFFu);
    }
}

/* =========================================================================
 * 3. Minimal Strict JSON Parser for .pico v1 Headers
 * ========================================================================= */

typedef struct {
    const char *p;
    const char *end;
    int depth;
} js_cur_t;

static void js_ws(js_cur_t *c) {
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p;
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            c->p++;
        } else {
            break;
        }
    }
}

static int js_consume(js_cur_t *c, char expected) {
    js_ws(c);
    if (c->p < c->end && *c->p == expected) {
        c->p++;
        return 1;
    }
    return 0;
}

static int js_parse_string(js_cur_t *c, char *out, size_t cap) {
    js_ws(c);
    if (c->p >= c->end || *c->p != '"') return 0;
    c->p++;
    size_t n = 0;
    while (c->p < c->end) {
        char ch = *c->p++;
        if (ch == '"') {
            if (out && cap > 0) {
                out[(n < cap) ? n : (cap - 1)] = '\0';
            }
            return 1;
        }
        if (ch == '\\') {
            if (c->p >= c->end) return 0;
            char esc = *c->p++;
            switch (esc) {
                case '"':  ch = '"'; break;
                case '\\': ch = '\\'; break;
                case '/':  ch = '/'; break;
                case 'b':  ch = '\b'; break;
                case 'f':  ch = '\f'; break;
                case 'n':  ch = '\n'; break;
                case 'r':  ch = '\r'; break;
                case 't':  ch = '\t'; break;
                case 'u': {
                    if (c->end - c->p < 4) return 0;
                    unsigned val = 0;
                    for (int i = 0; i < 4; i++) {
                        char h = *c->p++;
                        val <<= 4;
                        if (h >= '0' && h <= '9') val |= (unsigned)(h - '0');
                        else if (h >= 'a' && h <= 'f') val |= (unsigned)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') val |= (unsigned)(h - 'A' + 10);
                        else return 0;
                    }
                    ch = (val < 0x80u) ? (char)val : '?';
                    break;
                }
                default: return 0;
            }
        }
        if (out && n + 1 < cap) {
            out[n] = ch;
        }
        n++;
    }
    return 0;
}

static int js_parse_i64(js_cur_t *c, int64_t *out) {
    js_ws(c);
    if (c->p >= c->end) return 0;
    int neg = 0;
    if (*c->p == '-') {
        neg = 1;
        c->p++;
    }
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return 0;
    uint64_t val = 0;
    while (c->p < c->end && isdigit((unsigned char)*c->p)) {
        uint64_t d = (uint64_t)(*c->p - '0');
        if (val > (UINT64_MAX - d) / 10u) return 0;
        val = val * 10u + d;
        c->p++;
    }
    /* Reject fractional or scientific notation where an integer is required */
    if (c->p < c->end && (*c->p == '.' || *c->p == 'e' || *c->p == 'E')) {
        return 0;
    }
    if (val > (uint64_t)INT64_MAX) return 0; /* avoid signed-overflow UB on negate/cast */
    *out = neg ? -(int64_t)val : (int64_t)val;
    return 1;
}

static int js_skip_value(js_cur_t *c);

static int js_skip_number(js_cur_t *c) {
    js_ws(c);
    if (c->p >= c->end) return 0;
    if (*c->p == '-') c->p++;
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return 0;
    while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
    if (c->p < c->end && *c->p == '.') {
        c->p++;
        if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return 0;
        while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
    }
    if (c->p < c->end && (*c->p == 'e' || *c->p == 'E')) {
        c->p++;
        if (c->p < c->end && (*c->p == '+' || *c->p == '-')) c->p++;
        if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return 0;
        while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
    }
    return 1;
}

static int js_skip_value(js_cur_t *c) {
    js_ws(c);
    if (c->p >= c->end) return 0;
    if (++c->depth > 64) return 0;
    char ch = *c->p;
    int ok = 0;
    if (ch == '"') {
        ok = js_parse_string(c, NULL, 0);
    } else if (ch == '{') {
        c->p++;
        if (js_consume(c, '}')) {
            ok = 1;
        } else {
            for (;;) {
                if (!js_parse_string(c, NULL, 0)) break;
                if (!js_consume(c, ':')) break;
                if (!js_skip_value(c)) break;
                if (js_consume(c, ',')) continue;
                if (js_consume(c, '}')) { ok = 1; }
                break;
            }
        }
    } else if (ch == '[') {
        c->p++;
        if (js_consume(c, ']')) {
            ok = 1;
        } else {
            for (;;) {
                if (!js_skip_value(c)) break;
                if (js_consume(c, ',')) continue;
                if (js_consume(c, ']')) { ok = 1; }
                break;
            }
        }
    } else if (ch == '-' || isdigit((unsigned char)ch)) {
        ok = js_skip_number(c);
    } else if ((c->end - c->p >= 4) && memcmp(c->p, "true", 4) == 0) {
        c->p += 4; ok = 1;
    } else if ((c->end - c->p >= 5) && memcmp(c->p, "false", 5) == 0) {
        c->p += 5; ok = 1;
    } else if ((c->end - c->p >= 4) && memcmp(c->p, "null", 4) == 0) {
        c->p += 4; ok = 1;
    }
    c->depth--;
    return ok;
}

typedef struct {
    char name[32];
    pico_dtype_t dtype;
    int has_dtype;
    uint32_t rows;
    uint32_t cols;
    int has_shape;
    int64_t offset;
    int has_offset;
    int64_t nbytes;
    int has_nbytes;
    int has_scale;
    int64_t scale_offset;
    int64_t scale_nbytes;
} parsed_tensor_desc_t;

static int parse_scale_obj(js_cur_t *c, int64_t *off, int64_t *nb) {
    if (!js_consume(c, '{')) return 0;
    int got_o = 0, got_n = 0;
    if (!js_consume(c, '}')) {
        for (;;) {
            char key[32];
            if (!js_parse_string(c, key, sizeof(key))) return 0;
            if (!js_consume(c, ':')) return 0;
            if (strcmp(key, "offset") == 0) {
                if (!js_parse_i64(c, off)) return 0;
                got_o = 1;
            } else if (strcmp(key, "nbytes") == 0) {
                if (!js_parse_i64(c, nb)) return 0;
                got_n = 1;
            } else {
                if (!js_skip_value(c)) return 0;
            }
            if (js_consume(c, ',')) continue;
            if (js_consume(c, '}')) break;
            return 0;
        }
    }
    return got_o && got_n;
}

static int parse_tensor_desc(js_cur_t *c, parsed_tensor_desc_t *d) {
    memset(d, 0, sizeof(*d));
    if (!js_consume(c, '{')) return 0;
    if (js_consume(c, '}')) return 0;
    for (;;) {
        char key[32];
        if (!js_parse_string(c, key, sizeof(key))) return 0;
        if (!js_consume(c, ':')) return 0;
        if (strcmp(key, "name") == 0) {
            if (!js_parse_string(c, d->name, sizeof(d->name))) return 0;
        } else if (strcmp(key, "dtype") == 0) {
            char dt[16];
            if (!js_parse_string(c, dt, sizeof(dt))) return 0;
            if (strcmp(dt, "f32") == 0)      d->dtype = PICO_DTYPE_F32;
            else if (strcmp(dt, "f16") == 0) d->dtype = PICO_DTYPE_F16;
            else if (strcmp(dt, "i8") == 0)  d->dtype = PICO_DTYPE_I8;
            else if (strcmp(dt, "i4") == 0)  d->dtype = PICO_DTYPE_I4;
            else return 0;
            d->has_dtype = 1;
        } else if (strcmp(key, "shape") == 0) {
            int64_t r = 0, col = 0;
            if (!js_consume(c, '[')) return 0;
            if (!js_parse_i64(c, &r)) return 0;
            if (!js_consume(c, ',')) return 0;
            if (!js_parse_i64(c, &col)) return 0;
            if (!js_consume(c, ']')) return 0;
            if (r <= 0 || col <= 0 || r > (int64_t)PICO_MAX_DIM || col > (int64_t)PICO_MAX_DIM) {
                return 0;
            }
            d->rows = (uint32_t)r;
            d->cols = (uint32_t)col;
            d->has_shape = 1;
        } else if (strcmp(key, "offset") == 0) {
            if (!js_parse_i64(c, &d->offset)) return 0;
            d->has_offset = 1;
        } else if (strcmp(key, "nbytes") == 0) {
            if (!js_parse_i64(c, &d->nbytes)) return 0;
            d->has_nbytes = 1;
        } else if (strcmp(key, "scale") == 0) {
            if (!parse_scale_obj(c, &d->scale_offset, &d->scale_nbytes)) return 0;
            d->has_scale = 1;
        } else {
            if (!js_skip_value(c)) return 0;
        }
        if (js_consume(c, ',')) continue;
        if (js_consume(c, '}')) break;
        return 0;
    }
    return d->name[0] != '\0' && d->has_dtype && d->has_shape && d->has_offset && d->has_nbytes;
}

static int parse_model_obj(js_cur_t *c, pico_model_t *m, int *has_kind) {
    if (!js_consume(c, '{')) return 0;
    if (js_consume(c, '}')) return 0;
    for (;;) {
        char key[32];
        if (!js_parse_string(c, key, sizeof(key))) return 0;
        if (!js_consume(c, ':')) return 0;
        if (strcmp(key, "kind") == 0) {
            char kind[32];
            if (!js_parse_string(c, kind, sizeof(kind))) return 0;
            if (strcmp(kind, "gru") == 0) {
                m->kind = PICO_KIND_GRU;
                *has_kind = 1;
            } else if (strcmp(kind, "connectome") == 0) {
                m->kind = PICO_KIND_CONNECTOME;
                *has_kind = 1;
            } else {
                return 0;
            }
        } else if (strcmp(key, "in_dim") == 0) {
            int64_t v = 0;
            if (!js_parse_i64(c, &v) || v <= 0 || v > (int64_t)PICO_MAX_DIM) return 0;
            m->in_dim = (uint32_t)v;
        } else if (strcmp(key, "hidden") == 0) {
            int64_t v = 0;
            if (!js_parse_i64(c, &v) || v <= 0 || v > (int64_t)PICO_MAX_DIM) return 0;
            m->hidden = (uint32_t)v;
        } else if (strcmp(key, "regions") == 0) {
            int64_t v = 0;
            if (!js_parse_i64(c, &v) || v <= 0 || v > (int64_t)PICO_MAX_DIM) return 0;
            m->regions = (uint32_t)v;
        } else if (strcmp(key, "region_size") == 0) {
            int64_t v = 0;
            if (!js_parse_i64(c, &v) || v <= 0 || v > (int64_t)PICO_MAX_DIM) return 0;
            m->region_size = (uint32_t)v;
        } else if (strcmp(key, "edges") == 0) {
            if (!js_consume(c, '[')) return 0;
            uint32_t cap = 16;
            free(m->edges); /* tolerate duplicate "edges" keys without leaking */
            m->edges = NULL;
            m->n_edges = 0;
            m->edges = (pico_edge_t *)malloc(cap * sizeof(pico_edge_t));
            if (!m->edges) return 0;
            m->n_edges = 0;
            if (!js_consume(c, ']')) {
                for (;;) {
                    int64_t d = 0, s = 0;
                    if (!js_consume(c, '[')) return 0;
                    if (!js_parse_i64(c, &d)) return 0;
                    if (!js_consume(c, ',')) return 0;
                    if (!js_parse_i64(c, &s)) return 0;
                    if (!js_consume(c, ']')) return 0;
                    if (d < 0 || s < 0 || d > (int64_t)PICO_MAX_DIM || s > (int64_t)PICO_MAX_DIM) return 0;
                    if (m->n_edges == cap) {
                        cap *= 2u;
                        pico_edge_t *ne = (pico_edge_t *)realloc(m->edges, cap * sizeof(pico_edge_t));
                        if (!ne) return 0;
                        m->edges = ne;
                    }
                    m->edges[m->n_edges].dst = (uint32_t)d;
                    m->edges[m->n_edges].src = (uint32_t)s;
                    m->n_edges++;
                    if (js_consume(c, ',')) continue;
                    if (js_consume(c, ']')) break;
                    return 0;
                }
            }
        } else {
            if (!js_skip_value(c)) return 0;
        }
        if (js_consume(c, ',')) continue;
        if (js_consume(c, '}')) break;
        return 0;
    }
    return 1;
}

static int parse_meta_obj(js_cur_t *c, pico_model_t *m) {
    if (!js_consume(c, '{')) return 0;
    if (js_consume(c, '}')) return 1;
    for (;;) {
        char key[32];
        if (!js_parse_string(c, key, sizeof(key))) return 0;
        if (!js_consume(c, ':')) return 0;
        js_ws(c);
        if (strcmp(key, "name") == 0 && c->p < c->end && *c->p == '"') {
            if (!js_parse_string(c, m->meta_name, sizeof(m->meta_name))) return 0;
        } else if (strcmp(key, "tag") == 0 && c->p < c->end && *c->p == '"') {
            if (!js_parse_string(c, m->meta_tag, sizeof(m->meta_tag))) return 0;
        } else {
            if (!js_skip_value(c)) return 0;
        }
        if (js_consume(c, ',')) continue;
        if (js_consume(c, '}')) break;
        return 0;
    }
    return 1;
}

/* =========================================================================
 * 4. Model Loading & Validation
 * ========================================================================= */

static const pico_tensor_t *find_tensor(const pico_model_t *m, const char *name) {
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        if (strcmp(m->tensors[i].name, name) == 0) {
            return &m->tensors[i];
        }
    }
    return NULL;
}

static size_t expected_nbytes(pico_dtype_t dt, uint32_t rows, uint32_t cols) {
    size_t n = (size_t)rows * (size_t)cols;
    switch (dt) {
        case PICO_DTYPE_F32: return n * 4u;
        case PICO_DTYPE_F16: return n * 2u;
        case PICO_DTYPE_I8:  return n;
        case PICO_DTYPE_I4:  return (n + 1u) / 2u;
        default:             return 0u;
    }
}

/* Branchless signed 4-bit nibble lookup table (two's complement [-8, 7]) */
static const float kI4Lut[16] = {
     0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,
    -8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f, -2.0f, -1.0f
};

static pico_status_t decode_tensor(const uint8_t *payload, size_t plen,
                                   const parsed_tensor_desc_t *desc,
                                   pico_mode_t mode, pico_tensor_t *t) {
    /* Keep every size_t computation below overflow-free on 32-bit targets
     * (rows*cols*4 bytes must fit in half the address space). No-op on 64-bit. */
    if ((uint64_t)desc->rows * (uint64_t)desc->cols * 4u > (uint64_t)(SIZE_MAX / 2u)) {
        return PICO_ERR_FORMAT;
    }
    size_t need = expected_nbytes(desc->dtype, desc->rows, desc->cols);
    /* Bounds checks are done in uint64_t so header values >= 2^32 cannot be
     * truncated by a (size_t) cast on 32-bit targets. */
    if (desc->offset < 0 || desc->nbytes < 0 || (uint64_t)desc->nbytes != (uint64_t)need) {
        return PICO_ERR_FORMAT;
    }
    if ((uint64_t)desc->offset > (uint64_t)plen ||
        (uint64_t)desc->nbytes > (uint64_t)plen - (uint64_t)desc->offset) {
        return PICO_ERR_FORMAT;
    }

    int needs_scale = (desc->dtype == PICO_DTYPE_I4 || desc->dtype == PICO_DTYPE_I8);
    if (needs_scale) {
        size_t snb = (size_t)desc->rows * 2u;
        if (!desc->has_scale || desc->scale_offset < 0 || desc->scale_nbytes < 0 ||
            (uint64_t)desc->scale_nbytes != (uint64_t)snb ||
            (uint64_t)desc->scale_offset > (uint64_t)plen ||
            (uint64_t)snb > (uint64_t)plen - (uint64_t)desc->scale_offset) {
            return PICO_ERR_FORMAT;
        }
    }

    strncpy(t->name, desc->name, sizeof(t->name) - 1);
    t->name[sizeof(t->name) - 1] = '\0';
    t->dtype = desc->dtype;
    t->rows = desc->rows;
    t->cols = desc->cols;
    t->raw_nbytes = need;

    const uint8_t *raw = payload + (size_t)desc->offset;
    size_t n = (size_t)desc->rows * (size_t)desc->cols;

    /* Always store f32 tensors directly as float32 (biases, etc.) */
    if (desc->dtype == PICO_DTYPE_F32) {
        t->f32 = (float *)malloc(n * sizeof(float));
        if (!t->f32) return PICO_ERR_NOMEM;
        for (size_t i = 0; i < n; i++) {
            t->f32[i] = read_f32_le(raw + i * 4u);
        }
        return PICO_OK;
    }

    /* Keep 2D weight matrices packed in PICO_MODE_PACKED, but always decode 1D
     * bias/vector tensors (rows == 1) to float32 so step kernels reading ->f32
     * work identically for f32, f16, i8, and i4 biases.
     * Credit: f16-bias PACKED bug reported in kai9987kai/SONAPSE-PICO-ASCENT. */
    if (mode == PICO_MODE_PACKED && desc->rows > 1u) {
        t->raw = (uint8_t *)malloc(need);
        if (!t->raw) return PICO_ERR_NOMEM;
        memcpy(t->raw, raw, need);
        if (needs_scale) {
            const uint8_t *sraw = payload + (size_t)desc->scale_offset;
            t->scales = (float *)malloc((size_t)desc->rows * sizeof(float));
            if (!t->scales) return PICO_ERR_NOMEM;
            for (uint32_t r = 0; r < desc->rows; r++) {
                t->scales[r] = pico_f16_to_f32(read_u16_le(sraw + (size_t)r * 2u));
            }
        }
        return PICO_OK;
    }

    /* PICO_MODE_FP32: dequantize directly to float32 at load (mirrors runtime.py) */
    t->f32 = (float *)malloc(n * sizeof(float));
    if (!t->f32) return PICO_ERR_NOMEM;

    if (desc->dtype == PICO_DTYPE_F16) {
        for (size_t i = 0; i < n; i++) {
            t->f32[i] = pico_f16_to_f32(read_u16_le(raw + i * 2u));
        }
    } else if (desc->dtype == PICO_DTYPE_I8) {
        const uint8_t *sraw = payload + (size_t)desc->scale_offset;
        for (uint32_t r = 0; r < desc->rows; r++) {
            float sc = pico_f16_to_f32(read_u16_le(sraw + (size_t)r * 2u));
            size_t base = (size_t)r * (size_t)desc->cols;
            for (uint32_t c = 0; c < desc->cols; c++) {
                int8_t q = (int8_t)raw[base + c];
                t->f32[base + c] = (float)q * sc;
            }
        }
    } else if (desc->dtype == PICO_DTYPE_I4) {
        const uint8_t *sraw = payload + (size_t)desc->scale_offset;
        for (uint32_t r = 0; r < desc->rows; r++) {
            float sc = pico_f16_to_f32(read_u16_le(sraw + (size_t)r * 2u));
            size_t base = (size_t)r * (size_t)desc->cols;
            for (uint32_t c = 0; c < desc->cols; c++) {
                size_t idx = base + c;
                uint8_t byte = raw[idx >> 1];
                unsigned nib = (idx & 1u) ? (byte >> 4) : (byte & 0x0Fu);
                t->f32[idx] = kI4Lut[nib] * sc;
            }
        }
    }

    return PICO_OK;
}

static pico_status_t bind_model_tensors(pico_model_t *m) {
    m->head_w = find_tensor(m, "head_w");
    m->head_b = find_tensor(m, "head_b");
    if (!m->head_w || !m->head_b) return PICO_ERR_FORMAT;
    if (m->head_b->rows != 1u || m->head_b->cols != m->head_w->rows) return PICO_ERR_FORMAT;
    m->out_dim = m->head_w->rows;

    if (m->kind == PICO_KIND_GRU) {
        if (m->hidden == 0u || m->in_dim == 0u) return PICO_ERR_FORMAT;
        m->w_ih = find_tensor(m, "w_ih");
        m->w_hh = find_tensor(m, "w_hh");
        m->b_ih = find_tensor(m, "b_ih");
        m->b_hh = find_tensor(m, "b_hh");
        if (!m->w_ih || !m->w_hh || !m->b_ih || !m->b_hh) return PICO_ERR_FORMAT;
        uint32_t H = m->hidden;
        if (m->w_ih->rows != 3u * H || m->w_ih->cols != m->in_dim) return PICO_ERR_FORMAT;
        if (m->w_hh->rows != 3u * H || m->w_hh->cols != H)         return PICO_ERR_FORMAT;
        if (m->b_ih->rows != 1u     || m->b_ih->cols != 3u * H)    return PICO_ERR_FORMAT;
        if (m->b_hh->rows != 1u     || m->b_hh->cols != 3u * H)    return PICO_ERR_FORMAT;
        if (m->head_w->cols != H)                                  return PICO_ERR_FORMAT;
    } else if (m->kind == PICO_KIND_CONNECTOME) {
        if (m->regions == 0u || m->region_size == 0u || m->in_dim == 0u) return PICO_ERR_FORMAT;
        uint32_t R = m->regions, Hr = m->region_size;
        /* Reject overflowing region products. Valid models are unaffected: w_in has
         * 2*N rows and is itself capped at PICO_MAX_DIM rows by the shape parser. */
        if ((uint64_t)R * (uint64_t)Hr > (uint64_t)PICO_MAX_DIM) return PICO_ERR_FORMAT;
        uint32_t N = R * Hr;
        for (uint32_t k = 0; k < m->n_edges; k++) {
            if (m->edges[k].dst >= R || m->edges[k].src >= R) return PICO_ERR_FORMAT;
        }
        m->w_in = find_tensor(m, "w_in");
        m->b_in = find_tensor(m, "b_in");
        if (!m->w_in || !m->b_in) return PICO_ERR_FORMAT;
        if (m->w_in->rows != 2u * N || m->w_in->cols != m->in_dim) return PICO_ERR_FORMAT;
        if (m->b_in->rows != 1u     || m->b_in->cols != 2u * N)    return PICO_ERR_FORMAT;
        if (m->head_w->cols != Hr)                                 return PICO_ERR_FORMAT;

        if (m->n_edges > 0) {
            m->blk = (const pico_tensor_t **)calloc(m->n_edges, sizeof(pico_tensor_t *));
            if (!m->blk) return PICO_ERR_NOMEM;
            for (uint32_t k = 0; k < m->n_edges; k++) {
                char bname[32];
                snprintf(bname, sizeof(bname), "blk%u", k);
                const pico_tensor_t *bt = find_tensor(m, bname);
                if (!bt || bt->rows != 2u * Hr || bt->cols != Hr) return PICO_ERR_FORMAT;
                m->blk[k] = bt;
            }
        }
    } else {
        return PICO_ERR_UNSUPPORTED;
    }

    return PICO_OK;
}

pico_status_t pico_load_buffer(const uint8_t *buf, size_t len,
                               pico_mode_t mode, int verify_sha256,
                               pico_model_t *out) {
    if (!buf || !out) return PICO_ERR_ARG;
    memset(out, 0, sizeof(*out));
    out->mode = mode;
    out->file_bytes = len;

    if (len < 12u + 32u) return PICO_ERR_FORMAT;
    if (buf[0] != PICO_MAGIC_0 || buf[1] != PICO_MAGIC_1 ||
        buf[2] != PICO_MAGIC_2 || buf[3] != PICO_MAGIC_3) {
        return PICO_ERR_FORMAT;
    }

    uint16_t ver = read_u16_le(buf + 4);
    uint32_t hlen = read_u32_le(buf + 8);
    if (ver != PICO_VERSION) return PICO_ERR_UNSUPPORTED;
    if (hlen > PICO_MAX_HEADER || (size_t)12u + (size_t)hlen > len - 32u) {
        return PICO_ERR_FORMAT;
    }

    /* SHA-256 verification of all bytes preceding trailing 32-byte digest */
    uint8_t digest[32];
    pico_sha256(buf, len - 32u, digest);
    memcpy(out->sha256, buf + len - 32u, 32u);
    if (verify_sha256 && memcmp(digest, buf + len - 32u, 32u) != 0) {
        return PICO_ERR_CHECKSUM;
    }

    /* Parse JSON header */
    js_cur_t cur;
    cur.p = (const char *)(buf + 12u);
    cur.end = (const char *)(buf + 12u + hlen);
    cur.depth = 0;

    parsed_tensor_desc_t *descs = NULL;
    uint32_t n_descs = 0, cap_descs = 0;
    int has_model = 0, has_kind = 0, has_tensors = 0;
    pico_status_t st = PICO_ERR_FORMAT;

    if (!js_consume(&cur, '{')) goto fail;
    if (!js_consume(&cur, '}')) {
        for (;;) {
            char key[32];
            if (!js_parse_string(&cur, key, sizeof(key))) goto fail;
            if (!js_consume(&cur, ':')) goto fail;
            if (strcmp(key, "model") == 0) {
                if (!parse_model_obj(&cur, out, &has_kind)) goto fail;
                has_model = 1;
            } else if (strcmp(key, "tensors") == 0) {
                if (!js_consume(&cur, '[')) goto fail;
                has_tensors = 1;
                if (!js_consume(&cur, ']')) {
                    for (;;) {
                        if (n_descs == cap_descs) {
                            cap_descs = cap_descs ? cap_descs * 2u : 16u;
                            parsed_tensor_desc_t *nd = (parsed_tensor_desc_t *)realloc(
                                descs, cap_descs * sizeof(parsed_tensor_desc_t));
                            if (!nd) { st = PICO_ERR_NOMEM; goto fail; }
                            descs = nd;
                        }
                        if (!parse_tensor_desc(&cur, &descs[n_descs])) goto fail;
                        n_descs++;
                        if (js_consume(&cur, ',')) continue;
                        if (js_consume(&cur, ']')) break;
                        goto fail;
                    }
                }
            } else if (strcmp(key, "meta") == 0) {
                if (!parse_meta_obj(&cur, out)) goto fail;
            } else {
                if (!js_skip_value(&cur)) goto fail;
            }
            if (js_consume(&cur, ',')) continue;
            if (js_consume(&cur, '}')) break;
            goto fail;
        }
    }
    js_ws(&cur);
    if (cur.p != cur.end || !has_model || !has_kind || !has_tensors || n_descs == 0) {
        goto fail;
    }

    size_t p0 = ((12u + (size_t)hlen + 7u) / 8u) * 8u;
    if (p0 > len - 32u) goto fail;
    size_t plen = (len - 32u) - p0;
    const uint8_t *payload = buf + p0;

    out->tensors = (pico_tensor_t *)calloc(n_descs, sizeof(pico_tensor_t));
    if (!out->tensors) { st = PICO_ERR_NOMEM; goto fail; }
    out->n_tensors = n_descs;

    for (uint32_t i = 0; i < n_descs; i++) {
        st = decode_tensor(payload, plen, &descs[i], mode, &out->tensors[i]);
        if (st != PICO_OK) goto fail;
    }

    free(descs);
    descs = NULL;

    st = bind_model_tensors(out);
    if (st != PICO_OK) goto fail;
    return PICO_OK;

fail:
    free(descs);
    pico_model_free(out);
    return st;
}

pico_status_t pico_load_file(const char *path,
                             pico_mode_t mode, int verify_sha256,
                             pico_model_t *out) {
    if (!path || !out) return PICO_ERR_ARG;
    FILE *fp = fopen(path, "rb");
    if (!fp) return PICO_ERR_IO;

    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return PICO_ERR_IO; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return PICO_ERR_IO; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return PICO_ERR_IO; }

    size_t len = (size_t)sz;
    uint8_t *buf = (uint8_t *)malloc(len ? len : 1u);
    if (!buf) { fclose(fp); return PICO_ERR_NOMEM; }

    if (len > 0 && fread(buf, 1, len, fp) != len) {
        free(buf);
        fclose(fp);
        return PICO_ERR_IO;
    }
    fclose(fp);

    pico_status_t st = pico_load_buffer(buf, len, mode, verify_sha256, out);
    free(buf);
    return st;
}

void pico_model_free(pico_model_t *m) {
    if (!m) return;
    if (m->tensors) {
        for (uint32_t i = 0; i < m->n_tensors; i++) {
            free(m->tensors[i].f32);
            free(m->tensors[i].raw);
            free(m->tensors[i].scales);
        }
        free(m->tensors);
    }
    free(m->edges);
    free((void *)m->blk);
    memset(m, 0, sizeof(*m));
}

uint32_t pico_model_in_dim(const pico_model_t *m) {
    return m ? m->in_dim : 0u;
}

uint32_t pico_model_out_dim(const pico_model_t *m) {
    return m ? m->out_dim : 0u;
}

size_t pico_model_weight_bytes(const pico_model_t *m) {
    if (!m) return 0;
    size_t total = 0;
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        const pico_tensor_t *t = &m->tensors[i];
        if (t->f32)    total += (size_t)t->rows * (size_t)t->cols * sizeof(float);
        if (t->raw)    total += t->raw_nbytes;
        if (t->scales) total += (size_t)t->rows * sizeof(float);
    }
    return total;
}

/* =========================================================================
 * 5. Matvec Kernels (FP32 & On-the-Fly Packed i4/i8/f16)
 * ========================================================================= */

/* Branchless signed 4-bit nibble decode: [0..7]->[0..7], [8..15]->[-8..-1] */
static int8_t i4_to_i8(unsigned nib) {
    return (int8_t)(((int)(nib ^ 8u)) - 8);
}

static float dot_f32(const float * restrict wr, const float * restrict x, uint32_t cols) {
    float acc = 0.0f;
    for (uint32_t c = 0; c < cols; c++) {
        acc += wr[c] * x[c];
    }
    return acc;
}

static float dot_i8(const int8_t * restrict wr, const float * restrict x, uint32_t cols) {
    float acc = 0.0f;
    for (uint32_t c = 0; c < cols; c++) {
        acc += (float)wr[c] * x[c];
    }
    return acc;
}

/* Unpacks 32 packed bytes (64 INT4 weights) at a time into L1 stack buffer so
 * GCC/Clang auto-vectorizes the int8->f32 FMA reduction cleanly for any width. */
static float dot_i4_pairs(const uint8_t * restrict rp, const float * restrict x, uint32_t pairs) {
    int8_t tmp[64];
    float acc = 0.0f;
    uint32_t b = 0;
    while (b < pairs) {
        uint32_t chunk = pairs - b;
        if (chunk > 32u) chunk = 32u;
        for (uint32_t j = 0; j < chunk; j++) {
            uint8_t byte = rp[b + j];
            tmp[2u * j]      = i4_to_i8(byte & 0x0Fu);
            tmp[2u * j + 1u] = i4_to_i8(byte >> 4);
        }
        const float * restrict xp = x + ((size_t)b << 1);
        uint32_t n = chunk << 1;
        for (uint32_t c = 0; c < n; c++) {
            acc += (float)tmp[c] * xp[c];
        }
        b += chunk;
    }
    return acc;
}

static void matvec_slice(const pico_tensor_t *W, const float * restrict x,
                         const float * restrict bias, float * restrict y,
                         uint32_t row_start, uint32_t row_count,
                         int accumulate) {
    uint32_t cols = W->cols;

    if (W->f32 != NULL) {
        for (uint32_t i = 0; i < row_count; i++) {
            uint32_t r = row_start + i;
            float acc = dot_f32(W->f32 + (size_t)r * cols, x, cols)
                      + (bias ? bias[i] : 0.0f);
            if (accumulate) y[i] += acc;
            else            y[i] = acc;
        }
        return;
    }

    if (W->dtype == PICO_DTYPE_I4) {
        const uint8_t *raw = W->raw;
        const float *scales = W->scales;

        if ((cols & 1u) == 0u) {
            /* Fast path: even cols -> every row starts on a byte boundary */
            uint32_t half_cols = cols >> 1;
            for (uint32_t i = 0; i < row_count; i++) {
                uint32_t r = row_start + i;
                float acc = dot_i4_pairs(raw + (size_t)r * half_cols, x, half_cols);
                float val = acc * scales[r] + (bias ? bias[i] : 0.0f);
                if (accumulate) y[i] += val;
                else            y[i] = val;
            }
        } else {
            /* Exact odd-col path matching row-major flattened pack_i4 */
            for (uint32_t i = 0; i < row_count; i++) {
                uint32_t r = row_start + i;
                size_t base = (size_t)r * cols;
                float acc = 0.0f;

                if (base & 1u) {
                    acc = (float)i4_to_i8(raw[base >> 1] >> 4) * x[0]
                        + dot_i4_pairs(raw + ((base + 1u) >> 1), x + 1u, (cols - 1u) >> 1);
                } else {
                    const uint8_t *rp = raw + (base >> 1);
                    uint32_t pairs = cols >> 1;
                    acc = dot_i4_pairs(rp, x, pairs)
                        + (float)i4_to_i8(rp[pairs] & 0x0Fu) * x[cols - 1u];
                }

                float val = acc * scales[r] + (bias ? bias[i] : 0.0f);
                if (accumulate) y[i] += val;
                else            y[i] = val;
            }
        }
    } else if (W->dtype == PICO_DTYPE_I8) {
        const int8_t *raw = (const int8_t *)W->raw;
        const float *scales = W->scales;
        for (uint32_t i = 0; i < row_count; i++) {
            uint32_t r = row_start + i;
            float acc = dot_i8(raw + (size_t)r * cols, x, cols);
            float val = acc * scales[r] + (bias ? bias[i] : 0.0f);
            if (accumulate) y[i] += val;
            else            y[i] = val;
        }
    } else if (W->dtype == PICO_DTYPE_F16) {
        const uint8_t *raw = W->raw;
        for (uint32_t i = 0; i < row_count; i++) {
            uint32_t r = row_start + i;
            const uint8_t *rp = raw + (size_t)r * cols * 2u;
            float acc = bias ? bias[i] : 0.0f;
            for (uint32_t c = 0; c < cols; c++) {
                acc += pico_f16_to_f32(read_u16_le(rp + (size_t)c * 2u)) * x[c];
            }
            if (accumulate) y[i] += acc;
            else            y[i] = acc;
        }
    }
}

static double sigmoid_d(double x) {
    return 1.0 / (1.0 + exp(-x));
}

/* =========================================================================
 * 6. Agent Lifecycle & Streaming Step
 * ========================================================================= */

pico_status_t pico_agent_init(pico_agent_t *ag, const pico_model_t *m) {
    if (!ag || !m) return PICO_ERR_ARG;
    memset(ag, 0, sizeof(*ag));
    ag->model = m;

    size_t scratch_len;
    if (m->kind == PICO_KIND_GRU) {
        ag->state_dim = m->hidden;
        scratch_len = (size_t)m->hidden * 3u;
    } else {
        ag->state_dim = m->regions * m->region_size;
        scratch_len = (size_t)ag->state_dim * 2u;
    }

    ag->h      = (float *)calloc(ag->state_dim, sizeof(float));
    ag->buf_a  = (float *)malloc(scratch_len * sizeof(float));
    ag->buf_b  = (float *)malloc(scratch_len * sizeof(float));
    ag->logits = (float *)calloc(m->out_dim, sizeof(float));

    if (!ag->h || !ag->buf_a || !ag->buf_b || !ag->logits) {
        pico_agent_free(ag);
        return PICO_ERR_NOMEM;
    }
    return PICO_OK;
}

void pico_agent_reset(pico_agent_t *ag) {
    if (!ag || !ag->h) return;
    memset(ag->h, 0, (size_t)ag->state_dim * sizeof(float));
}

int pico_agent_step(pico_agent_t *ag, const float *obs, float *logits_out) {
    if (!ag || !ag->model || !ag->h || !obs) return -1;
    const pico_model_t *m = ag->model;
    const float *out_vec = NULL;

    if (m->kind == PICO_KIND_GRU) {
        uint32_t H = m->hidden;
        float *gi = ag->buf_a;
        float *gh = ag->buf_b;

        matvec_slice(m->w_ih, obs,   m->b_ih->f32, gi, 0, 3u * H, 0);
        matvec_slice(m->w_hh, ag->h, m->b_hh->f32, gh, 0, 3u * H, 0);

        for (uint32_t i = 0; i < H; i++) {
            double r = sigmoid_d((double)gi[i] + (double)gh[i]);
            double z = sigmoid_d((double)gi[H + i] + (double)gh[H + i]);
            double n = tanh((double)gi[2u * H + i] + r * (double)gh[2u * H + i]);
            ag->h[i] = (float)((1.0 - z) * n + z * (double)ag->h[i]);
        }
        out_vec = ag->h;
    } else {
        uint32_t R = m->regions;
        uint32_t Hr = m->region_size;
        uint32_t N = R * Hr;
        float *xi = ag->buf_a;
        float *zc = ag->buf_b;
        float *zg = ag->buf_b + N;

        matvec_slice(m->w_in, obs, m->b_in->f32, xi, 0, 2u * N, 0);
        memset(ag->buf_b, 0, (size_t)(2u * N) * sizeof(float));

        for (uint32_t k = 0; k < m->n_edges; k++) {
            uint32_t d = m->edges[k].dst;
            uint32_t s = m->edges[k].src;
            const float *hs = ag->h + (size_t)s * Hr;
            matvec_slice(m->blk[k], hs, NULL, zc + (size_t)d * Hr, 0,  Hr, 1);
            matvec_slice(m->blk[k], hs, NULL, zg + (size_t)d * Hr, Hr, Hr, 1);
        }

        for (uint32_t i = 0; i < N; i++) {
            double g = sigmoid_d((double)xi[N + i] + (double)zg[i]);
            ag->h[i] = (float)((1.0 - g) * (double)ag->h[i] + g * tanh((double)xi[i] + (double)zc[i]));
        }
        out_vec = ag->h + (size_t)(R - 1u) * Hr;
    }

    matvec_slice(m->head_w, out_vec, m->head_b->f32, ag->logits, 0, m->out_dim, 0);

    int best = 0;
    float best_v = ag->logits[0];
    for (uint32_t i = 1; i < m->out_dim; i++) {
        if (ag->logits[i] > best_v) {
            best_v = ag->logits[i];
            best = (int)i;
        }
    }

    if (logits_out) {
        memcpy(logits_out, ag->logits, (size_t)m->out_dim * sizeof(float));
    }
    return best;
}

pico_status_t pico_agent_run_sequence(pico_agent_t *ag, const float *obs, size_t n_steps,
                                     int *actions_out, float *logits_out) {
    if (!ag || !ag->model || !ag->h) return PICO_ERR_ARG;
    if (n_steps == 0) return PICO_OK;

    size_t in_dim = ag->model->in_dim;
    size_t out_dim = ag->model->out_dim;
    if (!obs || in_dim == 0 || out_dim == 0 ||
        n_steps > SIZE_MAX / sizeof(float) / in_dim ||
        (logits_out && n_steps > SIZE_MAX / sizeof(float) / out_dim) ||
        (actions_out && n_steps > SIZE_MAX / sizeof(*actions_out))) {
        return PICO_ERR_ARG;
    }

    for (size_t step = 0; step < n_steps; step++) {
        float *logits = logits_out ? logits_out + step * out_dim : NULL;
        int action = pico_agent_step(ag, obs + step * in_dim, logits);
        if (actions_out) actions_out[step] = action;
    }
    return PICO_OK;
}

void pico_agent_free(pico_agent_t *ag) {
    if (!ag) return;
    free(ag->h);
    free(ag->buf_a);
    free(ag->buf_b);
    free(ag->logits);
    memset(ag, 0, sizeof(*ag));
}

size_t pico_agent_state_bytes(const pico_agent_t *ag) {
    if (!ag || !ag->model) return 0;
    size_t scratch_len = (ag->model->kind == PICO_KIND_GRU)
        ? (size_t)ag->model->hidden * 3u
        : (size_t)ag->state_dim * 2u;
    return ((size_t)ag->state_dim + 2u * scratch_len + (size_t)ag->model->out_dim) * sizeof(float);
}

size_t pico_agent_state_dim(const pico_agent_t *ag) {
    return ag ? (size_t)ag->state_dim : 0u;
}

pico_status_t pico_agent_get_state(const pico_agent_t *ag, float *out, size_t n) {
    if (!ag || !ag->h || !out || n != (size_t)ag->state_dim) return PICO_ERR_ARG;
    memcpy(out, ag->h, n * sizeof(float));
    return PICO_OK;
}

pico_status_t pico_agent_set_state(pico_agent_t *ag, const float *in, size_t n) {
    if (!ag || !ag->h || !in || n != (size_t)ag->state_dim) return PICO_ERR_ARG;
    memcpy(ag->h, in, n * sizeof(float));
    return PICO_OK;
}

const char *pico_version_string(void) {
    return PICO_RUNTIME_VERSION_STRING;
}
