/*
 * pico_cli.c — Inspector, trace parity verifier, benchmark & self-test CLI
 *              for the zero-dependency C99 .pico v1 runtime.
 *
 * Usage:
 *   pico_cli info     <model.pico> [--packed]
 *   pico_cli verify   <model.pico> <trace.bin> [--packed] [--tol 1e-5]
 *   pico_cli bench    <model.pico> [--packed] [--iters 20000]
 *   pico_cli selftest <model.pico>
 *   pico_cli run      <model.pico> [--packed] [--actions-only]
 *                     [--load-state f] [--save-state f]   (obs floats on stdin)
 *   pico_cli --version
 *
 * SPDX-License-Identifier: MIT
 */

#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
/* Expose clock_gettime/CLOCK_MONOTONIC under strict -std=c99 on glibc/musl.
 * Omitted on Apple because defining _POSIX_C_SOURCE hides rusage.ru_maxrss. */
#define _POSIX_C_SOURCE 200809L
#endif

#include "pico_runtime.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2
#endif
#include <psapi.h>

static double now_sec(void) {
    LARGE_INTEGER freq, counter;
    if (!QueryPerformanceFrequency(&freq) || freq.QuadPart == 0) return 0.0;
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)freq.QuadPart;
}

static long peak_rss_kb(void) {
    PROCESS_MEMORY_COUNTERS pmc;
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return -1;
    return (long)(pmc.PeakWorkingSetSize / 1024u);
}
#else
#include <sys/resource.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static long peak_rss_kb(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return -1;
#ifdef __APPLE__
    return (long)(ru.ru_maxrss / 1024L); /* macOS: bytes -> KiB */
#else
    return ru.ru_maxrss;                 /* Linux: KiB */
#endif
}
#endif

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static float read_f32_le(const uint8_t *p) {
    uint32_t u = read_u32_le(p);
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void print_hex(const uint8_t *b, size_t n) {
    for (size_t i = 0; i < n; i++) printf("%02x", b[i]);
}

static int cmd_info(const char *path, pico_mode_t mode) {
    pico_model_t m;
    pico_status_t st = pico_load_file(path, mode, 1, &m);
    if (st != PICO_OK) {
        fprintf(stderr, "error: failed to load %s: %s\n", path, pico_strerror(st));
        return 1;
    }

    pico_agent_t ag;
    st = pico_agent_init(&ag, &m);
    if (st != PICO_OK) {
        fprintf(stderr, "error: failed to init agent: %s\n", pico_strerror(st));
        pico_model_free(&m);
        return 1;
    }

    printf("file:         %s (%zu bytes)\n", path, m.file_bytes);
    printf("sha256:       "); print_hex(m.sha256, 32); printf(" (verified)\n");
    printf("mode:         %s\n", mode == PICO_MODE_PACKED ? "packed (on-the-fly dequant)" : "fp32 (dequant at load)");
    if (m.kind == PICO_KIND_GRU) {
        printf("model:        gru (in_dim=%u, hidden=%u, out_dim=%u)\n",
               m.in_dim, m.hidden, m.out_dim);
    } else {
        printf("model:        connectome (in_dim=%u, regions=%u, region_size=%u, edges=%u, out_dim=%u)\n",
               m.in_dim, m.regions, m.region_size, m.n_edges, m.out_dim);
    }
    if (m.meta_name[0] || m.meta_tag[0]) {
        printf("meta:         name=%s tag=%s\n", m.meta_name, m.meta_tag);
    }
    printf("weight_ram:   %zu bytes (%.2f KB)\n",
           pico_model_weight_bytes(&m), (double)pico_model_weight_bytes(&m) / 1024.0);
    printf("state_ram:    %zu bytes (%.2f KB)\n",
           pico_agent_state_bytes(&ag), (double)pico_agent_state_bytes(&ag) / 1024.0);
    printf("tensors (%u):\n", m.n_tensors);
    for (uint32_t i = 0; i < m.n_tensors; i++) {
        const pico_tensor_t *t = &m.tensors[i];
        printf("  %-10s %-4s [%4u, %4u]  disk=%7zu B\n",
               t->name, pico_dtype_name(t->dtype), t->rows, t->cols, t->raw_nbytes);
    }

    pico_agent_free(&ag);
    pico_model_free(&m);
    return 0;
}

static int cmd_verify(const char *model_path, const char *trace_path,
                      pico_mode_t mode, double tol) {
    pico_model_t m;
    pico_status_t st = pico_load_file(model_path, mode, 1, &m);
    if (st != PICO_OK) {
        fprintf(stderr, "error: load model failed: %s\n", pico_strerror(st));
        return 1;
    }

    pico_agent_t ag;
    st = pico_agent_init(&ag, &m);
    if (st != PICO_OK) {
        fprintf(stderr, "error: agent init failed: %s\n", pico_strerror(st));
        pico_model_free(&m);
        return 1;
    }

    FILE *fp = fopen(trace_path, "rb");
    if (!fp) {
        fprintf(stderr, "error: cannot open trace %s\n", trace_path);
        pico_agent_free(&ag);
        pico_model_free(&m);
        return 1;
    }

    int rc = 1;
    uint8_t *sbuf = NULL;
    float *obs = NULL;
    float *logits = NULL;
    uint8_t hdr[16];
    if (fread(hdr, 1, 16, fp) != 16 || memcmp(hdr, "PTRC", 4) != 0) {
        fprintf(stderr, "error: invalid PTRC trace header\n");
        goto done;
    }

    uint32_t n_eps   = read_u32_le(hdr + 4);
    uint32_t in_dim  = read_u32_le(hdr + 8);
    uint32_t out_dim = read_u32_le(hdr + 12);
    if (in_dim != m.in_dim || out_dim != m.out_dim) {
        fprintf(stderr, "error: dim mismatch (trace %u->%u vs model %u->%u)\n",
                in_dim, out_dim, m.in_dim, m.out_dim);
        goto done;
    }

    size_t step_bytes = (size_t)(in_dim + out_dim) * 4u + 4u;
    sbuf = (uint8_t *)malloc(step_bytes);
    obs = (float *)malloc((size_t)in_dim * sizeof(float));
    logits = (float *)malloc((size_t)out_dim * sizeof(float));
    if (!sbuf || !obs || !logits) {
        fprintf(stderr, "error: out of memory\n");
        goto done;
    }

    uint64_t total_steps = 0;
    uint64_t action_matches = 0;
    double max_abs_err = 0.0;
    double sum_abs_err = 0.0;
    int mismatch_reported = 0;

    for (uint32_t ep = 0; ep < n_eps; ep++) {
        uint8_t eh[12];
        if (fread(eh, 1, sizeof(eh), fp) != sizeof(eh)) {
            fprintf(stderr, "error: could not read trace episode %u header\n", ep + 1u);
            goto done;
        }
        uint32_t n_steps = read_u32_le(eh + 4);
        pico_agent_reset(&ag);

        for (uint32_t s = 0; s < n_steps; s++) {
            if (fread(sbuf, 1, step_bytes, fp) != step_bytes) {
                fprintf(stderr, "error: could not read trace episode %u step %u\n",
                        ep + 1u, s + 1u);
                goto done;
            }
            for (uint32_t i = 0; i < in_dim; i++) {
                obs[i] = read_f32_le(sbuf + (size_t)i * 4u);
                if (!isfinite(obs[i])) {
                    fprintf(stderr, "error: non-finite observation %u at episode %u step %u\n",
                            i, ep + 1u, s + 1u);
                    goto done;
                }
            }
            uint32_t ref_act = read_u32_le(sbuf + (size_t)(in_dim + out_dim) * 4u);
            if (ref_act >= out_dim) {
                fprintf(stderr, "error: reference action %u out of range at episode %u step %u\n",
                        ref_act, ep + 1u, s + 1u);
                goto done;
            }

            int act = pico_agent_step(&ag, obs, logits);
            if ((uint32_t)act == ref_act) {
                action_matches++;
            } else if (!mismatch_reported) {
                fprintf(stderr, "mismatch at episode %u step %u: action %d, expected %u\n",
                        ep + 1u, s + 1u, act, ref_act);
                mismatch_reported = 1;
            }
            for (uint32_t j = 0; j < out_dim; j++) {
                float ref_l = read_f32_le(sbuf + (size_t)(in_dim + j) * 4u);
                if (!isfinite(ref_l)) {
                    fprintf(stderr, "error: non-finite reference logit %u at episode %u step %u\n",
                            j, ep + 1u, s + 1u);
                    goto done;
                }
                if (!isfinite(logits[j])) {
                    fprintf(stderr, "error: non-finite model logit %u at episode %u step %u\n",
                            j, ep + 1u, s + 1u);
                    rc = 2;
                    goto done;
                }
                double err = fabs((double)logits[j] - (double)ref_l);
                if (err > max_abs_err) max_abs_err = err;
                if (err > tol && !mismatch_reported) {
                    fprintf(stderr, "mismatch at episode %u step %u: logit %u error %.3e exceeds %.3e\n",
                            ep + 1u, s + 1u, j, err, tol);
                    mismatch_reported = 1;
                }
                sum_abs_err += err;
            }
            total_steps++;
        }
    }

    if (fgetc(fp) != EOF) {
        fprintf(stderr, "error: trailing data after last trace episode\n");
        goto done;
    }
    if (ferror(fp)) {
        fprintf(stderr, "error: could not read end of trace\n");
        goto done;
    }
    if (total_steps == 0) {
        fprintf(stderr, "error: trace contains no steps\n");
        goto done;
    }
    double mean_abs_err = sum_abs_err / ((double)total_steps * (double)out_dim);
    double act_pct = 100.0 * (double)action_matches / (double)total_steps;
    int pass = (action_matches == total_steps) && (max_abs_err <= tol);

    printf("mode:           %s\n", mode == PICO_MODE_PACKED ? "packed" : "fp32");
    printf("episodes:       %u\n", n_eps);
    printf("steps:          %llu\n", (unsigned long long)total_steps);
    printf("action_parity:  %llu/%llu (%.2f%%)\n",
           (unsigned long long)action_matches, (unsigned long long)total_steps, act_pct);
    printf("max_logit_err:  %.3e (tol %.1e)\n", max_abs_err, tol);
    printf("mean_logit_err: %.3e\n", mean_abs_err);
    printf("status:         %s\n", pass ? "PASS" : "FAIL");
    rc = pass ? 0 : 2;

done:
    free(sbuf);
    free(obs);
    free(logits);
    fclose(fp);
    pico_agent_free(&ag);
    pico_model_free(&m);
    return rc;
}

static int cmd_bench(const char *path, pico_mode_t mode, int iters) {
    pico_model_t m;
    double t0 = now_sec();
    pico_status_t st = pico_load_file(path, mode, 1, &m);
    double load_ms = (now_sec() - t0) * 1000.0;
    if (st != PICO_OK) {
        fprintf(stderr, "error: load failed: %s\n", pico_strerror(st));
        return 1;
    }

    pico_agent_t ag;
    st = pico_agent_init(&ag, &m);
    if (st != PICO_OK) {
        fprintf(stderr, "error: init failed: %s\n", pico_strerror(st));
        pico_model_free(&m);
        return 1;
    }

    float *obs = (float *)calloc(m.in_dim, sizeof(float));
    if (!obs) {
        pico_agent_free(&ag);
        pico_model_free(&m);
        return 1;
    }
    for (uint32_t i = 0; i < m.in_dim; i++) {
        obs[i] = 0.01f * (float)((i % 7u) + 1u);
    }

    pico_agent_reset(&ag);
    volatile int sink = 0;
    for (int i = 0; i < 200; i++) {
        sink += pico_agent_step(&ag, obs, NULL);
    }

    double b0 = now_sec();
    for (int i = 0; i < iters; i++) {
        sink += pico_agent_step(&ag, obs, NULL);
    }
    double elapsed = now_sec() - b0;
    double us_per_step = (elapsed * 1e6) / (double)iters;
    double steps_per_sec = (double)iters / elapsed;
    long rss = peak_rss_kb();

    printf("mode:           %s\n", mode == PICO_MODE_PACKED ? "packed" : "fp32");
    printf("file_bytes:     %zu B (%.2f KB)\n", m.file_bytes, (double)m.file_bytes / 1024.0);
    printf("weight_ram:     %zu B (%.2f KB)\n",
           pico_model_weight_bytes(&m), (double)pico_model_weight_bytes(&m) / 1024.0);
    printf("state_ram:      %zu B (%.2f KB)\n",
           pico_agent_state_bytes(&ag), (double)pico_agent_state_bytes(&ag) / 1024.0);
    printf("load_ms:        %.3f ms\n", load_ms);
    printf("iters:          %d\n", iters);
    printf("step_us_b1:     %.3f us/step (%.0f steps/sec)\n", us_per_step, steps_per_sec);
    printf("peak_rss_kb:    %ld KB (%.2f MB)\n", rss, (double)rss / 1024.0);
    printf("sink_checksum:  %d\n", (int)sink);

    free(obs);
    pico_agent_free(&ag);
    pico_model_free(&m);
    return 0;
}

/* ------------------------------------------------------------------------
 * run: stream observations from stdin (whitespace separated floats, in_dim per
 * step) and print "action logit0 logit1 ..." per step. Agent starts reset.
 * ------------------------------------------------------------------------ */

/* Agent state file: "PSTA" | u32 state_dim (LE) | state_dim x f32 (LE). */
static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static int save_agent_state(const pico_agent_t *ag, const char *path) {
    size_t dim = pico_agent_state_dim(ag);
    size_t nbytes = 8u + dim * 4u;
    uint8_t *buf = (uint8_t *)malloc(nbytes);
    float *sv = (float *)malloc(dim * sizeof(float));
    FILE *fp = NULL;
    int ok = 0;

    if (buf && sv && pico_agent_get_state(ag, sv, dim) == PICO_OK) {
        memcpy(buf, "PSTA", 4);
        write_u32_le(buf + 4, (uint32_t)dim);
        for (size_t i = 0; i < dim; i++) {
            uint32_t bits;
            memcpy(&bits, &sv[i], sizeof(bits));
            write_u32_le(buf + 8u + i * 4u, bits);
        }
        fp = fopen(path, "wb");
        if (fp) {
            ok = (fwrite(buf, 1, nbytes, fp) == nbytes);
            if (fclose(fp) != 0) ok = 0;
        }
    }
    free(buf);
    free(sv);
    if (!ok) fprintf(stderr, "error: failed to save state to %s\n", path);
    return ok ? 0 : 1;
}

static int load_agent_state(pico_agent_t *ag, const char *path) {
    size_t dim = pico_agent_state_dim(ag);
    size_t nbytes = 8u + dim * 4u;
    uint8_t *buf = (uint8_t *)malloc(nbytes + 1u);
    float *sv = (float *)malloc(dim * sizeof(float));
    FILE *fp = fopen(path, "rb");
    int ok = 0;

    if (!fp) {
        fprintf(stderr, "error: cannot open state file %s\n", path);
    } else if (!buf || !sv) {
        fprintf(stderr, "error: out of memory\n");
    } else {
        size_t got = fread(buf, 1, nbytes + 1u, fp);
        if (got != nbytes || memcmp(buf, "PSTA", 4) != 0 ||
            read_u32_le(buf + 4) != (uint32_t)dim) {
            fprintf(stderr, "error: %s is not a valid state file for this model (expected %zu floats)\n",
                    path, dim);
        } else {
            for (size_t i = 0; i < dim; i++) {
                sv[i] = read_f32_le(buf + 8u + i * 4u);
            }
            ok = (pico_agent_set_state(ag, sv, dim) == PICO_OK);
        }
    }
    if (fp) fclose(fp);
    free(buf);
    free(sv);
    return ok ? 0 : 1;
}

static int cmd_run(const char *model_path, pico_mode_t mode, int actions_only,
                   const char *load_state, const char *save_state) {
    pico_model_t m;
    pico_agent_t ag;
    pico_status_t st = pico_load_file(model_path, mode, 1, &m);
    if (st != PICO_OK) {
        fprintf(stderr, "error: failed to load %s: %s\n", model_path, pico_strerror(st));
        return 1;
    }
    st = pico_agent_init(&ag, &m);
    if (st != PICO_OK) {
        fprintf(stderr, "error: failed to init agent: %s\n", pico_strerror(st));
        pico_model_free(&m);
        return 1;
    }

    if (load_state && load_agent_state(&ag, load_state) != 0) {
        pico_agent_free(&ag);
        pico_model_free(&m);
        return 1;
    }

    float *obs = (float *)malloc((size_t)m.in_dim * sizeof(float));
    float *logits = (float *)malloc((size_t)m.out_dim * sizeof(float));
    int rc = 0;

    if (!obs || !logits) {
        fprintf(stderr, "error: out of memory\n");
        rc = 1;
    } else if (m.in_dim == 0u) {
        fprintf(stderr, "error: model has zero input dimension\n");
        rc = 1;
    } else {
        for (;;) {
            uint32_t i;
            int got = 1;
            for (i = 0; i < m.in_dim; i++) {
                got = scanf("%f", &obs[i]);
                if (got != 1) break;
            }
            if (i == m.in_dim) {
                int act = pico_agent_step(&ag, obs, logits);
                if (act < 0) {
                    fprintf(stderr, "error: agent step failed\n");
                    rc = 1;
                    break;
                }
                printf("%d", act);
                if (!actions_only) {
                    for (uint32_t j = 0; j < m.out_dim; j++) {
                        printf(" %.9g", (double)logits[j]);
                    }
                }
                putchar('\n');
                /* Flush per step so piped/streaming consumers get results immediately. */
                if (fflush(stdout) != 0) {
                    fprintf(stderr, "error: failed to write to stdout\n");
                    rc = 1;
                    break;
                }
                continue;
            }
            if (i == 0 && got == EOF) break; /* clean end of input */
            fprintf(stderr, "error: expected %u floats per step; malformed or truncated input\n",
                    m.in_dim);
            rc = 1;
            break;
        }
    }

    if (rc == 0 && save_state && save_agent_state(&ag, save_state) != 0) {
        rc = 1;
    }

    free(obs);
    free(logits);
    pico_agent_free(&ag);
    pico_model_free(&m);
    return rc;
}

/* ------------------------------------------------------------------------
 * selftest helpers
 * ------------------------------------------------------------------------ */

static uint32_t st_rng_next(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

/* Uniform float in [-1, 1) */
static float st_rng_unit(uint32_t *s) {
    return (float)(int32_t)(st_rng_next(s) >> 8) / 8388608.0f - 1.0f;
}

static int st_sha_check(const char *label, const uint8_t *msg, size_t len, const char *want_hex) {
    static const char hexd[] = "0123456789abcdef";
    uint8_t d[32];
    char got[65];
    pico_sha256(msg, len, d);
    for (int i = 0; i < 32; i++) {
        got[2 * i]     = hexd[d[i] >> 4];
        got[2 * i + 1] = hexd[d[i] & 0x0Fu];
    }
    got[64] = '\0';
    if (strcmp(got, want_hex) != 0) {
        fprintf(stderr, "FAIL: SHA-256 vector '%s': got %s\n", label, got);
        return 1;
    }
    return 0;
}

static int selftest_sha256_vectors(void) {
    static const char kTwoBlock[] = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    uint8_t *mil = (uint8_t *)malloc(1000000u);
    int rc = 0;
    if (!mil) {
        fprintf(stderr, "FAIL: out of memory (SHA-256 vectors)\n");
        return 1;
    }
    memset(mil, 'a', 1000000u);
    rc |= st_sha_check("empty", (const uint8_t *)"", 0u,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    rc |= st_sha_check("448-bit", (const uint8_t *)kTwoBlock, sizeof(kTwoBlock) - 1u,
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    rc |= st_sha_check("1M x 'a'", mil, 1000000u,
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    free(mil);
    if (rc) return 1;
    printf("[PASS] SHA-256 NIST vectors (empty, 448-bit two-block padding, 1,000,000 x 'a')\n");
    return 0;
}

/* Independent exact reference: value = (-1)^s * (e ? (1024+f) * 2^(e-25) : f * 2^-24) */
static int selftest_f16_exhaustive(void) {
    for (uint32_t h = 0; h <= 0xFFFFu; h++) {
        uint32_t s = h >> 15;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t f = h & 0x3FFu;
        float got = pico_f16_to_f32((uint16_t)h);
        uint32_t gb;
        int ok;
        memcpy(&gb, &got, sizeof(gb));
        if (e == 31u) {
            ok = (f == 0u) ? (gb == ((s << 31) | 0x7F800000u)) : (isnan(got) != 0);
        } else if (e == 0u && f == 0u) {
            ok = (gb == (s << 31)); /* +0 / -0 bit-exact */
        } else {
            float want = (e == 0u) ? ldexpf((float)f, -24)
                                   : ldexpf((float)(1024u + f), (int)e - 25);
            ok = (got == (s ? -want : want));
        }
        if (!ok) {
            fprintf(stderr, "FAIL: f16 decode mismatch for 0x%04x\n", (unsigned)h);
            return 1;
        }
    }
    printf("[PASS] IEEE-754 f16 -> f32 exhaustive check (all 65,536 encodings)\n");
    return 0;
}

static int selftest_api_contract(void) {
    pico_model_t m;
    pico_agent_t ag;
    uint8_t tiny[64];
    float f[1] = {0.0f};
    size_t n;

    memset(&m, 0, sizeof(m));
    memset(&ag, 0, sizeof(ag));
    memset(tiny, 0, sizeof(tiny));

    if (pico_load_buffer(NULL, 0u, PICO_MODE_FP32, 1, &m) != PICO_ERR_ARG ||
        pico_load_buffer(tiny, sizeof(tiny), PICO_MODE_FP32, 1, NULL) != PICO_ERR_ARG ||
        pico_load_file(NULL, PICO_MODE_FP32, 1, &m) != PICO_ERR_ARG ||
        pico_load_file("fixtures/__no_such_model__.pico", PICO_MODE_FP32, 1, &m) != PICO_ERR_IO ||
        pico_agent_init(NULL, &m) != PICO_ERR_ARG ||
        pico_agent_init(&ag, NULL) != PICO_ERR_ARG ||
        pico_agent_step(NULL, f, NULL) != -1 ||
        pico_agent_step(&ag, f, NULL) != -1 ||
        pico_agent_run_sequence(NULL, f, 1u, NULL, NULL) != PICO_ERR_ARG ||
        pico_agent_run_sequence(&ag, NULL, 0u, NULL, NULL) != PICO_ERR_ARG ||
        pico_agent_get_state(NULL, f, 1u) != PICO_ERR_ARG ||
        pico_agent_set_state(NULL, f, 1u) != PICO_ERR_ARG ||
        pico_agent_state_dim(NULL) != 0u ||
        pico_model_weight_bytes(NULL) != 0u ||
        pico_agent_state_bytes(NULL) != 0u ||
        pico_model_in_dim(NULL) != 0u ||
        pico_model_out_dim(NULL) != 0u ||
        pico_strerror(PICO_ERR_NOMEM) == NULL ||
        pico_version_string() == NULL) {
        fprintf(stderr, "FAIL: API argument-validation contract\n");
        return 1;
    }

    pico_model_free(NULL);
    pico_agent_free(NULL);
    pico_agent_reset(NULL);

    for (n = 0; n < sizeof(tiny); n++) {
        if (pico_load_buffer(tiny, n, PICO_MODE_FP32, 0, &m) == PICO_OK ||
            pico_load_buffer(tiny, n, PICO_MODE_PACKED, 1, &m) == PICO_OK) {
            fprintf(stderr, "FAIL: short buffer (%zu bytes) not rejected\n", n);
            return 1;
        }
    }

    memcpy(tiny, "PICO", 4);
    tiny[4] = 2u; /* unsupported format version */
    if (pico_load_buffer(tiny, sizeof(tiny), PICO_MODE_FP32, 0, &m) != PICO_ERR_UNSUPPORTED) {
        fprintf(stderr, "FAIL: unsupported version not reported\n");
        return 1;
    }
    tiny[4] = 1u;
    tiny[8] = tiny[9] = tiny[10] = tiny[11] = 0xFFu; /* absurd header length */
    if (pico_load_buffer(tiny, sizeof(tiny), PICO_MODE_FP32, 0, &m) != PICO_ERR_FORMAT) {
        fprintf(stderr, "FAIL: oversized header length not rejected\n");
        return 1;
    }

    printf("[PASS] API contract (NULL args, short buffers, bad version, bad header length)\n");
    return 0;
}

#define ST_STEPS 16u
#define ST_HALF   8u

static int selftest_sequence(pico_agent_t *ag, const float *obs,
                             const int *ref_actions, const float *ref_logits,
                             float *logits, float *final_state) {
    size_t nin = ag->model->in_dim;
    size_t nout = ag->model->out_dim;
    size_t state_bytes = pico_agent_state_dim(ag) * sizeof(float);
    int actions[ST_STEPS];

    memcpy(final_state, ag->h, state_bytes);
    for (size_t i = 0; i < ST_STEPS; i++) actions[i] = -1;
    for (size_t i = 0; i < ST_STEPS * nout; i++) logits[i] = 123.0f;
    if (pico_agent_run_sequence(ag, NULL, 0u, NULL, NULL) != PICO_OK ||
        pico_agent_run_sequence(ag, NULL, 1u, actions, logits) != PICO_ERR_ARG ||
        pico_agent_run_sequence(ag, obs, SIZE_MAX, actions, logits) != PICO_ERR_ARG ||
        actions[0] != -1 || logits[0] != 123.0f ||
        memcmp(ag->h, final_state, state_bytes) != 0) {
        fprintf(stderr, "FAIL: empty or invalid sequence changed state or outputs\n");
        return 1;
    }

    pico_agent_reset(ag);
    if (pico_agent_run_sequence(ag, obs, ST_STEPS, actions, logits) != PICO_OK ||
        memcmp(logits, ref_logits, ST_STEPS * nout * sizeof(float)) != 0 ||
        memcmp(ag->h, final_state, state_bytes) != 0) {
        fprintf(stderr, "FAIL: full sequence differs from single-step inference\n");
        return 1;
    }
    for (size_t i = 0; i < ST_STEPS; i++) {
        if (actions[i] != ref_actions[i]) {
            fprintf(stderr, "FAIL: full sequence produced a different action at step %zu\n", i);
            return 1;
        }
        actions[i] = -1;
    }

    pico_agent_reset(ag);
    if (pico_agent_run_sequence(ag, obs, ST_HALF, actions, NULL) != PICO_OK ||
        pico_agent_run_sequence(ag, obs + ST_HALF * nin, ST_STEPS - ST_HALF,
                                NULL, logits) != PICO_OK ||
        memcmp(logits, ref_logits + ST_HALF * nout,
               (ST_STEPS - ST_HALF) * nout * sizeof(float)) != 0 ||
        memcmp(ag->h, final_state, state_bytes) != 0) {
        fprintf(stderr, "FAIL: chunked sequence differs from single-step inference\n");
        return 1;
    }
    for (size_t i = 0; i < ST_HALF; i++) {
        if (actions[i] != ref_actions[i]) {
            fprintf(stderr, "FAIL: chunked sequence produced a different action at step %zu\n", i);
            return 1;
        }
    }

    pico_agent_reset(ag);
    if (pico_agent_run_sequence(ag, obs, ST_STEPS, NULL, NULL) != PICO_OK ||
        memcmp(ag->h, final_state, state_bytes) != 0) {
        fprintf(stderr, "FAIL: sequence without outputs produced a different final state\n");
        return 1;
    }
    return 0;
}

/* FP32 vs PACKED agreement, deterministic reset, state snapshot/restore. */
static int selftest_agent_behaviour(const uint8_t *buf, size_t len) {
    pico_model_t mf, mp;
    pico_agent_t af, ap;
    float *obs = NULL, *la = NULL, *lb = NULL, *lp = NULL, *snap = NULL;
    int af_actions[ST_STEPS], ap_actions[ST_STEPS];
    uint32_t rng = 0xC0FFEE01u;
    size_t nin, nout, sd, i, s;
    int rc = 1;

    memset(&mf, 0, sizeof(mf));
    memset(&mp, 0, sizeof(mp));
    memset(&af, 0, sizeof(af));
    memset(&ap, 0, sizeof(ap));

    if (pico_load_buffer(buf, len, PICO_MODE_FP32, 1, &mf) != PICO_OK ||
        pico_load_buffer(buf, len, PICO_MODE_PACKED, 1, &mp) != PICO_OK ||
        pico_agent_init(&af, &mf) != PICO_OK ||
        pico_agent_init(&ap, &mp) != PICO_OK) {
        fprintf(stderr, "FAIL: could not load model/agents in both modes\n");
        goto done;
    }

    if (pico_model_in_dim(&mf) != mf.in_dim || pico_model_out_dim(&mf) != mf.out_dim ||
        pico_agent_state_dim(&af) != (size_t)af.state_dim) {
        fprintf(stderr, "FAIL: dimension accessors disagree with model/agent fields\n");
        goto done;
    }

    nin = mf.in_dim;
    nout = mf.out_dim;
    sd = af.state_dim;
    obs  = (float *)malloc(ST_STEPS * nin * sizeof(float));
    la   = (float *)malloc(ST_STEPS * nout * sizeof(float));
    lb   = (float *)malloc(ST_STEPS * nout * sizeof(float));
    lp   = (float *)malloc(ST_STEPS * nout * sizeof(float));
    snap = (float *)malloc(sd * sizeof(float));
    if (!obs || !la || !lb || !lp || !snap) {
        fprintf(stderr, "FAIL: out of memory (agent behaviour test)\n");
        goto done;
    }
    for (i = 0; i < ST_STEPS * nin; i++) obs[i] = st_rng_unit(&rng);

    /* 1. FP32 and PACKED must agree (loose tolerance; exact parity is checked by `verify`) */
    pico_agent_reset(&af);
    pico_agent_reset(&ap);
    for (s = 0; s < ST_STEPS; s++) {
        af_actions[s] = pico_agent_step(&af, obs + s * nin, la + s * nout);
        ap_actions[s] = pico_agent_step(&ap, obs + s * nin, lp + s * nout);
    }
    for (i = 0; i < ST_STEPS * nout; i++) {
        double err = fabs((double)la[i] - (double)lp[i]);
        double tol = 1e-3 * (1.0 + fabs((double)la[i]));
        if (!(err <= tol)) {
            fprintf(stderr, "FAIL: fp32/packed logits diverge at %zu (%g vs %g)\n",
                    i, (double)la[i], (double)lp[i]);
            goto done;
        }
    }

    if (selftest_sequence(&af, obs, af_actions, la, lb, snap) ||
        selftest_sequence(&ap, obs, ap_actions, lp, lb, snap)) {
        goto done;
    }
    printf("[PASS] Sequence inference (bit-exact actions, logits and state in both modes)\n");

    /* 2. reset must restore a bit-exact deterministic trajectory */
    pico_agent_reset(&af);
    for (s = 0; s < ST_STEPS; s++) {
        (void)pico_agent_step(&af, obs + s * nin, lb + s * nout);
    }
    if (memcmp(la, lb, ST_STEPS * nout * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: trajectory not deterministic after reset\n");
        goto done;
    }

    /* 3. snapshot at step ST_HALF, continue, wipe, restore, replay: bit-exact tail */
    pico_agent_reset(&af);
    for (s = 0; s < ST_HALF; s++) {
        (void)pico_agent_step(&af, obs + s * nin, lb + s * nout);
    }
    if (pico_agent_get_state(&af, snap, sd) != PICO_OK) {
        fprintf(stderr, "FAIL: pico_agent_get_state\n");
        goto done;
    }
    for (s = ST_HALF; s < ST_STEPS; s++) {
        (void)pico_agent_step(&af, obs + s * nin, lb + s * nout);
    }
    pico_agent_reset(&af);
    if (pico_agent_set_state(&af, snap, sd) != PICO_OK) {
        fprintf(stderr, "FAIL: pico_agent_set_state\n");
        goto done;
    }
    for (s = ST_HALF; s < ST_STEPS; s++) {
        (void)pico_agent_step(&af, obs + s * nin, lp + s * nout);
    }
    if (memcmp(lb + ST_HALF * nout, lp + ST_HALF * nout, ST_HALF * nout * sizeof(float)) != 0 ||
        memcmp(la + ST_HALF * nout, lp + ST_HALF * nout, ST_HALF * nout * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL: state snapshot/restore did not reproduce trajectory\n");
        goto done;
    }
    if (pico_agent_get_state(&af, snap, sd + 1u) != PICO_ERR_ARG ||
        pico_agent_set_state(&af, snap, sd - 1u) != PICO_ERR_ARG) {
        fprintf(stderr, "FAIL: wrong-sized state not rejected\n");
        goto done;
    }

    printf("[PASS] Agent behaviour (FP32/PACKED agreement, deterministic reset, state snapshot/restore)\n");
    rc = 0;

done:
    free(obs);
    free(la);
    free(lb);
    free(lp);
    free(snap);
    pico_agent_free(&af);
    pico_agent_free(&ap);
    pico_model_free(&mf);
    pico_model_free(&mp);
    return rc;
}

/* Truncations must always be rejected; random header/payload mutations (checksum
 * check disabled) must never crash the loader, nor a step on any accepted model. */
static int selftest_loader_robustness(const uint8_t *buf, size_t len) {
    uint32_t rng = 0x2545F491u;
    uint8_t *tmp = NULL;
    size_t i, body, hend;
    pico_model_t m;
    pico_status_t st;
    int rc = 1;

    if (len < 44u) {
        fprintf(stderr, "FAIL: model too small for robustness test\n");
        return 1;
    }
    tmp = (uint8_t *)malloc(len);
    if (!tmp) {
        fprintf(stderr, "FAIL: out of memory (robustness test)\n");
        return 1;
    }
    memcpy(tmp, buf, len);
    body = len - 32u;
    hend = (size_t)12u + (size_t)read_u32_le(buf + 8);
    if (hend > body) hend = body;

    for (i = 0; i < 403u; i++) {
        size_t n;
        if (i < 100u)       n = i;
        else if (i < 400u)  n = ((len - 1u) / 300u) * (i - 100u);
        else if (i == 400u) n = len - 1u;
        else if (i == 401u) n = len - 32u;
        else                n = len - 33u;
        if (n >= len) n = len - 1u;
        st = pico_load_buffer(tmp, n, (i & 1u) ? PICO_MODE_PACKED : PICO_MODE_FP32, 1, &m);
        if (st == PICO_OK) {
            pico_model_free(&m);
            fprintf(stderr, "FAIL: truncated buffer (%zu of %zu bytes) accepted\n", n, len);
            goto done;
        }
    }

    for (i = 0; i < 1000u; i++) {
        uint32_t r = st_rng_next(&rng);
        size_t pos = ((r & 3u) != 0u)
            ? (size_t)(st_rng_next(&rng) % (uint32_t)hend)
            : (size_t)(st_rng_next(&rng) % (uint32_t)body);
        uint8_t old = tmp[pos];
        tmp[pos] = (uint8_t)(st_rng_next(&rng) >> 11);
        st = pico_load_buffer(tmp, len, (i & 1u) ? PICO_MODE_PACKED : PICO_MODE_FP32, 0, &m);
        if (st == PICO_OK) {
            pico_agent_t ag;
            if (pico_agent_init(&ag, &m) == PICO_OK) {
                float *o = (float *)calloc((size_t)m.in_dim, sizeof(float));
                if (o) {
                    (void)pico_agent_step(&ag, o, NULL);
                    free(o);
                }
                pico_agent_free(&ag);
            }
            pico_model_free(&m);
        }
        tmp[pos] = old;
    }

    printf("[PASS] Loader robustness (403 truncations rejected, 1000 mutated buffers handled safely)\n");
    rc = 0;
done:
    free(tmp);
    return rc;
}

static int cmd_selftest(const char *model_path) {
    /* 1. SHA-256 NIST vector: SHA-256("abc") */
    uint8_t digest[32];
    static const uint8_t kAbcRef[32] = {
        0xba,0x78,0x16,0xbf, 0x8f,0x01,0xcf,0xea, 0x41,0x41,0x40,0xde, 0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3, 0x96,0x17,0x7a,0x9c, 0xb4,0x10,0xff,0x61, 0xf2,0x00,0x15,0xad
    };
    pico_sha256((const uint8_t *)"abc", 3, digest);
    if (memcmp(digest, kAbcRef, 32) != 0) {
        fprintf(stderr, "FAIL: SHA-256('abc') mismatch\n");
        return 1;
    }
    printf("[PASS] SHA-256 NIST vector ('abc')\n");

    /* 2. IEEE-754 f16 edge cases */
    if (pico_f16_to_f32(0x0000u) != 0.0f ||
        pico_f16_to_f32(0x3c00u) != 1.0f ||
        pico_f16_to_f32(0xc000u) != -2.0f ||
        pico_f16_to_f32(0x7bffu) != 65504.0f ||
        fabsf(pico_f16_to_f32(0x0001u) - 5.960464477539063e-8f) > 1e-12f ||
        !isinf(pico_f16_to_f32(0x7c00u)) ||
        !isnan(pico_f16_to_f32(0x7e00u))) {
        fprintf(stderr, "FAIL: f16 edge case decode\n");
        return 1;
    }
    printf("[PASS] IEEE-754 f16 edge cases (0, 1, -2, max, min-subnormal, inf, nan)\n");

    /* 2b. Extended primitives: more SHA-256 vectors, exhaustive f16, API contract */
    if (selftest_sha256_vectors() != 0 ||
        selftest_f16_exhaustive() != 0 ||
        selftest_api_contract() != 0) {
        return 1;
    }

    /* 3. Corruption & format rejection tests against real .pico buffer */
    FILE *fp = fopen(model_path, "rb");
    if (!fp) { fprintf(stderr, "FAIL: cannot open %s\n", model_path); return 1; }
    fseek(fp, 0, SEEK_END);
    size_t len = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(len);
    if (!buf || fread(buf, 1, len, fp) != len) {
        fprintf(stderr, "FAIL: read %s\n", model_path);
        free(buf); fclose(fp); return 1;
    }
    fclose(fp);

    pico_model_t m;
    /* 3-pre: behavioural + robustness suites on the pristine buffer */
    if (selftest_agent_behaviour(buf, len) != 0 ||
        selftest_loader_robustness(buf, len) != 0) {
        free(buf);
        return 1;
    }

    /* 3a: Valid load */
    if (pico_load_buffer(buf, len, PICO_MODE_PACKED, 1, &m) != PICO_OK) {
        fprintf(stderr, "FAIL: valid model rejected\n");
        free(buf); return 1;
    }
    pico_model_free(&m);

    /* 3b: Single-bit payload flip must trigger PICO_ERR_CHECKSUM */
    buf[len / 2] ^= 0x01u;
    if (pico_load_buffer(buf, len, PICO_MODE_PACKED, 1, &m) != PICO_ERR_CHECKSUM) {
        fprintf(stderr, "FAIL: 1-bit payload flip not caught by SHA-256\n");
        free(buf); return 1;
    }
    buf[len / 2] ^= 0x01u;
    printf("[PASS] 1-bit payload corruption rejected (PICO_ERR_CHECKSUM)\n");

    /* 3c: Bad magic must trigger PICO_ERR_FORMAT */
    buf[0] = 'X';
    if (pico_load_buffer(buf, len, PICO_MODE_PACKED, 1, &m) != PICO_ERR_FORMAT) {
        fprintf(stderr, "FAIL: bad magic not rejected\n");
        free(buf); return 1;
    }
    buf[0] = 'P';
    printf("[PASS] Bad magic rejected (PICO_ERR_FORMAT)\n");

    /* 3d: Truncated buffer must trigger PICO_ERR_FORMAT */
    if (pico_load_buffer(buf, 20, PICO_MODE_PACKED, 1, &m) != PICO_ERR_FORMAT) {
        fprintf(stderr, "FAIL: truncated file not rejected\n");
        free(buf); return 1;
    }
    printf("[PASS] Truncated buffer rejected (PICO_ERR_FORMAT)\n");

    free(buf);
    printf("ALL SELFTESTS PASSED\n");
    return 0;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage:\n"
        "  %s info     <model.pico> [--packed]\n"
        "  %s verify   <model.pico> <trace.bin> [--packed] [--tol 1e-5]\n"
        "  %s bench    <model.pico> [--packed] [--iters 20000]\n"
        "  %s selftest <model.pico>\n",
        prog, prog, prog, prog);
    fprintf(stderr,
        "  %s run      <model.pico> [--packed] [--actions-only]\n"
        "              [--load-state f] [--save-state f]   (observation floats on stdin)\n"
        "  %s --version\n",
        prog, prog);
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--version") == 0) {
        printf("pico_runtime %s\n", pico_version_string());
        return 0;
    }
    if (argc < 3) {
        usage(argv[0]);
        return 1;
    }
    const char *cmd = argv[1];
    pico_mode_t mode = PICO_MODE_FP32;
    double tol = 1e-5;
    int iters = 20000;
    int actions_only = 0;
    const char *load_state = NULL;
    const char *save_state = NULL;

    int verify = strcmp(cmd, "verify") == 0;
    for (int i = verify ? 4 : 2; i < argc; i++) {
        if (strcmp(argv[i], "--packed") == 0) {
            mode = PICO_MODE_PACKED;
        } else if (strcmp(argv[i], "--tol") == 0) {
            if (i + 1 < argc) {
                char *end;
                const char *value = argv[++i];
                tol = strtod(value, &end);
                int parsed = end != value;
                while (isspace((unsigned char)*end)) end++;
                if (!verify || (parsed && *end == '\0' && isfinite(tol) && tol >= 0.0)) {
                    continue;
                }
            }
            if (verify) {
                fprintf(stderr, "error: --tol requires a finite non-negative number\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = atoi(argv[++i]);
            if (iters < 1) iters = 1;
        } else if (strcmp(argv[i], "--actions-only") == 0) {
            actions_only = 1;
        } else if (strcmp(argv[i], "--load-state") == 0 && i + 1 < argc) {
            load_state = argv[++i];
        } else if (strcmp(argv[i], "--save-state") == 0 && i + 1 < argc) {
            save_state = argv[++i];
        }
    }

    if (strcmp(cmd, "info") == 0) {
        return cmd_info(argv[2], mode);
    } else if (verify) {
        if (argc < 4) { usage(argv[0]); return 1; }
        return cmd_verify(argv[2], argv[3], mode, tol);
    } else if (strcmp(cmd, "bench") == 0) {
        return cmd_bench(argv[2], mode, iters);
    } else if (strcmp(cmd, "run") == 0) {
        return cmd_run(argv[2], mode, actions_only, load_state, save_state);
    } else if (strcmp(cmd, "selftest") == 0) {
        return cmd_selftest(argv[2]);
    } else {
        usage(argv[0]);
        return 1;
    }
}
