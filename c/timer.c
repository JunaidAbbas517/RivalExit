/* Timing of a compiled engine without the overhead of Python.
 *
 * `time_engine` first runs `warmup` inputs that are not counted, then runs the next
 * n inputs in batches and returns the elapsed seconds. Values of `call`:
 *   0  predict of this package
 *   1  forest_root of lleaves: scores of a batch, float
 *   2  predict of tl2cgen: raw scores of one input */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define EXPORT __declspec(dllexport)
static double seconds(void) {
    LARGE_INTEGER t, f;
    QueryPerformanceCounter(&t);
    QueryPerformanceFrequency(&f);
    return (double)t.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
#define EXPORT __attribute__((visibility("default")))
static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
#endif

typedef void (*package_function)(const float *, int32_t, int64_t *);
typedef void (*lleaves_function)(const float *, float *, int32_t, int32_t);
typedef union { int missing; float fvalue; int qvalue; } entry;
typedef void (*tl2cgen_function)(entry *, int, float *);

static int64_t to_class(const float *score, int outputs, float threshold) {
    if (outputs == 1) return score[0] > threshold;
    int best = 0;
    for (int c = 1; c < outputs; ++c)
        if (score[c] > score[best]) best = c;
    return best;
}

static void run(int call, void *function, const float *x, entry *data, int features, int outputs,
                int n, int batch, int64_t *out, float *score) {
    for (int i = 0; i < n; i += batch) {
        const int take = n - i < batch ? n - i : batch;
        if (call == 0) {
            ((package_function)function)(x + (size_t)i * features, take, out + i);
        } else if (call == 1) {
            memset(score, 0, sizeof(float) * take * outputs);
            ((lleaves_function)function)(x + (size_t)i * features, score, 0, take);
            for (int j = 0; j < take; ++j) out[i + j] = to_class(score + (size_t)j * outputs, outputs, 0.5f);
        } else {
            for (int j = 0; j < take; ++j) {
                memset(score, 0, sizeof(float) * outputs);
                ((tl2cgen_function)function)(data + (size_t)(i + j) * features, 1, score);
                out[i + j] = to_class(score, outputs, 0.0f);
            }
        }
    }
}

EXPORT double time_engine(int call, void *function, const float *x, int features, int outputs,
                          int warmup, int n, int batch, int64_t *out) {
    entry *data = NULL;
    const size_t values = (size_t)(warmup + n) * features;
    if (call == 2) {                /* input format of tl2cgen, not timed */
        data = malloc(values * sizeof(entry));
        if (!data) return -1.0;
        for (size_t i = 0; i < values; ++i) {
            if (isnan(x[i])) data[i].missing = -1;
            else data[i].fvalue = x[i];
        }
    }
    float *score = malloc(sizeof(float) * batch * outputs);
    if (!score) { free(data); return -1.0; }

    run(call, function, x, data, features, outputs, warmup, batch, out, score);
    x += (size_t)warmup * features;
    const double start = seconds();
    run(call, function, x, data ? data + (size_t)warmup * features : NULL, features, outputs,
        n, batch, out, score);
    const double elapsed = seconds() - start;
    free(score);
    free(data);
    return elapsed;
}
