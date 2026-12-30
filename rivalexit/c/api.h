/* Exported functions. Every engine file defines predict_record and then includes
 * this file. `trees` receives the number of evaluated trees, or is NULL. */
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

EXPORT void predict(const float *restrict x, int32_t n, int64_t *restrict out) {
    for (int32_t i = 0; i < n; ++i) out[i] = predict_record(x + (size_t)i * N_FEATURES, NULL);
}

EXPORT void predict_and_count(const float *restrict x, int32_t n, int64_t *restrict out,
                              int32_t *restrict trees) {
    for (int32_t i = 0; i < n; ++i) out[i] = predict_record(x + (size_t)i * N_FEATURES, trees + i);
}
