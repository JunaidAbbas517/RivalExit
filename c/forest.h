/* Shared parts of the engines for random forests. */

/* Class weights of every leaf. The table can be very large, so it is handed over
 * once when the engine is loaded instead of being compiled. */
static const float (*LEAF_VALUES)[N_CLASSES];

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void set_leaf_values(const float *values) { LEAF_VALUES = (const float (*)[N_CLASSES])values; }

/* Evaluate the next BLOCK_SIZE trees from tree j on and return the next tree. */
static inline int32_t evaluate_block(const float *restrict x, int32_t j, double *restrict score) {
    const int32_t end = j + BLOCK_SIZE < N_TREES ? j + BLOCK_SIZE : N_TREES;
    for (; j < end; ++j) {
        const float *restrict value = LEAF_VALUES[TREES[j](x)];
        for (int32_t c = 0; c < N_CLASSES; ++c) score[c] += (double)value[c];
    }
    return j;
}

/* Class with the highest score. The smallest class wins a tie. */
static inline int32_t best_class(const double *score) {
    int32_t best = 0;
    for (int32_t c = 1; c < N_CLASSES; ++c)
        if (score[c] > score[best]) best = c;
    return best;
}
