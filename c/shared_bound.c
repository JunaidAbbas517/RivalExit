/* Shared bound: the stopping rule of LazyGBM (Jang et al., 2026).
 *
 * One bound R[q] on the absolute contribution of the remaining trees holds for all
 * classes. The engine stops when the best class leads by more than 2 R[q]. */
#include "model.h"
#if KIND == FOREST
#include "forest.h"
#endif

#if KIND == BINARY
static inline int64_t predict_record(const float *restrict x, int32_t *trees) {
    double score = BASE_SCORE[0];
    int32_t used = 0, q = 0;
    while (q < N_BLOCKS[0] && !(score > (double)R[q]) && !(-score > (double)R[q])) {
        score = BLOCKS[q](x, score);
        used += BLOCK_TREES[q];
        ++q;
    }
    if (trees) *trees = used;
    return score > 0.0;
}
#else
/* Index of the best class if it leads by more than 2 r, otherwise -1. */
static inline int32_t clear_winner(const double *score, double r) {
    int32_t best = 0;
    double first = -1e300, second = -1e300;
    for (int32_t c = 0; c < N_CLASSES; ++c) {
        if (score[c] > first) { second = first; first = score[c]; best = c; }
        else if (score[c] > second) second = score[c];
    }
    return first - second > 2.0 * r ? best : -1;
}

#if KIND == FOREST
static inline int64_t predict_record(const float *restrict x, int32_t *trees) {
    double score[N_CLASSES] = {0.0};
    for (int32_t j = 0, q = 1; j < N_TREES; ++q) {
        j = evaluate_block(x, j, score);
        const int32_t winner = clear_winner(score, R[q]);
        if (winner >= 0) {
            if (trees) *trees = j;
            return winner;
        }
    }
    if (trees) *trees = N_TREES;
    return best_class(score);
}
#else
static inline int64_t predict_record(const float *restrict x, int32_t *trees) {
    double score[N_CLASSES];
    for (int32_t c = 0; c < N_CLASSES; ++c) score[c] = BASE_SCORE[c];
    int32_t used = 0;
    int32_t winner = clear_winner(score, R[0]);
    for (int32_t q = 0; winner < 0 && q < MAX_BLOCKS; ++q) {
        for (int32_t c = 0; c < N_CLASSES; ++c) {
            if (q >= N_BLOCKS[c]) continue;
            const int32_t block = FIRST_BLOCK[c] + q;
            score[c] = BLOCKS[block](x, score[c]);
            used += BLOCK_TREES[block];
        }
        winner = clear_winner(score, R[q + 1]);
    }
    if (winner < 0) {
        winner = 0;
        for (int32_t c = 1; c < N_CLASSES; ++c)
            if (score[c] > score[winner]) winner = c;
    }
    if (trees) *trees = used;
    return winner;
}
#endif
#endif

#include "api.h"
