/* Ablation version "class-wise bounds" for multiclass boosting.
 * One block of every class is evaluated in each round, and the engine tests after the round. */
#include "model.h"

static inline int64_t predict_record(const float *restrict x, int32_t *trees) {
    const int32_t g = region_of(x);
    double score[N_CLASSES], lb[N_CLASSES], ub[N_CLASSES];
    for (int32_t c = 0; c < N_CLASSES; ++c) {
        score[c] = BASE_SCORE[c];
        lb[c] = score[c] + (double)LOWER[g][c][0];
        ub[c] = score[c] + (double)UPPER[g][c][0];
    }
    int32_t used = 0;
    for (int32_t q = 0;; ++q) {
        int32_t leader = 0;
        for (int32_t c = 1; c < N_CLASSES; ++c)
            if (lb[c] > lb[leader]) leader = c;
        int beaten = 1;
        for (int32_t c = 0; c < N_CLASSES && beaten; ++c)
            beaten = c == leader || ub[c] + EPSILON < lb[leader];
        if (trees) *trees = used;
        if (beaten) return leader;
        if (q == MAX_BLOCKS) break;

        for (int32_t c = 0; c < N_CLASSES; ++c) {
            if (q >= N_BLOCKS[c]) continue;
            const int32_t block = FIRST_BLOCK[c] + q;
            score[c] = BLOCKS[block](x, score[c]);
            used += BLOCK_TREES[block];
            lb[c] = score[c] + (double)LOWER[g][c][q + 1];
            ub[c] = score[c] + (double)UPPER[g][c][q + 1];
        }
    }
    int32_t best = 0;
    for (int32_t c = 1; c < N_CLASSES; ++c)
        if (score[c] > score[best]) best = c;
    return best;
}

#include "api.h"
