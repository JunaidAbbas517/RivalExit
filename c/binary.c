/* RivalExit for binary boosting (Section 3.7).
 * There is one score. Class 1 is predicted if the final score is above zero. */
#include "model.h"

static inline int64_t predict_record(const float *restrict x, int32_t *trees) {
    const int32_t g = region_of(x);
    const float *restrict lower = LOWER[g][0];
    const float *restrict upper = UPPER[g][0];
    double score = BASE_SCORE[0];
    int32_t used = 0;
    int64_t answer;

    for (int32_t q = 0;; ++q) {
        if (score + (double)lower[q] > EPSILON) { answer = 1; break; }
        if (score + (double)upper[q] < -EPSILON) { answer = 0; break; }
        if (q == N_BLOCKS[0]) { answer = score > 0.0; break; }
        score = BLOCKS[q](x, score);
        used += BLOCK_TREES[q];
    }
    if (trees) *trees = used;
    return answer;
}

#include "api.h"
