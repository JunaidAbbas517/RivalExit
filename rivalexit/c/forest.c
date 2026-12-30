/* RivalExit for random forests (Section 3.7).
 * All classes share the same trees, so there is no class to schedule. */
#include "model.h"
#include "forest.h"

static inline int64_t predict_record(const float *restrict x, int32_t *trees) {
    const int32_t g = region_of(x);
    double score[N_CLASSES] = {0.0};

    for (int32_t j = 0, q = 1; j < N_TREES; ++q) {
        j = evaluate_block(x, j, score);

        int32_t leader = 0;
        double leader_lb = score[0] + (double)LOWER[g][0][q];
        for (int32_t c = 1; c < N_CLASSES; ++c) {
            const double lb = score[c] + (double)LOWER[g][c][q];
            if (lb > leader_lb) { leader_lb = lb; leader = c; }
        }
        int beaten = 1;
        for (int32_t c = 0; c < N_CLASSES && beaten; ++c)
            beaten = c == leader || score[c] + (double)UPPER[g][c][q] + EPSILON < leader_lb;
        if (beaten) {
            if (trees) *trees = j;
            return leader;
        }
    }
    if (trees) *trees = N_TREES;
    return best_class(score);
}

#include "api.h"
