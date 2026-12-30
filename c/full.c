/* Full engine: the same compiled trees without bounds and tests. */
#include "model.h"
#if KIND == FOREST
#include "forest.h"
#endif

static inline int64_t predict_record(const float *restrict x, int32_t *trees) {
    if (trees) *trees = N_TREES;
#if KIND == FOREST
    double score[N_CLASSES] = {0.0};
    for (int32_t j = 0; j < N_TREES;) j = evaluate_block(x, j, score);
    return best_class(score);
#else
    double score[N_CLASSES];
    for (int32_t c = 0; c < N_CLASSES; ++c) score[c] = BASE_SCORE[c];
    evaluate_all_blocks(x, score);
#if KIND == BINARY
    return score[0] > 0.0;
#else
    int32_t best = 0;
    for (int32_t c = 1; c < N_CLASSES; ++c)
        if (score[c] > score[best]) best = c;
    return best;
#endif
#endif
}

#include "api.h"
