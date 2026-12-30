/* Joint exit (Uselis et al., 2026), with the rounding allowance of the authors.
 *
 * The trees keep the order of the library: one tree per class in each round. After
 * every INTERVAL trees, the engine stops if one class can no longer be overtaken. */
#include "model.h"

static inline int64_t predict_record(const float *restrict x, int32_t *trees) {
    double score[N_CLASSES], lb[N_CLASSES], ub[N_CLASSES];
    for (int32_t c = 0; c < N_CLASSES; ++c) score[c] = BASE_SCORE[c];

    for (int32_t q = 0; q < N_CHUNKS; ++q) {
        CHUNKS[q](x, score);
        for (int32_t c = 0; c < N_CLASSES; ++c) {
            lb[c] = (score[c] + (double)LOWER[q][c]) - ALLOWANCE[q][c];
            ub[c] = (score[c] + (double)UPPER[q][c]) + ALLOWANCE[q][c];
        }
        if (trees) *trees = (q + 1) * INTERVAL < N_TREES ? (q + 1) * INTERVAL : N_TREES;
#if KIND == BINARY
        if (lb[0] > 0.0) return 1;
        if (ub[0] <= 0.0) return 0;
#else
        int32_t leader = 0;
        for (int32_t c = 1; c < N_CLASSES; ++c)
            if (lb[c] > lb[leader]) leader = c;
        int decided = 1;                 /* the smallest class wins a tie */
        for (int32_t c = 0; c < N_CLASSES && decided; ++c)
            decided = c == leader || (c < leader ? lb[leader] > ub[c] : lb[leader] >= ub[c]);
        if (decided) return leader;
#endif
    }
#if KIND == BINARY
    return score[0] > 0.0;
#else
    int32_t best = 0;
    for (int32_t c = 1; c < N_CLASSES; ++c)
        if (score[c] > score[best]) best = c;
    return best;
#endif
}

#include "api.h"
