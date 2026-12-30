/* RivalExit for multiclass boosting (Algorithm 1).
 *
 * The next block always belongs to the class with the highest upper bound that
 * has blocks left. The engine stops as soon as the leader has beaten all rivals. */
#include "model.h"

/* 1 if ub[r] + epsilon < lb[leader] for every rival r. */
static inline int all_rivals_beaten(const double *lb, const double *ub, int32_t leader) {
    for (int32_t i = 0; i < N_CLASSES; ++i) {
        const int32_t c = CLASS_ORDER[i];
        if (c != leader && ub[c] + EPSILON >= lb[leader]) return 0;
    }
    return 1;
}

/* Class with the largest lower bound. */
static inline int32_t find_leader(const double *lb) {
    int32_t leader = CLASS_ORDER[0];
    for (int32_t i = 1; i < N_CLASSES; ++i) {
        const int32_t c = CLASS_ORDER[i];
        if (lb[c] > lb[leader]) leader = c;
    }
    return leader;
}

/* Class with the highest upper bound among the classes with blocks left, or -1. */
static inline int32_t select_class(const double *ub, const int32_t *q) {
    int32_t s = -1;
    for (int32_t i = 0; i < N_CLASSES; ++i) {
        const int32_t c = CLASS_ORDER[i];
        if (q[c] < N_BLOCKS[c] && (s < 0 || ub[c] > ub[s])) s = c;
    }
    return s;
}

static inline int64_t predict_record(const float *restrict x, int32_t *trees) {
    const int32_t g = region_of(x);
    double score[N_CLASSES];             /* partial score P_c                  */
    double lb[N_CLASSES], ub[N_CLASSES]; /* bounds S_c^- and S_c^+             */
    int32_t q[N_CLASSES];                /* number of evaluated blocks of c    */
    for (int32_t c = 0; c < N_CLASSES; ++c) {
        q[c] = 0;
        score[c] = BASE_SCORE[c];
        lb[c] = score[c] + (double)LOWER[g][c][0];
        ub[c] = score[c] + (double)UPPER[g][c][0];
    }
    int32_t leader = find_leader(lb);
    int32_t used = 0;

    while (!all_rivals_beaten(lb, ub, leader)) {
        const int32_t s = select_class(ub, q);
        if (s < 0) {                     /* all trees are evaluated            */
            leader = 0;
            for (int32_t c = 1; c < N_CLASSES; ++c)
                if (score[c] > score[leader]) leader = c;
            break;
        }
        const int32_t block = FIRST_BLOCK[s] + q[s];
        score[s] = BLOCKS[block](x, score[s]);
        used += BLOCK_TREES[block];
        ++q[s];
        lb[s] = score[s] + (double)LOWER[g][s][q[s]];
        ub[s] = score[s] + (double)UPPER[g][s][q[s]];

        /* Only the bounds of s have changed, so a full search is rarely needed. */
        if (lb[s] > lb[leader]) leader = s;
        else if (s == leader) leader = find_leader(lb);
    }
    if (trees) *trees = used;
    return leader;
}

#include "api.h"
