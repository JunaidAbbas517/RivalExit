/* Ablation versions for multiclass boosting that change one part of RivalExit:
 *
 *   ROUND_ROBIN   the classes take turns
 *   LEADER_FIRST  the leader is evaluated first, and the class with the highest
 *                 upper bound only if the leader has no blocks left
 *   ELIMINATE     beaten classes are removed from the computation */
#include "model.h"

typedef struct {
    double score[N_CLASSES], lb[N_CLASSES], ub[N_CLASSES];
    int32_t q[N_CLASSES];
    int32_t active[N_CLASSES];   /* classes that are still considered */
    int32_t n_active;
    int32_t leader;
    int32_t turn;                /* next position for ROUND_ROBIN     */
} state;

static inline void find_leader(state *s) {
    s->leader = s->active[0];
    for (int32_t i = 1; i < s->n_active; ++i)
        if (s->lb[s->active[i]] > s->lb[s->leader]) s->leader = s->active[i];
}

static inline int is_beaten(const state *s, int32_t c) {
    return c != s->leader && s->ub[c] + EPSILON < s->lb[s->leader];
}

/* 1 if the leader has beaten all rivals. */
static inline int decided(state *s) {
#if ORDER == ELIMINATE
    int32_t kept = 0;
    for (int32_t i = 0; i < s->n_active; ++i) {
        const int32_t c = s->active[i];
        if (!is_beaten(s, c)) s->active[kept++] = c;
    }
    s->n_active = kept;
    return kept == 1;
#else
    for (int32_t i = 0; i < s->n_active; ++i)
        if (s->active[i] != s->leader && !is_beaten(s, s->active[i])) return 0;
    return 1;
#endif
}

/* Class of the next block, or -1 if no blocks are left. */
static inline int32_t select_class(state *s) {
#if ORDER == ROUND_ROBIN
    for (int32_t i = 0; i < s->n_active; ++i) {
        const int32_t position = (s->turn + i) % s->n_active;
        const int32_t c = s->active[position];
        if (s->q[c] < N_BLOCKS[c]) {
            s->turn = (position + 1) % s->n_active;
            return c;
        }
    }
    return -1;
#else
#if ORDER == LEADER_FIRST
    if (s->q[s->leader] < N_BLOCKS[s->leader]) return s->leader;
#endif
    int32_t best = -1;
    for (int32_t i = 0; i < s->n_active; ++i) {
        const int32_t c = s->active[i];
        if (s->q[c] < N_BLOCKS[c] && (best < 0 || s->ub[c] > s->ub[best])) best = c;
    }
    return best;
#endif
}

static inline int64_t predict_record(const float *restrict x, int32_t *trees) {
    const int32_t g = region_of(x);
    int32_t used = 0;
    state s;
    s.n_active = N_CLASSES;
    s.turn = 0;
    for (int32_t i = 0; i < N_CLASSES; ++i) {
        const int32_t c = CLASS_ORDER[i];
        s.active[i] = c;
        s.q[c] = 0;
        s.score[c] = BASE_SCORE[c];
        s.lb[c] = s.score[c] + (double)LOWER[g][c][0];
        s.ub[c] = s.score[c] + (double)UPPER[g][c][0];
    }
    find_leader(&s);

    while (!decided(&s)) {
        const int32_t c = select_class(&s);
        if (c < 0) {
            int32_t best = s.active[0];
            for (int32_t i = 1; i < s.n_active; ++i) {
                const int32_t r = s.active[i];
                if (s.score[r] > s.score[best] || (s.score[r] == s.score[best] && r < best)) best = r;
            }
            s.leader = best;
            break;
        }
        const int32_t block = FIRST_BLOCK[c] + s.q[c];
        s.score[c] = BLOCKS[block](x, s.score[c]);
        used += BLOCK_TREES[block];
        const int32_t q = ++s.q[c];
        s.lb[c] = s.score[c] + (double)LOWER[g][c][q];
        s.ub[c] = s.score[c] + (double)UPPER[g][c][q];
        if (s.lb[c] > s.lb[s.leader]) s.leader = c;
        else if (c == s.leader) find_leader(&s);
    }
    if (trees) *trees = used;
    return s.leader;
}

#include "api.h"
