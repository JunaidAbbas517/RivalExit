/* QuickScorer (Lucchese et al., 2015): bit-vector traversal of all trees.
 *
 * Every tree has one bit per leaf, from left to right. A split that is false for
 * the input clears the leaves of its left subtree. The first bit that is left
 * marks the leaf that the input reaches. Trees with many leaves use several words. */
#include <math.h>
#include <string.h>
#include "model.h"

#ifdef _MSC_VER
#include <intrin.h>
static inline int32_t first_bit(uint64_t w) { unsigned long i; _BitScanForward64(&i, w); return (int32_t)i; }
#else
static inline int32_t first_bit(uint64_t w) { return __builtin_ctzll(w); }
#endif

typedef struct {
    const int32_t *split_start;   /* first split of each feature, sorted by threshold  */
    const float *threshold;
    const int32_t *word;          /* first word of the tree of a split                 */
    const uint64_t *mask;         /* MASK_WORDS words per split, or NULL               */
    const int32_t *bit_first, *bit_last;     /* bits to clear, used without masks      */
    const uint8_t *nan_is_false;  /* 1 if a missing value goes to the right            */
    const int32_t *tree_word;     /* first word of each tree                           */
    const int32_t *tree_leaf;     /* first leaf of each tree                           */
    const int32_t *tree_class;
    const float *leaf_value;
} tables;
static tables T;

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void set_tables(const void *const *p) {
    T.split_start = p[0]; T.threshold = p[1]; T.word = p[2]; T.mask = p[3];
    T.bit_first = p[4]; T.bit_last = p[5]; T.nan_is_false = p[6];
    T.tree_word = p[7]; T.tree_leaf = p[8]; T.tree_class = p[9]; T.leaf_value = p[10];
}

static inline void apply_split(uint64_t *restrict bits, int32_t k) {
#if MASK_WORDS > 0
    uint64_t *restrict target = bits + T.word[k];
    const uint64_t *restrict mask = T.mask + (size_t)k * MASK_WORDS;
    for (int32_t w = 0; w < MASK_WORDS; ++w) target[w] &= mask[w];
#else
    const int32_t a = T.bit_first[k], b = T.bit_last[k], first = a >> 6, last = b >> 6;
    const uint64_t keep_low = (UINT64_C(1) << (a & 63)) - 1;
    const uint64_t keep_high = ~(UINT64_MAX >> (63 - (b & 63)));
    if (first == last) { bits[first] &= keep_low | keep_high; return; }
    bits[first] &= keep_low;
    for (int32_t w = first + 1; w < last; ++w) bits[w] = 0;
    bits[last] &= keep_high;
#endif
}

static inline int64_t predict_record(const float *restrict x, int32_t *trees) {
    uint64_t bits[N_WORDS];
    memset(bits, 0xFF, sizeof bits);
    for (int32_t f = 0; f < N_FEATURES; ++f) {
        const int32_t end = T.split_start[f + 1];
        const float v = x[f];
        if (isnan(v)) {
            for (int32_t k = T.split_start[f]; k < end; ++k)
                if (T.nan_is_false[k]) apply_split(bits, k);
            continue;
        }
#if STRICT
        for (int32_t k = T.split_start[f]; k < end && v >= T.threshold[k]; ++k) apply_split(bits, k);
#else
        for (int32_t k = T.split_start[f]; k < end && v > T.threshold[k]; ++k) apply_split(bits, k);
#endif
    }

    double score[N_CLASSES];
    for (int32_t c = 0; c < N_CLASSES; ++c) score[c] = BASE_SCORE[c];
    for (int32_t j = 0; j < N_TREES; ++j) {
        int32_t w = T.tree_word[j];
        while (!bits[w]) ++w;
        const size_t leaf = (size_t)T.tree_leaf[j] + 64 * (size_t)(w - T.tree_word[j]) + first_bit(bits[w]);
#if KIND == FOREST
        for (int32_t c = 0; c < N_CLASSES; ++c) score[c] += (double)T.leaf_value[leaf * N_CLASSES + c];
#else
        score[T.tree_class[j]] += (double)T.leaf_value[leaf];
#endif
    }
    if (trees) *trees = N_TREES;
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
