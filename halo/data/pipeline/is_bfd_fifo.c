/* Zero-copy PyArrow + pure-C99 BFD-FIFO sequence packer for Halo.
 * Bit-exact parity with TRL `_pack_bfd` (truncate & split modes, stable sort,
 * minimum-remaining-space FIFO tie-breaking) with fast compilation (~0.08s). */

#define _GNU_SOURCE
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if !defined(HALO_BFD_1A) && !defined(HALO_BFD_1B) && !defined(HALO_BFD_2A) && !defined(HALO_BFD_2B)
#define HALO_BFD_1A 1
#define HALO_BFD_1B 1
#define HALO_BFD_2A 1
#define HALO_BFD_2B 1
#define HALO_BFD_INT static
#else
#define HALO_BFD_INT __attribute__((visibility("hidden")))
#endif

#ifdef HALO_BFD_2B
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>
#endif

typedef int32_t i32;
typedef int64_t i64;
typedef uint32_t u32;
typedef uint64_t u64;
typedef uint8_t u8;

enum {
    HALO_OK = 0,
    HALO_E_NONMONO = -1,
    HALO_E_BADARG = -2,
    HALO_E_OVERFLOW_I32 = -3,
    HALO_E_OOM = -4,
};

typedef struct {
    i64 nbins;
    i64 total_pieces;
    i64 total_tokens;
    void *out_offsets_i32;
    void *out_offsets_i64;
    void *seq_len_offsets;
    void *seq_len_vals_i32;
    void *seq_len_vals_i64;
    void **col_values;
    i32 num_cols;
    i64 t_pass1_ns;
    i64 t_machine_ns;
    i64 t_scatter_ns;
    i64 T_records;
    i64 D_distinct;
    i32 path_used;
    i32 threads_used;
    i32 status;
} ArrowPackedResult;

typedef struct {
    int levels;
    i64 lv_len[6];
    u64 *lv[6];
    i64 cap_n;
} Succ64;

typedef struct {
    Succ64 succ;
    i32 *b_head;
    i32 *b_tail;
    i32 *hist;
    i32 *pos;
    i32 cap_c;

    i32 *bin_next;
    i32 *bin_pieces;
    i64 *bin_tokens;
    i32 *cur_piece;
    i64 *cur_tok;
    i64 cap_bins;
} PackerWS;

typedef struct {
    i64 src_off;
    i32 w;
    i32 orig_idx;
} Item;

typedef struct {
    i64 nbins;
    i64 M;
    i64 total_tokens;
    i64 bin_base;
    i64 piece_base;
    i64 tok_base;
    i64 *item_src;
    i32 *item_w;
    i32 *item_bin;
    i32 *bin_piece_off;
    i64 *bin_tok_off;
} BatchPlan;

HALO_BFD_INT void halo_bfd_ws_free(PackerWS *ws);
HALO_BFD_INT int halo_bfd_ws_ensure_c(PackerWS *ws, i32 C);
HALO_BFD_INT int halo_bfd_ws_ensure_bins(PackerWS *ws, i64 max_bins);
HALO_BFD_INT int halo_bfd_cmp_item_desc(const void *pa, const void *pb);
HALO_BFD_INT void halo_bfd_plan_free(BatchPlan *bp);
HALO_BFD_INT i32 halo_bfd_alloc_result(
    ArrowPackedResult *res, i64 nbins, i64 total_pieces, i64 total_tokens,
    i32 num_cols, const i32 *elem_bytes, int off_is_i64, i32 threads_used
);
HALO_BFD_INT i32 halo_bfd_plan_one_batch(
    PackerWS *ws, const void *off_ptr, int off_is_i64, i64 r0, i64 r1,
    i32 C, i32 overflow_mode, const u8 *bitmap, i64 bit_off, BatchPlan *bp
);
HALO_BFD_INT i32 halo_bfd_plan_one_batch_chunked(
    PackerWS *ws,
    void *const *chunk_offs,
    const i64 *chunk_row_base,
    i32 num_chunks,
    i64 r0,
    i64 r1,
    i32 C,
    i32 overflow_mode,
    BatchPlan *bp
);

#if defined(HALO_BFD_1A) || defined(HALO_BFD_1B)
static inline void succ_set(Succ64 *s, i64 i) {
    for (int l = 0; l < s->levels; ++l) {
        u64 *wd = &s->lv[l][i >> 6];
        u64 old = *wd;
        *wd = old | (1ULL << (i & 63));
        if (old) return;
        i >>= 6;
    }
}

static inline void succ_clear(Succ64 *s, i64 i) {
    for (int l = 0; l < s->levels; ++l) {
        u64 *wd = &s->lv[l][i >> 6];
        *wd &= ~(1ULL << (i & 63));
        if (*wd) return;
        i >>= 6;
    }
}

static inline i64 succ_next(const Succ64 *s, i64 i) {
    int l = 0;
    for (;;) {
        i64 wi = i >> 6;
        if (wi >= s->lv_len[l]) return -1;
        u64 m = s->lv[l][wi] >> (i & 63);
        if (m) {
            i += __builtin_ctzll(m);
            break;
        }
        if (++l == s->levels) return -1;
        i = wi + 1;
    }
    while (l > 0) {
        --l;
        i = (i << 6) + __builtin_ctzll(s->lv[l][i]);
    }
    return i;
}
#endif

#ifdef HALO_BFD_1A
static void succ_free(Succ64 *s) {
    for (int l = 0; l < s->levels; ++l) {
        free(s->lv[l]);
        s->lv[l] = NULL;
        s->lv_len[l] = 0;
    }
    s->levels = 0;
    s->cap_n = 0;
}

static int succ_prepare(Succ64 *s, i64 n) {
    if (n <= s->cap_n && s->levels > 0) {
        for (int l = 0; l < s->levels; ++l) {
            memset(s->lv[l], 0, (size_t)s->lv_len[l] * sizeof(u64));
        }
        return 0;
    }
    succ_free(s);
    i64 m = n > 0 ? n : 1;
    int lv = 0;
    do {
        m = (m + 63) / 64;
        s->lv_len[lv] = m + 1;
        s->lv[lv] = (u64 *)calloc((size_t)(m + 1), sizeof(u64));
        if (!s->lv[lv]) {
            s->levels = lv;
            succ_free(s);
            return -1;
        }
        ++lv;
    } while (m > 1 && lv < 6);
    s->levels = lv;
    s->cap_n = n;
    return 0;
}

HALO_BFD_INT void halo_bfd_ws_free(PackerWS *ws) {
    if (!ws) return;
    succ_free(&ws->succ);
    free(ws->b_head);
    free(ws->b_tail);
    free(ws->hist);
    free(ws->pos);
    free(ws->bin_next);
    free(ws->bin_pieces);
    free(ws->bin_tokens);
    free(ws->cur_piece);
    free(ws->cur_tok);
    memset(ws, 0, sizeof(*ws));
}

HALO_BFD_INT int halo_bfd_ws_ensure_c(PackerWS *ws, i32 C) {
    if (succ_prepare(&ws->succ, C) != 0) return -1;
    if (C > ws->cap_c) {
        i32 *nh = (i32 *)malloc((size_t)(C + 1) * sizeof(i32));
        i32 *nt = (i32 *)malloc((size_t)(C + 1) * sizeof(i32));
        i32 *hi = (i32 *)malloc((size_t)(C + 2) * sizeof(i32));
        i32 *po = (i32 *)malloc((size_t)(C + 2) * sizeof(i32));
        if (!nh || !nt || !hi || !po) {
            free(nh); free(nt); free(hi); free(po);
            return -1;
        }
        free(ws->b_head); free(ws->b_tail); free(ws->hist); free(ws->pos);
        ws->b_head = nh;
        ws->b_tail = nt;
        ws->hist = hi;
        ws->pos = po;
        ws->cap_c = C;
    }
    for (i32 r = 0; r <= C; ++r) {
        ws->b_head[r] = -1;
        ws->b_tail[r] = -1;
    }
    return 0;
}

HALO_BFD_INT int halo_bfd_ws_ensure_bins(PackerWS *ws, i64 max_bins) {
    if (max_bins <= ws->cap_bins) return 0;
    i64 nc = max_bins < 1024 ? 1024 : max_bins;
    i32 *bn = (i32 *)malloc((size_t)nc * sizeof(i32));
    i32 *bp = (i32 *)malloc((size_t)nc * sizeof(i32));
    i64 *bt = (i64 *)malloc((size_t)nc * sizeof(i64));
    i32 *cp = (i32 *)malloc((size_t)nc * sizeof(i32));
    i64 *ct = (i64 *)malloc((size_t)nc * sizeof(i64));
    if (!bn || !bp || !bt || !cp || !ct) {
        free(bn); free(bp); free(bt); free(cp); free(ct);
        return -1;
    }
    free(ws->bin_next); free(ws->bin_pieces); free(ws->bin_tokens);
    free(ws->cur_piece); free(ws->cur_tok);
    ws->bin_next = bn;
    ws->bin_pieces = bp;
    ws->bin_tokens = bt;
    ws->cur_piece = cp;
    ws->cur_tok = ct;
    ws->cap_bins = nc;
    return 0;
}

static inline int is_valid_row(const u8 *bitmap, i64 bit_off, i64 i) {
    if (!bitmap) return 1;
    u64 idx = (u64)(bit_off + i);
    return ((bitmap[idx >> 3] >> (idx & 7)) & 1u) != 0;
}

static inline i64 get_off(const void *off_ptr, int off_is_i64, i64 i) {
    return off_is_i64 ? ((const i64 *)off_ptr)[i] : (i64)((const i32 *)off_ptr)[i];
}

HALO_BFD_INT int halo_bfd_cmp_item_desc(const void *pa, const void *pb) {
    const Item *a = (const Item *)pa;
    const Item *b = (const Item *)pb;
    if (a->w != b->w) return (a->w < b->w) ? 1 : -1;
    return (a->orig_idx > b->orig_idx) - (a->orig_idx < b->orig_idx);
}

HALO_BFD_INT void halo_bfd_plan_free(BatchPlan *bp) {
    free(bp->item_src);
    free(bp->item_w);
    free(bp->item_bin);
    free(bp->bin_piece_off);
    free(bp->bin_tok_off);
    memset(bp, 0, sizeof(*bp));
}
#define plan_free halo_bfd_plan_free
#define ws_ensure_bins halo_bfd_ws_ensure_bins
#define ws_ensure_c halo_bfd_ws_ensure_c
#define cmp_item_desc halo_bfd_cmp_item_desc

HALO_BFD_INT i32 halo_bfd_plan_one_batch(
    PackerWS *ws,
    const void *off_ptr,
    int off_is_i64,
    i64 r0,
    i64 r1,
    i32 C,
    i32 overflow_mode,
    const u8 *bitmap,
    i64 bit_off,
    BatchPlan *bp
) {
    memset(bp, 0, sizeof(*bp));
    i64 M = 0;
    for (i64 i = r0; i < r1; ++i) {
        if (!is_valid_row(bitmap, bit_off, i)) continue;
        i64 d = get_off(off_ptr, off_is_i64, i + 1) - get_off(off_ptr, off_is_i64, i);
        if (d < 0) return HALO_E_NONMONO;
        if (d == 0) continue;
        if (overflow_mode == 0 || d <= C) {
            ++M;
        } else {
            M += d / C + ((d % C) > 0 ? 1 : 0);
        }
    }
    if (M == 0) return HALO_OK;
    if (M > (i64)INT32_MAX) return HALO_E_OVERFLOW_I32;

    if (ws_ensure_c(ws, C) != 0 || ws_ensure_bins(ws, M) != 0) return HALO_E_OOM;

    bp->item_src = (i64 *)malloc((size_t)M * sizeof(i64));
    bp->item_w = (i32 *)malloc((size_t)M * sizeof(i32));
    bp->item_bin = (i32 *)malloc((size_t)M * sizeof(i32));
    if (!bp->item_src || !bp->item_w || !bp->item_bin) {
        plan_free(bp);
        return HALO_E_OOM;
    }

    if (C <= 16384 || 4 * M >= (i64)C) {
        i32 *hist = ws->hist;
        i32 *pos = ws->pos;
        memset(hist, 0, (size_t)(C + 1) * sizeof(i32));
        for (i64 i = r0; i < r1; ++i) {
            if (!is_valid_row(bitmap, bit_off, i)) continue;
            i64 d = get_off(off_ptr, off_is_i64, i + 1) - get_off(off_ptr, off_is_i64, i);
            if (d <= 0) continue;
            if (overflow_mode == 0 || d <= C) {
                ++hist[d > C ? C : (i32)d];
            } else {
                i64 f = d / C;
                i32 rem = (i32)(d - f * C);
                hist[C] += (i32)f;
                if (rem > 0) ++hist[rem];
            }
        }
        i32 run = 0;
        for (i32 v = C; v >= 1; --v) {
            pos[v] = run;
            run += hist[v];
        }
        for (i64 i = r0; i < r1; ++i) {
            if (!is_valid_row(bitmap, bit_off, i)) continue;
            i64 o0 = get_off(off_ptr, off_is_i64, i);
            i64 d = get_off(off_ptr, off_is_i64, i + 1) - o0;
            if (d <= 0) continue;
            if (overflow_mode == 0 || d <= C) {
                i32 w = d > C ? C : (i32)d;
                i32 p = pos[w]++;
                bp->item_src[p] = o0;
                bp->item_w[p] = w;
            } else {
                i64 f = d / C;
                i32 rem = (i32)(d - f * C);
                for (i64 q = 0; q < f; ++q) {
                    i32 p = pos[C]++;
                    bp->item_src[p] = o0 + q * C;
                    bp->item_w[p] = C;
                }
                if (rem > 0) {
                    i32 p = pos[rem]++;
                    bp->item_src[p] = o0 + f * C;
                    bp->item_w[p] = rem;
                }
            }
        }
    } else {
        Item *items = (Item *)malloc((size_t)M * sizeof(Item));
        if (!items) {
            plan_free(bp);
            return HALO_E_OOM;
        }
        i32 k = 0;
        for (i64 i = r0; i < r1; ++i) {
            if (!is_valid_row(bitmap, bit_off, i)) continue;
            i64 o0 = get_off(off_ptr, off_is_i64, i);
            i64 d = get_off(off_ptr, off_is_i64, i + 1) - o0;
            if (d <= 0) continue;
            if (overflow_mode == 0 || d <= C) {
                items[k].src_off = o0;
                items[k].w = d > C ? C : (i32)d;
                items[k].orig_idx = k;
                ++k;
            } else {
                i64 f = d / C;
                i32 rem = (i32)(d - f * C);
                for (i64 q = 0; q < f; ++q) {
                    items[k].src_off = o0 + q * C;
                    items[k].w = C;
                    items[k].orig_idx = k;
                    ++k;
                }
                if (rem > 0) {
                    items[k].src_off = o0 + f * C;
                    items[k].w = rem;
                    items[k].orig_idx = k;
                    ++k;
                }
            }
        }
        qsort(items, (size_t)M, sizeof(Item), cmp_item_desc);
        for (i64 j = 0; j < M; ++j) {
            bp->item_src[j] = items[j].src_off;
            bp->item_w[j] = items[j].w;
        }
        free(items);
    }

    /* Greedy BFD with exact FIFO per residual bucket using 64-ary successor bitmap. */
    i32 nbins = 0;
    i32 *b_head = ws->b_head;
    i32 *b_tail = ws->b_tail;
    i32 *bin_next = ws->bin_next;
    i32 *bin_pieces = ws->bin_pieces;
    i64 *bin_tokens = ws->bin_tokens;

    for (i64 k = 0; k < M; ++k) {
        i32 w = bp->item_w[k];
        i64 r = (w < C) ? succ_next(&ws->succ, w) : -1;
        i32 b;
        if (r >= 0 && r < C) {
            b = b_head[r];
            i32 nxt = bin_next[b];
            b_head[r] = nxt;
            if (nxt < 0) {
                b_tail[r] = -1;
                succ_clear(&ws->succ, r);
            }
        } else {
            b = nbins++;
            bin_pieces[b] = 0;
            bin_tokens[b] = 0;
            r = C;
        }
        bp->item_bin[k] = b;
        bin_pieces[b] += 1;
        bin_tokens[b] += w;
        i32 nr = (i32)r - w;
        if (nr > 0) {
            bin_next[b] = -1;
            if (b_head[nr] < 0) {
                b_head[nr] = b;
                b_tail[nr] = b;
                succ_set(&ws->succ, nr);
            } else {
                bin_next[b_tail[nr]] = b;
                b_tail[nr] = b;
            }
        }
    }

    bp->bin_piece_off = (i32 *)malloc((size_t)(nbins + 1) * sizeof(i32));
    bp->bin_tok_off = (i64 *)malloc((size_t)(nbins + 1) * sizeof(i64));
    if (!bp->bin_piece_off || !bp->bin_tok_off) {
        plan_free(bp);
        return HALO_E_OOM;
    }

    i32 rp = 0;
    i64 rt = 0;
    for (i32 b = 0; b < nbins; ++b) {
        bp->bin_piece_off[b] = rp;
        bp->bin_tok_off[b] = rt;
        rp += bin_pieces[b];
        rt += bin_tokens[b];
    }
    bp->bin_piece_off[nbins] = rp;
    bp->bin_tok_off[nbins] = rt;
    bp->nbins = nbins;
    bp->M = M;
    bp->total_tokens = rt;
    return HALO_OK;
}
#endif /* HALO_BFD_1A */

#ifdef HALO_BFD_1B
#ifndef plan_free
#define plan_free halo_bfd_plan_free
#define ws_ensure_bins halo_bfd_ws_ensure_bins
#define ws_ensure_c halo_bfd_ws_ensure_c
#define cmp_item_desc halo_bfd_cmp_item_desc
#endif

static inline i32 find_chunk_for_row(const i64 *row_base, i32 num_chunks, i64 r) {
    i32 lo = 0, hi = num_chunks - 1;
    while (lo < hi) {
        i32 mid = lo + ((hi - lo) >> 1);
        if (r < row_base[mid + 1]) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

/* Zero-copy multi-chunk int32-offset planner: packs ((i64)chunk_idx << 32) | (u32)local_tok_off into item_src. */
HALO_BFD_INT i32 halo_bfd_plan_one_batch_chunked(
    PackerWS *ws,
    void *const *chunk_offs,
    const i64 *chunk_row_base,
    i32 num_chunks,
    i64 r0,
    i64 r1,
    i32 C,
    i32 overflow_mode,
    BatchPlan *bp
) {
    memset(bp, 0, sizeof(*bp));
    i32 c_start = find_chunk_for_row(chunk_row_base, num_chunks, r0);
    i64 M = 0;
    {
        i32 c = c_start;
        for (i64 i = r0; i < r1; ++i) {
            while (i >= chunk_row_base[c + 1]) c++;
            i64 lr = i - chunk_row_base[c];
            const i32 *co = (const i32 *)chunk_offs[c];
            i64 d = (i64)co[lr + 1] - (i64)co[lr];
            if (d < 0) return HALO_E_NONMONO;
            if (d == 0) continue;
            if (overflow_mode == 0 || d <= C) ++M;
            else M += d / C + ((d % C) > 0 ? 1 : 0);
        }
    }
    if (M == 0) return HALO_OK;
    if (M > (i64)INT32_MAX) return HALO_E_OVERFLOW_I32;
    if (ws_ensure_c(ws, C) != 0 || ws_ensure_bins(ws, M) != 0) return HALO_E_OOM;

    bp->item_src = (i64 *)malloc((size_t)M * sizeof(i64));
    bp->item_w = (i32 *)malloc((size_t)M * sizeof(i32));
    bp->item_bin = (i32 *)malloc((size_t)M * sizeof(i32));
    if (!bp->item_src || !bp->item_w || !bp->item_bin) {
        plan_free(bp);
        return HALO_E_OOM;
    }

    if (C <= 16384 || 4 * M >= (i64)C) {
        i32 *hist = ws->hist;
        i32 *pos = ws->pos;
        memset(hist, 0, (size_t)(C + 1) * sizeof(i32));
        i32 c = c_start;
        for (i64 i = r0; i < r1; ++i) {
            while (i >= chunk_row_base[c + 1]) c++;
            i64 lr = i - chunk_row_base[c];
            const i32 *co = (const i32 *)chunk_offs[c];
            i64 d = (i64)co[lr + 1] - (i64)co[lr];
            if (d <= 0) continue;
            if (overflow_mode == 0 || d <= C) {
                ++hist[d > C ? C : (i32)d];
            } else {
                i64 f = d / C;
                i32 rem = (i32)(d - f * C);
                hist[C] += (i32)f;
                if (rem > 0) ++hist[rem];
            }
        }
        i32 run = 0;
        for (i32 v = C; v >= 1; --v) { pos[v] = run; run += hist[v]; }
        c = c_start;
        for (i64 i = r0; i < r1; ++i) {
            while (i >= chunk_row_base[c + 1]) c++;
            i64 lr = i - chunk_row_base[c];
            const i32 *co = (const i32 *)chunk_offs[c];
            i64 o0 = (i64)co[lr];
            i64 d = (i64)co[lr + 1] - o0;
            if (d <= 0) continue;
            u64 c_hi = (u64)(u32)c << 32;
            if (overflow_mode == 0 || d <= C) {
                i32 w = d > C ? C : (i32)d;
                i32 p = pos[w]++;
                bp->item_src[p] = (i64)(c_hi | (u32)o0);
                bp->item_w[p] = w;
            } else {
                i64 f = d / C;
                i32 rem = (i32)(d - f * C);
                for (i64 q = 0; q < f; ++q) {
                    i32 p = pos[C]++;
                    bp->item_src[p] = (i64)(c_hi | (u32)(o0 + q * C));
                    bp->item_w[p] = C;
                }
                if (rem > 0) {
                    i32 p = pos[rem]++;
                    bp->item_src[p] = (i64)(c_hi | (u32)(o0 + f * C));
                    bp->item_w[p] = rem;
                }
            }
        }
    } else {
        Item *items = (Item *)malloc((size_t)M * sizeof(Item));
        if (!items) { plan_free(bp); return HALO_E_OOM; }
        i32 k = 0;
        i32 c = c_start;
        for (i64 i = r0; i < r1; ++i) {
            while (i >= chunk_row_base[c + 1]) c++;
            i64 lr = i - chunk_row_base[c];
            const i32 *co = (const i32 *)chunk_offs[c];
            i64 o0 = (i64)co[lr];
            i64 d = (i64)co[lr + 1] - o0;
            if (d <= 0) continue;
            u64 c_hi = (u64)(u32)c << 32;
            if (overflow_mode == 0 || d <= C) {
                items[k].src_off = (i64)(c_hi | (u32)o0);
                items[k].w = d > C ? C : (i32)d;
                items[k].orig_idx = k;
                ++k;
            } else {
                i64 f = d / C;
                i32 rem = (i32)(d - f * C);
                for (i64 q = 0; q < f; ++q) {
                    items[k].src_off = (i64)(c_hi | (u32)(o0 + q * C));
                    items[k].w = C;
                    items[k].orig_idx = k;
                    ++k;
                }
                if (rem > 0) {
                    items[k].src_off = (i64)(c_hi | (u32)(o0 + f * C));
                    items[k].w = rem;
                    items[k].orig_idx = k;
                    ++k;
                }
            }
        }
        qsort(items, (size_t)M, sizeof(Item), cmp_item_desc);
        for (i64 j = 0; j < M; ++j) {
            bp->item_src[j] = items[j].src_off;
            bp->item_w[j] = items[j].w;
        }
        free(items);
    }

    i32 nbins = 0;
    i32 *b_head = ws->b_head;
    i32 *b_tail = ws->b_tail;
    i32 *bin_next = ws->bin_next;
    i32 *bin_pieces = ws->bin_pieces;
    i64 *bin_tokens = ws->bin_tokens;

    for (i64 k = 0; k < M; ++k) {
        i32 w = bp->item_w[k];
        i64 r = (w < C) ? succ_next(&ws->succ, w) : -1;
        i32 b;
        if (r >= 0 && r < C) {
            b = b_head[r];
            i32 nxt = bin_next[b];
            b_head[r] = nxt;
            if (nxt < 0) { b_tail[r] = -1; succ_clear(&ws->succ, r); }
        } else {
            b = nbins++;
            bin_pieces[b] = 0;
            bin_tokens[b] = 0;
            r = C;
        }
        bp->item_bin[k] = b;
        bin_pieces[b] += 1;
        bin_tokens[b] += w;
        i32 nr = (i32)r - w;
        if (nr > 0) {
            bin_next[b] = -1;
            if (b_head[nr] < 0) {
                b_head[nr] = b;
                b_tail[nr] = b;
                succ_set(&ws->succ, nr);
            } else {
                bin_next[b_tail[nr]] = b;
                b_tail[nr] = b;
            }
        }
    }

    bp->bin_piece_off = (i32 *)malloc((size_t)(nbins + 1) * sizeof(i32));
    bp->bin_tok_off = (i64 *)malloc((size_t)(nbins + 1) * sizeof(i64));
    if (!bp->bin_piece_off || !bp->bin_tok_off) { plan_free(bp); return HALO_E_OOM; }

    i32 rp = 0;
    i64 rt = 0;
    for (i32 b = 0; b < nbins; ++b) {
        bp->bin_piece_off[b] = rp;
        bp->bin_tok_off[b] = rt;
        rp += bin_pieces[b];
        rt += bin_tokens[b];
    }
    bp->bin_piece_off[nbins] = rp;
    bp->bin_tok_off[nbins] = rt;
    bp->nbins = nbins;
    bp->M = M;
    bp->total_tokens = rt;
    return HALO_OK;
}
#endif /* HALO_BFD_1B */

#ifdef HALO_BFD_2A
#ifndef plan_free
#define plan_free halo_bfd_plan_free
#define ws_ensure_bins halo_bfd_ws_ensure_bins
#endif
#define ws_free halo_bfd_ws_free
#define plan_one_batch halo_bfd_plan_one_batch
#define alloc_result halo_bfd_alloc_result

static void scatter_one_batch(
    PackerWS *ws,
    const BatchPlan *bp,
    int off_is_i64,
    i32 num_cols,
    void *const *src_vals,
    const i32 *elem_bytes,
    ArrowPackedResult *res
) {
    i32 B = (i32)bp->nbins;
    if (B == 0) return;

    i64 bb = bp->bin_base;
    i64 pb = bp->piece_base;
    i64 tb = bp->tok_base;

    i32 *sl_off = (i32 *)res->seq_len_offsets;
    i32 *out_off32 = (i32 *)res->out_offsets_i32;
    i64 *out_off64 = (i64 *)res->out_offsets_i64;
    i32 *cur_p = ws->cur_piece;
    i64 *cur_t = ws->cur_tok;

    for (i32 b = 0; b < B; ++b) {
        i32 gp = (i32)(pb + bp->bin_piece_off[b]);
        i64 gt = tb + bp->bin_tok_off[b];
        cur_p[b] = gp;
        cur_t[b] = gt;
        sl_off[bb + b] = gp;
        if (off_is_i64) out_off64[bb + b] = gt;
        else out_off32[bb + b] = (i32)gt;
    }

    i32 *sl32 = (i32 *)res->seq_len_vals_i32;
    i64 *sl64 = (i64 *)res->seq_len_vals_i64;
    i64 M = bp->M;

    if (num_cols == 1) {
        const u8 *src0 = (const u8 *)src_vals[0];
        u8 *dst0 = (u8 *)res->col_values[0];
        size_t eb0 = (size_t)elem_bytes[0];
        for (i64 k = 0; k < M; ++k) {
            i32 b = bp->item_bin[k];
            i32 w = bp->item_w[k];
            i32 p = cur_p[b]++;
            i64 t = cur_t[b];
            cur_t[b] = t + w;
            if (off_is_i64) sl64[p] = w;
            else sl32[p] = w;
            memcpy(dst0 + (size_t)t * eb0, src0 + (size_t)bp->item_src[k] * eb0, (size_t)w * eb0);
        }
    } else {
        for (i64 k = 0; k < M; ++k) {
            i32 b = bp->item_bin[k];
            i32 w = bp->item_w[k];
            i32 p = cur_p[b]++;
            i64 t = cur_t[b];
            cur_t[b] = t + w;
            if (off_is_i64) sl64[p] = w;
            else sl32[p] = w;
            i64 so = bp->item_src[k];
            for (i32 c = 0; c < num_cols; ++c) {
                size_t eb = (size_t)elem_bytes[c];
                memcpy(
                    (u8 *)res->col_values[c] + (size_t)t * eb,
                    (const u8 *)src_vals[c] + (size_t)so * eb,
                    (size_t)w * eb
                );
            }
        }
    }
}

HALO_BFD_INT i32 halo_bfd_alloc_result(
    ArrowPackedResult *res,
    i64 nbins,
    i64 total_pieces,
    i64 total_tokens,
    i32 num_cols,
    const i32 *elem_bytes,
    int off_is_i64,
    i32 threads_used
) {
    memset(res, 0, sizeof(*res));
    if (!off_is_i64 && total_tokens > (i64)INT32_MAX) return HALO_E_OVERFLOW_I32;
    if (total_pieces > (i64)INT32_MAX) return HALO_E_OVERFLOW_I32;

    res->nbins = nbins;
    res->total_pieces = total_pieces;
    res->total_tokens = total_tokens;
    res->num_cols = num_cols;
    res->threads_used = threads_used;

    if (off_is_i64) {
        res->out_offsets_i64 = calloc((size_t)(nbins + 1), sizeof(i64));
        if (!res->out_offsets_i64) return HALO_E_OOM;
    } else {
        res->out_offsets_i32 = calloc((size_t)(nbins + 1), sizeof(i32));
        if (!res->out_offsets_i32) return HALO_E_OOM;
    }
    res->seq_len_offsets = calloc((size_t)(nbins + 1), sizeof(i32));
    if (!res->seq_len_offsets) return HALO_E_OOM;

    if (total_pieces > 0) {
        if (off_is_i64) {
            res->seq_len_vals_i64 = malloc((size_t)total_pieces * sizeof(i64));
            if (!res->seq_len_vals_i64) return HALO_E_OOM;
        } else {
            res->seq_len_vals_i32 = malloc((size_t)total_pieces * sizeof(i32));
            if (!res->seq_len_vals_i32) return HALO_E_OOM;
        }
    }

    res->col_values = (void **)calloc((size_t)num_cols, sizeof(void *));
    if (!res->col_values) return HALO_E_OOM;
    if (total_tokens > 0) {
        for (i32 c = 0; c < num_cols; ++c) {
            res->col_values[c] = malloc((size_t)total_tokens * (size_t)elem_bytes[c]);
            if (!res->col_values[c]) return HALO_E_OOM;
        }
    }
    return HALO_OK;
}

typedef struct {
    const void *off_ptr;
    int off_is_i64;
    i64 N;
    i32 C;
    i32 overflow_mode;
    i64 batch_size;
    i64 G;
    const u8 *bitmap;
    i64 bit_off;
    i32 num_cols;
    void *const *src_vals;
    const i32 *elem_bytes;
    BatchPlan *plans;
    PackerWS *ws_arr;
    ArrowPackedResult *res;
    i64 next_g;
    i32 err;
    int phase;
} BatchJob;

typedef struct {
    BatchJob *job;
    int tid;
} WorkerArg;

static void *batch_worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    BatchJob *job = wa->job;
    PackerWS *ws = &job->ws_arr[wa->tid];
    for (;;) {
        if (__atomic_load_n(&job->err, __ATOMIC_RELAXED) != HALO_OK) break;
        i64 g = __atomic_fetch_add(&job->next_g, 1, __ATOMIC_RELAXED);
        if (g >= job->G) break;
        if (job->phase == 0) {
            i64 r0 = g * job->batch_size;
            i64 r1 = r0 + job->batch_size;
            if (r1 > job->N) r1 = job->N;
            i32 st = plan_one_batch(
                ws, job->off_ptr, job->off_is_i64, r0, r1, job->C, job->overflow_mode,
                job->bitmap, job->bit_off, &job->plans[g]
            );
            if (st != HALO_OK) {
                i32 expected = HALO_OK;
                __atomic_compare_exchange_n(&job->err, &expected, st, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
                break;
            }
        } else {
            if (ws_ensure_bins(ws, job->plans[g].nbins) != 0) {
                i32 expected = HALO_OK;
                __atomic_compare_exchange_n(&job->err, &expected, HALO_E_OOM, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
                break;
            }
            scatter_one_batch(
                ws, &job->plans[g], job->off_is_i64, job->num_cols,
                job->src_vals, job->elem_bytes, job->res
            );
        }
    }
    return NULL;
}

static void run_pool(BatchJob *job, int P) {
    if (P <= 1) {
        WorkerArg wa = {job, 0};
        batch_worker_fn(&wa);
        return;
    }
    pthread_t *threads = (pthread_t *)malloc((size_t)(P - 1) * sizeof(pthread_t));
    WorkerArg *args = (WorkerArg *)malloc((size_t)P * sizeof(WorkerArg));
    if (!threads || !args) {
        free(threads);
        free(args);
        WorkerArg wa = {job, 0};
        batch_worker_fn(&wa);
        return;
    }
    for (int t = 0; t < P; ++t) {
        args[t].job = job;
        args[t].tid = t;
    }
    int created = 0;
    for (int t = 1; t < P; ++t) {
        if (pthread_create(&threads[created], NULL, batch_worker_fn, &args[t]) == 0) {
            created++;
        }
    }
    batch_worker_fn(&args[0]);
    for (int i = 0; i < created; ++i) {
        pthread_join(threads[i], NULL);
    }
    free(threads);
    free(args);
}

void *halo_ws_new(void) {
    return calloc(1, sizeof(PackerWS));
}

void halo_ws_free(void *ptr) {
    PackerWS *ws = (PackerWS *)ptr;
    if (!ws) return;
    ws_free(ws);
    free(ws);
}

void halo_free_buffer(void *ptr) {
    free(ptr);
}

void halo_result_free_struct(ArrowPackedResult *res) {
    if (!res) return;
    free(res->out_offsets_i32);
    free(res->out_offsets_i64);
    free(res->seq_len_offsets);
    free(res->seq_len_vals_i32);
    free(res->seq_len_vals_i64);
    if (res->col_values) {
        for (i32 c = 0; c < res->num_cols; ++c) {
            free(res->col_values[c]);
        }
        free(res->col_values);
    }
    memset(res, 0, sizeof(*res));
}

i32 halo_pack_bfd_arrow(
    void *ws_ptr,
    const void *off_ptr,
    i32 off_is_i64,
    i64 row_count,
    i64 seq_length,
    i32 overflow_mode,
    const void *vmap_ptr,
    i64 vmap_off,
    i32 num_cols,
    void *const *val_ptrs,
    const i32 *elem_bytes,
    i32 num_threads,
    i32 path_hint,
    ArrowPackedResult *out_res
) {
    (void)num_threads;
    (void)path_hint;
    if (!ws_ptr || !out_res || seq_length < 1 || seq_length > (1LL << 26) || num_cols < 1) {
        return HALO_E_BADARG;
    }
    memset(out_res, 0, sizeof(*out_res));
    if (row_count == 0) {
        return alloc_result(out_res, 0, 0, 0, num_cols, elem_bytes, off_is_i64, 1);
    }
    if (!off_ptr) return HALO_E_BADARG;

    PackerWS *ws = (PackerWS *)ws_ptr;
    BatchPlan bp;
    i32 st = plan_one_batch(
        ws, off_ptr, off_is_i64, 0, row_count, (i32)seq_length, overflow_mode,
        (const u8 *)vmap_ptr, vmap_off, &bp
    );
    if (st != HALO_OK) return st;

    st = alloc_result(out_res, bp.nbins, bp.M, bp.total_tokens, num_cols, elem_bytes, off_is_i64, 1);
    if (st != HALO_OK) {
        plan_free(&bp);
        return st;
    }

    if (bp.nbins > 0) {
        ((i32 *)out_res->seq_len_offsets)[bp.nbins] = (i32)bp.M;
        if (off_is_i64) ((i64 *)out_res->out_offsets_i64)[bp.nbins] = bp.total_tokens;
        else ((i32 *)out_res->out_offsets_i32)[bp.nbins] = (i32)bp.total_tokens;
        scatter_one_batch(ws, &bp, off_is_i64, num_cols, val_ptrs, elem_bytes, out_res);
    }
    plan_free(&bp);
    return HALO_OK;
}

i32 halo_pack_bfd_batches_arrow(
    const void *off_ptr,
    i32 off_is_i64,
    i64 row_count,
    i64 seq_length,
    i32 overflow_mode,
    i64 batch_size,
    const void *vmap_ptr,
    i64 vmap_off,
    i32 num_cols,
    void *const *val_ptrs,
    const i32 *elem_bytes,
    i32 num_threads,
    ArrowPackedResult *out_res
) {
    if (!out_res || seq_length < 1 || seq_length > (1LL << 26) || batch_size < 1 || num_cols < 1) {
        return HALO_E_BADARG;
    }
    memset(out_res, 0, sizeof(*out_res));
    if (row_count == 0) {
        return alloc_result(out_res, 0, 0, 0, num_cols, elem_bytes, off_is_i64, 1);
    }
    if (!off_ptr) return HALO_E_BADARG;

    i64 G = (row_count + batch_size - 1) / batch_size;
    int P = num_threads > 0 ? num_threads : 1;
    if ((i64)P > G) P = (int)G;
    if (P < 1) P = 1;

    BatchPlan *plans = (BatchPlan *)calloc((size_t)G, sizeof(BatchPlan));
    PackerWS *ws_arr = (PackerWS *)calloc((size_t)P, sizeof(PackerWS));
    if (!plans || !ws_arr) {
        free(plans);
        free(ws_arr);
        return HALO_E_OOM;
    }

    BatchJob job;
    memset(&job, 0, sizeof(job));
    job.off_ptr = off_ptr;
    job.off_is_i64 = off_is_i64;
    job.N = row_count;
    job.C = (i32)seq_length;
    job.overflow_mode = overflow_mode;
    job.batch_size = batch_size;
    job.G = G;
    job.bitmap = (const u8 *)vmap_ptr;
    job.bit_off = vmap_off;
    job.num_cols = num_cols;
    job.src_vals = val_ptrs;
    job.elem_bytes = elem_bytes;
    job.plans = plans;
    job.ws_arr = ws_arr;
    job.res = out_res;
    job.err = HALO_OK;
    job.phase = 0;

    run_pool(&job, P);
    i32 st = job.err;
    if (st == HALO_OK) {
        i64 total_bins = 0, total_pieces = 0, total_tokens = 0;
        for (i64 g = 0; g < G; ++g) {
            plans[g].bin_base = total_bins;
            plans[g].piece_base = total_pieces;
            plans[g].tok_base = total_tokens;
            total_bins += plans[g].nbins;
            total_pieces += plans[g].M;
            total_tokens += plans[g].total_tokens;
        }
        st = alloc_result(out_res, total_bins, total_pieces, total_tokens, num_cols, elem_bytes, off_is_i64, P);
        if (st == HALO_OK && total_bins > 0) {
            ((i32 *)out_res->seq_len_offsets)[total_bins] = (i32)total_pieces;
            if (off_is_i64) ((i64 *)out_res->out_offsets_i64)[total_bins] = total_tokens;
            else ((i32 *)out_res->out_offsets_i32)[total_bins] = (i32)total_tokens;
            job.next_g = 0;
            job.phase = 1;
            run_pool(&job, P);
            st = job.err;
        }
    }

    for (i64 g = 0; g < G; ++g) plan_free(&plans[g]);
    for (int t = 0; t < P; ++t) ws_free(&ws_arr[t]);
    free(plans);
    free(ws_arr);
    return st;
}
#endif /* HALO_BFD_2A */

#ifdef HALO_BFD_2B
#ifndef plan_free
#define plan_free halo_bfd_plan_free
#define ws_ensure_bins halo_bfd_ws_ensure_bins
#endif
#ifndef ws_free
#define ws_free halo_bfd_ws_free
#endif
#ifndef alloc_result
#define alloc_result halo_bfd_alloc_result
#endif

/* ============================================================================
 * Zero-Copy Multi-Chunk Single-Column BFD-FIFO Batch Packer (zero combine_chunks!)
 * ============================================================================ */
static void scatter_one_batch_chunked(
    PackerWS *ws,
    const BatchPlan *bp,
    void *const *chunk_vals,
    size_t elem_bytes,
    ArrowPackedResult *res
) {
    i32 B = (i32)bp->nbins;
    if (B == 0) return;

    i64 bb = bp->bin_base;
    i64 pb = bp->piece_base;
    i64 tb = bp->tok_base;

    i32 *sl_off = (i32 *)res->seq_len_offsets;
    i32 *out_off32 = (i32 *)res->out_offsets_i32;
    i32 *cur_p = ws->cur_piece;
    i64 *cur_t = ws->cur_tok;

    for (i32 b = 0; b < B; ++b) {
        i32 gp = (i32)(pb + bp->bin_piece_off[b]);
        i64 gt = tb + bp->bin_tok_off[b];
        cur_p[b] = gp;
        cur_t[b] = gt;
        sl_off[bb + b] = gp;
        out_off32[bb + b] = (i32)gt;
    }

    i32 *sl32 = (i32 *)res->seq_len_vals_i32;
    u8 *dst0 = (u8 *)res->col_values[0];
    i64 M = bp->M;
    for (i64 k = 0; k < M; ++k) {
        i32 b = bp->item_bin[k];
        i32 w = bp->item_w[k];
        i32 p = cur_p[b]++;
        i64 t = cur_t[b];
        cur_t[b] = t + w;
        sl32[p] = w;
        u64 packed = (u64)bp->item_src[k];
        u32 ci = (u32)(packed >> 32);
        u32 loff = (u32)(packed & 0xFFFFFFFFu);
        memcpy(dst0 + (size_t)t * elem_bytes, (const u8 *)chunk_vals[ci] + (size_t)loff * elem_bytes, (size_t)w * elem_bytes);
    }
}

typedef struct {
    void *const *chunk_offs;
    void *const *chunk_vals;
    const i64 *chunk_row_base;
    i32 num_chunks;
    i64 N;
    i32 C;
    i32 overflow_mode;
    i64 batch_size;
    i64 G;
    size_t elem_bytes;
    BatchPlan *plans;
    PackerWS *ws_arr;
    ArrowPackedResult *res;
    i64 next_g;
    i32 err;
    int phase;
} ChunkedBatchJob;

typedef struct {
    ChunkedBatchJob *job;
    int tid;
} ChunkedWorkerArg;

static void *chunked_batch_worker_fn(void *arg) {
    ChunkedWorkerArg *wa = (ChunkedWorkerArg *)arg;
    ChunkedBatchJob *job = wa->job;
    PackerWS *ws = &job->ws_arr[wa->tid];
    for (;;) {
        if (__atomic_load_n(&job->err, __ATOMIC_RELAXED) != HALO_OK) break;
        i64 g = __atomic_fetch_add(&job->next_g, 1, __ATOMIC_RELAXED);
        if (g >= job->G) break;
        if (job->phase == 0) {
            i64 r0 = g * job->batch_size;
            i64 r1 = r0 + job->batch_size;
            if (r1 > job->N) r1 = job->N;
            i32 st = halo_bfd_plan_one_batch_chunked(
                ws, job->chunk_offs, job->chunk_row_base, job->num_chunks,
                r0, r1, job->C, job->overflow_mode, &job->plans[g]
            );
            if (st != HALO_OK) {
                i32 expected = HALO_OK;
                __atomic_compare_exchange_n(&job->err, &expected, st, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
                break;
            }
        } else {
            if (ws_ensure_bins(ws, job->plans[g].nbins) != 0) {
                i32 expected = HALO_OK;
                __atomic_compare_exchange_n(&job->err, &expected, HALO_E_OOM, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
                break;
            }
            scatter_one_batch_chunked(ws, &job->plans[g], job->chunk_vals, job->elem_bytes, job->res);
        }
    }
    return NULL;
}

static void run_chunked_pool(ChunkedBatchJob *job, int P) {
    if (P <= 1) {
        ChunkedWorkerArg wa = {job, 0};
        chunked_batch_worker_fn(&wa);
        return;
    }
    pthread_t *threads = (pthread_t *)malloc((size_t)(P - 1) * sizeof(pthread_t));
    ChunkedWorkerArg *args = (ChunkedWorkerArg *)malloc((size_t)P * sizeof(ChunkedWorkerArg));
    if (!threads || !args) {
        free(threads); free(args);
        ChunkedWorkerArg wa = {job, 0};
        chunked_batch_worker_fn(&wa);
        return;
    }
    for (int t = 0; t < P; ++t) { args[t].job = job; args[t].tid = t; }
    int created = 0;
    for (int t = 1; t < P; ++t) {
        if (pthread_create(&threads[created], NULL, chunked_batch_worker_fn, &args[t]) == 0) created++;
    }
    chunked_batch_worker_fn(&args[0]);
    for (int i = 0; i < created; ++i) pthread_join(threads[i], NULL);
    free(threads); free(args);
}

i32 halo_pack_bfd_batches_chunked_arrow(
    void *const *chunk_offs,
    void *const *chunk_vals,
    const i64 *chunk_rows,
    i32 num_chunks,
    i64 seq_length,
    i32 overflow_mode,
    i64 batch_size,
    i32 elem_bytes,
    i32 num_threads,
    ArrowPackedResult *out_res
) {
    if (!out_res || seq_length < 1 || seq_length > (1LL << 26) || batch_size < 1 || elem_bytes < 1 || num_chunks < 1) {
        return HALO_E_BADARG;
    }
    memset(out_res, 0, sizeof(*out_res));
    i64 *row_base = (i64 *)malloc((size_t)(num_chunks + 1) * sizeof(i64));
    if (!row_base) return HALO_E_OOM;
    i64 N = 0;
    for (i32 c = 0; c < num_chunks; ++c) {
        row_base[c] = N;
        N += chunk_rows[c];
    }
    row_base[num_chunks] = N;
    i32 eb_arr[1] = {elem_bytes};
    if (N == 0) {
        free(row_base);
        return alloc_result(out_res, 0, 0, 0, 1, eb_arr, 0, 1);
    }

    i64 G = (N + batch_size - 1) / batch_size;
    int P = num_threads > 0 ? num_threads : 1;
    if ((i64)P > G) P = (int)G;
    if (P < 1) P = 1;

    BatchPlan *plans = (BatchPlan *)calloc((size_t)G, sizeof(BatchPlan));
    PackerWS *ws_arr = (PackerWS *)calloc((size_t)P, sizeof(PackerWS));
    if (!plans || !ws_arr) {
        free(row_base); free(plans); free(ws_arr);
        return HALO_E_OOM;
    }

    ChunkedBatchJob job;
    memset(&job, 0, sizeof(job));
    job.chunk_offs = chunk_offs;
    job.chunk_vals = chunk_vals;
    job.chunk_row_base = row_base;
    job.num_chunks = num_chunks;
    job.N = N;
    job.C = (i32)seq_length;
    job.overflow_mode = overflow_mode;
    job.batch_size = batch_size;
    job.G = G;
    job.elem_bytes = (size_t)elem_bytes;
    job.plans = plans;
    job.ws_arr = ws_arr;
    job.res = out_res;
    job.err = HALO_OK;
    job.phase = 0;

    run_chunked_pool(&job, P);
    i32 st = job.err;
    if (st == HALO_OK) {
        i64 total_bins = 0, total_pieces = 0, total_tokens = 0;
        for (i64 g = 0; g < G; ++g) {
            plans[g].bin_base = total_bins;
            plans[g].piece_base = total_pieces;
            plans[g].tok_base = total_tokens;
            total_bins += plans[g].nbins;
            total_pieces += plans[g].M;
            total_tokens += plans[g].total_tokens;
        }
        st = alloc_result(out_res, total_bins, total_pieces, total_tokens, 1, eb_arr, 0, P);
        if (st == HALO_OK && total_bins > 0) {
            ((i32 *)out_res->seq_len_offsets)[total_bins] = (i32)total_pieces;
            ((i32 *)out_res->out_offsets_i32)[total_bins] = (i32)total_tokens;
            job.next_g = 0;
            job.phase = 1;
            run_chunked_pool(&job, P);
            st = job.err;
        }
    }

    for (i64 g = 0; g < G; ++g) plan_free(&plans[g]);
    for (int t = 0; t < P; ++t) ws_free(&ws_arr[t]);
    free(plans);
    free(ws_arr);
    free(row_base);
    return st;
}

/* ============================================================================
 * Fused Zero-Intermediate-Allocation C99 BFD-FIFO -> Parallel Arrow IPC Stream Writer
 * ============================================================================ */
static int bfd_write_all(int fd, const void *buf, size_t n) {
    const u8 *p = (const u8 *)buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        p += (size_t)w;
        n -= (size_t)w;
    }
    return 0;
}

/* Exact Arrow IPC V5 Message(RecordBatch) FlatBuffer template (280 bytes) for 2 non-null list<int32> columns:
 *   col 0: input_ids (list<int32>), col 1: seq_lengths (list<int32>)
 *   8 Buffer entries (offset, length) at byte offsets 80..207, 4 FieldNode entries at byte offsets 216..279. */
static const u8 kArrowRbMetaTemplate[280] = {
    0x14,0x00,0x00,0x00, 0x00,0x00,0x00,0x00, 0x0c,0x00,0x16,0x00, 0x06,0x00,0x05,0x00,
    0x08,0x00,0x0c,0x00, 0x0c,0x00,0x00,0x00, 0x00,0x03,0x04,0x00, 0x18,0x00,0x00,0x00,
    0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00, 0x00,0x00,0x0a,0x00, 0x18,0x00,0x0c,0x00,
    0x04,0x00,0x08,0x00, 0x0a,0x00,0x00,0x00, 0x9c,0x00,0x00,0x00, 0x10,0x00,0x00,0x00,
    0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00, 0x08,0x00,0x00,0x00,
    /* Buffers[8] @ 80..207 (128 bytes) */
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    /* FieldNodes vector header @ 208..215: pad4 + count=4 */
    0x00,0x00,0x00,0x00, 0x04,0x00,0x00,0x00,
    /* FieldNodes[4] @ 216..279 (64 bytes) */
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
};

static inline void put_i64_le(u8 *dst, size_t off, i64 v) {
    memcpy(dst + off, &v, 8);
}

typedef struct {
    const BatchPlan *plans;
    void *const *chunk_vals;
    const char *split_dir;
    const u8 *schema_ipc;
    i32 schema_ipc_len;
    i32 num_shards;
    i64 G;
    i32 err;
} IpcShardCtx;

typedef struct {
    IpcShardCtx *ctx;
    i32 shard_idx;
} IpcShardArg;

static void *ipc_shard_writer_fn(void *arg) {
    IpcShardArg *sa = (IpcShardArg *)arg;
    IpcShardCtx *ctx = sa->ctx;
    i32 s = sa->shard_idx;
    i32 S = ctx->num_shards;
    i64 g0 = (ctx->G * s) / S;
    i64 g1 = (ctx->G * (s + 1)) / S;

    i64 s_bins = 0, s_pieces = 0, s_toks = 0;
    i64 max_b = 0, max_m = 0;
    for (i64 g = g0; g < g1; ++g) {
        const BatchPlan *bp = &ctx->plans[g];
        s_bins += bp->nbins;
        s_pieces += bp->M;
        s_toks += bp->total_tokens;
        if (bp->nbins > max_b) max_b = bp->nbins;
        if (bp->M > max_m) max_m = bp->M;
    }

    size_t path_cap = strlen(ctx->split_dir) + 64;
    char *fpath = (char *)malloc(path_cap);
    if (!fpath) { __atomic_store_n(&ctx->err, HALO_E_OOM, __ATOMIC_RELAXED); return NULL; }
    snprintf(fpath, path_cap, "%s/data-%05d-of-%05d.arrow", ctx->split_dir, s, S);

    int fd = open(fpath, O_CREAT | O_WRONLY | O_TRUNC, 0644);
    free(fpath);
    if (fd < 0) { __atomic_store_n(&ctx->err, HALO_E_OOM, __ATOMIC_RELAXED); return NULL; }

    /* Compute 8-byte aligned IPC buffer sizes & offsets */
    i64 off_b = (s_bins + 1) * 4;
    i64 off_pad = (off_b + 7) & ~7LL;
    i64 val_b = s_toks * 4;
    i64 val_pad = (val_b + 7) & ~7LL;
    i64 slv_b = s_pieces * 4;
    i64 slv_pad = (slv_b + 7) & ~7LL;
    i64 o_val = off_pad;
    i64 o_slo = o_val + val_pad;
    i64 o_slv = o_slo + off_pad;
    i64 body_len = o_slv + slv_pad;

    u8 hdr[288];
    u32 cont = 0xFFFFFFFFu;
    u32 mlen = 280u;
    memcpy(hdr, &cont, 4);
    memcpy(hdr + 4, &mlen, 4);
    u8 *meta = hdr + 8;
    memcpy(meta, kArrowRbMetaTemplate, 280);
    put_i64_le(meta, 32, body_len);
    put_i64_le(meta, 64, s_bins);
    /* Buffers[8]: {0,0}, {0,off_b}, {o_val,0}, {o_val,val_b}, {o_slo,0}, {o_slo,off_b}, {o_slv,0}, {o_slv,slv_b} */
    put_i64_le(meta, 104, off_b);
    put_i64_le(meta, 112, o_val);
    put_i64_le(meta, 128, o_val);
    put_i64_le(meta, 136, val_b);
    put_i64_le(meta, 144, o_slo);
    put_i64_le(meta, 160, o_slo);
    put_i64_le(meta, 168, off_b);
    put_i64_le(meta, 176, o_slv);
    put_i64_le(meta, 192, o_slv);
    put_i64_le(meta, 200, slv_b);
    /* FieldNodes[4]: (s_bins,0), (s_toks,0), (s_bins,0), (s_pieces,0) */
    put_i64_le(meta, 216, s_bins);
    put_i64_le(meta, 232, s_toks);
    put_i64_le(meta, 248, s_bins);
    put_i64_le(meta, 264, s_pieces);

    const size_t WBUF_INTS = 65536u; /* 256 KB L2-resident streaming buffer */
    i32 *id_offs = (i32 *)calloc((size_t)(off_pad / 4), sizeof(i32));
    i32 *sl_offs = (i32 *)calloc((size_t)(off_pad / 4), sizeof(i32));
    i32 *sl_vals = (i32 *)calloc((size_t)(slv_pad > 0 ? (slv_pad / 4) : 1), sizeof(i32));
    i32 *wbuf = (i32 *)malloc(WBUF_INTS * sizeof(i32));
    i32 *cur_p = (i32 *)malloc((size_t)(max_b > 0 ? max_b : 1) * sizeof(i32));
    i32 *ord = (i32 *)malloc((size_t)(max_m > 0 ? max_m : 1) * sizeof(i32));
    if (!id_offs || !sl_offs || !sl_vals || !wbuf || !cur_p || !ord) {
        free(id_offs); free(sl_offs); free(sl_vals); free(wbuf); free(cur_p); free(ord);
        close(fd);
        __atomic_store_n(&ctx->err, HALO_E_OOM, __ATOMIC_RELAXED);
        return NULL;
    }

    i64 bi = 0;
    i32 tok_acc = 0, pc_acc = 0;
    for (i64 g = g0; g < g1; ++g) {
        const BatchPlan *bp = &ctx->plans[g];
        for (i64 b = 0; b < bp->nbins; ++b) {
            id_offs[bi] = tok_acc + (i32)bp->bin_tok_off[b];
            sl_offs[bi] = pc_acc + bp->bin_piece_off[b];
            bi++;
        }
        tok_acc += (i32)bp->total_tokens;
        pc_acc += (i32)bp->M;
    }
    id_offs[s_bins] = tok_acc;
    sl_offs[s_bins] = pc_acc;

    if (bfd_write_all(fd, ctx->schema_ipc, (size_t)ctx->schema_ipc_len) != 0 ||
        bfd_write_all(fd, hdr, sizeof(hdr)) != 0 ||
        bfd_write_all(fd, id_offs, (size_t)off_pad) != 0) {
        goto io_fail;
    }

    /* Stream input_ids values in exact bin order through 256 KB L2 buffer, filling sl_vals simultaneously! */
    size_t wpos = 0;
    i64 sl_pos = 0;
    void *const *cvals = ctx->chunk_vals;
    for (i64 g = g0; g < g1; ++g) {
        const BatchPlan *bp = &ctx->plans[g];
        i64 B = bp->nbins;
        i64 M = bp->M;
        if (B <= 0 || M <= 0) continue;
        memcpy(cur_p, bp->bin_piece_off, (size_t)B * sizeof(i32));
        for (i64 k = 0; k < M; ++k) {
            i32 b = bp->item_bin[k];
            ord[cur_p[b]++] = (i32)k;
        }
        for (i64 p = 0; p < M; ++p) {
            i32 k = ord[p];
            i32 w = bp->item_w[k];
            sl_vals[sl_pos++] = w;
            u64 pk = (u64)bp->item_src[k];
            u32 ci = (u32)(pk >> 32);
            u32 loff = (u32)(pk & 0xFFFFFFFFu);
            const i32 *src = ((const i32 *)cvals[ci]) + loff;
            if (wpos + (size_t)w > WBUF_INTS) {
                if (wpos > 0) {
                    if (bfd_write_all(fd, wbuf, wpos * 4u) != 0) goto io_fail;
                    wpos = 0;
                }
                if ((size_t)w > WBUF_INTS) {
                    if (bfd_write_all(fd, src, (size_t)w * 4u) != 0) goto io_fail;
                    continue;
                }
            }
            memcpy(wbuf + wpos, src, (size_t)w * 4u);
            wpos += (size_t)w;
        }
    }
    if (wpos > 0) {
        if (bfd_write_all(fd, wbuf, wpos * 4u) != 0) goto io_fail;
    }
    if (val_pad > val_b) {
        u8 zpad[8] = {0};
        if (bfd_write_all(fd, zpad, (size_t)(val_pad - val_b)) != 0) goto io_fail;
    }

    if (bfd_write_all(fd, sl_offs, (size_t)off_pad) != 0) goto io_fail;
    if (slv_pad > 0 && bfd_write_all(fd, sl_vals, (size_t)slv_pad) != 0) goto io_fail;

    {
        u8 eos[8] = {0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0};
        if (bfd_write_all(fd, eos, 8) != 0) goto io_fail;
    }

    free(id_offs); free(sl_offs); free(sl_vals); free(wbuf); free(cur_p); free(ord);
    close(fd);
    return NULL;

io_fail:
    free(id_offs); free(sl_offs); free(sl_vals); free(wbuf); free(cur_p); free(ord);
    close(fd);
    __atomic_store_n(&ctx->err, HALO_E_OOM, __ATOMIC_RELAXED);
    return NULL;
}

i32 halo_pack_bfd_to_arrow_files(
    void *const *chunk_offs,
    void *const *chunk_vals,
    const i64 *chunk_rows,
    i32 num_chunks,
    i64 seq_length,
    i32 overflow_mode,
    i64 batch_size,
    i32 num_threads,
    const char *split_dir,
    const u8 *schema_ipc,
    i32 schema_ipc_len,
    i32 num_shards,
    i64 *out_total_bins,
    i64 *out_total_tokens
) {
    if (!chunk_offs || !chunk_vals || !chunk_rows || num_chunks < 1 ||
        seq_length < 1 || seq_length > (1LL << 26) || batch_size < 1 ||
        !split_dir || !schema_ipc || schema_ipc_len < 8 || num_shards < 1 ||
        !out_total_bins || !out_total_tokens) {
        return HALO_E_BADARG;
    }
    *out_total_bins = 0;
    *out_total_tokens = 0;

    i64 *row_base = (i64 *)malloc((size_t)(num_chunks + 1) * sizeof(i64));
    if (!row_base) return HALO_E_OOM;
    i64 N = 0;
    for (i32 c = 0; c < num_chunks; ++c) {
        row_base[c] = N;
        N += chunk_rows[c];
    }
    row_base[num_chunks] = N;
    if (N == 0) { free(row_base); return HALO_E_BADARG; }

    i64 G = (N + batch_size - 1) / batch_size;
    int P = num_threads > 0 ? num_threads : 1;
    if ((i64)P > G) P = (int)G;
    if (P < 1) P = 1;
    i32 S = num_shards;
    if ((i64)S > G) S = (i32)G;
    if (S > P) S = P;
    if (S < 1) S = 1;

    BatchPlan *plans = (BatchPlan *)calloc((size_t)G, sizeof(BatchPlan));
    PackerWS *ws_arr = (PackerWS *)calloc((size_t)P, sizeof(PackerWS));
    if (!plans || !ws_arr) {
        free(row_base); free(plans); free(ws_arr);
        return HALO_E_OOM;
    }

    ChunkedBatchJob job;
    memset(&job, 0, sizeof(job));
    job.chunk_offs = chunk_offs;
    job.chunk_vals = chunk_vals;
    job.chunk_row_base = row_base;
    job.num_chunks = num_chunks;
    job.N = N;
    job.C = (i32)seq_length;
    job.overflow_mode = overflow_mode;
    job.batch_size = batch_size;
    job.G = G;
    job.elem_bytes = 4;
    job.plans = plans;
    job.ws_arr = ws_arr;
    job.err = HALO_OK;
    job.phase = 0;

    run_chunked_pool(&job, P);
    i32 st = job.err;

    i64 total_bins = 0, total_tokens = 0;
    if (st == HALO_OK) {
        for (i32 s = 0; s < S; ++s) {
            i64 g0 = (G * s) / S;
            i64 g1 = (G * (s + 1)) / S;
            i64 sb = 0, sp = 0, stoks = 0;
            for (i64 g = g0; g < g1; ++g) {
                sb += plans[g].nbins;
                sp += plans[g].M;
                stoks += plans[g].total_tokens;
            }
            if (sb <= 0 || stoks > (i64)INT32_MAX / 4 || sp > (i64)INT32_MAX / 4) {
                st = HALO_E_OVERFLOW_I32;
                break;
            }
            total_bins += sb;
            total_tokens += stoks;
        }
    }

    if (st == HALO_OK) {
        IpcShardCtx sctx = {plans, chunk_vals, split_dir, schema_ipc, schema_ipc_len, S, G, HALO_OK};
        if (S == 1) {
            IpcShardArg sa = {&sctx, 0};
            ipc_shard_writer_fn(&sa);
        } else {
            pthread_t *ths = (pthread_t *)malloc((size_t)(S - 1) * sizeof(pthread_t));
            IpcShardArg *sargs = (IpcShardArg *)malloc((size_t)S * sizeof(IpcShardArg));
            if (!ths || !sargs) {
                free(ths); free(sargs);
                st = HALO_E_OOM;
            } else {
                for (i32 s = 0; s < S; ++s) { sargs[s].ctx = &sctx; sargs[s].shard_idx = s; }
                int created = 0;
                for (i32 s = 1; s < S; ++s) {
                    if (pthread_create(&ths[created], NULL, ipc_shard_writer_fn, &sargs[s]) == 0) created++;
                    else ipc_shard_writer_fn(&sargs[s]);
                }
                ipc_shard_writer_fn(&sargs[0]);
                for (int i = 0; i < created; ++i) pthread_join(ths[i], NULL);
                free(ths); free(sargs);
                st = sctx.err;
            }
        }
        if (st == HALO_OK) {
            *out_total_bins = total_bins;
            *out_total_tokens = total_tokens;
        }
    }

    for (i64 g = 0; g < G; ++g) plan_free(&plans[g]);
    for (int t = 0; t < P; ++t) ws_free(&ws_arr[t]);
    free(plans);
    free(ws_arr);
    free(row_base);
    return st;
}
#endif /* HALO_BFD_2B */
