// Zero-Copy PyArrow + C++17 IS-BFD-FIFO Sequence Packer for Halo.
//
// Implements bit-exact parity with TRL / Halo `_pack_bfd`:
//   - Empty (length == 0) and top-level null sequences are dropped before packing.
//   - Overflow handling:
//       mode 0 ("truncate"): sequences longer than C are truncated to C tokens.
//       mode 1 ("split"):    sequences longer than C are split in-order into ceil(L / C)
//                            fragments of length C (and L % C remainder) before sorting.
//   - Sorting order: (weight descending, pre-sort item index ascending) — exact stable sort.
//   - Bin tie-breaking: minimum remaining space >= w; ties broken FIFO (earliest bin entering
//     that residual bucket, matching TRL's `defaultdict(deque).popleft()`).
//   - Outputs: packed column values, packed list offsets (int32 or int64 matching input),
//              and `seq_lengths` list array (int32 offsets, int32 or int64 child lengths).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <sys/mman.h>
#include <thread>
#include <vector>

namespace halo_bfd {

using i32 = int32_t;
using i64 = int64_t;
using u32 = uint32_t;
using u64 = uint64_t;
using u8 = uint8_t;

enum Status : i32 {
    OK = 0,
    E_NONMONO = -1,
    E_BADARG = -2,
    E_OVERFLOW_I32 = -3,
    E_OOM = -4,
};

static inline double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

static int default_thread_count() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        const int n = CPU_COUNT(&mask);
        if (n >= 1) return n;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? (int)hw : 1;
}

template <typename Fn>
static void parallel_run(int nthreads, Fn&& fn) {
    if (nthreads <= 1) {
        fn(0);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve((size_t)nthreads - 1);
    for (int t = 1; t < nthreads; ++t) {
        workers.emplace_back([&, t]() { fn(t); });
    }
    fn(0);
    for (auto& w : workers) {
        w.join();
    }
}

static inline bool is_valid_row(const u8* bitmap, i64 bit_off, i64 i) {
    if (!bitmap) return true;
    const u64 idx = (u64)(bit_off + i);
    return ((bitmap[idx >> 3] >> (idx & 7)) & 1u) != 0;
}

template <typename OffT>
static inline i64 read_len(const OffT* off, i64 i, const u8* bitmap, i64 bit_off) {
    if (!is_valid_row(bitmap, bit_off, i)) return 0;
    return (i64)off[i + 1] - (i64)off[i];
}

// Hierarchical 64-ary bitmap over [0, n): set / clear / smallest set index >= i in O(log_64 n).
struct Succ64 {
    int levels = 0;
    std::vector<u64> lv[8];

    void init(i64 n) {
        levels = 0;
        i64 m = n;
        do {
            m = (m + 63) / 64;
            lv[levels].assign((size_t)m + 1, 0);  // +1 zero guard word
            ++levels;
        } while (m > 1);
    }

    inline void set(i64 i) {
        for (int l = 0; l < levels; ++l) {
            u64& wd = lv[l][(size_t)(i >> 6)];
            const u64 old = wd;
            wd = old | (1ull << (i & 63));
            if (old) return;
            i >>= 6;
        }
    }

    inline void clear(i64 i) {
        for (int l = 0; l < levels; ++l) {
            u64& wd = lv[l][(size_t)(i >> 6)];
            wd &= ~(1ull << (i & 63));
            if (wd) return;
            i >>= 6;
        }
    }

    inline i64 next(i64 i) const {
        int l = 0;
        for (;;) {
            const i64 wi = i >> 6;
            if (wi >= (i64)lv[l].size()) return -1;
            const u64 m = lv[l][(size_t)wi] >> (i & 63);
            if (m) {
                i += __builtin_ctzll(m);
                break;
            }
            if (++l == levels) return -1;
            i = wi + 1;
        }
        while (l > 0) {
            --l;
            i = (i << 6) + __builtin_ctzll(lv[l][(size_t)i]);
        }
        return i;
    }
};

// Interval-Sweep BFD State Machine with intrusive FIFO queue per residual bucket.
struct Record {
    i64 off;
    i32 w, lo, hi, q;
};

struct ISMachineFIFO {
    struct Node {
        i32 lo, hi, next;
    };
    std::vector<i32> head, tail;
    Succ64 succ;
    std::vector<Node> pool;
    std::vector<i32> free_nodes;
    std::vector<i32> dw, dn;
    std::vector<Record> rec;
    i32 prepared_C = -1;
    i64 alive = 0;

    inline i32 new_node(i32 lo, i32 hi) {
        i32 id;
        if (!free_nodes.empty()) {
            id = free_nodes.back();
            free_nodes.pop_back();
        } else {
            id = (i32)pool.size();
            pool.push_back(Node());
        }
        pool[id].lo = lo;
        pool[id].hi = hi;
        pool[id].next = -1;
        ++alive;
        return id;
    }

    inline void push_back_bucket(i32 r, i32 id) {
        pool[id].next = -1;
        if (head[r] < 0) {
            head[r] = tail[r] = id;
            succ.set(r);
        } else {
            pool[tail[r]].next = id;
            tail[r] = id;
        }
    }

    inline void drop(i32 id) {
        free_nodes.push_back(id);
        --alive;
    }

    void prepare(i32 C) {
        if (prepared_C != C) {
            head.assign((size_t)C + 1, -1);
            tail.assign((size_t)C + 1, -1);
            succ.init((i64)C + 1);
            prepared_C = C;
        }
    }

    i32 run_core(i32 C) {
        alive = 0;
        const size_t D = dw.size();
        if (D == 0) {
            rec.clear();
            return 0;
        }
        prepare(C);
        pool.clear();
        pool.reserve(2 * D + 2);
        free_nodes.clear();
        rec.clear();

        const i32 wmin = dw[D - 1];
        i32 nb = 0;
        i64 off = 0;

        for (size_t s = 0; s < D; ++s) {
            const i32 w = dw[s];
            i32 rem = dn[s];
            i64 r = succ.next(w);
            while (r >= 0) {
                const i32 q = (i32)(r / w);
                const i32 rm = (i32)(r - (i64)q * w);
                i32 h = head[r];
                while (h >= 0 && rem > 0) {
                    const i32 lo = pool[h].lo;
                    const i32 hi = pool[h].hi;
                    const i64 cap = (i64)(hi - lo) * q;
                    if (cap <= rem) {
                        rec.push_back(Record{off, w, lo, hi, q});
                        off += cap;
                        rem -= (i32)cap;
                        const i32 nx = pool[h].next;
                        if (rm >= wmin) {
                            push_back_bucket(rm, h);
                        } else {
                            drop(h);
                        }
                        h = nx;
                    } else {
                        const i32 f = rem / q;
                        const i32 k = rem - f * q;
                        if (f > 0) {
                            rec.push_back(Record{off, w, lo, lo + f, q});
                            off += (i64)f * q;
                            if (rm >= wmin) {
                                push_back_bucket(rm, new_node(lo, lo + f));
                            }
                        }
                        if (k > 0) {
                            rec.push_back(Record{off, w, lo + f, lo + f + 1, k});
                            off += k;
                            push_back_bucket((i32)(r - (i64)k * w), new_node(lo + f, lo + f + 1));
                        }
                        const i32 mid = lo + f + (k ? 1 : 0);
                        if (mid < hi) {
                            pool[h].lo = mid;
                        } else {
                            const i32 nx = pool[h].next;
                            drop(h);
                            h = nx;
                        }
                        rem = 0;
                        break;
                    }
                }
                head[r] = h;
                if (h < 0) {
                    tail[r] = -1;
                    succ.clear(r);
                }
                if (rem == 0 || r == C) break;
                r = succ.next(r + 1);
            }
            if (rem > 0) {
                const i32 q = C / w;
                const i32 rm = C - q * w;
                const i32 f = rem / q;
                const i32 k = rem - f * q;
                if (f > 0) {
                    rec.push_back(Record{off, w, nb, nb + f, q});
                    off += (i64)f * q;
                    if (rm >= wmin) {
                        push_back_bucket(rm, new_node(nb, nb + f));
                    }
                    nb += f;
                }
                if (k > 0) {
                    rec.push_back(Record{off, w, nb, nb + 1, k});
                    off += k;
                    const i32 rk = C - k * w;
                    if (rk >= wmin) {
                        push_back_bucket(rk, new_node(nb, nb + 1));
                    }
                    nb += 1;
                }
            }
        }

        if (alive * 16 > (i64)C) {
            std::fill(head.begin(), head.end(), -1);
            succ.init((i64)C + 1);
        } else {
            for (i64 r = succ.next(0); r >= 0;) {
                const i64 nx = (r == C) ? -1 : succ.next(r + 1);
                head[r] = -1;
                succ.clear(r);
                r = nx;
            }
        }
        return nb;
    }

    i32 run_hist(const i64* hist, i32 C) {
        dw.clear();
        dn.clear();
        for (i32 v = C; v >= 1; --v) {
            if (hist[v] > 0) {
                dw.push_back(v);
                dn.push_back((i32)hist[v]);
            }
        }
        return run_core(C);
    }
};

struct ArrowPackedResult {
    i64 nbins;
    i64 total_pieces;
    i64 total_tokens;
    i32* out_offsets_i32;
    i64* out_offsets_i64;
    i32* seq_len_offsets;
    i32* seq_len_vals_i32;
    i64* seq_len_vals_i64;
    u8** col_values;
    i32 num_cols;
    i64 t_pass1_ns;
    i64 t_machine_ns;
    i64 t_scatter_ns;
    i64 T_records;
    i64 D_distinct;
    i32 path_used;
    i32 threads_used;
    i32 status;
};

struct HaloWS {
    std::vector<i64> hist, start, chunk_tab, chunk_m;
    std::vector<i32> order_i32;
    std::vector<i64> order_off;
    std::vector<u64> keys, tmp_keys;
    std::vector<i64> frag_off;
    std::vector<i32> diff_piece, cur_piece;
    std::vector<i64> diff_tok, cur_tok;
    ISMachineFIFO M;
};

static inline void free_result_buffers(ArrowPackedResult* res) {
    if (!res) return;
    std::free(res->out_offsets_i32);
    std::free(res->out_offsets_i64);
    std::free(res->seq_len_offsets);
    std::free(res->seq_len_vals_i32);
    std::free(res->seq_len_vals_i64);
    if (res->col_values) {
        for (i32 c = 0; c < res->num_cols; ++c) {
            std::free(res->col_values[c]);
        }
        std::free(res->col_values);
    }
    std::memset(res, 0, sizeof(*res));
}

static Status init_empty_result(ArrowPackedResult* res, i32 num_cols, i32 off_is_i64, i32 path, i32 threads) {
    res->nbins = 0;
    res->total_pieces = 0;
    res->total_tokens = 0;
    res->num_cols = num_cols;
    res->path_used = path;
    res->threads_used = threads;
    res->T_records = 0;
    res->D_distinct = 0;
    res->seq_len_offsets = (i32*)std::malloc(sizeof(i32));
    if (!res->seq_len_offsets) return E_OOM;
    res->seq_len_offsets[0] = 0;
    if (off_is_i64) {
        res->out_offsets_i64 = (i64*)std::malloc(sizeof(i64));
        if (!res->out_offsets_i64) {
            free_result_buffers(res);
            return E_OOM;
        }
        res->out_offsets_i64[0] = 0;
    } else {
        res->out_offsets_i32 = (i32*)std::malloc(sizeof(i32));
        if (!res->out_offsets_i32) {
            free_result_buffers(res);
            return E_OOM;
        }
        res->out_offsets_i32[0] = 0;
    }
    res->col_values = (u8**)std::calloc((size_t)num_cols, sizeof(u8*));
    if (!res->col_values) {
        free_result_buffers(res);
        return E_OOM;
    }
    res->status = OK;
    return OK;
}

static inline void* alloc_buf(size_t nbytes) {
    if (nbytes == 0) return nullptr;
    if (nbytes >= (2u << 20)) {
        void* p = nullptr;
        if (posix_memalign(&p, 2u << 20, nbytes) == 0) {
            madvise(p, nbytes, MADV_HUGEPAGE);
            return p;
        }
    }
    return std::malloc(nbytes);
}

static Status alloc_output_buffers(
    ArrowPackedResult* res, i64 B64, i64 M, i64 total_tokens,
    i32 num_cols, const i32* col_elem_bytes, i32 off_is_i64
) {
    if (B64 > (i64)INT32_MAX || M > (i64)INT32_MAX) return E_OVERFLOW_I32;
    if (!off_is_i64 && total_tokens > (i64)INT32_MAX) return E_OVERFLOW_I32;
    const i32 B = (i32)B64;
    res->nbins = B;
    res->total_pieces = M;
    res->total_tokens = total_tokens;
    res->num_cols = num_cols;
    res->seq_len_offsets = (i32*)alloc_buf((size_t)(B + 1) * sizeof(i32));
    if (!res->seq_len_offsets) return E_OOM;
    if (off_is_i64) {
        res->out_offsets_i64 = (i64*)alloc_buf((size_t)(B + 1) * sizeof(i64));
        res->seq_len_vals_i64 = M > 0 ? (i64*)alloc_buf((size_t)M * sizeof(i64)) : nullptr;
        if (!res->out_offsets_i64 || (M > 0 && !res->seq_len_vals_i64)) {
            free_result_buffers(res);
            return E_OOM;
        }
    } else {
        res->out_offsets_i32 = (i32*)alloc_buf((size_t)(B + 1) * sizeof(i32));
        res->seq_len_vals_i32 = M > 0 ? (i32*)alloc_buf((size_t)M * sizeof(i32)) : nullptr;
        if (!res->out_offsets_i32 || (M > 0 && !res->seq_len_vals_i32)) {
            free_result_buffers(res);
            return E_OOM;
        }
    }
    res->col_values = (u8**)std::calloc((size_t)num_cols, sizeof(u8*));
    if (!res->col_values) {
        free_result_buffers(res);
        return E_OOM;
    }
    if (total_tokens > 0) {
        for (i32 c = 0; c < num_cols; ++c) {
            res->col_values[c] = (u8*)alloc_buf((size_t)total_tokens * (size_t)col_elem_bytes[c]);
            if (!res->col_values[c]) {
                free_result_buffers(res);
                return E_OOM;
            }
        }
    }
    return OK;
}

template <typename OffT>
static void build_small_keys_and_sort(
    HaloWS& ws, const OffT* in_off, i64 r0, i64 r1, i32 C,
    const u8* bitmap, i64 bit_off, i64 M, bool has_split,
    i32* out_bins, ISMachineFIFO& mach, std::vector<i32>& ord32, std::vector<i64>& ordoff
) {
    ws.keys.resize((size_t)M);
    u64* a = ws.keys.data();
    i64 n = 0;
    if (has_split) {
        ws.frag_off.resize((size_t)M);
        i64* fo = ws.frag_off.data();
        for (i64 i = r0; i < r1; ++i) {
            const i64 d = read_len(in_off, i, bitmap, bit_off);
            if (d <= 0) continue;
            const i64 base = (i64)in_off[i];
            if (d <= C) {
                fo[n] = base;
                a[n] = ((u64)(u32)(C - (i32)d) << 32) | (u32)n;
                ++n;
            } else {
                const i64 f = d / C;
                const i32 r = (i32)(d - f * C);
                for (i64 q = 0; q < f; ++q) {
                    fo[n] = base + q * C;
                    a[n] = (u32)n;
                    ++n;
                }
                if (r > 0) {
                    fo[n] = base + f * C;
                    a[n] = ((u64)(u32)(C - r) << 32) | (u32)n;
                    ++n;
                }
            }
        }
    } else {
        for (i64 i = r0; i < r1; ++i) {
            const i64 d = read_len(in_off, i, bitmap, bit_off);
            if (d <= 0) continue;
            const i32 w = (d > C) ? C : (i32)d;
            a[n++] = ((u64)(u32)(C - w) << 32) | (u32)(i - r0);
        }
    }

    if (M < 64) {
        std::sort(a, a + M);
    } else {
        ws.tmp_keys.resize((size_t)M);
        u64* b = ws.tmp_keys.data();
        int passes = 0;
        for (int sh = 32; sh < 64 && ((u64)(u32)C >> (sh - 32)) != 0; sh += 8) {
            u32 cnt[257] = {0};
            for (i64 i = 0; i < M; ++i) ++cnt[((a[i] >> sh) & 255) + 1];
            for (int d = 0; d < 256; ++d) cnt[d + 1] += cnt[d];
            for (i64 i = 0; i < M; ++i) b[cnt[(a[i] >> sh) & 255]++] = a[i];
            std::swap(a, b);
            ++passes;
        }
        if (passes & 1) std::memcpy(ws.keys.data(), a, (size_t)M * sizeof(u64));
        a = ws.keys.data();
    }

    mach.dw.clear();
    mach.dn.clear();
    for (i64 p = 0; p < M;) {
        const u64 hk = a[p] >> 32;
        i64 e = p + 1;
        while (e < M && (a[e] >> 32) == hk) ++e;
        mach.dw.push_back(C - (i32)hk);
        mach.dn.push_back((i32)(e - p));
        p = e;
    }

    *out_bins = mach.run_core(C);
    if (has_split) {
        ordoff.resize((size_t)M);
        const i64* fo = ws.frag_off.data();
        i64* oo = ordoff.data();
        for (i64 p = 0; p < M; ++p) oo[p] = fo[(u32)a[p]];
    } else {
        ord32.resize((size_t)M);
        i32* o32 = ord32.data();
        for (i64 p = 0; p < M; ++p) o32[p] = (i32)(r0 + (u32)a[p]);
    }
}

template <typename OffT>
static void assemble_arrow_range(
    i32 blo_bin, i32 bhi_bin,
    const Record* rec, i32 T,
    const OffT* in_off, bool has_split,
    const i32* order_i32, const i64* order_off,
    i32* cur_piece, i64* cur_tok,
    i32* seq_len_vals_i32, i64* seq_len_vals_i64,
    i32 off_is_i64, i32 num_cols,
    const u8* const* src_vals, const i32* eb, u8* const* dst_vals
) {
    const bool one_col = (num_cols == 1);
    const i32 eb0 = eb[0];
    const u8* src0 = src_vals[0];
    u8* dst0 = dst_vals[0];

    for (i32 k = 0; k < T; ++k) {
        const Record& R = rec[k];
        if (R.hi <= blo_bin || R.lo >= bhi_bin) continue;
        const i32 blo = R.lo > blo_bin ? R.lo : blo_bin;
        const i32 bhi = R.hi < bhi_bin ? R.hi : bhi_bin;
        const i32 w = R.w;
        const i32 q = R.q;
        i64 p_base = R.off + (i64)(blo - R.lo) * q;

        for (i32 b = blo; b < bhi; ++b) {
            const i32 p_dst = cur_piece[b];
            cur_piece[b] = p_dst + q;
            const i64 t_dst = cur_tok[b];
            cur_tok[b] = t_dst + (i64)q * w;

            if (off_is_i64) {
                for (i32 j = 0; j < q; ++j) seq_len_vals_i64[p_dst + j] = (i64)w;
            } else {
                for (i32 j = 0; j < q; ++j) seq_len_vals_i32[p_dst + j] = w;
            }

            if (one_col) {
                const size_t nbytes = (size_t)w * (size_t)eb0;
                u8* dptr = dst0 + (size_t)t_dst * (size_t)eb0;
                for (i32 j = 0; j < q; ++j) {
                    const i64 src_tok = has_split ? order_off[p_base + j] : (i64)in_off[order_i32[p_base + j]];
                    std::memcpy(dptr, src0 + (size_t)src_tok * (size_t)eb0, nbytes);
                    dptr += nbytes;
                }
            } else {
                for (i32 j = 0; j < q; ++j) {
                    const i64 src_tok = has_split ? order_off[p_base + j] : (i64)in_off[order_i32[p_base + j]];
                    const i64 d_tok = t_dst + (i64)j * w;
                    for (i32 c = 0; c < num_cols; ++c) {
                        const size_t c_eb = (size_t)eb[c];
                        std::memcpy(
                            dst_vals[c] + (size_t)d_tok * c_eb,
                            src_vals[c] + (size_t)src_tok * c_eb,
                            (size_t)w * c_eb
                        );
                    }
                }
            }
            p_base += q;
        }
    }
}

template <typename OffT>
static Status finalize_from_records(
    HaloWS& ws, ArrowPackedResult* res,
    i32 B, i64 M, bool has_split,
    const OffT* in_off,
    i32 num_cols, const u8* const* src_vals, const i32* eb, i32 off_is_i64,
    int P
) {
    const Record* rec = ws.M.rec.data();
    const i32 T = (i32)ws.M.rec.size();

    ws.diff_piece.assign((size_t)B + 1, 0);
    ws.diff_tok.assign((size_t)B + 1, 0);
    i32* dp = ws.diff_piece.data();
    i64* dt = ws.diff_tok.data();

    for (i32 k = 0; k < T; ++k) {
        const Record& R = rec[k];
        dp[R.lo] += R.q;
        dp[R.hi] -= R.q;
        const i64 tok = (i64)R.q * R.w;
        dt[R.lo] += tok;
        dt[R.hi] -= tok;
    }

    ws.cur_piece.resize((size_t)B);
    ws.cur_tok.resize((size_t)B);
    i32* cp = ws.cur_piece.data();
    i64* ct = ws.cur_tok.data();

    i64 acc_p = 0, acc_t = 0;
    i64 run_p = 0, run_t = 0;
    for (i32 b = 0; b < B; ++b) {
        acc_p += dp[b];
        acc_t += dt[b];
        cp[b] = (i32)run_p;
        ct[b] = run_t;
        run_p += acc_p;
        run_t += acc_t;
    }

    const Status st = alloc_output_buffers(res, B, M, run_t, num_cols, eb, off_is_i64);
    if (st != OK) return st;

    std::memcpy(res->seq_len_offsets, cp, (size_t)B * sizeof(i32));
    res->seq_len_offsets[B] = (i32)run_p;
    if (off_is_i64) {
        std::memcpy(res->out_offsets_i64, ct, (size_t)B * sizeof(i64));
        res->out_offsets_i64[B] = run_t;
    } else {
        i32* oo = res->out_offsets_i32;
        for (i32 b = 0; b < B; ++b) oo[b] = (i32)ct[b];
        oo[B] = (i32)run_t;
    }

    const i32* ord32 = ws.order_i32.data();
    const i64* ordoff = ws.order_off.data();
    auto run_slice = [&](i32 blo, i32 bhi) {
        if (blo >= bhi) return;
        assemble_arrow_range<OffT>(
            blo, bhi, rec, T, in_off, has_split, ord32, ordoff, cp, ct,
            res->seq_len_vals_i32, res->seq_len_vals_i64, off_is_i64,
            num_cols, src_vals, eb, res->col_values
        );
    };

    if (P <= 1 || B < 64 || run_t < 16384) {
        run_slice(0, B);
    } else {
        const i32* sl_off = res->seq_len_offsets;
        std::vector<i32> bsplit((size_t)P + 1);
        bsplit[0] = 0;
        bsplit[P] = B;
        const i64 tot_work = (i64)M * 16 + run_t;
        for (int t = 1; t < P; ++t) {
            const i64 target = tot_work * t / P;
            i32 lo = bsplit[t - 1], hi = B;
            while (lo < hi) {
                const i32 mid = lo + (hi - lo) / 2;
                const i64 tok_m = off_is_i64 ? res->out_offsets_i64[mid] : (i64)res->out_offsets_i32[mid];
                const i64 w_m = (i64)sl_off[mid] * 16 + tok_m;
                if (w_m < target) lo = mid + 1;
                else hi = mid;
            }
            bsplit[t] = lo;
        }
        parallel_run(P, [&](int tid) { run_slice(bsplit[tid], bsplit[tid + 1]); });
    }
    return OK;
}

template <typename OffT>
static Status pack_small_impl(
    HaloWS& ws, ArrowPackedResult* res,
    const OffT* in_off, i64 N, i32 C,
    const u8* bitmap, i64 bit_off,
    i32 num_cols, const u8* const* src_vals, const i32* eb, i32 off_is_i64,
    i64 M, bool has_split, int P, double t0
) {
    if (M > (i64)INT32_MAX || (N > (i64)INT32_MAX && !has_split)) return E_OVERFLOW_I32;

    const double t_m0 = now_s();
    i32 B = 0;
    build_small_keys_and_sort(ws, in_off, 0, N, C, bitmap, bit_off, M, has_split, &B, ws.M, ws.order_i32, ws.order_off);
    const double t_m1 = now_s();

    const Status st = finalize_from_records(ws, res, B, M, has_split, in_off, num_cols, src_vals, eb, off_is_i64, P);
    const double t3 = now_s();

    res->t_pass1_ns = (i64)((t_m0 - t0) * 1e9);
    res->t_machine_ns = (i64)((t_m1 - t_m0) * 1e9);
    res->t_scatter_ns = (i64)((t3 - t_m1) * 1e9);
    res->T_records = (i64)ws.M.rec.size();
    res->D_distinct = (i64)ws.M.dw.size();
    res->path_used = 1;
    res->threads_used = P;
    res->status = st;
    return st;
}

template <typename OffT>
static Status pack_dense_1t(
    HaloWS& ws, ArrowPackedResult* res,
    const OffT* in_off, i64 N, i32 C, i32 overflow_mode,
    const u8* bitmap, i64 bit_off,
    i32 num_cols, const u8* const* src_vals, const i32* eb, i32 off_is_i64
) {
    const double t0 = now_s();
    const size_t W = (size_t)C + 2;
    ws.hist.assign(W, 0);
    ws.start.resize(W);
    i64* hist = ws.hist.data();
    i64* start = ws.start.data();

    i64 M = 0;
    bool has_split = false;
    for (i64 i = 0; i < N; ++i) {
        if (!is_valid_row(bitmap, bit_off, i)) continue;
        const i64 d = (i64)in_off[i + 1] - (i64)in_off[i];
        if (d < 0) return E_NONMONO;
        if (d == 0) continue;
        if (overflow_mode == 0 || d <= C) {
            ++hist[(d > C) ? C : (i32)d];
            ++M;
        } else {
            has_split = true;
            const i64 f = d / C;
            const i32 r = (i32)(d - f * C);
            hist[C] += f;
            if (r > 0) ++hist[r];
            M += f + (r > 0 ? 1 : 0);
        }
    }
    if (M == 0) {
        const double t1 = now_s();
        res->t_pass1_ns = (i64)((t1 - t0) * 1e9);
        return init_empty_result(res, num_cols, off_is_i64, 2, 1);
    }
    if (M > (i64)INT32_MAX || (N > (i64)INT32_MAX && !has_split)) return E_OVERFLOW_I32;

    i64 run = 0;
    for (i32 v = C; v >= 1; --v) {
        start[v] = run;
        run += hist[v];
    }

    if (has_split) {
        ws.order_off.resize((size_t)M);
        i64* oo = ws.order_off.data();
        for (i64 i = 0; i < N; ++i) {
            if (!is_valid_row(bitmap, bit_off, i)) continue;
            const i64 d = (i64)in_off[i + 1] - (i64)in_off[i];
            if (d <= 0) continue;
            const i64 base = (i64)in_off[i];
            if (d <= C) {
                oo[start[d]++] = base;
            } else {
                const i64 f = d / C;
                const i32 r = (i32)(d - f * C);
                for (i64 q = 0; q < f; ++q) oo[start[C]++] = base + q * C;
                if (r > 0) oo[start[r]++] = base + f * C;
            }
        }
    } else {
        ws.order_i32.resize((size_t)M);
        i32* o32 = ws.order_i32.data();
        for (i64 i = 0; i < N; ++i) {
            if (!is_valid_row(bitmap, bit_off, i)) continue;
            const i64 d = (i64)in_off[i + 1] - (i64)in_off[i];
            if (d <= 0) continue;
            const i32 w = (d > C) ? C : (i32)d;
            o32[start[w]++] = (i32)i;
        }
    }

    const double t1 = now_s();
    const i32 B = ws.M.run_hist(hist, C);
    const double t2 = now_s();

    const Status st = finalize_from_records(ws, res, B, M, has_split, in_off, num_cols, src_vals, eb, off_is_i64, 1);
    const double t3 = now_s();

    res->t_pass1_ns = (i64)((t1 - t0) * 1e9);
    res->t_machine_ns = (i64)((t2 - t1) * 1e9);
    res->t_scatter_ns = (i64)((t3 - t2) * 1e9);
    res->T_records = (i64)ws.M.rec.size();
    res->D_distinct = (i64)ws.M.dw.size();
    res->path_used = 2;
    res->threads_used = 1;
    res->status = st;
    return st;
}

template <typename OffT>
static Status pack_dense_par(
    HaloWS& ws, ArrowPackedResult* res,
    const OffT* in_off, i64 N, i32 C, i32 overflow_mode,
    const u8* bitmap, i64 bit_off,
    i32 num_cols, const u8* const* src_vals, const i32* eb, i32 off_is_i64,
    int P
) {
    if (P <= 1) {
        return pack_dense_1t(ws, res, in_off, N, C, overflow_mode, bitmap, bit_off, num_cols, src_vals, eb, off_is_i64);
    }

    const double t0 = now_s();
    const int K = P;
    const size_t W = (size_t)C + 2;
    ws.hist.resize(W);
    ws.start.resize(W);
    ws.chunk_tab.resize(W * (size_t)K);
    ws.chunk_m.resize((size_t)K);

    i64* hist = ws.hist.data();
    i64* start = ws.start.data();
    i64* tab = ws.chunk_tab.data();
    i64* cm = ws.chunk_m.data();

    std::atomic<int> bad_neg{0};
    std::atomic<int> any_split{0};

    parallel_run(K, [&](int c) {
        const i64 a = N * c / K;
        const i64 b = N * (c + 1) / K;
        i64* h = tab + W * (size_t)c;
        std::memset(h, 0, sizeof(i64) * W);
        i64 m_local = 0;
        int split_local = 0;

        for (i64 i = a; i < b; ++i) {
            if (!is_valid_row(bitmap, bit_off, i)) continue;
            const i64 d = (i64)in_off[i + 1] - (i64)in_off[i];
            if (d < 0) {
                bad_neg.store(1, std::memory_order_relaxed);
                break;
            }
            if (d == 0) continue;
            if (overflow_mode == 0 || d <= C) {
                ++h[(d > C) ? C : (i32)d];
                ++m_local;
            } else {
                split_local = 1;
                const i64 f = d / C;
                const i32 r = (i32)(d - f * C);
                h[C] += f;
                if (r > 0) ++h[r];
                m_local += f + (r > 0 ? 1 : 0);
            }
        }
        cm[c] = m_local;
        if (split_local) any_split.store(1, std::memory_order_relaxed);
    });

    if (bad_neg.load(std::memory_order_relaxed)) return E_NONMONO;

    i64 M = 0;
    for (int cc = 0; cc < K; ++cc) M += cm[cc];
    if (M == 0) {
        const double t1 = now_s();
        res->t_pass1_ns = (i64)((t1 - t0) * 1e9);
        return init_empty_result(res, num_cols, off_is_i64, 2, K);
    }

    const bool has_split = (any_split.load(std::memory_order_relaxed) != 0);
    if (M > (i64)INT32_MAX || (N > (i64)INT32_MAX && !has_split)) return E_OVERFLOW_I32;

    for (i32 v = 1; v <= C; ++v) {
        i64 tot = 0;
        for (int cc = 0; cc < K; ++cc) {
            i64* hc = tab + W * (size_t)cc;
            const i64 x = hc[v];
            hc[v] = tot;
            tot += x;
        }
        hist[v] = tot;
    }

    i64 run = 0;
    for (i32 v = C; v >= 1; --v) {
        start[v] = run;
        run += hist[v];
    }
    if (has_split) ws.order_off.resize((size_t)M);
    else ws.order_i32.resize((size_t)M);

    const double t1 = now_s();
    i32 B = 0;
    double t_mach = 0.0;
    std::atomic<int> next_chunk{0};

    auto scatter_chunk = [&](int cc) {
        i64* hcc = tab + W * (size_t)cc;
        for (i32 v = 1; v <= C; ++v) hcc[v] += start[v];
        const i64 ca = N * cc / K;
        const i64 cb = N * (cc + 1) / K;
        if (has_split) {
            i64* oo = ws.order_off.data();
            for (i64 i = ca; i < cb; ++i) {
                if (!is_valid_row(bitmap, bit_off, i)) continue;
                const i64 d = (i64)in_off[i + 1] - (i64)in_off[i];
                if (d <= 0) continue;
                const i64 base = (i64)in_off[i];
                if (d <= C) {
                    oo[hcc[d]++] = base;
                } else {
                    const i64 f = d / C;
                    const i32 r = (i32)(d - f * C);
                    for (i64 q = 0; q < f; ++q) oo[hcc[C]++] = base + q * C;
                    if (r > 0) oo[hcc[r]++] = base + f * C;
                }
            }
        } else {
            i32* o32 = ws.order_i32.data();
            for (i64 i = ca; i < cb; ++i) {
                if (!is_valid_row(bitmap, bit_off, i)) continue;
                const i64 d = (i64)in_off[i + 1] - (i64)in_off[i];
                if (d <= 0) continue;
                const i32 w = (d > C) ? C : (i32)d;
                o32[hcc[w]++] = (i32)i;
            }
        }
    };

    parallel_run(K, [&](int tid) {
        if (tid == 0) {
            const double sm0 = now_s();
            B = ws.M.run_hist(hist, C);
            t_mach = now_s() - sm0;
        }
        for (;;) {
            const int cc = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (cc >= K) break;
            scatter_chunk(cc);
        }
    });

    const double t2 = now_s();
    const Status st = finalize_from_records(ws, res, B, M, has_split, in_off, num_cols, src_vals, eb, off_is_i64, K);
    const double t3 = now_s();

    res->t_pass1_ns = (i64)((t1 - t0) * 1e9);
    res->t_machine_ns = (i64)(t_mach * 1e9);
    res->t_scatter_ns = (i64)(((t3 - t2) + ((t2 - t1) - t_mach > 0 ? (t2 - t1) - t_mach : 0)) * 1e9);
    res->T_records = (i64)ws.M.rec.size();
    res->D_distinct = (i64)ws.M.dw.size();
    res->path_used = 2;
    res->threads_used = K;
    res->status = st;
    return st;
}

template <typename OffT>
static Status pack_dispatch(
    HaloWS& ws, ArrowPackedResult* res,
    const OffT* in_off, i64 N, i64 C64, i32 overflow_mode,
    const u8* bitmap, i64 bit_off,
    i32 num_cols, const u8* const* src_vals, const i32* eb, i32 off_is_i64,
    i32 nthreads, i32 algo
) {
    if (N < 0 || C64 < 1 || C64 > (1LL << 26) || (overflow_mode != 0 && overflow_mode != 1) ||
        num_cols < 1 || !src_vals || !eb || (N > 0 && !in_off)) {
        return E_BADARG;
    }
    const i32 C = (i32)C64;
    if (N == 0) {
        return init_empty_result(res, num_cols, off_is_i64, 1, 1);
    }
    int P = nthreads > 0 ? nthreads : default_thread_count();
    if (P < 1) P = 1;

    if (algo == 1 || (algo == 0 && 4 * N < (i64)C)) {
        const double t0 = now_s();
        i64 M = 0;
        bool has_split = false;
        for (i64 i = 0; i < N; ++i) {
            if (!is_valid_row(bitmap, bit_off, i)) continue;
            const i64 d = (i64)in_off[i + 1] - (i64)in_off[i];
            if (d < 0) return E_NONMONO;
            if (d == 0) continue;
            if (overflow_mode == 0 || d <= C) {
                ++M;
            } else {
                has_split = true;
                M += d / C + ((d % C) > 0 ? 1 : 0);
            }
        }
        if (M == 0) {
            const double t1 = now_s();
            res->t_pass1_ns = (i64)((t1 - t0) * 1e9);
            return init_empty_result(res, num_cols, off_is_i64, 1, 1);
        }
        if (algo == 1 || 4 * M < (i64)C) {
            return pack_small_impl(ws, res, in_off, N, C, bitmap, bit_off, num_cols, src_vals, eb, off_is_i64, M, has_split, P, t0);
        }
    }

    return pack_dense_par(ws, res, in_off, N, C, overflow_mode, bitmap, bit_off, num_cols, src_vals, eb, off_is_i64, P);
}

struct BatchPlan {
    i64 row_start = 0;
    i64 row_count = 0;
    i64 M = 0;
    i32 nbins = 0;
    i64 total_tokens = 0;
    bool has_split = false;
    std::vector<Record> rec;
    std::vector<i32> order_i32;
    std::vector<i64> order_off;
    std::vector<i32> bin_piece_off;
    std::vector<i64> bin_tok_off;
    i64 bin_base = 0;
    i64 piece_base = 0;
    i64 tok_base = 0;
};

template <typename OffT>
static Status pack_batches_impl(
    ArrowPackedResult* res,
    const OffT* in_off, i64 N, i64 C64, i32 overflow_mode, i64 batch_size,
    const u8* bitmap, i64 bit_off,
    i32 num_cols, const u8* const* src_vals, const i32* eb, i32 off_is_i64,
    i32 nthreads
) {
    if (N < 0 || C64 < 1 || C64 > (1LL << 26) || (overflow_mode != 0 && overflow_mode != 1) ||
        batch_size < 1 || num_cols < 1 || !src_vals || !eb || (N > 0 && !in_off)) {
        return E_BADARG;
    }
    if (N > (i64)INT32_MAX) return E_OVERFLOW_I32;
    const i32 C = (i32)C64;
    if (N == 0) {
        return init_empty_result(res, num_cols, off_is_i64, 4, 1);
    }

    const double t0 = now_s();
    const i64 G = (N + batch_size - 1) / batch_size;
    int P = nthreads > 0 ? nthreads : default_thread_count();
    if (P > G) P = (int)G;
    if (P < 1) P = 1;

    std::vector<BatchPlan> plans((size_t)G);
    std::vector<HaloWS> t_ws((size_t)P);
    std::atomic<int> bad_neg{0};
    std::atomic<int> overflow_err{0};
    std::atomic<i64> next_g1{0};

    parallel_run(P, [&](int tid) {
        HaloWS& ws = t_ws[(size_t)tid];
        for (;;) {
            if (bad_neg.load(std::memory_order_relaxed) || overflow_err.load(std::memory_order_relaxed)) break;
            const i64 g = next_g1.fetch_add(1, std::memory_order_relaxed);
            if (g >= G) break;

            const i64 r0 = g * batch_size;
            const i64 r1 = std::min(N, r0 + batch_size);
            BatchPlan& bp = plans[(size_t)g];
            bp.row_start = r0;
            bp.row_count = r1 - r0;

            i64 M = 0;
            bool has_split = false;
            for (i64 i = r0; i < r1; ++i) {
                if (!is_valid_row(bitmap, bit_off, i)) continue;
                const i64 d = (i64)in_off[i + 1] - (i64)in_off[i];
                if (d < 0) {
                    bad_neg.store(1, std::memory_order_relaxed);
                    break;
                }
                if (d == 0) continue;
                if (overflow_mode == 0 || d <= C) {
                    ++M;
                } else {
                    has_split = true;
                    M += d / C + ((d % C) > 0 ? 1 : 0);
                }
            }
            if (bad_neg.load(std::memory_order_relaxed) || M == 0) continue;
            if (M > (i64)INT32_MAX) {
                overflow_err.store(1, std::memory_order_relaxed);
                break;
            }

            bp.M = M;
            bp.has_split = has_split;
            ISMachineFIFO& mach = ws.M;

            if (4 * M < (i64)C) {
                build_small_keys_and_sort(
                    ws, in_off, r0, r1, C, bitmap, bit_off, M, has_split,
                    &bp.nbins, mach, bp.order_i32, bp.order_off
                );
            } else {
                const size_t W = (size_t)C + 2;
                ws.hist.assign(W, 0);
                ws.start.resize(W);
                i64* hist = ws.hist.data();
                i64* start = ws.start.data();
                for (i64 i = r0; i < r1; ++i) {
                    if (!is_valid_row(bitmap, bit_off, i)) continue;
                    const i64 d = (i64)in_off[i + 1] - (i64)in_off[i];
                    if (d <= 0) continue;
                    if (overflow_mode == 0 || d <= C) {
                        ++hist[d > C ? C : (i32)d];
                    } else {
                        const i64 f = d / C;
                        const i32 r = (i32)(d - f * C);
                        hist[C] += f;
                        if (r > 0) ++hist[r];
                    }
                }
                i64 run = 0;
                for (i32 v = C; v >= 1; --v) {
                    start[v] = run;
                    run += hist[v];
                }
                if (has_split) {
                    bp.order_off.resize((size_t)M);
                    for (i64 i = r0; i < r1; ++i) {
                        if (!is_valid_row(bitmap, bit_off, i)) continue;
                        const i64 d = (i64)in_off[i + 1] - (i64)in_off[i];
                        if (d <= 0) continue;
                        const i64 base = (i64)in_off[i];
                        if (d <= C) {
                            bp.order_off[start[d]++] = base;
                        } else {
                            const i64 f = d / C;
                            const i32 r = (i32)(d - f * C);
                            for (i64 q = 0; q < f; ++q) bp.order_off[start[C]++] = base + q * C;
                            if (r > 0) bp.order_off[start[r]++] = base + f * C;
                        }
                    }
                } else {
                    bp.order_i32.resize((size_t)M);
                    for (i64 i = r0; i < r1; ++i) {
                        if (!is_valid_row(bitmap, bit_off, i)) continue;
                        const i64 d = (i64)in_off[i + 1] - (i64)in_off[i];
                        if (d <= 0) continue;
                        bp.order_i32[start[d > C ? C : (i32)d]++] = (i32)i;
                    }
                }
                bp.nbins = mach.run_hist(hist, C);
            }

            bp.rec.swap(mach.rec);
            const i32 B = bp.nbins;
            ws.diff_piece.assign((size_t)B + 1, 0);
            ws.diff_tok.assign((size_t)B + 1, 0);
            for (const Record& R : bp.rec) {
                ws.diff_piece[R.lo] += R.q;
                ws.diff_piece[R.hi] -= R.q;
                const i64 tk = (i64)R.q * R.w;
                ws.diff_tok[R.lo] += tk;
                ws.diff_tok[R.hi] -= tk;
            }
            bp.bin_piece_off.resize((size_t)B + 1);
            bp.bin_tok_off.resize((size_t)B + 1);
            i64 ap = 0, at = 0, rp = 0, rt = 0;
            for (i32 b = 0; b < B; ++b) {
                ap += ws.diff_piece[b];
                at += ws.diff_tok[b];
                bp.bin_piece_off[b] = (i32)rp;
                bp.bin_tok_off[b] = rt;
                rp += ap;
                rt += at;
            }
            bp.bin_piece_off[B] = (i32)rp;
            bp.bin_tok_off[B] = rt;
            bp.total_tokens = rt;
        }
    });

    if (bad_neg.load(std::memory_order_relaxed)) return E_NONMONO;
    if (overflow_err.load(std::memory_order_relaxed)) return E_OVERFLOW_I32;

    const double t1 = now_s();

    i64 total_bins = 0, total_pieces = 0, total_tokens = 0, total_recs = 0;
    for (i64 g = 0; g < G; ++g) {
        BatchPlan& bp = plans[(size_t)g];
        bp.bin_base = total_bins;
        bp.piece_base = total_pieces;
        bp.tok_base = total_tokens;
        total_bins += bp.nbins;
        total_pieces += bp.M;
        total_tokens += bp.total_tokens;
        total_recs += (i64)bp.rec.size();
    }

    if (total_bins == 0) {
        res->t_pass1_ns = (i64)((t1 - t0) * 1e9);
        return init_empty_result(res, num_cols, off_is_i64, 4, P);
    }

    const Status st = alloc_output_buffers(res, total_bins, total_pieces, total_tokens, num_cols, eb, off_is_i64);
    if (st != OK) return st;

    // Write final sentinel offset unconditionally so trailing empty batches never leave it uninitialized.
    res->seq_len_offsets[total_bins] = (i32)total_pieces;
    if (off_is_i64) res->out_offsets_i64[total_bins] = total_tokens;
    else res->out_offsets_i32[total_bins] = (i32)total_tokens;

    std::atomic<i64> next_g2{0};
    parallel_run(P, [&](int tid) {
        HaloWS& ws = t_ws[(size_t)tid];
        for (;;) {
            const i64 g = next_g2.fetch_add(1, std::memory_order_relaxed);
            if (g >= G) break;
            const BatchPlan& bp = plans[(size_t)g];
            const i32 B = bp.nbins;
            if (B == 0) continue;

            const i64 bb = bp.bin_base;
            const i64 pb = bp.piece_base;
            const i64 tb = bp.tok_base;

            ws.cur_piece.resize((size_t)B);
            ws.cur_tok.resize((size_t)B);
            for (i32 b = 0; b < B; ++b) {
                const i32 gp = (i32)(pb + bp.bin_piece_off[b]);
                const i64 gt = tb + bp.bin_tok_off[b];
                ws.cur_piece[b] = gp;
                ws.cur_tok[b] = gt;
                res->seq_len_offsets[bb + b] = gp;
                if (off_is_i64) res->out_offsets_i64[bb + b] = gt;
                else res->out_offsets_i32[bb + b] = (i32)gt;
            }

            const i32 T = (i32)bp.rec.size();
            assemble_arrow_range<OffT>(
                0, B, bp.rec.data(), T, in_off, bp.has_split,
                bp.order_i32.data(), bp.order_off.data(),
                ws.cur_piece.data(), ws.cur_tok.data(),
                res->seq_len_vals_i32, res->seq_len_vals_i64, off_is_i64,
                num_cols, src_vals, eb, res->col_values
            );
        }
    });

    const double t2 = now_s();
    res->t_pass1_ns = (i64)((t1 - t0) * 1e9);
    res->t_machine_ns = 0;
    res->t_scatter_ns = (i64)((t2 - t1) * 1e9);
    res->T_records = total_recs;
    res->D_distinct = 0;
    res->path_used = 4;
    res->threads_used = P;
    res->status = OK;
    return OK;
}

}  // namespace halo_bfd

extern "C" {

void* halo_ws_new() { return new halo_bfd::HaloWS(); }
void halo_ws_free(void* ws) { delete static_cast<halo_bfd::HaloWS*>(ws); }

void halo_free_buffer(void* ptr) { std::free(ptr); }

void halo_result_free_struct(halo_bfd::ArrowPackedResult* res) {
    halo_bfd::free_result_buffers(res);
}

int32_t halo_pack_bfd_arrow(
    void* ws_ptr,
    const void* in_offsets,
    int32_t off_is_i64,
    int64_t N,
    int64_t C,
    int32_t overflow_mode,
    const uint8_t* validity_bitmap,
    int64_t validity_bit_offset,
    int32_t num_cols,
    const uint8_t* const* col_val_ptrs,
    const int32_t* col_elem_bytes,
    int32_t nthreads,
    int32_t algo,
    halo_bfd::ArrowPackedResult* out_res
) {
    if (!ws_ptr || !out_res) return halo_bfd::E_BADARG;
    std::memset(out_res, 0, sizeof(*out_res));
    auto& ws = *static_cast<halo_bfd::HaloWS*>(ws_ptr);
    if (off_is_i64) {
        return halo_bfd::pack_dispatch(
            ws, out_res, static_cast<const int64_t*>(in_offsets), N, C, overflow_mode,
            validity_bitmap, validity_bit_offset, num_cols, col_val_ptrs, col_elem_bytes, 1, nthreads, algo
        );
    }
    return halo_bfd::pack_dispatch(
        ws, out_res, static_cast<const int32_t*>(in_offsets), N, C, overflow_mode,
        validity_bitmap, validity_bit_offset, num_cols, col_val_ptrs, col_elem_bytes, 0, nthreads, algo
    );
}

int32_t halo_pack_bfd_batches_arrow(
    const void* in_offsets,
    int32_t off_is_i64,
    int64_t N,
    int64_t C,
    int32_t overflow_mode,
    int64_t batch_size,
    const uint8_t* validity_bitmap,
    int64_t validity_bit_offset,
    int32_t num_cols,
    const uint8_t* const* col_val_ptrs,
    const int32_t* col_elem_bytes,
    int32_t nthreads,
    halo_bfd::ArrowPackedResult* out_res
) {
    if (!out_res) return halo_bfd::E_BADARG;
    std::memset(out_res, 0, sizeof(*out_res));
    if (off_is_i64) {
        return halo_bfd::pack_batches_impl(
            out_res, static_cast<const int64_t*>(in_offsets), N, C, overflow_mode, batch_size,
            validity_bitmap, validity_bit_offset, num_cols, col_val_ptrs, col_elem_bytes, 1, nthreads
        );
    }
    return halo_bfd::pack_batches_impl(
        out_res, static_cast<const int32_t*>(in_offsets), N, C, overflow_mode, batch_size,
        validity_bitmap, validity_bit_offset, num_cols, col_val_ptrs, col_elem_bytes, 0, nthreads
    );
}

}  // extern "C"
