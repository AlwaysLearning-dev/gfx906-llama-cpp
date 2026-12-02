// Fused small steps of the gated delta net (GDN) layers.
//
// A GDN layer of Qwen3.5/3.8 runs about two dozen small kernels per token next to its mat-vecs. On gfx906 each launch
// costs several microseconds whatever its size, so merging them is worth more than tuning any of them. The idea of
// merging these steps is from rayakame/llama.cpp-gfx906 (MIT), which fuses them inside its own GDN and convolution
// kernels; the kernels here are written for this tree, where the graph of a layer is split across two cards.
//
// GGML_CUDA_GDN_FUSE=<mask> selects the fusions (default: all, 0 = none):
//   1  q/k L2 norm: RMS_NORM, SCALE, RMS_NORM, SCALE -> one kernel
//   2  gate: MUL_MAT(alpha), ADD(dt), SOFTPLUS, MUL(a) and MUL_MAT(beta), SIGMOID -> one kernel. The two weights
//      have a few dozen rows; they stay in the canonical Q8_0 layout and are read against the float activations
//   4  conv step (one sequence per batch): GET_ROWS(conv state), CONT, CONCAT, CPY(new conv state), SSM_CONV + SILU
//      -> one kernel that reads the state from the cache, convolves and writes the new state back
//   8  residual add + norm (every layer, twice): ADD, RMS_NORM, MUL(weight) -> one kernel that writes both results

#include "gdn-fuse.cuh"
#include "rp.cuh"
#include "unary.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

static int gdn_fuse_mask() {
    static const int mask = []() { const char * e = getenv("GGML_CUDA_GDN_FUSE"); return e == nullptr ? ~0 : atoi(e); }();
    return mask;
}

static bool gdn_ranges_overlap(const void * a, size_t na, const void * b, size_t nb) {
    const char * pa = (const char *) a;
    const char * pb = (const char *) b;
    return pa < pb + nb && pb < pa + na;
}

// the whole allocation a (possibly viewed) tensor reads from
static void gdn_source_range(const ggml_tensor * t, const void *& base, size_t & size) {
    const ggml_tensor * root = t->view_src ? t->view_src : t;
    base = root->data;
    size = ggml_nbytes(root);
}

// x * scale / sqrt(mean(x^2) + eps) per row, for two inputs of the same shape (blockIdx.z picks the input)
template <int block_size>
static __global__ void gdn_qk_l2_f32(
        const float * xq, const float * xk, float * dq, float * dk,
        const int ncols, const int nchannels,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const float eps, const float scale) {
    const int nrows   = gridDim.x;
    const int row     = blockIdx.x;
    const int channel = blockIdx.y % nchannels;
    const int sample  = blockIdx.y / nchannels;
    const int tid     = threadIdx.x;

    const float * x   = (blockIdx.z == 0 ? xq : xk) + sample*stride_sample + channel*stride_channel + row*stride_row;
    float *       dst = (blockIdx.z == 0 ? dq : dk) + ((int64_t) (sample*nchannels + channel)*nrows + row)*ncols;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    // two multiplications, in the order of the separate RMS_NORM and SCALE kernels, so the result is bit-identical
    const float f = rsqrtf(tmp / ncols + eps);
    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = (f * x[col]) * scale;
    }
}

static int gdn_try_qk_l2(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool dbg = getenv("GGML_CUDA_GDN_FUSE_DEBUG") != nullptr;
    auto why = [&](const char * w) { if (dbg) { static int c = 0; if (c++ < 6) { fprintf(stderr, "gdn qk: %s at %s\n", w, cgraph->nodes[i]->name); } } return 0; };
    // RMS_NORM, SCALE, [views], RMS_NORM, SCALE
    int j = i + 2;
    while (j < cgraph->n_nodes && j < i + 5 && (cgraph->nodes[j]->op == GGML_OP_VIEW || cgraph->nodes[j]->op == GGML_OP_RESHAPE)) {
        j++;
    }
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * n[4] = { cgraph->nodes[i], cgraph->nodes[i + 1], cgraph->nodes[j], cgraph->nodes[j + 1] };
    if (n[0]->op != GGML_OP_RMS_NORM || n[1]->op != GGML_OP_SCALE || n[2]->op != GGML_OP_RMS_NORM || n[3]->op != GGML_OP_SCALE ||
            n[1]->src[0] != n[0] || n[3]->src[0] != n[2] ||
            ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, j) != 1) {
        return 0;
    }
    const ggml_tensor * q = n[0]->src[0];
    const ggml_tensor * k = n[2]->src[0];
    for (const ggml_tensor * t : { q, k, (const ggml_tensor *) n[0], (const ggml_tensor *) n[1], (const ggml_tensor *) n[2], (const ggml_tensor *) n[3] }) {
        if (t->type != GGML_TYPE_F32) {
            return why("check 3");
        }
    }
    if (!ggml_are_same_shape(q, k) || !ggml_are_same_stride(q, k) || q->nb[0] != sizeof(float) ||
            !ggml_are_same_shape(q, n[1]) || !ggml_are_same_shape(k, n[3]) ||
            !ggml_is_contiguous(n[1]) || !ggml_is_contiguous(n[3]) || q->ne[0] > 1024) {
        return why("check 4");
    }
    float eps_q, eps_k, sc_q[2], sc_k[2];
    memcpy(&eps_q, n[0]->op_params, sizeof(float));
    memcpy(&eps_k, n[2]->op_params, sizeof(float));
    memcpy(sc_q, n[1]->op_params, sizeof(sc_q));
    memcpy(sc_k, n[3]->op_params, sizeof(sc_k));
    if (eps_q != eps_k || sc_q[0] != sc_k[0] || sc_q[1] != 0.0f || sc_k[1] != 0.0f) {
        return why("check 5");
    }
    // both results are written while both inputs are still being read
    const size_t nb_out = ggml_nbytes(n[1]);
    for (const ggml_tensor * src : { q, k }) {
        const void * base; size_t size;
        gdn_source_range(src, base, size);
        if (gdn_ranges_overlap(n[1]->data, nb_out, base, size) || gdn_ranges_overlap(n[3]->data, nb_out, base, size)) {
            return why("check 6");
        }
    }
    if (gdn_ranges_overlap(n[1]->data, nb_out, n[3]->data, nb_out)) {
        return why("check 7");
    }

    const int64_t s1 = q->nb[1] / sizeof(float);
    const int64_t s2 = q->nb[2] / sizeof(float);
    const int64_t s3 = q->nb[3] / sizeof(float);
    const dim3 grid((unsigned) q->ne[1], (unsigned) (q->ne[2] * q->ne[3]), 2);
    const dim3 block(256, 1, 1);
    gdn_qk_l2_f32<256><<<grid, block, 32 * sizeof(float), ctx.stream()>>>(
        (const float *) q->data, (const float *) k->data, (float *) n[1]->data, (float *) n[3]->data,
        (int) q->ne[0], (int) q->ne[2], s1, s2, s3, eps_q, sc_q[0]);
    CUDA_CHECK(cudaGetLastError());
    why("fused");
    return j + 1 - i;
}

bool ggml_cuda_gdn_keeps_canonical(const ggml_tensor * w) {
    return (gdn_fuse_mask() & 2) && w->type == GGML_TYPE_Q8_0 && w->ne[1] < 64;
}

// blockIdx.z == 0: softplus(W_alpha x + dt) * a; blockIdx.z == 1: sigmoid(W_beta x). One block per row and column,
// one thread per Q8_0 block of the row.
template <int block_size>
static __global__ void gdn_gate_q8_f32(
        const char * w_alpha, const char * w_beta, const float * x, const float * dt, const float * a,
        float * dst_gate, float * dst_beta, const int nblocks, const int64_t stride_x) {
    const int row = blockIdx.x;
    const int col = blockIdx.y;
    const int tid = threadIdx.x;
    const bool is_beta = blockIdx.z != 0;

    float tmp = 0.0f;
    if (tid < nblocks) {
        const char * blk = (is_beta ? w_beta : w_alpha) + ((size_t) row * nblocks + tid) * sizeof(block_q8_0);
        ggml_half dh;
        memcpy(&dh, blk, sizeof(dh));
        const int8_t * q  = (const int8_t *) blk + sizeof(ggml_half);
        const float *  xb = x + (int64_t) col * stride_x + (int64_t) tid * QK8_0;
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < QK8_0; k++) {
            sum += (float) q[k] * xb[k];
        }
        tmp = sum * __half2float(*(const half *) &dh);
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    if (tid == 0) {
        const int nrows = gridDim.x;
        if (is_beta) {
            dst_beta[(int64_t) col * nrows + row] = 1.0f / (1.0f + expf(-tmp));
        } else {
            const float v = tmp + dt[row];
            dst_gate[(int64_t) col * nrows + row] = ((v > 20.0f) ? v : logf(1.0f + expf(v))) * a[row];
        }
    }
}

static int gdn_try_gate(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static constexpr int n_ops = 9;
    static const ggml_op ops[n_ops] = {
        GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE,
        GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_UNARY,
    };
    if (i + n_ops > cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor ** n = cgraph->nodes + i;
    for (int k = 0; k < n_ops; k++) {
        if (n[k]->op != ops[k]) {
            return 0;
        }
    }
    if (ggml_get_unary_op(n[3]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(n[8]) != GGML_UNARY_OP_SIGMOID ||
            n[1]->src[0] != n[0] || n[2]->src[0] != n[1] || n[3]->src[0] != n[2] || n[4]->src[0] != n[3] ||
            n[5]->src[0] != n[4] || n[7]->src[0] != n[6] || n[8]->src[0] != n[7]) {
        return 0;
    }
    // nothing but the next node of the chain reads the intermediate results
    for (int k : { 0, 1, 2, 3, 4, 6, 7 }) {
        if (ggml_node_get_use_count(cgraph, i + k) != 1) {
            return 0;
        }
    }
    const ggml_tensor * wa = n[0]->src[0];
    const ggml_tensor * wb = n[6]->src[0];
    const ggml_tensor * x  = n[0]->src[1];
    const ggml_tensor * dt = n[2]->src[1];
    const ggml_tensor * a  = n[4]->src[1];
    const int64_t nrows = wa->ne[1];
    const int64_t ncols = x->ne[1];
    if (x != n[6]->src[1] || x->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float) ||
            wa->type != GGML_TYPE_Q8_0 || wb->type != GGML_TYPE_Q8_0 || !ggml_are_same_shape(wa, wb) ||
            wa->view_src != nullptr || wb->view_src != nullptr || !ggml_is_contiguous(wa) || !ggml_is_contiguous(wb) ||
            wa->ne[0] != x->ne[0] || wa->ne[0] % QK8_0 != 0 || wa->ne[0] / QK8_0 > 1024 || wa->ne[2] != 1 || wa->ne[3] != 1 ||
            ggml_cuda_rp_is_repacked(ctx.device, wa) || ggml_cuda_rp_is_repacked(ctx.device, wb)) {
        return 0;
    }
    for (const ggml_tensor * t : { dt, a }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != nrows || ggml_nelements(t) != nrows) {
            return 0;
        }
    }
    for (int k : { 0, 2, 3, 4, 6, 8 }) {
        if (n[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (n[0]->ne[0] != nrows || n[0]->ne[1] != ncols || !ggml_are_same_shape(n[0], n[6]) ||
            !ggml_is_contiguous(n[4]) || ggml_nelements(n[4]) != nrows * ncols ||
            !ggml_is_contiguous(n[8]) || ggml_nelements(n[8]) != nrows * ncols) {
        return 0;
    }
    const size_t nb_out = (size_t) (nrows * ncols) * sizeof(float);
    const void * xbase; size_t xsize;
    gdn_source_range(x, xbase, xsize);
    if (gdn_ranges_overlap(n[4]->data, nb_out, xbase, xsize) || gdn_ranges_overlap(n[8]->data, nb_out, xbase, xsize) ||
            gdn_ranges_overlap(n[4]->data, nb_out, n[8]->data, nb_out)) {
        return 0;
    }

    const int nblocks = (int) (wa->ne[0] / QK8_0);
    const int bs      = nblocks <= 256 ? 256 : 1024;
    const dim3 grid((unsigned) nrows, (unsigned) ncols, 2);
    const dim3 block(bs, 1, 1);
    if (bs == 256) {
        gdn_gate_q8_f32<256><<<grid, block, 32 * sizeof(float), ctx.stream()>>>(
            (const char *) wa->data, (const char *) wb->data, (const float *) x->data, (const float *) dt->data, (const float *) a->data,
            (float *) n[4]->data, (float *) n[8]->data, nblocks, (int64_t) (x->nb[1] / sizeof(float)));
    } else {
        gdn_gate_q8_f32<1024><<<grid, block, 32 * sizeof(float), ctx.stream()>>>(
            (const char *) wa->data, (const char *) wb->data, (const float *) x->data, (const float *) dt->data, (const float *) a->data,
            (float *) n[4]->data, (float *) n[8]->data, nblocks, (int64_t) (x->nb[1] / sizeof(float)));
    }
    CUDA_CHECK(cudaGetLastError());
    return n_ops - 1;
}

struct gdn_conv_step {
    int i_get = -1, i_cont = -1, i_concat = -1, i_cpy = -1, i_conv = -1;
    const float *   state_src = nullptr; // [state_size, n_rs]
    const int32_t * rows      = nullptr; // row of the sequence
    float *         state_dst = nullptr; // [state_size]
    const float *   x         = nullptr; // [d_inner, n_t]
    const float *   w         = nullptr; // [d_conv, d_inner]
    float *         dst       = nullptr; // [d_inner, n_t]
    int64_t stride_x = 0, stride_w = 0, state_size = 0;
    int     d_conv = 0, d_inner = 0, n_t = 0;
};

static bool gdn_is_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE;
}

static int gdn_node_index(const ggml_cgraph * cgraph, const ggml_tensor * t, const int from, const int to) {
    for (int k = std::max(from, 0); k <= to && k < cgraph->n_nodes; k++) {
        if (cgraph->nodes[k] == t) {
            return k;
        }
    }
    return -1;
}

// Finds the conv step that node i belongs to (i may be any of its five launching nodes).
static bool gdn_find_conv_step(const ggml_cgraph * cgraph, const int i, gdn_conv_step & m) {
    static constexpr int span = 28;
    // anchor: the CONCAT
    int ic = -1;
    for (int k = std::max(i - span, 0); k <= i + span && k < cgraph->n_nodes; k++) {
        const ggml_tensor * c = cgraph->nodes[k];
        if (c->op != GGML_OP_CONCAT || ggml_get_op_params_i32(c, 0) != 0) {
            continue;
        }
        // the candidate must have node i among its members; checked at the end
        ic = k;
        const ggml_tensor * concat = c;
        const ggml_tensor * st     = concat->src[0]; // RESHAPE of GET_ROWS
        const ggml_tensor * cont   = concat->src[1]; // CONT of TRANSPOSE of (RESHAPE of) MUL_MAT
        if (st == nullptr || cont == nullptr || st->op != GGML_OP_RESHAPE || cont->op != GGML_OP_CONT) {
            continue;
        }
        const ggml_tensor * get = st->src[0];
        const ggml_tensor * tr  = cont->src[0];
        if (get == nullptr || get->op != GGML_OP_GET_ROWS || tr == nullptr || tr->op != GGML_OP_TRANSPOSE) {
            continue;
        }
        const ggml_tensor * mm = tr->src[0];
        while (mm != nullptr && mm->op == GGML_OP_RESHAPE) {
            mm = mm->src[0];
        }
        if (mm == nullptr || mm->view_src != nullptr) {
            continue;
        }
        const int i_get  = gdn_node_index(cgraph, get, ic - span, ic);
        const int i_cont = gdn_node_index(cgraph, cont, ic - span, ic);
        if (i_get < 0 || i_cont < 0 || ggml_node_get_use_count(cgraph, i_get) != 1 || ggml_node_get_use_count(cgraph, i_cont) != 1 ||
                ggml_node_get_use_count(cgraph, ic) != 2) {
            continue;
        }
        // after the CONCAT: VIEW(last), VIEW(cache), CPY and later SSM_CONV, UNARY(silu)
        int i_cpy = -1, i_conv = -1;
        for (int q = ic + 1; q <= ic + span && q < cgraph->n_nodes; q++) {
            const ggml_tensor * t = cgraph->nodes[q];
            if (t->op == GGML_OP_CPY && t->src[0] != nullptr && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == concat) {
                i_cpy = q;
            }
            if (t->op == GGML_OP_SSM_CONV && t->src[0] == concat) {
                i_conv = q;
                break;
            }
        }
        if (i_cpy < 0 || i_conv < 0 || i_conv + 1 >= cgraph->n_nodes) {
            continue;
        }
        const ggml_tensor * cpy  = cgraph->nodes[i_cpy];
        const ggml_tensor * conv = cgraph->nodes[i_conv];
        const ggml_tensor * silu = cgraph->nodes[i_conv + 1];
        if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv ||
                ggml_node_get_use_count(cgraph, i_conv) != 1) {
            continue;
        }
        const ggml_tensor * last  = cpy->src[0]; // view of the CONCAT
        const ggml_tensor * upd   = cpy->src[1]; // view of the cache
        const ggml_tensor * w     = conv->src[1];
        const ggml_tensor * state = get->src[0];
        const ggml_tensor * rows  = get->src[1];

        const int64_t d_conv  = w->ne[0];
        const int64_t d_inner = w->ne[1];
        const int64_t n_t     = concat->ne[0] - (d_conv - 1);
        const int64_t ssize   = (d_conv - 1) * d_inner;
        const size_t  fs      = sizeof(float);
        if (d_conv < 2 || d_conv > 8 || n_t < 1 || d_inner < 1) {
            continue;
        }
        for (const ggml_tensor * t : { concat, cont, get, mm, cpy, conv, silu, last, upd, w, state }) {
            if (t->type != GGML_TYPE_F32) {
                ic = -2;
            }
        }
        if (ic == -2) {
            continue;
        }
        if (rows->type != GGML_TYPE_I32 || ggml_nelements(rows) != 1 ||           // one sequence
                concat->ne[1] != d_inner || concat->ne[2] != 1 || concat->ne[3] != 1 ||
                get->ne[0] != ssize || ggml_nelements(get) != ssize ||
                state->ne[0] != ssize || state->nb[0] != fs || state->nb[1] != (size_t) ssize * fs ||
                mm->ne[0] != d_inner || mm->ne[1] != n_t || mm->ne[2] != 1 || mm->ne[3] != 1 || mm->nb[0] != fs ||
                !ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1 ||
                conv->ne[0] != d_inner || conv->ne[1] != n_t || ggml_nelements(conv) != d_inner * n_t ||
                !ggml_is_contiguous(silu) || !ggml_are_same_shape(conv, silu) ||
                last->ne[0] != d_conv - 1 || last->ne[1] != d_inner || ggml_nelements(last) != ssize ||
                last->nb[1] != concat->nb[1] || (const char *) last->data != (const char *) concat->data + n_t * fs ||
                !ggml_is_contiguous(upd) || ggml_nelements(upd) != ssize) {
            continue;
        }
        // nothing else may touch the state cache or the place of the result between the first and the last node
        const void * cache_base; size_t cache_size;
        gdn_source_range(state, cache_base, cache_size);
        const size_t nb_dst = (size_t) (d_inner * n_t) * fs;
        bool ok = !gdn_ranges_overlap(silu->data, nb_dst, mm->data, ggml_nbytes(mm)) &&
                  !gdn_ranges_overlap(silu->data, nb_dst, cache_base, cache_size) &&
                  !gdn_ranges_overlap(silu->data, nb_dst, w->data, ggml_nbytes(w));
        for (int q = i_get + 1; ok && q < i_conv; q++) {
            const ggml_tensor * t = cgraph->nodes[q];
            if (q == i_cont || q == ic || q == i_cpy || gdn_is_noop(t)) {
                continue;
            }
            // another writer into the cache (the copy of the states of other sequences)
            if (gdn_ranges_overlap(t->data, ggml_nbytes(t), cache_base, cache_size)) {
                ok = false;
            }
            if (q > ic) {
                // the result is written at the CONCAT, before these nodes run
                if (gdn_ranges_overlap(t->data, ggml_nbytes(t), silu->data, nb_dst)) {
                    ok = false;
                }
                for (int sidx = 0; sidx < GGML_MAX_SRC && ok; sidx++) {
                    const ggml_tensor * src = t->src[sidx];
                    if (src == nullptr || src->data == nullptr) {
                        continue;
                    }
                    const void * b; size_t sz;
                    gdn_source_range(src, b, sz);
                    if (gdn_ranges_overlap(b, sz, silu->data, nb_dst)) {
                        ok = false;
                    }
                }
            }
        }
        if (!ok) {
            continue;
        }
        if (i != i_get && i != i_cont && i != ic && i != i_cpy && i != i_conv) {
            continue;
        }
        m.i_get = i_get; m.i_cont = i_cont; m.i_concat = ic; m.i_cpy = i_cpy; m.i_conv = i_conv;
        m.state_src = (const float *) state->data;
        m.rows      = (const int32_t *) rows->data;
        m.state_dst = (float *) upd->data;
        m.x         = (const float *) mm->data;
        m.w         = (const float *) w->data;
        m.dst       = (float *) silu->data;
        m.stride_x  = mm->nb[1] / fs;
        m.stride_w  = w->nb[1] / fs;
        m.state_size = ssize;
        m.d_conv = (int) d_conv; m.d_inner = (int) d_inner; m.n_t = (int) n_t;
        return true;
    }
    return false;
}

// one thread per channel: [state (d_conv-1 values), x (n_t values)] convolved with w, silu; the last d_conv-1 values
// of the sequence become the new state
static __global__ void gdn_conv_step_f32(
        const float * state_src, const int32_t * rows, float * state_dst, const float * x, const float * w, float * dst,
        const int64_t state_size, const int64_t stride_x, const int64_t stride_w,
        const int d_conv, const int d_inner, const int n_t) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d_inner) {
        return;
    }
    const int   ns = d_conv - 1;
    const float * st = state_src + (int64_t) rows[0] * state_size + (int64_t) c * ns;
    float win[8];
    float wc[8];
    for (int j = 0; j < ns; j++) {
        win[j] = st[j];
    }
    for (int j = 0; j < d_conv; j++) {
        wc[j] = w[(int64_t) c * stride_w + j];
    }
    for (int t = 0; t < n_t; t++) {
        win[ns] = x[(int64_t) t * stride_x + c];
        float sum = 0.0f;
        for (int j = 0; j < d_conv; j++) {
            sum += win[j] * wc[j];
        }
        dst[(int64_t) t * d_inner + c] = ggml_cuda_op_silu_single(sum);
        for (int j = 0; j < ns; j++) {
            win[j] = win[j + 1];
        }
    }
    float * out = state_dst + (int64_t) c * ns;
    for (int j = 0; j < ns; j++) {
        out[j] = win[j];
    }
}

static int gdn_try_conv_step(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    gdn_conv_step m;
    if (!gdn_find_conv_step(cgraph, i, m)) {
        return 0;
    }
    if (i == m.i_concat) {
        const dim3 grid((unsigned) ((m.d_inner + 255) / 256), 1, 1);
        const dim3 block(256, 1, 1);
        gdn_conv_step_f32<<<grid, block, 0, ctx.stream()>>>(
            m.state_src, m.rows, m.state_dst, m.x, m.w, m.dst, m.state_size, m.stride_x, m.stride_w, m.d_conv, m.d_inner, m.n_t);
        CUDA_CHECK(cudaGetLastError());
        static const bool dbg = getenv("GGML_CUDA_GDN_FUSE_DEBUG") != nullptr;
        if (dbg) { static int c = 0; if (c++ < 3) { fprintf(stderr, "gdn conv step: fused at %s, %d tokens\n", cgraph->nodes[i]->name, m.n_t); } }
    }
    return i == m.i_conv ? 1 : -1;
}

// add_dst = a + b; dst = add_dst / sqrt(mean(add_dst^2) + eps) * w, one block per row
template <int block_size>
static __global__ void gdn_add_rms_norm_mul_f32(
        const float * a, const float * b, const float * w, float * add_dst, float * dst, const int ncols, const float eps) {
    const int64_t off = (int64_t) blockIdx.x * ncols;
    const int     tid = threadIdx.x;
    a += off; b += off; add_dst += off; dst += off;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float v = a[col] + b[col];
        add_dst[col] = v;
        tmp += v * v;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float scale = rsqrtf(tmp / ncols + eps);
    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale * add_dst[col] * w[col];
    }
}

static int gdn_try_add_norm(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    if (i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor ** n = cgraph->nodes + i;
    if (n[0]->op != GGML_OP_ADD || n[1]->op != GGML_OP_RMS_NORM || n[2]->op != GGML_OP_MUL || n[1]->src[0] != n[0] ||
            ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return 0;
    }
    const ggml_tensor * a = n[0]->src[0];
    const ggml_tensor * b = n[0]->src[1];
    const ggml_tensor * w = n[2]->src[0] == n[1] ? n[2]->src[1] : (n[2]->src[1] == n[1] ? n[2]->src[0] : nullptr);
    if (w == nullptr) {
        return 0;
    }
    for (const ggml_tensor * t : { a, b, w, (const ggml_tensor *) n[0], (const ggml_tensor *) n[1], (const ggml_tensor *) n[2] }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return 0;
        }
    }
    const int64_t ncols = n[0]->ne[0];
    if (!ggml_are_same_shape(a, b) || !ggml_are_same_shape(a, n[0]) || !ggml_are_same_shape(a, n[2]) ||
            w->ne[0] != ncols || ggml_nelements(w) != ncols || ncols < 1 || ncols > 65536) {
        return 0;
    }
    const size_t nb = ggml_nbytes(n[0]);
    // The norm of a row is written after that row's block has read its inputs, so it may take the place of an input
    // element for element, but not shifted against it, and never the place of the sum.
    if (gdn_ranges_overlap(n[2]->data, nb, n[0]->data, nb)) {
        return 0;
    }
    for (const void * p : { (const void *) a->data, (const void *) b->data }) {
        if (p != n[2]->data && gdn_ranges_overlap(n[2]->data, nb, p, nb)) {
            return 0;
        }
    }
    // the sum may be written over one of its inputs, element for element, but not shifted against it
    for (const void * p : { (const void *) a->data, (const void *) b->data }) {
        if (p != n[0]->data && gdn_ranges_overlap(n[0]->data, nb, p, nb)) {
            return 0;
        }
    }
    if (gdn_ranges_overlap(n[2]->data, nb, w->data, ggml_nbytes(w)) || gdn_ranges_overlap(n[0]->data, nb, w->data, ggml_nbytes(w))) {
        return 0;
    }
    float eps;
    memcpy(&eps, n[1]->op_params, sizeof(float));

    const dim3 grid((unsigned) (ggml_nelements(n[0]) / ncols), 1, 1);
    if (ncols < 1024) {
        gdn_add_rms_norm_mul_f32<256><<<grid, dim3(256, 1, 1), 32 * sizeof(float), ctx.stream()>>>(
            (const float *) a->data, (const float *) b->data, (const float *) w->data, (float *) n[0]->data, (float *) n[2]->data, (int) ncols, eps);
    } else {
        gdn_add_rms_norm_mul_f32<1024><<<grid, dim3(1024, 1, 1), 32 * sizeof(float), ctx.stream()>>>(
            (const float *) a->data, (const float *) b->data, (const float *) w->data, (float *) n[0]->data, (float *) n[2]->data, (int) ncols, eps);
    }
    CUDA_CHECK(cudaGetLastError());
    static const bool dbg = getenv("GGML_CUDA_GDN_FUSE_DEBUG") != nullptr;
    if (dbg) { static int c = 0; if (c++ < 3) { fprintf(stderr, "gdn add norm: fused at %s\n", cgraph->nodes[i]->name); } }
    return 2;
}

int ggml_cuda_gdn_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int node_idx) {
    const int mask = gdn_fuse_mask();
    if (mask == 0) {
        return 0;
    }
    const ggml_tensor * node = cgraph->nodes[node_idx];
    if ((mask & 1) && node->op == GGML_OP_RMS_NORM) {
        const int skip = gdn_try_qk_l2(ctx, cgraph, node_idx);
        if (skip > 0) {
            return skip;
        }
    }
    if ((mask & 4) && (node->op == GGML_OP_GET_ROWS || node->op == GGML_OP_CONT || node->op == GGML_OP_CONCAT ||
                       node->op == GGML_OP_CPY || node->op == GGML_OP_SSM_CONV)) {
        const int skip = gdn_try_conv_step(ctx, cgraph, node_idx);
        if (skip != 0) {
            return skip;
        }
    }
    if ((mask & 8) && node->op == GGML_OP_ADD) {
        const int skip = gdn_try_add_norm(ctx, cgraph, node_idx);
        if (skip > 0) {
            return skip;
        }
    }
    if ((mask & 2) && node->op == GGML_OP_MUL_MAT) {
        const int skip = gdn_try_gate(ctx, cgraph, node_idx);
        if (skip > 0) {
            return skip;
        }
    }
    return 0;
}
