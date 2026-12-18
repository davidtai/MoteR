// QSA's pick for one row per block (kernels/qsa_select.metal): the BUDGET / RATIO best-scoring whole blocks, the lower
// index on a tie (torch.topk), written to `sel` in index order. Exact, in three passes over the scores, one per radix digit
// (11, 11 and 10 bits): the block histograms a digit of the score bits (scores are >= 0, so their bits order as they do)
// among the scores still tied with the cut on the digits above, and steps the cut down a digit. Then every score above
// the cut is in, and the first few equal to it. A row with no more blocks than the pick attends them all and leaves `sel`
// alone. Macros: BUDGET, RATIO, SCAP.
#include "cuda/model.cuh"

extern "C" __global__ void qsa_select(const float *scores, uint *sel, const Ctl *ctl) {
    GG_BUILTINS
    const uint m = blockIdx.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, sgs = simdgroups_per_threadgroup;
    const uint group_size = blockDim.x;
    const Visible keys = visible(ctl, m, sel);
    if (m >= ctl->n || keys.picked == keys.blocks) return;
    const uint *bits = (const uint *)(scores + size_t(m) * SCAP);
    // The histogram of an 11-bit digit, its bins zeroed and then added to by atomics, and the scan that finds the cut's
    // digit: each of the 256 threads sums 8 bins, and the one whose bins hold the `want`-th from the top says which.
    __shared__ uint bins[2048];
    __shared__ uint sums[32];
    __shared__ uint found[2];
    __shared__ uint above[32];
    __shared__ uint equal[32];
    const uint tid = sg * 32 + lane;
    // The cut: the bits of the last score in. `want` scores are still to take among those matching its digits so far.
    uint cut = 0;
    uint want = keys.picked;
    for (uint pass = 0; pass < 3; pass++) {
        const uint shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const uint mask = pass == 2 ? 1023 : 2047;
        const uint settled = pass == 0 ? 0u : 0xFFFFFFFFu << (pass == 1 ? 21 : 10);
        for (uint i = 0; i < 8; i++) bins[tid * 8 + i] = 0;
        __syncthreads();
        for (uint i = tid; i < keys.blocks; i += group_size) {
            if ((bits[i] & settled) == cut) atomicAdd(&bins[(bits[i] >> shift) & mask], 1u);
        }
        __syncthreads();
        uint mine[8];
        uint total = 0;
#pragma unroll
        for (uint i = 0; i < 8; i++) {
            mine[i] = bins[tid * 8 + i];
            total += mine[i];
        }
        const uint lower = warp_prefix(total, lane);
        const uint whole = __reduce_add_sync(FULL_MASK, total);
        if (lane == 0) sums[sg] = whole;
        __syncthreads();
        uint over = whole - lower - total;
        for (uint g = sg + 1; g < sgs; g++) over += sums[g];
        if (over < want && want <= over + total) {
            uint count = over;
            for (uint i = 8; i-- > 0;) {
                if (count + mine[i] >= want) {
                    found[0] = tid * 8 + i;
                    found[1] = count;
                    break;
                }
                count += mine[i];
            }
        }
        __syncthreads();
        cut |= found[0] << shift;
        want -= found[1];
    }
    // Slices in thread order: lanes within a warp, warps in turn, as the picks are placed in index order.
    const uint per = (keys.blocks + group_size - 1) / group_size;
    const uint lo = min(tid * per, keys.blocks);
    const uint hi = min(lo + per, keys.blocks);
    // A score's place in `sel`: the picks before it, counted over the lanes before, then the warps before.
    uint gt = 0, eq = 0;
    for (uint i = lo; i < hi; i++) {
        gt += uint(bits[i] > cut);
        eq += uint(bits[i] == cut);
    }
    const uint gt_group = __reduce_add_sync(FULL_MASK, gt), eq_group = __reduce_add_sync(FULL_MASK, eq);
    gt = warp_prefix(gt, lane);
    eq = warp_prefix(eq, lane);
    if (lane == 0) {
        above[sg] = gt_group;
        equal[sg] = eq_group;
    }
    __syncthreads();
    for (uint g = 0; g < sg; g++) {
        gt += above[g];
        eq += equal[g];
    }
    uint *out = sel + m * (BUDGET / RATIO) + gt + min(eq, want);
    for (uint i = lo; i < hi; i++) {
        if (bits[i] > cut || (bits[i] == cut && eq < want)) *out++ = i;
        eq += uint(bits[i] == cut);
    }
}
