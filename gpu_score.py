"""Optional CuPy path for the local roof plane vote in roofs.facets."""

from functools import lru_cache

import numpy as np


# One block per plane. A lane reads consecutive points with its neighbours.
# Accumulate votes in registers, then reduce within the block in a fixed order.
# No point-by-hypothesis matrix, atomics or cross-block synchronization.
SOURCE = r"""
extern "C" __global__ void plane_votes(const float* data, int n, float* scores) {
    const int p = blockIdx.x;
    const int t = threadIdx.x;
    const float* plane = data + 3 * n + 3 * p;
    const float a = plane[0], b = plane[1], c = plane[2];
    float s = 0.0f;
    for (int i = t; i < n; i += blockDim.x) {
        const float dz = (a * data[i] + b * data[n + i] + c) - data[2 * n + i];
        s += fmaxf(0.0f, 1.0f - fabsf(dz) / 0.24f);
    }
    __shared__ float sums[8];
    for (int offset = 16; offset; offset >>= 1)
        s += __shfl_down_sync(0xffffffff, s, offset);
    if ((t & 31) == 0) sums[t >> 5] = s;
    __syncthreads();
    if (t < 32) {
        s = t < 8 ? sums[t] : 0.0f;
        for (int offset = 4; offset; offset >>= 1)
            s += __shfl_down_sync(0xffffffff, s, offset);
        if (t == 0) scores[p] = s;
    }
}
"""


@lru_cache(maxsize=1)
def kernel():
    import cupy as cp

    return cp.RawKernel(SOURCE, "plane_votes")


def votes(A, z, planes, cp):
    # A = [x, y, 1]. Pack the strided float64 inputs for one float32 upload.
    n, m = len(z), len(planes)
    data = np.empty(3 * (n + m), dtype=np.float32)
    points = data[: 3 * n].reshape(3, n)
    points[:2] = A[:, :2].T
    points[2] = z
    data[3 * n :].reshape(m, 3)[:] = planes
    scores = cp.empty(m, dtype=cp.float32)
    kernel()((m,), (256,), (cp.asarray(data), np.int32(n), scores))
    return scores.get()


def winner(A, z, planes, cp):
    """Return None to use the original CPU path for small jobs or close votes."""
    n, m = len(z), len(planes)
    if m < 2 or n * m < 65536:
        return None
    scores = votes(A, z, planes, cp)
    best = int(scores.argmax())
    # Reduction order and fused multiply-add can change the leading pair.
    # This is a heuristic, not a guarantee of bitwise agreement.
    second = np.partition(scores, -2)[-2]
    if scores[best] - second <= 0.00005 * n:
        return None
    return best
