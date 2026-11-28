#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

using bf16 = __nv_bfloat16;
constexpr int tile = 8;

__global__ void paged_attention(const bf16* query, const bf16* keys, const bf16* values,
                                const int64_t* pages, const int64_t* positions, bf16* output,
                                int heads, int kv_heads, int width, int page_size, int table_width) {
    __shared__ float scores[tile];
    __shared__ int64_t offsets[tile];
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int length = positions[row] + 1;
    const auto base = (int64_t(row) * heads + head) * width;
    float maximum = -CUDART_INF_F;
    float denominator = 0;
    float accumulator = 0;

    for (int start = 0; start < length; start += tile) {
        const int token = start + warp;
        float dot = 0;
        if (token < length) {
            const int64_t page = pages[row * table_width + token / page_size];
            const auto slot = page * page_size + token % page_size;
            const auto offset = (slot * kv_heads + head / (heads / kv_heads)) * width;
            if (lane == 0) offsets[warp] = offset;
            for (int d = lane; d < width; d += 32)
                dot += float(query[base + d]) * float(keys[offset + d]);
        }
        for (int stride = 16; stride; stride /= 2)
            dot += __shfl_down_sync(0xffffffff, dot, stride);
        if (!lane) scores[warp] = dot * rsqrtf(float(width));
        __syncthreads();

        const int count = min(tile, length - start);
        float next_max = maximum;
        for (int i = 0; i < count; ++i) next_max = fmaxf(next_max, scores[i]);
        const float scale = expf(maximum - next_max);
        denominator *= scale;
        accumulator *= scale;
        for (int i = 0; i < count; ++i) {
            const float probability = expf(scores[i] - next_max);
            denominator += probability;
            if (tid < width) accumulator += probability * float(values[offsets[i] + tid]);
        }
        maximum = next_max;
        __syncthreads();
    }
    if (tid < width) output[base + tid] = bf16(accumulator / denominator);
}

extern "C" int launch_attention(const bf16* q, const bf16* k, const bf16* v, const int64_t* pages,
                                const int64_t* pos, bf16* out, int rows, int heads, int kv_heads,
                                int width, int page_size, int table_width, cudaStream_t stream) {
    paged_attention<<<dim3(rows, heads), 256, 0, stream>>>(
        q, k, v, pages, pos, out, heads, kv_heads, width, page_size, table_width);
    return cudaGetLastError();
}
