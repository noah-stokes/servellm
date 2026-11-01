#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

// Each row carries its own logical-to-physical page table.
extern "C" void cpu_attention(const float* query, const float* keys, const float* values,
                              const int64_t* pages, const int64_t* positions, float* output,
                              int rows, int heads, int kv_heads, int width, int page_size,
                              int table_width) {
    std::vector<float> scores;
    for (int row = 0; row < rows; ++row) {
        const int length = positions[row] + 1;
        scores.resize(length);
        for (int head = 0; head < heads; ++head) {
            const auto index = (row * heads + head) * width;
            const auto offset = [&](int token) {
                const auto page = pages[row * table_width + token / page_size];
                const auto slot = page * page_size + token % page_size;
                return (slot * kv_heads + head / (heads / kv_heads)) * width;
            };
            for (int token = 0; token < length; ++token) {
                scores[token] = std::inner_product(query + index, query + index + width,
                                                   keys + offset(token), 0.0f) / std::sqrt(float(width));
            }
            const float maximum = *std::max_element(scores.begin(), scores.end());
            float sum = 0;
            for (float& score : scores) {
                score = std::exp(score - maximum);
                sum += score;
            }
            std::fill_n(output + index, width, 0.0f);
            for (int token = 0; token < length; ++token) {
                const auto* value = values + offset(token);
                for (int d = 0; d < width; ++d)
                    output[index + d] += scores[token] / sum * value[d];
            }
        }
    }
}
