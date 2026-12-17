#include "core/arena.h"
#include "core/device.h"
#include "kernels/qsa/qsa.h"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

using namespace qwengine;
using namespace qwengine::kernels;

int main() {
    constexpr int cap = 1 << 20, blocks = cap / 4, width = 8, top = 512;
    // Two exact bf16 components give integer scores with ties and a known CPU order.
    std::mt19937 rng(81);
    std::vector<int> scores(blocks);
    std::vector<__nv_bfloat16> keys(blocks * 128, __float2bfloat16(0));
    std::vector<__nv_bfloat16> q(width * 4 * 128, __float2bfloat16(0));
    for (int t = 0; t < width; ++t) {
        q[t * 512] = __float2bfloat16(256);
        q[t * 512 + 1] = __float2bfloat16(1);
    }
    DeviceBuffer dk(keys.size() * sizeof(__nv_bfloat16)), dq(q.size() * sizeof(__nv_bfloat16));
    DeviceBuffer pos(width * sizeof(int)), sel(width * top * sizeof(int)), counts(width * sizeof(int));
    DeviceBuffer scratch(indexer_score_workspace_bytes(width + 1, blocks));
    CUDA_CHECK(cudaMemcpy(dq.p, q.data(), q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    for (bool tied : {false, true}) {
        for (int i = 0; i < blocks; ++i) {
            scores[i] = tied ? 7 : static_cast<int>(rng() % 65536);
            keys[i * 128] = __float2bfloat16(scores[i] >> 8);
            keys[i * 128 + 1] = __float2bfloat16(scores[i] & 255);
        }
        CUDA_CHECK(cudaMemcpy(dk.p, keys.data(), keys.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        for (int end : {2052, 16388, 196612, 262148, 524292, 786436, cap}) {
            int positions[width], ids[width * top], sizes[width];
            std::iota(positions, positions + width, end - width);
            CUDA_CHECK(cudaMemcpy(pos.p, positions, sizeof(positions), cudaMemcpyHostToDevice));
            for (int rows : {width, width + 1}) {
                indexer_score_topk(static_cast<const __nv_bfloat16*>(dq.p),
                                   static_cast<const __nv_bfloat16*>(dk.p),
                                   static_cast<const int*>(pos.p), width, blocks, scratch.p,
                                   indexer_score_workspace_bytes(rows, blocks),
                                   static_cast<int*>(sel.p), static_cast<int*>(counts.p), nullptr);
                CUDA_CHECK(cudaMemcpy(ids, sel.p, sizeof(ids), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(sizes, counts.p, sizeof(sizes), cudaMemcpyDeviceToHost));
                for (int t = 0; t < width; ++t) {
                    const int nb = (positions[t] + 1) / 4;
                    std::vector<int> ref(nb);
                    std::iota(ref.begin(), ref.end(), 0);
                    const int k = std::min(nb, top);
                    std::partial_sort(ref.begin(), ref.begin() + k, ref.end(), [&](int a, int b) {
                        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
                    });
                    std::sort(ref.begin(), ref.begin() + k);
                    if (sizes[t] != k || !std::equal(ref.begin(), ref.begin() + k, ids + t * top)) {
                        std::fprintf(stderr, "Top-K mismatch at position %d (rows=%d, tied=%d)\n",
                                     positions[t], rows, tied);
                        return 1;
                    }
                }
            }
        }
    }
}
