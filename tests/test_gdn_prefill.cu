#include "core/arena.h"
#include "kernels/gdn/gdn.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace qwengine;
using namespace qwengine::kernels;
using namespace qwengine::kernels::gdn_dims;

template <class T>
DeviceBuffer random_buffer(std::mt19937& rng, int count, float lo, float hi) {
    std::vector<T> host(count);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : host) x = T(dist(rng));
    DeviceBuffer buf(count * sizeof(T));
    buf.copy_from_host(host.data(), buf.bytes);
    return buf;
}

// Widths below kChunk take the direct recurrence, independent of the WY scan.
// Use nonzero starting state and distinct values across all heads and lanes.
int main() {
    constexpr int n = 2 * kChunk + 7;
    constexpr int state_size = kValueDim * kHeadDim;
    std::mt19937 rng(9127);
    auto conv = random_buffer<__nv_bfloat16>(rng, n * kConvChannels, -0.25f, 0.25f);
    auto g = random_buffer<float>(rng, n * kValueHeads, -0.07f, -0.001f);
    auto beta = random_buffer<float>(rng, n * kValueHeads, 0.f, 1.f);
    auto initial = random_buffer<float>(rng, state_size, -0.05f, 0.05f);
    DeviceBuffer workspace(gdn_prefill_workspace_bytes(n));
    DeviceBuffer reference(initial.bytes), state(initial.bytes);
    DeviceBuffer expected(n * kValueDim * sizeof(__nv_bfloat16)), output(expected.bytes);
    auto run = [&](int offset, int width, DeviceBuffer& dst, DeviceBuffer& out) {
        gdn_prefill(static_cast<__nv_bfloat16*>(conv.p) + offset * kConvChannels,
                    static_cast<float*>(g.p) + offset * kValueHeads,
                    static_cast<float*>(beta.p) + offset * kValueHeads,
                    static_cast<float*>(offset ? dst.p : initial.p), static_cast<float*>(dst.p),
                    static_cast<__nv_bfloat16*>(out.p) + offset * kValueDim, width,
                    workspace.p, workspace.bytes, nullptr);
    };
    for (int width : {kChunk, 2 * kChunk, n}) {
        for (int i = 0; i < width; i += kChunk / 2) {
            run(i, std::min(kChunk / 2, width - i), reference, expected);
        }
        if (width == 2 * kChunk) {
            run(0, kChunk, state, output);
            run(kChunk, kChunk, state, output);
        } else {
            run(0, width, state, output);
        }
        std::vector<float> a(state_size), b(state_size);
        reference.copy_to_host(a.data(), reference.bytes);
        state.copy_to_host(b.data(), state.bytes);
        for (int i = 0; i < state_size; ++i) {
            if (!(std::abs(a[i] - b[i]) <= 2e-5f)) {
                std::fprintf(stderr, "state[%d] at T=%d: %g vs %g\n", i, width, a[i], b[i]);
                return 1;
            }
        }
        std::vector<__nv_bfloat16> x(width * kValueDim), y(x.size());
        expected.copy_to_host(x.data(), x.size() * sizeof(x[0]));
        output.copy_to_host(y.data(), y.size() * sizeof(y[0]));
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (!(std::abs(float(x[i]) - float(y[i])) <= 0.00025f)) {
                std::fprintf(stderr, "output[%zu] at T=%d: %g vs %g\n", i, width, float(x[i]), float(y[i]));
                return 1;
            }
        }
    }
}
