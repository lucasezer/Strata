// ncx_peer_sum_test.cu - the summed peer return (ncx_peer.cu: k_peer_partial + k_combine_partial) against a host f64 reference.
// Runs on one CUDA device, no model file. Rows a card does not own are NaN, so reading one of them fails the test.
#include "ncx_peer.cu"

#include <cmath>
#include <limits>
#include <random>

namespace ncx {
namespace {

#define TCK(x)                                                                                     \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));        \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

template <class V>
V* up(const std::vector<V>& h) {
    V* d = nullptr;
    TCK(cudaMalloc(&d, h.size() * sizeof(V)));
    TCK(cudaMemcpy(d, h.data(), h.size() * sizeof(V), cudaMemcpyHostToDevice));
    return d;
}

// peer_pct: share of the experts the peer owns. Returns the number of wrong outputs.
size_t run(int T, int peer_pct, unsigned seed) {
    constexpr int K = 10, W = 768, NEXP = 512;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<uint8_t> own(NEXP);
    std::vector<ExpDesc> tab(NEXP, ExpDesc{nullptr, 0, 0, 0, 0});
    static const uint8_t owned = 0;
    for (int e = 0; e < NEXP; ++e) {
        own[(size_t)e] = (int)(rng() % 100) < peer_pct;
        if (own[(size_t)e]) tab[(size_t)e].base = &owned;  // only compared with nullptr
    }
    const size_t P = (size_t)T * K;
    std::vector<int32_t> ids(P);
    std::vector<float> wts(P), y0(P * W, nan), y1(P * W, nan);
    std::vector<uint16_t> want((size_t)T * W), got((size_t)T * W);
    for (size_t p = 0; p < P; ++p) {
        ids[p] = (int32_t)(rng() % NEXP);
        wts[p] = rng() % 16 == 0 ? 0.f : std::fabs(nd(rng));
        if (wts[p] == 0.f) continue;  // a zero weight must hide its NaN row
        float* row = (own[(size_t)ids[p]] ? y1 : y0).data() + p * W;
        for (int j = 0; j < W; ++j) row[j] = nd(rng);
    }
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < W; ++j) {
            double acc = 0.0;
            for (int side = 1; side >= 0; --side)  // the peer's pairs first, then the primary's
                for (int k = 0; k < K; ++k) {
                    const size_t p = (size_t)t * K + k;
                    if (own[(size_t)ids[p]] != side || wts[p] == 0.f) continue;
                    acc += (double)(side ? y1 : y0)[p * W + j] * (double)wts[p];
                }
            const __nv_bfloat16 b = __float2bfloat16_rn((float)acc);
            std::memcpy(&want[(size_t)t * W + j], &b, 2);
        }
    int32_t* d_ids = up(ids);
    float *d_w = up(wts), *d_y0 = up(y0), *d_y1 = up(y1);
    uint8_t* d_own = up(own);
    ExpDesc* d_tab = up(tab);
    std::vector<double> bad((size_t)T * W, (double)nan);  // a token without peer pairs must still get zeros
    double* d_part = up(bad);
    __nv_bfloat16* d_out = nullptr;
    TCK(cudaMalloc(&d_out, got.size() * 2));
    k_peer_partial<<<T, 256>>>(d_y1, d_ids, d_w, d_tab, K, d_part);
    k_combine_partial<<<T, 256>>>(d_y0, d_part, d_ids, d_w, d_own, K, d_out);
    TCK(cudaGetLastError());
    TCK(cudaMemcpy(got.data(), d_out, got.size() * 2, cudaMemcpyDeviceToHost));
    for (void* p : {(void*)d_ids, (void*)d_w, (void*)d_y0, (void*)d_y1, (void*)d_own, (void*)d_tab, (void*)d_part, (void*)d_out}) cudaFree(p);
    size_t n = 0;
    for (size_t i = 0; i < got.size(); ++i) n += got[i] != want[i];
    std::printf("T=%4d peer=%3d%%: %zu of %zu values differ from the reference\n", T, peer_pct, n, got.size());
    return n;
}

}  // namespace
}  // namespace ncx

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    size_t bad = 0;
    unsigned seed = 1;
    for (int T : {9, 64, 257, 1024})
        for (int pct : {0, 30, 75, 100}) bad += ncx::run(T, pct, seed++);
    std::printf(bad ? "FAIL\n" : "PASS\n");
    return bad ? 1 : 0;
}
