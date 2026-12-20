#pragma once
#include <cmath>
#include <cfloat>
#include <cstdint>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace p19 {
// No reduction over sums and no approximate comparisons. A tie or non-finite
// input defers to the original sampler, including its ordering conventions.
inline int unique_max(const float * x, int n) {
    if (!x || n < 1) return -1;
    int i = 0;
    float top = -FLT_MAX;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t best = vdupq_n_f32(top);
    uint32x4_t valid = vdupq_n_u32(~0u);
    for (; i <= n-4; i+=4) {
        const float32x4_t y = vld1q_f32(x+i);
        valid = vandq_u32(valid, vcleq_f32(vabsq_f32(y), vdupq_n_f32(FLT_MAX)));
        best = vmaxq_f32(best, y);
    }
    if (!vminvq_u32(valid)) return -1;
    top = vmaxvq_f32(best);
#elif defined(__SSE2__)
    __m128 best = _mm_set1_ps(top);
    __m128 valid = _mm_castsi128_ps(_mm_set1_epi32(-1));
    for (; i <= n-4; i+=4) {
        const __m128 y = _mm_loadu_ps(x+i);
        valid = _mm_and_ps(valid, _mm_cmple_ps(_mm_andnot_ps(_mm_set1_ps(-0.f),y),_mm_set1_ps(FLT_MAX)));
        best = _mm_max_ps(best,y);
    }
    if (_mm_movemask_ps(valid)!=15) return -1;
    float lanes[4];
    _mm_storeu_ps(lanes,best);
    for (float y : lanes) if (y > top) top = y;
#endif
    for (; i<n; ++i) {
        if (!std::isfinite(x[i])) return -1;
        if (x[i]>top) top=x[i];
    }
    int result = -1;
    i=0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; i<=n-4; i+=4) {
        if (vmaxvq_u32(vceqq_f32(vld1q_f32(x+i),vdupq_n_f32(top)))) {
            for (int j=i;j<i+4;++j) if (x[j]==top) {
                if (result>=0) return -1;
                result=j;
            }
        }
    }
#elif defined(__SSE2__)
    for (; i<=n-4; i+=4) {
        int mask=_mm_movemask_ps(_mm_cmpeq_ps(_mm_loadu_ps(x+i),_mm_set1_ps(top)));
        if (mask) {
            if (result>=0 || (mask & (mask-1))) return -1;
            result=i+(mask==1?0:mask==2?1:mask==4?2:3);
        }
    }
#endif
    for (;i<n;++i) if (x[i]==top) {
        if (result>=0) return -1;
        result=i;
    }
    return result;
}
}
