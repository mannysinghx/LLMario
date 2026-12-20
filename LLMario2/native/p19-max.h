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
// Defer index lookup until only one winning block remains. A later larger value cancels an
// earlier tie. Nonfinite scores always require the full reference sampler.
inline int unique_max(const float * x, int n) {
    if (!x || n < 1) return -1;
    float top = -FLT_MAX;
    int result = -1;
    bool tied = false;
    int i = 0;
#if (defined(__aarch64__) && defined(__ARM_NEON)) || defined(__SSE2__)
    constexpr int block = 256;
    int winner = -1;
    for (; i <= n-block; i+=block) {
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t peak[4];
        uint32x4_t magnitude[4];
        for (int k=0;k<4;++k) {
            peak[k]=vdupq_n_f32(-FLT_MAX);
            magnitude[k]=vdupq_n_u32(0);
        }
        for (int j=i;j<i+block;j+=16) {
            for (int k=0;k<4;++k) {
                auto y=vld1q_f32(x+j+4*k);
                peak[k]=vmaxq_f32(peak[k],y);
                magnitude[k]=vmaxq_u32(magnitude[k],vreinterpretq_u32_f32(vabsq_f32(y)));
            }
        }
        for (int k=1;k<4;++k) {
            peak[0]=vmaxq_f32(peak[0],peak[k]);
            magnitude[0]=vmaxq_u32(magnitude[0],magnitude[k]);
        }
        if (vmaxvq_u32(magnitude[0])>=0x7f800000u) return -1;
        float high=vmaxvq_f32(peak[0]);
#else
        __m128 peak=_mm_set1_ps(-FLT_MAX);
        __m128 valid=_mm_castsi128_ps(_mm_set1_epi32(-1));
        for (int j=i;j<i+block;j+=4) {
            auto y=_mm_loadu_ps(x+j);
            valid=_mm_and_ps(valid,_mm_cmple_ps(_mm_andnot_ps(_mm_set1_ps(-0.f),y),_mm_set1_ps(FLT_MAX)));
            peak=_mm_max_ps(peak,y);
        }
        if (_mm_movemask_ps(valid)!=15) return -1;
        float lanes[4], high=-FLT_MAX;
        _mm_storeu_ps(lanes,peak);
        for (float y: lanes) if (y>high) high=y;
#endif
        if (high>top || winner<0) {
            top=high;
            winner=i;
            tied=false;
        } else if (high==top) {
            tied=true;
        }
    }
    // Even monotonically increasing logits revisit at most one full block.
    // A tie across blocks can still be superseded by the scalar tail.
    if (winner>=0) {
        if (tied) {
            result=winner; // placeholder until a higher tail score or fallback
        } else {
            for (int j=winner;j<winner+block;++j) if (x[j]==top) {
                if (result>=0) { tied=true; break; }
                result=j;
            }
        }
    }
#endif
    for (;i<n;++i) {
        if (!std::isfinite(x[i])) return -1;
        if (result<0 || x[i]>top) {
            top=x[i];
            result=i;
            tied=false;
        } else if (x[i]==top) tied=true;
    }
    return tied ? -1 : result;
}
}
