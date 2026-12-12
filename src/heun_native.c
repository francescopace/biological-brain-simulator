/* Optional float32 kernel for src.integration._heun_cpu.
 * Keep each intermediate and the order of operations identical to NumPy.
 * The build disables contraction and fast math. No input is mutated. */
#include <float.h>
#include <stddef.h>
#include <stdint.h>

#if FLT_EVAL_METHOD != 0 || FLT_RADIX != 2 || FLT_MANT_DIG != 24 || defined(__FAST_MATH__)
#error "This kernel requires strict single-precision arithmetic"
#endif

void brain_heun_f32(const float *initial_v, const float *initial_u,
                    const float *current, const float *a, const float *b,
                    float *restrict v, float *restrict u, uint8_t *restrict fired,
                    size_t n, int steps, float h, float half_h) {
    size_t remaining = n;
    for (size_t i = 0; i < n; ++i) {
        fired[i] = initial_v[i] >= 30.0f;
        remaining -= fired[i];
        v[i] = fired[i] ? 30.0f : initial_v[i];
        u[i] = initial_u[i];
    }

    for (int step = 0; step < steps && remaining; ++step) {
        for (size_t i = 0; i < n; ++i) {
            if (fired[i]) continue;
            const float vi = v[i], ui = u[i];
            const float dv = 0.04f * vi * vi + 5.0f * vi + 140.0f - ui + current[i];
            const float du = a[i] * (b[i] * vi - ui);
            const float stage = vi + h * dv;
            const float pv = stage > 30.0f ? 30.0f : stage;
            const float pu = ui + h * du;
            const float nv = vi + half_h * (
                dv + 0.04f * pv * pv + 5.0f * pv + 140.0f - pu + current[i]);
            const float nu = ui + half_h * (du + a[i] * (b[i] * pv - pu));
            if (nv >= 30.0f) {
                /* vi < 30 <= nv implies the clipped fraction lies in [0,1]. */
                const float delta = nv - vi;
                const float fraction = (30.0f - vi) / (delta < 1e-12f ? 1e-12f : delta);
                u[i] = ui + fraction * (nu - ui);
                v[i] = 30.0f;
                fired[i] = 1;
                --remaining;
            } else {
                u[i] = nu;
                v[i] = nv;
            }
        }
    }
}
