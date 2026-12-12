/* Independent, frozen v2 inference. The inputs (including theta and weights)
 * are read-only. All transient state lives in caller-owned scratch arrays. */
#include <float.h>
#include <math.h>
#include <stdint.h>

#if FLT_EVAL_METHOD != 0 || FLT_RADIX != 2 || DBL_MANT_DIG != 53 || defined(__FAST_MATH__)
#error "This kernel requires strict double-precision arithmetic"
#endif

typedef struct {
    int64_t n_input, n_exc, substeps, refractory_e, refractory_i, slots;
    double h, tau_e, tau_i, tau_ge, tau_gi, rest_e, rest_i, reset_e, reset_i,
           threshold_i, reversal_e, reversal_ie, exc_to_inh, inh_to_exc;
} Config;

/* Independent of learning rule since neither plasticity nor adaptation runs.
 * Accumulate weights directly into future slots in the reference emission
 * order. A slot remains separate from the decaying conductance until delivery,
 * preserving both rounding and pending arrivals across rest and retry. */
void lif_frozen(const Config *c, const double *weights, const int32_t *delays,
                const double *thresholds, const uint8_t *tape, int64_t start, int64_t length,
                double *queue, double *state, int64_t *history, int32_t *counts, double *sum) {
    const int64_t n = c->n_exc;
    double *ve = state, *ge = ve + n, *gi = ge + n, *vi = gi + n, *drive = vi + n;
    int64_t *release_e = history, *release_i = release_e + n, *pending = release_i + n;
    int64_t *seen = pending + n, *active = seen + n;
    const double h = c->h, mid_e = exp(-h / (2 * c->tau_ge)), mid_i = exp(-h / (2 * c->tau_gi));
    const double decay_e = exp(-h / c->tau_ge), decay_i = exp(-h / c->tau_gi);
    const double passive_i = exp(-h / c->tau_i);
    int64_t n_active = 0, inhibited = 0;
    for (int64_t j = 0; j < n; ++j) {
        /* Before its first paired input each interneuron stays at rest.
         * Handle custom configurations with spontaneous activity as well. */
        if (c->rest_i > c->threshold_i) seen[j] = 1;
        if (seen[j]) active[n_active++] = j;
        inhibited += pending[j];
    }

    for (int64_t t = 0; t < length; ++t) {
        const int64_t slot = (start + t) % c->slots;
        if (tape) {
            for (int64_t i = 0; i < c->n_input; ++i) {
                if (!tape[t * c->n_input + i]) continue;
                for (int64_t j = 0; j < n; ++j) {
                    const int64_t s = i * n + j, delay = delays[s];
                    /* No attempt can reach delays beyond the entire retry horizon. */
                    if (delay >= c->slots) continue;
                    int64_t dest = slot + delay;
                    if (dest >= c->slots) dest -= c->slots;
                    queue[dest * n + j] += weights[s];
                }
            }
        }
        for (int64_t j = 0; j < n; ++j) {
            ge[j] += queue[slot * n + j];
            queue[slot * n + j] = 0.0;
        }
        for (int64_t k = 0; k < c->substeps; ++k) {
            const int64_t tick = (start + t) * c->substeps + k;
            if (inhibited) {
                for (int64_t j = 0; j < n; ++j) {
                    gi[j] += (inhibited - pending[j]) * c->inh_to_exc;
                }
            }
            inhibited = 0;
            /* No I-to-I synapses. Inhibitory conductance there remains zero. */
            for (int64_t a = 0; a < n_active; ++a) {
                const int64_t j = active[a];
                const double exc = drive[j] * mid_e;
                drive[j] *= decay_e;
                pending[j] = 0;
                if (tick < release_i[j]) {
                    vi[j] = c->reset_i;
                    continue;
                }
                const double total = 1.0 + exc;
                const double eq = (c->rest_i + exc * c->reversal_e) / total;
                const double factor = total == 1.0 ? passive_i : exp(-h * total / c->tau_i);
                vi[j] = eq + (vi[j] - eq) * factor;
                if (vi[j] > c->threshold_i) {
                    ++inhibited;
                    pending[j] = 1;
                    vi[j] = c->reset_i;
                    release_i[j] = tick + 1 + c->refractory_i;
                }
            }
            for (int64_t j = 0; j < n; ++j) {
                const double exc = ge[j] * mid_e, inh = gi[j] * mid_i;
                ge[j] *= decay_e;
                gi[j] *= decay_i;
                double v = c->reset_e;
                if (tick >= release_e[j]) {
                    const double total = 1.0 + exc + inh;
                    const double eq = (c->rest_e + exc * c->reversal_e + inh * c->reversal_ie) / total;
                    v = eq + (ve[j] - eq) * exp(-h * total / c->tau_e);
                    if (v > thresholds[j]) {
                        v = c->reset_e;
                        release_e[j] = tick + 1 + c->refractory_e;
                        ++counts[j];
                        /* The I update for this tick is over. Inject the paired
                         * E spike for the next tick, even at a call boundary. */
                        drive[j] += c->exc_to_inh;
                        if (!seen[j]) {
                            active[n_active++] = j;
                            seen[j] = 1;
                        }
                    }
                }
                ve[j] = v;
                sum[j] += v;
            }
        }
    }
}
