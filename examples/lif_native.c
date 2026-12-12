/* CPU backend for examples.mnist_paper_reference.ReferenceNetwork (v2).
 * Keep the order and precision of the NumPy reference. No fast math or FMA.
 * All storage belongs to the Python caller. */
#include <float.h>
#include <math.h>
#include <stdint.h>

#if FLT_EVAL_METHOD != 0 || FLT_RADIX != 2 || DBL_MANT_DIG != 53 || defined(__FAST_MATH__)
#error "This kernel requires strict double-precision arithmetic"
#endif

typedef struct {
    int64_t n_input, n_exc, substeps, refractory_e, refractory_i;
    double dt, tau_e, tau_i, tau_ge, tau_gi, rest_e, rest_i, reset_e, reset_i,
           threshold_e, threshold_i, reversal_e, reversal_ie, reversal_ii,
           theta_offset, theta_plus, theta_tau, exc_to_inh, inh_to_exc,
           weight_max, trace_pre_tau, trace_post1_tau, trace_post2_tau,
           eta_pre, eta_post, power_eta, power_target, power_mu;
} Config;

typedef struct {
    double *weights, *last_pre, *pre_trace, *theta, *v_e, *v_i, *ge_e, *gi_e,
           *ge_i, *gi_i, *last_post, *last_inh;
    int64_t *release_e, *release_i;
    uint8_t *pending_e, *pending_i;
} State;

/* Stable counting sort of synaptic deliveries by arrival step. The previous
 * call's pending events precede newly emitted ones. Future events stay in
 * emission order so that splitting a tape leaves all state unchanged. */
int64_t lif_schedule(const Config *c, int64_t start, int64_t length,
                     const uint8_t *tape, const int32_t *delays,
                     int64_t pending, const int64_t *times, const int64_t *ids,
                     int64_t *bounds, int64_t *events, int64_t *future, int64_t *future_ids) {
    int64_t count = 0;
    for (int pass = 0; pass < 2; ++pass) {
        /* Pass 0 counts events. Pass 1 uses the running offsets as cursors. */
        for (int64_t k = 0; k < pending; ++k) {
            int64_t t = times[k] - start;
            if (t >= length) {
                if (!pass) {
                    future[count] = times[k];
                    future_ids[count++] = ids[k];
                }
            } else if (pass) {
                events[bounds[t + 1]++] = ids[k];
            } else {
                ++bounds[t + 1];
            }
        }
        for (int64_t t = 0; t < length; ++t) {
            for (int64_t i = 0; i < c->n_input; ++i) {
                if (!tape[t * c->n_input + i]) continue;
                for (int64_t j = 0; j < c->n_exc; ++j) {
                    const int64_t s = i * c->n_exc + j;
                    const int64_t a = t + delays[s];
                    if (a >= length) {
                        if (!pass) {
                            future[count] = start + a;
                            future_ids[count++] = s;
                        }
                    } else if (pass) {
                        events[bounds[a + 1]++] = s;
                    } else {
                        ++bounds[a + 1];
                    }
                }
            }
        }
        if (!pass) {
            int64_t cursor = 0;
            for (int64_t t = 1; t <= length; ++t) {
                int64_t n = bounds[t];
                bounds[t] = cursor;
                cursor += n;
            }
        }
    }
    return count;
}

static inline double membrane(double v, double ge, double gi, double h, double tau,
                              double rest, double reversal_e, double reversal_i,
                              double passive_exp) {
    const double total = 1.0 + ge + gi;
    const double equilibrium = (rest + ge * reversal_e + gi * reversal_i) / total;
    const double factor = total == 1.0 ? passive_exp : exp(-h * total / tau);
    return equilibrium + (v - equilibrium) * factor;
}

static inline void post(const Config *c, State *s, int64_t j, double end) {
    const double post2 = exp(-(end - s->last_post[j]) / c->trace_post2_tau);
    for (int64_t k = j; k < c->n_input * c->n_exc; k += c->n_exc) {
        const double decay = exp(-(end - s->last_pre[k]) / c->trace_pre_tau);
        const double w = s->weights[k];
        double next;
        if (s->pre_trace) {
            const double x = s->pre_trace[k] * decay;
            const double gap = w > c->weight_max ? 0.0 : c->weight_max - w;
            const double scale = c->power_mu == 0.5 ? sqrt(gap) : pow(gap, c->power_mu);
            next = w + c->power_eta * (x - c->power_target) * scale;
            if (next < 0.0) next = 0.0;
        } else {
            next = w + c->eta_post * decay * post2;
        }
        s->weights[k] = next > c->weight_max ? c->weight_max : next;
    }
}

void lif_advance(const Config *c, State *s, int64_t start, int64_t length,
                 const int64_t *bounds, const int64_t *events, int learn, int adapt,
                 int32_t *counts_e, int32_t *counts_i, double *voltages, double *input) {
    const double h = c->dt, mid_e = exp(-h / (2 * c->tau_ge)), mid_i = exp(-h / (2 * c->tau_gi));
    const double decay_e = exp(-h / c->tau_ge), decay_i = exp(-h / c->tau_gi);
    const double passive_e = exp(-h / c->tau_e), passive_i = exp(-h / c->tau_i);
    const double theta_decay = exp(-h / c->theta_tau);
    int64_t n_inh = 0;
    for (int64_t j = 0; j < c->n_exc; ++j) n_inh += s->pending_i[j];

    for (int64_t t = 0; t < length; ++t) {
        const int64_t tick = (start + t) * c->substeps;
        const double now = tick * h;
        /* Sum each neuron's inputs before adding them to the accumulated
         * conductance. This matches the rounding of np.bincount. */
        for (int64_t i = bounds[t]; i < bounds[t + 1]; ++i) {
            const int64_t k = events[i], j = k % c->n_exc;
            input[j] += s->weights[k];
            if (s->pre_trace) {
                s->pre_trace[k] = s->pre_trace[k] * exp(-(now - s->last_pre[k]) / c->trace_pre_tau) + 1.0;
            } else if (learn) {
                const double w = s->weights[k] - c->eta_pre * exp(-(now - s->last_post[j]) / c->trace_post1_tau);
                s->weights[k] = w < 0.0 ? 0.0 : w;
            }
            s->last_pre[k] = now;
        }
        for (int64_t sub = 0; sub < c->substeps; ++sub) {
            const int64_t current = tick + sub;
            const double end = (current + 1) * h;
            int64_t next_inh = 0;
            for (int64_t j = 0; j < c->n_exc; ++j) {
                s->ge_i[j] += s->pending_e[j] * c->exc_to_inh;
                s->gi_e[j] += (n_inh - s->pending_i[j]) * c->inh_to_exc;
                if (!sub) {
                    s->ge_e[j] += input[j];
                    input[j] = 0.0;
                }
                if (adapt) s->theta[j] *= theta_decay;
                const int exc_ready = current >= s->release_e[j];
                const int inh_ready = current >= s->release_i[j];
                const double ve = exc_ready ? membrane(s->v_e[j], s->ge_e[j] * mid_e, s->gi_e[j] * mid_i,
                    h, c->tau_e, c->rest_e, c->reversal_e, c->reversal_ie, passive_e) : c->reset_e;
                const double vi = inh_ready ? membrane(s->v_i[j], s->ge_i[j] * mid_e, s->gi_i[j] * mid_i,
                    h, c->tau_i, c->rest_i, c->reversal_e, c->reversal_ii, passive_i) : c->reset_i;
                s->ge_e[j] *= decay_e;
                s->gi_e[j] *= decay_i;
                s->ge_i[j] *= decay_e;
                s->gi_i[j] *= decay_i;
                s->pending_e[j] = exc_ready && ve > c->threshold_e + s->theta[j] - c->theta_offset;
                s->pending_i[j] = inh_ready && vi > c->threshold_i;
                if (s->pending_e[j]) {
                    if (learn) post(c, s, j, end);
                    s->last_post[j] = end;
                    s->release_e[j] = current + 1 + c->refractory_e;
                    if (adapt) s->theta[j] += c->theta_plus;
                    ++counts_e[j];
                }
                if (s->pending_i[j]) {
                    s->last_inh[j] = end;
                    s->release_i[j] = current + 1 + c->refractory_i;
                    ++counts_i[j];
                    ++next_inh;
                }
                s->v_e[j] = s->pending_e[j] ? c->reset_e : ve;
                s->v_i[j] = s->pending_i[j] ? c->reset_i : vi;
                voltages[j] += s->v_e[j];
            }
            n_inh = next_inh;
        }
    }
}
