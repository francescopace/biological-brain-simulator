"""Matched cortical populations for the Iris reward-learning experiment."""

from numbers import Integral

import numpy as np
import torch

from src.region import _SYN_SPECS


MODES = ("off", "small", "large", "scheduled", "adaptive")
BLOCK = 20
SCHEDULE = (3, 7, 11)
CAPACITY = BLOCK * (len(SCHEDULE) + 1)
PROBE_PER_CLASS = 8
MIN_RESPONSES = 12
MIN_ERRORS = 2


def _order_synapses(path, last_endpoint):
    """Keep an edge in reserve until both of its endpoints have joined."""
    # counts[n] includes exactly the edges whose cortical endpoints are < n.
    counts = np.bincount(last_endpoint.cpu().numpy() + 1, minlength=CAPACITY + 1).cumsum().tolist()
    order = torch.argsort(last_endpoint, stable=True)
    for field, _, _ in _SYN_SPECS:
        data = getattr(path, field)[:path.n_synapses]
        data.copy_(data[order])
    return counts


class CortexGrowth:
    """Activate nested prefixes of a seed's initial cells and synapses.

    The unused suffix is a template, never simulated. A saved inference
    checkpoint needs only the live prefix. No growth resumes from disk.
    """

    def __init__(self, brain, mode, *, initial_weight, stdp_scale, initial_size=None):
        cortex = brain.regions["cortex"]
        if mode not in MODES[1:] or cortex.n_neurons != CAPACITY or brain.step_count:
            raise ValueError("Expected a fresh 80-cell Iris cortex and an active cortex mode")
        if initial_size is not None and (mode != "small" or isinstance(initial_size, bool)
                                         or not isinstance(initial_size, Integral)
                                         or not 1 <= initial_size <= CAPACITY):
            raise ValueError("Only a manually grown cortex accepts a custom initial size")
        self.mode = mode
        self.cortex = cortex
        incoming = brain.get_projection("input", "cortex")
        outgoing = brain.enable_projection_plasticity(
            "cortex", "motor", A_plus=0.01 * stdp_scale, A_minus=0.012 * stdp_scale)
        outgoing.syn_weight[:outgoing.n_synapses] = initial_weight
        n = cortex.n_synapses
        recurrent = torch.maximum(cortex.syn_pre[:n], cortex.syn_post[:n])
        self.paths = [
            (incoming, _order_synapses(incoming, incoming.syn_post[:incoming.n_synapses])),
            (cortex, _order_synapses(cortex, recurrent)),
            (outgoing, _order_synapses(outgoing, outgoing.syn_pre[:outgoing.n_synapses])),
        ]
        self.next_size = initial_size or (CAPACITY if mode == "large" else BLOCK)
        self._active_size = 0
        self.begin_epoch()

    def begin_epoch(self):
        """Expand only after the previous measured state has been saved."""
        size = self.next_size
        if (isinstance(size, bool) or not isinstance(size, Integral)
                or not self._active_size <= size <= CAPACITY):
            raise ValueError("Cortical growth cannot shrink or exceed the template")
        self._active_size = size
        self.cortex.n_neurons = size
        self.cortex.neuron_alive[:size] = True
        self.cortex.neuron_alive[size:] = False
        for path, counts in self.paths:
            n = counts[size]
            path.n_synapses = n
            path.syn_alive[:n] = True
            path.syn_alive[n:] = False

    def after_epoch(self, epoch, brain, X_train, y_train, evaluate):
        """Choose the next epoch's population using training examples alone."""
        size = self.cortex.n_neurons
        row = dict(size=size, next_size=size, reason=None, probe=None)
        if self.mode == "small" or size == CAPACITY:
            return row
        midpoint = SCHEDULE[size // BLOCK - 1]
        if self.mode == "scheduled":
            if epoch == midpoint:
                row["reason"] = "scheduled"
        elif midpoint - 1 <= epoch <= midpoint + 1:
            # The 13 ms pre-teacher window is often silent even on easy
            # examples. Use an independent, teacher-free 80 ms response.
            ids = np.concatenate([np.flatnonzero(y_train == c)[:PROBE_PER_CLASS]
                                  for c in range(3)])
            pred = evaluate(brain, X_train[ids], y_train[ids]).spike_predictions
            responded = int(np.sum(pred >= 0))
            errors = int(np.sum((pred >= 0) & (pred != y_train[ids])))
            row["probe"] = dict(train_indices=ids.tolist(), predictions=pred.tolist(),
                                responded=responded, errors=errors)
            if responded >= MIN_RESPONSES and errors >= MIN_ERRORS:
                row["reason"] = "errors"
            elif epoch == midpoint + 1:
                row["reason"] = "deadline"
        if row["reason"]:
            self.next_size = row["next_size"] = size + BLOCK
        return row
