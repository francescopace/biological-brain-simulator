"""Nearest-neighbor MNIST STDP timed at input-to-cortex arrivals.

Each (delay, source neuron) acts as a virtual presynaptic neuron. This lets
the production pair rule keep its window, amplitudes, clipping and LTP-before-
LTD order, including when an arrival coincides with a postsynaptic spike.
The history is per source and delay, independent of the number of targets.
"""

from __future__ import annotations

import math

import torch

from examples.training_checkpoint import array_digest
from src.region import MAX_DELAY_STEPS
from src.synaptic_events import SynapseEventIndex


class ArrivalPairSTDP:
    """Keep one instance for a fixed network, including rest between images.

    Call step immediately after every brain.step(). During rest, learn=False
    records new emissions and arrivals but suppresses both weight updates.
    Resume an ongoing simulation with the matching state_dict() snapshot.
    """

    def __init__(self, brain, *, state=None):
        self.brain = brain
        self.source = brain.regions["input"]
        self.target_region = brain.regions["cortex"]
        self.projection = brain.get_projection("input", "cortex")
        self.ns = self.projection.n_synapses
        self.n_pre = self.source.n_neurons
        self.n_post = self.target_region.n_neurons
        self.dt = brain.dt
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("Arrival STDP requires finite positive dt")
        self.last_step = brain.step_count
        if self.last_step and state is None:
            raise ValueError("An ongoing brain requires saved arrival STDP state")
        self._topology = tuple(x.clone() for x in self._endpoints())
        pre, post, delays = self._topology
        if bool(((delays < 1) | (delays >= MAX_DELAY_STEPS)).any()):
            raise ValueError("Arrival STDP requires valid positive synaptic delays")
        if bool(((pre < 0) | (pre >= self.n_pre) | (post < 0) | (post >= self.n_post)).any()):
            raise ValueError("Invalid input-to-cortex synapse endpoints")
        self._virtual_pre = delays * self.n_pre + pre
        # Propagation still looks up the original source indices each step.
        # Give the virtual indices their own cache to avoid rebuilding both.
        self._pre_events = SynapseEventIndex()
        depth = int(delays.max()) + 1 if self.ns else 1
        self._history = torch.zeros((depth, self.n_pre), dtype=torch.bool, device=pre.device)
        self._last_arrival = self.source.last_spike_time.new_full((depth * self.n_pre,), -math.inf)
        if state is not None:
            self._restore(state)

    def _endpoints(self):
        proj = self.projection
        return proj.syn_pre[:self.ns], proj.syn_post[:self.ns], proj.syn_delay[:self.ns]

    def _check_topology(self):
        if (self.brain.dt != self.dt or self.projection.n_synapses != self.ns
                or self.source.n_neurons != self.n_pre or self.target_region.n_neurons != self.n_post
                or any(not torch.equal(a, b) for a, b in zip(self._topology, self._endpoints()))):
            raise ValueError("Arrival STDP requires fixed topology, delays and dt")

    def step(self, *, learn: bool):
        self._check_topology()
        if self.brain.step_count != self.last_step + 1:
            raise ValueError("Arrival STDP must follow every brain step exactly once")
        self.last_step = self.brain.step_count
        if not self.ns:
            return 0
        # Row d contains the source spikes emitted d ticks ago. Row zero
        # overwrites the wrapped row before any pairing takes place.
        self._history = torch.roll(self._history, 1, dims=0)
        self._history[0].copy_(self.source.fired[:self.n_pre])
        arrivals = self._history.view(-1)
        self._last_arrival.masked_fill_(arrivals, self.brain.time)
        proj = self.projection
        if not learn or not proj.plasticity_enabled:
            return 0
        s = slice(0, self.ns)
        return self.brain.stdp.apply_event(
            fired_pre=arrivals, fired_post=self.target_region.fired[:self.n_post],
            syn_pre=self._virtual_pre, syn_post=proj.syn_post[s],
            pre_last_spike_arr=self._last_arrival,
            post_last_spike_arr=self.target_region.last_spike_time[:self.n_post],
            A_plus=proj.syn_A_plus[s], A_minus=proj.syn_A_minus[s],
            alive=proj.syn_alive[s], weights=proj.syn_weight[s],
            min_weight=proj.syn_min_weight[s], max_weight=proj.syn_max_weight[s],
            current_time=self.brain.time, event_indices=(self._pre_events, proj._post_events),
        )

    def _digest(self):
        return array_digest(*(x.cpu().numpy() for x in
                              (*self._topology, self._history, self._last_arrival)))

    def state_dict(self):
        """Return independent, strict-JSON data. Zero denotes no prior arrival."""
        self._check_topology()
        if self.last_step != self.brain.step_count:
            raise ValueError("Cannot checkpoint arrival STDP with an unprocessed brain step")
        return {
            "version": 1, "step_count": self.last_step, "time": self.brain.time,
            "dt": self.dt, "n_post": self.n_post, "sha256": self._digest(),
            "pending": torch.where(self._history.view(-1))[0].tolist(),
            "last_arrival": self._last_arrival.clamp_min(0).tolist(),
        }

    def _restore(self, state):
        if (not isinstance(state, dict) or state.get("version") != 1
                or state.get("step_count") != self.last_step or state.get("time") != self.brain.time
                or state.get("dt") != self.dt or state.get("n_post") != self.n_post):
            raise ValueError("Arrival STDP checkpoint cursor or configuration mismatch")
        pending, times = state.get("pending"), state.get("last_arrival")
        size = self._history.numel()
        if (not isinstance(pending, list) or any(type(i) is not int or not 0 <= i < size for i in pending)
                or not isinstance(times, list) or len(times) != size
                or any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in times)):
            raise ValueError("Invalid arrival STDP history")
        self._history.view(-1)[pending] = True
        self._last_arrival = self._last_arrival.new_tensor(times)
        self._last_arrival.masked_fill_(self._last_arrival == 0, -math.inf)
        if self._digest() != state.get("sha256"):
            raise ValueError("Arrival STDP history or topology mismatch")
