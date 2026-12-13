# Specialization and adaptive plasticity in the 200-pair network

13 December 2026

**Result.** I made neighboring neurons respond less similarly to images. Accuracy changed by +0.19 percentage points relative to ordinary training. Increasing the plasticity of broadly responsive cells changed accuracy by +0.01 points. Both paired intervals included zero. I retained the original 200-pair models.

## Plan before continuation

I fixed the following comparison before running the three continuations. I start from the [200-pair models trained on 30,000 images](roadmap.md#4-training-200-pairs-on-30000-images), seeds 301–303. I draw 1,500 examples without replacement from the 25,000 training rows outside the 5,000 calibration rows. Every branch repeats the same examples in the same order within a seed. This brings each branch to 31,500 image presentations before retries, still 30,000 distinct images.

I copy the entire starting state into each branch, including weights, thresholds, traces and clock. The ordinary STDP branch determines all training retries. I share the same Poisson draws, simulate adaptation and STDP during stimulus and rest, and apply the following changes only at the end of a training image, after all its attempts.

- **Standard.** I continue the original power-law STDP at a rate of 0.001.
- **Specialization.** Every 500 images I find each neuron's nearest neighbor by the cosine of their input weight vectors. If both fire during the same accepted presentation, I move the first input vector away from the second. For unit vectors u and v, the new direction is proportional to u − 0.008 × (v − (u · v)u). I clip negative components, restore the original norm and cap each synapse at 1. I compute all updates simultaneously. This is a training intervention outside the spiking circuit.
- **Adaptive plasticity.** I double the net STDP weight change over an image for the least selective quarter of the neurons, within the original weight bounds. I rank cells by Hoyer sparsity of their spike counts across images, assigning silence a score of zero. I start from the 5,000 calibration responses without using their labels. I then use only the last 500 accepted training responses to update the ranking every 500 examples. The gain applies to the net change. It does not alter spike generation within the image.

I compare nearest-neighbor weight similarity, response sparsity and preferred-digit spike fractions to see what the interventions change. For each frozen model I use the same [purity rule](roadmap.md#1-weighting-the-mnist-votes), 5,000 existing calibration labels and 5,000 previously used validation images. Inference retries are independent for each network.

**Decision rule.** To advance, an intervention must improve accuracy in every seed and have a positive lower bound of the paired 95% image interval against both standard continuation and the original frozen networks. If both pass, I choose the higher mean, breaking ties in favor of specialization. I resample images within digits 5,000 times, preserving all three seeds for each image. These intervals condition on the trained networks and calibration labels. I use this repeated validation only to screen candidates. I keep new validation rows and the official test outside the study.

## What changed during training?

I completed all nine continuations. Each condition used 4,736 attempts across three seeds to present 4,500 images, including 236 retries. I checked the simulation clocks against these counts and verified the stored responses and targets for all nine blocks per condition.

| Seed | Matched attempts per condition | Coactive cell updates | Cell updates with extra STDP | Distinct cells targeted for extra STDP |
|---|---:|---:|---:|---:|
| 301 | 1,585 | 3,722 | 2,036 | 97/200 |
| 302 | 1,573 | 3,760 | 1,920 | 103/200 |
| 303 | 1,578 | 3,603 | 2,035 | 97/200 |

I counted each neuron once per image when it fired alongside its nearest neighbor in the specialization condition. For adaptive plasticity I counted each targeted neuron whose weights changed on that image before amplification. The target set contained 50 cells per block and covered 297 distinct cells across the three networks.

With the same retries as standard training, the accepted presentation produced fewer than five spikes on 25 of the 4,500 images for specialization and 17 for adaptive plasticity. I retained those trials. The standard condition reached five spikes on every accepted presentation by construction.

The specialization rule reduced the mean cosine similarity to the nearest neighbor in all three seeds. Across the 600 cells, similarity averaged **0.8862** after specialization and **0.9123** after standard training. This checks how similar the input weights became. Whether the outputs distinguish more digits is a separate question.

I also checked whether cells with similar input weights started responding to different images. I kept each neuron's original nearest neighbor fixed for this diagnostic. For each pair I took the cosine between their two vectors of 5,000 calibration spike counts. Averaging over all neurons, including both directions for mutual nearest neighbors, gave **0.5393** after standard training and **0.4799** after specialization. This exploratory measurement showed that the response patterns also became less similar.

In a second exploratory check I used the labels only to inspect the first group selected by response sparsity. Before continuation, the 50 selected cells per seed had a mean purity of **71.04%**, compared with **80.77%** for the others. Those same 50 cells averaged 72.86% after standard training and 73.10% after adaptive training. Most of the increase also appeared in the control. These are calibration measurements on the same images used to identify the first group.

## Repeated validation

I scored 5,000 validation images per seed. The last column counts confusions in both directions across 3,000 predictions on digits 4 and 9.

| Network | Seed 301 | Seed 302 | Seed 303 | Mean accuracy | 4 ↔ 9 |
|---|---:|---:|---:|---:|---:|
| Original | 85.86% | 85.88% | 85.02% | **85.59%** | 502 |
| Standard continuation | 85.64% | 85.52% | 85.28% | 85.48% | 491 |
| Specialization | 85.94% | 85.94% | 85.14% | 85.67% | 510 |
| Adaptive plasticity | 85.94% | 85.56% | 84.98% | 85.49% | 514 |

| Intervention | Change vs. standard, points (95% interval) | Change vs. original, points (95% interval) |
|---|---:|---:|
| Specialization | +0.19 (−0.11 to +0.50) | +0.09 (−0.25 to +0.43) |
| Adaptive plasticity | +0.01 (−0.27 to +0.30) | −0.09 (−0.42 to +0.26) |

On seed 303 both interventions fell below the standard continuation. Relative to that control, specialization corrected 292 mistakes and introduced 263 across the 15,000 predictions. Adaptive plasticity corrected 241 and introduced 239. I independently reproduced all 60,000 predictions for the four conditions from the stored spike counts.

The following diagnostics average over all 600 excitatory neurons. I measure similarity using each neuron's current nearest neighbor. I measure sparsity and digit purity on the 5,000 calibration responses. All neurons received a digit assignment.

| Network | Weight similarity | Response sparsity | Mean purity |
|---|---:|---:|---:|
| Original | 0.9117 | 0.8803 | 78.34% |
| Standard continuation | 0.9123 | 0.8808 | 78.52% |
| Specialization | 0.8862 | 0.8821 | 78.17% |
| Adaptive plasticity | 0.9125 | 0.8808 | 78.66% |

**Decision.** Neither intervention qualified for fresh validation. Moving similar input vectors apart also reduced the overlap between their response patterns, yet the digit assignments became slightly less selective on average. I would check whether the cells that changed most represented competing digits or useful variants of the same digit before increasing the repulsion. This screen concerns one strength per intervention, three fixed starting networks, and one short continuation.

## Reproduction

I start with the [completed 200-pair study](experiments.md#continue-the-200-pair-networks) in the same native CPU environment. The plan reads its original frozen responses and verifies all model and calibration identities. I use seed 20261225 to draw one set of 1,500 rows for all networks. Each seed shuffles this set independently. The input generator uses training positions 30,000 through 31,499, so repeated images receive new Poisson draws.

```bash
export BRAIN_NATIVE_LIF=1 BRAIN_DEVICE=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
source_dir=results/lif-200
out=results/lif-refine
python -m examples.mnist_refine plan --source "$source_dir" --output "$out"
for seed in 301 302 303
do
  python -m examples.mnist_refine train --source "$source_dir" --output "$out" --seed "$seed"
done
python -m examples.mnist_refine_score --source "$source_dir" --output "$out" --workers 3
python -m examples.mnist_refine_score --source "$source_dir" --output "$out" --workers 3 --verify
```

Each `seed_N/run.json` records the neurons targeted in each block, how often the rule applied and the resulting model hashes. In `summary.json`, `models` contains mean validation results and paired effects. The `runs` list contains per-image predictions by seed and branch. The verification command checks the saved responses against the network, data and training history, then recalculates the report without repeating inference.

To reproduce the two exploratory checks, run the following Python code from the repository root in the same environment. Each line prints mean purity for the first 50 targets, mean purity for the other 150 cells and mean response cosine for the original neighbor pairs.

```python
from pathlib import Path
import json
import numpy as np
from examples import mnist_refine as study, mnist_vote as vote

source = Path("results/lif-200")
out = Path("results/lif-refine")
for arm in ("original", *study.ARMS):
    stats = []
    for seed in vote.SEEDS:
        root = out / f"seed_{seed}"
        first = json.loads((root / "run.json").read_text())["blocks"][0]
        target, neighbor = first["target"], first["nearest"]
        base = source / f"seed_{seed}" / "sample_000030000"
        folder = base if arm == "original" else root / arm
        with np.load(folder / "responses.npz") as cache:
            x = cache["readout_spikes"].astype(float)
            purity = vote.weights(x, cache["readout_y"])[1]["purity"]
            norm = np.linalg.norm(x, axis=0)
            assert norm.min() > 0
            unit = x / norm
            stats.append([purity[target].mean(), np.delete(purity, target).mean(),
                          (unit * unit[:, neighbor]).sum(0).mean()])
    print(arm, np.round(np.mean(stats, axis=0), 5))
```
