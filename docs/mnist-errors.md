# Where the MNIST vote fails

13 December 2026

**Looking only at 4 and 9 would miss much of the opportunity.** On the 400-pair networks, even a perfect choice whenever 4 and 9 held the top two places could lift accuracy only from 88.26% to 89.94% on this validation set. To reach 90% here, I would also need to resolve other pairs or change which digits receive the strongest votes.

I used the [frozen networks at 30,000 images](roadmap.md#4-training-200-pairs-on-30000-images) and the [original calibration and repeated validation sets](roadmap.md#1-weighting-the-mnist-votes), each with 500 images per digit. The three seeds (301, 302 and 303) saw the same validation images. Each row below covers 15,000 predictions on 5,000 distinct images. I used the saved spikes throughout, with no new training or test predictions. These measurements are exploratory.

![With purity weighting, the true digit placed second in 1,165 of 2,162 errors with 200 pairs and 1,069 of 1,761 with 400 pairs. The most common confusion was 4 with 9.](mnist-errors.png)

## Can I recover the correct answer from the two leading votes?

I ranked only digits with positive votes, breaking ties in favor of the smaller digit. The final column gives the maximum accuracy if I could always pick the correct digit from those two candidates. This calculation uses the true label to show how much room there is to improve. I evaluate actual changes to the readout in the [spike information study](spike-information.md).

| Pairs | Vote | Accuracy | Errors | True digit second | Third or lower with votes | No vote for true digit | Top-two coverage |
|---:|---|---:|---:|---:|---:|---:|---:|
| 200 | Equal | 84.56% | 2,316 | 1,256 | 409 | 651 | 92.93% |
| 200 | Purity | 85.59% | 2,162 | 1,165 | 346 | 651 | 93.35% |
| 400 | Equal | 87.71% | 1,844 | 1,123 | 404 | 317 | 95.19% |
| 400 | Purity | 88.26% | 1,761 | 1,069 | 375 | 317 | 95.39% |

With purity weighting, the true digit placed second in **53.89% of errors with 200 pairs** and **60.70% with 400**. The smaller networks made 401 more errors overall. I counted 334 more cases where the true digit received no votes, 96 more second-place finishes and 29 fewer lower finishes with positive votes. These are differences between totals. The [training histories](roadmap.md#4-training-200-pairs-on-30000-images) also differed in how the first 1,000 images were retried.

Every network predicted a digit on every trial. A missing vote means that no cell assigned to the **true digit** fired. Changing the weighting or timing of those same spikes cannot give that digit a positive score if I keep the same assignments. Even a perfect choice among *all* digits with votes would reach at most 95.66% with 200 pairs and 97.89% with 400.

## Which decisions are close?

I measured the gap between the two highest scores as their difference divided by their sum. For example, scores of 11 and 9 give a gap of 0.10. I used 0.10 as a descriptive cutoff. A small gap indicates similar scores, without estimating a probability of error.

| Pairs with purity weighting | Gap ≤ 0.10 | Incorrect among these | Fraction of all errors |
|---:|---:|---:|---:|
| 200 | 736 | 428 (58.15%) | 19.80% |
| 400 | 653 | 382 (58.50%) | 21.69% |

The closest votes were often wrong, but roughly four out of five mistakes had larger gaps. I therefore [compared timing rules](spike-information.md#screening-on-repeated-validation) on all validation images.

## Why 4 and 9?

| Pairs | Vote | 4 read as 9 | 9 read as 4 | Total swaps | True digit second in swaps | True digit absent in swaps |
|---:|---|---:|---:|---:|---:|---:|
| 200 | Equal | 228 | 300 | 528 | 366 | 95 |
| 200 | Purity | 214 | 288 | 502 | 357 | 103 |
| 400 | Equal | 158 | 156 | 314 | 256 | 18 |
| 400 | Purity | 156 | 147 | 303 | 252 | 18 |

With 400 pairs and purity weighting, 4 and 9 took the first two places in either order on 1,853 trials. The initial answer was already correct on 1,567. I could recover at most 252 errors by choosing between those two digits. On the other 34 trials the label was a third digit. Reaching 90% requires a net gain of 261 predictions. With 200 pairs, an equally perfect choice on 4 and 9 would recover 357 predictions and bring the mean to 87.97%. That size needs a net gain of 212 predictions to reach 87%.

I also measured how selectively neurons responded during **calibration**. I divided each neuron's spikes by source digit and averaged those fractions across neurons, giving every cell the same weight. All 600 and 1,200 excitatory cells across the respective groups received assignments.

| Pairs | Mean purity across cells | Cells assigned to 4 | Mean share from 9 in those cells | Cells assigned to 9 | Mean share from 4 in those cells |
|---:|---:|---:|---:|---:|---:|
| 200 | 78.34% | 63 | 25.33% | 58 | 17.51% |
| 400 | 78.56% | 119 | 20.22% | 123 | 18.06% |

Overall selectivity was similar. Among cells assigned to 4, the smaller networks responded more often to 9 as a share of their spikes. I [tested changes to learning](mnist-refine.md) and [changed the readout](spike-information.md#what-the-errors-suggest) in separate experiments.

## Reproduce the analysis

I used the existing [200-pair and 400-pair checkpoints](experiments.md#continue-the-200-pair-networks) with the same backend and library versions as the original runs. Run these commands from the repository root.

```bash
export BRAIN_NATIVE_LIF=1 BRAIN_DEVICE=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m examples.mnist_vote_errors --compact results/lif-200 \
  --reference results/lif-30k --output results/lif-errors
python docs/mnist_errors_preview.py --summary results/lif-errors/summary.json \
  --output results/lif-errors/mnist-errors.png
python -m pytest -q tests/test_mnist_vote_errors.py
```

The script verifies the two plans, six network states, response files, calibration rows and validation rows. Each entry under `populations` in `summary.json` includes the pooled and per-seed confusion matrices. Rows are true digits and columns are predicted digits, with abstentions in the last column. A repeat run checks the saved report for exact agreement.
