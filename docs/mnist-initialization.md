# Does the MNIST readout gain survive a change of initialization?

13 December 2026

**The all-digit count rule improved all six new networks.** I gained 2.01 percentage points with 200 pairs and 1.65 points with 400. The new means were **86.91%** and **89.11%** respectively. The gains held up, although the larger networks scored below the original 89.59%.

I trained six networks from scratch to check whether the [previous improvement](spike-information.md#fresh-validation) depended on the initial weights and delays. I kept the training images, input order, calibration labels and validation images fixed within each comparison. The [official MNIST test](roadmap.md#6-official-mnist-test) stayed outside this study.

I later used these six networks as the reference for a [comparison of image order and training spikes](mnist-streams.md).

![The all-digit count rule beats the preferred-digit vote for every original and new initialization. Three of six 200-pair networks reach 87% and none of the six 400-pair networks reach 90%.](mnist-initialization.png)

## Results on the three new initializations

| Pairs | Readout | Seed 304 | Seed 305 | Seed 306 | Mean | 95% image interval |
|---:|---|---:|---:|---:|---:|---:|
| 200 | Previous purity vote | 85.76% | 84.90% | 84.06% | 84.91% | 84.09–85.73% |
| 200 | **All digits, counts** | 87.84% | 86.62% | 86.28% | **86.91%** | 86.12–87.67% |
| 200 | Two windows | 87.80% | 86.62% | 86.18% | 86.87% | 86.07–87.63% |
| 200 | Two windows, shuffled | 87.74% | 86.70% | 86.06% | 86.83% | — |
| 200 | Separate logistic regression | 88.76% | 87.30% | 87.36% | 87.81% | 87.07–88.53% |
| 400 | Previous purity vote | 87.96% | 86.44% | 88.00% | 87.47% | 86.69–88.21% |
| 400 | **All digits, counts** | 89.12% | 88.90% | 89.32% | **89.11%** | 88.36–89.84% |
| 400 | Two windows | 89.36% | 88.64% | 89.12% | 89.04% | 88.28–89.77% |
| 400 | Two windows, shuffled | 89.16% | 88.56% | 89.18% | 88.97% | — |
| 400 | Separate logistic regression | 90.52% | 89.54% | 89.70% | 89.92% | 89.25–90.59% |

I calculated changes from the paired predictions before rounding. Each entry below gives the mean difference in percentage points with its 95% interval over images.

| Comparison | 200 pairs | 400 pairs |
|---|---:|---:|
| All digits, counts minus previous purity vote | **+2.01 (+1.63 to +2.39)** | **+1.65 (+1.29 to +2.01)** |
| Two windows minus counts | −0.05 (−0.16 to +0.07) | −0.07 (−0.21 to +0.05) |
| Two windows minus shuffled | +0.03 (−0.13 to +0.19) | +0.07 (−0.07 to +0.22) |
| Separate logistic regression minus counts | +0.89 (+0.46 to +1.35) | +0.81 (+0.35 to +1.27) |

The count rule gained **301 correct decisions** with 200 pairs and **247** with 400, each across 15,000 predictions on 5,000 distinct images. Confusions between 4 and 9 fell from 479 to 387 and from 338 to 284 respectively. Splitting each response into two windows again gave no clear benefit.

## How much did initialization matter?

With the same all-digit count rule, changing the initialization shifted mean accuracy by **−0.07 points** with 200 pairs (paired 95% interval −0.52 to +0.36) and **−0.48 points** with 400 pairs (−0.89 to −0.09). All three new 400-pair networks scored lower than their matched originals. With 200 pairs the mean barely changed, even though 1,383 of 15,000 predictions changed digit.

Across the original and new runs I saw the following results on the same validation images. These are descriptive averages across six networks of each size. Each pair of initializations shares one input stream.

| Pairs | Target | Purity mean | All-digit mean | Networks reaching target | Logistic mean | Networks reaching target with logistic regression |
|---|---:|---:|---:|---:|---:|---:|
| 200 | 87% | 84.86% | **86.95%** | 3/6 | 87.92% | 6/6 |
| 400 | 90% | 87.60% | **89.35%** | 0/6 | 89.96% | 2/6 |

I would keep the all-digit count rule as the baseline for the next experiment. The separate supervised classifier cleared 87% on all six small networks. Its 400-pair average slipped from 90.01% to 89.92% on the new runs, so I would not claim a consistent 90% result.

## What I changed

| Original initialization | New initialization | Seed for image order and training spikes | Seed for calibration and validation spikes |
|---:|---:|---:|---:|
| 301 | 304 | 301 | 100301 |
| 302 | 305 | 302 | 100302 |
| 303 | 306 | 303 | 100303 |

Each initialization produces a bank of 400 excitatory and 400 inhibitory neurons. The 200-pair network starts from the first 200 columns of the same normalized input weights and delays. Each network then learns independently with power-law STDP at a rate of 0.001. I froze each one after 30,000 distinct images.

I matched the order of the original five training blocks, ending at 1,000, 5,000, 10,000, 20,000 and 30,000 images. I keyed the random input spikes by training position and attempt. I preserved the original retry protocol. The 400-pair networks used the [pilot's saved attempt counts](../BENCHMARKS.md#power-law-stdp-on-conductance-lif-v2) for the first 1,000 images. After that each network determined its own retries, as the 200-pair networks did throughout. Changing the initialization can therefore change the number of attempts.

I checked the full order against the original data for all three streams. As a control I reran the first 1,000 images with initialization 301. The complete simulator state matched the archived checkpoint exactly at both sizes, after 1,096 attempts with 200 pairs and 1,013 with 400.

Training the new models took 93,474 attempts with 200 pairs and 90,814 with 400. I recorded 974,760 excitatory spikes in the accepted calibration and validation responses. I verified the saved report and independently reconstructed all 150,000 predictions from the spike records, including the shuffled control. I also checked the paired intervals for the four comparisons above.

## Decision rule

I used the same 5,000 labels from the training history to calibrate every readout. The primary comparison is the difference between [multinomial naive Bayes on spike counts](spike-information.md#protocol-before-fresh-validation) and the previous purity vote **on each new network**. I used the original smoothing of 0.1 and equal class priors. I kept the two 175 ms windows, their shuffled control and logistic regression on square roots of counts as secondary comparisons. I made no new selection among methods.

For each size I required a positive gain on all three new networks and a positive lower bound on the paired 95% interval. I evaluated the 87% and 90% accuracy targets separately. My local plan has SHA-256 digest `681fd09e8d0e8b9fff446e23d4b3bfd100c2c7445993d2cf7079c34bd18441c6`.

I reused the same 5,000 validation images, 500 per digit. Each of the 5,000 bootstrap samples resamples images within digits, keeping predictions on an image together. The intervals describe uncertainty over images for these particular networks. The three matched pairs of initializations per size give limited evidence about the range of results I might see with other seeds. A separate set of images would be needed to test generalization to new examples again.

## Reproduction

I used the same native CPU environment as the [timing study](experiments.md#read-spike-timing-and-calibrate-delays). The plan reads its original report and validation cohort, the [200-pair training data](experiments.md#continue-the-200-pair-networks), the [first learning curve](../BENCHMARKS.md#learning-curve-through-5000-images) and the archived 400-pair retry schedule.

```bash
export BRAIN_NATIVE_LIF=1 BRAIN_DEVICE=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m examples.mnist_reinitialize plan --compact results/lif-200 \
  --first results/lif-curve --normalized results/lif-power-normalized \
  --timing results/lif-timing --output results/lif-init
python -m examples.mnist_reinitialize train --output results/lif-init --workers 6
python -m examples.mnist_reinitialize_score --output results/lif-init --timing results/lif-timing
python -m examples.mnist_reinitialize_score --output results/lif-init --timing results/lif-timing --verify
python docs/mnist_initialization_preview.py --summary results/lif-init/summary.json \
  --output results/lif-init/mnist-initialization.png
```

Training saves a complete checkpoint every 1,000 images. Add `--resume` to the training command after an interruption. If one size finishes first, the optional scoring flag `--record-width 200` or `--record-width 400` saves those spikes without computing accuracy. The full scoring command reuses these records. In `summary.json`, `models` contains the predictions and paired comparisons for the new networks, `runs` records the training and inference counts and `comparison` gives the change from each matched original. Verification checks the saved states and spike records and recomputes the report.
