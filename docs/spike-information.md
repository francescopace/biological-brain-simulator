# How much information do the spikes carry?

13 December 2026

**I improved all six MNIST networks by changing how I read the spikes.** On [5,000 new validation images](#fresh-validation), I reached **89.59% with 400 pairs** and **86.98% with 200**. Both means fell just short of my targets of 90% and 87%. Using the timing of the spikes gave no clear additional gain.

I kept the same 30,000 training images and 5,000 calibration labels. I used only the training partition here and left the [previous official MNIST scores](roadmap.md#6-official-mnist-test) unchanged. I used seeds 301, 302 and 303 in this study. I later [repeated the comparison with three new initializations](mnist-initialization.md) and saw a gain on all six new networks.

| Step | Measurement | Progress |
|---|---|---|
| 1 | Which errors can a better vote recover? | [Completed](mnist-errors.md). The true digit received no votes on 651 trials with 200 pairs and 317 with 400 |
| 2 | Do spike times and firing order add information? | I [screened seven timing rules](#screening-on-repeated-validation). The selected two-window rule showed no clear advantage over counts or shuffled events |
| 3 | Can I make neurons specialize? | [Specialization](mnist-refine.md) reduced similarity between cells. Its accuracy gain of 0.19 points was inconclusive |
| 4 | Does extra plasticity help less selective neurons? | [Completed](mnist-refine.md). 85.49% with adaptive STDP and 85.48% with ordinary STDP |
| 5 | Can the cortex drive the Iris motor output? | [Partial recovery](iris-recovery.md). Motor spikes correctly identified 111/150 flowers with supervised calibration |
| 6 | Do the changes hold up on new images? | [Confirmed](#fresh-validation). Letting each neuron contribute to all ten digits gained 2.17 points with 200 pairs and 1.85 with 400 |

## What the errors suggest

With 400 pairs, correcting every mistake where 4 and 9 took the first two places could lift the previous vote from 88.26% to at most 89.94% on repeated validation. The [full breakdown](mnist-errors.md) also shows that the smaller networks made 401 more errors. In 334 more cases, no neuron assigned to the true digit fired. I therefore tested whether each neuron could contribute evidence for several digits.

On Iris, the cortical pathway carried current to the output, but the motor neurons stayed silent. With the direct path disabled, I [calibrated the timing and strength of the cortical connections](iris-recovery.md) using the training flowers. For the network with fixed sensory inputs, motor accuracy rose from 0/150 to 111/150. Holding the calibrated weights constant and using the same delay for every connection gave 67/150. This comparison tests a supervised intervention on previously studied folds.

## Protocol before fresh validation

**What I already know.** I have used the same 5,000 validation images to diagnose errors and compare possible readouts. I explored ordinary counts, square roots and presence alone, using class proportions, squared proportions, smoothed log frequencies, ridge classification and logistic regression. I also explored powers 0.5, 0.75, 1, 1.25 and 1.5 of the counts with smoothing 0.1, 0.5, 2 and 10. I chose ordinary counts and smoothing 0.1 as a common reference for both populations. The separate supervised probe uses logistic regression on square roots of counts. I keep it separate from the rules that tally class frequencies.

**One neuron, several digits.** In the previous purity vote a neuron supported only its preferred digit. Here I count how many calibration spikes each neuron produced for each digit. I add 0.1 to each count, divide by the total for that digit including the added counts and take the natural logarithm. At inference each spike adds its neuron's ten log frequencies to ten scores. The highest score wins. This is a multinomial naive Bayes readout with equal class priors. The labels calibrate the readout after unsupervised STDP. No raw pixels or membrane voltages enter the classifier.

**Timing.** I recorded excitatory spikes at 0.0625 ms resolution. I considered only events from the accepted attempt and retained the original retries. I compared the first event, the first spike of each active cell, event latency, rank in the sequence and a split into early and late events. I gave simultaneous events the same rank. I chose one timing rule for both sizes by average accuracy across all six models on repeated validation. I also permuted cell identities over the same event times within each image, in both calibration and evaluation. This preserves the counts and population timing of that image while changing which cell fired when.

**Confirmation.** I froze all readout choices and the training intervention decision before evaluating a new set of 500 images per digit. I excluded the 37,800 rows of the earlier study, the 5,000 confirmation rows and the 500 calibration and validation rows for the changing stream, including exact pixel duplicates. This exclusion applies to the recent conductance-LIF experiments. Older studies with other simulators have used parts of the training partition.

For each size I compare the log-frequency vote with purity. To credit spike timing I require the selected temporal vote to beat both the count version and its shuffled control. I require a gain on every seed and a positive lower bound on the paired 95% image interval for each required comparison. I report the two accuracy targets separately from these comparisons. Intervals use 5,000 resamples within digits, keeping predictions from the same image together. They condition on these networks and calibration labels. The intervals for the different contrasts are unadjusted.

## What the timing rules measure

The [recorder](../examples/lif_timing.py) uses the existing frozen simulator. After a spike the simulator sets a deadline for the next eligible firing time. I sample that deadline once per refractory period, so each window contains at most one spike per neuron. Subtracting the refractory period gives the time the spike occurred. I compare the recovered counts and attempts against the archive for every image. Small tests also compare individual event times against callbacks in the Python simulator.

| Input to the readout | How I use each neuron's spikes |
|---|---|
| Count | Count every spike in 350 ms |
| Presence | Count each active neuron once |
| First event | Count only the neurons that fired at the earliest tick |
| Latency | Use the first spike of each neuron, weighted by exp(−time / 100 ms) |
| Early or late rank | Use all spikes, weighting by exp(−2r) or exp(2r) for relative rank r from 0 to 1 |
| Early or late time | Use all spikes, weighting by exp(−2t) or exp(2t) for elapsed fraction t of the presentation |
| Two halves | Keep separate counts for the first and last 175 ms |

I normalize rank and time weights to preserve the total spike count of each image. I fit the log frequencies on the same features I use for predictions. Count and presence are controls. The other seven rules compete for one slot on new data. I retain a single shuffled sequence per seed and image for the selected rule. The permutation can violate a cell's refractory period, so I use it only as a statistical control. The intervals do not include variation across other permutations.

**Earlier work.** [Hazan et al.](https://arxiv.org/pdf/1807.09374#page=3) tested confidence weighting and sequences of spikes on MNIST. [Rank-order codes](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.971937/full) and [Bayesian classification of spike trains](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1007558) also have precedents. My question is how much information the timing adds once I allow the same cells to contribute evidence for several digits.

## Screening on repeated validation

I recovered **975,460 spikes** across the 60,000 calibration and validation responses. Counts and retry numbers agreed exactly with the saved responses. I used the same six models and same images for each row below. These are development results.

| Readout | 200 pairs | 400 pairs |
|---|---:|---:|
| Previous purity vote | 85.59% | 88.26% |
| Log frequencies from ordinary counts | **87.51%** | **90.06%** |
| Log frequencies from presence alone | 85.91% | 88.51% |
| First event only | 81.11% | 65.26% |
| First spike of each neuron, weighted by latency | 86.95% | 88.73% |
| Earlier ranks / later ranks | 87.55% / 87.07% | 89.86% / 89.76% |
| Earlier times / later times | 87.65% / 87.21% | 89.91% / 89.76% |
| Two 175 ms windows | 87.49% | 90.10% |
| Separate logistic regression | 88.55% | 90.67% |

Using log frequencies instead of a single preferred digit reduced 4↔9 swaps from 502 to 376 with 200 pairs and from 303 to 267 with 400 pairs. The readout changes both how many classes a cell supports and how I combine the evidence. I cannot isolate the two effects with this comparison.

The two-window rule beat the next temporal candidate, earlier times, by just **five decisions out of 30,000** across both populations. Against ordinary counts, the two-window rule lost three decisions with 200 pairs and gained six with 400. I selected it for confirmation using the same two windows for both populations.

## Training interventions

I continued the three 200-pair models on 1,500 examples they had already seen. Each seed has three branches with matching exposures and retries. The first continues power-law STDP, the second pushes similar cells apart when they fire together, and the third increases plasticity in the least selective quarter of cells. I keep this [training comparison](mnist-refine.md) separate from the changes to the readout. A branch can advance only if it beats both ordinary continuation and the original model under the original purity vote.

The specialization rule reduced average similarity to the nearest neighbor from 0.9123 after standard continuation to 0.8862. Accuracy on repeated validation was 85.67% against 85.48% after standard continuation and 85.59% in the original network. It lost to standard training on seed 303 and did not qualify for fresh validation.

Adaptive plasticity scored 85.49%. Relative to standard continuation, specialization gained 0.19 percentage points (paired 95% interval −0.11 to +0.50) and adaptive plasticity gained 0.01 points (−0.27 to +0.30). Both missed my criteria. I kept the original six networks for confirmation.

## Fresh validation

I locked the six models, calibration recordings, timing rule, training decision and split seed 20261227 before simulating the new images. I checked that all 48,300 rows across the new and excluded sets had distinct IDs and pixel values. Each seed saw the same 5,000 new images, 500 per digit.

![Mean accuracy with intervals over images for four ways of reading the same spikes. The all-digit count rule improves on the preferred digit at both network sizes.](mnist-timing.png)

| Pairs | Readout | Seed 301 | Seed 302 | Seed 303 | Mean | 95% image interval |
|---:|---|---:|---:|---:|---:|---:|
| 200 | Previous purity vote | 85.08% | 83.88% | 85.46% | 84.81% | 83.96–85.61% |
| 200 | **All digits, counts** | 87.60% | 86.28% | 87.06% | **86.98%** | 86.18–87.75% |
| 200 | Two windows | 87.62% | 86.30% | 87.06% | 86.99% | 86.20–87.77% |
| 200 | Two windows, shuffled | 87.52% | 86.22% | 87.12% | 86.95% | — |
| 200 | Separate logistic regression | 87.80% | 87.68% | 88.60% | 88.03% | 87.29–88.75% |
| 400 | Previous purity vote | 88.26% | 87.62% | 87.34% | 87.74% | 86.99–88.47% |
| 400 | **All digits, counts** | 89.82% | 89.16% | 89.80% | **89.59%** | 88.85–90.31% |
| 400 | Two windows | 89.82% | 89.02% | 89.84% | 89.56% | 88.83–90.27% |
| 400 | Two windows, shuffled | 89.96% | 89.08% | 89.84% | 89.63% | — |
| 400 | Separate logistic regression | 90.60% | 89.54% | 89.88% | 90.01% | 89.34–90.66% |

I measured each difference on the same images and seeds. The table gives percentage points with paired 95% intervals. For the shuffled control I measured uncertainty only for the difference from the two-window rule.

| Comparison | 200 pairs | 400 pairs |
|---|---:|---:|
| All digits, counts minus previous purity vote | **+2.17 (+1.77 to +2.57)** | **+1.85 (+1.50 to +2.19)** |
| Two windows minus counts | +0.01 (−0.11 to +0.13) | −0.03 (−0.16 to +0.09) |
| Two windows minus shuffled | +0.04 (−0.10 to +0.18) | −0.07 (−0.20 to +0.07) |
| Separate logistic regression minus counts | +1.05 (+0.62 to +1.48) | +0.41 (−0.02 to +0.83) |

### Where the gain came from

With 200 pairs the count rule corrected 555 previous errors and introduced 229 new ones, a net gain of 326 correct decisions. With 400 pairs it corrected 449 and introduced 171, a net gain of 278. Each total covers 15,000 decisions on 5,000 distinct images. Confusions between 4 and 9 fell from 482 to 353 with 200 pairs and from 307 to 258 with 400.

I expected the new rule to help when no active neuron preferred the right digit. In fact it rescued only **37 of 708** such cases with 200 pairs and **11 of 351** with 400. Most corrections came when the right digit already had some support. The network often had enough information to make the right decision, but the previous vote gave competing digits more weight.

### What I would carry forward

I would use the all-digit count rule as my next baseline. It passed the improvement criterion for both sizes. With 200 pairs I fell three correct decisions short of 87% across the three seeds. With 400 I fell 61 short of 90%. Both target values lie inside the respective intervals. Splitting spikes into two windows gained two decisions with 200 pairs and lost five with 400. I found no reliable benefit from that split.

The separate logistic regression passed both targets on average using the same 5,000 labels. Its 400-pair mean exceeded 90% by **one decision** across the three seeds. Its advantage over the count rule was clearer with 200 pairs. With [new initial weights and delays](mnist-initialization.md#how-much-did-initialization-matter), its 400-pair mean was 89.92%.

I independently reconstructed the features from the event records and checked all 150,000 predictions, using scikit-learn's multinomial naive Bayes implementation for the three log-frequency variants. I also reproduced the saved report from the six recordings. My local `plan.json` has SHA-256 digest `8971ba35b7f4e4cab64302ec848b67cf8aaa6fd0c2d67a89cf5fe855d21059a5`.

[Reproduce the experiments](experiments.md#read-spike-timing-and-calibrate-delays)
