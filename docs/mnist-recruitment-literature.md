# What could be new about growing the MNIST network?

Targeted literature review, 12 December 2026

**My decision.** I put larger runs of the current coverage filter on hold. Prior work establishes spike-triggered growth, data-based weight initialization and learning with small populations. In my [5,000-image controls](../BENCHMARKS.md#recruitment-controls-at-5000-images), selecting poorly represented inputs improved mean accuracy by only 0.07 percentage points over a uniform sample. I later tested [when to grow on a changing stream](roadmap.md#5-growing-as-new-digits-appear).

## What this implementation does

The [training loop](../examples/mnist_growth.py#L37) observes the first presentation of each image, after the learning update and before rest. The [recruitment rule](../examples/lif_recruitment.py#L16) compares the normalized input spike counts with incoming weight vectors of excitatory cells that fired. It retains a nonempty input if none fired or if the best cosine similarity is below 0.60.

At each of four block boundaries, the rule greedily groups retained vectors by cosine similarity to a central example (at least 0.65). A group needs three examples including the center. Each selected group provides a mean input pattern for one new excitatory cell with a paired inhibitory cell. After matching the sums of incoming weights, I mix 35% of the mean pattern with 65% random weights and clip the result. Existing cells keep their state and continue learning.

This is a hybrid method. The [input encoder](../examples/mnist_paper_reference.py#L149) makes expected counts proportional to pixel intensity. The recruitment code uses counts and a firing mask, discarding precise spike times. It stores a block of candidates and builds a dense pairwise similarity matrix outside the spiking circuit. Its memory and computation matter for efficiency claims. The benchmark concerns conductance-LIF v2, separate from the Izhikevich simulator.

## Closest precedents

| Study | Overlap | What differs here |
|---|---|---|
| [Diehl & Cook, 2015, §§2–3](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2015.00099/full) | Conductance LIF, paired inhibition, adaptive thresholds, power-law STDP and class assignment from spikes. They already tested 100 and 400 excitatory cells. | I let the population grow during training. Their 82.9% and 87.0% were official test results after different training budgets. I used validation images from the training partition for my pilot. |
| [Lightheart, Grainger & Lu, 2013](https://doi.org/10.1162/NECO_a_00501) and [2017 preprint, §§2.2–2.3](https://arxiv.org/pdf/1708.09072#page=5) | Spike activity triggers construction. In the later study, existing responses suppress redundant construction and recent presynaptic activity sets the new weights. | The preprint uses a proxy neuron, one-shot binary initialization and later pruning on synthetic temporal patterns. My rule requires several similar inputs before adding a neuron. |
| [Kasabov et al., 2013, deSNN, Table 1](https://doi.org/10.1016/j.neunet.2012.11.014) | Input spike order initializes a candidate output neuron for each example. Similar neurons can be merged. | I group normalized count vectors before allocating any new cells. |
| [Hur, Ibrokhimov & Kang, 2020, N3-CPL](https://doi.org/10.1016/j.neucom.2020.06.012) | Automatic cell proliferation with TS-STDP, evaluated on MNIST. | The accessible abstract and sections establish overlap in the research question. They leave the exact selection and initialization comparison unresolved. |
| [Cachi, Ventura & Cios, 2020, algorithm 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7274752/) | Using training examples to initialize a competitive STDP network on MNIST already improved convergence over random initialization. | They use individual images at startup. In my single-image control, I mix one image with random weights each time the network adds a pair during training. |
| [Allred & Roy, 2020, §2.2.1](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00007/full) | Weak firing signals potential novelty. They relate the response to angular distance between input and weights. | They temporarily increase plasticity and stimulate existing cells. I add cells after grouping inputs. |
| [Gozel & Gerstner, 2021, Fig. 2 and controls](https://doi.org/10.7554/eLife.66463) | Newborn cells learn novel MNIST patterns. The authors also examine random initialization. | Their rate model replaces unresponsive cells and uses cooperative then competitive maturation. In my model, new cells join the existing population. |
| [Warr, Hare & Thomas, 2025, §VI](https://eprints.soton.ac.uk/499752/1/IEEE-NICE2025-Warr.pdf#page=5) | Already covered inputs can be skipped. Repeated activation helps immature units earn a permanent place. | They maintain a pool of immature neurons in class-specific subnetworks. My rule collects unlabeled examples in a buffer before creating a pair. |
| [Mia et al., 2025, §III-B](https://arxiv.org/pdf/2508.04610#page=3) | A weak response from a specialized winner triggers growth and the new neuron inherits informed weights. | They initialize near the winning neuron. I use the mean of several input patterns. |
| [Tang et al., 2026, NG-SNN](https://doi.org/10.1016/j.neunet.2026.108656) | Selective neuron addition for a compact spiking classifier. | The published abstract describes a supervised contribution test and analytical weight computation. My growth rule uses no class labels. |

Outside spiking networks, [Marsland et al., 2002](https://doi.org/10.1016/S0893-6080(02)00078-3) combine a poor match with habituation of the winning unit to decide when to add a node. [MINAS, Faria et al., 2016, algorithms 2–3](https://doi.org/10.1007/s10618-015-0433-y) buffers unknown samples and evaluates clusters for support and cohesion before adding prototypes to a model initially built with labels. [Qi, Brown & Lowe, 2018, §4.2](https://openaccess.thecvf.com/content_cvpr_2018/papers/Qi_Low-Shot_Learning_With_CVPR_2018_paper.pdf#page=5) initialize classifier weights from averaged normalized embeddings of labeled examples.

Small networks are a useful engineering target. [Liu, 2024](https://link.springer.com/article/10.1007/s42452-024-06332-z) reports 86% on MNIST with a 784–100 architecture. [Touda & Okuno, Table IV](https://arxiv.org/pdf/2601.11261#page=5) report a best grid result of 86.30% with 100 excitatory cells after 40,000 training images. The inhibition, assignment and evaluation protocols differ across studies. These figures cannot establish how the methods would rank on my validation split.

## What the pilot establishes

The [matched control](../examples/mnist_growth.py#L77) replays the guided run's birth times, counts, starting thresholds and delays. Replacing random newborn weights with the mixture improved mean validation accuracy from 76.87% to 79.10%, a gain of **2.23 percentage points**. The three gains were 0.3, 1.9 and 4.5 points. The paired 95% image interval of +0.83 to +3.63 points conditions on the three pairs of fitted networks and their calibration set. Retries and subsequent learning can diverge after a birth. This contrast tests the whole initialization procedure under the guided schedule. It cannot attribute the gain to the firing mask, grouping or schedule individually.

The saved `progress.events` in the three guided score files suggested a simpler explanation. Candidate counts below are summed across three runs on the same images.

| Images seen | Candidates out of 3,000 presentations | New pairs across runs |
|---:|---:|---:|
| 1,000 | 2,597 | 75 |
| 2,000 | 276 | 7 |
| 3,000 | 342 | 17 |
| 4,000 | 206 | 4 |

The first window retained **86.6%** of its inputs and produced **75 of 103** births. All three runs hit the first 25-pair cap. Generic prototype initialization could explain much of the gain. The last window added 1, 0 and 3 pairs. Births were disabled for the final block by design, so the final sizes cannot establish convergence to an optimal population.

## Decision before scaling up

**Selection.** The [paired controls](../BENCHMARKS.md#recruitment-controls-at-5000-images) replayed the same births, thresholds, delays and random columns. Grouping a uniform sample of input spike counts reached 79.03% versus 79.10% for guided selection. The guided filter helped in one of three seeds. The 95% image interval for its gain (−1.23 to +1.40 points) includes both a loss and a potentially useful gain. The result missed the decision threshold. A separate comparison against coverage computed over all cells would isolate the firing mask, but the complete filter has yet to justify that work.

**Representation.** Grouping the normalized pixels of the same sampled images reached 79.70%. Spikes drive learning and classification in every condition. These measurements concern which examples and representation to use at birth. They provide no evidence that spike counts improve initialization over pixels on this task.

**Grouping.** The single-image control inspired by Cachi et al. reached 77.90%. Grouping pixels improved all three seeds, averaging +1.80 points (paired 95% image interval +0.47 to +3.10). This exploratory comparison changes both the choice of examples and the averaging. It motivates a simpler baseline for future experiments. It cannot establish a novel spiking mechanism.

**Timing.** The networks trained at the final size from the outset scored 79.30%, compared with 79.10% for guided growth. They also change the age of the cells and the amount of computation. All growing controls inherit the guided schedule, so none isolates whether activity determines a useful time to add neurons.

## Open question for continual learning

Spike-triggered growth and suppression of redundant births have [precedents](#closest-precedents). I ran a [timing experiment](../BENCHMARKS.md#when-should-the-network-grow) to ask a narrower question. At comparable cost, does an activity-dependent schedule help the network learn new digits sooner than a preset schedule while preserving recognition of familiar digits?

A stream with familiar digits and isolated distractors tests whether the rule spends its limited supply of new cells on noise. Holding the initial weights of each new pair constant across schedules separates timing from the choice of examples.

**Follow-up, 13 December 2026.** I detected two of three shifts in the [timing pilot](roadmap.md#results-on-the-changing-stream). Adaptive growth missed my accuracy criteria. I have no evidence here for an advantage over preset growth.

## Search scope

I searched the scholarly literature on the web and on arXiv, including work indexed through 12 December 2026. Search terms combined *spike-timing-dependent construction*, *STDP*, *neurogenesis*, *MNIST*, *growing spiking networks*, *sample-based weight initialization*, *novelty detection*, *unrepresented inputs* and *prototype clustering*. I also followed references from a [neuromorphic continual learning survey](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2023.1149410/full). I found no exact match for the entire procedure and its paired control in the material I reviewed. Incomplete full-text access and differences in terminology limit that finding, so I make no claim of scientific priority.
