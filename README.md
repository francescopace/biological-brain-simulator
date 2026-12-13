# Biological Brain Simulator

I built this open-source Python simulator to study how networks of spiking neurons learn, form connections and grow. You can build a circuit, stimulate it, reward a response and save its state to repeat an experiment.

**When does adding neurons help a small network learn?** On [MNIST](#mnist-benchmarks), I reached **88.60%** on the official test with 400 pairs of neurons and **85.84%** with 200. On [Iris](#learning-from-rewards), I traced which connections helped the network identify **144 of 150** flowers.

[Quickstart](#quickstart) · [Simulator guide](docs/simulator.md) · [Run the experiments](docs/experiments.md) · [Benchmarks](BENCHMARKS.md) · [Latest experiments](docs/mnist-streams.md)

## What is a spiking neural network?

In a **spiking neural network (SNN)**, neurons communicate through brief signals called *spikes*. Each neuron combines incoming signals over time. When its voltage crosses a threshold, it fires a spike. Excitatory neurons make other cells more likely to fire. Inhibitory neurons make them less likely to fire.

Imagine showing the network a handwritten **7** from the MNIST dataset. The bright strokes generate more spikes than the dark background. When a neuron fires, the timing of recent input spikes helps determine which connections strengthen or weaken. This local learning rule is called *spike-timing-dependent plasticity* (STDP).

## MNIST preview

![Ten neurons develop digit-shaped patterns in their input weights over 30,000 training images.](docs/mnist-weights.png)

Follow the **7** down its column. Each row shows the same neuron's input connections after more training. Brighter pixels mark stronger connections. The shape emerges without digit labels. After training, I use labels to identify each neuron's preferred digit and [predict digits from spike counts](docs/experiments.md#inside-the-digit-classifier).

## MNIST benchmarks

### Official test

I trained three networks of each size on 30,000 images without labels. I then used 5,000 of their labels to assign neurons to digits and measure how selectively each neuron responded. I chose the voting rule on 5,000 validation images and confirmed it on another 5,000 before scoring the [10,000 official test images](docs/roadmap.md#6-official-mnist-test).

Each pair contains one excitatory and one inhibitory neuron. [Giving more weight to neurons that respond mostly to one digit](docs/roadmap.md#1-weighting-the-mnist-votes) improved all six networks without further training.

| Fixed network | Mean with equal votes | Mean with weighted votes | Gain |
|---|---:|---:|---:|
| 400 pairs | 88.03% | **88.60%** | +0.57 points |
| 200 pairs | 84.64% | **85.84%** | +1.20 points |

The larger networks fell 1.40 percentage points short of my 90% target. Halving the population cost 2.76 points. Nearly half the extra errors came from confusing **4 and 9**. [See the gains and confidence intervals](docs/mnist-votes.png).

I based these networks on [Diehl and Cook (2015)](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2015.00099/full). They reported **87.0% with 400 pairs** after three passes over 60,000 images and **82.9% with 100 pairs** after 40,000 examples. The [training budgets, calibration and averaging methods differ](docs/experiments.md#reading-the-benchmark-comparisons), so I treat those scores as context.

### Validation across training runs

I then used the same 5,000 calibration labels to let each neuron [contribute evidence for all ten digits](docs/spike-information.md#fresh-validation). This rule beat the weighted vote in all 18 new runs where I varied the [image order and input spikes](docs/mnist-streams.md).

Including the six [original runs with seeds 304–306](docs/mnist-initialization.md), I averaged **89.47% with 400 pairs** and **87.12% with 200** on the same 5,000 validation images. Seven of 12 smaller networks reached 87%. Only one of 12 larger networks reached 90%. [See the comparison](docs/mnist-streams.png).

## When should a network grow?

[Liu (2024)](https://link.springer.com/article/10.1007/s42452-024-06332-z) reported 86% on MNIST with 100 neurons competing directly, without a separate inhibitory layer. Another way to keep a network small is to add neurons as needed. [Lightheart and colleagues (2017)](https://arxiv.org/abs/1708.09072) explored adding a neuron after a single encounter with a spike pattern.

In my [growth experiment](docs/mnist-recruitment-literature.md), the network adds pairs for **recurring patterns that existing neurons represent poorly**. The rule groups at least three similar examples and uses their average spike pattern to help set the new neuron's input weights. To test whether this selection rule helps, I repeated the experiment with randomly sampled examples, adding the same number of pairs at the same times.

![The networks grew from 100 to 133–136 pairs. The first four new neurons in one run developed recognizable digit shapes.](docs/mnist-population.png)

In a [5,000-image pilot](BENCHMARKS.md#starting-with-100-excitatory-neurons), growing from 100 pairs gave **79.10%** mean validation accuracy. Starting at the final sizes gave **79.30%**. With the same growth schedule and [uniformly sampled examples](BENCHMARKS.md#recruitment-controls-at-5000-images), I reached **79.03%**.

I also tested whether the network could [decide when to grow as new digits appeared](docs/roadmap.md#5-growing-as-new-digits-appear). It detected two of three changes. Adaptive growth got 408 of 900 predictions right on new digits, compared with 409 for a preset schedule. I found no clear benefit from adaptive growth in these experiments.

## Learning from rewards

I used the [Izhikevich simulator](docs/simulator.md) for both tasks. Rewards change the strength of connections that recently contributed to a response.

| Task | Result | Reference |
|---|---|---|
| [Iris flower classification](BENCHMARKS.md#compact-iris-classifiers) | **96.00%** with 20 cortical neurons (103 total). Motor spikes classified 144 of 150 flowers correctly across five test folds. | Logistic regression scored **94.67%** (142/150) on the same folds. |
| [Navigation on one 5 × 5 grid](BENCHMARKS.md#grid-navigation) | **91.67%** of routes (66/72) succeeded using spikes alone. The other six required a decision based on voltage. | Across all 24 starts per run, routes averaged **4.58 steps** against a minimum of **4.17**. |

On Iris, I weighted each measurement by how well it separated species in the training data. Petal length and width received the most weight in every fold. I reached **96%** with 20 cortical neurons from the start and by growing from 10 to 20. Adaptive growth averaged **16.8 cortical neurons** and classified one fewer flower correctly (**95.33%**).

### What did the cortex contribute?

Sensory neurons can reach the output directly or through the cortex. When I [switched off the direct path after training](BENCHMARKS.md#which-connections-drove-the-predictions), the motor neurons fell silent. I then [trained each pathway separately](docs/roadmap.md#2-training-each-iris-pathway) with 20 cortical neurons and no sensory calibration.

![Without the direct path, the motor neurons stayed silent on all 150 test trials. A separate classifier read 134 species labels correctly from cortical spikes.](docs/iris-paths-trained.png)

Without the direct path, the motor neurons stayed silent even when I [let the inputs to the cortex learn](docs/roadmap.md#3-learning-the-sensory-inputs-to-the-cortex). A separate classifier identified **134 of 150** flowers from cortical spikes at the selected checkpoints.

I then [calibrated the strength and delay of the cortical connections](docs/iris-recovery.md) using the training labels. With fixed sensory inputs, motor spikes alone classified **111 of 150** flowers correctly. The same weights with a common delay gave 67 correct predictions. The direct path stayed off throughout.

[Reproduce the Iris benchmark](docs/experiments.md#compact-iris-classifiers) · [Test the pathways](docs/experiments.md#iris-training-with-selected-pathways) · [Run grid navigation](docs/experiments.md#iris-and-grid-navigation)

## Quickstart

From the repository root, use Python 3.10 or later in a virtual environment.

```bash
python -m pip install -r requirements.txt
python examples/growth_demo.py
```

The demo starts with 35 neurons and prints how the network changes every 2,000 steps. It runs offline using the [main Izhikevich simulator](docs/simulator.md). The [MNIST experiments above](docs/experiments.md#mnist-with-spike-only-classification) use a separate leaky integrate-and-fire model.

## License and author

[MIT License](LICENSE) · [Francesco Pace](https://www.linkedin.com/in/francescopace/) · [Email](mailto:francesco.pace@gmail.com)
