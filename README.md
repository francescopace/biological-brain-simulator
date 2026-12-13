# Biological Brain Simulator

I built this open-source Python simulator to study how networks of spiking neurons learn, form connections and grow. You can build a circuit, stimulate it, reward a response and save its state to repeat an experiment.

**When does adding neurons help a small network learn?** On MNIST, I study when to grow and how to remember familiar digits. On [Iris](#learning-from-rewards), I trace which connections actually change the network's predictions.

[Quickstart](#quickstart) · [Simulator guide](docs/simulator.md) · [Run the experiments](docs/experiments.md) · [Benchmarks](BENCHMARKS.md)

## What is a spiking neural network?

In a **spiking neural network (SNN)**, neurons communicate through brief signals called *spikes*. Each neuron combines incoming signals over time. When its voltage crosses a threshold, it fires a spike. Excitatory neurons make other cells more likely to fire. Inhibitory neurons make them less likely to fire.

Imagine showing the network a handwritten **7** from the MNIST dataset. The bright strokes generate more spikes than the dark background. When a neuron fires, the timing of recent input spikes helps determine which connections strengthen or weaken. This local learning rule is called *spike-timing-dependent plasticity* (STDP).

## MNIST preview

![Ten neurons develop digit-shaped patterns in their input weights over 30,000 training images.](docs/mnist-weights.png)

Follow the **7** down its column. Each row shows the same neuron's input connections after more training. Brighter pixels mark stronger connections. The shape emerges without digit labels. After training, I use labels to identify each neuron's preferred digit and [predict digits from spike counts](docs/experiments.md#inside-the-digit-classifier).

## MNIST benchmarks

Across three runs, I reached [**87.71% mean validation accuracy**](BENCHMARKS.md#extending-training-to-30000-images), short of my 90% target. Each network learned from 30,000 images. I used 5,000 of their labels to assign neurons to digits and 5,000 separate images for validation.

I based my fixed networks on [Diehl and Cook (2015)](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2015.00099/full). Each pair contains one excitatory and one inhibitory neuron. **I reserved the official test set for a final evaluation**, so the scores below come from different evaluation sets.

| Fixed network | Diehl and Cook · official test | My runs · validation |
|---|---|---|
| 100 pairs | 82.9% after 40,000 examples | [76.73% after 5,000](BENCHMARKS.md#starting-with-100-excitatory-neurons) |
| 400 pairs | 87.0% after 3 passes over 60,000 images | [87.71% after 30,000](BENCHMARKS.md#extending-training-to-30000-images) |

I measured the effect of learning in a [matched comparison](BENCHMARKS.md#frozen-evaluation-on-1000-additional-images). After the same 1,000 training images, the 400-pair networks reached **63.97% with power-law STDP** and **40.37% with fixed weights**.

## When should a network grow?

[Liu (2024)](https://link.springer.com/article/10.1007/s42452-024-06332-z) reported 86% on MNIST with 100 neurons competing directly, without a separate inhibitory layer. Another way to keep a network small is to add neurons as needed. [Lightheart and colleagues (2017)](https://arxiv.org/abs/1708.09072) explored adding a neuron after a single encounter with a spike pattern.

In my [growth experiment](docs/mnist-recruitment-literature.md), the network adds pairs for **recurring patterns that existing neurons represent poorly**. The rule groups at least three similar examples and uses their average spike pattern to help set the new neuron's input weights. To test whether this selection rule helps, I repeated the experiment with randomly sampled examples, adding the same number of pairs at the same times.

![The networks grew from 100 to 133–136 pairs. The first four new neurons in one run developed recognizable digit shapes.](docs/mnist-population.png)

In this [separate pilot](BENCHMARKS.md#starting-with-100-excitatory-neurons), three runs shared 5,000 training images, 1,000 calibration labels and 1,000 validation images.

| Question | Mean validation accuracy |
|---|---|
| Can fewer neurons work well? | **81.33%** with 200 fixed pairs and **80.37%** with 400. |
| Did growth improve accuracy? | **79.10%** growing from 100 pairs and **79.30%** starting at the same final sizes. |
| Did the selection rule help? | **79.10%** with guided selection and **79.03%** with uniformly sampled examples. |

The [controls](BENCHMARKS.md#recruitment-controls-at-5000-images) showed no clear advantage for guided selection. My [next MNIST experiment](BENCHMARKS.md#when-should-the-network-grow) will compare adaptive and preset growth schedules as new digits appear. I'll track how well the network remembers familiar digits.

## Learning from rewards

I used the [Izhikevich simulator](docs/simulator.md) for both tasks. Rewards change the strength of connections that recently contributed to a response.

| Task | Result | Reference |
|---|---|---|
| [Iris flower classification](BENCHMARKS.md#compact-iris-classifiers) | **96.00%** with 20 cortical neurons (103 total). Motor spikes classified 144 of 150 flowers correctly across five test folds. | Logistic regression scored **94.67%** (142/150) on the same folds. |
| [Navigation on one 5 × 5 grid](BENCHMARKS.md#grid-navigation) | **91.67%** of routes (66/72) succeeded using spikes alone. The other six required a decision based on voltage. | Across all 24 starts per run, routes averaged **4.58 steps** against a minimum of **4.17**. |

On Iris, I weighted each measurement by how well it separated species in the training data. Petal length and width received the most weight in every fold. I reached **96%** with 20 cortical neurons from the start and by growing from 10 to 20. Adaptive growth averaged **16.8 cortical neurons** and classified one fewer flower correctly (**95.33%**).

### What did the cortex contribute?

Sensory neurons can reach the output directly or through the cortex. I switched off each path in turn after training the adaptive network. On validation, cutting the cortical output changed **one decision**. Cutting the direct path left the output neurons silent every time.

![On 120 validation trials, the calibrated adaptive network made 120 correct predictions with both paths, 119 with the direct path alone and none with the cortical path alone.](docs/iris-pathways.png)

My [next Iris experiment](BENCHMARKS.md#can-the-cortex-learn-without-the-direct-path) asks whether the cortex can learn to distinguish species if the direct path is absent from the start.

[Reproduce the Iris results and figure](docs/experiments.md#compact-iris-classifiers) · [Run grid navigation](docs/experiments.md#iris-and-grid-navigation)

## Quickstart

From the repository root, use Python 3.10 or later in a virtual environment.

```bash
python -m pip install -r requirements.txt
python examples/growth_demo.py
```

The demo starts with 35 neurons and prints how the network changes every 2,000 steps. It runs offline using the [main Izhikevich simulator](docs/simulator.md). The [MNIST experiments above](docs/experiments.md#mnist-with-spike-only-classification) use a separate leaky integrate-and-fire model.

## License and author

[MIT License](LICENSE) · [Francesco Pace](https://www.linkedin.com/in/francescopace/) · [Email](mailto:francesco.pace@gmail.com)
