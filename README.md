# Semi-Supervised Learning with Sparse Autoencoders

This PyTorch project trains a sparse autoencoder on the unlabeled portion of
MNIST, transfers its encoder weights to a classifier, and compares fine-tuning
that classifier with a randomly initialized MLP using a small labeled subset.
The project does not include pre-generated figures or claim benchmark results;
training outputs are generated locally.

## Model and objective

The autoencoder maps each flattened MNIST image \(x \in [0,1]^{784}\) to a
sigmoid hidden representation \(h\), then reconstructs it as \(\hat{x}\).
For a minibatch of size \(B\), the implemented objective is

$$
J = \operatorname{MSE}(x,\hat{x}) + \beta
\sum_{j=1}^{D} \operatorname{KL}(\rho \,\|\, \hat{\rho}_j),
\qquad
\hat{\rho}_j = \frac{1}{B}\sum_{i=1}^{B} h_{ij}.
$$

Here, \(\rho\) is the target hidden-unit activation and \(\beta\) weights the
sparsity penalty. The KL divergence is summed across hidden units; the
reconstruction term is mean squared error. The classifier uses the pretrained
encoder followed by a linear layer, and fine-tunes both by default.

## Setup

Use Python 3.10 or later, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

MNIST is downloaded automatically to `data/` on the first run. Training uses
CUDA when available and otherwise runs on CPU.

## Run

Train autoencoders at selected sparsity targets and save their weights and
visualizations under `outputs/`:

```bash
python train_autoencoder.py --sparsities 0.01 0.1 0.5 0.8
```

Train the semi-supervised classifier comparison (100 labeled examples per
digit by default):

```bash
python train_semi_supervised.py
```

The comparison command loads `outputs/sae_rho_0.1.pt` if it exists; otherwise,
it trains that autoencoder first. Use `--help` on either script to see available
options. The dataset loader selects a deterministic, class-balanced labeled
subset using seed 42, and assigns the remaining training examples to the
unlabeled split. The test set is used to report accuracy during training.

To explore the same workflow interactively, open
[`notebooks/sparse_autoencoder_mnist.ipynb`](notebooks/sparse_autoencoder_mnist.ipynb)
from the project root.

## Project layout

| Path | Purpose |
| --- | --- |
| `src/data.py` | Downloads MNIST and creates labeled, unlabeled, and test loaders. |
| `src/model.py` | Defines the sparse autoencoder and classifier models. |
| `src/visualize.py` | Saves weight, reconstruction, and comparison plots. |
| `train_autoencoder.py` | Trains the autoencoder and saves checkpoints and plots. |
| `train_semi_supervised.py` | Compares pretrained-encoder fine-tuning with a random baseline. |
| `notebooks/sparse_autoencoder_mnist.ipynb` | Interactive version of the training workflow. |

Generated datasets, checkpoints, plots, Python caches, and notebook checkpoints
are excluded from version control.
