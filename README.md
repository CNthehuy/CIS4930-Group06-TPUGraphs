# CIS4930/6930 — ML for Computer Systems

## Group 06: ML-Guided TPU Compiler Configuration Selection

### Project Overview

This project investigates whether machine learning can reduce the number of configuration measurements required to identify near-optimal TPU compiler configurations and whether these savings justify the computational overhead.

### Research Question

Can machine learning identify near-optimal TPU compiler
configurations using fewer runtime measurements than random
search, and do these savings justify the ML overhead?

### Methods

- Random Search without replacement
- Ridge Regression
- Gradient Boosting
- Google's EarlyJoinSAGE
- Multilayer Perceptron (MLP)
- MiniSAGE Graph Neural Network

### Repository Contents

- `CIS4930MLCS.ipynb`: Complete experimental notebook.
- `reproduce_results.py`: Main results table reproduction.
- `requirements.txt`: Quick reproduction dependencies.
- `results/`: Archived experimental observations.
- `splits/`: Exact evaluation graph manifests.
- `artifacts/`: Environment details and model information.
- `figures/`: Experimental visualizations.
- `presentation/`: Final project presentation, if included.

## Quick Results Reproduction

After cloning the repository, install the dependencies:

```bash
pip install -r requirements.txt
```

Reproduce the main results table with one command:

```bash
python reproduce_results.py
```

The script verifies that each evaluated method uses the
same 100 held-out kernels and recalculates the mean,
median, standard deviation, minimum, maximum, and
percentage reduction relative to random search.

The generated table is saved to:

`results/main_results.csv`

This command reproduces the table from archived per-kernel
experimental observations. It does not retrain the models
or regenerate their predictions.

## Dataset

We use the TPU Graphs Tile/XLA dataset.

Official repository:
https://github.com/google-research-datasets/tpu_graphs

Dataset download:
https://www.kaggle.com/competitions/predict-ai-model-runtime/data

The available dataset contains 5,709 training graphs,
676 validation graphs, and 844 official test graphs.

Our experiments reserve 100 graphs from the original
validation split for held-out search-efficiency evaluation.

A separate set of 24 common validation graphs is used
for the Top-K ranking comparison.

Exact graph filenames are provided in `splits/`.

## Full Experimental Reproduction

1. Open `CIS4930MLCS.ipynb` in Google Colab.
2. Select a CPU or GPU runtime as available.
3. Download and extract the TPU Graphs Tile/XLA dataset.
4. Mount Google Drive.
5. Place the dataset under:

   `/content/drive/MyDrive/Colab Notebooks/npz/tile/xla`

6. Restore the saved evaluation manifests and model
   artifacts using the notebook's expected paths.
7. Execute the environment setup cells.
8. Use RESTORE mode to reuse the archived EarlyJoinSAGE
   models, or TRAIN mode to repeat their training.
9. Execute the remaining evaluation and analysis cells.

Saved model download instructions are provided in
`artifacts/README.md`.

The original EarlyJoinSAGE training runs used CPU.
MiniSAGE training used GPU. Training durations and
scoring times may differ across runtime environments.

## Evaluation Metrics

- Top-1 and Top-5 runtime error
- Measurements required to reach within 5% of the best
  recorded configuration runtime
- Training and evaluation overhead
- Modeled break-even point
- Search efficiency by configuration search-space size

## Experimental Limitations

Search efficiency is evaluated retrospectively using
recorded TPU runtimes, rather than new TPU measurements.

Random search is the evaluated non-ML baseline.
A compiler-specific heuristic remains future work.

The oracle represents a theoretical lower bound.

Training hardware and computational budgets differ
between models.

Configuration scaling provides sensitivity evidence
rather than a fully controlled architectural ablation.

Break-even estimates assume existing training labels
and specified measurement costs.

Transfer beyond Tile/XLA remains untested.

The proposed XLA integration has not been experimentally
validated in a live compiler deployment.

## References

Google TPU Graphs:
https://github.com/google-research-datasets/tpu_graphs

## Contributors

- Christopher Nguyen
- Edgar Nicolas
- Lallit Gopinath Vidhya
- Quang Le
