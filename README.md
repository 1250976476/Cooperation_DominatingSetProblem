# Cooperation Dominating Set Experiments

This repository contains a compact release of research code for graph neural network based dominating set experiments.

The two primary entry points are:

- Training: `train.py`
- Evaluation: `evaluate.py`

## Repository Layout

```text
train.py              Main training entry point
evaluate.py           Main evaluation entry point
generate_data.py      Normal-scale data generation entry point
models.py             GCN models used by training and evaluation
utils.py              Dataset loading, preprocessing, and heuristic helpers
graph_reduction.py    Graph reduction routines
model.config          Default model configuration
```

## Installation

Create a fresh environment, then install the dependencies listed in `requirements.txt`.

```bash
pip install -r requirements.txt
```

PyTorch Geometric, `torch_sparse`, and `torch_geometric_autoscale` usually need wheels that match your Python, PyTorch, CUDA, and operating-system versions. If installation fails, install the matching PyG wheels first from the official PyTorch Geometric instructions, then rerun the command above.

## Data Layout

The training and evaluation scripts expect preprocessed graph files in this naming format:

```text
data/<scale>/<graph_type>/
  _0_data_v3.pkl
  _0_label.pkl
  _0_regret.pkl
  _0_cograph.pkl
  _0_ne_graph.pkl
```

For normal-scale training, the default path is:

```text
data/normal/<graph_type>/
```

Where `<graph_type>` is one of:

- `gnm`
- `ba`

Large datasets, generated checkpoints, logs, and temporary outputs are intentionally excluded from version control by `.gitignore`.

This repository does not include datasets or trained checkpoints.

## Data Generation

Generate normal-scale data before training:

```bash
python generate_data.py \
  --graph-kind gnm \
  --output-root data/normal \
  --start-idx 0 \
  --num-graphs 20 \
  --num-nodes 1000 \
  --edge-rate 2
```

For `gnm`, `--edge-rate` means `num_edges = num_nodes * edge_rate`.
For `ba`, `--edge-rate` is the Barabasi-Albert attachment parameter.

The label generation step solves exact dominating-set subproblems and can be slow for large graphs.

## Training

```bash
python train.py \
  --type gnm \
  --layer 18 \
  --cuda -1 \
  --data-path data/normal/gnm \
  --config model.config
```

Use `--cuda <id>` to run on a GPU, for example `--cuda 0`.

## Evaluation

```bash
python evaluate.py \
  --scale normal \
  --type gnm \
  --layer 18 \
  --cuda -1 \
  --data-path data/normal/gnm \
  --config model.config
```

## Notes Before Publishing

- Choose and add an open-source license before publishing.
- Add dataset download or generation instructions if the data can be redistributed.
- Add citation information if this repository accompanies a paper.
- Verify dependency versions on a clean machine or container.
- Remove any private checkpoints, logs, datasets, or machine-specific paths before pushing.
