# KG-STDAD

Public implementation scaffold for the paper:

`Knowledge Graph-enhanced Spatiotemporal Dual-Path Anomaly Detection for 6G Communication Networks`

This repository organizes the method into four maintained modules:

- `Temporal Reconstruction Path`: Transformer-VAE for temporal reconstruction.
- `Spatial Prediction Path`: KG-enhanced Transformer for node-wise structural prediction.
- `Error-Fused Scoring`: GMM over temporal and spatial errors.
- `Explainability`: attention export, anomaly curves, and node-level tracing helpers.

## Repository Layout

```text
TMLCN/
|- data/
|  \- README.md
|- kg_stdad/
|  |- data/
|  |- graph/
|  |- models/
|  \- utils/
|- scripts/
|- .gitignore
|- README.md
\- requirements.txt
```

## Dataset Availability

Raw datasets are not redistributed with this repository.

- `SWaT`: download from the official provider or authorized release channel.
- `SMD`: download from the original benchmark release or official project page.
- `WCD`: not included in this repository. Please use your locally authorized copy if you have access permission.

Due to dataset licensing, usage terms, and redistribution restrictions, users should download the datasets from the corresponding official sources and configure local paths before running experiments.

## Quick Start

### SWaT

```bash
python scripts/run_kg_stdad.py ^
  --dataset swat ^
  --file_path data/swat/SWaT_dataset.xlsx ^
  --train_row_start 4 ^
  --train_row_end 6880 ^
  --test_row_start 6880 ^
  --feature_col_start 1 ^
  --feature_col_end 45 ^
  --label_col -1 ^
  --output_dir work_dirs/swat
```

### SMD

```bash
python scripts/run_kg_stdad.py ^
  --dataset smd ^
  --train_path data/smd/train/machine-1-1.txt ^
  --test_path data/smd/test/machine-1-1.txt ^
  --label_path data/smd/test_label/machine-1-1.txt ^
  --output_dir work_dirs/smd
```

### WCD

```bash
python scripts/run_kg_stdad.py ^
  --dataset wcd ^
  --file_path data/wcd/WCD.csv ^
  --label_col 0 ^
  --feature_col_start 1 ^
  --output_dir work_dirs/wcd
```

## Method Mapping

The implementation follows the paper-level logic:

1. Build or load a structural prior graph over monitored variables.
2. Train a Transformer-VAE on temporal windows and compute reconstruction errors.
3. Train a KG-enhanced spatial Transformer on transposed node-wise tokens and compute prediction errors.
4. Concatenate the two errors and fit a Gaussian Mixture Model on normal training windows.
5. Use negative log-likelihood as anomaly score and export explainability artifacts.

## Paper-Default Hyperparameters

The repository defaults are aligned with the implementation details reported in the paper draft:

- `num_layers = 4`
- `d_model = 128`
- `nhead = 6`
- `latent_dim = 64`
- `seq_len = 100`
- `stride = 20`
- `batch_size = 32`
- `lr = 1e-4`

## Ablation

The public runner supports the three main ablation settings discussed in the paper:

- Remove spatial path:

```bash
python scripts/run_kg_stdad.py ... --disable_spatial
```

- Remove temporal path:

```bash
python scripts/run_kg_stdad.py ... --disable_temporal
```

- Remove KG enhancement while keeping the spatial branch:

```bash
python scripts/run_kg_stdad.py ... --disable_kg
```

## Outputs

Each run writes to `output_dir`, typically including:

- `scores_*.npy`
- `metrics.json`
- `config.json`
- `plots/*.png`
- `artifacts/*.npy`

## Notes

- This public codebase uses relative placeholder paths only.
- The repository does not include raw data, private notebooks, or generated model weights.
- The spatial branch supports externally prepared community labels and edge types, but can also derive a graph prior from correlation when needed.
