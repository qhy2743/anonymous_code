# ReCo-HGNN: Relation-Aware Hypergraph Neural Network with Clinical Conditioning for Alzheimer's Disease Diagnosis

Anonymous core implementation of three binary classification tasks: **AD vs MCI**, **AD vs NC**, and **MCI vs NC**. The release includes the complete code path from time series to scaffold/triangle hypergraphs, followed by model training.

## Framework overview

[![Overview of the ReCo-HGNN framework: multi-view hypergraph construction, relation-aware hypergraph learning, and clinical conditioning and prediction.](docs/figures/framework.png)](docs/figures/framework.pdf)

**Figure 1.** Overview of ReCo-HGNN. (a) Multi-view hypergraph construction from imaging and clinical data. (b) Relation-aware hypergraph learning. (c) Clinical conditioning and prediction. Click the figure to view the [original PDF](docs/figures/framework.pdf).

## Included pipeline

1. **Julia topology generation:** `SimplicialTS` computes per-time-point frequency/persistence scaffold matrices and violating-triangle weights from ROI time series.
2. **Higher-order hypergraph construction:** Python averages the HDF5 outputs across time, selects scaffold neighborhoods and strong triangles, and saves weighted hyperedges plus sparse incidence matrices as NPZ files.
3. **KNN graph construction:** KNN graphs are built from FC row features.
4. **Clinical attribute graph construction:** Clinical attribute graphs are built using the existing binary train/validation/test folds.
5. **Training:** The model is trained with three encoders.

The objective is cross-entropy + alpha × within-subject node contrastive loss + beta × imaging/clinical orthogonality loss.

## Code layout

```text
.
├── requirements.txt
├── julia/
│   ├── README.md
│   ├── batch_launch_all_patients.sh # Original Bash batch-entry style
│   ├── simplicial_multivariate.jl   # Portable single-subject entry
│   └── SimplicialTS/
│       ├── Project.toml
│       ├── Manifest.toml
│       └── src/SimplicialTS.jl      # Original topology computation kernel
└── src/
    ├── graphbuild/
    │   ├── build_higher_order.py    # Scaffold/triangles HDF5 → hypergraph NPZ
    │   ├── bulid_hypergraph_knn.py
    │   ├── build_hypergraph_attribute_pairwise.py
    │   ├── incidence.py
    │   └── node_features.py
    └── utils/
        ├── train_ADNI.py        # Sole task entry; contains all pairwise loops
        ├── train.py                # Shared epoch, metrics, and checkpoint helpers
        ├── models.py
        ├── loss.py
        ├── data.py
        └── cli.py
```

## 1. Install

Python 3.10 is used for the release checks. Run commands from the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

DHG 0.9.5 requires PyTorch 1.x and NumPy below 2. This release pins PyTorch 1.13.1 and NumPy 1.26.4. `h5py` is included for HDF5 conversion. DHG's transitive dependencies may include plotting/optimization packages; no corresponding workflows are bundled here.

For topology generation, install Julia 1.10.2, make `julia` available on `PATH`, and instantiate the bundled environment:

```bash
julia --project=julia/SimplicialTS -e 'using Pkg; Pkg.instantiate()'
```

The original package metadata and dependency lockfile are retained. A compiled sysimage, a Julia binary archive, and source data are not required in the repository. First use can take longer while Julia compiles dependencies. See [julia/README.md](julia/README.md) for single-subject execution and source attribution.

## 2. Supply your inputs
The imaging and clinical data used in this study were obtained from the [Alzheimer&#39;s Disease Neuroimaging Initiative (ADNI)](https://adni.loni.usc.edu/). Please visit the ADNI website to apply for access under its Data Use Agreement. Raw and processed participant-level data are not included in this repository.
All modalities must use matching subject identifiers and ROI order. Supply your own disjoint train/validation/test folds for each binary task.

## 3. Higher-order topological hypergraph construction

First, follow the [Julia generation instructions](julia/README.md#batch-generation) to generate scaffold and violating-triangle time series from the ROI time courses. Save the HDF5 outputs under `data/topology/scaffold_1/{NC,MCI,AD}/` using the frequency scaffold (`-f 1`). The Julia README provides the batch command, single-subject example, and output format.

Then convert these outputs into weighted scaffold and triangle hypergraphs:

```bash
python -m src.graphbuild.build_higher_order \
  --input_root data/topology/scaffold_1 \
  --out_scaffold_root data/cache/scaffold_1 \
  --out_triangles_root data/cache/triangles \
  --scaffold_flag 1 --triangle_flag 2 \
  --mode both --num_v 116 --scaffold_topk 8 --triangle_topk 1000
```

Set `--num_v` to your ROI count. The default construction uses positive scaffold neighbors, at most eight neighbors plus the center ROI, and a minimum hyperedge size of three. Duplicate scaffold hyperedges retain the greater weight. Triangle weights are averaged over time; positive entries are ranked and the strongest 1,000 are retained as three-ROI hyperedges.

The converter emits zero-based edge indices, edge weights, and sparse CSR incidence matrices. `--triangle_flag 2` is a **filename/metadata tag** matching the model loader's default; it does not request a different triangle algorithm. `--scaffold_flag` must describe the Julia input used. These options now have independent names so the default `scaffold_1 + triangles` inputs match the training loader directly.

## 4. Build KNN and clinical graphs

```bash
python src/graphbuild/bulid_hypergraph_knn.py
python src/graphbuild/build_hypergraph_attribute_pairwise.py
```

## 5. Train the three binary tasks

```bash
# Default --task all runs all three tasks.
python -m src.utils.train_ADNI --task all --device cpu

# Or select one binary task.
python -m src.utils.train_ADNI --task AD_vs_MCI --device cpu
python -m src.utils.train_ADNI --task AD_vs_NC --device cpu
python -m src.utils.train_ADNI --task MCI_vs_NC --device cpu
```

The first class in the task name is label 1; the second is label 0. The full pairwise configuration, label mapping, single-task training loop, and task dispatcher are contained in `train_ADNI.py`.

Use `--help` for all options. Override external inputs through `--fc_root`, `--timecourse_root`, `--view2_cache_dir`, `--scaffold1_root`, `--triangles_root`, `--pairwise_splits_root`, and `--view3_fold_cache_dir`. Paths are relative to the current working directory unless absolute. `--csv_path` is configuration metadata during training; changing it does not rebuild clinical caches.

| CLI default | Value |
| --- | --- |
| Epochs / patience | 100 / 10 |
| Batch size | 32 |
| Learning rate / weight decay | 0.001 / 0.0001 |
| Encoder hidden width | 128 |
| Subject / fused embedding width | 64 / 64 |
| Classifier hidden width | 32 |
| Dropout | 0.4 |
| `alpha` / `beta` | 0.15 / 40 |


