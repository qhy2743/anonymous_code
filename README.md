# Multi-view Hypergraph Learning for Pairwise Classification

Anonymous core implementation of three binary classification tasks: **AD vs MCI**, **AD vs NC**, and **MCI vs NC**. The release includes the complete code path from time series to scaffold/triangle hypergraphs, followed by multi-view model training.

No participant data, prepared graphs, dataset partitions, partition-generation scripts, trained weights, experimental results, visualization, ablation runners, or hyperparameter-search scripts are included.

中文说明：[README_zh.md](README_zh.md). Input schemas: [docs/INPUT_FORMAT.md](docs/INPUT_FORMAT.md). Source and packaging notes: [docs/RELEASE_NOTES.md](docs/RELEASE_NOTES.md).

## Included pipeline

1. **Julia topology generation:** `SimplicialTS` computes per-time-point frequency/persistence scaffold matrices and violating-triangle weights from ROI time series.
2. **Higher-order hypergraph construction:** Python averages the HDF5 outputs across time, selects scaffold neighborhoods and strong triangles, and saves weighted hyperedges plus sparse incidence matrices as NPZ files.
3. **Additional views:** KNN graphs are constructed from FC row features; clinical attribute graphs are constructed using existing binary train/validation/test folds.
4. **Training:** a typed relational hypergraph encoder, an HGNN+ connectivity encoder, and a clinical attribute encoder produce representations for binary classification. The two imaging embeddings are fused and conditioned by learned scale/shift from the clinical embedding.

The objective is cross-entropy + `alpha` × within-subject node contrastive loss + `beta` × imaging/clinical orthogonality loss. Both imaging views use FC rows as features. The loader also requires time courses for alignment and retains the first 67 time points. Binary training uses attention pooling by default.

## Code layout

```text
.
├── smoke_check.py                   # Synthetic binary forward/backward check
├── requirements.txt
├── julia/
│   ├── README.md
│   ├── batch_launch_all_patients.sh # Original Bash batch-entry style
│   ├── simplicial_multivariate.jl   # Portable single-subject entry
│   └── SimplicialTS/
│       ├── Project.toml
│       ├── Manifest.toml
│       └── src/SimplicialTS.jl      # Original topology computation kernel
├── docs/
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
python smoke_check.py
```

DHG 0.9.5 requires PyTorch 1.x and NumPy below 2. This release pins PyTorch 1.13.1 and NumPy 1.26.4. `h5py` is included for HDF5 conversion. DHG's transitive dependencies may include plotting/optimization packages; no corresponding workflows are bundled here.

For topology generation, install Julia 1.10.2, make `julia` available on `PATH`, and instantiate the bundled environment:

```bash
julia --project=julia/SimplicialTS -e 'using Pkg; Pkg.instantiate()'
```

The original package metadata and dependency lockfile are retained. A compiled sysimage, a Julia binary archive, and source data are not required in the repository. First use can take longer while Julia compiles dependencies. See [julia/README.md](julia/README.md) for single-subject execution and source attribution.

## 2. Supply your inputs

```text
data/                              # User-provided or generated; not distributed
├── fc/{NC,MCI,AD}/                 # <subject_id>.txt, ROI × ROI
├── timecourse/{NC,MCI,AD}/         # <subject_id>.txt, time × ROI
├── clinical.csv                   # Identifier, diagnosis, binary attributes
├── splits/pairwise/<task>/fold_*.json
├── topology/scaffold_1/{NC,MCI,AD}/
└── cache/
    ├── scaffold_1/{NC,MCI,AD}/
    ├── triangles/{NC,MCI,AD}/
    ├── knn/{NC,MCI,AD}/
    └── clinical_pairwise/<task>/fold_*/
```

All modalities must use matching subject identifiers and ROI order. Supply your own disjoint train/validation/test folds for each binary task. The repository reads these partitions but does not generate them. See [input formats](docs/INPUT_FORMAT.md) before running the pipeline.

## 3. Generate scaffold and triangle time series

```bash
for label in NC MCI AD; do
  INPUT_ROOT="data/timecourse/$label" \
  OUTPUT_ROOT="data/topology/scaffold_1/$label" \
  INPUT_FORMAT=txt \
  bash julia/batch_launch_all_patients.sh 6 1 || break
done
```

The Bash script processes one class directory per invocation, matching the original batch workflow. The loop above runs all three classes. The positional arguments are the Julia thread count and scaffold flag (`1`: frequency; `2`: persistence). Set `JULIA_BIN=/path/to/julia` if needed. Input format defaults to `mat`; set `INPUT_FORMAT=txt` for the time-course text files above. MATLAB inputs must contain one ROI × time matrix. Logs and failed-subject lists are written below the output directory.

To generate persistence scaffolds, pass `6 2` and choose a separate output directory. The scaffold flag does not change the violating-triangle weights. The batch script processes all time points; use the single-subject Julia entry for a specific time window.

## 4. Convert higher-order outputs into hypergraphs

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

## 5. Build KNN and clinical graphs

```bash
python src/graphbuild/bulid_hypergraph_knn.py
python src/graphbuild/build_hypergraph_attribute_pairwise.py
```

These files retain their original `if __name__ == "__main__"` entry blocks. Configure KNN paths and `k` in `construct_hyperedges_ADNI_knn()` / its bottom-of-file call; configure the clinical CSV, fold directory, cache directory, and `feature_start_col` in `BuildView3FoldCacheConfig`. Defaults use the `data/` layout above.

`feature_start_col` is the **zero-based column index** of the first binary attribute. For a table starting with `subject_id,diagnosis,attribute_1,...`, use `2`. Keep identifier and diagnosis columns outside the model features. Encode raw clinical measurements into binary indicators before invoking this builder. Attribute-node features and propagation use only each fold's training subjects.

## 6. Train the three binary tasks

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

Validation accuracy selects the checkpoint, with validation macro-F1 breaking ties. Each fold's selected checkpoint is evaluated on its test set. Checkpoints and JSON/JSONL summaries are saved under `outputs/`, excluded by `.gitignore`. No experimental results are distributed.

## Verification

The synthetic model check covers binary forward/backward propagation and a final batch of one subject. Additional release checks exercise higher-order conversion, data loading, all three binary training tasks, evaluation, and checkpoint/summary output using temporary synthetic inputs. See [release notes](docs/RELEASE_NOTES.md) for the Julia validation status. No real-data experiment or GPU training is part of these checks.
