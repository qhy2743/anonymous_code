# Scaffold and violating-triangle generation

`SimplicialTS/src/SimplicialTS.jl` is copied from the source model's Julia implementation. Its numerical computation kernel is retained unchanged. `Project.toml` and `Manifest.toml` retain the original package identity, authorship metadata, and dependency versions. This third-party attribution is not the identity of the anonymous model submission.

The kernel includes a Julia adaptation of the sliced-Wasserstein calculation, with the original attribution and links retained in the source. No new license is assigned to this bundled code.

## Setup

Use Julia 1.10.2 from the repository root:

```bash
julia --project=julia/SimplicialTS -e 'using Pkg; Pkg.instantiate()'
```

## Single subject

```bash
julia --project=julia/SimplicialTS julia/simplicial_multivariate.jl \
  data/timecourse/NC/subject_001.txt \
  -s data/topology/scaffold_1/NC/subject_001 \
  -o data/topology/scaffold_1/NC/subject_001_triangles -f 1
```

The example identifier is a placeholder. Input `.txt` files are whitespace-delimited **time × ROI** matrices. `.mat` files must contain one double-precision **ROI × time** matrix, as expected by the retained loader. Use at least three ROIs, finite values, and nonconstant time courses for every ROI.

Output prefixes receive the `.hd5` extension automatically. Numeric HDF5 keys are 1-based time indices. Scaffold datasets are `[R, R]` matrices; triangle datasets contain `binomial(R, 3)` weights in the combination order used by the source kernel. Non-violating triangle entries are zero.

- `-f 1`: frequency scaffold.
- `-f 2`: persistence scaffold.
- `-t FIRST LAST`: inclusive output time range. `LAST=0` means the end; the default processes all time points. Normalization is computed from the complete input.
- `-w`: retained Wasserstein option for auxiliary higher-order indicators.

The entry prints the original auxiliary indicators to standard output. The Bash batch script stores them in local logs; training consumes only the scaffold and triangle files. Time points are processed serially to avoid concurrent writes through shared HDF5 handles. The portable entry also fixes indexing of non-default time windows and does not create dummy `None.hd5` files.

## Batch generation

Run the following command from the repository root to process the NC, MCI, and AD directories:

```bash
for label in NC MCI AD; do
  INPUT_ROOT="data/timecourse/$label" \
  OUTPUT_ROOT="data/topology/scaffold_1/$label" \
  INPUT_FORMAT=txt \
  bash julia/batch_launch_all_patients.sh 6 1 || break
done
```

Configure `INPUT_ROOT`, `OUTPUT_ROOT`, `INPUT_FORMAT` (`mat` by default, or `txt`), and optionally `JULIA_BIN` as environment variables. Each invocation processes one class directory. The two positional arguments set the Julia thread count to six and select the frequency scaffold (`1`), respectively. Subjects are processed sequentially by the Bash script.

After generation, return to [Higher-order topological hypergraph construction](../README.md#3-higher-order-topological-hypergraph-construction) to convert the HDF5 outputs into hypergraphs. Neither the Julia environment nor Python conversion includes participant data or generated outputs.
