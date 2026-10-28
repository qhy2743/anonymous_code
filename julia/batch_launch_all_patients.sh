#!/usr/bin/env bash

set -u

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
juliapath="${JULIA_BIN:-julia}"
# Configure one class per run, as in the original batch script.
input_root="${INPUT_ROOT:-data/timecourse/NC}"
output_root="${OUTPUT_ROOT:-data/topology/scaffold_1/NC}"
input_format="${INPUT_FORMAT:-mat}"
nthreads="${1:-6}"
scaffold_flag="${2:-1}" # 1 -> frequency, 2 -> persistence

if ! command -v "$juliapath" >/dev/null 2>&1; then
  echo "ERROR: Julia executable not found: $juliapath"
  exit 1
fi
if [[ "$input_format" != "mat" && "$input_format" != "txt" ]]; then
  echo "ERROR: INPUT_FORMAT must be mat or txt"
  exit 1
fi

if [ ! -d "$input_root" ]; then
  echo "ERROR: input directory not found: $input_root"
  exit 1
fi

mkdir -p "$output_root"

log_dir="$output_root/logs"
failed_list="$output_root/failed_patients.txt"
mkdir -p "$log_dir"
: > "$failed_list"

tmp_ids_file=$(mktemp)
tmp_mat_list_file=$(mktemp)
trap 'rm -f "$tmp_ids_file" "$tmp_mat_list_file"' EXIT

find "$input_root" -type f -name "*.$input_format" | sort > "$tmp_mat_list_file"

if [ ! -s "$tmp_mat_list_file" ]; then
  echo "No .$input_format files found under $input_root"
  exit 1
fi

while IFS= read -r mat_file; do
  patient_id=$(basename "$mat_file" ".$input_format")
  echo "$patient_id" >> "$tmp_ids_file"
done < "$tmp_mat_list_file"

duplicate_ids=$(sort "$tmp_ids_file" | uniq -d || true)
if [ -n "$duplicate_ids" ]; then
  echo "ERROR: duplicated patient IDs detected (same basename in different folders):"
  echo "$duplicate_ids"
  echo "Please ensure unique IDs before running batch output naming by ID."
  exit 1
fi

echo "Batch run started."
echo "Input root:  $input_root"
echo "Output root: $output_root"
echo "Threads:     $nthreads"
echo "Scaffold:    flag=$scaffold_flag"

success_count=0
fail_count=0

while IFS= read -r mat_file; do
  patient_id=$(basename "$mat_file" ".$input_format")
  output_file_scaffold="$output_root/$patient_id"
  output_file_triangles="$output_root/${patient_id}_triangles"
  log_file="$log_dir/${patient_id}.log"

  echo "Processing patient: $patient_id"
  echo "  input: $mat_file"
  echo "  output scaffold:  ${output_file_scaffold}.hd5"
  echo "  output triangles: ${output_file_triangles}.hd5"
  echo "  log: $log_file"

  if time "$juliapath" --startup-file=no --project="$script_dir/SimplicialTS" --threads "$nthreads" "$script_dir/simplicial_multivariate.jl" \
    "$mat_file" \
    -s "$output_file_scaffold" \
    -f "$scaffold_flag" \
    -o "$output_file_triangles" > "$log_file" 2>&1
  then
    echo "  status: SUCCESS"
    success_count=$((success_count + 1))
  else
    echo "  status: FAILED"
    echo "$patient_id" >> "$failed_list"
    fail_count=$((fail_count + 1))
  fi
done < "$tmp_mat_list_file"

echo "Batch run finished."
echo "Success: $success_count"
echo "Failed:  $fail_count"

if [ -s "$failed_list" ]; then
  echo "Failed patient IDs saved to: $failed_list"
fi

if [ "$fail_count" -gt 0 ]; then
  exit 1
fi
