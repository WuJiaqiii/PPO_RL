source_run=runs/course19_65/seed_71
out=runs/course19_wide_20261207
mkdir -p "$out"

for mode in trim fork panel; do
  CUDA_VISIBLE_DEVICES=0 python -u scripts/run_course19_diagnostics.py "$mode" \
    --device cuda --run-dir "$source_run" --out "$out/$mode" \
    > "$out/$mode.log" 2>&1 || break
done