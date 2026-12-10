#!/usr/bin/env bash
# Run the full CivilComments SAE in a persistent terminal session.
set -u

project=/data/add_disk0/josewu/SaeInterpret
results="$project/results/qwen3_civilcomments"
python=/home/josewu/sae_interpret/.venv/bin/python
export HF_HOME=/data/add_disk0/josewu/.cache/sae-qwen17-hf
export PYTHONUNBUFFERED=1

cd "$project" || exit 1
mkdir -p "$results" "$HF_HOME"
count_args=()
if [[ -f "$results/sae/civilcomments_manifest.json" ]]; then
  count_args+=(--reuse-count-from-manifest)
fi
rm -f "$results/train-1.7b-exit-code.txt"
printf '%s Starting Qwen3-1.7B full-data SAE run\n' "$(date -Is)" >> "$results/train-1.7b-full.log"
"$python" -m qwen3_civilcomments.train \
  --csv "$project/civil_comments_data/train.csv" \
  --output "$results/sae" \
  --model Qwen/Qwen3-1.7B --prompt-version v2 \
  --training-tokens all --context-size 512 --expansion-factor 8 \
  --l1-coefficient 10 --device auto --min-free-mib 12000 \
  --checkpoints 2 "${count_args[@]}" >> "$results/train-1.7b-full.log" 2>&1 &
trainer_pid=$!
printf '%s\n' "$trainer_pid" > "$results/train-full.pid"
printf '%s\n' "$trainer_pid" > "$results/train-1.7b-full.pid"
wait "$trainer_pid"
exit_code=$?
printf '%s\n' "$exit_code" > "$results/train-1.7b-exit-code.txt"
printf '%s Trainer exited with code %s\n' "$(date -Is)" "$exit_code" >> "$results/train-1.7b-full.log"
exit "$exit_code"
