#!/usr/bin/env bash
# Long-running delivery loop for GitHub Actions.
#
# GitHub's cron trigger is best effort: runs are often delayed by hours or skipped. So one job
# runs `tick` itself at every :07, :22, :37 and :52 (UTC minutes) for LOOP_MINUTES, then
# starts the next run of this workflow (workflow_dispatch) so the chain continues.
#
# Safety:
# - The loop never ends early, even when a tick fails, so a broken setup cannot turn into a
#   fast chain of failing runs: at most one failing tick per 15 minutes.
# - The next run is started only after a full loop. If the job is cancelled, times out, or
#   setup fails, nothing is dispatched (cancel a run to stop the chain; the backup cron in the
#   workflow restarts it later unless the workflow is disabled).
# - The workflow's concurrency group keeps at most one loop running at a time.
set -uo pipefail

loop_seconds=${LOOP_SECONDS:-$(( ${LOOP_MINUTES:-320} * 60 ))}
slot_offset=${SLOT_OFFSET_SECONDS:-420}   # first slot at minute :07
slot_period=${SLOT_PERIOD_SECONDS:-900}   # then every 15 minutes
tick_cmd=${TICK_CMD:-"uv run --frozen --extra tts vocab-agent tick --checkpoint \"bash .github/scripts/persist-state.sh 'chore: claim vocabulary item'\""}
persist_cmd=${PERSIST_CMD:-"bash .github/scripts/persist-state.sh 'chore: update vocabulary state'"}
dispatch_cmd=${DISPATCH_CMD:-"gh workflow run deliver.yml --ref \"\${GITHUB_REF_NAME:-main}\""}
branch=${GITHUB_REF_NAME:-main}
# Before every tick, make the working copy identical to the remote branch: the remote database
# is the only truth (the write-ahead claim is always pushed before a send, so dropping local
# leftovers can never cause a duplicate), and code updates take effect at the next tick.
sync_cmd=${SYNC_CMD:-"git fetch --quiet origin \"$branch\" && git reset --quiet --hard \"origin/$branch\" && rm -f data/*.db-wal data/*.db-shm"}

deadline=$(( $(date +%s) + loop_seconds ))
errors=0
ticks=0

run_tick() {
  ticks=$((ticks + 1))
  echo "::group::tick $(date -u +%H:%M:%S) UTC"
  if ! bash -c "$sync_cmd"; then
    echo "::warning::Could not sync with origin/$branch; the tick will not be able to send"
  fi
  bash -c "$tick_cmd"
  local rc=$?
  if ! bash -c "$persist_cmd"; then
    echo "::warning::Could not persist vocabulary state"
    [ "$rc" -eq 0 ] && rc=1
  fi
  echo "::endgroup::"
  if [ "$rc" -ne 0 ]; then
    errors=$((errors + 1))
    echo "::warning::tick exited with code $rc"
  fi
}

run_tick  # right away, in case this run started late
while :; do
  now=$(date +%s)
  next=$(( ((now - slot_offset) / slot_period + 1) * slot_period + slot_offset ))
  if [ "$next" -ge "$deadline" ]; then
    break
  fi
  sleep $((next - now))
  run_tick
done

echo "Loop finished: $ticks ticks, $errors with errors. Starting the next run."
if ! bash -c "$dispatch_cmd"; then
  echo "::error::Could not start the next run; the backup schedule will restart the chain."
  exit 1
fi
if [ "$errors" -gt 0 ]; then
  echo "::error::$errors tick(s) failed in this run; see the warnings above."
  exit 1
fi
