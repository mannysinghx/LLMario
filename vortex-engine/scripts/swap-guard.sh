#!/bin/zsh
# Stage 7 part E: runs "$@" and samples swap every 5 s into $GUARD_LOG; stops the run if swap grows
# by more than 2 GB from where it started. Usage: GUARD_LOG=<log> scripts/swap-guard.sh <command> ...
start=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
echo "start swap ${start}M $(date +%T)" > $GUARD_LOG
"$@" &
pid=$!
peak=$start
while kill -0 $pid 2>/dev/null; do
  now=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
  if (( now > peak )); then peak=$now; fi
  if (( now - start > 2048 )); then
    echo "STOPPED: swap ${now}M at $(date +%T)" >> $GUARD_LOG
    pkill -TERM -P $pid; kill -TERM $pid
    break
  fi
  sleep 5
done
wait $pid; rc=$?
echo "end swap $(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')M peak ${peak}M rc $rc $(date +%T)" >> $GUARD_LOG
exit $rc
