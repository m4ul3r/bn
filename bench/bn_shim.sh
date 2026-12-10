#!/bin/bash
# Wraps the real bn for one benchmark run: logs every call, enforces the call
# budget, and (for ablations) refuses the command groups named in BENCH_BLOCK.
D="$(cd "$(dirname "$0")/.." && pwd)"
export BN_CACHE_DIR="$D/cache"
n=0
[ -f "$D/calls.log" ] && n=$(wc -l < "$D/calls.log")
cmd=""; skip=0
for a in "$@"; do
  if [ "$skip" = 1 ]; then skip=0; continue; fi
  case "$a" in
    -i|-t|--instance|--target|--format) skip=1 ;;
    -*) ;;
    *) cmd="$a"; break ;;
  esac
done
printf '%s\t%s\t%s\n' "$(date +%s)" "$cmd" "${*//$'\n'/ }" >> "$D/calls.log"
if [ "$n" -ge "$(cat "$D/budget")" ]; then
  echo "bn: call budget exhausted for this task; write your report now with what you have." >&2
  exit 2
fi
if [ -n "$cmd" ]; then
  case " $(cat "$D/block") " in
    *" $cmd "*) echo "bn: '$cmd' is not available in this build." >&2; exit 2 ;;
  esac
fi
exec "$(cat "$D/real_bn")" "$@"
