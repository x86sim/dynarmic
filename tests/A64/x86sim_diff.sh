#!/bin/bash
# tests/A64/x86sim_diff.sh BIN CASES OUT [run options]: every case of CASES through BIN (dynarmic_x86sim_diff run),
# one line per case in OUT; a case that kills the process is recorded as "N crash" and the run goes on after it.
bin=$1 cases=$2 out=$3; shift 3
: > "$out"
from=0
total=$(( $(stat -c %s "$cases") / $("$bin" size) ))
while [ "$from" -lt "$total" ]; do
	"$bin" run "$cases" --from "$from" "$@" 2>/dev/null | grep -E '^[0-9]+ ([0-9a-f]{16}|timeout)$' >> "$out"
	last=$(tail -1 "$out" | cut -d' ' -f1)
	next=$(( ${last:--1} + 1 ))
	[ "$next" -ge "$total" ] && break
	echo "$next crash" >> "$out"
	from=$(( next + 1 ))
done
