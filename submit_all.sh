#!/usr/bin/env bash
# Submit one LSF job per Local+Merge config that has no result yet.
# Usage: bash submit_all.sh            all configs in configs/fl2+* and fl3+*
#        bash submit_all.sh NAME...    only these config names (without .json)
cd "$(dirname "$0")" || exit 1

if [ $# -gt 0 ]; then
    names=("$@")
else
    names=()
    for f in configs/fl[23]+*.json; do
        names+=("$(basename "$f" .json)")
    done
fi

mkdir -p log
submitted=0
for CONFIG in "${names[@]}"; do
    if [ -f "data/localmerge/results/$CONFIG.json" ]; then
        echo "done already: $CONFIG"
        continue
    fi
    rm -f "log/$CONFIG.log"
    bsub -gpu num=1:mode=exclusive_process:gmodel=NVIDIAH10080GBHBM3 \
        -R "rusage[cpu=1,mem=64GB,ngpus=1]" \
        -J "$CONFIG" -o "log/$CONFIG.log" -e "log/$CONFIG.log" \
        bash sage.sh "$CONFIG.json" && submitted=$((submitted + 1))
done
echo "submitted: $submitted"
