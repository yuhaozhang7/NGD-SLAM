#!/usr/bin/env bash
# Run NGD-SLAM on the TUM fr3 walking sequences and compare with Table I of the paper (options: see the Dockerfile).
set -uo pipefail
root=/opt/ngd
data=${DATA_DIR:-/data}
runs=${RUNS:-1}
seqs=${SEQS:-xyz rpy half static}
max_frames=${MAX_FRAMES:-0}
out=${OUT_DIR:-$(mktemp -d)}
mkdir -p "$out"
echo "[demo] runs=$runs seqs=$seqs max_frames=$max_frames out=$out"

for run in $(seq 1 "$runs"); do
    for s in $seqs; do
        folder=$s
        [ "$s" = half ] && folder=halfsphere
        seq_dir=$data/rgbd_dataset_freiburg3_walking_$folder
        if [ ! -s "$seq_dir/groundtruth.txt" ]; then
            echo "[demo] missing $seq_dir (see docker/get_tum.sh)"
            echo "[demo] RESULT: FAIL"
            exit 1
        fi
        work=$out/${s}_$run
        mkdir -p "$work"
        # The library opens ./Thirdparty/YOLO/... relative to the working directory.
        ln -sfn "$root/Thirdparty" "$work/Thirdparty"
        assoc=$work/associations.txt
        cp "$root/Examples/RGB-D/associations/fr3_walk_$s.txt" "$assoc"
        if [ "$max_frames" -gt 0 ]; then
            head -n "$max_frames" "$root/Examples/RGB-D/associations/fr3_walk_$s.txt" > "$assoc"
        fi
        read -r load _ < /proc/loadavg
        (cd "$work" && timeout 300 "$root/Examples/RGB-D/rgbd_tum" "$root/Vocabulary/ORBvoc.txt" \
            "$root/Examples/RGB-D/TUM3.yaml" "$seq_dir" "$assoc" > run.log 2>&1)
        code=$?
        echo "$code $load" > "$work/status.txt"
        python3 "$root/docker/evaluate.py" one "$s" "$work" "$seq_dir/groundtruth.txt"
    done
done
# shellcheck disable=SC2086
python3 "$root/docker/evaluate.py" summary "$out" "$runs" $seqs
