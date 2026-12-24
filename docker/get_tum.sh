#!/usr/bin/env bash
# Download and unpack the four TUM RGB-D fr3 "walking" sequences used in Table I.
# Usage: bash docker/get_tum.sh <data> [xyz rpy halfsphere static]   (default: all four)
set -euo pipefail
dest=${1:?usage: get_tum.sh <data folder>}
shift
[ $# -gt 0 ] || set -- xyz rpy halfsphere static
mkdir -p "$dest"
base=https://cvg.cit.tum.de/rgbd/dataset/freiburg3
for s in "$@"; do
    name=rgbd_dataset_freiburg3_walking_$s
    [ -s "$dest/$name/groundtruth.txt" ] && continue
    curl -fL -C - --retry 10 --retry-delay 5 -o "$dest/$name.tgz" "$base/$name.tgz"
    tar -xzf "$dest/$name.tgz" -C "$dest"
    rm -- "${dest:?}/${name:?}.tgz"
done
