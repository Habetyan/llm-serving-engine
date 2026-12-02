#!/usr/bin/env bash
# Downloads FLORES-200 (CC BY-SA 4.0) into data/raw/flores200_dataset.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p raw
curl -L -o raw/flores200_dataset.tar.gz https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz
tar -xzf raw/flores200_dataset.tar.gz -C raw
echo "FLORES-200 in $(pwd)/raw/flores200_dataset"
