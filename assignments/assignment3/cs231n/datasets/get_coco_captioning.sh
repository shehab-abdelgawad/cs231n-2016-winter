#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [ -d coco_captioning ]; then
  echo "coco_captioning already present, skipping download."
  exit 0
fi
wget "http://cs231n.stanford.edu/coco_captioning.zip"
unzip coco_captioning.zip
rm coco_captioning.zip
