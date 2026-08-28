#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [ -f pretrained_model.h5 ]; then
  echo "pretrained_model.h5 already present, skipping download."
  exit 0
fi
wget http://cs231n.stanford.edu/pretrained_model.h5
