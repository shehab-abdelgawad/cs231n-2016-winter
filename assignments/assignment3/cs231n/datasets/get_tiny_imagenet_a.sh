#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [ -d tiny-imagenet-100-A ]; then
  echo "tiny-imagenet-100-A already present, skipping download."
  exit 0
fi
wget http://cs231n.stanford.edu/tiny-imagenet-100-A.zip
unzip tiny-imagenet-100-A.zip
rm tiny-imagenet-100-A.zip
