#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

# Get CIFAR10
if [ -d cifar-10-batches-py ]; then
  echo "cifar-10-batches-py already present, skipping download."
  exit 0
fi
wget http://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
tar -xzvf cifar-10-python.tar.gz
rm cifar-10-python.tar.gz
