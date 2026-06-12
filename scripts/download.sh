#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: TODO GB
# Estimated disk usage after extraction: TODO GB
#
# This portable script writes only to workspace-local paths such as
# data/downloads/ and checkpoints/.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads checkpoints

# TODO: implement downloads
# Examples:
#   wget -nc https://example.com/dataset.tar.gz -P data/downloads/
#   python -c "from huggingface_hub import snapshot_download; snapshot_download('model/name', local_dir='checkpoints/model-name')"
