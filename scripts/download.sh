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
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: 0 GB
#
# This portable script writes only to workspace-local paths such as
# data/downloads/ and checkpoints/.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads checkpoints

# This scaled reproduction uses deterministic procedural data in data/tiny_lm.py
# and does not require external datasets or model weights.
