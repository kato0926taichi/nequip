#!/bin/bash
# Minimal SLURM template for AE training.

set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

cd "${REPO_DIR}/configs"
nequip-train -cn ae/base
