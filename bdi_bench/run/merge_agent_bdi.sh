#!/bin/bash
# Backward-compatible wrapper for Agent BDI merge.

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$PROJECT_ROOT"

bash bdi_bench/run/merge_results.sh agent_bdi
