#!/bin/bash
# Copy the working tree to the cluster (no rsync there).  usage: bench/cluster/sync.sh [snapshot-name]
# Jobs run from a frozen snapshot directory so that later edits cannot change a queued job.
set -e
HOST=${PRSCS_HOST:?set PRSCS_HOST=user@host}
ROOT=${PRSCS_ROOT:?set PRSCS_ROOT=/path/on/cluster}
SNAP=${1:-src}
cd "$(dirname "$0")/../.."
tar czf - --exclude='*.so' --exclude='__pycache__' --exclude='.git' --exclude='results' . | \
    ssh -o BatchMode=yes "$HOST" "mkdir -p $ROOT/$SNAP && cd $ROOT/$SNAP && tar xzf -"
