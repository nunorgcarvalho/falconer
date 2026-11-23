#!/bin/bash
# run a python command inside the Python 3.12 module environment
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=${THR:-1} OMP_NUM_THREADS=${THR:-1}
exec "$@"
