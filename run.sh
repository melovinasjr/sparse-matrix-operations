#!/usr/bin/env bash
# run.sh – Launch the Sparse Matrix GUI after building
# Usage:  bash run.sh
set -e

if [ ! -f libSparseMatrixLib.so ] && [ ! -f libSparseMatrixLib.dylib ]; then
    echo "Native library not found. Running build first..."
    bash build.sh
fi

java -Djava.library.path=. SparseMatrixApp
