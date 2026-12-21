#!/usr/bin/env bash
# Fix the macOS crash "OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized".
#
# Why: the pip wheels of torch and faiss-cpu each ship their own copy of the OpenMP library
# (libomp.dylib). Loading both in one process (search = torch text encoder + faiss index)
# aborts or segfaults on macOS. KMP_DUPLICATE_LIB_OK=TRUE did not help (segfault).
# Fix: point faiss at torch's libomp, so only one OpenMP runtime is ever loaded.
# Verified: faiss top-10 identical to a numpy brute-force search (D-29).
#
# Linux (Kaggle, Streamlit Cloud) is not affected; the script does nothing there.
# Re-run after reinstalling faiss-cpu or torch:  bash tools/fix_macos_openmp.sh
set -euo pipefail

[ "$(uname)" = "Darwin" ] || { echo "not macOS: nothing to do"; exit 0; }

SP="$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')"
FAISS_OMP="$SP/faiss/.dylibs/libomp.dylib"
TORCH_OMP="$SP/torch/lib/libomp.dylib"

[ -f "$TORCH_OMP" ] || { echo "torch libomp not found at $TORCH_OMP"; exit 1; }
if [ -L "$FAISS_OMP" ]; then
  echo "already fixed: $FAISS_OMP -> $(readlink "$FAISS_OMP")"
  exit 0
fi
mv "$FAISS_OMP" "$FAISS_OMP.faiss-original"
ln -s "$TORCH_OMP" "$FAISS_OMP"
echo "fixed: faiss now uses torch's libomp"
