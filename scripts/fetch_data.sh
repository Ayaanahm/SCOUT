#!/usr/bin/env bash
# Fetch the SupplyGraph dataset (Wasi et al., 2024; LGPL-2.1) at a pinned commit.
set -euo pipefail
DEST="${1:-data/supplygraph}"
COMMIT=0e6d010e256ee08e34ab6bef5a111ef1c758b32d
if [ -d "$DEST/.git" ]; then echo "already at $DEST"; exit 0; fi
git clone -q https://github.com/CIOL-SUST/SupplyGraph.git "$DEST"
git -C "$DEST" checkout -q "$COMMIT"
echo "SupplyGraph @ $COMMIT -> $DEST"
