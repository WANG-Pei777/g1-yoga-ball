#!/bin/bash
# Fetch the Unitree G1 model from google-deepmind/mujoco_menagerie (Apache-2.0),
# pinned to a fixed commit. Only needed for the "menagerie_model" condition.
set -euo pipefail
COMMIT=0b8773ab17a2472e819ac366cd9f73d4df352435
DEST="$(cd "$(dirname "$0")/.." && pwd)/third_party/mujoco_menagerie"
if [ -f "${DEST}/unitree_g1/g1.xml" ]; then echo "already present: ${DEST}"; exit 0; fi
if [ -e "${DEST}" ]; then echo "incomplete checkout at ${DEST}: remove it and re-run" >&2; exit 1; fi
git clone --quiet --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie "${DEST}"
git -C "${DEST}" sparse-checkout set unitree_g1
git -C "${DEST}" checkout --quiet "${COMMIT}"
echo "fetched unitree_g1 @ ${COMMIT} into ${DEST}"
