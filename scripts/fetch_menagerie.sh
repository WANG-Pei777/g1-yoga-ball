#!/bin/bash
# Fetch the Unitree G1 model from google-deepmind/mujoco_menagerie (Unitree license),
# pinned to a fixed commit. Used for robustness and diagnostics.
set -euo pipefail
COMMIT=0b8773ab17a2472e819ac366cd9f73d4df352435
DEST="$(cd "$(dirname "$0")/.." && pwd)/third_party/mujoco_menagerie"
MANIFEST="$(cd "$(dirname "$0")" && pwd)/menagerie_g1.sha256"
if [[ ! -e "$DEST" ]]; then
  git clone --quiet --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie "${DEST}"
  git -C "${DEST}" sparse-checkout set unitree_g1
  git -C "${DEST}" checkout --quiet "${COMMIT}"
fi
if [[ -e "$DEST/.git" ]] && [[ "$(git -C "$DEST" rev-parse HEAD)" != "$COMMIT" ]]; then
  echo "unexpected model revision in $DEST; use a fresh directory" >&2
  exit 1
fi
# The downloadable project package includes a snapshot without Git metadata.
# Verify the actual XML, license and all meshes in both cases, without updating them.
(
  cd "${DEST}/unitree_g1" || exit 1
  if command -v sha256sum >/dev/null; then
    sha256sum -c "$MANIFEST" >/dev/null
  else
    shasum -a 256 -c "$MANIFEST" >/dev/null
  fi
) || { echo "incomplete or changed model at $DEST; use a fresh directory" >&2; exit 1; }
echo "verified unitree_g1 @ ${COMMIT}"
