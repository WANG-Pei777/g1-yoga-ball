#!/usr/bin/env bash
# Linux training and parity environment. Keep standard evaluation in .venv.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-train"
py="$UV_PROJECT_ENVIRONMENT/bin/python"

# The evaluation archives fingerprint uv.lock. Its optional mjviser 0.0.17 pulls
# in mujoco-core 4.x, whose Python and native files overlap with mujoco 3.16.
uv sync --locked --extra train --no-install-package mujoco-core --no-install-package mjviser
uv pip install --python "$py" --no-deps mjviser==0.0.14
uv pip check --python "$py"
"$py" - <<'PY'
from importlib.metadata import version

import mujoco
import torch
import mjlab

print("mujoco", mujoco.__version__, "engine", mujoco.mj_versionString(),
      "torch", torch.__version__, "mjlab", version("mjlab"), "mjviser", version("mjviser"))
if not (mujoco.__version__ == mujoco.mj_versionString() == "3.16.0"
        and version("mjviser") == "0.0.14" and callable(torch.jit.script)):
    raise SystemExit("Unexpected training environment. Check .venv-train before proceeding.")
PY
