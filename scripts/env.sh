# Shared environment for all SLURM jobs. Source from the repository root.
export PATH="$HOME/.local/bin:$PATH"
export UV_PYTHON_PREFERENCE=only-managed
export MJLAB_WARP_QUIET=1
export MUJOCO_GL=egl
unset PYTHONPATH
