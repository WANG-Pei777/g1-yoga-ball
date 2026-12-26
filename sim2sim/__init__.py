"""Native-MuJoCo deployment and evaluation of the yoga-ball policy.

This package deliberately does not import mjlab, torch or warp: it is an
independent re-implementation of the control loop (observations, PD control,
stepping) on top of the plain `mujoco` Python bindings and `onnxruntime`.
"""
