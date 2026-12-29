"""Rolling and spinning resistance for the ball. PhysX has no such term; MuJoCo's condim 6 does."""

import torch


def resistance_torque(ang_vel_w, roll, spin, normal_force, inertia, dt):
  """Coulomb-like torque opposing the ball's rotation, capped so it can stop but never reverse it.

  ang_vel_w: (N, 3) world frame. roll, spin: (N,) coefficients in metres.
  """
  horizontal = ang_vel_w.clone()
  horizontal[:, 2] = 0.0
  speed = horizontal.norm(dim=1)
  cap = inertia / dt
  tau_roll = torch.minimum(roll * normal_force, cap * speed)
  torque = -horizontal / speed.clamp_min(1e-9).unsqueeze(1) * tau_roll.unsqueeze(1)
  vertical = ang_vel_w[:, 2]
  torque[:, 2] = -torch.sign(vertical) * torch.minimum(spin * normal_force, cap * vertical.abs())
  return torque
