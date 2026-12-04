"""Pure proportional navigation and two explicit velocity-interface adapters.

All vectors use the same inertial frame. The target-minus-own convention gives
Omega = cross(r, v_target - v_own) / ||r||**2 and a_PPN = N * cross(Omega, v_own).
Thus a_PPN is normal to own velocity, as required by PPN (not LOS-normal TPN).

The primary adapter integrates the PPN turn rate into a constant-speed velocity
reference. The separate direct-acceleration adapter adds only own-speed hold.
Neither uses range feedback, CVC, PD target steering, acceleration estimates, or
a terminal switch. The unchanged vehicle autopilot still enforces plant limits.
"""

from math import isfinite

import torch


class PurePNVelocityGuidance:
    """Constant-speed PPN reference, with d(h)/dt = N * Omega_LOS cross h.

    The reference direction is a guidance state, not the noisy measured velocity
    direction. An exact Rodrigues rotation preserves its norm on each update.
    The common vehicle velocity autopilot tracks V_cruise*h, including launch
    from rest. No position PD, altitude hold, CVC, or terminal switch is added.
    Physical PPN acceleration N*Omega cross v_own is also returned for diagnosis;
    finite autopilot bandwidth means reference and actual turns need not match.
    """

    def __init__(self, launch_direction, cruise_speed_mps, navigation_constant=3.0, minimum_range_m=0.25):
        if launch_direction.shape[-1] != 3 or not torch.isfinite(launch_direction).all():
            raise ValueError("Launch direction must be finite (..., 3) vectors")
        if (launch_direction.norm(dim=-1) < 1e-8).any():
            raise ValueError("Launch direction must be nonzero")
        if not isfinite(navigation_constant) or navigation_constant <= 0 or not isfinite(minimum_range_m) or minimum_range_m <= 0:
            raise ValueError("PPN gains and range floor must be finite and positive")
        self.direction = torch.nn.functional.normalize(launch_direction, dim=-1)
        cruise = torch.as_tensor(cruise_speed_mps, dtype=launch_direction.dtype, device=launch_direction.device)
        if cruise.ndim == launch_direction.ndim - 1:
            cruise = cruise.unsqueeze(-1)
        if not torch.isfinite(cruise).all() or (cruise <= 0).any():
            raise ValueError("Cruise speed must be finite and positive")
        self.cruise = cruise
        self.navigation_constant = navigation_constant
        self.minimum_range_m = minimum_range_m

    def command(self, relative_position, target_velocity, own_velocity, dt):
        if not isfinite(dt) or dt <= 0:
            raise ValueError("Guidance timestep must be finite and positive")
        lateral, omega = pure_pn_acceleration(
            relative_position, target_velocity - own_velocity, own_velocity,
            self.navigation_constant, self.minimum_range_m,
        )
        rotation = self.navigation_constant * omega * dt
        angle = rotation.norm(dim=-1, keepdim=True)
        axis = rotation / angle.clamp_min(1e-12)
        h = self.direction
        h = (h * angle.cos() + torch.linalg.cross(axis, h, dim=-1) * angle.sin()
             + axis * (axis * h).sum(dim=-1, keepdim=True) * (1 - angle.cos()))
        self.direction = torch.nn.functional.normalize(h, dim=-1)
        return self.cruise * self.direction, {"omega": omega, "physical_lateral": lateral}


def pure_pn_acceleration(
    relative_position,
    relative_velocity,
    own_velocity,
    navigation_constant=3.0,
    minimum_range_m=0.25,
):
    """Return lateral acceleration and LOS angular rate for batches (..., 3)."""
    if (
        relative_position.shape != relative_velocity.shape
        or relative_position.shape != own_velocity.shape
        or relative_position.shape[-1] != 3
    ):
        raise ValueError("PPN expects matching (..., 3) position/velocity tensors")
    if not isfinite(navigation_constant) or navigation_constant <= 0:
        raise ValueError("navigation_constant must be finite and positive")
    if not isfinite(minimum_range_m) or minimum_range_m <= 0:
        raise ValueError("minimum_range_m must be finite and positive")
    squared_range = relative_position.square().sum(dim=-1, keepdim=True)
    omega = torch.linalg.cross(relative_position, relative_velocity, dim=-1)
    omega = omega / squared_range.clamp_min(minimum_range_m**2)
    lateral = navigation_constant * torch.linalg.cross(omega, own_velocity, dim=-1)
    return lateral, omega


def pn_velocity_command(
    relative_position,
    target_velocity,
    own_velocity,
    launch_direction,
    cruise_speed_mps,
    *,
    navigation_constant=3.0,
    velocity_gain=2.0,
    minimum_range_m=0.25,
    low_speed_mps=0.5,
    speed_hold=True,
):
    """Map pure PN acceleration to the existing velocity-command interface.

    a_speed = k_v (V_cruise - ||v||) v_hat is a separate speed-hold channel.
    Below low_speed_mps only this channel uses the supplied initial body heading.
    It never aims at r. With speed_hold=False there is no longitudinal command;
    a vehicle exactly at rest then remains at rest, an explicit PN limitation.
    Returns unscaled velocity command and diagnostics, before shared saturation.
    """
    if not isfinite(velocity_gain) or velocity_gain <= 0:
        raise ValueError("velocity_gain must be finite and positive")
    if not isfinite(low_speed_mps) or low_speed_mps <= 0:
        raise ValueError("low_speed_mps must be finite and positive")
    if launch_direction.shape != own_velocity.shape:
        raise ValueError("launch_direction must match the own-velocity shape")
    cruise = torch.as_tensor(
        cruise_speed_mps, dtype=own_velocity.dtype, device=own_velocity.device
    )
    if not torch.isfinite(cruise).all() or (cruise <= 0).any():
        raise ValueError("cruise speed must be finite and positive")
    if cruise.ndim == own_velocity.ndim - 1:
        cruise = cruise.unsqueeze(-1)
    lateral, omega = pure_pn_acceleration(
        relative_position,
        target_velocity - own_velocity,
        own_velocity,
        navigation_constant,
        minimum_range_m,
    )
    speed = own_velocity.norm(dim=-1, keepdim=True)
    initial = torch.nn.functional.normalize(launch_direction, dim=-1)
    direction = torch.where(
        speed >= low_speed_mps, own_velocity / speed.clamp_min(1e-8), initial
    )
    longitudinal = (
        velocity_gain * (cruise - speed) * direction
        if speed_hold
        else torch.zeros_like(lateral)
    )
    command = own_velocity + (lateral + longitudinal) / velocity_gain
    return command, {"lateral": lateral, "speed_hold": longitudinal, "omega": omega}
