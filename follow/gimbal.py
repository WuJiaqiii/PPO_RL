"""Two-axis servo gimbal tracking primitives."""
import torch


def desired_angles(rel_body):
    pan = torch.atan2(rel_body[:, 1], rel_body[:, 0])
    tilt = torch.atan2(rel_body[:, 2], rel_body[:, :2].norm(dim=1).clamp_min(1e-6))
    return pan, tilt


def _wrap(x):
    return torch.atan2(torch.sin(x), torch.cos(x))


def servo_step(
    pan, tilt, pan_rate, tilt_rate, pan_des, tilt_des,
    pan_prev, tilt_prev, ff_init, dt,
    pan_limit, tilt_limit, rate_limit, accel_limit, gain, feedforward,
):
    """Advance one gimbal servo step with PD + desired-angle-rate feedforward."""
    err_pan = _wrap(pan_des - pan)
    err_tilt = tilt_des - tilt
    ff_pan = _wrap(pan_des - pan_prev) / dt
    ff_tilt = (tilt_des - tilt_prev) / dt
    ff_pan = torch.where(ff_init, ff_pan, torch.zeros_like(ff_pan))
    ff_tilt = torch.where(ff_init, ff_tilt, torch.zeros_like(ff_tilt))
    rate_pan_cmd = (gain * err_pan + feedforward * ff_pan).clamp(-rate_limit, rate_limit)
    rate_tilt_cmd = (gain * err_tilt + feedforward * ff_tilt).clamp(-rate_limit, rate_limit)
    pan_rate = pan_rate + (rate_pan_cmd - pan_rate).clamp(-accel_limit * dt, accel_limit * dt)
    tilt_rate = tilt_rate + (rate_tilt_cmd - tilt_rate).clamp(-accel_limit * dt, accel_limit * dt)
    new_pan = pan + pan_rate * dt
    new_tilt = tilt + tilt_rate * dt
    pan = new_pan.clamp(-pan_limit, pan_limit)
    tilt = new_tilt.clamp(-tilt_limit, tilt_limit)
    pan_rate = torch.where(new_pan.abs() >= pan_limit, torch.zeros_like(pan_rate), pan_rate)
    tilt_rate = torch.where(new_tilt.abs() >= tilt_limit, torch.zeros_like(tilt_rate), tilt_rate)
    return pan, tilt, pan_rate, tilt_rate, pan_des, tilt_des, torch.ones_like(ff_init)
