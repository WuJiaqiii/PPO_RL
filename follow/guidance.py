"""Pure guidance and speed-planning primitives for the fixed-wing capture task."""
import torch


def body_los(raw, rotation):
    """Target relative vector in body axes and its azimuth/elevation.

    raw is own_pos - target_pos in NED; rotation is body-to-world.
    """
    rel_body = torch.bmm(rotation.transpose(1, 2), (-raw).unsqueeze(2)).squeeze(2)
    az = torch.atan2(rel_body[:, 1], rel_body[:, 0])
    el = torch.atan2(rel_body[:, 2], rel_body[:, :2].norm(dim=1).clamp_min(1e-6))
    return rel_body, az, el


def los_terms(raw, velocity, target_velocity, target_acc, pn_gain, apn_target_gain):
    """3D LOS/PN quantities and APN acceleration (without velocity matching)."""
    r = -raw
    rng = r.norm(dim=1).clamp_min(1.0)
    rhat = r / rng[:, None]
    v_rel = target_velocity - velocity
    closing = -(v_rel * rhat).sum(1)
    omega = torch.cross(r, v_rel, dim=1) / rng.square()[:, None]
    a_pn = pn_gain * closing[:, None] * torch.cross(omega, rhat, dim=1)
    a_t_perp = target_acc - (target_acc * rhat).sum(1, keepdim=True) * rhat
    a_apn = a_pn + apn_target_gain * a_t_perp
    return rng, rhat, v_rel, closing, a_pn, a_apn


def vertical_pn(a_normal, gain, gravity=9.81):
    """Vertical PN flight-path correction."""
    return gain * torch.atan2(
        -a_normal[:, 2], torch.full_like(a_normal[:, 2], gravity)
    )


def approach_speed_limit(speed_des, rng, target_speed, margin, range_m, closing_time=0.0):
    """Early approach-speed cap; optional time-to-go closing taper."""
    closing_cap = torch.full_like(rng, margin)
    if closing_time > 0.0:
        closing_cap = (rng / closing_time).clamp_max(margin)
    speed_cap = target_speed + closing_cap
    return torch.where(rng < range_m, torch.minimum(speed_des, speed_cap), speed_des)
