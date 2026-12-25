"""Fixed-wing high-speed capture: first entry into a target sphere.

The target is a prescribed 100 m/s airborne reference.  The pursuer is the
AirLib fixed-wing model with a bank-to-turn/rate-command controller.
"""

import math

import torch

from .scene import LongCampaign, conditions
from .guidance import approach_speed_limit, body_los, los_terms, vertical_pn


REASONS = (
    "complete", "visibility", "near", "bounds", "position",
    "speed", "tilt", "heading", "other",
)


def failures(e, bad, strict=False):
    conditions = [
        (~e.visible)
        & (not getattr(e, "shadow", False))
        & (not getattr(e, "ignore_visibility", False)),
        e.range < e.near_limit,
        e.outside,
        e.err > e.error_limit,
        e.over if strict else e.speed_bad,
        e.u.rot[:, 2, 2] < e.max_tilt_cos,
        e.u.rot[:, 0, 0] < e.min_heading_cos,
    ]
    code = torch.full_like(e.age, len(REASONS) - 1)
    for i, x in reversed(list(enumerate(conditions, 1))):
        code = torch.where(x, i, code)
    return torch.where(bad, code, 0)


def _segment_origin_distance(a, b):
    """Distance from the origin to segment a->b, per row."""
    ab = b - a
    denom = ab.square().sum(1)
    t = (-(a * ab).sum(1) / denom.clamp_min(1e-12)).clamp(0.0, 1.0)
    closest = a + t[:, None] * ab
    return closest.norm(dim=1)


class CaptureCampaign(LongCampaign):
    """LongCampaign with a first-entry capture event and capture reward."""

    def __init__(self, c, blocks, seed, device, mode="test"):
        super().__init__(c, blocks, seed, device, mode)
        if self.fleet is None or not c.get("airframe", {}).get("airlib_fixedwing", False):
            raise ValueError("capture requires the AirLib fixed-wing backend")
        self.capture_radius = float(c["capture"]["radius_m"])
        self.require_visible = bool(c["capture"].get("require_visible", True))
        self.reward_cfg = c["capture"].get("reward", {})
        self.fov_weight = float(self.reward_cfg.get("fov_weight", 0.0))

    def _target_position(self):
        # The parent's physical target is ref + gap in the +X direction.
        target = self.ref.clone()
        target[:, 0] += self.gap
        return target

    def _safe_for_capture(self):
        rot = self.u.rot
        visible_ok = (
            self.visible
            if self.require_visible and not self.shadow
            else torch.ones_like(self.visible)
        )
        return (
            ~self.outside
            & visible_ok
            & ~self.speed_bad
            & (rot[:, 2, 2] >= self.max_tilt_cos)
            & (rot[:, 0, 0] >= self.min_heading_cos)
        )

    def transition(self, command):
        target_prev = self._target_position()
        pos_prev = self.u.pos.clone()
        d_prev = (target_prev - pos_prev).norm(dim=1)

        obs, _old_reward, bad, timeout = super().transition(command)

        target_now = self._target_position()
        r_prev = target_prev - pos_prev
        r_now = target_now - self.u.pos
        min_distance = _segment_origin_distance(r_prev, r_now)

        safe = self._safe_for_capture()
        captured = (min_distance <= self.capture_radius) & safe
        # A capture is a success terminal, not a failure terminal.
        bad = bad & ~captured
        timeout = timeout & ~captured

        d_curr = self.range
        w = self.reward_cfg
        progress = ((d_prev - d_curr) / self.dt).clamp(
            -float(w.get("progress_cap_mps", 80.0)),
            float(w.get("progress_cap_mps", 80.0)),
        )
        reward = (
            float(w.get("progress_weight", 0.02)) * progress
            - float(w.get("time_cost", 0.002))
            - float(w.get("action_weight", 0.005)) * self.applied.square().sum(1)
            - float(w.get("attitude_weight", 0.001)) * obs[:, 6:9].square().sum(1)
            + float(w.get("capture_bonus", 50.0)) * captured
            - float(w.get("failure_penalty", 20.0)) * (bad & ~captured)
        )
        if self.fov_weight:
            reward = reward - self.fov_weight * (0.5 - self.fov_margin).clamp_min(0.0)
        return obs, reward, bad, timeout, captured


class CaptureFlight:
    """Shared target-state estimation and transition interface."""

    def __init__(self, c, e):
        self.e = e
        self.cfg = c
        self.control = c["control"]
        self.capture = c["capture"]
        self.airframe = c["airframe"]
        self.hover = float(self.airframe["hover_thrust"])
        self.thrust_delta = float(self.airframe["thrust_delta"])
        self.max_rate = float(self.airframe.get("rate_limit_rad_s", 6.0))
        self.max_speed = float(self.capture.get("speed_cap_mps", c["world"]["speed_limit"]))
        self.max_accel = float(self.capture.get("max_accel_mps2", 25.0))
        self.pos_gain = float(self.capture.get("position_gain", 0.8))
        self.vel_gain = float(self.capture.get("velocity_gain", 2.0))
        self.att_gain = float(self.capture.get("attitude_gain", 4.0))
        self.difference_cap = float(self.control.get("difference_cap", 120.0))
        self.filter_tau = float(self.control.get("filter_tau", 0.08))
        self.accel_tau = float(self.control.get("accel_tau", 0.05))
        self.current = e.observe()
        self.raw = e.raw
        self.velocity = self.current[:, 3:6]
        self.target_velocity = torch.zeros_like(self.velocity)
        self.target_acc = torch.zeros_like(self.velocity)
        self.prev_target_velocity = torch.zeros_like(self.velocity)
        self.rel_v = torch.zeros_like(self.velocity)
        self.rel_a = torch.zeros_like(self.velocity)
        self.age = torch.zeros_like(self.e.age, dtype=self.current.dtype).unsqueeze(1)
        self.cmd = e.u.pos.new_zeros(e.n, 4)
        self.speed_des = torch.zeros(e.n, device=e.u.pos.device)
        self.target_world = torch.zeros(e.n, 3, device=e.u.pos.device)
        self.have_target = torch.zeros(e.n, dtype=torch.bool, device=e.u.pos.device)

    # -- target-state estimation -------------------------------------------------
    def update(self, o, raw, dt):
        v = o[:, 3:6]
        seen = raw.norm(dim=1) > 1e-5
        if self.coast_target:
            own = self.e.u.pos
            target_world = torch.where(seen[:, None], own - raw, self.target_world)
            target_world = torch.where(
                seen[:, None], own - raw, target_world + self.target_velocity * dt
            )
            have = self.have_target | seen
            self.target_world = target_world
            self.have_target = have
            predicted_raw = own - target_world
            raw_for_control = torch.where(seen[:, None], raw, predicted_raw)
            raw_for_control = torch.where(have[:, None], raw_for_control, torch.zeros_like(raw_for_control))
            update_raw = torch.where(seen[:, None], raw, self.raw)
        else:
            update_raw = raw
            raw_for_control = raw
        diff = ((update_raw - self.raw) / dt).clamp(-self.difference_cap, self.difference_cap)
        measured = v - diff
        gain = dt / (dt + self.filter_tau)
        first = self.age <= 0
        target = torch.where(first, measured, self.target_velocity + gain * (measured - self.target_velocity))
        if self.coast_target:
            target = torch.where(seen[:, None], target, self.target_velocity)
        acc_measured = (target - self.prev_target_velocity) / dt
        acc_gain = dt / (dt + self.accel_tau)
        target_acc = torch.where(
            first,
            torch.zeros_like(acc_measured),
            self.target_acc + acc_gain * (acc_measured - self.target_acc),
        )
        target_acc = target_acc.clamp(-self.max_accel, self.max_accel)
        self.raw = raw_for_control
        self.current = o
        self.velocity = v
        self.target_velocity = target.detach()
        self.target_acc = target_acc.detach()
        self.prev_target_velocity = target.detach()
        self.age = self.age + 1
        self._update_reacquire(raw)

    def _update_reacquire(self, raw):
        if not self.reacquire:
            return
        visible = self.e.visible
        az = body_los(raw, self.e.u.rot)[1]
        sign = torch.where(az >= 0.0, 1.0, -1.0)
        self.reacquire_sign = torch.where(visible, sign, self.reacquire_sign)
        mode = self.reacquire_mode
        lost = torch.where(visible, torch.zeros_like(self.reacquire_lost), self.reacquire_lost + 1)
        confirm_frames = int(getattr(self, "reacquire_confirm_frames", 3))
        confirm = getattr(self, "reacquire_confirm", torch.zeros_like(mode))
        grace = torch.full_like(lost, int(self.reacquire_grace))
        guard_m = float(getattr(self, "terminal_lost_guard_m", 0.0))
        if guard_m > 0.0:
            guard_frames = int(round(float(getattr(self, "terminal_lost_hold_s", 0.0)) / self.e.dt))
            grace = torch.where(
                self.e.range < guard_m,
                torch.maximum(grace, torch.full_like(grace, guard_frames)),
                grace,
            )
        # 0 TRACK, 1 COAST/LOST, 2 SEARCH, 3 CONFIRM.
        next_mode = torch.where(visible & (mode == 0), torch.zeros_like(mode), mode)
        next_mode = torch.where(visible & (mode > 0), torch.full_like(mode, 3), next_mode)
        confirm = torch.where(visible & (mode > 0), confirm + 1, torch.zeros_like(confirm))
        next_mode = torch.where((~visible) & (mode == 0), torch.ones_like(mode), next_mode)
        next_mode = torch.where(
            (~visible) & (mode == 1) & (lost >= grace),
            torch.full_like(mode, 2), next_mode,
        )
        next_mode = torch.where((~visible) & (mode == 3), torch.full_like(mode, 2), next_mode)
        next_mode = torch.where(
            (next_mode == 3) & (confirm >= confirm_frames),
            torch.zeros_like(next_mode), next_mode,
        )
        search = torch.where(
            next_mode == 2,
            torch.where(visible, torch.zeros_like(self.reacquire_search), self.reacquire_search + 1),
            torch.zeros_like(self.reacquire_search),
        )
        self.reacquire_mode = next_mode
        self.reacquire_lost = torch.where(next_mode == 1, lost, torch.zeros_like(lost))
        self.reacquire_search = search
        self.reacquire_confirm = torch.where(next_mode == 3, confirm, torch.zeros_like(confirm))
        if hasattr(self, "reacquire_loss_events"):
            self.reacquire_loss_events += ((mode == 0) & (next_mode > 0)).long()
            self.reacquire_reacq_events += ((mode > 0) & (next_mode == 0)).long()

    def transition(self):
        action = self.cmd.tanh()
        o, reward, bad, timeout, captured = self.e.transition(action)
        if getattr(self.e, "relative_velocity", None) is not None:
            vel = self.e.relative_velocity
            self.rel_a = torch.where(self.age > 0, (vel - self.rel_v) / self.e.dt, 0.0)
            self.rel_v = vel
        self.update(o, self.e.raw, self.e.dt)
        return reward, bad, timeout, captured

    def reset(self, mask):
        self.e.reset(mask)
        o = self.e.observe()
        self.current = o
        self.raw = self.e.raw
        self.velocity = o[:, 3:6]
        zeros = torch.zeros_like(self.velocity)
        for name, value in (
            ("target_velocity", zeros),
            ("target_acc", zeros),
            ("prev_target_velocity", zeros),
            ("rel_v", zeros),
            ("rel_a", zeros),
        ):
            setattr(self, name, torch.where(mask[:, None], value, getattr(self, name)))
        self.age = torch.where(mask[:, None], torch.zeros_like(self.age), self.age)
        self.target_world = torch.where(mask[:, None], torch.zeros_like(self.target_world), self.target_world)
        self.have_target = torch.where(mask, torch.zeros_like(self.have_target), self.have_target)
        self.reacquire_mode = torch.where(mask, torch.zeros_like(self.reacquire_mode), self.reacquire_mode)
        self.reacquire_lost = torch.where(mask, torch.zeros_like(self.reacquire_lost), self.reacquire_lost)
        self.reacquire_search = torch.where(mask, torch.zeros_like(self.reacquire_search), self.reacquire_search)
        self.reacquire_sign = torch.where(mask, torch.ones_like(self.reacquire_sign), self.reacquire_sign)
        if hasattr(self, "reacquire_confirm"):
            self.reacquire_confirm = torch.where(
                mask, torch.zeros_like(self.reacquire_confirm), self.reacquire_confirm
            )
        if hasattr(self, "reacquire_loss_events"):
            self.reacquire_loss_events = torch.where(
                mask, torch.zeros_like(self.reacquire_loss_events), self.reacquire_loss_events
            )
            self.reacquire_reacq_events = torch.where(
                mask, torch.zeros_like(self.reacquire_reacq_events), self.reacquire_reacq_events
            )
        self.cmd = torch.where(mask[:, None], torch.zeros_like(self.cmd), self.cmd)

    def step(self):
        self.cmd = self.command()
        return self.transition()


@torch.no_grad()
def evaluate_capture(c, seed, device, validation=False):
    """Evaluate the analytic fixed-wing controller on the capture task."""
    p = c["long_range"]
    cases = conditions(p) if not validation else [("ideal", d) for d in p["fit"]["validation_depths"]]
    blocks = [("capture", k, d) for k, d in cases]
    e = CaptureCampaign(c, blocks, seed, device, "validation" if validation else "test")
    flight = make_capture_flight(c, e)
    n = e.n
    first_capture = torch.full((n,), -1, dtype=torch.long, device=device)
    first_bad = torch.full((n,), -1, dtype=torch.long, device=device)
    first_bad_reason = torch.full((n,), len(REASONS), dtype=torch.long, device=device)
    min_distance = e.range.clone()
    capture_speed = torch.full((n,), float("nan"), device=device)
    peak_speed = torch.zeros(n, device=device)
    peak_tilt = torch.zeros(n, device=device)
    over_s = torch.zeros(n, device=device)
    min_fov_margin = torch.ones(n, device=device)
    visible_steps = torch.zeros(n, device=device)
    active_steps = torch.zeros(n, device=device)
    for i in range(e.horizon):
        active = (first_capture < 0) & (first_bad < 0)
        target_prev = e.ref.clone()
        target_prev[:, 0] += e.gap
        reward, bad, timeout, captured = flight.step()

        t = i + 1
        target_now = e.ref.clone()
        target_now[:, 0] += e.gap
        target_velocity = (target_now - target_prev) / e.dt
        new_capture = captured & active
        first_capture = torch.where(new_capture, torch.full_like(first_capture, t), first_capture)
        rel_speed = (e.u.vel - target_velocity).norm(dim=1)
        capture_speed = torch.where(new_capture, rel_speed, capture_speed)
        new_bad = bad & active & ~captured
        first_bad = torch.where(new_bad, torch.full_like(first_bad, t), first_bad)
        if bool(new_bad.any()):
            reason = failures(e, bad)
            first_bad_reason = torch.where(new_bad, reason, first_bad_reason)
        min_distance = torch.where(active, torch.minimum(min_distance, e.range), min_distance)
        speed = e.u.vel.norm(dim=1)
        tilt = e.u.rot[:, 2, 2].clamp(-1, 1).acos() * 180.0 / 3.141592653589793
        peak_speed = torch.where(active, torch.maximum(peak_speed, speed), peak_speed)
        peak_tilt = torch.where(active, torch.maximum(peak_tilt, tilt), peak_tilt)
        over_s = torch.where(active & e.over, over_s + e.dt, over_s)
        min_fov_margin = torch.where(active, torch.minimum(min_fov_margin, e.fov_margin), min_fov_margin)
        visible_steps = torch.where(active & e.visible, visible_steps + 1.0, visible_steps)
        active_steps = torch.where(active, active_steps + 1.0, active_steps)

    success = first_capture >= 0
    failure = (~success) & (first_bad >= 0)
    rows = []
    for i in range(n):
        block, j = divmod(i, len(e.info))
        name, profile, d = blocks[block // len(e.starts)]
        start = e.starts[block % len(e.starts)]
        info = dict(e.info[j], depth=d)
        if success[i]:
            fail = "complete"
            secs = float(first_capture[i].item()) * e.dt
            cap_s = secs
            fail_code = 0
        elif failure[i]:
            code = int(first_bad_reason[i].item())
            fail = (*REASONS, "timeout")[code] if 0 <= code < len(REASONS) + 1 else "other"
            secs = float(first_bad[i].item()) * e.dt
            cap_s = ""
            fail_code = code
        else:
            fail = "timeout"
            secs = e.horizon * e.dt
            cap_s = ""
            fail_code = len(REASONS) + 1
        cam = c["world"]["camera"]
        rows.append(
            dict(
                model=name,
                profile=profile,
                seed=seed,
                start=start,
                initial_px=cam["target_m"] * cam["focal_px"] / d,
                **info,
                captured=bool(success[i]),
                capture_s=cap_s,
                capture_relative_speed=float(capture_speed[i].item()) if success[i] else "",
                min_distance=float(min_distance[i].item()),
                failure=fail,
                seconds=secs,
                failure_code=fail_code,
                peak_speed=float(peak_speed[i].item()),
                peak_tilt=float(peak_tilt[i].item()),
                over_s=float(over_s[i].item()),
                fov_margin_min=float(min_fov_margin[i].item()),
                visible_fraction=(
                    float(visible_steps[i].item() / active_steps[i].item())
                    if float(active_steps[i].item()) > 0
                    else 0.0
                ),
                shadow=e.shadow,
                reacquire_loss_events=int(getattr(flight, "reacquire_loss_events", torch.zeros(n, dtype=torch.long))[i].item()),
                reacquire_reacq_events=int(getattr(flight, "reacquire_reacq_events", torch.zeros(n, dtype=torch.long))[i].item()),
            )
        )
    if not all(torch.isfinite(min_distance)):
        raise FloatingPointError("nonfinite capture evaluation")
    return rows


class FixedWingCaptureFlight(CaptureFlight):
    """Bank-to-turn autopilot for the AirLib fixed-wing capture vehicle.

    The actuator command is [throttle, roll rate, pitch rate, yaw rate].  The
    C++ fixed-wing applies the same 4 rad/s rate scaling and a 20/s rate loop.
    """

    def __init__(self, c, e):
        super().__init__(c, e)
        self.max_bank = math.radians(float(self.capture.get("max_bank_deg", 60.0)))
        self.bank_gain = float(self.capture.get("bank_gain", 1.5))
        self.pitch_gain = float(self.capture.get("pitch_gain", 1.0))
        self.speed_gain = float(self.capture.get("speed_gain", 0.1))
        self.throttle_min = float(self.capture.get("throttle_min", 0.15))
        self.rate_scale = float(self.airframe.get("rate_limit_rad_s", 4.0))
        self.wing_area = float(self.airframe.get("wing_area_m2", 0.02))
        self.cl0 = float(self.airframe.get("cl0", 0.05))
        self.cl_alpha = float(self.airframe.get("cl_alpha", 3.5))
        self.mass = float(self.airframe.get("mass", 1.0))
        self.guidance = str(self.capture.get("guidance", "pd")).lower()
        if self.guidance not in ("pd", "pp", "pn", "ppn", "apn", "apn_terminal"):
            raise ValueError("capture.guidance must be pd, pp, pn, ppn, apn or apn_terminal")
        self.pn_gain = float(self.capture.get("pn_gain", 1.0))
        self.apn_target_gain = float(self.capture.get("apn_target_gain", 0.5))
        self.terminal_range = float(self.capture.get("terminal_range_m", 15.0))
        self.terminal_time = float(self.capture.get("terminal_time_s", 1.0))
        self.terminal_min_closing = float(self.capture.get("terminal_min_closing_mps", 1.0))
        self.terminal_max_closing = float(self.capture.get("terminal_max_closing_mps", 25.0))
        self.terminal_gain = float(self.capture.get("terminal_gain", 1.0))
        self.pp_closure = float(self.capture.get("pp_closure_mps", 20.0))
        self.pn_vertical_gain = float(self.capture.get("pn_vertical_gain", 0.5))
        self.terminal_speed_control = bool(self.capture.get("terminal_speed_control", False))
        self.approach_speed_control = bool(self.capture.get("approach_speed_control", False))
        self.approach_range = float(self.capture.get("approach_range_m", 30.0))
        self.approach_margin = float(self.capture.get("approach_margin_mps", 5.0))
        self.fov_assist_gain = float(self.capture.get("fov_assist_gain", 0.0))
        self.fov_pan_margin = math.radians(float(self.capture.get("fov_pan_margin_deg", 65.0)))
        self.fov_tilt_margin = math.radians(float(self.capture.get("fov_tilt_margin_deg", 45.0)))
        self.heading_gain = float(self.capture.get("heading_gain", 0.15))
        self.bearing_gain = float(self.capture.get("bearing_gain", 0.0))
        self.bearing_pitch_gain = float(self.capture.get("bearing_pitch_gain", 0.0))
        self.overspeed_brake = bool(self.capture.get("overspeed_brake", False))
        self.overspeed_deadband = float(self.capture.get("overspeed_deadband_mps", 2.0))
        self.overspeed_scale = float(self.capture.get("overspeed_scale_mps", 10.0))
        self.overspeed_climb = float(self.capture.get("overspeed_climb_rad", 0.0))
        self.coast_target = bool(self.capture.get("coast_target", False))
        self.reacquire = bool(self.capture.get("reacquire", False))
        if self.reacquire:
            self.coast_target = True
        self.reacquire_grace = max(0, int(round(float(self.capture.get("reacquire_grace_s", 0.4)) / e.dt)))
        self.reacquire_bank = math.radians(float(self.capture.get("reacquire_bank_deg", 55.0)))
        self.reacquire_mode = torch.zeros(e.n, dtype=torch.long, device=e.u.pos.device)
        self.reacquire_lost = torch.zeros(e.n, dtype=torch.long, device=e.u.pos.device)
        self.reacquire_search = torch.zeros(e.n, dtype=torch.long, device=e.u.pos.device)
        self.reacquire_sign = torch.ones(e.n, device=e.u.pos.device)
        self.reacquire_confirm_frames = max(
            1, int(round(float(self.capture.get("reacquire_confirm_frames", 1))))
        )
        self.reacquire_confirm = torch.zeros(e.n, dtype=torch.long, device=e.u.pos.device)
        self.reacquire_loss_events = torch.zeros(e.n, dtype=torch.long, device=e.u.pos.device)
        self.reacquire_reacq_events = torch.zeros(e.n, dtype=torch.long, device=e.u.pos.device)
        self.reacquire_heading_gain = float(self.capture.get("reacquire_heading_gain", 1.0))
        self.reacquire_lead_s = float(self.capture.get("reacquire_lead_s", 0.0))
        self.terminal_lost_guard_m = float(self.capture.get("terminal_lost_guard_m", 0.0))
        self.terminal_lost_hold_s = float(self.capture.get("terminal_lost_hold_s", 0.0))
        self.delay_compensate = bool(self.capture.get("delay_compensate", False))
        self.body_bank = bool(self.capture.get("body_bank", False))
        self.control_delay_steps = int(c.get("disturbance", {}).get("actuator_delay_steps", 0))
        self.approach_closing_time = float(self.capture.get("approach_closing_time_s", 0.0))

    @staticmethod
    def _euler(r):
        phi = torch.atan2(r[:, 2, 1], r[:, 2, 2])
        theta = torch.asin((-r[:, 2, 0]).clamp(-1.0, 1.0))
        psi = torch.atan2(r[:, 1, 0], r[:, 0, 0])
        return phi, theta, psi

    @staticmethod
    def _wrap(x):
        return torch.atan2(torch.sin(x), torch.cos(x))

    def command(self):
        v = self.velocity
        speed = v.norm(dim=1)
        raw_ctrl = self.raw
        if self.delay_compensate and self.control_delay_steps > 0:
            raw_ctrl = self.raw + (v - self.target_velocity) * (
                self.control_delay_steps * self.e.dt
            )
        v_des = self.target_velocity - self.pos_gain * raw_ctrl
        v_des = v_des * (
            self.max_speed / v_des.norm(dim=1, keepdim=True).clamp_min(1e-6)
        ).clamp_max(1.0)
        if self.guidance == "ppn":
            # Pure PN does not use position/velocity-matching acceleration.
            # Keep a target-velocity heading reference only for the heading
            # fallback and the speed planner.
            v_des = self.target_velocity
        v_xy = v_des[:, :2].norm(dim=1).clamp_min(30.0)
        psi_des = torch.atan2(v_des[:, 1], v_des[:, 0])
        gamma_v = torch.atan2(-v_des[:, 2], v_xy)
        phi, theta, psi = self._euler(self.e.u.rot)
        phi_ctrl, theta_ctrl, psi_ctrl = phi, theta, psi
        if self.delay_compensate and self.control_delay_steps > 0:
            delay_s = self.control_delay_steps * self.e.dt
            # The command reaches the actuator delay_s later; control the
            # predicted attitude and predicted target-relative geometry.
            phi_ctrl = phi + self.e.u.rate[:, 0] * delay_s
            theta_ctrl = theta + self.e.u.rate[:, 1] * delay_s
            psi_ctrl = psi + self.e.u.rate[:, 2] * delay_s
        hdg_err = self._wrap(psi_des - psi_ctrl)
        a_vel = self.vel_gain * (v_des - v)
        a_pd = a_vel + self.target_acc
        R, rhat, v_rel, closing, a_pn, a_apn = los_terms(
            raw_ctrl, v, self.target_velocity, self.target_acc,
            self.pn_gain, self.apn_target_gain,
        )
        near = R < self.terminal_range
        closing_des = (R / max(self.terminal_time, 0.1)).clamp(
            self.terminal_min_closing, self.terminal_max_closing
        )
        v_rel_des = -closing_des[:, None] * rhat
        a_terminal = self.terminal_gain * (v_rel_des - v_rel) + self.target_acc
        if self.guidance == "pd":
            a_guid = a_pd
            gamma_des = gamma_v
            speed_des = v_des.norm(dim=1)
        elif self.guidance == "pp":
            speed_des = (self.target_velocity.norm(dim=1) + self.pp_closure).clamp_max(self.max_speed)
            v_pp = rhat * speed_des[:, None]
            a_guid = self.vel_gain * (v_pp - v)
            gamma_des = torch.atan2(-v_pp[:, 2], v_pp[:, :2].norm(dim=1).clamp_min(30.0))
        elif self.guidance == "pn":
            a_guid = a_vel + a_pn
            gamma_des = gamma_v
            speed_des = v_des.norm(dim=1)
        elif self.guidance == "ppn":
            # Pure proportional navigation acceleration only: N * Vc * (omega x rhat).
            a_guid = a_pn
            gamma_des = torch.zeros_like(gamma_v)
            speed_des = torch.full_like(R, self.max_speed)
        elif self.guidance == "apn":
            a_guid = a_vel + a_apn
            gamma_des = gamma_v
            speed_des = v_des.norm(dim=1)
        else:
            a_guid = torch.where(near[:, None], a_vel + a_terminal, a_vel + a_apn)
            gamma_des = gamma_v
            speed_des = v_des.norm(dim=1)
            if self.terminal_speed_control:
                terminal_speed = (self.target_velocity.norm(dim=1) + closing_des).clamp_max(self.max_speed)
                speed_des = torch.where(near, terminal_speed, speed_des)
        if self.guidance in ("pn", "ppn", "apn", "apn_terminal") and self.pn_vertical_gain:
            if self.guidance in ("pn", "ppn"):
                a_normal = a_pn
            elif self.guidance == "apn":
                a_normal = a_apn
            else:
                # The terminal relative-velocity term is intentionally lateral;
                # using it as a vertical PN signal is unstable in the current
                # lift/pitch loop.  Use the APN vertical component instead.
                a_normal = a_apn
            vertical = vertical_pn(a_normal, self.pn_vertical_gain)
            gamma_des = (gamma_des + vertical).clamp(-0.45, 0.45)
        if self.guidance != "pd":
            a_guid = a_guid * (
                self.max_accel / a_guid.norm(dim=1, keepdim=True).clamp_min(1e-6)
            ).clamp_max(1.0)
        if self.approach_speed_control:
            speed_des = approach_speed_limit(
                speed_des, R, self.target_velocity.norm(dim=1),
                self.approach_margin, self.approach_range,
                self.approach_closing_time,
            )
        if self.overspeed_brake and self.overspeed_climb > 0.0:
            braking = (
                (speed - speed_des - self.overspeed_deadband) / self.overspeed_scale
            ).clamp(0.0, 1.0)
            gamma_des = (gamma_des + braking * self.overspeed_climb).clamp(-0.45, 0.45)
        R_body = self.e.u.rot
        _, az, el = body_los(raw_ctrl, R_body)
        if self.fov_assist_gain > 0.0 and getattr(self.e, "camera_mode", "world") in (
            "body", "gimbal", "gimbal_servo"
        ):
            pan_err = az - az.clamp(-self.fov_pan_margin, self.fov_pan_margin)
            tilt_err = el - el.clamp(-self.fov_tilt_margin, self.fov_tilt_margin)
            fov_body = torch.stack(
                (
                    torch.zeros_like(az),
                    self.fov_assist_gain * pan_err,
                    self.fov_assist_gain * tilt_err,
                ),
                dim=1,
            )
            fov_world = torch.bmm(R_body, fov_body.unsqueeze(2)).squeeze(2)
            a_guid = a_guid + fov_world
            gamma_des = (
                gamma_des
                + torch.atan2(-fov_world[:, 2], torch.full_like(fov_world[:, 2], 9.81))
            ).clamp(-0.45, 0.45)
        # Bank supplies the lateral acceleration; heading error is a fallback
        # when the target is nearly in line.
        self.speed_des = speed_des.detach()
        if self.body_bank:
            a_lat = torch.bmm(
                self.e.u.rot.transpose(1, 2), a_guid.unsqueeze(2)
            ).squeeze(2)[:, 1]
        else:
            a_lat = a_guid[:, 1]
        bank_acc = torch.atan2(a_lat, torch.full_like(a_lat, 9.81))
        bank_des = (
            self.bank_gain * bank_acc
            + self.heading_gain * hdg_err
            + self.bearing_gain * az
        ).clamp(-self.max_bank, self.max_bank)
        gamma_des = (gamma_des + self.bearing_pitch_gain * el).clamp(-0.45, 0.45)
        # Pitch must include the angle of attack needed for level lift, otherwise
        # the aircraft slowly sinks and leaves the camera's vertical field.
        q_dyn_area = 0.5 * 1.225 * v.norm(dim=1).square().clamp_min(400.0) * self.wing_area
        cl_trim = (self.mass * 9.81 / q_dyn_area).clamp(0.01, 1.0)
        alpha_trim = ((cl_trim - self.cl0) / self.cl_alpha).clamp(0.0, 0.25)
        pitch_des = (self.pitch_gain * gamma_des + alpha_trim).clamp(-0.45, 0.45)
        if self.reacquire:
            search = self.reacquire_mode == 2
            # Aim at the predicted target state (coasting target world +
            # optional lead), then use heading error to command the bank.
            pred = self.target_world + self.target_velocity * self.reacquire_lead_s
            los_pred = pred - self.e.u.pos
            psi_los = torch.atan2(los_pred[:, 1], los_pred[:, 0])
            search_err = self._wrap(psi_los - psi_ctrl)
            bank_pred = (
                self.reacquire_heading_gain * search_err
            ).clamp(-self.reacquire_bank, self.reacquire_bank)
            bank_search = torch.where(
                self.have_target, bank_pred, self.reacquire_sign * self.reacquire_bank
            )
            bank_des = torch.where(search, bank_search, bank_des).clamp(-self.max_bank, self.max_bank)
            speed_search = torch.where(self.have_target, self.target_velocity.norm(dim=1), speed)
            pitch_des = torch.where(search, alpha_trim, pitch_des)
            speed_des = torch.where(search, speed_search, speed_des)
        p_des = self.att_gain * (bank_des - phi_ctrl)
        q_des = self.att_gain * (pitch_des - theta_ctrl)
        # Coordinated turn rate; no independent nose yaw when wings are level.
        r_des = 9.81 * torch.tan(phi_ctrl.clamp(-self.max_bank, self.max_bank)) / v.norm(dim=1).clamp_min(30.0)
        rates = torch.stack((p_des, q_des, r_des), dim=1).clamp(-self.max_rate, self.max_rate)
        throttle = (self.throttle_min + self.speed_gain * (speed_des - speed)).clamp(0.0, 1.0)
        action = torch.cat(((2.0 * throttle - 1.0)[:, None], rates / self.rate_scale), dim=1)
        return action.clamp(-1.0, 1.0)


def make_capture_flight(c, e):
    if c.get("airframe", {}).get("airlib_fixedwing", False):
        return FixedWingCaptureFlight(c, e)
    return CaptureFlight(c, e)
