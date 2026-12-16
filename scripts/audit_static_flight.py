"""Offline fixed-reference flight audit. Never generates flight commands."""
import argparse
import json
import math
from pathlib import Path


def number(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f'{name}: finite number required')
    return float(x)


def vector(x, name):
    if not isinstance(x, list) or len(x) != 3:
        raise ValueError(f'{name}: three components required')
    return [number(v, name) for v in x]


def audit(config, trace):
    ref = vector(config['reference_m'], 'reference_m')
    keys = ('min_duration_s', 'max_gap_s', 'max_position_error_m',
            'max_speed_mps', 'max_tilt_deg', 'max_thrust_load_g')
    c = {k: number(config[k], k) for k in keys}
    if any(v <= 0 for v in c.values()):
        raise ValueError('all limits must be positive')
    if not isinstance(trace, list) or len(trace) < 2:
        raise ValueError('at least two samples required')
    time, err, speed, tilt, load = [], [], [], [], []
    for row in trace:
        if vector(row['reference_m'], 'sample reference_m') != ref:
            raise ValueError('only one fixed reference is supported')
        time.append(number(row['time_s'], 'time_s'))
        err.append(math.dist(vector(row['position_m'], 'position_m'), ref))
        speed.append(math.hypot(*vector(row['velocity_mps'], 'velocity_mps')))
        tilt.append(number(row['tilt_deg'], 'tilt_deg'))
        load.append(number(row['thrust_load_g'], 'thrust_load_g'))
        if not 0 <= tilt[-1] <= 180 or load[-1] < 0:
            raise ValueError('invalid tilt or load')
    gaps = [b-a for a,b in zip(time, time[1:])]
    if min(gaps) <= 0:
        raise ValueError('timestamps must strictly increase')
    duration = time[-1]-time[0]
    violations = {}
    for name, vals, limit in (
        ('position', err, c['max_position_error_m']),
        ('speed', speed, c['max_speed_mps']),
        ('tilt', tilt, c['max_tilt_deg']),
        ('thrust_load', load, c['max_thrust_load_g']),
    ):
        hits = [t for t,v in zip(time, vals) if v > limit]
        violations[name] = {'count': len(hits), 'first_time_s': hits[0] if hits else None}
    integral = sum(dt*(a*a+b*b)/2 for dt,a,b in zip(gaps,err,err[1:]))
    complete = duration >= c['min_duration_s'] and max(gaps) <= c['max_gap_s']
    return {'pass': complete and not any(v['count'] for v in violations.values()),
            'complete': complete, 'duration_s': duration, 'max_gap_s': max(gaps),
            'samples': len(time), 'position_rmse_m': math.sqrt(integral/duration),
            'max_position_error_m': max(err), 'max_speed_mps': max(speed),
            'max_tilt_deg': max(tilt), 'max_thrust_load_g': max(load),
            'violations': violations}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--input', required=True, nargs='+', type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    reports = []
    for path in a.input:
        try:
            record = audit(config, json.loads(path.read_text()))
        except (ValueError, TypeError, KeyError, OSError) as exc:
            record = {'pass': False, 'complete': False, 'error': str(exc)}
        reports.append({'input': str(path), **record})
    result = {'config': config, 'count': len(reports),
              'passed': sum(r['pass'] for r in reports), 'reports': reports}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    return 0 if all(r['pass'] for r in reports) else 1


if __name__ == '__main__':
    raise SystemExit(main())
