"""Offline fixed-reference flight audit. Never generates flight commands."""
import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path


def number(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f'{name}: finite number required')
    try:
        value = float(x)
    except OverflowError as exc:
        raise ValueError(f'{name}: finite number required') from exc
    if not math.isfinite(value):
        raise ValueError(f'{name}: finite number required')
    return value


def vector(x, name):
    if not isinstance(x, list) or len(x) != 3:
        raise ValueError(f'{name}: three components required')
    return [number(v, name) for v in x]


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError('config must be an object')
    ref = vector(config['reference_m'], 'reference_m')
    keys = ('min_duration_s', 'max_gap_s', 'max_position_error_m',
            'max_speed_mps', 'max_tilt_deg', 'max_thrust_load_g')
    c = {k: number(config[k], k) for k in keys}
    if any(v <= 0 for v in c.values()) or c['max_tilt_deg'] > 180:
        raise ValueError('limits must be positive; tilt must not exceed 180 deg')
    return ref, c


def audit(config, trace):
    ref, c = validate_config(config)
    if not isinstance(trace, list) or len(trace) < 2:
        raise ValueError('at least two samples required')
    time, err, speed, tilt, load = [], [], [], [], []
    for row in trace:
        if not isinstance(row, dict):
            raise ValueError('sample must be an object')
        if vector(row['reference_m'], 'sample reference_m') != ref:
            raise ValueError('only one fixed reference is supported')
        time.append(number(row['time_s'], 'time_s'))
        err.append(number(math.dist(vector(row['position_m'], 'position_m'), ref), 'position error'))
        speed.append(number(math.hypot(*vector(row['velocity_mps'], 'velocity_mps')), 'speed'))
        tilt.append(number(row['tilt_deg'], 'tilt_deg'))
        load.append(number(row['thrust_load_g'], 'thrust_load_g'))
        if not 0 <= tilt[-1] <= 180 or load[-1] < 0:
            raise ValueError('invalid tilt or load')
    gaps = [number(b-a, 'sample gap') for a,b in zip(time, time[1:])]
    if min(gaps) <= 0:
        raise ValueError('timestamps must strictly increase')
    duration = number(time[-1]-time[0], 'duration')
    violations = {}
    for name, vals, limit in (
        ('position', err, c['max_position_error_m']),
        ('speed', speed, c['max_speed_mps']),
        ('tilt', tilt, c['max_tilt_deg']),
        ('thrust_load', load, c['max_thrust_load_g']),
    ):
        hits = [t for t,v in zip(time, vals) if v > limit]
        violations[name] = {'count': len(hits), 'first_time_s': hits[0] if hits else None}
    # Normalize before squaring to prevent overflow in the trapezoidal RMSE.
    scale = max(err)
    weighted = math.fsum((dt/duration)*((a/scale)**2+(b/scale)**2)/2
                         for dt,a,b in zip(gaps,err,err[1:])) if scale else 0.0
    rmse = scale * math.sqrt(min(1.0, weighted))
    # Only timing comparisons receive a rounding tolerance, not safety limits.
    enough = duration >= c['min_duration_s'] or math.isclose(duration, c['min_duration_s'], rel_tol=1e-12)
    gap_ok = max(gaps) <= c['max_gap_s'] or math.isclose(max(gaps), c['max_gap_s'], rel_tol=1e-12)
    complete = enough and gap_ok
    return {'pass': complete and not any(v['count'] for v in violations.values()),
            'complete': complete, 'duration_s': duration, 'max_gap_s': max(gaps),
            'samples': len(time), 'position_rmse_m': rmse,
            'max_position_error_m': max(err), 'max_speed_mps': max(speed),
            'max_tilt_deg': max(tilt), 'max_thrust_load_g': max(load),
            'violations': violations}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f'nonstandard JSON number: {value}')


def read_json(path):
    raw = path.read_bytes()
    obj = json.loads(raw.decode('utf-8'), object_pairs_hook=unique_object,
                     parse_constant=reject_constant)
    return obj, hashlib.sha256(raw).hexdigest()


def write_new_report(path, result):
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        # Publish atomically without replacing any existing file or symlink.
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--input', required=True, nargs='+', type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args(argv)
    if a.output.exists() or a.output.is_symlink():
        p.error('output already exists; choose a new path')
    try:
        config, config_hash = read_json(a.config)
        validate_config(config)
        identities = set()
        paths = set()
        for path in a.input:
            resolved = path.resolve()
            if resolved in paths:
                raise ValueError(f'duplicate input: {path}')
            paths.add(resolved)
            try:
                stat = path.stat()
            except OSError:
                continue  # missing/unreadable inputs are reported as failed below
            identity = (stat.st_dev, stat.st_ino)
            if identity in identities or path.samefile(a.config):
                raise ValueError(f'duplicate input or config used as input: {path}')
            identities.add(identity)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
        p.error(str(exc))
    reports = []
    for path in a.input:
        digest = None
        try:
            trace, digest = read_json(path)
            record = audit(config, trace)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            record = {'pass': False, 'complete': False, 'error': str(exc)}
        reports.append({'input': str(path), 'input_sha256': digest, **record})
    result = {'schema_version': 2, 'config': config, 'config_sha256': config_hash,
              'count': len(reports), 'passed': sum(r['pass'] for r in reports), 'reports': reports}
    try:
        write_new_report(a.output, result)
    except (ValueError, OSError) as exc:
        p.error(f'cannot publish report: {exc}')
    return 0 if all(r['pass'] for r in reports) else 1


if __name__ == '__main__':
    raise SystemExit(main())
