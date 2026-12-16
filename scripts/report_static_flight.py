"""Offline report for a single vehicle and one fixed reference; no control interface."""
import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

if __package__:
    from .audit_static_flight import audit, number, read_json, vector, write_new_report
else:
    from audit_static_flight import audit, number, read_json, vector, write_new_report


def rows_and_metrics(config, trace, expected_hz=None):
    score = audit(config, trace)
    ref = vector(config['reference_m'], 'reference_m')
    actions = ['actor_action' in row for row in trace]
    if any(actions) and not all(actions):
        raise ValueError('actor_action must be supplied for every sample or none')
    rows = []
    for sample in trace:
        p = vector(sample['position_m'], 'position_m')
        v = vector(sample['velocity_mps'], 'velocity_mps')
        row = dict(time_s=number(sample['time_s'], 'time_s'),
                   x_m=p[0], y_m=p[1], z_m=p[2],
                   vx_mps=v[0], vy_mps=v[1], vz_mps=v[2],
                   position_error_m=math.dist(p, ref), speed_mps=math.hypot(*v),
                   tilt_deg=number(sample['tilt_deg'], 'tilt_deg'),
                   thrust_load_g=number(sample['thrust_load_g'], 'thrust_load_g'))
        if all(actions):
            a = sample['actor_action']
            if not isinstance(a, list) or len(a) != 4:
                raise ValueError('actor_action must contain four normalized values')
            a = [number(x, 'actor_action') for x in a]
            if any(abs(x) > 1 for x in a):
                raise ValueError('actor_action outside [-1,1]')
            row.update({f'actor_action_{i}': x for i, x in enumerate(a)})
        rows.append(row)
    t = [r['time_s'] for r in rows]
    gaps = [b-a for a,b in zip(t,t[1:])]
    e = sorted(r['position_error_m'] for r in rows)
    inside = [r['position_error_m'] <= config['max_position_error_m'] and
              r['speed_mps'] <= config['max_speed_mps'] and
              r['tilt_deg'] <= config['max_tilt_deg'] and
              r['thrust_load_g'] <= config['max_thrust_load_g'] for r in rows]
    accepted = 0.0
    current = longest = 0.0
    for dt, a, b in zip(gaps, inside, inside[1:]):
        if a and b and (dt <= config['max_gap_s'] or math.isclose(dt, config['max_gap_s'], rel_tol=1e-12)):
            accepted += dt
            current += dt
            longest = max(current, longest)
        else:
            current = 0.0
    score.update(position_error_p95_sample_m=e[math.ceil(0.95*len(e))-1],
                 endpoint_qualified_interval_fraction=min(1.0, accepted/score['duration_s']),
                 longest_endpoint_qualified_interval_s=longest,
                 final_position_error_m=rows[-1]['position_error_m'],
                 final_speed_mps=rows[-1]['speed_mps'],
                 actor_actions_recorded=all(actions),
                 mean_sample_rate_hz=number(len(gaps)/score['duration_s'], 'sample rate'))
    if all(actions):
        changes = [math.dist([a[f'actor_action_{i}'] for i in range(4)],
                             [b[f'actor_action_{i}'] for i in range(4)]) for a,b in zip(rows,rows[1:])]
        score['mean_action_step_change_l2'] = math.fsum(changes)/len(changes)
    if expected_hz is not None:
        hz = number(expected_hz, 'expected_hz')
        if hz <= 0:
            raise ValueError('expected_hz must be positive')
        period = number(1/hz, 'expected sample period')
        if period <= 0:
            raise ValueError('expected period must be positive')
        score['sample_cadence'] = dict(expected_hz=hz, tolerance_fraction=0.01,
            out_of_tolerance_intervals=sum(abs(dt-period) > 0.01*period for dt in gaps),
            scope='recorded samples only; not proof of integration frequency')
    return rows, score


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plots(config, rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = [r['time_s']-rows[0]['time_s'] for r in rows]
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(projection='3d')
    axes = [[r[k] for r in rows] for k in ('x_m','y_m','z_m')]
    ref = config['reference_m']
    ax.plot(*axes, label='Recorded vehicle')
    ax.scatter(*ref, color='green', marker='x', s=80, label='Fixed reference')
    ax.scatter(*(a[0] for a in axes), color='orange', label='Start')
    ax.scatter(*(a[-1] for a in axes), color='red', label='End')
    # Equal data scale in metres, including the fixed reference.
    bounds = [(min(min(a), x), max(max(a), x)) for a,x in zip(axes,ref)]
    span = max(0.1, *(hi-lo for lo,hi in bounds))
    for setter, (lo,hi) in zip((ax.set_xlim,ax.set_ylim,ax.set_zlim),bounds):
        mid = lo + (hi-lo)/2
        setter(mid-span*0.55, mid+span*0.55)
    ax.set_box_aspect((1,1,1)); ax.set(xlabel='X (m)', ylabel='Y (m)', zlabel='Z (m)')
    ax.legend(); fig.tight_layout(); fig.savefig(out/'trajectory_3d.png', dpi=160); plt.close(fig)
    fields = [('position_error_m','Position error (m)','max_position_error_m'),
              ('speed_mps','Speed (m/s)','max_speed_mps'),
              ('tilt_deg','Tilt (deg)','max_tilt_deg'),
              ('thrust_load_g','Thrust ratio (g)','max_thrust_load_g')]
    fig, axs = plt.subplots(4,1,figsize=(9,9),sharex=True)
    for ax,(k,label,limit) in zip(axs,fields):
        ax.plot(t,[r[k] for r in rows]); ax.axhline(config[limit],color='red',linestyle='--',label='Audit limit')
        ax.set_ylabel(label); ax.grid(alpha=.25); ax.legend(loc='upper right')
    axs[-1].set_xlabel('Elapsed time (s)'); fig.tight_layout(); fig.savefig(out/'time_series.png',dpi=160); plt.close(fig)
    if 'actor_action_0' in rows[0]:
        fig, ax = plt.subplots(figsize=(9,4))
        for i in range(4): ax.plot(t,[r[f'actor_action_{i}'] for r in rows],label=f'Channel {i}')
        ax.set(xlabel='Elapsed time (s)',ylabel='Recorded normalized action',ylim=(-1.05,1.05)); ax.legend(); ax.grid(alpha=.25)
        fig.tight_layout(); fig.savefig(out/'recorded_actions.png',dpi=160); plt.close(fig)


def frames_manifest(path, start, end, fps):
    if not isinstance(fps, int) or not 1 <= fps <= 240:
        raise ValueError('fps must be an integer in [1,240]')
    manifest, digest = read_json(path)
    if not isinstance(manifest,list) or len(manifest)<2:
        raise ValueError('at least two recorded frames required')
    root = path.resolve().parent
    frames, paths = [], set()
    tolerance = 0.01/fps
    for i,item in enumerate(manifest):
        if not isinstance(item,dict) or not isinstance(item.get('path'),str):
            raise ValueError('frame must have a path and timestamp')
        frame = (root/item['path']).resolve(strict=True)
        if not frame.is_relative_to(root) or frame in paths or not frame.is_file():
            raise ValueError('frames must be unique regular files within manifest directory')
        paths.add(frame)
        time = number(item['time_s'],'frame time')
        if i and abs(time-frames[0][0]-i/fps)>tolerance:
            raise ValueError('frame timestamps do not match constant FPS; no interpolation is performed')
        frames.append((time,frame))
    if abs(frames[0][0]-start)>1/fps+tolerance or abs(frames[-1][0]-end)>1/fps+tolerance:
        raise ValueError('frame manifest does not cover the complete recorded trace')
    return frames,digest


def encode_video(frames, fps, out):
    from PIL import Image
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('ffmpeg is required for recorded-frame video')
    from io import BytesIO
    manifest_rows = []
    proc = None
    try:
        for t,path in frames:
            raw = path.read_bytes()
            with Image.open(BytesIO(raw)) as image:
                if getattr(image,'n_frames',1)!=1:
                    raise ValueError('each recorded frame must be a single image')
                rgb = image.convert('RGB')
                if proc is None:
                    size = rgb.size
                    proc = subprocess.Popen([ffmpeg,'-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24',
                        '-s',f'{size[0]}x{size[1]}','-r',str(fps),'-i','pipe:0','-an','-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2',
                        '-c:v','libx264','-pix_fmt','yuv420p',str(out/'camera_recording.mp4')],stdin=subprocess.PIPE)
                if rgb.size != size:
                    raise ValueError('all recorded frames must have identical dimensions')
                proc.stdin.write(rgb.tobytes())
            manifest_rows.append(dict(time_s=t,path=str(path),sha256=hashlib.sha256(raw).hexdigest()))
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError('ffmpeg encoding failed')
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill(); proc.wait()
        if proc is not None and not proc.stdin.closed:
            proc.stdin.close()
    write_csv(out/'frames_used.csv',manifest_rows)
    return dict(frame_count=len(frames),fps=fps,source='supplied recorded images; no simulated camera or inferred Actor inputs')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True); p.add_argument('--trace',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--expected-hz',type=float)
    p.add_argument('--frames-manifest',type=Path); p.add_argument('--fps',type=int,default=20)
    a=p.parse_args(argv)
    config,ch=read_json(a.config); trace,th=read_json(a.trace)
    rows,score=rows_and_metrics(config,trace,a.expected_hz)
    frames,digest=(frames_manifest(a.frames_manifest,rows[0]['time_s'],rows[-1]['time_s'],a.fps) if a.frames_manifest else (None,None))
    a.out.mkdir(parents=True,exist_ok=False)
    write_csv(a.out/'trace.csv',rows)
    plots(config,rows,a.out)
    video=encode_video(frames,a.fps,a.out) if frames else None
    write_new_report(a.out/'metrics.json',dict(schema_version=1,config_sha256=ch,trace_sha256=th,
        frames_manifest_sha256=digest,config=config,metrics=score,video=video,
        scope='offline fixed-reference sampled-data report; not flight safety certification'))
    return 0 if score['pass'] else 1


if __name__=='__main__':
    raise SystemExit(main())
