"""Check paired wind trials and report common-sample effects by motion family."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile


def load(folder):
    meta = json.loads((folder / 'manifest.json').read_text())
    cfg = meta['config']
    p = cfg['long_range']
    families = cfg['campaign']['families'] + cfg['campaign']['unseen']
    expected = {(model, profile, float(depth), family, slot, start)
                for model in cfg['speed_plan'] for profile in ('native', 'ideal')
                for depth in p[profile] for family in families
                for slot in range(p['samples']) for start in ('matched', 'rest')}
    rows = {}
    with ZipFile(folder / 'batch24_lite.zip') as z:
        if z.testzip():
            raise ValueError('invalid archive')
        for file in [folder/'manifest.json', folder/'paired.csv', folder/'summary.csv',
                     folder/'families.csv', *(folder/f'episodes_{seed}.csv' for seed in p['seeds'])]:
            if z.read(file.name) != file.read_bytes():
                raise ValueError(f'stale archive: {file}')
        for seed in p['seeds']:
            missing = expected.copy()
            with (folder/f'episodes_{seed}.csv').open() as f:
                for r in csv.DictReader(f):
                    key = (r['model'],r['profile'],float(r['depth']),r['family'],int(r['slot']),r['start'])
                    if key not in missing or int(r['seed']) != seed:
                        raise ValueError(f'unexpected or duplicate {seed} {key}')
                    missing.remove(key)
                    rows[seed,key] = r
            if missing:
                raise ValueError(f'missing {len(missing)} rows for {seed}')
    return meta, rows


def paired(left, right):
    if left.keys() != right.keys():
        raise ValueError('mismatched trials')
    groups = defaultdict(list)
    for k, a in left.items():
        b = right[k]
        if any(a[field] != b[field] for field in
               'drag final_drag mass delay_steps gust phase target_max switches'.split()):
            raise ValueError(f'unpaired disturbance draw: {k}')
        for label in ('all', a['family']):
            groups[a['model'],label].append((a,b))
    for (model,label), pairs in sorted(groups.items()):
        common = [(a,b) for a,b in pairs if float(a['success_300']) and float(b['success_300'])]
        out = dict(model=model,family=label,n=len(pairs),common_success=len(common))
        for i, prefix in enumerate(('normal','stress')):
            samples = [x[i] for x in pairs]
            out[prefix+'_fail'] = sum(not float(x['success_300']) for x in samples)
            out[prefix+'_over'] = sum(float(x['over_s'])>0 for x in samples)
            out[prefix+'_peak'] = max(float(x['peak_speed']) for x in samples)
            out[prefix+'_rmse'] = mean(float(x[i]['rmse_300']) for x in common) if common else ''
        out['delta_rmse'] = out['stress_rmse']-out['normal_rmse'] if common else ''
        out['median_delta_acquired_s'] = median(float(b['acquired_s'])-float(a['acquired_s'])
                                               for a,b in common) if common else ''
        yield out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('runs/b24'))
    root = parser.parse_args().root
    a, left = load(root/'holdout')
    b, right = load(root/'stress')
    scales = [m['config'].pop('wind_mps') for m in (a,b)]
    if a != b or scales != [4,8]:
        raise ValueError('unexpected protocol, code or wind scales')
    result = list(paired(left,right))
    path = root/'wind_pairs.csv'
    with path.with_suffix('.tmp').open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    path.with_suffix('.tmp').replace(path)
    print(len(left), 'matched pairs', path)


if __name__ == '__main__':
    main()
