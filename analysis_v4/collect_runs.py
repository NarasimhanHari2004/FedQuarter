"""Independent re-analysis from raw run files (manifest/rounds/result). Usage: python -I collect_runs.py SET_2026_ROOT OUT.json"""
import json, sys, glob, os
from pathlib import Path
ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2])
def rd(p): return json.loads(Path(p).read_text())
def norm_method(cfg):
    m = cfg['method']
    if m == 'proposed':
        agg = cfg.get('aggregation', 'auto')
        if cfg.get('no_error_feedback'): return 'gap_noef'
        return 'gap_sample' if agg == 'sample' else 'gap_weighted'
    if m == 'fixed_topk_ef':
        k = cfg['k0']
        if cfg.get('wire_precision') == 'float16': return 'matched_fp16'
        return 'fixed10' if abs(k - 0.1) < 1e-12 else ('fixed3' if abs(k - 0.03) < 1e-12 else 'fixed_matched')
    if m == 'fedavg':
        if cfg.get('wire_precision') == 'int8': return 'int8_2way' if cfg.get('local_steps') == 32 else 'int8_2way_64'
        if cfg.get('uplink_int8') and cfg.get('wire_precision') == 'float32' and cfg.get('local_steps') == 64: return 'fedpaq'   # 32-bit downlink
        if cfg.get('uplink_int8'): return 'int8up_64' if cfg.get('local_steps') == 64 else 'int8up'
        if cfg.get('wire_precision') == 'float16' and cfg.get('local_steps') == 64: return 'fp16_64'
        if cfg.get('wire_precision') == 'float16': return 'fp16'
        if cfg.get('local_steps') == 64: return 'less_frequent'
        if cfg.get('local_steps') == 128 and cfg.get('wire_precision') == 'float32': return 'quarter'   # 4E steps, T/4 rounds
    if m == 'feddst' and cfg.get('cached_masks'): return 'feddst80'
    return m
def record(folder, cohort, stage):
    folder = Path(folder)
    if not (folder / 'result.json').exists(): return None
    m = rd(folder / 'manifest.json'); h = rd(folder / 'rounds.json'); res = rd(folder / 'result.json'); c = m['config']
    d = m['parameter_count']; N = c['num_clients']; active = max(1, int(N * c['participation']))
    method = norm_method(c)
    periods = c['comm_rounds'] * {64: 2, 128: 4}.get(c['local_steps'], 1)
    dense = periods * active * 2 * (24 + 4 * d)
    up = res['setup']['upload_bytes']; down = res['setup']['download_bytes']; curve = []
    for e in h:
        up += e['upload_bytes']; down += e['download_bytes']
        if e['test_accuracy'] is not None: curve.append((e['round'], up + down, 100 * e['test_accuracy']))
    assert up + down == res['total_application_bytes'], folder
    return dict(stage=stage, cohort=cohort, dataset=c['dataset'], method=method, model=c['model'], seed=m['seed'], lr=c['lr'],
                alpha=c['alpha'], participation=c['participation'], num_clients=N, k0=c['k0'], kmin=c['kmin'],
                temperature=c.get('temperature', 1.0), calibration=c.get('calibration', 'all'), rounds=len(h), local_steps=c['local_steps'],
                d=d, dense_horizon=dense, total=up + down, up=up, down=down, setup=res['setup']['upload_bytes'] + res['setup']['download_bytes'],
                final=100 * res['test_accuracy'] if res['test_accuracy'] is not None else None, curve=curve,
                coords=[sum(cl['selected_coordinates'] for cl in e['clients']) / (len(e['clients']) * d) for e in h],
                torch=m.get('torch'), dir=str(folder.relative_to(ROOT)))
rows = []
for f in sorted(glob.glob(str(ROOT / 'strengthened_study/**/runs/*'), recursive=True)):
    st = '/'.join(f.split('strengthened_study/')[1].split('/runs/')[0].split('/'))
    r = record(f, 'historical', st)
    if r: rows.append(r)
for st in ['main', 'availability', 'diagnostics', 'mechanism', 'forensic_followup', 'scale_main']:
    for f in sorted(glob.glob(str(ROOT / 'major_revision' / st / 'runs/*'))):
        r = record(f, 'revision', st)
        if r: rows.append(r)
for f in sorted(glob.glob(str(ROOT / 'major_revision' / 'addendum_main_*' / 'runs/*'))):
    r = record(f, 'addendum', 'main')
    if r: rows.append(r)
for f in sorted(glob.glob(str(ROOT / 'major_revision' / 'addendum_scale' / 'runs/*'))):
    r = record(f, 'addendum', 'scale_main')
    if r: rows.append(r)
# 8-bit comparison (runner v9) and FedAvg seeds 55-56 (runner v8). A stage counts only when every planned job
# has finished (completed or numerical failure); an interrupted stage is left out as a whole.
def finished(stage_dir):
    jobs = rd(stage_dir / 'jobs.json'); idx = rd(stage_dir / 'index.json') if (stage_dir / 'index.json').exists() else []
    return len(idx) == len(jobs) and all(x['status'] in ('completed', 'numerical_failure') for x in idx)
for pattern, stage in [('addendum8_main_*', 'main'), ('addendum_fedavg_seeds', 'main'), ('addendum8_scale', 'scale_main'),
                       ('addendum_rate03', 'rate03'), ('addendum8_rate03', 'rate03'),   # rate sensitivity at 0.3 (grayscale)
                       ('addendumq_main_*', 'main'), ('addendump_main_*', 'main'),     # quarter rounds (v8) and FedPAQ (v9)
                       ('addendumq_scale', 'scale_main'), ('addendumq_rate03', 'rate03')]:
    for stage_dir in sorted((ROOT / 'major_revision').glob(pattern)):
        if not finished(stage_dir):
            print('left out (unfinished stage):', stage_dir.name)
            continue
        for f in sorted(glob.glob(str(stage_dir / 'runs/*'))):
            r = record(f, 'addendum', stage)
            if r: rows.append(r)
OUT.write_text(json.dumps(rows))
import collections
print(len(rows), collections.Counter((r['cohort'], r['stage']) for r in rows))
