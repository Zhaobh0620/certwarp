"""RP4 summary: one row per pair per repetition (R1 = HS's own repair under hs_v1, read only; R2, R3 under rp4_v1), and the aggregates of plan.md's descriptive reading.  Reads JSON records only; no field, no label.

    python3 runs/20261125-rp4/summarize_rp4.py [--out-dir runs/20261125-rp4]
writes rp4_rows.csv and rp4_summary.json.  A repetition with a pair that did not pass, or without metrics, gets no Dice mean ("含失败对的均值不算"); its counts are still given.
The counts of runs are read from each run's queue_done.json (the queue's own record: rc, state) and metrics_error.json (an evaluation that failed), not only from repair.json (the lead's quick review, minor item).
"""
import argparse
import csv
import json
from pathlib import Path
import statistics

RESULTS = Path('/home/rmcfz/seq_vp_tag_results')
ROOTS = {1: RESULTS/'hs_v1', 2: RESULTS/'rp4_v1/r2', 3: RESULTS/'rp4_v1/r3'}
PAIRS = tuple(f'{n:04d}-{n+1:04d}' for n in range(438, 457))
FIRST5 = PAIRS[:5]
QUEUE_OK = {1: 'certified', 2: 'ok', 3: 'ok'}  # HS's queue writes the repair's state (run_fl); RP4's queue writes ok / failed (the child's rc, its records, its code check)
ENV_KEYS = ('python', 'numpy', 'torch', 'cuda', 'device')
COLUMNS = ('rep', 'pair', 'run_id', 'queue_state', 'queue_rc', 'metrics_error', 'status', 'passed', 'wall_hit', 'n_rounds', 'inner_iterations', 'inner_stops', 'n_located', 'seconds_repair', 'seconds_total', 'unit_seconds',
           'repair_min_jd_lower_bound', 'eval_accepted_alpha', 'eval_status_at_1', 'eval_min_jd_lower_bound', 'seg35', 'seg4', 'sdlogj_official', 'attempt_sha256', 'repaired_u_sha256', 'source_field_sha256', 'code_sha',
           *(f'env_{k}' for k in ENV_KEYS))


def read(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None


def run_dir(rep, pair):
    tier = 'c600' if pair in FIRST5 else 'rest600'
    return ROOTS[rep]/'runs'/f'RSHx24_{tier}'/pair


def row(rep, pair):
    d = run_dir(rep, pair)
    r, m, q = read(d/'repair.json'), read(d/'repair_metrics.json'), read(d/'queue_done.json')
    out = dict(rep=f'R{rep}', pair=pair, queue_state=(q or {}).get('state'), queue_rc=(q or {}).get('rc'), metrics_error=(d/'metrics_error.json').is_file())
    if r is None:
        return dict(out, status='no_record' if not d.exists() else 'no_repair_json')
    rounds = r.get('rounds') or []
    after = (m or {}).get('after') or {}
    cert = after.get('certificate') or {}
    attempts = cert.get('attempts') or [{}]
    metrics = after.get('metrics') or {}
    env = r.get('env') or {}
    out.update(run_id=r.get('run_id'), status=r.get('status'), passed=r.get('passed'), wall_hit=r.get('wall_hit'), n_rounds=len(rounds),
               inner_iterations=';'.join(str((x.get('inner') or {}).get('iterations')) for x in rounds), inner_stops=';'.join(str((x.get('inner') or {}).get('stop')) for x in rounds), n_located=r.get('n_located'),
               seconds_repair=r.get('seconds_repair'), seconds_total=r.get('seconds_total'), unit_seconds=(q or {}).get('unit_seconds'), repair_min_jd_lower_bound=(r.get('certificate') or {}).get('min_jd_lower_bound'),
               eval_accepted_alpha=cert.get('accepted_alpha'), eval_status_at_1=cert.get('status_at_1'), eval_min_jd_lower_bound=attempts[0].get('min_jd_lower_bound'),
               seg35=metrics.get('seg35'), seg4=metrics.get('seg4'), sdlogj_official=metrics.get('sdlogj_official'), attempt_sha256=(r.get('attempt') or {}).get('sha256'), repaired_u_sha256=(m or {}).get('repaired_u_sha256'),
               source_field_sha256=(r.get('source') or {}).get('field_sha256'), code_sha=r.get('code_sha'), **{f'env_{k}': env.get(k) for k in ENV_KEYS})
    return out


def _stats(values):
    return dict(n=len(values), median=statistics.median(values), max=max(values), min=min(values), sum=sum(values)) if values else None


def summary(rows):
    reps = {}
    for rep in ROOTS:
        mine = [x for x in rows if x['rep'] == f'R{rep}']
        passed = [x for x in mine if x.get('passed') is True and x.get('eval_accepted_alpha') == 1.]
        complete = len(passed) == len(PAIRS) and all(x.get('seg35') is not None for x in passed) and not any(x.get('metrics_error') for x in mine)
        reps[f'R{rep}'] = dict(n_queue_done=sum(x.get('queue_state') is not None for x in mine), n_queue_ok=sum(x.get('queue_state') == QUEUE_OK[rep] and x.get('queue_rc') == 0 for x in mine),
                               n_queue_failed=sum(x.get('queue_state') is not None and not (x.get('queue_state') == QUEUE_OK[rep] and x.get('queue_rc') == 0) for x in mine), n_metrics_error=sum(bool(x.get('metrics_error')) for x in mine),
                               n_records=sum(x.get('run_id') is not None for x in mine), n_status_certified=sum(x.get('status') == 'certified' for x in mine), n_passed_repair=sum(x.get('passed') is True for x in mine),
                               n_eval_certified_at_1=sum(x.get('eval_accepted_alpha') == 1. for x in mine), n_wall_hit=sum(x.get('wall_hit') is True for x in mine), n_failed=sum(x.get('passed') is False for x in mine),
                               n_rounds_hist={str(k): sum(x.get('n_rounds') == k for x in mine) for k in sorted({x.get('n_rounds') for x in mine if x.get('n_rounds') is not None})},
                               seconds_repair=_stats([x['seconds_repair'] for x in mine if x.get('seconds_repair') is not None]), unit_seconds=_stats([x['unit_seconds'] for x in mine if x.get('unit_seconds') is not None]),
                               seg35_mean=statistics.fmean(x['seg35'] for x in passed) if complete else None, seg4_mean=statistics.fmean(x['seg4'] for x in passed) if complete else None,
                               sdlogj_official_mean=statistics.fmean(x['sdlogj_official'] for x in passed) if complete else None,
                               mean_note=None if complete else 'not all 19 pairs passed and were evaluated: no mean (含失败对的均值不算)',
                               env={k: sorted({str(x.get(f'env_{k}')) for x in mine}) for k in ENV_KEYS})
    per_pair = {}
    for pair in PAIRS:
        mine = sorted((x for x in rows if x['pair'] == pair), key=lambda x: x['rep'])
        full = len(mine) == len(ROOTS)
        s35, s4 = [x.get('seg35') for x in mine], [x.get('seg4') for x in mine]
        lb = [x.get('repair_min_jd_lower_bound') for x in mine]
        ok = full and None not in s35 and None not in s4
        per_pair[pair] = dict(seg35=s35, seg4=s4, seg35_range=max(s35)-min(s35) if ok else None, seg4_range=max(s4)-min(s4) if ok else None,
                              n_rounds=[x.get('n_rounds') for x in mine], rounds_changed=len({x.get('n_rounds') for x in mine}) > 1, inner=[x.get('inner_iterations') for x in mine], inner_stops=[x.get('inner_stops') for x in mine],
                              seconds_repair=[x.get('seconds_repair') for x in mine], unit_seconds=[x.get('unit_seconds') for x in mine],
                              min_jd_lower_bound=lb, lower_bound_ratio_max_over_min=(max(lb)/min(lb)) if (full and None not in lb and min(lb) > 0) else None,
                              eval_lower_bound_equals_repair=[x.get('eval_min_jd_lower_bound') == x.get('repair_min_jd_lower_bound') for x in mine],
                              repaired_field_identical_over_three=None if None in [x.get('repaired_u_sha256') for x in mine] else len({x.get('repaired_u_sha256') for x in mine}) == 1,
                              r2_r3_repaired_field_identical=None if None in [x.get('repaired_u_sha256') for x in mine[1:]] else len({x.get('repaired_u_sha256') for x in mine[1:]}) == 1)
    r35 = [v['seg35_range'] for v in per_pair.values() if v['seg35_range'] is not None]
    r4 = [v['seg4_range'] for v in per_pair.values() if v['seg4_range'] is not None]
    ratios = [v['lower_bound_ratio_max_over_min'] for v in per_pair.values() if v['lower_bound_ratio_max_over_min'] is not None]
    def r23(key):
        values = [(v[key][1], v[key][2]) for v in per_pair.values() if len(v[key]) == 3 and None not in v[key][1:]]
        return values
    d35 = [abs(a-b) for a, b in r23('seg35')]
    lb23 = [max(a, b)/min(a, b) for a, b in r23('min_jd_lower_bound') if min(a, b) > 0]
    r2_r3 = dict(rule='R2 against R3 only: the same day, code, driver, unit and environment (R1 ran 19 days earlier in HS\'s own units)',
                 seg35_abs_diff=dict(max=max(d35) if d35 else None, median=statistics.median(d35) if d35 else None), n_pairs_rounds_changed=sum(a != b for a, b in r23('n_rounds')),
                 lower_bound_ratio=dict(max=max(lb23) if lb23 else None, median=statistics.median(lb23) if lb23 else None, n_pairs_equal=sum(r == 1. for r in lb23)))
    return dict(per_rep=reps, per_pair=per_pair, r2_vs_r3=r2_r3,
                seg35_range=dict(n_pairs=len(r35), max=max(r35) if r35 else None, median=statistics.median(r35) if r35 else None),
                seg4_range=dict(n_pairs=len(r4), max=max(r4) if r4 else None, median=statistics.median(r4) if r4 else None),
                n_pairs_rounds_changed=sum(v['rounds_changed'] for v in per_pair.values()),
                lower_bound_ratio=dict(n_pairs=len(ratios), max=max(ratios) if ratios else None, median=statistics.median(ratios) if ratios else None, n_pairs_equal=sum(r == 1. for r in ratios)),
                n_pairs_repaired_field_identical_over_three=sum(v['repaired_field_identical_over_three'] is True for v in per_pair.values()),
                n_pairs_r2_r3_repaired_field_identical=sum(v['r2_r3_repaired_field_identical'] is True for v in per_pair.values()),
                rule='descriptive only (plan.md): no gate, nothing chosen; R1 = hs_v1 read only')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', default=str(Path(__file__).resolve().parent))
    o = p.parse_args()
    rows = [row(rep, pair) for rep in ROOTS for pair in PAIRS]
    out = Path(o.out_dir)
    with open(out/'rp4_rows.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction='raise')
        w.writeheader()
        for x in rows:
            w.writerow({k: x.get(k) for k in COLUMNS})
    s = summary(rows)
    (out/'rp4_summary.json').write_text(json.dumps(s, indent=1)+'\n')
    print(json.dumps({k: v for k, v in s.items() if k != 'per_pair'}, indent=1))


if __name__ == '__main__':
    main()
