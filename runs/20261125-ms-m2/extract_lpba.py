"""MS-M2: read-only extraction of the LPBA40 numbers for the MIDL draft's appendix tables (brief runs/20261125-ms-m2/任务书.md, item 5).

Reads (nothing else; no image, no label, no field, no per-pair record):
  D  = /home/rmcfz/seq_vp_tag_results/lpba40_test_v1/eval/decision.json   the LPBA40 decision record; its sha256 must equal
       a0596c5f... (runs/20261122-lpba-result/result.md, header "D"; decision_log line 824), otherwise the script exits.
  LP = runs/20261122-lpba-result/result.md (tracked)                         section 2 "absolute means" table (17-pair means,
       copied there from the result document's own summary script, which is not tracked).

Writes (next to this script; tracked):
  lpba_verdicts.csv   L1 (lpba54) and L2 (lpba56): per comparator the difference CertWarp - comparator (mean, median,
                      bootstrap 95% interval, t interval), pairs with a positive difference, the combined one-sided p
                      (p^c = max(p^B, p^t)) of each class, the bootstrap and t p-values, the Holm step / adjusted p /
                      threshold / rejection of each class, the verdict, and the SDlogJ guard (bootstrap interval, U^B,
                      U^t, max, holds). Exact values from D; no pair name or subject is written.
  lpba_absolute.csv   per configuration: lpba54, lpba56, HD95, official SDlogJ, brain-interior % of cells with centre
                      J < .5 (LP section 2, printed precision), and the Jacobian-only certificate pass count (from D).
                      The differences arm - CertWarp of the LP values are checked against D's L3 means (HD95, official
                      SDlogJ, J < .5) and L1/L2 means (lpba54, lpba56) to the printed precision.
  extract_lpba.out    the run log: sha256 of D, LP and both outputs, and the checks.

Usage (from the repository root):  python -I -B runs/20261125-ms-m2/extract_lpba.py
"""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
D_PATH = Path('/home/rmcfz/seq_vp_tag_results/lpba40_test_v1/eval/decision.json')
D_SHA256 = 'a0596c5fd5d7b74bc4ab606627797ea50042c0741a864b83752b263e78766cfe'
LP_PATH = ROOT/'runs/20261122-lpba-result/result.md'
ARMS = ('configc', 'ants_s', 'fireants_greedy', 'fireants_syn', 'convexadam_v4seg')       # the main-family order (D L1.order)
VERDICT_EN = {'优于': 'superior', '劣于': 'inferior', '相当': 'equivalent', '无法下结论': 'inconclusive'}
LP_ROWS = {'方法': 'method', 'configc': 'configc', 'ants_s': 'ants_s', 'fireants_greedy': 'fireants_greedy', 'fireants_syn': 'fireants_syn',
           'convexadam_v4seg': 'convexadam_v4seg', '恒等': 'identity'}

log = []


def say(*parts):
    line = ' '.join(str(p) for p in parts)
    log.append(line)
    print(line)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number(cell):
    """'**.6747**' -> 0.6747; '−1.580' -> -1.58 (U+2212)."""
    s = cell.replace('*', '').replace('−', '-').strip()
    return float(s)


def verdicts(d):
    rows = []
    for family in ('L1', 'L2'):
        block = d[family]
        if tuple(block['order']) != ARMS:
            raise SystemExit(f'{family}: order {block["order"]} is not the main-family order')
        for arm in ARMS:
            a = block['arms'][arm]
            if a['n'] != 17 or a['not_judged'] or a['imputed_method'] or a['imputed_arm']:
                raise SystemExit(f'{family} {arm}: n {a["n"]}, not_judged {a["not_judged"]}, imputed {a["imputed_method"]}/{a["imputed_arm"]}')
            for k in ('sup', 'inf', 'eq'):
                if a['p'][k] != max(a['p_boot'][k], a['p_t'][k]):
                    raise SystemExit(f'{family} {arm} {k}: p {a["p"][k]} != max(p_boot, p_t)')
            g = a['sdlogj_guard']
            if g['upper'] != max(g['upper_boot'], g['upper_t']) or g['holds'] != (g['upper'] < g['bound']):
                raise SystemExit(f'{family} {arm}: guard record inconsistent')
            rejected = a['rejected_classes']
            row = dict(family_test=family, endpoint=block['endpoint'], arm=arm, n=a['n'], mean_diff=a['mean'], median_diff=a['median'],
                       ci95_lo=a['interval'][0], ci95_hi=a['interval'][1], t95_lo=a['t_interval'][0], t95_hi=a['t_interval'][1], wins=a['wins'],
                       wilcoxon_p=a['wilcoxon_p'])
            for k in ('sup', 'inf', 'eq'):
                h = a['holm'][k]
                row.update({f'p_{k}': a['p'][k], f'p_boot_{k}': a['p_boot'][k], f'p_t_{k}': a['p_t'][k], f'p_boot_{k}_at_floor': a['p_boot'][k] == 1/(d['B']+1),
                            f'holm_{k}_step': h['step'], f'holm_{k}_adjusted': h['adjusted'], f'holm_{k}_threshold': h['threshold'], f'holm_{k}_rejected': h['rejected']})
            row.update(rejected_classes='+'.join(rejected), verdict=a['verdict'], verdict_en=VERDICT_EN[a['verdict']],
                       guard_bound=g['bound'], guard_mean=g['mean'], guard_lo=g['interval'][0], guard_hi=g['interval'][1],
                       guard_upper_boot=g['upper_boot'], guard_upper_t=g['upper_t'], guard_upper=g['upper'], guard_holds=g['holds'],
                       B=d['B'], seed=d['seed'], source=f'decision.json sha256 {D_SHA256}')
            rows.append(row)
            say(f'{family} {arm}: mean {a["mean"]:+.4f} [{a["interval"][0]:+.4f}, {a["interval"][1]:+.4f}] wins {a["wins"]}/17;',
                'adjusted p sup/inf/eq', '/'.join(f'{a["holm"][k]["adjusted"]:.3g}' for k in ('sup', 'inf', 'eq')),
                f'; verdict {VERDICT_EN[a["verdict"]]}; guard U {g["upper"]:.4f} holds {g["holds"]}')
    return rows


def absolute(d):
    """LP section 2 table (17-pair means) -> rows; checked against D."""
    text = LP_PATH.read_text(encoding='utf-8')
    start = text.index('## 2. 各臂的绝对值')
    lines = [ln for ln in text[start:].splitlines() if ln.startswith('|')]
    split = lambda ln: [c.strip() for c in re.split(r'(?<!\\)\|', ln.strip().strip('|'))]      # '\|' inside a cell is not a separator
    header = split(lines[0])
    expect = ['臂', 'lpba54', 'lpba56', '官方 Dice', 'DSC30', 'HD95', '官方 SDlogJ', '脑内 SDlogJ', '脑内 J < .5（%）']
    if header[:len(expect)] != expect or header[-1] != 'BL1 证书通过':
        raise SystemExit(f'LP section 2: unexpected header {header}')
    out = {}
    for ln in lines[2:]:
        cells = split(ln)
        if len(cells) != len(header):
            break                                              # the next table (intervals) has fewer columns
        first = cells[0].replace('*', '').split()[0]
        key = LP_ROWS.get('恒等' if first.startswith('恒等') else first)      # exact names ('ants_s' is a substring of 'fireants_syn')
        if key in out:
            raise SystemExit(f'LP section 2: row {key} twice')
        if key is None:
            raise SystemExit(f'LP section 2: unknown row {cells[0]}')
        out[key] = dict(lpba54=number(cells[1]), lpba56=number(cells[2]), dice_official=number(cells[3]), hd95=number(cells[5]),
                        sdlogj_official=number(cells[6]), pct_J_lt_half_brain=number(cells[8]))
    if set(out) != set(LP_ROWS.values()):
        raise SystemExit(f'LP section 2: rows {sorted(out)}')
    # checks against D (to the printed precision of LP)
    ident = d['L3']['identity']['endpoints']
    for k in ('lpba54', 'lpba56'):
        if abs(out['identity'][k]-ident[k]['mean']) > 5e-5:
            raise SystemExit(f'identity {k}: LP {out["identity"][k]} vs D {ident[k]["mean"]}')
    m = out['method']
    for arm in ARMS:
        r = out[arm]
        for fam, k in (('L1', 'lpba54'), ('L2', 'lpba56')):
            dd = d[fam]['arms'][arm]['mean']                    # method - arm
            if abs((m[k]-r[k])-dd) > 1e-4+1e-12:
                raise SystemExit(f'{arm} {k}: LP difference {m[k]-r[k]:+.4f} vs D {dd:+.6f}')
        for k, tol in (('hd95', 1e-3), ('sdlogj_official', 1e-4), ('pct_J_lt_half_brain', 1e-2)):
            e = d['L3']['endpoints'][k][arm]
            dd = e['mean'] if e['written'].startswith('arm - method') else -e['mean']      # D writes 'arm - method (smaller is better)'
            if abs((r[k]-m[k])-dd) > tol+1e-12:
                raise SystemExit(f'{arm} {k}: LP difference {r[k]-m[k]:+.4f} vs D {dd:+.6f} ({e["written"]})')
        e = d['L3']['endpoints']['dice_official'][arm]
        if abs((m['dice_official']-r['dice_official'])-e['mean']) > 1e-4+1e-12 or e['written'] != 'method - arm':
            raise SystemExit(f'{arm} official Dice: LP vs D')
    say('LP section 2 vs D: identity lpba54/lpba56, and for each comparator the differences of lpba54, lpba56, official Dice, HD95,',
        'official SDlogJ and J < .5 agree to the printed precision')
    rows = []
    cert = d['certificates']
    for arm in ('method',)+ARMS:
        c = cert[arm]['jacobian_only_bl1']
        if c['n'] != 17 or c['n_uncertain'] != 0:
            raise SystemExit(f'{arm}: certificate record n {c["n"]}, uncertain {c["n_uncertain"]}')
        r = out[arm]
        rows.append(dict(arm=arm, n=17, lpba54_mean=r['lpba54'], lpba56_mean=r['lpba56'], hd95_mean=r['hd95'], sdlogj_official_mean=r['sdlogj_official'],
                         pct_J_lt_half_brain_mean=r['pct_J_lt_half_brain'], bl1_passed=c['passed'], bl1_n_uncertain=c['n_uncertain'],
                         source_means=f'runs/20261122-lpba-result/result.md section 2 (sha256 {sha256(LP_PATH)})',
                         source_pass=f'decision.json certificates.<arm>.jacobian_only_bl1 (sha256 {D_SHA256})'))
        say(f'{arm}: lpba54 {r["lpba54"]:.4f} lpba56 {r["lpba56"]:.4f} HD95 {r["hd95"]:.3f} SDlogJ {r["sdlogj_official"]:.4f}',
            f'J<.5 {r["pct_J_lt_half_brain"]:.2f}% pass {c["passed"]}/17')
    say(f'identity: lpba54 {out["identity"]["lpba54"]:.4f} lpba56 {out["identity"]["lpba56"]:.4f} (not written to the csv)')
    return rows


def write(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    say(f'wrote {path.relative_to(ROOT)} ({len(rows)} rows) sha256 {sha256(path)}')


def main():
    got = sha256(D_PATH)
    if got != D_SHA256:
        raise SystemExit(f'decision.json sha256 {got} != {D_SHA256}')
    say(f'D {D_PATH} sha256 {got} (as recorded in runs/20261122-lpba-result/result.md and decision_log line 824)')
    say(f'LP {LP_PATH.relative_to(ROOT)} sha256 {sha256(LP_PATH)}')
    d = json.loads(D_PATH.read_text())
    if d['n_used'] != 17 or d['missing_pairs'] or d['B'] != 10000 or d['reading'] != 'decided':
        raise SystemExit('decision.json: n_used, missing_pairs, B or reading unexpected')
    write(HERE/'lpba_verdicts.csv', verdicts(d))
    write(HERE/'lpba_absolute.csv', absolute(d))
    (HERE/'extract_lpba.out').write_text('\n'.join(log)+'\n', encoding='utf-8')


if __name__ == '__main__':
    sys.exit(main())
