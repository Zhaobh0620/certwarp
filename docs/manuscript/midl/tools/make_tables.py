"""Rows of the MIDL draft's tables, printed as LaTeX, from the tracked summary files only (MS-M1).

Reads (all in git; no data root, no result root, no label, no field):
  runs/20261119-hb-result/arms_absolute.csv      per-arm means and counts of the OASIS held-out evaluation (HB section 2, 2.1)
  runs/20261119-hb-result/tet24_described.csv    24-tetrahedra proxy, computed after unsealing (HB revision 4.3)
  runs/20261122-ms-d4/lpba_per_label_delta.csv   LPBA40 per-label means and differences (post hoc; PH section 2)
  runs/20261122-ms-d4/jloc_groups.csv            where the cells with J < .5 lie (post hoc; PH revision 2, section 2.4)

  runs/20261119-hb-result/f1_f2_main_family.csv  differences CertWarp - comparator for the tested family (HB sections 1.1, 1.2)
  runs/20261122-ms-d4/external_arms_cert.csv     certificate against central differences per arm (post hoc; PH revision 3, section 3.1)
  runs/20261122-ms-d4/lpba_label_names.csv, lpba_named_groups_delta.csv   LPBA40 label names and named groups (PH revision 3, section 3.3)
  runs/20261122-ms-d4/timing_main_family.csv     median times of the tested family (post hoc; PH section 4) for Table 4 of Appendix B
                                                 and for the LPBA40 table (MS-M2)
  runs/20261125-ms-m2/lpba_absolute.csv          LPBA40 17-pair means per configuration (LP section 2) and Jacobian-only pass counts
                                                 (decision.json), written by runs/20261125-ms-m2/extract_lpba.py (MS-M2)
  runs/20261125-ms-m2/lpba_verdicts.csv          LPBA40 L1/L2 differences, intervals, p-values, Holm, verdicts and SDlogJ guard, exact
                                                 from decision.json (sha256 a0596c5f...), written by the same script (MS-M2)

Usage (from the repository root):
  python -I -B docs/manuscript/midl/tools/make_tables.py {main|audit|appb|lpba|jloc|names|groups|lpbanum|verdicts-oasis|verdicts-lpba}
The output is pasted between the "generated" markers of sections/results.tex and appendix/*.tex; nothing is written by this script.

Count "failing fields without a central-difference fold" (column No CD): exact pair-level counts from
runs/20261122-ms-d4/external_arms_cert.csv (post hoc revision 3: failed_and_central_diff_zero; of these, with a proven cell
inside the brain mask: failed_central_diff_zero_and_infeasible_in_brain). cd0() also checks them against the bracket that the
per-arm margins of arms_absolute.csv allow (MS-M1 used that bracket while revision 3 was pending: 213 or 214 in total).
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
NAMES = dict(method='CertWarp', convexadam_v4seg='ConvexAdam-Seg', configc='Frozen solver', ants_s='ANTs SyN', fireants_greedy='FireANTs Greedy', fireants_syn='FireANTs SyN',
             ants_so='ANTs SyN, no affine', niftyreg='NiftyReg', deeds='deedsBCV', convexadam='ConvexAdam (MIND)', unigradicon_io='uniGradICON+IO', unigradicon_noio='uniGradICON',
             voxelmorph='VoxelMorph', fireants_greedy_eq='FireANTs Greedy, 90 s', fireants_syn_eq='FireANTs SyN, 90 s', unigradicon_io_eq='uniGradICON+IO, 90 s')
ORDER = tuple(NAMES)
LPBA_PASS = dict(method=17, configc=17, convexadam_v4seg=0, ants_s=2, fireants_greedy=17, fireants_syn=17)          # LP section 2.1, certificate table (hand-copied; LPBA40 has no tracked csv)


def d4(x):
    """.8782 from 0.878167...: four decimals, no leading zero."""
    s = f'{float(x):.4f}'
    return s[1:] if s.startswith('0') else s.replace('-0.', '$-$.')


def signed(x):
    v = float(x)
    return ('+' if v >= 0 else '$-$')+f'{abs(v):.4f}'[1:]


def thousands(n):
    return f'{int(n):,}'.replace(',', '{,}')


def arms():
    rows = {r['arm']: r for r in csv.DictReader(open(ROOT/'runs/20261119-hb-result/arms_absolute.csv'))}
    return rows


def external():
    return {(r['set'], r['arm']): r for r in csv.DictReader(open(ROOT/'runs/20261122-ms-d4/external_arms_cert.csv'))}


def cd0(r, ext=None):
    """(failing fields without a central-difference fold, of these with a proven cell in the brain mask, failing fields): exact, from external_arms_cert.csv."""
    ext = external() if ext is None else ext
    n, failing, cd_pairs = int(r['n']), int(r['bl1_pairs_with_infeasible']), int(r['central_det_nonpositive_pairs_gt0'])
    e = ext[('oasis', r['arm'])]
    exact, brain = int(e['failed_and_central_diff_zero']), int(e['failed_central_diff_zero_and_infeasible_in_brain'])
    if int(e['bl1_failed']) != failing or not max(0, failing-cd_pairs) <= exact <= min(failing, n-cd_pairs) or brain > exact:
        raise SystemExit(f"{r['arm']}: external_arms_cert.csv and arms_absolute.csv disagree")
    return exact, brain, failing


def main():
    """Table 1 of the body: all 16 arms; accuracy, SDlogJ, J < .5, certificate pass count, failing fields without a central-difference fold."""
    rows = arms()
    delta = {(r['endpoint'], r['arm']): r['mean_diff'] for r in csv.DictReader(open(ROOT/'runs/20261119-hb-result/f1_f2_main_family.csv'))}
    for arm in ORDER:
        r = rows[arm]
        exact, _, failing = cd0(r)
        cd = '--' if failing == 0 else f'{exact}/{failing}'
        d35 = signed(delta[('seg35', arm)]) if ('seg35', arm) in delta else ''
        d4_ = signed(delta[('seg4', arm)]) if ('seg4', arm) in delta else ''
        name = '\\textbf{CertWarp}' if arm == 'method' else NAMES[arm]
        print(f"{name} & {d4(r['seg35_mean'])} & {d4(r['seg4_mean'])} & {d35} & {d4_} & {d4(r['sdlogj_official_mean'])} & {float(r['pct_J_lt_half_brain_mean']):.2f} & {r['bl1_passed']}/50 & {cd} \\\\")
        if arm == 'fireants_syn':
            print('\\midrule')
    r = rows['identity']
    print('\\midrule')
    print(f"Unregistered & {d4(r['seg35_mean'])} & {d4(r['seg4_mean'])} &  &  & .0000 & 0.00 & -- & -- \\\\")


def audit():
    """Appendix B, audit table: pass count, proven cells, failing fields without a central-difference fold, of these with a proven cell in the brain, CD voxels, tet24 pairs, boundary displacement."""
    rows = arms()
    tet = {r['arm']: r for r in csv.DictReader(open(ROOT/'runs/20261119-hb-result/tet24_described.csv')) if r['scheme'] == 'tet24'}
    total = [0, 0, 0]
    for arm in ORDER:
        r = rows[arm]
        exact, brain, failing = cd0(r)
        if arm not in ('method', 'configc'):
            total = [total[0]+exact, total[1]+brain, total[2]+failing]
        cd, br = ('--', '--') if failing == 0 else (f'{exact}/{failing}', str(brain))
        face = float(r['faces_max_abs_u_mm_max'])
        print(f"{NAMES[arm]} & {r['bl1_passed']}/50 & {thousands(r['bl1_n_infeasible_sum'])} & {cd} & {br} & {thousands(r['central_det_nonpositive_sum'])} & {tet[arm]['pairs_with_nonpositive_cells']}/50 & {'0' if face == 0 else f'{face:.2f}'} \\\\")
        if arm in ('fireants_syn',):
            print('\\midrule')
    print(f'% external arms: failing {total[2]}, without a central-difference fold {total[0]}, of these with a proven cell in the brain {total[1]}')


TIME_QUANTITY = dict(method='task clock line.json seconds_total', configc='result.json utc_end - utc_start', ants_s='method.seconds_registration',
                     fireants_greedy='method.seconds_registration', fireants_syn='method.seconds_registration', convexadam_v4seg='method.seconds_registration')
TIME_FORMAT = dict(method='.1f', configc='.0f', ants_s='.1f')                 # the other tested arms: two decimals
# Median cold registration time (s) of the ten descriptive configurations: hand-copied from runs/20261119-hb-result/result.md, section 5,
# column "配准（冷）" (no tracked csv holds them; MS-M1 review, minor 12).
TIME_DESCRIPTIVE = dict(ants_so='169.1', niftyreg='13.12', deeds='14.76', convexadam='1.29', unigradicon_io='36.40', unigradicon_noio='2.36',
                        voxelmorph='3.48', fireants_greedy_eq='3.55', fireants_syn_eq='12.59', unigradicon_io_eq='85.32')


def appb():
    """Appendix B, Table 4: seg35, seg4, HD95, official SDlogJ, J < .5 and the median time per pair (tested family: timing_main_family.csv; descriptive: TIME_DESCRIPTIVE)."""
    rows = arms()
    timing = [r for r in csv.DictReader(open(ROOT/'runs/20261122-ms-d4/timing_main_family.csv')) if r['set'] == 'oasis']
    for arm in ORDER:
        r = rows[arm]
        if arm in TIME_QUANTITY:
            hit = [t for t in timing if t['arm'] == arm and t['quantity'].startswith(TIME_QUANTITY[arm])]
            if len(hit) != 1:
                raise SystemExit(f'{arm}: {len(hit)} timing rows')
            time = format(float(hit[0]['median']), TIME_FORMAT.get(arm, '.2f'))
        else:
            time = TIME_DESCRIPTIVE[arm]
        print(f"{NAMES[arm]} & {d4(r['seg35_mean'])} & {d4(r['seg4_mean'])} & {float(r['hd95_mean']):.3f} & {d4(r['sdlogj_official_mean'])} & {float(r['pct_J_lt_half_brain_mean']):.2f} & {time} \\\\")
        if arm == 'fireants_syn':
            print('\\midrule')


def lpba():
    rows = list(csv.DictReader(open(ROOT/'runs/20261122-ms-d4/lpba_per_label_delta.csv')))
    for r in rows:
        cells = [r['label_id'], d4(r['identity_mean']), d4(r['method_mean'])]
        for arm in ('configc', 'ants_s', 'fireants_greedy', 'fireants_syn', 'convexadam_v4seg'):
            cells.append(signed(r[f'delta_mean_{arm}'])+f" ({r[f'wins_of_17_{arm}']})")
        print(' & '.join(cells)+' \\\\')


def jloc():
    for r in csv.DictReader(open(ROOT/'runs/20261122-ms-d4/jloc_groups.csv')):
        pct = lambda k: f"{100*float(r[k]):.1f}"
        print(f"{r['set']} & {r['group']} & {pct('share_of_cells_median')} & {pct('share_of_J_lt_half_median')} ({pct('share_min')}--{pct('share_max')}) & {pct('rate_J_lt_half_median')} & {float(r['enrichment_median']):.2f} ({float(r['enrichment_min']):.2f}--{float(r['enrichment_max']):.2f}) \\\\")


def names():
    """LPBA40 label names, one row per structure: ids left / right, name."""
    rows = list(csv.DictReader(open(ROOT/'runs/20261122-ms-d4/lpba_label_names.csv')))
    seen = {}
    for r in rows:
        seen.setdefault(r['structure'], []).append(r['label_id'])
    for structure, ids in seen.items():
        print(f"{' / '.join(ids)} & {structure} \\\\")


def groups():
    """LPBA40 named groups: n labels, CertWarp mean, difference to each comparator with the number of pairs (of 17) in which CertWarp was higher."""
    pick = {'ids 21-92': '21--92', 'insular cortex + cingulate gyrus (101-122)': '101--122', 'caudate + putamen + hippocampus (161-166)': '161--166',
            'caudate (161, 162)': '161, 162', 'putamen (163, 164)': '163, 164', 'hippocampus (165, 166)': '165, 166'}      # the names are in the table's caption (width)
    rows = {r['label_or_group']: r for r in csv.DictReader(open(ROOT/'runs/20261122-ms-d4/lpba_named_groups_delta.csv'))}
    for key, name in pick.items():
        r = rows[key]
        cells = [name, r['n_labels'], d4(r['method_mean'])]
        for arm in ('configc', 'ants_s', 'fireants_greedy', 'fireants_syn', 'convexadam_v4seg'):
            cells.append(signed(r[f'delta_mean_{arm}'])+f" ({r[f'wins_of_17_{arm}']})")
        print(' & '.join(cells)+' \\\\')


TESTED = ('method', 'convexadam_v4seg', 'configc', 'ants_s', 'fireants_greedy', 'fireants_syn')          # row order of Table 1 and of Table 4
MAIN = ('configc', 'ants_s', 'fireants_greedy', 'fireants_syn', 'convexadam_v4seg')                       # main-family order: Holm ties (HB 1.1, LP 1.1)
VERDICT_EN = {'优于': 'superior', '劣于': 'inferior', '相当': 'equivalent', '无法下结论': 'inconclusive'}


# LPBA40 median times as printed in PH section 4 (and Table 17 of Appendix F, label tab:times), rounded there from the unrounded medians.
# timing_main_family.csv holds the medians rounded to three decimals, and rounding 3.805 (FireANTs Greedy) again to two
# decimals would give 3.81 instead of PH's 3.80; so the printed value is PH's, checked to lie within the csv value's rounding.
TIME_LPBA_PH4 = dict(method='101.2', configc='122', ants_s='171.5', fireants_greedy='3.80', fireants_syn='3.75', convexadam_v4seg='3.73')


def lpbanum():
    """Appendix B, LPBA40 table (MS-M2): lpba54, lpba56, HD95, official SDlogJ, J < .5, Jacobian-only passes, median time per pair."""
    rows = {r['arm']: r for r in csv.DictReader(open(ROOT/'runs/20261125-ms-m2/lpba_absolute.csv'))}
    timing = [r for r in csv.DictReader(open(ROOT/'runs/20261122-ms-d4/timing_main_family.csv')) if r['set'] == 'lpba']
    for arm in TESTED:
        r = rows[arm]
        if int(r['bl1_passed']) != LPBA_PASS[arm]:
            raise SystemExit(f'{arm}: pass count {r["bl1_passed"]} != LP section 2.1 {LPBA_PASS[arm]}')
        hit = [t for t in timing if t['arm'] == arm and t['quantity'].startswith(TIME_QUANTITY[arm])]
        if len(hit) != 1:
            raise SystemExit(f'{arm}: {len(hit)} timing rows')
        time, csv_median = TIME_LPBA_PH4[arm], float(hit[0]['median'])
        half = .5*10**-(len(time.split('.')[1]) if '.' in time else 0)
        if not abs(csv_median-float(time)) <= half+.0005+1e-9:
            raise SystemExit(f'{arm}: PH section 4 time {time} incompatible with the csv median {csv_median}')
        print(f"{NAMES[arm]} & {d4(r['lpba54_mean'])} & {d4(r['lpba56_mean'])} & {float(r['hd95_mean']):.3f} & {d4(r['sdlogj_official_mean'])} & {float(r['pct_J_lt_half_brain_mean']):.2f} & {r['bl1_passed']}/17 & {time} \\\\")


def holm(p, m=5):
    """Holm-adjusted p per arm from raw one-sided p; ties in the main-family order (the decision code's rule)."""
    out, run = {}, 0.
    for j, arm in enumerate(sorted(MAIN, key=lambda a: (p[a], MAIN.index(a)))):
        run = max(run, min(1., (m-j)*p[arm]))
        out[arm] = run
    return out


def fmt_p(adjusted, at_floor):
    """Adjusted p: '1', '.684', '.00098'; a dagger if the hypothesis's own raw p is the bootstrap p at its floor 1/(B+1)
    (MS-M2b, diff review m6: read from the record instead of matching the adjusted value against k times the floor)."""
    if adjusted >= 1:
        return '1'
    s = (f'{adjusted:.3f}' if adjusted >= .01 else f'{adjusted:.2g}').lstrip('0')
    return s+('$^\\dagger$' if at_floor else '')


def verdict_rows(blocks):
    """blocks: [(heading, {arm: dict(mean, lo, hi, wins, n, adj (sup, inf, eq), floor (sup, inf, eq), verdict, guard)})]."""
    for heading, arms_ in blocks:
        print(f'\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{heading}}}}} \\\\')
        for arm in MAIN:
            a = arms_[arm]
            ps = ' & '.join(fmt_p(a['adj'][k], a['floor'][k]) for k in ('sup', 'inf', 'eq'))
            print(f"{NAMES[arm]} & {signed(a['mean'])} & [{signed(a['lo'])}, {signed(a['hi'])}] & {a['wins']}/{a['n']} & {ps} & {a['verdict']} & {signed(a['guard'])} \\\\")


def verdicts_oasis():
    """Appendix B, OASIS verdict table (MS-M2) from f1_f2_main_family.csv. The csv records the Holm-adjusted p of superiority
    only; the adjusted p of inferiority and equivalence are recomputed here from the recorded raw p (all 1.0), and the
    recomputed superiority values must equal the recorded ones."""
    rows = list(csv.DictReader(open(ROOT/'runs/20261119-hb-result/f1_f2_main_family.csv')))
    blocks = []
    for test, endpoint, heading in (('F1', 'seg35', 'OASIS, seg35 (F1), 50 pairs'), ('F2', 'seg4', 'OASIS, seg4 (F2), 50 pairs')):
        rs = {r['arm']: r for r in rows if r['family_test'] == test and r['endpoint'] == endpoint}
        draws = {int(r['draws']) for r in rs.values()}
        if len(draws) != 1:
            raise SystemExit(f'{test}: draws {draws}')
        adj = {k: holm({a: float(rs[a][f'p_{k}']) for a in MAIN}) for k in ('sup', 'inf', 'eq')}
        arms_ = {}
        for arm in MAIN:
            r = rs[arm]
            if abs(adj['sup'][arm]-float(r['holm_sup_adjusted'])) > 1e-15 or int(r['holm_sup_step']) != sorted(MAIN, key=lambda a: (float(rs[a]['p_sup']), MAIN.index(a))).index(arm)+1:
                raise SystemExit(f'{test} {arm}: recomputed Holm differs from the record')
            for k in ('sup', 'eq', 'inf'):                      # Holm rejects a hypothesis iff its adjusted p is at most alpha (.025)
                if (adj[k][arm] <= .025) != (r[f'holm_{k}_rejected'] == 'True'):
                    raise SystemExit(f'{test} {arm} {k}: rejection record inconsistent')
            arms_[arm] = dict(mean=float(r['mean_diff']), lo=float(r['ci95_lo']), hi=float(r['ci95_hi']), wins=r['wins'], n=r['n'],
                              adj={k: adj[k][arm] for k in ('sup', 'inf', 'eq')}, verdict=VERDICT_EN[r['verdict']], guard=float(r['guard_upper']),
                              # OASIS p-values are bootstrap only (HB section 1); the csv has no at-floor column, so the floor is read off the raw p and draws
                              floor={k: float(r[f'p_{k}']) == 1/(int(r['draws'])+1) for k in ('sup', 'inf', 'eq')})
        blocks.append((heading, arms_))
    verdict_rows(blocks)


def verdicts_lpba():
    """Appendix B, LPBA40 verdict table (MS-M2) from lpba_verdicts.csv (exact values of decision.json); the Holm-adjusted p
    of all three classes are recorded there and are checked here against a recomputation from the recorded p^c."""
    rows = list(csv.DictReader(open(ROOT/'runs/20261125-ms-m2/lpba_verdicts.csv')))
    blocks = []
    for test, endpoint, heading in (('L1', 'lpba54', 'LPBA40, lpba54 (L1), 17 pairs'), ('L2', 'lpba56', 'LPBA40, lpba56 (L2), 17 pairs')):
        rs = {r['arm']: r for r in rows if r['family_test'] == test and r['endpoint'] == endpoint}
        adj = {k: holm({a: float(rs[a][f'p_{k}']) for a in MAIN}) for k in ('sup', 'inf', 'eq')}
        arms_ = {}
        for arm in MAIN:
            r = rs[arm]
            for k in ('sup', 'inf', 'eq'):
                if abs(adj[k][arm]-float(r[f'holm_{k}_adjusted'])) > 1e-15 or (adj[k][arm] <= .025) != (r[f'holm_{k}_rejected'] == 'True'):
                    raise SystemExit(f'{test} {arm} {k}: recomputed Holm {adj[k][arm]} != recorded {r[f"holm_{k}_adjusted"]}')
            arms_[arm] = dict(mean=float(r['mean_diff']), lo=float(r['ci95_lo']), hi=float(r['ci95_hi']), wins=r['wins'], n=r['n'],
                              adj={k: float(r[f'holm_{k}_adjusted']) for k in ('sup', 'inf', 'eq')}, verdict=r['verdict_en'], guard=float(r['guard_upper']),
                              # p^c = max(p^B, p^t): at the floor only if the bootstrap p is at its floor (recorded) and is the larger one
                              floor={k: r[f'p_boot_{k}_at_floor'] == 'True' and float(r[f'p_{k}']) == float(r[f'p_boot_{k}']) for k in ('sup', 'inf', 'eq')})
        blocks.append((heading, arms_))
    verdict_rows(blocks)


if __name__ == '__main__':
    dict(main=main, audit=audit, appb=appb, lpba=lpba, jloc=jloc, names=names, groups=groups, lpbanum=lpbanum,
         **{'verdicts-oasis': verdicts_oasis, 'verdicts-lpba': verdicts_lpba})[sys.argv[1]]()
