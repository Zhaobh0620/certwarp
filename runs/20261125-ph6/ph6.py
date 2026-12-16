"""PH6 (runs/20261125-ph6/任务书.md): post hoc revision 6 of runs/20261122-ms-d4/posthoc.md.  Descriptive, outside both preregistrations.

    python -I -B ph6.py smoke-a [--out DIR]              development fields only: three external-arm fields of xb_dev_v1 (T7 R/xb_dev_v1.tar) against
                                                         the BL1 records evalspec_v1 made of them
    python -I -B ph6.py smoke-b [--pairs P,P] [--out DIR] development only: hs_v1's pre-repair fields and repairs (restored copy if its sha256 is
                                                         move.tsv's, else T7 R/hs_v1.tar)
    python -I -B ph6.py run-a --released TEXT [--out DIR]   test sets, item A (228 fields); only after the lead's release
    python -I -B ph6.py run-b --released TEXT [--out DIR]   test sets, item B (67 outputs); only after the lead's release
    python -I -B ph6.py regen-a [--out DIR]   item A's summary again from the run's per-field tables (ph6_v1/a_fields_private.csv, a_cells/) and line.json
                                              grids; no field, no T7 member -> ph6_a_v2.out, ph6_a_by_arm_v2.csv
    python -I -B ph6.py regen-b [--out DIR]   item B: the run's summary checked against its per-position table; per-round energies from repair.json;
                                              no field, no T7 member -> ph6_b_v2.out, ph6_b_energy.csv
    python -I -B ph6.py extra-b [--out DIR]   item B: the review's descriptive numbers from ph6_b_energy.csv, ph6_b_by_position.csv and line.json grids
                                              -> ph6_b_extra.out

Reads: JSON records; field members of the T7 packs into memory (sha256 = move.tsv's first).  Never: an image, a label, a segmentation, a brain mask,
anything under data/, a file of LPBA40 S01, S02, S37-S40.  CPU only.  Outputs with identifiers go to /home/rmcfz/seq_vp_tag_results/ph6_v1/ (not in
git); the outputs written next to this script pass the identifier guard first.
"""
import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("NUMBA_NUM_THREADS", "2")           # bayesreg.eval.holdout's command-line default (the evaluation's)

import csv              # noqa: E402
import io               # noqa: E402
import json             # noqa: E402
import re               # noqa: E402
import resource         # noqa: E402
import subprocess       # noqa: E402
import sys              # noqa: E402
import time             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np      # noqa: E402

import ph6_lib as L     # noqa: E402
from bayesreg.eval import cert_eval, metrics  # noqa: E402

RES = L.ROOTS["R"]
HD = L.ROOTS["H"]
PRIVATE = RES+"/ph6_v1"
EVALSPEC = RES+"/evalspec_v1"
HS = RES+"/hs_v1"
SETS = {
    "oasis": dict(name="OASIS hold-out", n=50, decision=RES+"/holdout_B_v1/eval/decision.json", pin="a0dbdcf9",
                  rec=RES+"/holdout_B_v1/eval/v1/pairs/{}.json", line=HD+"/method/{}/output/line.json",
                  cell=HD+"/method/{}", pack_root="H", pack_cell="method/{}", expect_a=213),
    "lpba": dict(name="LPBA40 second test set", n=17, decision=RES+"/lpba40_test_v1/eval/decision.json", pin="a0596c5f",
                 rec=RES+"/lpba40_test_v1/eval/run_1/pairs/{}.json", line=RES+"/lpba40_test_v1/work/method/{}/output/line.json",
                 cell=RES+"/lpba40_test_v1/work/method/{}", pack_root="R", pack_cell="lpba40_test_v1/work/method/{}", expect_a=15),
}
EXTERNAL = ["ants_s", "fireants_greedy", "fireants_syn", "convexadam_v4seg", "ants_so", "niftyreg", "deeds", "convexadam", "unigradicon_io",
            "unigradicon_noio", "voxelmorph", "fireants_greedy_eq", "fireants_syn_eq", "unigradicon_io_eq"]     # posthoc3.py EXTERNAL, same order
MINJ_CSV = REPO+"/runs/20261122-ms-d4/minj_by_position.csv"
BINS = ((0, 0), (1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 10**9))
SMOKE_A_ARMS = ("ants_s", "fireants_greedy", "convexadam_v4seg")
SMOKE_B_PAIRS = ("0438-0439", "0440-0441", "0449-0450")
FIRST5 = ("0438-0439", "0439-0440", "0440-0441", "0441-0442", "0442-0443")

out = []


def P(*a):
    line = " ".join(str(x) for x in a)
    out.append(line)
    print(line, flush=True)


def J(path):
    with open(path) as f:
        return json.load(f)


def g(x):
    return "None" if x is None else f"{x:.4g}"


def quart(xs):
    xs = np.asarray(xs, dtype=float)
    if not xs.size:
        return "n 0"
    q = np.percentile(xs, [0, 25, 50, 75, 100])
    return f"n {xs.size}; min {g(q[0])}; q25 {g(q[1])}; median {g(q[2])}; q75 {g(q[3])}; max {g(q[4])}"


def hist(dist):
    dist = np.asarray(dist)
    return " ".join(f"{lo}{'' if hi == lo else ('+' if hi > 10**8 else f'-{hi}')}:{int(((dist >= lo) & (dist <= hi)).sum())}" for lo, hi in BINS)


def peak_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20


def code_identity():
    head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--", "runs/20261125-ph6", "bayesreg", "jd_curl", "experiments/ef/repair.py"],
                           capture_output=True, text=True).stdout.strip()
    return dict(head=head, dirty=bool(dirty), ph6_py=L.sha256_file(os.path.abspath(__file__)), ph6_lib=L.sha256_file(os.path.join(HERE, "ph6_lib.py")),
                repair_py=L.sha256_file(os.path.join(REPO, "experiments/ef/repair.py")))


def coverage_definition():
    src = open(os.path.join(REPO, "bayesreg/eval/metrics.py")).read().splitlines()
    at = [i+1 for i, s in enumerate(src) if "def central_det(d)" in s]
    crop = [i+1 for i, s in enumerate(src) if "[2:-2, 2:-2, 2:-2]" in s]
    P(f"  coverage: bayesreg/eval/metrics.py central_det (def at line {at}) keeps [2:-2, 2:-2, 2:-2] of the node (voxel) array (lines {crop}); counted nodes 2 <= i <= n-3",
      "on each axis; a cell (lower-corner node (cz, cy, cx), cert_eval.cell_summary's ids) is in coverage iff its 8 nodes are, iff",
      "min(cz, nz-2-cz, cy, ny-2-cy, cx, nx-2-cx) >= 2; that min is the cell's distance to the nearest face in voxels (from its nearest node)")


def write_outputs(files, tokens, target, *, dev=False):
    for name, text in files.items():
        if dev:
            bad = [m for m in re.findall(r"(?<!\d)(\d{4})-(\d{4})(?!\d)|OAS1_(\d{4})", text) for x in m if x and not 438 <= int(x) <= 457]
            if bad or re.search(r"LPBA40_S|(?<![A-Za-z])S\d\d(?!\d)", text):
                sys.exit(f"guard: a non-development identifier in {name}; nothing written")
        elif not L.guard_text(text, tokens):
            sys.exit(f"guard: an identifier in {name}; nothing written")
    os.makedirs(target, exist_ok=True)
    for name, text in files.items():
        with open(os.path.join(target, name), "w") as fh:
            fh.write(text)
    print("written:", ", ".join(sorted(files)), "->", target)


def table(rows):
    b = io.StringIO()
    csv.writer(b, lineterminator="\n").writerows(rows)
    return b.getvalue()


def stop(message, **record):
    """Fail and stop (no retry); the stop record goes to the private directory."""
    os.makedirs(PRIVATE, exist_ok=True)
    path = os.path.join(PRIVATE, f"stop_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json")
    with open(path, "w") as fh:
        json.dump(dict(message=message, **record), fh, indent=1, default=str)
    print("STOP:", message, "| record:", path, flush=True)
    sys.exit(3)


# ---- item A --------------------------------------------------------------------------------------------------------------------------------
CERT_KEYS = ("status", "reason", "min_jd_lower_bound", "n_infeasible", "n_uncertain", "n_fast_cells", "n_fallback_cells", "n_prescreen_cells", "state_hash", "passed")


def one_field_a(packs, root, relpath, grid, ref_field, ref_cert, *, want_central=False):
    """Read, check, certify, locate.  Returns (row, ids, dist, problems)."""
    t0 = time.perf_counter()
    data, digest = packs.read(root, relpath)
    seconds_read = time.perf_counter()-t0
    problems = []
    if digest != ref_field["file_sha256"]:
        problems.append("file sha256")
    d, u = L.disp_to_u(data, grid)
    del data
    if L.array_sha256(d) != ref_field["d_sha256"]:
        problems.append("d sha256")
    central = int((metrics.central_det(d) <= 0).sum()) if want_central else None
    del d
    if L.array_sha256(u) != ref_cert["state_hash"]:
        problems.append("u sha256 vs the record's state_hash")
    t0 = time.perf_counter()
    rec, code, lower = L.certify_bl1_cells(u, grid)
    seconds_cert = time.perf_counter()-t0
    del u, lower
    ids = np.flatnonzero(code == cert_eval.INFEASIBLE)
    n_unc = int((code >= cert_eval.UNCERTAIN).sum())
    del code
    for k in CERT_KEYS:
        if rec[k] != ref_cert[k]:
            problems.append(f"certificate {k}: {rec[k]!r} vs record {ref_cert[k]!r}")
    if not (len(ids) == ref_cert["n_infeasible"] == ref_cert["cells"]["regions"]["all"]["infeasible"]):
        problems.append(f"located cells {len(ids)} vs record n_infeasible {ref_cert['n_infeasible']}")
    if n_unc != ref_cert["n_uncertain"] or rec["cells"]["matches_map"] is not True:
        problems.append("n_uncertain or matches_map")
    dist = L.face_distance(ids, grid)
    n_in = int((dist >= L.CROP).sum())
    row = dict(n_infeasible=len(ids), n_uncertain=n_unc, n_in=n_in, n_out=len(ids)-n_in, min_dist=int(dist.min()) if len(ids) else None,
               max_dist=int(dist.max()) if len(ids) else None, central_det_nonpositive=central, seconds_read=seconds_read, seconds_certificate=seconds_cert,
               lower_bound=rec["min_jd_lower_bound"])
    return row, ids, dist, problems


def smoke_a(args):
    P("== PH6 smoke A (development only): the position-keeping BL1 certificate on three xb_dev_v1 fields of pair 0438-0439 (T7 R/xb_dev_v1.tar)")
    P("   reference: evalspec_v1/bl1_<arm>.json, holdout.certify_field_bl1 of the same u (2026-11-17, brain_nodes all true)")
    P("   code:", json.dumps(code_identity()))
    coverage_definition()
    packs = L.TarPacks()
    rows = [["arm", "n_infeasible", "n_uncertain", "in_coverage", "outside_coverage", "min_face_distance", "max_face_distance", "central_det_nonpositive",
             "seconds_read", "seconds_certificate", "checks"]]
    t_all = time.perf_counter()
    for arm in SMOKE_A_ARMS:
        ref = J(f"{EVALSPEC}/bl1_{arm}.json")
        assert ref["pair"]["stage"] == "stage_L2R_val_v1" and ref["status"] == "complete"
        grid = L.grid_from(ref["grid"])
        assert grid.grid_id == ref["grid_id"]
        path = ref["field"]["path"]
        assert path.startswith(RES+"/xb_dev_v1/work/")
        row, ids, dist, problems = one_field_a(packs, "R", path[len(RES)+1:], grid, ref["field"], ref["certificate"], want_central=True)
        ex, ev = L.brain_answers(row["n_infeasible"], ref["certificate"]["cells"]["regions"]["brain"]["infeasible"], row["n_in"])
        P(f"-- {arm} (dev 0438-0439): certified cells {row['n_infeasible']} (record {ref['certificate']['n_infeasible']}), uncertain {row['n_uncertain']}",
          f"(record {ref['certificate']['n_uncertain']}); lower bound {row['lower_bound']!r} (record {ref['certificate']['min_jd_lower_bound']!r});",
          f"checks {'all equal' if not problems else problems}")
        P(f"   in coverage {row['n_in']}, outside {row['n_out']}; face distance {quart(dist)}; histogram {hist(dist)}")
        P(f"   central_det count <= 0 of the same d (smoke only, this script): {row['central_det_nonpositive']};",
          f"brain answers with this record's all-true mask (exists / all): {ex} / {ev}; seconds read {row['seconds_read']:.1f}, certificate {row['seconds_certificate']:.1f}")
        rows.append([arm, row["n_infeasible"], row["n_uncertain"], row["n_in"], row["n_out"], row["min_dist"], row["max_dist"], row["central_det_nonpositive"],
                     f"{row['seconds_read']:.2f}", f"{row['seconds_certificate']:.2f}", "ok" if not problems else ";".join(problems)])
        if problems:
            stop("smoke A: a check failed", arm=arm, problems=problems)
    packs.close()
    P(f"\ntotal seconds {time.perf_counter()-t_all:.0f}; peak RSS GiB {peak_gib():.2f}; numba threads {os.environ.get('NUMBA_NUM_THREADS')}")
    write_outputs({"smoke_a.out": "\n".join(out)+"\n", "smoke_a.csv": table(rows)}, (), args.out or HERE, dev=True)


def positions(key):
    S = SETS[key]
    if L.sha256_file(S["decision"])[:8] != S["pin"]:
        sys.exit("pin mismatch")
    pairs = [e["pair"] for e in sorted(J(S["decision"])["positions"], key=lambda e: e["position"])]
    assert len(pairs) == S["n"]
    if key == "lpba":
        assert not any(re.search(r"S(01|02|37|38|39|40)(?!\d)", p) for p in pairs), "an LPBA pair outside the test list"
    return pairs


def pack_path(path):
    for root, base in (("H", HD), ("R", RES)):
        if path.startswith(base+"/"):
            return root, path[len(base)+1:]
    raise ValueError("a field path outside both roots")


A_COLS = ["set", "arm", "position", "n_infeasible", "n_uncertain", "brain_infeasible", "in_coverage", "outside_coverage", "min_face_distance",
          "exists_brain_and_coverage", "all_brain_in_coverage"]
BIN_COLS = [f"cells_dist_{lo}" + ("" if lo == hi else ("+" if hi > 10**8 else f"_{hi}")) for lo, hi in BINS]
BY_ARM_COLS = ["set", "arm", "fields", "fields_some_in", "fields_all_in", "fields_none_in", "cells_total", "cells_in", "cells_out", "fields_brain_gt0",
               "cells_brain", "exists_yes", "exists_no", "exists_undetermined", "all_yes", "all_no", "all_undetermined", "all_na", "dist_min", "dist_q25",
               "dist_median", "dist_q75", "dist_max", "field_min_dist_min", "field_min_dist_median"]+BIN_COLS
A_ADDITIVE = ["fields", "fields_some_in", "fields_all_in", "fields_none_in", "cells_total", "cells_in", "cells_out", "fields_brain_gt0", "cells_brain",
              "exists_yes", "exists_no", "exists_undetermined", "all_yes", "all_no", "all_undetermined", "all_na"]+BIN_COLS


def aggregate_a(rows, dists, sets=("oasis", "lpba"), arms=None):
    """Item A's summary from the per-field rows (dicts keyed by A_COLS) and the per-cell face distances {(set, arm, position): array}.
    Every number is read by column name (the formal run of 2026-11-25 indexed a list one column off; its ph6_a.out / ph6_a_by_arm.csv keep that error).
    Returns (lines, by_arm) with by_arm[0] = BY_ARM_COLS; one row per (set, arm), one TOTAL per set and a 'both' TOTAL."""
    arms = EXTERNAL if arms is None else arms
    for r in rows:
        d = dists[(r["set"], r["arm"], r["position"])]
        if not (len(d) == r["n_infeasible"] == r["in_coverage"]+r["outside_coverage"] and int((d >= L.CROP).sum()) == r["in_coverage"]
                and (not len(d) or int(d.min()) == r["min_face_distance"])):
            raise ValueError(f"per-field row and distances disagree: {r['set']} {r['arm']} position {r['position']}")
    lines = ["  per configuration: fields | with >= 1 certified cell in coverage | all in coverage | none in coverage | certified cells: all / in coverage /"
             " out of coverage | fields with certified cells in the brain mask (record) / those cells | exists brain & coverage yes / no / undetermined |"
             " all certified brain cells in coverage yes / no / undetermined (n/a)"]
    by_arm = [BY_ARM_COLS]
    groups = [(k, a) for k in sets for a in arms]+[(k, "TOTAL") for k in sets]+[("both", "TOTAL")]
    for key, arm in groups:
        sel = [r for r in rows if (key == "both" or r["set"] == key) and (arm == "TOTAL" or r["arm"] == arm)]
        if not sel:
            continue
        dd = np.concatenate([dists[(r["set"], r["arm"], r["position"])] for r in sel])
        fmin = [r["min_face_distance"] for r in sel]

        def n(pred):
            return sum(1 for r in sel if pred(r))
        v = dict(set=key, arm=arm, fields=len(sel), fields_some_in=n(lambda r: r["in_coverage"] > 0), fields_all_in=n(lambda r: r["outside_coverage"] == 0),
                 fields_none_in=n(lambda r: r["in_coverage"] == 0), cells_total=sum(r["n_infeasible"] for r in sel), cells_in=sum(r["in_coverage"] for r in sel),
                 cells_out=sum(r["outside_coverage"] for r in sel), fields_brain_gt0=n(lambda r: r["brain_infeasible"] > 0),
                 cells_brain=sum(r["brain_infeasible"] for r in sel))
        for val, tag in (("yes", "yes"), ("no", "no"), ("undetermined", "undetermined")):
            v[f"exists_{tag}"] = n(lambda r: r["exists_brain_and_coverage"] == val)
        for val, tag in (("yes", "yes"), ("no", "no"), ("undetermined", "undetermined"), ("n/a", "na")):
            v[f"all_{tag}"] = n(lambda r: r["all_brain_in_coverage"] == val)
        q = np.percentile(dd, [0, 25, 50, 75, 100])
        v.update(dist_min=int(q[0]), dist_q25=float(q[1]), dist_median=float(q[2]), dist_q75=float(q[3]), dist_max=int(q[4]), field_min_dist_min=int(min(fmin)),
                 field_min_dist_median=float(np.median(fmin)))
        for (lo, hi), col in zip(BINS, BIN_COLS):
            v[col] = int(((dd >= lo) & (dd <= hi)).sum())
        by_arm.append([v[c] for c in BY_ARM_COLS])
        lines.append(f"  {key} {arm}: {v['fields']} | {v['fields_some_in']} | {v['fields_all_in']} | {v['fields_none_in']} | {v['cells_total']} / {v['cells_in']} /"
                     f" {v['cells_out']} | {v['fields_brain_gt0']} / {v['cells_brain']} | {v['exists_yes']} / {v['exists_no']} / {v['exists_undetermined']} |"
                     f" {v['all_yes']} / {v['all_no']} / {v['all_undetermined']} ({v['all_na']})")
        lines.append(f"     face distance of the certified cells: {quart(dd)}; histogram {hist(dd)}; per-field minimum: {quart(fmin)}")
    lines.append("")
    lines.append("  record split (certified cells in the brain mask > 0 / = 0, from the record) x coverage (all in / mixed / none in):")
    for key in sets:
        for b, name in ((True, "brain cells > 0"), (False, "brain cells = 0")):
            sel = [r for r in rows if r["set"] == key and (r["brain_infeasible"] > 0) == b]
            lines.append(f"  {key} {name}: {len(sel)} fields; all in coverage {sum(r['outside_coverage'] == 0 for r in sel)};"
                         f" mixed {sum(r['in_coverage'] > 0 and r['outside_coverage'] > 0 for r in sel)}; none in coverage {sum(r['in_coverage'] == 0 for r in sel)};"
                         f" exists brain & coverage yes / no / undetermined {sum(r['exists_brain_and_coverage'] == 'yes' for r in sel)} /"
                         f" {sum(r['exists_brain_and_coverage'] == 'no' for r in sel)} / {sum(r['exists_brain_and_coverage'] == 'undetermined' for r in sel)}")
    return lines, by_arm


def read_a_private(csv_path, cells_dir, grid_of=None):
    """The formal run's per-field table (with pairs) and its a_cells/<set>_<arm>_p<position>.npz.  grid_of(set, pair) -> grid (line.json): the distances
    are recomputed from the stored cell ids.  Returns (rows, dists, pairs {(set, arm, position): pair}, problems)."""
    rows, dists, pairs, problems = [], {}, {}, []
    with open(csv_path, newline="") as fh:
        for raw in csv.DictReader(fh):
            r = {c: raw[c] for c in A_COLS}
            for c in ("position", "n_infeasible", "n_uncertain", "brain_infeasible", "in_coverage", "outside_coverage", "min_face_distance"):
                r[c] = int(r[c])
            key = (r["set"], r["arm"], r["position"])
            with np.load(os.path.join(cells_dir, f"{r['set']}_{r['arm']}_p{r['position']}.npz"), allow_pickle=False) as z:
                ids, dist = np.array(z["ids"]), np.array(z["dist"])
            if len(ids) != r["n_infeasible"]:
                problems.append(f"cell ids {len(ids)} vs n_infeasible: {key[0]} {key[1]} position {key[2]}")
            if grid_of is not None and not np.array_equal(L.face_distance(ids, grid_of(r["set"], raw["pair"])), dist):
                problems.append(f"distances differ from the cell ids: {key[0]} {key[1]} position {key[2]}")
            if L.brain_answers(r["n_infeasible"], r["brain_infeasible"], r["in_coverage"]) != (r["exists_brain_and_coverage"], r["all_brain_in_coverage"]):
                problems.append(f"brain answers differ: {key[0]} {key[1]} position {key[2]}")
            rows.append(r)
            dists[key] = dist
            pairs[key] = raw["pair"]
    return rows, dists, pairs, problems


def regen_a(args):
    """Item A's summary again, from the formal run's per-field table and a_cells only (no T7 member, no field); ph6_a.out / ph6_a_by_arm.csv stay as the run wrote them."""
    P("== PH6 item A, summary regenerated (v2) from the formal run's per-field table and a_cells; no field read, no T7 member read")
    P("   why: the run's summary (ph6_a.out, ph6_a_by_arm.csv, run_a.log) read its list rows one column off; the per-field tables are right and are the input here")
    P("   code:", json.dumps(code_identity()))
    for name, path in (("a_fields_private.csv", PRIVATE+"/a_fields_private.csv"), ("ph6_a_fields.csv (run)", os.path.join(HERE, "ph6_a_fields.csv")),
                       ("ph6_a.out (run)", os.path.join(HERE, "ph6_a.out")), ("ph6_a_by_arm.csv (run)", os.path.join(HERE, "ph6_a_by_arm.csv"))):
        P(f"   input {name}: sha256 {L.sha256_file(path)}")
    coverage_definition()
    grids = {}

    def grid_of(key, pair):
        if (key, pair) not in grids:
            grids[(key, pair)] = L.grid_from(J(SETS[key]["line"].format(pair))["grid"])
        return grids[(key, pair)]
    rows, dists, pairs, problems = read_a_private(PRIVATE+"/a_fields_private.csv", PRIVATE+"/a_cells", grid_of)
    with open(os.path.join(HERE, "ph6_a_fields.csv"), newline="") as fh:
        public = list(csv.DictReader(fh))
    if [[str(r[c]) for c in A_COLS] for r in rows] != [[p[c] for c in A_COLS] for p in public]:
        problems.append("ph6_a_fields.csv (run) differs from a_fields_private.csv without the pair column")
    counts = {k: sum(r["set"] == k for r in rows) for k in SETS}
    if counts != {k: S["expect_a"] for k, S in SETS.items()}:
        problems.append(f"field counts {counts}")
    if any(r["n_uncertain"] for r in rows):
        problems.append("an uncertain cell")
    if problems:
        stop("regen A: a check failed", problems=problems)
    P(f"   checks: {len(rows)} fields {counts}; each row's cell count = the stored cell ids = in + out of coverage; the distances recomputed from the cell ids on",
      "each pair's grid (line.json) equal the stored ones; the brain answers recomputed equal; ph6_a_fields.csv (run) = a_fields_private.csv without the pair column")
    lines, by_arm = aggregate_a(rows, dists)
    for line in lines:
        P(line)
    with open(os.path.join(HERE, "ph6_a_by_arm.csv"), newline="") as fh:
        old = {(r["set"], r["arm"]): r for r in csv.DictReader(fh)}
    new = {(r[0], r[1]): dict(zip(BY_ARM_COLS, r)) for r in by_arm[1:]}
    P("\n  the run's ph6_a_by_arm.csv, 'both TOTAL' row, against the right values: " + "; ".join(
        f"{c} {old[('both', 'TOTAL')][c]} (right {new[('both', 'TOTAL')][c]})" for c in ("fields_some_in", "fields_all_in", "fields_none_in", "cells_in", "cells_out",
                                                                                        "fields_brain_gt0", "exists_yes", "all_yes", "field_min_dist_median")))
    write_outputs({"ph6_a_v2.out": "\n".join(out)+"\n", "ph6_a_by_arm_v2.csv": table(by_arm)}, set(pairs.values()), args.out or HERE)


def run_a(args):
    P("== PH6 item A: positions of the certified cells of the 228 fields (external arms; failed the BL1 certificate; central-difference count 0)")
    P("   released:", args.released)
    P("   code:", json.dumps(code_identity()))
    coverage_definition()
    packs, tokens = L.TarPacks(), set()
    rows, pairs_of, dists, t_all = [], {}, {}, time.perf_counter()
    for key, S in SETS.items():
        pairs = positions(key)
        recs = [J(S["rec"].format(p)) for p in pairs]
        for p, r in zip(pairs, recs):
            assert r["pair"] == p and r["complete"]
            tokens |= {p, str(r["fixed"]), str(r["moving"])}
        chosen = []
        for arm in EXTERNAL:
            if arm not in recs[0]["arms"]:
                continue
            for i, r in enumerate(recs):
                a = r["arms"][arm]
                if not a["certificate"]["passed"] and a["metrics"]["central_det_nonpositive"] == 0:
                    chosen.append((arm, i))
        P(f"-- {S['name']}: fields chosen {len(chosen)} (expected {S['expect_a']})")
        if len(chosen) != S["expect_a"]:
            stop("the selection differs from posthoc revision 3", set=key, n=len(chosen))
        for k, (arm, i) in enumerate(chosen):
            p, a = pairs[i], recs[i]["arms"][arm]
            grid = L.grid_from(J(S["line"].format(p))["grid"])
            cert = a["certificate"]
            if a["field"].get("source") != "disp.npz" or grid.grid_id != cert["grid_id"]:
                stop("field source or grid", set=key, arm=arm, position=i)
            root, rel = pack_path(a["field"]["disp"]["path"])
            if args.dry_run:            # records and move.tsv only: every key the run uses, the pack member and its sha256; no field is read
                keys_ok = all(k in cert for k in CERT_KEYS) and "infeasible" in cert["cells"]["regions"]["brain"] and "d_sha256" in a["field"]["disp"]
                if not keys_ok or packs.row(root, rel)["sha256"] != a["field"]["disp"]["file_sha256"] or not os.path.isfile(packs.tar_of(root, rel)):
                    stop("dry run: a record key, a move.tsv row or a pack", set=key, arm=arm, position=i)
                continue
            row, ids, dist, problems = one_field_a(packs, root, rel, grid, a["field"]["disp"], cert)
            if problems:
                stop("item A consistency check failed", set=key, arm=arm, position=i, problems=problems)
            brain = cert["cells"]["regions"]["brain"]["infeasible"]
            ex, ev = L.brain_answers(row["n_infeasible"], brain, row["n_in"])
            rows.append(dict(zip(A_COLS, [key, arm, i, row["n_infeasible"], row["n_uncertain"], brain, row["n_in"], row["n_out"], row["min_dist"], ex, ev])))
            pairs_of[(key, arm, i)] = p
            dists[(key, arm, i)] = dist
            os.makedirs(PRIVATE+"/a_cells", exist_ok=True)
            np.savez(f"{PRIVATE}/a_cells/{key}_{arm}_p{i}.npz", ids=ids, dist=dist)
            print(f"   {key} {arm} position {i}: {k+1}/{len(chosen)} ok ({row['seconds_read']:.0f} + {row['seconds_certificate']:.0f} s)", flush=True)
    packs.close()
    if args.dry_run:
        P("dry run: every chosen field has its record keys, its move.tsv row (sha256 = the record's) and its pack; no field read")
        return
    lines, arow = aggregate_a(rows, dists)
    for line in lines:
        P(line)
    P(f"\ntotal seconds {time.perf_counter()-t_all:.0f}; peak RSS GiB {peak_gib():.2f}")
    os.makedirs(PRIVATE, exist_ok=True)
    with open(PRIVATE+"/a_fields_private.csv", "w") as fh:
        fh.write(table([A_COLS[:3]+["pair"]+A_COLS[3:]]+[[r[c] for c in A_COLS[:3]]+[pairs_of[(r["set"], r["arm"], r["position"])]]+[r[c] for c in A_COLS[3:]] for r in rows]))
    write_outputs({"ph6_a.out": "\n".join(out)+"\n", "ph6_a_fields.csv": table([A_COLS]+[[r[c] for c in A_COLS] for r in rows]), "ph6_a_by_arm.csv": table(arow)},
                  tokens, args.out or HERE)


# ---- item B --------------------------------------------------------------------------------------------------------------------------------
def one_output_b(grid, pre_u, out_u, nodes, values, rep, *, lower_bound):
    """The checks and readings of one output.  pre_u None (LPBA40: no pre-repair field kept) gives the free-node reading only."""
    problems = []
    nodes = np.asarray(nodes, dtype=np.int64)
    if not (np.all(np.diff(nodes) > 0) and len(nodes) == rep["attempt"]["n_free_nodes"] == rep["rounds"][-1]["n_free"]):
        problems.append("repair.npz nodes: not sorted unique or count differs from repair.json")
    if not np.array_equal(out_u.reshape(-1, 3)[nodes].view(np.uint64), np.ascontiguousarray(values, dtype=np.float64).view(np.uint64)):
        problems.append("output u at the free nodes differs from repair.npz values")
    moved = None
    if pre_u is not None:
        if L.array_sha256(L.apply_attempt(pre_u, nodes, values)) != L.array_sha256(out_u):
            problems.append("pre-repair u with repair.npz values is not the output")
        moved = L.moved_nodes(out_u, pre_u)
        mv = np.flatnonzero(moved)
        if not np.all(np.isin(mv, nodes)):
            problems.append("a moved node outside the free nodes")
        if len(mv) != rep["rounds"][-1]["inner"]["n_moved"]:
            problems.append(f"moved nodes {len(mv)} vs last round inner.n_moved {rep['rounds'][-1]['inner']['n_moved']}")
    t0 = time.perf_counter()
    sm = L.sampled_min(out_u, grid)
    seconds_scan = time.perf_counter()-t0
    if not lower_bound <= sm["sampled"]:
        problems.append("certificate lower bound above the sampled minimum")
    if L.point_J(out_u, grid, sm["set"], sm["cell"], sm["point"]) != sm["sampled"]:
        problems.append("point_J differs from the scan")
    sets, kind = L.point_sets(grid)
    pts = dict(sets)[sm["set"]].points
    xyz = tuple(float(c) for c in pts[sm["point"]])
    cls = L.classify_cell(grid, sm["cell"], nodes, moved, point_xyz=xyz if sm["set"] == "closed27" else None)
    pre_val = L.point_J(pre_u, grid, sm["set"], sm["cell"], sm["point"]) if pre_u is not None else (sm["sampled"] if cls["class_free"] == "outside" else None)
    last = rep["rounds"][-1]["inner"]
    row = dict(sampled=sm["sampled"], gauss=sm["gauss"], closed=sm["closed"], where=sm["where"], centre=sm["centre"], below=sm["below"],
               face_distance=int(L.face_distance([sm["cell"]], grid)[0]), n_free=cls["n_free"], class_free=cls["class_free"], touched=cls["touched"],
               n_moved=cls.get("n_moved"), class_moved=cls.get("class_moved"), corner4_n_free=cls.get("corner4_n_free"), corner4_n_moved=cls.get("corner4_n_moved"),
               corner_node_free=None if "corner_node" not in cls else bool(np.isin(cls["corner_node"], nodes)),
               pre_value=pre_val, pre_value_source="pre-repair field" if pre_u is not None else ("= output (no node of the cell free)" if pre_val is not None else "not kept"),
               eps=rep["eps"], rounds=len(rep["rounds"]), last_rho=rep["rounds"][-1]["rho"], last_min_j=last["min_j"], last_max_gap=last["max_gap"],
               last_active_points=last["active_points"], last_stop=last["stop"], last_iterations=last["iterations"], last_g_inf=last["g_inf"],
               n_free_nodes=len(nodes), n_moved_nodes=None if moved is None else int(moved.sum()), lower_bound=lower_bound, seconds_scan=seconds_scan,
               cell=sm["cell"], point=sm["point"], set=sm["set"])
    return row, problems


def describe_repair_record(rep, npz_keys):
    P("  repair.json top-level keys:", sorted(rep))
    P("  repair.json config (RepairConfig):", json.dumps(rep["config"]))
    P("  per round keys:", sorted(rep["rounds"][0]))
    P("  per round inner (repair.lbfgs's record) keys:", sorted(rep["rounds"][0]["inner"]))
    P("  repair.npz members:", npz_keys, "(nodes = RepairResult.attempt_nodes = the free nodes of the last round, sorted; values = their final u)")


def smoke_b(args):
    P("== PH6 smoke B (development only): hs_v1 pre-repair fields (SHx24 field_0600.npz, tapered here) and repairs (RSHx24 repair.json, repair.npz)")
    P("   the repaired field is not kept in hs_v1: rebuilt as tapered u with repair.npz's values at its nodes, checked against repair.json certificate.state_hash")
    P("   code:", json.dumps(code_identity()))
    pairs = args.pairs.split(",") if args.pairs else list(SMOKE_B_PAIRS)
    assert all(re.fullmatch(r"04(3[89]|4\d|5[0-7])-04(3[89]|4\d|5[0-7])", p) for p in pairs), "development pairs only"
    ref = J(f"{EVALSPEC}/bl1.json")                       # the dev grid record (shape, spacing, origin); J depends on the spacing only
    packs = L.TarPacks()
    rows, t_all = [], time.perf_counter()
    for p in pairs:
        tier, src = ("c600", "SHx24_first5") if p in FIRST5 else ("rest600", "SHx24_rest600")
        rdir = f"{HS}/runs/RSHx24_{tier}/{p}"
        rep, met, run = J(rdir+"/repair.json"), J(rdir+"/repair_metrics.json"), J(f"{HS}/runs/{src}/{p}/run.json")
        if p == pairs[0]:
            P("\n-- what the repair record holds (hs_v1; the method's HE repair child writes the same fields, experiments/he/run_hx.py repair_main)")
        data, digest, where_f = packs.read_local_or_pack("R", f"hs_v1/runs/{src}/{p}/field_0600.npz")
        problems = [] if digest == rep["source"]["field_sha256"] == run["field"]["sha256"] else ["field_0600 sha256"]
        raw = L.npz_member(data, "u")
        del data
        if L.array_sha256(raw) != run["field"]["u_sha256"]:
            problems.append("raw u sha256")
        grid = L.grid_from(dict(ref["grid"], shape_zyx=list(raw.shape[:3])))
        pre = L.boundary_taper(raw, grid, L.TAPER_L)
        del raw
        if not L.array_sha256(pre) == rep["source"]["tapered_u_sha256"] == rep["initial_certificate"]["state_hash"]:
            problems.append("tapered u sha256")
        data, digest, where_r = packs.read_local_or_pack("R", f"hs_v1/runs/RSHx24_{tier}/{p}/repair.npz")
        if digest != rep["attempt"]["sha256"]:
            problems.append("repair.npz sha256")
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            keys = sorted(z.files)
            nodes, values = np.array(z["nodes"]), np.array(z["values"])
        if p == pairs[0]:
            describe_repair_record(rep, keys)
        v = L.apply_attempt(pre, nodes, values)
        if not L.array_sha256(v) == rep["certificate"]["state_hash"] == met["repaired_u_sha256"]:
            problems.append("rebuilt output sha256")
        row, more = one_output_b(grid, pre, v, nodes, values, rep, lower_bound=rep["certificate"]["min_jd_lower_bound"])
        problems += more
        if row["n_moved_nodes"] != met["change"]["n_changed_nodes"]:
            problems.append("moved nodes vs repair_metrics change.n_changed_nodes")
        dc = abs(row["centre"]-met["after"]["metrics"]["min_J_centre"])
        if dc > 1e-12:
            problems.append(f"body-centre minimum differs from repair_metrics min_J_centre by {dc:.3g}")
        P(f"\n-- dev {p} (field from {where_f}, repair.npz from {where_r}): checks {'all hold' if not problems else problems}")
        P(f"   sampled minimum {row['sampled']!r} at a {row['where']} (set {row['set']}), face distance {row['face_distance']};",
          f"Gauss27 min {g(row['gauss'])}; body-centre min {g(row['centre'])} (repair_metrics {g(met['after']['metrics']['min_J_centre'])}, |diff| {dc:.2g});",
          f"certificate lower bound {g(row['lower_bound'])}; cells below .05/.01/.001: {row['below']}")
        P(f"   the cell's 8 nodes: free {row['n_free']} ({row['class_free']}), moved {row['n_moved']} ({row['class_moved']}); penalised (touched) {row['touched']};",
          f"the corner's 4 nodes: free {row['corner4_n_free']}, moved {row['corner4_n_moved']}; corner node free {row['corner_node_free']}")
        P(f"   J at that point before the repair {row['pre_value']!r}; after {row['sampled']!r}")
        P(f"   free nodes {row['n_free_nodes']}, moved {row['n_moved_nodes']} (repair_metrics {met['change']['n_changed_nodes']}); eps {row['eps']};",
          f"rounds {row['rounds']}; scan {row['seconds_scan']:.0f} s")
        for rr in L.round_rows(rep):
            P(f"   round {rr['round']}: rho {g(rr['rho'])}, radius {rr['radius']}, free {rr['n_free']}, penalised cells {rr['n_cells']}, extra points {rr['n_extra_points']};",
              f"inner {rr['iterations']} it / {rr['evaluations']} ev, stop {rr['stop']}; E {g(rr['energy_first'])} -> {g(rr['energy'])} (drop {g(rr['energy_drop'])});",
              f"g_inf {g(rr['g_inf'])}; min J on penalised points {g(rr['min_j_first'])} -> {g(rr['min_j'])}; max gap {g(rr['max_gap_first'])} -> {g(rr['max_gap'])};",
              f"active points {rr['active_points']}; certificate {rr['certificate_status']} ({rr['certificate_n_infeasible']} infeasible)")
        rows.append(dict(row, pair=p, problems=problems))
        if problems:
            stop("smoke B: a check failed", pair=p, problems=problems)
        del pre, v
    packs.close()
    P(f"\ntotal seconds {time.perf_counter()-t_all:.0f}; peak RSS GiB {peak_gib():.2f}")
    cols = ["pair", "sampled", "where", "face_distance", "n_free", "class_free", "n_moved", "class_moved", "touched", "corner4_n_free", "corner4_n_moved",
            "pre_value", "eps", "rounds", "last_min_j", "last_max_gap", "last_active_points", "last_stop", "n_free_nodes", "n_moved_nodes", "seconds_scan"]
    write_outputs({"smoke_b.out": "\n".join(out)+"\n", "smoke_b.csv": table([cols]+[[r[c] if not isinstance(r[c], float) else repr(r[c]) for c in cols] for r in rows])},
                  (), args.out or HERE, dev=True)


def run_b(args):
    P("== PH6 item B: the smallest sampled J of the method's 67 outputs and the repair")
    P("   released:", args.released)
    P("   code:", json.dumps(code_identity()))
    with open(MINJ_CSV) as fh:
        minj = {(r["set"], int(r["position"])): r for r in csv.DictReader(fh)}
    packs, tokens = L.TarPacks(), set()
    rows, prows, t_all = [], [], time.perf_counter()
    for key, S in SETS.items():
        pairs = positions(key)
        for i, p in enumerate(pairs):
            r0 = J(S["rec"].format(p))
            tokens |= {p, str(r0["fixed"]), str(r0["moving"])}
            cell = S["cell"].format(p)
            ln, cert, rep = J(cell+"/output/line.json"), J(cell+"/output/cert.json"), J(cell+"/repair/repair.json")
            if not (ln["line_status"] == "hx_certified" and cert["status"] == "certified_feasible" and rep["pair"] == p and rep["passed"] is True):
                stop("record status", set=key, position=i)
            grid = L.grid_from(ln["grid"])
            problems = [] if grid.grid_id == ln["grid"]["grid_id"] else ["grid id"]
            base = S["pack_cell"].format(p)
            if args.dry_run:            # records, move.tsv and minj_by_position.csv only; no field is read
                want = [("/output/final.npz", ln["output"]["final"]["sha256"]), ("/repair/repair.npz", rep["attempt"]["sha256"])]
                if key == "oasis":
                    want.append(("/t88/field_0600.npz", rep["source"]["field_sha256"]))
                if any(packs.row(S["pack_root"], base+m)["sha256"] != h or not os.path.isfile(packs.tar_of(S["pack_root"], base+m)) for m, h in want) \
                        or (key, i) not in minj or "tapered_u_sha256" not in rep["source"] and key == "oasis":
                    stop("dry run: a move.tsv row, a pack or a minj row", set=key, position=i)
                continue
            data, digest = packs.read(S["pack_root"], base+"/output/final.npz")
            if digest != ln["output"]["final"]["sha256"]:
                problems.append("final.npz sha256")
            out_u = L.npz_member(data, "u")
            del data
            if not L.array_sha256(out_u) == cert["state_hash"] == rep["certificate"]["state_hash"]:
                problems.append("output state hash")
            data, digest = packs.read(S["pack_root"], base+"/repair/repair.npz")
            if digest != rep["attempt"]["sha256"]:
                problems.append("repair.npz sha256")
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                keys = sorted(z.files)
                nodes, values = np.array(z["nodes"]), np.array(z["values"])
            del data
            if key == "oasis" and i == 0:
                describe_repair_record(rep, keys)
            pre = None
            if key == "oasis":
                data, digest = packs.read(S["pack_root"], base+"/t88/field_0600.npz")
                if digest != rep["source"]["field_sha256"]:
                    problems.append("field_0600 sha256")
                raw = L.npz_member(data, "u")
                del data
                if "u_sha256" in rep["source"] and L.array_sha256(raw) != rep["source"]["u_sha256"]:
                    problems.append("raw u sha256")
                pre = L.boundary_taper(raw, grid, L.TAPER_L)
                del raw
                if not L.array_sha256(pre) == rep["source"]["tapered_u_sha256"] == rep["initial_certificate"]["state_hash"]:
                    problems.append("tapered u sha256")
            row, more = one_output_b(grid, pre, out_u, nodes, values, rep, lower_bound=cert["min_jd_lower_bound"])
            problems += more
            m = minj[(key, i)]
            for col, mine in (("sampled_min_J_gauss27", row["gauss"]), ("sampled_min_J_closed27", row["closed"]), ("sampled_min_J", row["sampled"]),
                              ("certificate_lower_bound", row["lower_bound"])):
                if repr(mine) != m[col]:
                    problems.append(f"{col} {mine!r} vs minj_by_position.csv {m[col]}")
            if row["where"] != m["point_of_sampled_min"]:
                problems.append("point kind vs minj_by_position.csv")
            for t in L.THRESHOLDS:
                if row["below"][str(t)] != int(m[f"cells_sampled_min_lt_{t}"]):
                    problems.append(f"cells below {t} vs minj_by_position.csv")
            if problems:
                stop("item B consistency check failed", set=key, position=i, problems=problems)
            rows.append(dict(row, set=key, position=i))
            prows.append(dict(row, set=key, position=i, pair=p))
            print(f"   {key} position {i}: ok ({row['seconds_scan']:.0f} s scan)", flush=True)
            del out_u, pre
    packs.close()
    if args.dry_run:
        P("dry run: every output has its records, move.tsv rows (sha256 = the records') and packs, and a minj_by_position.csv row; no field read")
        return
    for key in SETS:
        sel = [r for r in rows if r["set"] == key]
        P(f"\n-- {SETS[key]['name']}: {len(sel)} outputs; point of the minimum {dict((w, sum(r['where'] == w for r in sel)) for w in sorted(set(r['where'] for r in sel)))}")
        for cname in ("inner", "edge", "outside"):
            cs = [r for r in sel if r["class_free"] == cname]
            P(f"  free-node class {cname}: {len(cs)}; output value {quart([r['sampled'] for r in cs])}")
            pv = [r["pre_value"] for r in cs if r["pre_value"] is not None]
            P(f"     pre-repair value ({len(pv)} known): {quart(pv)}; pre <= 0: {sum(x <= 0 for x in pv)}; pre == output bitwise: {sum(r['pre_value'] == r['sampled'] for r in cs if r['pre_value'] is not None)}")
        if key == "oasis":
            P(f"  moved-node class: {dict((c, sum(r['class_moved'] == c for r in sel)) for c in ('inner', 'edge', 'outside'))}; corner's 4 nodes moved > 0: {sum((r['corner4_n_moved'] or 0) > 0 for r in sel)}")
        P(f"  penalised (touched) cells holding the minimum: {sum(r['touched'] for r in sel)}; of them output value < eps: {sum(r['touched'] and r['sampled'] < r['eps'] for r in sel)}")
        P(f"  last round: stop {dict((s, sum(r['last_stop'] == s for r in sel)) for s in sorted(set(r['last_stop'] for r in sel)))}; min J on penalised points {quart([r['last_min_j'] for r in sel])};",
          f"max gap {quart([r['last_max_gap'] for r in sel])}; active points {quart([r['last_active_points'] for r in sel])}; g_inf {quart([r['last_g_inf'] for r in sel])}")
    P(f"\ntotal seconds {time.perf_counter()-t_all:.0f}; peak RSS GiB {peak_gib():.2f}")
    cols = ["set", "position", "sampled", "where", "face_distance", "n_free", "class_free", "n_moved", "class_moved", "touched", "corner4_n_free", "corner4_n_moved",
            "pre_value", "pre_value_source", "eps", "rounds", "last_rho", "last_min_j", "last_max_gap", "last_active_points", "last_stop", "last_iterations",
            "last_g_inf", "n_free_nodes", "n_moved_nodes", "lower_bound"]
    cell = lambda v: repr(v) if isinstance(v, float) else v      # noqa: E731
    os.makedirs(PRIVATE, exist_ok=True)
    with open(PRIVATE+"/b_outputs_private.csv", "w") as fh:
        fh.write(table([["pair"]+cols]+[[r["pair"]]+[cell(r[c]) for c in cols] for r in prows]))
    write_outputs({"ph6_b.out": "\n".join(out)+"\n", "ph6_b_by_position.csv": table([cols]+[[cell(r[c]) for c in cols] for r in rows])}, tokens, args.out or HERE)


B_INT = ("position", "face_distance", "n_free", "corner4_n_free", "rounds", "last_active_points", "last_iterations", "n_free_nodes", "n_moved", "corner4_n_moved",
         "n_moved_nodes")
B_FLOAT = ("sampled", "pre_value", "eps", "last_rho", "last_min_j", "last_max_gap", "last_g_inf", "lower_bound")


def parse_b_row(raw):
    """A row of ph6_b_by_position.csv / b_outputs_private.csv back to Python values ('' -> None; floats were written with repr)."""
    r = dict(raw)
    for c in B_INT:
        r[c] = None if r[c] == "" else int(r[c])
    for c in B_FLOAT:
        r[c] = None if r[c] == "" else float(r[c])
    r["touched"] = {"True": True, "False": False}[r["touched"]]
    r["class_moved"] = r["class_moved"] or None
    return r


def aggregate_b(rows, key):
    """The per-set block of run_b's summary, recomputed from per-position rows read back from the csv (to check the run's wiring against its table)."""
    sel = [r for r in rows if r["set"] == key]
    lines = [f"\n-- {SETS[key]['name']}: {len(sel)} outputs; point of the minimum {dict((w, sum(r['where'] == w for r in sel)) for w in sorted(set(r['where'] for r in sel)))}"]
    for cname in ("inner", "edge", "outside"):
        cs = [r for r in sel if r["class_free"] == cname]
        lines.append(f"  free-node class {cname}: {len(cs)}; output value {quart([r['sampled'] for r in cs])}")
        pv = [r["pre_value"] for r in cs if r["pre_value"] is not None]
        lines.append(f"     pre-repair value ({len(pv)} known): {quart(pv)}; pre <= 0: {sum(x <= 0 for x in pv)}; pre == output bitwise: "
                     f"{sum(r['pre_value'] == r['sampled'] for r in cs if r['pre_value'] is not None)}")
    if key == "oasis":
        lines.append(f"  moved-node class: {dict((c, sum(r['class_moved'] == c for r in sel)) for c in ('inner', 'edge', 'outside'))};"
                     f" corner's 4 nodes moved > 0: {sum((r['corner4_n_moved'] or 0) > 0 for r in sel)}")
    lines.append(f"  penalised (touched) cells holding the minimum: {sum(r['touched'] for r in sel)}; of them output value < eps:"
                 f" {sum(r['touched'] and r['sampled'] < r['eps'] for r in sel)}")
    lines.append(f"  last round: stop {dict((s, sum(r['last_stop'] == s for r in sel)) for s in sorted(set(r['last_stop'] for r in sel)))}; min J on penalised points"
                 f" {quart([r['last_min_j'] for r in sel])}; max gap {quart([r['last_max_gap'] for r in sel])}; active points"
                 f" {quart([r['last_active_points'] for r in sel])}; g_inf {quart([r['last_g_inf'] for r in sel])}")
    return lines


ENERGY_COLS = ["set", "position", "round", "rounds", "rho", "radius", "n_free", "n_cells", "n_extra_points", "iterations", "evaluations", "stop", "energy_first",
               "energy", "energy_drop", "relative_drop", "g_inf", "min_j_first", "min_j", "max_gap_first", "max_gap", "active_points", "n_moved", "max_move_mm",
               "certificate_status", "certificate_n_infeasible"]


def energy_rows(key, position, rep):
    """One row per round of repair.json (repair.lbfgs keeps the first and the last energy of each round, not the energy of every step)."""
    out_rows = []
    for rr in L.round_rows(rep):
        out_rows.append(dict(rr, set=key, position=position, rounds=len(rep["rounds"]), relative_drop=rr["energy_drop"]/rr["energy_first"]))
    return out_rows


def regen_b(args):
    """Item B: the run's summary checked against its per-position table; the energy columns of every round from repair.json (no field, no T7 member)."""
    P("== PH6 item B, v2: the run's summary checked against its per-position table; the repair's energies per round from repair.json; no field read, no T7 member read")
    P("   code:", json.dumps(code_identity()))
    for name, path in (("b_outputs_private.csv", PRIVATE+"/b_outputs_private.csv"), ("ph6_b_by_position.csv (run)", os.path.join(HERE, "ph6_b_by_position.csv")),
                       ("ph6_b.out (run)", os.path.join(HERE, "ph6_b.out"))):
        P(f"   input {name}: sha256 {L.sha256_file(path)}")
    with open(PRIVATE+"/b_outputs_private.csv", newline="") as fh:
        private = list(csv.DictReader(fh))
    with open(os.path.join(HERE, "ph6_b_by_position.csv"), newline="") as fh:
        public = list(csv.DictReader(fh))
    problems = []
    if [{k: v for k, v in r.items() if k != "pair"} for r in private] != public:
        problems.append("ph6_b_by_position.csv differs from b_outputs_private.csv without the pair column")
    rows = [parse_b_row(r) for r in public]
    run_text = open(os.path.join(HERE, "ph6_b.out")).read()
    for key in SETS:
        block = "\n".join(aggregate_b(rows, key))
        if block not in run_text:
            problems.append(f"ph6_b.out's {key} block differs from the block recomputed from ph6_b_by_position.csv")
    erows, tokens = [], set()
    for key in SETS:
        pairs = positions(key)
        for raw, r in zip(private, rows):
            if r["set"] != key:
                continue
            p = raw["pair"]
            tokens.add(p)
            if pairs[r["position"]] != p:
                problems.append(f"position {r['position']} of {key} is not its pair in decision.json")
                continue
            rep = J(SETS[key]["cell"].format(p)+"/repair/repair.json")
            last = rep["rounds"][-1]
            same = (rep["pair"] == p and len(rep["rounds"]) == r["rounds"] and repr(last["inner"]["min_j"]) == repr(r["last_min_j"])
                    and repr(last["inner"]["g_inf"]) == repr(r["last_g_inf"]) and last["inner"]["stop"] == r["last_stop"]
                    and last["inner"]["iterations"] == r["last_iterations"] and repr(last["rho"]) == repr(r["last_rho"]) and repr(rep["eps"]) == repr(r["eps"]))
            if not same:
                problems.append(f"repair.json of {key} position {r['position']} differs from the table")
            erows += energy_rows(key, r["position"], rep)
    if problems:
        stop("regen B: a check failed", problems=problems)
    P(f"   checks: ph6_b_by_position.csv = b_outputs_private.csv without the pair column; each set's block of ph6_b.out equals the block recomputed from",
      f"ph6_b_by_position.csv; every position's pair is decision.json's; repair.json's rounds, last min J, g_inf, stop, iterations, rho, eps equal the table ({len(rows)} outputs)")
    P("\n  pre_value_source (ph6_b_by_position.csv):")
    P("   'pre-repair field': J at the point of the minimum on the pre-repair field itself (OASIS: tapered t88/field_0600.npz, its sha256 = repair.json",
      "source.tapered_u_sha256 = initial_certificate.state_hash; and pre-repair field + repair.npz values = output, bit for bit)")
    P("   '= output (no node of the cell free)': LPBA40, whose pre-repair fields were not kept; none of the 8 nodes of the cell holding the minimum is a free",
      "node (repair.npz nodes), and the repair writes the free nodes only (experiments/ef/repair.py repair_field: v = u.copy(); v[free] = x; the run checked",
      "output u at the free nodes = repair.npz values bit for bit), so the cell's 8 nodes and every J of that cell are the pre-repair ones")
    P("   'not kept': LPBA40 with a free node in the cell (would be unknown); it did not occur")
    for key in SETS:
        sel = [r for r in rows if r["set"] == key]
        P(f"   {key}: {dict((s, sum(r['pre_value_source'] == s for r in sel)) for s in sorted(set(r['pre_value_source'] for r in sel)))};"
          f" pre == output bitwise {sum(r['pre_value'] == r['sampled'] for r in sel if r['pre_value'] is not None)}/{len(sel)};"
          f" the corner's 4 nodes (those its J depends on) free in {sum((r['corner4_n_free'] or 0) > 0 for r in sel)} outputs"
          + (f", moved in {sum((r['corner4_n_moved'] or 0) > 0 for r in sel)}" if key == "oasis" else ""))
    P("\n  energies (repair.json rounds[].inner: energy_first and energy of each round only; no per-step energy, no no-progress counter is recorded;",
      "relative drop = (energy_first - energy) / energy_first; the RepairConfig: max_inner 300, f_rtol 1e-7, stall_iters 5, g_tol 1e-3 mm)")
    for key in SETS:
        sel = [r for r in rows if r["set"] == key]
        er = [e for e in erows if e["set"] == key]
        last = [max((e for e in er if e["position"] == r["position"]), key=lambda e: e["round"]) for r in sel]
        P(f"  {key}: rounds per output {dict((n, sum(r['rounds'] == n for r in sel)) for n in sorted(set(r['rounds'] for r in sel)))}")
        for k in sorted(set(e["round"] for e in er)):
            ek = [e for e in er if e["round"] == k]
            P(f"   round {k} ({len(ek)} outputs): rho {sorted(set(e['rho'] for e in ek))}; stop {dict((s, sum(e['stop'] == s for e in ek)) for s in sorted(set(e['stop'] for e in ek)))};"
              f" iterations {quart([e['iterations'] for e in ek])}; energy_first {quart([e['energy_first'] for e in ek])}; energy {quart([e['energy'] for e in ek])};"
              f" relative drop {quart([e['relative_drop'] for e in ek])}; g_inf {quart([e['g_inf'] for e in ek])}")
        P(f"   last round of each output: stop {dict((s, sum(e['stop'] == s for e in last)) for s in sorted(set(e['stop'] for e in last)))}; iterations"
          f" {quart([e['iterations'] for e in last])}; relative drop {quart([e['relative_drop'] for e in last])}; g_inf {quart([e['g_inf'] for e in last])}"
          f" (all above g_tol 1e-3: {sum(e['g_inf'] > 1e-3 for e in last)}/{len(last)}); min J on penalised points {quart([e['min_j'] for e in last])}"
          f" (below eps .05: {sum(e['min_j'] < .05 for e in last)}/{len(last)}); max gap {quart([e['max_gap'] for e in last])}; active points {quart([e['active_points'] for e in last])}")
    cell = lambda v: repr(v) if isinstance(v, float) else v      # noqa: E731
    write_outputs({"ph6_b_v2.out": "\n".join(out)+"\n", "ph6_b_energy.csv": table([ENERGY_COLS]+[[cell(e[c]) for c in ENERGY_COLS] for e in erows])},
                  tokens, args.out or HERE)


def extra_b(args):
    """The review's descriptive numbers (PH6 review 2026-11-25, 'another reading'), recomputed from records only: ph6_b_energy.csv, ph6_b_by_position.csv,
    the private table's pairs and each pair's line.json grid (no field, no T7 member)."""
    P("== PH6 item B, extra descriptive numbers (asked by the review of 2026-11-25); records only: ph6_b_energy.csv, ph6_b_by_position.csv, line.json grids")
    P("   code:", json.dumps(code_identity()))
    for name, path in (("ph6_b_energy.csv", os.path.join(HERE, "ph6_b_energy.csv")), ("ph6_b_by_position.csv", os.path.join(HERE, "ph6_b_by_position.csv")),
                       ("b_outputs_private.csv", PRIVATE+"/b_outputs_private.csv")):
        P(f"   input {name}: sha256 {L.sha256_file(path)}")
    with open(os.path.join(HERE, "ph6_b_energy.csv"), newline="") as fh:
        er = list(csv.DictReader(fh))
    with open(os.path.join(HERE, "ph6_b_by_position.csv"), newline="") as fh:
        rows = [parse_b_row(r) for r in csv.DictReader(fh)]
    with open(PRIVATE+"/b_outputs_private.csv", newline="") as fh:
        private = list(csv.DictReader(fh))
    tokens, total = set(), {}
    for key in SETS:
        pairs = positions(key)
        for raw in private:
            if raw["set"] != key:
                continue
            i = int(raw["position"])
            if pairs[i] != raw["pair"]:
                stop("extra B: a position is not its pair in decision.json", set=key, position=i)
            tokens.add(raw["pair"])
            total[(key, i)] = L.grid_from(J(SETS[key]["line"].format(raw["pair"]))["grid"]).n_cells
    for key in SETS:
        e = [x for x in er if x["set"] == key]
        r0 = [x for x in e if x["round"] == "0"]
        last = {}
        for x in e:
            k = int(x["position"])
            if k not in last or int(x["round"]) > int(last[k]["round"]):
                last[k] = x
        P(f"\n-- {SETS[key]['name']}: {len(r0)} outputs")
        P(f"  round 0, min J on the penalised points at the start (inner.min_j_first, the pre-repair field): <= 0 in {sum(float(x['min_j_first']) <= 0 for x in r0)}/{len(r0)};",
          f"{quart([float(x['min_j_first']) for x in r0])}")
        P(f"  round 0 energy: first {quart([float(x['energy_first']) for x in r0])}; last {quart([float(x['energy']) for x in r0])}")
        for name, sel in (("round 0", r0), ("last round", list(last.values()))):
            fr = [100*int(x["n_cells"])/total[(key, int(x["position"]))] for x in sel]
            P(f"  penalised cells (n_cells = touched_cells of the free nodes) as % of all cells, {name}: {quart(fr)}")
        fd = [r["face_distance"] for r in rows if r["set"] == key]
        P(f"  face distance of the cell holding the minimum: {quart(fd)}")
    write_outputs({"ph6_b_extra.out": "\n".join(out)+"\n"}, tokens, args.out or HERE)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("smoke-a", "smoke-b", "run-a", "run-b", "regen-a", "regen-b", "extra-b"))
    ap.add_argument("--out")
    ap.add_argument("--pairs")
    ap.add_argument("--released", default="")
    ap.add_argument("--dry-run", action="store_true", help="run-a / run-b: records and move.tsv only, no field read, nothing written")
    args = ap.parse_args(argv)
    if args.step.startswith("run-") and not args.dry_run and len(args.released.strip()) < 8:
        sys.exit("the test-set steps need --released with the lead's release (decision_log line or words and time)")
    dict(zip(("smoke-a", "smoke-b", "run-a", "run-b", "regen-a", "regen-b", "extra-b"), (smoke_a, smoke_b, run_a, run_b, regen_a, regen_b, extra_b)))[args.step](args)


if __name__ == "__main__":
    main()
