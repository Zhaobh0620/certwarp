"""Synthetic tests of ph6_lib (no file of any data set; no T7 pack; small grids).

    nice -n 19 $PY -B -m pytest -q -p no:cacheprovider runs/20261125-ph6/test_ph6.py
"""
import csv
import hashlib
import io
import itertools
import os
import subprocess
import sys
import tarfile

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ph6_lib as L                                     # noqa: E402
from jd_curl.three_d.grid import make_grid_3d           # noqa: E402
from bayesreg.eval import cert_eval, holdout, metrics   # noqa: E402
from bayesreg.geom import q1                            # noqa: E402

FROZEN = "/home/rmcfz/seq_vp_tag_results/frozen_eb808be"


def small_grid(nz=9, ny=10, nx=11, h=(1., 1., 1.)):
    return make_grid_3d(nx=nx, ny=ny, nz=nz, hx=h[0], hy=h[1], hz=h[2], unit="mm")


def folded(n=14, seed=3, amplitude=4.):
    return L.repair_rules().synthetic_folded_field(n=n, amplitude=amplitude, seed=seed)


# ---- coverage and distance ---------------------------------------------------------------------------------------------------------------
def test_coverage_is_the_central_det_crop():
    grid = small_grid()
    nz, ny, nx = grid.shape
    mask = L.coverage_node_mask(grid)
    # the crop of central_det: its output index q is node q + 2 (a bump at node p changes det only around p - 2 in the output)
    d = np.zeros((3,)+grid.shape)
    p = (4, 5, 6)
    d[0][p] = .3
    det = metrics.central_det(d)
    assert det.shape == (nz-4, ny-4, nx-4) and int(mask.sum()) == det.size
    changed = np.argwhere(det != 1.)
    assert len(changed) and np.all(np.abs(changed-(np.array(p)-2)).max(axis=1) <= 1)
    assert np.array_equal(np.argwhere(mask).min(axis=0), [2, 2, 2]) and np.array_equal(np.argwhere(mask).max(axis=0), [nz-3, ny-3, nx-3])
    ids = np.arange(grid.n_cells)
    nodes = L.repair_rules().cell_nodes(grid, ids)
    all8 = mask.reshape(-1)[nodes].all(axis=1)
    assert np.array_equal(L.in_coverage(ids, grid), all8)
    assert 0 < all8.sum() < grid.n_cells


def test_face_distance_is_the_nearest_node_distance():
    grid = small_grid(7, 8, 9)
    nz, ny, nx = grid.shape
    ids = np.arange(grid.n_cells)
    nodes = L.repair_rules().cell_nodes(grid, ids)
    z, y, x = np.unravel_index(nodes, grid.shape)
    node_dist = np.minimum.reduce([z, nz-1-z, y, ny-1-y, x, nx-1-x])
    assert np.array_equal(L.face_distance(ids, grid), node_dist.min(axis=1))
    assert np.array_equal(L.in_coverage(ids, grid), L.face_distance(ids, grid) >= 2)


def test_brain_answers_by_enumeration():
    for n in range(0, 6):
        for n_brain in range(n+1):
            for n_in in range(n+1):
                exists_set, every_set = set(), set()
                # every placement of n_brain brain cells and n_in covered cells among n cells
                for brain in itertools.combinations(range(n), n_brain):
                    for cov in itertools.combinations(range(n), n_in):
                        both = set(brain) & set(cov)
                        exists_set.add(bool(both))
                        if n_brain:
                            every_set.add(set(brain) <= set(cov))
                exists, every = L.brain_answers(n, n_brain, n_in)
                assert exists == ({True: "yes", False: "no"}[exists_set.pop()] if len(exists_set) == 1 else "undetermined")
                if not n_brain:
                    assert every == "n/a"
                else:
                    assert every == ({True: "yes", False: "no"}[every_set.pop()] if len(every_set) == 1 else "undetermined")


# ---- the certificate wrapper ---------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def certified():
    u, grid = folded()
    record, code, lower = L.certify_bl1_cells(u, grid)
    return u, grid, record, code, lower


def strip_seconds(record):
    out = {k: v for k, v in record.items() if k != "seconds"}
    out["cells"] = {k: v for k, v in record["cells"].items() if k != "seconds"}
    return out


def test_wrapper_leaves_the_record_and_the_module_unchanged(certified):
    u, grid, record, code, lower = certified
    assert cert_eval.cell_pass.__name__ == "cell_pass" and cert_eval.cell_pass.__module__ == cert_eval.__name__
    direct = holdout.certify_field_bl1(u, grid, brain_nodes=None, split_cells=True)
    assert strip_seconds(direct) == strip_seconds(record)
    assert record["n_infeasible"] > 0 and record["cells"]["matches_map"] is True
    assert int((code == cert_eval.INFEASIBLE).sum()) == record["n_infeasible"] == record["cells"]["regions"]["all"]["infeasible"]
    assert int((code >= cert_eval.UNCERTAIN).sum()) == record["n_uncertain"]


def test_cells_with_a_sampled_fold_are_flagged(certified):
    u, grid, record, code, lower = certified
    flagged = code >= cert_eval.INFEASIBLE
    sets, _ = L.point_sets(grid)
    for name, ops in sets:
        J = q1.tile_geometry(q1.node_field(u, grid), ops, tile=slice(0, grid.n_cells)).J
        bad = (J <= 0).any(axis=1)
        assert bad.any() and np.all(flagged[bad])
    # proven cells: a lower bound > 0 that no sample undercuts
    proven = code <= cert_eval.PROVEN_FALLBACK
    J = q1.tile_geometry(q1.node_field(u, grid), dict(sets)["closed27"], tile=slice(0, grid.n_cells)).J
    assert np.all(lower[proven] > 0) and np.all(J.min(axis=1)[proven] >= lower[proven])


def test_cell_ids_follow_cell_summary(certified):
    """cert_eval.cell_summary's brain cells are brain_nodes[:-1, :-1, :-1].reshape(-1): the lower-corner node, the convention of cell_zyx."""
    u, grid, record, code, lower = certified
    mask = L.coverage_node_mask(grid, crop=3)
    rec = holdout.certify_field_bl1(u, grid, brain_nodes=mask, split_cells=True)
    ids = np.flatnonzero(code == cert_eval.INFEASIBLE)
    cz, cy, cx = L.cell_zyx(ids, grid)
    assert rec["cells"]["regions"]["brain"]["infeasible"] == int(mask[cz, cy, cx].sum())


def test_faces_need_not_be_zero():
    """External fields have nonzero faces; jacobian_only certifies them anyway (no NONZERO_BOUNDARY early return)."""
    u, grid = folded(n=10, seed=5, amplitude=2.)
    u = u+.05
    record, code, lower = L.certify_bl1_cells(u, grid)
    assert record["faces_max_abs_u_mm"] > 0 and record["reason"] != "NONZERO_BOUNDARY"
    assert int((code == cert_eval.INFEASIBLE).sum()) == record["n_infeasible"]


# ---- item B ----------------------------------------------------------------------------------------------------------------------------------
def brute_min(u, grid):
    sets, kind = L.point_sets(grid)
    best = {}
    for name, ops in sets:
        J = q1.tile_geometry(q1.node_field(u, grid), ops, tile=slice(0, grid.n_cells)).J
        k = int(J.argmin())
        best[name] = (float(J.flat[k]), k//J.shape[1], k % J.shape[1], J)
    return best, kind


@pytest.mark.parametrize("tile_size", [37, 500, L.TILE])
def test_sampled_min_against_brute_force(tile_size):
    u, grid = folded(n=12, seed=7, amplitude=1.)
    best, kind = brute_min(u, grid)
    got = L.sampled_min(u, grid, tile_size=tile_size)
    use = "gauss27" if best["gauss27"][0] < best["closed27"][0] else "closed27"
    assert got["gauss"] == best["gauss27"][0] and got["closed"] == best["closed27"][0]
    assert (got["set"], got["cell"], got["point"]) == (use, best[use][1], best[use][2])
    assert got["sampled"] == L.point_J(u, grid, got["set"], got["cell"], got["point"], tile_size=tile_size)
    assert got["centre"] == float(best["closed27"][3][:, 13].min())
    cell_min = np.minimum(best["gauss27"][3].min(axis=1), best["closed27"][3].min(axis=1))
    assert got["below"] == {str(t): int((cell_min < t).sum()) for t in L.THRESHOLDS}


def test_corner_J_depends_on_four_nodes():
    u, grid = folded(n=10, seed=11, amplitude=1.)
    sets, kind = L.point_sets(grid)
    points = dict(sets)["closed27"].points
    cell = int(np.ravel_multi_index((3, 4, 2), grid.cell_shape))          # interior: none of its nodes on a face
    nodes8 = L.repair_rules().cell_nodes(grid, np.array([cell]))[0]
    for p in [i for i in range(27) if kind[i] == 0]:
        corner, four = L.corner_nodes(grid, cell, tuple(points[p]))
        assert corner in four and set(four) <= set(nodes8)
        base = L.point_J(u, grid, "closed27", cell, p)
        for node in nodes8:
            w = u.copy()
            w.reshape(-1, 3)[node] += .01
            changed = L.point_J(w, grid, "closed27", cell, p) != base
            assert changed == (node in four)
    assert L.corner_nodes(grid, cell, (.5, 0., 0.)) is None


def test_classify_and_apply_attempt():
    u, grid = folded(n=10, seed=13, amplitude=1.)
    rp = L.repair_rules()
    cell = int(np.ravel_multi_index((2, 3, 4), grid.cell_shape))
    nodes8 = rp.cell_nodes(grid, np.array([cell]))[0]
    free = np.sort(nodes8[:3])
    values = u.reshape(-1, 3)[free]+np.array([[.01, 0., 0.], [0., 0., 0.], [0., -.02, 0.]])
    v = L.apply_attempt(u, free, values)
    moved = L.moved_nodes(v, u)
    assert np.array_equal(np.flatnonzero(moved), free[[0, 2]])
    c = L.classify_cell(grid, cell, free, moved, point_xyz=(0., 0., 0.))
    assert (c["n_free"], c["class_free"], c["touched"], c["n_moved"], c["class_moved"]) == (3, "edge", True, 2, "edge")
    assert c["corner_node"] == nodes8[0]
    assert cell in rp.touched_cells(free, grid)
    far = [k for k in range(grid.n_cells) if not np.isin(rp.cell_nodes(grid, np.array([k]))[0], free).any()][0]
    assert L.classify_cell(grid, far, free, moved)["class_free"] == "outside" and far not in rp.touched_cells(free, grid)
    assert L.classify_cell(grid, cell, nodes8.copy(), None)["class_free"] == "inner"


def test_boundary_taper_matches_the_frozen_tree(tmp_path):
    path = os.path.join(FROZEN, "jd_curl/three_d/preopt.py")
    if not os.path.isfile(path) or L.sha256_file(path) != L.FROZEN_PREOPT_SHA256:
        pytest.skip("frozen tree not here")
    grid = make_grid_3d(nx=13, ny=11, nz=12, hx=1., hy=1., hz=1., unit="mm")
    u = np.random.default_rng(0).normal(size=grid.shape+(3,))
    np.save(tmp_path/"u.npy", u)
    code = ("import sys, numpy as np, hashlib; from jd_curl.three_d.grid import make_grid_3d; from jd_curl.three_d.preopt import boundary_taper;"
            f"g = make_grid_3d(nx=13, ny=11, nz=12, hx=1., hy=1., hz=1., unit='mm'); t, _ = boundary_taper(np.load(sys.argv[1]), g, 4);"
            "print(hashlib.sha256(np.ascontiguousarray(t).tobytes()).hexdigest())")
    env = dict(os.environ, PYTHONPATH=FROZEN, OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    out = subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path/"u.npy")], env=env, cwd=str(tmp_path), capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    mine = L.boundary_taper(u, grid, 4)
    assert hashlib.sha256(mine.tobytes()).hexdigest() == out.stdout.strip().splitlines()[-1]
    assert L.array_sha256(mine) == out.stdout.strip().splitlines()[-1]


# ---- packs, records, guard -------------------------------------------------------------------------------------------------------------------
def make_pack(tmp_path, d):
    base = tmp_path/"t7"
    (base/"R").mkdir(parents=True)
    buf = io.BytesIO()
    np.savez(buf, d=d)
    data = buf.getvalue()
    rel = "unitx/a/disp.npz"
    with tarfile.open(base/"R/unitx.tar", "w", format=tarfile.PAX_FORMAT) as tf:
        info = tarfile.TarInfo(rel)
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with open(base/"move.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["root", "relpath", "bytes", "sha256", "unit", "class"])
        w.writerow(["R", rel, len(data), hashlib.sha256(data).hexdigest(), "unitx", "M"])
    with open(base/"packs.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["root", "unit", "tar"])
        w.writerow(["R", "unitx", "R/unitx.tar"])
    return base, rel, data


def test_tar_packs_read_check_and_convert(tmp_path, monkeypatch):
    grid = small_grid(5, 6, 7)
    d = np.random.default_rng(1).normal(size=(3,)+grid.shape).astype(np.float32)
    base, rel, data = make_pack(tmp_path, d)
    packs = L.TarPacks(str(base))
    got, digest = packs.read("R", rel)
    assert got == data and digest == hashlib.sha256(data).hexdigest()
    d64, u = L.disp_to_u(got, grid)
    assert d64.dtype == np.float64 and np.array_equal(d64, d.astype(np.float64))
    assert np.array_equal(u[..., 2], d64[0]) and np.array_equal(u[..., 0], d64[2])
    monkeypatch.setitem(L.ROOTS, "R", str(tmp_path/"local"))
    assert packs.read_local_or_pack("R", rel)[2] == "pack"
    (tmp_path/"local/unitx/a").mkdir(parents=True)
    (tmp_path/"local/unitx/a/disp.npz").write_bytes(data)
    assert packs.read_local_or_pack("R", rel)[2] == "local"
    (tmp_path/"local/unitx/a/disp.npz").write_bytes(data[:-1]+bytes([data[-1] ^ 1]))
    assert packs.read_local_or_pack("R", rel)[2] == "pack"
    packs.close()
    rows = (base/"move.tsv").read_text().splitlines()
    parts = rows[1].split("\t")
    parts[3] = "0"*64
    (base/"move.tsv").write_text("\n".join([rows[0], "\t".join(parts)])+"\n")
    with pytest.raises(ValueError):
        L.TarPacks(str(base)).read("R", rel)
    with pytest.raises(KeyError):
        L.TarPacks(str(base)).read("R", "unitx/other.npz")


def test_round_rows():
    inner = dict(iterations=300, evaluations=317, stop="inner_cap", energy_first=10., energy=2., g_inf=1., min_j_first=-1., min_j=.002, max_gap_first=1.05,
                 max_gap=.048, active_points=7, max_move_mm=.5, n_moved=9)
    rec = dict(rounds=[dict(round=0, rho=100., radius=1, n_seed=3, n_free=20, n_cells=30, n_extra_points=0, inner=inner,
                            certificate=dict(status="certified_feasible", n_infeasible=0), n_located=None)])
    row = L.round_rows(rec)[0]
    assert row["energy_drop"] == 8. and row["stop"] == "inner_cap" and set(L.INNER_KEYS) <= set(row)


def test_guard_text():
    assert L.guard_text("position 3, arm ants_s, 12 cells")
    for bad in ("OASIS_OAS1_9999_MR1", "LPBA40_S99", "S98__S99", "9998-9999", "OAS1_9999"):      # obviously fake identifiers
        assert not L.guard_text(bad)
    assert not L.guard_text("pair xyz1", tokens={"xyz1"})


def fake_repair(free, n_moved):
    inner = dict(iterations=300, evaluations=310, stop="inner_cap", energy_first=5., energy=1., g_inf=.5, min_j_first=-.2, min_j=.003, max_gap_first=.25,
                 max_gap=.047, active_points=11, max_move_mm=.1, n_moved=n_moved)
    return dict(eps=.05, attempt=dict(n_free_nodes=len(free)), rounds=[dict(round=0, rho=100., radius=1, n_seed=1, n_free=len(free), n_cells=8,
                                                                               n_extra_points=0, inner=inner, certificate=dict(status="certified_feasible", n_infeasible=0))])


def test_one_output_b_with_and_without_the_pre_repair_field():
    import ph6
    u, grid = folded(n=10, seed=17, amplitude=.6)
    sm = L.sampled_min(u, grid)
    rp = L.repair_rules()
    # free nodes: the 8 nodes of the cell holding the minimum, minus those on a face; the repair moves the free nodes a little
    nodes8 = rp.cell_nodes(grid, np.array([sm["cell"]]))[0]
    z, y, x = np.unravel_index(nodes8, grid.shape)
    interior = (z > 0) & (z < grid.shape[0]-1) & (y > 0) & (y < grid.shape[1]-1) & (x > 0) & (x < grid.shape[2]-1)
    free = np.sort(nodes8[interior])
    assert len(free)
    values = u.reshape(-1, 3)[free]*.5
    out_u = L.apply_attempt(u, free, values)
    row, problems = ph6.one_output_b(grid, u, out_u, free, values, fake_repair(free, len(free)), lower_bound=-np.inf)
    assert not problems, problems
    sm2 = L.sampled_min(out_u, grid)
    assert row["sampled"] == sm2["sampled"] and row["n_moved_nodes"] == len(free)
    assert row["pre_value"] == L.point_J(u, grid, sm2["set"], sm2["cell"], sm2["point"])
    # LPBA40-style: no pre-repair field; the pre-repair value is known only when no node of the cell is free
    row2, problems2 = ph6.one_output_b(grid, None, out_u, free, values, fake_repair(free, len(free)), lower_bound=-np.inf)
    assert not problems2 and row2["n_moved"] is None
    assert (row2["pre_value"] is None) == (row2["class_free"] != "outside")
    # a wrong values array is caught
    bad, problems3 = ph6.one_output_b(grid, u, out_u, free, values+1e-3, fake_repair(free, len(free)), lower_bound=-np.inf)
    assert problems3


# ---- the summaries (the formal run's item-A summary read its rows one column off; these tests pin the wiring) ----------------------------------
def synthetic_a(seed=0):
    rng = np.random.default_rng(seed)
    rows, dists = [], {}
    for key, arms in (("oasis", ["ants_s", "deeds", "voxelmorph"]), ("lpba", ["ants_s"])):
        for arm in arms:
            for pos in range(int(rng.integers(3, 7))):
                n = int(rng.integers(1, 9))
                dist = rng.integers(0, 12, size=n)
                n_in = int((dist >= L.CROP).sum())
                brain = int(rng.integers(0, n+1))
                ex, ev = L.brain_answers(n, brain, n_in)
                rows.append(dict(set=key, arm=arm, position=pos, n_infeasible=n, n_uncertain=0, brain_infeasible=brain, in_coverage=n_in,
                                 outside_coverage=n-n_in, min_face_distance=int(dist.min()), exists_brain_and_coverage=ex, all_brain_in_coverage=ev))
                dists[(key, arm, pos)] = dist
    return rows, dists


def test_aggregate_a_wiring():
    import ph6
    rows, dists = synthetic_a()
    lines, by_arm = ph6.aggregate_a(rows, dists, arms=["ants_s", "deeds", "voxelmorph"])
    head, body = by_arm[0], [dict(zip(by_arm[0], r)) for r in by_arm[1:]]
    assert head == ph6.BY_ARM_COLS
    for b in body:
        sel = [r for r in rows if (b["set"] == "both" or r["set"] == b["set"]) and (b["arm"] == "TOTAL" or r["arm"] == b["arm"])]
        assert b["cells_in"]+b["cells_out"] == b["cells_total"] == sum(r["n_infeasible"] for r in sel)
        assert b["cells_in"] == sum(int((dists[(r["set"], r["arm"], r["position"])] >= 2).sum()) for r in sel)
        assert b["fields_brain_gt0"] == sum(r["brain_infeasible"] > 0 for r in sel) and b["cells_brain"] == sum(r["brain_infeasible"] for r in sel)
        assert b["fields_some_in"] == sum(r["in_coverage"] > 0 for r in sel) and b["fields_all_in"] == sum(r["outside_coverage"] == 0 for r in sel)
        assert b["fields_none_in"] == sum(r["in_coverage"] == 0 for r in sel)
        assert b["exists_yes"]+b["exists_no"]+b["exists_undetermined"] == b["fields"] == len(sel)
        assert b["all_yes"]+b["all_no"]+b["all_undetermined"]+b["all_na"] == b["fields"]
        assert b["field_min_dist_median"] == float(np.median([r["min_face_distance"] for r in sel]))
        assert b["dist_min"] == min(int(dists[(r["set"], r["arm"], r["position"])].min()) for r in sel)
        assert sum(b[c] for c in ph6.BIN_COLS) == b["cells_total"]
    # the arms add up to each set's TOTAL, the sets to 'both'
    for key in ("oasis", "lpba"):
        tot = next(b for b in body if b["set"] == key and b["arm"] == "TOTAL")
        parts = [b for b in body if b["set"] == key and b["arm"] != "TOTAL"]
        for c in ph6.A_ADDITIVE:
            assert sum(b[c] for b in parts) == tot[c], c
    both = next(b for b in body if b["set"] == "both")
    for c in ph6.A_ADDITIVE:
        assert both[c] == sum(b[c] for b in body if b["arm"] == "TOTAL" and b["set"] != "both"), c
    # the record split: every count of every line (fields, all in, mixed, none in, exists yes / no / undetermined)
    split = [x for x in lines if " brain cells " in x and " fields; " in x]
    assert len(split) == 4
    for key in ("oasis", "lpba"):
        for b, name in ((True, "brain cells > 0"), (False, "brain cells = 0")):
            sel = [r for r in rows if r["set"] == key and (r["brain_infeasible"] > 0) == b]
            want = (f"  {key} {name}: {len(sel)} fields; all in coverage {sum(r['outside_coverage'] == 0 for r in sel)};"
                    f" mixed {sum(r['in_coverage'] > 0 and r['outside_coverage'] > 0 for r in sel)}; none in coverage {sum(r['in_coverage'] == 0 for r in sel)};"
                    f" exists brain & coverage yes / no / undetermined {sum(r['exists_brain_and_coverage'] == 'yes' for r in sel)} /"
                    f" {sum(r['exists_brain_and_coverage'] == 'no' for r in sel)} / {sum(r['exists_brain_and_coverage'] == 'undetermined' for r in sel)}")
            assert want in split, want
    # and the synthetic rows really exercise each count (else the line above proves little)
    assert any(r["in_coverage"] == 0 for r in rows) and any(r["in_coverage"] > 0 and r["outside_coverage"] > 0 for r in rows)
    assert any(r["outside_coverage"] == 0 and r["in_coverage"] > 0 for r in rows)
    assert {r["exists_brain_and_coverage"] for r in rows} >= {"yes", "no"}


def test_aggregate_a_refuses_rows_that_disagree_with_the_distances():
    import ph6
    rows, dists = synthetic_a(1)
    rows[0] = dict(rows[0], in_coverage=rows[0]["in_coverage"]+1, outside_coverage=rows[0]["outside_coverage"]-1)
    with pytest.raises(ValueError):
        ph6.aggregate_a(rows, dists, arms=["ants_s", "deeds", "voxelmorph"])


def test_read_a_private(tmp_path):
    import ph6
    grid = small_grid(9, 10, 11)
    rng = np.random.default_rng(2)
    cells = tmp_path/"a_cells"
    cells.mkdir()
    lines = [ph6.A_COLS[:3]+["pair"]+ph6.A_COLS[3:]]
    for pos in range(3):
        ids = np.sort(rng.choice(grid.n_cells, size=4, replace=False))
        dist = L.face_distance(ids, grid)
        n_in = int((dist >= 2).sum())
        ex, ev = L.brain_answers(4, 2, n_in)
        np.savez(cells/f"oasis_ants_s_p{pos}.npz", ids=ids, dist=dist)
        lines.append(["oasis", "ants_s", pos, f"pair{pos}", 4, 0, 2, n_in, 4-n_in, int(dist.min()), ex, ev])
    (tmp_path/"a.csv").write_text(ph6.table(lines))
    rows, dists, pairs, problems = ph6.read_a_private(tmp_path/"a.csv", cells, lambda k, p: grid)
    assert not problems and len(rows) == 3 and pairs[("oasis", "ants_s", 1)] == "pair1"
    ph6.aggregate_a(rows, dists, arms=["ants_s"])
    np.savez(cells/"oasis_ants_s_p1.npz", ids=np.sort(rng.choice(grid.n_cells, size=4, replace=False)), dist=dists[("oasis", "ants_s", 1)])
    assert ph6.read_a_private(tmp_path/"a.csv", cells, lambda k, p: grid)[3]


def test_aggregate_b_reads_back_its_table():
    import ph6
    rng = np.random.default_rng(4)
    rows = []
    for key, n in (("oasis", 6), ("lpba", 3)):
        for pos in range(n):
            cf = ["outside", "edge", "inner"][int(rng.integers(0, 3))]
            v = float(rng.uniform(1e-6, 1e-3))
            rows.append(dict(set=key, position=pos, sampled=v, where="corner", face_distance=30, n_free=0 if cf == "outside" else 3, class_free=cf,
                             n_moved=None if key == "lpba" else 0, class_moved=None if key == "lpba" else "outside", touched=cf != "outside",
                             corner4_n_free=0, corner4_n_moved=None if key == "lpba" else 0, pre_value=v if key == "oasis" or cf == "outside" else None,
                             pre_value_source="x", eps=.05, rounds=int(rng.integers(1, 3)), last_rho=100., last_min_j=float(rng.uniform(1e-4, .01)),
                             last_max_gap=.047, last_active_points=int(rng.integers(1000, 5000)), last_stop="inner_cap", last_iterations=300,
                             last_g_inf=float(rng.uniform(1, 9)), n_free_nodes=100, n_moved_nodes=None if key == "lpba" else 40, lower_bound=1e-7))
    cols = list(rows[0])
    cell = lambda v: repr(v) if isinstance(v, float) else v      # noqa: E731
    text = ph6.table([cols]+[[cell(r[c]) for c in cols] for r in rows])
    back = [ph6.parse_b_row(r) for r in csv.DictReader(io.StringIO(text))]
    for key in ("oasis", "lpba"):
        assert ph6.aggregate_b(back, key) == ph6.aggregate_b(rows, key)
    block = "\n".join(ph6.aggregate_b(back, "oasis"))
    assert f"free-node class edge: {sum(r['set'] == 'oasis' and r['class_free'] == 'edge' for r in rows)};" in block


def test_energy_rows():
    import ph6
    rep = fake_repair(np.arange(3), 3)
    rep["rounds"].append(dict(rep["rounds"][0], round=1, rho=1000., inner=dict(rep["rounds"][0]["inner"], energy_first=4., energy=3.)))
    er = ph6.energy_rows("oasis", 7, rep)
    assert [e["round"] for e in er] == [0, 1] and all(e["rounds"] == 2 and e["position"] == 7 for e in er)
    assert er[0]["relative_drop"] == (5.-1.)/5. and er[1]["relative_drop"] == .25 and set(ph6.ENERGY_COLS) <= set(er[0])
