"""PH6 (runs/20261125-ph6/任务书.md; post hoc, descriptive, outside both preregistrations): the functions of items A and B.

Nothing here reads an image, a label, a segmentation, a brain mask or anything under data/.  Fields come in as arrays; the T7 packs are read
member by member into memory (TarPacks), never extracted to disk, each member's sha256 checked against move.tsv first.

Item A -- where are the cells the Jacobian-only certificate proves to hold a point with J <= 0?
  certify_bl1_cells    bayesreg.eval.holdout.certify_field_bl1(u, grid, brain_nodes=None, split_cells=True), called unchanged; the (code, lower) arrays
                       of the one cert_eval.cell_pass call it makes are kept by a pass-through spy on that module attribute (no file of bayesreg/ or
                       jd_curl/ is changed).  The ids are the cells with code == cert_eval.INFEASIBLE.
  face_distance        per cell (lower-corner node (cz, cy, cx), cell ids in C order over grid.cell_shape as cert_eval.cell_summary uses them):
                       min(cz, nz-2-cz, cy, ny-2-cy, cx, nx-2-cx), the distance in voxels from the cell's nearest node to the nearest face.
  in_coverage          the central-difference coverage: bayesreg/eval/metrics.py central_det crops [2:-2, 2:-2, 2:-2] of the node (= voxel) array, so the
                       counted nodes are 2 <= i <= n-3 on every axis; a cell is in coverage iff all 8 of its nodes are, iff face_distance >= 2.
  brain_answers        what the record's brain count (certificate.cells.regions.brain.infeasible) and the coverage counts decide without the mask.

Item B -- the smallest sampled J of a method output and the repair:
  sampled_min          the loop of runs/20261122-ms-d4/posthoc_minj.py (Gauss27 then closed27 per tile of 32768 cells, the same comparisons), keeping the
                       cell and the point of each set's minimum as well.
  point_J              J of one (set, cell, point), computed on the whole tile of the same slicing (the same matmul shapes as the scan).
  boundary_taper       copy of eb808be jd_curl/three_d/preopt.py:617-624 (the frozen tree's, sha256 367ee3db...): the repair's input is the tapered T88 field.
  repair rules         experiments/ef/repair.py imported as it is (cell_nodes, touched_cells, union53): the penalty acts on touched_cells(free) at
                       the 53 points (plus lattice points of located cells from the second round on).
"""
import csv
import hashlib
import importlib.util
import io
import os
import re
import sys
import tarfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from jd_curl.three_d.cell_q1 import cell_tiles             # noqa: E402
from jd_curl.three_d.grid import make_grid_3d              # noqa: E402
from bayesreg.geom import q1                               # noqa: E402
from bayesreg.eval import cert_eval, holdout               # noqa: E402
from bayesreg.eval.fields import array_sha256, d_to_u      # noqa: E402

T7 = "/mnt/e/seq_vp_tag_offload_20261124"
ROOTS = {"R": "/home/rmcfz/seq_vp_tag_results", "H": "/mnt/d/seq_vp_tag_holdout_B_v1"}
CROP = 2                       # bayesreg/eval/metrics.py central_det: [2:-2, 2:-2, 2:-2]
TILE = 32768                   # runs/20261122-ms-d4/posthoc_minj.py TILE
THRESHOLDS = (.05, .01, .001)  # posthoc_minj.py THRESHOLDS
KINDS = {0: "corner", 1: "edge midpoint", 2: "face centre", 3: "body centre"}
TAPER_L = 4                    # experiments/mc0/mc0_core.py TAPER (he_core.frozen_settings t88.taper); checked by the recorded tapered_u_sha256
FROZEN_PREOPT_SHA256 = "367ee3dbe0577affbb4dd5aa6da91f96c7eb578ce3f3136ab4a87543825adccc"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def grid_from(record_grid):
    """make_grid_3d from a {shape_zyx, spacing_xyz, origin_xyz, unit} record (line.json grid, evalspec grid)."""
    nz, ny, nx = record_grid["shape_zyx"]
    hx, hy, hz = record_grid["spacing_xyz"]
    x0, y0, z0 = record_grid["origin_xyz"]
    return make_grid_3d(nx=nx, ny=ny, nz=nz, hx=hx, hy=hy, hz=hz, x0=x0, y0=y0, z0=z0, unit=record_grid["unit"])


# ---- the T7 packs ---------------------------------------------------------------------------------------------------------------------
class TarPacks:
    """Members of the T7 packs by (root, relpath): move.tsv gives the unit, bytes and sha256, packs.tsv the tar.  A member is read whole into memory
    (tarfile.extractfile), its length and sha256 checked before anything uses it.  Nothing is written to disk.  No listing is printed (paths hold ids)."""

    def __init__(self, base=T7):
        self.base = base
        self.moves, self.packs, self.open = {}, {}, {}
        with open(os.path.join(base, "move.tsv"), newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                self.moves[(row["root"], row["relpath"])] = dict(bytes=int(row["bytes"]), sha256=row["sha256"], unit=row["unit"])
        with open(os.path.join(base, "packs.tsv"), newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                self.packs[(row["root"], row["unit"])] = row["tar"]

    def row(self, root, relpath):
        if (root, relpath) not in self.moves:
            raise KeyError(f"not in move.tsv: root {root}, a member of {len(relpath)} characters")
        return self.moves[(root, relpath)]

    def tar_of(self, root, relpath):
        return os.path.join(self.base, self.packs[(root, self.row(root, relpath)["unit"])])

    def read(self, root, relpath):
        """(bytes, sha256) of a member, checked against move.tsv."""
        row = self.row(root, relpath)
        path = self.tar_of(root, relpath)
        if path not in self.open:
            self.open[path] = tarfile.open(path, mode="r:")
        tf = self.open[path]
        member = tf.getmember(relpath)
        if not (member.isfile() or member.islnk()):
            raise ValueError("a pack member that is not a regular file")
        data = tf.extractfile(member).read()
        digest = sha256_bytes(data)
        if len(data) != row["bytes"] or digest != row["sha256"]:
            raise ValueError("a pack member differs from move.tsv (length or sha256)")
        return data, digest

    def read_local_or_pack(self, root, relpath):
        """A restored copy under the root if its sha256 equals move.tsv's, else the pack member.  (bytes, sha256, 'local' | 'pack').  Dev only."""
        row = self.row(root, relpath)
        local = os.path.join(ROOTS[root], relpath)
        if os.path.isfile(local) and os.path.getsize(local) == row["bytes"]:
            with open(local, "rb") as fh:
                data = fh.read()
            if sha256_bytes(data) == row["sha256"]:
                return data, row["sha256"], "local"
        data, digest = self.read(root, relpath)
        return data, digest, "pack"

    def close(self):
        for tf in self.open.values():
            tf.close()
        self.open = {}


def npz_member(data, key):
    """One array of an npz held in memory (no pickle), as an owned C-order array."""
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return np.ascontiguousarray(np.array(z[key]))


def disp_to_u(data, grid):
    """disp.npz bytes -> (d float64, u = d_to_u(d, spacing)): bayesreg.eval.fields.read_disp's conversion (float32 or float64 -> float64, exact) and
    the evaluation's u = h d (holdout.score_d)."""
    raw = npz_member(data, "d")
    if raw.dtype.kind != "f" or raw.dtype.itemsize not in (4, 8) or raw.shape != (3,)+tuple(grid.shape):
        raise ValueError(f"disp.npz:d {raw.dtype} {raw.shape}")
    d = np.ascontiguousarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(d)):
        raise ValueError("disp.npz:d non-finite")
    return d, d_to_u(d, grid.spacing)


# ---- item A ---------------------------------------------------------------------------------------------------------------------------------
def certify_bl1_cells(u, grid):
    """(record, code, lower): the evaluation's BL1 jacobian_only record of u (holdout.certify_field_bl1, unchanged, brain_nodes None) and the
    per-cell outcome codes and lower bounds of the cert_eval.cell_pass call inside it."""
    seen = []
    original = cert_eval.cell_pass

    def keep(*args, **kwargs):
        out = original(*args, **kwargs)
        seen.append(out)
        return out

    cert_eval.cell_pass = keep
    try:
        record = holdout.certify_field_bl1(u, grid, brain_nodes=None, split_cells=True)
    finally:
        cert_eval.cell_pass = original
    if len(seen) != 1:
        raise RuntimeError(f"certify_field_bl1 called cell_pass {len(seen)} times, expected once")
    code, lower = seen[0]
    return record, code, lower


def cell_zyx(ids, grid):
    return np.unravel_index(np.asarray(ids, dtype=np.int64), grid.cell_shape)


def face_distance(ids, grid):
    cz, cy, cx = cell_zyx(ids, grid)
    nz, ny, nx = grid.shape
    return np.minimum.reduce([cz, nz-2-cz, cy, ny-2-cy, cx, nx-2-cx]).astype(np.int64)


def in_coverage(ids, grid, crop=CROP):
    return face_distance(ids, grid) >= crop


def coverage_node_mask(grid, crop=CROP):
    """The nodes metrics.central_det counts: the slice [crop:-crop] on each axis of the node array (for the tests)."""
    m = np.zeros(grid.shape, dtype=bool)
    m[crop:-crop, crop:-crop, crop:-crop] = True
    return m


def brain_answers(n_inf, n_brain, n_in):
    """From counts only (no mask): n_inf certified cells, n_brain of them in the evaluation's brain mask (record), n_in of them in coverage.
    exists:  is some certified cell both in the brain mask and in coverage?  yes if n_in > n_inf - n_brain (pigeonhole), no if n_brain == 0 or n_in == 0.
    all:     are all certified brain cells in coverage?  yes if n_in == n_inf (or n/a if n_brain == 0), no if n_in < n_brain.
    Otherwise 'undetermined' (to know it, the mask would have to be read; it is not)."""
    if not 0 <= n_brain <= n_inf or not 0 <= n_in <= n_inf:
        raise ValueError((n_inf, n_brain, n_in))
    if n_brain == 0 or n_in == 0:
        exists = "no"
    elif n_in > n_inf-n_brain:
        exists = "yes"
    else:
        exists = "undetermined"
    if n_brain == 0:
        every = "n/a"
    elif n_in == n_inf:
        every = "yes"
    elif n_in < n_brain:
        every = "no"
    else:
        every = "undetermined"
    return exists, every


# ---- item B ---------------------------------------------------------------------------------------------------------------------------------
def boundary_taper(u, grid, L=TAPER_L):
    """Copy of eb808be jd_curl/three_d/preopt.py:617-624 (same expressions and order; readonly_copy's copy without the read-only flag)."""
    rs = []
    for n in grid.shape:
        k = np.arange(n)
        rs.append(np.minimum(np.minimum(k, n-1-k)/float(L), 1.))
    w = rs[0][:, None, None]*rs[1][None, :, None]*rs[2][None, None, :]
    return np.array(w[..., None]*np.asarray(u, dtype=np.float64), dtype=np.float64, copy=True, order="C")


def point_sets(grid):
    sets = (("gauss27", q1.gauss27(grid)), ("closed27", q1.closed27(grid)))
    kind = [int(sum(c == .5 for c in pt)) for pt in sets[1][1].points]
    if not (sorted(kind).count(0) == 8 and kind[13] == 3):
        raise AssertionError("closed27 point order")
    return sets, kind


def sampled_min(u, grid, tile_size=TILE):
    """posthoc_minj.one_pair's loop on a node_field-validated u, keeping (value, cell, point) of each set's first minimum.  Returns a dict:
    gauss, closed, sampled (values); where ('Gauss27 point' or the closed27 kind, as posthoc_minj); set, cell, point of the sampled minimum;
    centre (smallest body-centre J); below {threshold: cells whose smallest sampled J is below it}."""
    u = q1.node_field(u, grid)
    sets, kind = point_sets(grid)
    best = {name: (np.inf, -1, -1) for name, _ in sets}
    centre, below = np.inf, {t: 0 for t in THRESHOLDS}
    for tile in cell_tiles(grid, tile_size):
        cell_min = None
        for name, ops in sets:
            Jt = q1.tile_geometry(u, ops, tile=tile).J
            k = int(Jt.argmin())
            if Jt.flat[k] < best[name][0]:
                best[name] = (float(Jt.flat[k]), tile.start+k//Jt.shape[1], k % Jt.shape[1])
            m = Jt.min(axis=1)
            cell_min = m if cell_min is None else np.minimum(cell_min, m)
            if name == "closed27":
                centre = min(centre, float(Jt[:, 13].min()))
        for t in THRESHOLDS:
            below[t] += int((cell_min < t).sum())
    g, c = best["gauss27"], best["closed27"]
    use = "gauss27" if g[0] < c[0] else "closed27"
    b = best[use]
    return dict(gauss=g[0], closed=c[0], sampled=min(g[0], c[0]), where="Gauss27 point" if use == "gauss27" else KINDS[kind[b[2]]],
                set=use, cell=int(b[1]), point=int(b[2]), centre=centre, below={str(t): below[t] for t in THRESHOLDS}, n_cells=grid.n_cells)


def point_J(u, grid, set_name, cell, point, tile_size=TILE):
    """J of u at (set, cell, point), from the whole tile of the scan's slicing that holds the cell."""
    u = q1.node_field(u, grid)
    ops = dict(point_sets(grid)[0])[set_name]
    start = (cell//tile_size)*tile_size
    tile = slice(start, min(start+tile_size, grid.n_cells))
    return float(q1.tile_geometry(u, ops, tile=tile).J[cell-start, point])


def repair_rules():
    """experiments/ef/repair.py, loaded as it is (no torch at import)."""
    name = "ph6_ef_repair"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "experiments/ef/repair.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def corner_nodes(grid, cell, point_xyz):
    """For a closed27 corner (x, y, z) in {0, 1}^3 of `cell`: (the corner node, the 4 nodes its Q1 J depends on: the corner and its three edge
    neighbours inside the cell).  None for a point that is not a corner."""
    if any(c not in (0., 1.) for c in point_xyz):
        return None
    cz, cy, cx = (int(a[0]) for a in cell_zyx([cell], grid))
    _, ny, nx = grid.shape
    x, y, z = (int(c) for c in point_xyz)

    def node(a, b, c):
        return ((cz+c)*ny+cy+b)*nx+cx+a
    corner = node(x, y, z)
    return corner, np.array([corner, node(1-x, y, z), node(x, 1-y, z), node(x, y, 1-z)], dtype=np.int64)


def node_class(count, total=8):
    return "inner" if count == total else "outside" if count == 0 else "edge"


def classify_cell(grid, cell, free_sorted, moved_mask=None, point_xyz=None):
    """The 8 nodes of `cell` against the free nodes (sorted ids, repair.npz nodes) and the moved nodes (bool over all nodes, output != pre-repair).
    touched = the cell is in repair.touched_cells(free) (some node free) = the penalty acts on it."""
    rp = repair_rules()
    nodes = rp.cell_nodes(grid, np.array([cell]))[0]
    free = np.isin(nodes, free_sorted)
    out = dict(nodes=nodes.tolist(), n_free=int(free.sum()), class_free=node_class(int(free.sum())), touched=bool(free.any()))
    if moved_mask is not None:
        moved = moved_mask.reshape(-1)[nodes]
        out.update(n_moved=int(moved.sum()), class_moved=node_class(int(moved.sum())))
    if point_xyz is not None:
        cn = corner_nodes(grid, cell, point_xyz)
        if cn is not None:
            out.update(corner_node=int(cn[0]), corner4_n_free=int(np.isin(cn[1], free_sorted).sum()))
            if moved_mask is not None:
                out["corner4_n_moved"] = int(moved_mask.reshape(-1)[cn[1]].sum())
    return out


def moved_nodes(out_u, pre_u):
    """bool (nz, ny, nx): some component of the node differs bit for bit between the two fields."""
    a = np.ascontiguousarray(out_u, dtype=np.float64).view(np.uint64)
    b = np.ascontiguousarray(pre_u, dtype=np.float64).view(np.uint64)
    return np.any(a != b, axis=-1)


def apply_attempt(pre_u, nodes, values):
    """The repair's v: pre_u with the free nodes at their final values (repair.repair_field: v = u.copy(); v[free] = x)."""
    v = np.array(pre_u, dtype=np.float64, copy=True, order="C")
    v.reshape(-1, 3)[np.asarray(nodes, dtype=np.int64)] = values
    return v


def round_rows(repair_record):
    """What repair.json keeps of each round and its inner solver (repair.repair_field's rounds; repair.lbfgs's record)."""
    rows = []
    for r in repair_record["rounds"]:
        inner = r["inner"]
        rows.append(dict(round=r["round"], rho=r["rho"], radius=r["radius"], n_seed=r["n_seed"], n_free=r["n_free"], n_cells=r["n_cells"],
                         n_extra_points=r["n_extra_points"], n_located=r.get("n_located"), n_new_extra_points=r.get("n_new_extra_points"),
                         iterations=inner["iterations"], evaluations=inner["evaluations"], stop=inner["stop"], energy_first=inner["energy_first"],
                         energy=inner["energy"], energy_drop=inner["energy_first"]-inner["energy"], g_inf=inner["g_inf"], min_j_first=inner["min_j_first"],
                         min_j=inner["min_j"], max_gap_first=inner["max_gap_first"], max_gap=inner["max_gap"], active_points=inner["active_points"],
                         max_move_mm=inner["max_move_mm"], n_moved=inner["n_moved"], certificate_status=r["certificate"]["status"],
                         certificate_n_infeasible=r["certificate"]["n_infeasible"]))
    return rows


INNER_KEYS = ("iterations", "evaluations", "stop", "energy_first", "energy", "g_inf", "min_j_first", "min_j", "max_gap_first", "max_gap", "active_points",
              "max_move_mm", "n_moved")


# ---- identifiers ----------------------------------------------------------------------------------------------------------------------------
ID_PATTERN = re.compile(r"OAS[0-9_]|OASIS_|LPBA40_S|(?<![A-Za-z])S\d\d(?!\d)|(?<!\d)\d{4}[-_]\d{4}(?!\d)")


def guard_text(text, tokens=()):
    """True if the text holds none of the tokens and no identifier-shaped string (posthoc3.py's guard, plus LPBA40_S)."""
    return not (any(t in text for t in tokens if len(t) >= 3) or ID_PATTERN.search(text))
