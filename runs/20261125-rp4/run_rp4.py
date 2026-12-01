"""RP4 (runs/20261125-rp4/任务书.md, plan.md): the repair step of CertWarp (Hx24-RF05-F1200-v4) repeated twice more, R2 and R3, on the 19 v4 pre-repair fields of HS (hs_v1, SHx24_first5 and SHx24_rest600, field_0600.npz).  R1 is HS's own repair (RSHx24_c600, RSHx24_rest600), read only.
Development pairs only; descriptive; nothing is chosen from it.  No fallback is run: a repair that does not pass is recorded as such.

A thin driver.  The repair, its fuse, its source checks, its record and the evaluation are HS's own functions: run_hs's instance of run_fl.py (run_fl.repair_one through run_fx.repair_one, RepairWithFuse(1200 s), run_fl.evaluate_all), on another instance per repetition whose batch is HS's HSBatch with
its own root (rp4_v1/r2, rp4_v1/r3) and prefix; the only function replaced is run_fl.source_of_repair, which here always looks for the field under hs_v1 (HS's own root), never under rp4_v1.  No module of experiments/ or jd_curl/ is edited.

The code: the run commit is HS's commit d5403e5 plus this package's files only (OWN_FILES); every other tracked file is HS's blob, the frozen tree is eb808be's; each child process also checks, after its work, every module file it loaded against those trees (code_check*.json).

    PYTHONPATH=<frozen>:<code> python -B <code>/runs/20261125-rp4/run_rp4.py dry-run [--commit SHA]
        the plan, the code identity, the inputs (each field's sha256 against HS's run.json, HS's repair.json and the offload manifest move.tsv), the configuration against HS's records, the start string.  No repair, no truth label, torch not imported, nothing written.
    run_rp4.py queue --commit SHA [--phase all|repairs|evaluate]
        the one unit tag-rp4-queue: the checks again, then R2's 19 repairs, R3's 19 (one child process each, serially, HS's unit environment), then the evaluation of R2 and of R3 (one child process each, CPU).  A child that fails, times out or leaves no record stops everything; nothing is retried.
    run_rp4.py repair-one --rep R --arm RSHx24 --tier T --pair P --out DIR --code-sha SHA      one child: HS's repair
    run_rp4.py evaluate --rep R --root rp4_v1/rR                                              one child: HS's evaluation (truth labels, for the metrics only)

Writes only under /home/rmcfz/seq_vp_tag_results/rp4_v1.  hs_v1 is only read.  Exit codes: 0 done, 2 usage, 8 STOP or a failed check.
"""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
EXPERIMENTS = CODE/'experiments'
sys.path.insert(0, str(EXPERIMENTS/'hs'))      # run_hs puts unv2, uf, nn, mc0, ef, fl and hs on the path itself

import run_hs as hsrun  # noqa: E402  (HS's driver, as it ran at d5403e5)

fxrun, hc, HS = hsrun.fxrun, hsrun.hc, hsrun.HS
fx, core, run = fxrun.fx, fxrun.core, fxrun.run
ALL_PAIRS = hc.ALL_PAIRS
rp = hsrun.rp                                   # rp_core: frozen_identity

HS_COMMIT = 'd5403e54618a31b9d4cf65fe3950b01ef9189657'     # hs_v1/batch.json code_sha: the commit HS's fields and repairs ran at
FROZEN_COMMIT = core.FROZEN_COMMIT
OWN_FILES = ('runs/20261125-rp4/run_rp4.py', 'runs/20261125-rp4/plan.md')
RESULTS = Path('/home/rmcfz/seq_vp_tag_results')
ROOT = RESULTS/'rp4_v1'
HS_ROOT = HS.DEFAULT_ROOT                       # /home/rmcfz/seq_vp_tag_results/hs_v1, read only
MOVE_TSV = Path('/mnt/e/seq_vp_tag_offload_20261124/move.tsv')
REPEATS = (2, 3)
SCRIPT = 'runs/20261125-rp4/run_rp4.py'
QUEUE_UNIT = 'tag-rp4-queue'
GPU_FREE_MIB = 12*1024                          # the repair caps the device at 9 GiB (mc0p.limit_device_memory)
HOME_FLOOR_GB, HOST_FLOOR_GIB = 100, 20
REPAIR_TIMEOUT = fx.REPAIR_RUNTIME_SECONDS      # 1800: HS's RuntimeMaxSec of a repair unit
EVAL_TIMEOUT = run.EVAL_RUNTIME_MAX             # 3 h: HS's RuntimeMaxSec of an evaluation unit
ROLE = 'RP4: HS\'s repair (RF05, wall_seconds 1200) repeated on HS\'s 19 v4 pre-repair fields; development pairs, descriptive, NOT a method, NOT in any result table; no fallback run'


# ---- the batches: HS's, another root and prefix ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RP4R2Cell(hc.HSCell):
    PREFIX = 'rp4r2'


@dataclass(frozen=True)
class RP4R3Cell(hc.HSCell):
    PREFIX = 'rp4r3'


class RP4Batch(hc.HSBatch):
    """HS's batch (cells, require_cell, read_images, read_truth) with the root rp4_v1/r<rep>: out_problem and root_problem then accept only that root."""

    def __init__(self, rep):
        self.REP = rep
        self.PREFIX = f'rp4r{rep}'
        self.ROOT_NAME = f'rp4_v1/r{rep}'
        self.Cell = {2: RP4R2Cell, 3: RP4R3Cell}[rep]
        super().__init__()

    def all_cells(self, root):
        """evaluate_all walks these: the repairs only (the fields are HS's, under hs_v1)."""
        return self.plan_all_repairs()


def _instance(batch):
    """run_hs._instance's lines on this batch: run_fl once more, RW's fuse, every pair allowed; and the source of a repair is always HS's field under hs_v1."""
    spec = importlib.util.spec_from_file_location(f'_{batch.PREFIX}_run_fl', EXPERIMENTS/'fl'/'run_fl.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.fl, module.decision, module.SCRIPT, module.QUEUE_UNIT = batch, hsrun.decision, SCRIPT, QUEUE_UNIT
    module.repair = fxrun.RepairWithFuse(module.repair, fx.FUSE_SECONDS)
    module.repair_allowed = lambda cell, root: True
    plain = module.source_of_repair

    def hs_source_of_repair(cell, root=None, results=None):
        return plain(cell, HS_ROOT, results)
    module.source_of_repair = hs_source_of_repair
    return module


BATCHES = {rep: RP4Batch(rep) for rep in REPEATS}
BASES = {rep: _instance(BATCHES[rep]) for rep in REPEATS}


def plan():
    """(rep, cell) in HS's order (ALL_PAIRS: the first 5, then the other 14), R2 then R3."""
    return [(rep, BATCHES[rep].repair_cell(pair)) for rep in REPEATS for pair in ALL_PAIRS]


# ---- the code ----------------------------------------------------------------------------------------------------------------------------------
def git(*args, cwd=CODE):
    done = subprocess.run(['git', *args], cwd=cwd, capture_output=True, text=True)
    return done.returncode, done.stdout, done.stderr.strip()


def _blob(data):
    return hashlib.sha1(b'blob %d\0' % len(data)+data).hexdigest()


def tree_blobs(commit, cwd):
    rc, out, err = git('ls-tree', '-r', '-z', commit, cwd=cwd)
    if rc:
        raise SystemExit(f'git ls-tree {commit}: {err}')
    blobs = {}
    for item in out.split('\0'):
        if item:
            meta, path = item.split('\t', 1)
            blobs[path] = meta.split()[2]
    return blobs


def code_identity(sha, code=CODE):
    """(record, problems): the checkout is at `sha`, its tracked files clean; against HS's commit only this package's files are added (git diff --no-renames --name-status); the frozen tree is eb808be's (rp_core.frozen_identity)."""
    problems = []
    rc, head, err = git('rev-parse', 'HEAD', cwd=code)
    if rc or head.strip() != sha:
        problems.append(f'{code} is at {head.strip() or err}, not {sha}')
    rc, status, err = git('status', '--porcelain', '--untracked-files=no', cwd=code)
    if rc or status.strip():
        problems.append(f'{code}: tracked files not clean: {status.strip()[:500] or err}')
    rc, out, err = git('diff', '--no-renames', '--name-status', '-z', HS_COMMIT, sha, cwd=code)
    tokens = out.split('\0')
    entries = [(tokens[k], tokens[k+1]) for k in range(0, len(tokens)-1, 2) if tokens[k]]
    if rc:
        problems.append(f'git diff {HS_COMMIT[:7]} {sha[:7]}: {err}')
    bad = [f'{s}\t{p}' for s, p in entries if not (s == 'A' and p in OWN_FILES)]
    if bad:
        problems.append(f'{sha[:7]} differs from HS\'s {HS_COMMIT[:7]} beyond this package\'s added files: {bad[:20]}')
    missing = [p for p in OWN_FILES if ('A', p) not in entries]
    if missing:
        problems.append(f'{sha[:7]} does not add {missing}')
    frozen, frozen_problems = rp.frozen_identity(core.FROZEN, FROZEN_COMMIT, code)
    problems += frozen_problems
    return dict(sha=sha, hs_commit=HS_COMMIT, entries=[f'{s}\t{p}' for s, p in entries], frozen=frozen, same=not problems,
                rule='every tracked file of HS\'s commit is byte for byte the same at this commit (only this package\'s files are added); the frozen tree is eb808be\'s'), problems


def loaded_code_check(code=CODE):
    """After the work of a child: every module file this process loaded from the checkout or the frozen tree, against HS's commit (this package's files: against HEAD) and eb808be."""
    code, frozen = code.resolve(), core.FROZEN.resolve()
    hs_blobs, head_blobs, frozen_blobs = tree_blobs(HS_COMMIT, code), tree_blobs('HEAD', code), tree_blobs(FROZEN_COMMIT, code)
    files, bad = {}, []
    for name, module in list(sys.modules.items()):
        f = getattr(module, '__file__', None)
        if not isinstance(f, str) or not os.path.isabs(f) or not os.path.isfile(f):
            continue                                    # e.g. torch's ops namespaces carry a relative __file__ ('_ops.py'), not a file of this process
        p = Path(f).resolve()
        if frozen in p.parents:
            rel, want, where = str(p.relative_to(frozen)), frozen_blobs, 'eb808be'
        elif code in p.parents:
            rel = str(p.relative_to(code))
            want, where = (head_blobs, 'HEAD (own)') if rel in OWN_FILES else (hs_blobs, 'd5403e5')
        else:
            continue
        blob = _blob(p.read_bytes())
        same = want.get(rel) == blob
        files[rel] = dict(tree=where, same=same)
        if not same:
            bad.append(f'{rel} ({where})')
    return dict(n_files=len(files), not_same=bad, same=not bad, files=files, utc=run.utc()), bad


# ---- the inputs and the configuration --------------------------------------------------------------------------------------------------------------
def move_pins(path=MOVE_TSV):
    """{relpath under the results root: sha256} of hs_v1's offloaded files; None when the drive is not there."""
    if not Path(path).is_file():
        return None
    pins = {}
    with open(path, encoding='utf-8') as f:
        header = f.readline().rstrip('\n').split('\t')
        i_root, i_rel, i_sha = header.index('root'), header.index('relpath'), header.index('sha256')
        for line in f:
            cols = line.rstrip('\n').split('\t')
            if cols[i_root] == 'R' and cols[i_rel].startswith('hs_v1/'):
                pins[cols[i_rel]] = cols[i_sha]
    return pins


def r1_dir(pair):
    return HS.run_dir(HS_ROOT, HS.repair_cell(pair))


def expected_config():
    """The settings run_fl.repair_one builds (repair.RepairConfig(eps=fl.REPAIR_EPS) through the fuse) and configuration C as run.certificate_config() gives it."""
    base = BASES[REPEATS[0]]
    settings = base.repair.RepairConfig(eps=BATCHES[REPEATS[0]].REPAIR_EPS)
    return asdict(settings), asdict(run.certificate_config())


def input_problems(out=lambda text: None, *, hash_fields=True):
    """Each pair: HS's field (run.json's checkpoint, its sha256 against run.json, HS's repair.json source and move.tsv), R1's repair.json (HS's commit, config, certificate config) against what this code builds."""
    problems = []
    hs_batch = run.read_json(HS_ROOT/'batch.json') or {}
    if hs_batch.get('code_sha') != HS_COMMIT or hs_batch.get('frozen_commit') != FROZEN_COMMIT:
        problems.append(f"hs_v1/batch.json: code {hs_batch.get('code_sha')}, frozen {hs_batch.get('frozen_commit')}")
    caps = hs_batch.get('caps') or {}
    out(f"hs_v1/batch.json: code {hs_batch.get('code_sha')}, frozen {hs_batch.get('frozen_commit')}, repair_wall_seconds {caps.get('repair_wall_seconds')}, repair_runtime_seconds {caps.get('repair_runtime_seconds')}, memory_max {caps.get('memory_max')}, nice {caps.get('nice')}, device_gib {caps.get('device_gib')}")
    if caps.get('repair_wall_seconds') != fx.FUSE_SECONDS or caps.get('repair_runtime_seconds') != REPAIR_TIMEOUT:
        problems.append(f'hs_v1/batch.json caps {caps} are not wall {fx.FUSE_SECONDS}, runtime {REPAIR_TIMEOUT}')
    settings, certificate = expected_config()
    out(f'this code builds: RepairConfig {json.dumps(settings)}; certificate {json.dumps(certificate)}')
    moves = move_pins()
    out(f'move.tsv: {MOVE_TSV} {"read, " + str(len(moves)) + " hs_v1 entries" if moves is not None else "NOT there (T7 not mounted?)"}')
    if moves is None:
        problems.append(f'{MOVE_TSV} is not there')
    for pair in ALL_PAIRS:
        field_cell, repair_cell = HS.field_cell(pair), HS.repair_cell(pair)
        d, r = HS.run_dir(HS_ROOT, field_cell), r1_dir(pair)
        record, r1 = run.read_json(d/'run.json') or {}, run.read_json(r/'repair.json') or {}
        checkpoint = (record.get('checkpoints') or {}).get(str(hc.NATIVE)) or {}
        name = checkpoint.get('file')
        rel = f'hs_v1/runs/{field_cell.arm}_{field_cell.tier}/{field_cell.short}/{name}'
        sha = core.sha_file(d/name) if hash_fields and name and (d/name).is_file() else None
        pin_move = (moves or {}).get(rel)
        pin_run, pin_r1 = checkpoint.get('sha256'), (r1.get('source') or {}).get('field_sha256')
        same_config = r1.get('config') == settings and r1.get('certificate_config') == certificate
        diffs = sorted(k for k in set(settings) | set(r1.get('config') or {}) if (r1.get('config') or {}).get(k) != settings.get(k))
        diffs += sorted(f'certificate.{k}' for k in set(certificate) | set(r1.get('certificate_config') or {}) if (r1.get('certificate_config') or {}).get(k) != certificate.get(k))
        out(f"{field_cell.short}: {rel}; sha256 {sha}; = run.json {sha == pin_run}, = R1 repair.json source {sha == pin_r1}, = move.tsv {sha == pin_move}; R1 {r1.get('status')}, code {str(r1.get('code_sha'))[:7]}, {len(r1.get('rounds') or [])} rounds, config and certificate config the same as this code's: {same_config}{'' if same_config else ' ' + str(diffs)}")
        if record.get('status') != 'done' or record.get('oracle') is not False:
            problems.append(f'{field_cell.short}: HS\'s field run is {record.get("status")}, oracle {record.get("oracle")}')
        if hash_fields and not (sha and sha == pin_run == pin_r1 == pin_move):
            problems.append(f'{field_cell.short}: the field\'s sha256 {sha} is not run.json\'s {pin_run}, R1\'s {pin_r1} and move.tsv\'s {pin_move} at once')
        if r1.get('code_sha') != HS_COMMIT or r1.get('oracle') is not False or not same_config:
            problems.append(f'{field_cell.short}: R1 repair.json at {r1.get("code_sha")}, oracle {r1.get("oracle")}, config differences {diffs}')
        if not (r/'repair_metrics.json').is_file():
            problems.append(f'{field_cell.short}: R1 has no repair_metrics.json')
    return problems


def machine_problems(out=lambda text: None, *, gpu=True):
    problems = []
    home, host = shutil.disk_usage('/home').free/1e9, shutil.disk_usage('/mnt/c').free/2**30
    out(f'/home free {home:.0f} GB (floor {HOME_FLOOR_GB}); /mnt/c free {host:.1f} GiB (floor {HOST_FLOOR_GIB})')
    if home < HOME_FLOOR_GB or host < HOST_FLOOR_GIB:
        problems.append(f'disk: /home {home:.0f} GB, /mnt/c {host:.1f} GiB')
    if gpu:
        free = gpu_free_mib()
        out(f'GPU free {free} MiB (need {GPU_FREE_MIB})')
        if free is None or free < GPU_FREE_MIB:
            problems.append(f'GPU free {free} MiB < {GPU_FREE_MIB}')
    return problems


def gpu_free_mib():
    for exe in ('nvidia-smi', '/usr/lib/wsl/lib/nvidia-smi'):
        try:
            done = subprocess.run([exe, '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if done.returncode == 0 and done.stdout.strip():
            return float(done.stdout.split()[0])
    return None


# ---- the children ----------------------------------------------------------------------------------------------------------------------------------
def child_env(code, *, gpu, numba):
    """HS's unit environment (run_mc0.unit_argv): the same --setenv lines; the evaluation hides the GPU."""
    env = dict(os.environ)
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', NUMBA_NUM_THREADS=str(numba), PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=f'{core.FROZEN}:{code}')
    if not gpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    return env


def repair_argv(code, rep, cell, sha):
    d = BATCHES[rep].run_dir(BATCHES[rep].DEFAULT_ROOT, cell)
    return [run.PY, '-B', str(Path(code)/SCRIPT), 'repair-one', '--rep', str(rep), '--arm', cell.arm, '--tier', cell.tier, '--pair', cell.pair, '--out', str(d), '--code-sha', sha], d


def eval_argv(code, rep):
    return [run.PY, '-B', str(Path(code)/SCRIPT), 'evaluate', '--rep', str(rep), '--root', str(BATCHES[rep].DEFAULT_ROOT)]


def repair_child(o):
    rep = o.rep
    base, batch = BASES[rep], BATCHES[rep]
    rc = fxrun.repair_one(base, o)
    record = run.read_json(Path(o.out)/'repair.json') or {}
    settings, certificate = expected_config()
    r1 = run.read_json(r1_dir(o.pair)/'repair.json') or {}
    check, bad = loaded_code_check()
    check.update(config_same_as_r1=record.get('config') == r1.get('config') == settings, certificate_config_same_as_r1=record.get('certificate_config') == r1.get('certificate_config') == certificate,
                 source_same_as_r1=(record.get('source') or {}).get('field_sha256') == (r1.get('source') or {}).get('field_sha256') and (record.get('source') or {}).get('tapered_u_sha256') == (r1.get('source') or {}).get('tapered_u_sha256'))
    run.write_json(Path(o.out)/'code_check.json', check)
    if bad or not (check['config_same_as_r1'] and check['certificate_config_same_as_r1'] and check['source_same_as_r1']):
        print(f'RP4 check failed after the repair: code {bad}, config {check["config_same_as_r1"]}, certificate {check["certificate_config_same_as_r1"]}, source {check["source_same_as_r1"]}', file=sys.stderr)
        return 8
    return rc


def eval_child(o):
    batch, base = BATCHES[o.rep], BASES[o.rep]
    problem = batch.root_problem(o.root)
    if problem:
        print(problem, file=sys.stderr)
        return 2
    rc = base.evaluate_all(o)
    check, bad = loaded_code_check()
    run.write_json(Path(o.root)/'code_check_eval.json', check)
    return 8 if bad else rc


# ---- the queue -------------------------------------------------------------------------------------------------------------------------------------
class Stop(Exception):
    pass


def log_to(path):
    def log(text):
        line = f'{run.utc()} {text}'
        print(line, flush=True)
        with open(path, 'a', encoding='utf-8') as f:
            f.write(line+'\n')
    return log


def run_child(argv, env, logfile, timeout):
    """(rc, seconds, timed_out)."""
    tick = time.monotonic()
    with open(logfile, 'ab') as f:
        proc = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(CODE), start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout)
            return rc, time.monotonic()-tick, False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, 9)
            proc.wait()
            return None, time.monotonic()-tick, True


def queue(o):
    ROOT.mkdir(parents=True, exist_ok=True)
    log = log_to(ROOT/'queue.log')
    lock = ROOT/'queue.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f'{os.getpid()} {run.utc()}\n'.encode())
        os.close(fd)
    except FileExistsError:
        print(f'{lock} is there: another queue on this root, or one that ended; nothing done', file=sys.stderr)
        return 2
    try:
        return queue_body(o, log)
    except Stop as error:
        log(f'STOP: {error}')
        run.write_json(ROOT/f"queue_stop_{run.utc().replace(':', '').replace('-', '')}.json", dict(stop=str(error)[:4000], utc=run.utc()))
        return 8
    finally:
        lock.unlink(missing_ok=True)


def queue_body(o, log):
    sha = o.commit
    log(f'RP4 queue {o.phase}: pid {os.getpid()}, code {CODE}, commit {sha}')
    record, problems = code_identity(sha)
    if problems:
        raise Stop(f'the code: {problems}')
    problems = input_problems(log)
    if problems:
        raise Stop(f'the inputs: {problems}')
    problems = machine_problems(log, gpu=o.phase in ('all', 'repairs'))
    if problems:
        raise Stop(f'the machine: {problems}')
    settings, certificate = expected_config()
    batch_path = ROOT/'batch.json'
    value = dict(schema='bayesreg.rp4.batch.v1', role=ROLE, code_sha=sha, hs_commit=HS_COMMIT, frozen_commit=FROZEN_COMMIT, code=str(CODE), identity=record, plan=[f'R{rep} {c.run_id}' for rep, c in plan()],
                 r1=dict(root=str(HS_ROOT), cells=[HS.repair_cell(p).run_id for p in ALL_PAIRS]), repair_config=settings, certificate_config=certificate,
                 hs_caps=(run.read_json(HS_ROOT/'batch.json') or {}).get('caps'), hs_evaluation=(run.read_json(HS_ROOT/'batch.json') or {}).get('evaluation'),
                 children=dict(repair=dict(numba=BASES[2].REPAIR_THREADS, timeout_seconds=REPAIR_TIMEOUT, gpu=True), evaluate=dict(numba=BASES[2].EVAL_THREADS, timeout_seconds=EVAL_TIMEOUT, gpu=False)),
                 deviations=['HS ran each repair and each evaluation in its own systemd unit (MemoryMax 8G, swap 4G, CPUQuota 800 %, nice 5); RP4 runs them as child processes of the one unit tag-rp4-queue (its MemoryMax, CPUQuota and nice are the launch line\'s), with HS\'s environment variables',
                             'the jit cache is rp4_v1/r<rep>/cache/jit (HS: hs_v1/cache/jit); content addressed, it changes compile time only'],
                 started_utc=run.utc())
    old = run.read_json(batch_path)
    if old is None:
        run.write_json(batch_path, value)
    elif old.get('code_sha') != sha or old.get('plan') != value['plan']:
        raise Stop(f'batch.json is at {old.get("code_sha")} with another plan or code')
    if o.phase in ('all', 'repairs'):
        for rep, cell in plan():
            if (ROOT/'hold').exists():
                raise Stop('hold file')
            argv, d = repair_argv(CODE, rep, cell, sha)
            if d.exists():
                done = run.read_json(d/'queue_done.json')
                if done is not None and done.get('state') == 'ok':
                    log(f'R{rep} {cell.short}: done before, skipped')
                    continue
                raise Stop(f'{d} is there without an ok queue_done.json: a run is never rerun')
            problems = machine_problems(log)
            if problems:
                raise Stop(f'before R{rep} {cell.short}: {problems}')
            d.mkdir(parents=True)
            (d/'cmd.txt').write_text(shlex.join(argv)+'\n')
            started = run.utc()
            log(f'launch R{rep} {cell.run_id}')
            rc, seconds, timed_out = run_child(argv, child_env(CODE, gpu=True, numba=BASES[rep].REPAIR_THREADS), d/'log.txt', REPAIR_TIMEOUT)
            repair = run.read_json(d/'repair.json')
            check = run.read_json(d/'code_check.json')
            ok = rc == 0 and not timed_out and repair is not None and check is not None and check.get('same') is True
            run.write_json(d/'queue_done.json', dict(run_id=cell.run_id, rep=rep, state='ok' if ok else 'failed', rc=rc, timed_out=timed_out, unit_seconds=seconds, started_utc=started, ended_utc=run.utc(), repair_status=(repair or {}).get('status'), code_check_same=(check or {}).get('same')))
            log(f"end R{rep} {cell.short}: rc {rc}, {seconds:.1f} s, timed out {timed_out}, status {(repair or {}).get('status')}, rounds {len((repair or {}).get('rounds') or [])}, code check {(check or {}).get('same')}")
            if not ok:
                raise Stop(f'R{rep} {cell.run_id}: rc {rc}, timed out {timed_out}, repair.json {repair is not None}, code check {(check or {}).get("same")}; nothing is retried')
    if o.phase in ('all', 'evaluate'):
        for rep in REPEATS:
            if (ROOT/'hold').exists():
                raise Stop('hold file')
            root = BATCHES[rep].DEFAULT_ROOT
            if not (root/'runs').is_dir():
                raise Stop(f'R{rep}: no runs to evaluate')
            log(f'launch evaluate R{rep}')
            rc, seconds, timed_out = run_child(eval_argv(CODE, rep), child_env(CODE, gpu=False, numba=BASES[rep].EVAL_THREADS), root/'eval.log', EVAL_TIMEOUT)
            n = sum((BATCHES[rep].run_dir(root, c)/'repair_metrics.json').is_file() for c in BATCHES[rep].plan_all_repairs())
            log(f'end evaluate R{rep}: rc {rc}, {seconds:.1f} s, timed out {timed_out}, repair_metrics.json {n}/19')
            if rc != 0 or timed_out:
                raise Stop(f'evaluate R{rep}: rc {rc}, timed out {timed_out}; nothing is retried')
    run.write_json(ROOT/f'queue_end_{o.phase}.json', dict(phase=o.phase, utc=run.utc()))
    log(f'end {o.phase}')
    return 0


def queue_launch(sha):
    return ['systemd-run', '--user', f'--unit={QUEUE_UNIT}', '--collect', f'--working-directory={CODE}', '--property=MemoryMax=12G', '--property=MemorySwapMax=4G', '--property=CPUQuota=800%', '--nice=10',
            '--setenv=PYTHONDONTWRITEBYTECODE=1', '--setenv=OPENBLAS_NUM_THREADS=1', '--setenv=OMP_NUM_THREADS=1', '--setenv=MKL_NUM_THREADS=1', '--setenv=NUMEXPR_NUM_THREADS=1', f'--setenv=PYTHONPATH={core.FROZEN}:{CODE}',
            run.PY, '-B', str(CODE/SCRIPT), 'queue', '--commit', sha, '--phase', 'all']


# ---- dry run ---------------------------------------------------------------------------------------------------------------------------------------
def dry_run(o, out=print):
    rc, head, _ = git('rev-parse', 'HEAD')
    sha = o.commit or head.strip()
    out(f'RP4 dry run ({run.utc()}): no repair, no truth label, no certificate, nothing written.  code {CODE}, commit {sha}; this file {Path(__file__).resolve()}')
    out(f'root {ROOT} (exists {ROOT.exists()}; runs {(ROOT/"r2").exists() or (ROOT/"r3").exists()}); R1 {HS_ROOT} (read only)')
    for i, (rep, cell) in enumerate(plan(), 1):
        argv, d = repair_argv(CODE, rep, cell, sha)
        out(f'{i:2d} | R{rep} | {cell.arm} | {cell.tier} | {cell.short} | {cell.run_id} | {d} | source {HS.run_dir(HS_ROOT, HS.field_cell(cell.pair))}')
    record, problems = code_identity(sha)
    out(f"code identity against HS's {HS_COMMIT}: entries {record['entries']}; frozen tree {record['frozen'].get('frozen')} {record['frozen'].get('n_files')} files, same {record['frozen'].get('same')}; problems {problems or 'none'}")
    for rep in REPEATS:
        base, batch = BASES[rep], BATCHES[rep]
        c = batch.repair_cell(ALL_PAIRS[0])
        out(f"R{rep}: batch root {batch.DEFAULT_ROOT}; out_problem of its own dir {batch.out_problem(batch.run_dir(batch.DEFAULT_ROOT, c), c)}; of HS's dir {bool(batch.out_problem(r1_dir(c.pair), c))}; repair through the fuse {type(base.repair).__name__}; source of {c.short}: {base.source_of_repair(c)[0]}")
    problems += input_problems(out)
    problems += machine_problems(out)
    check, bad = loaded_code_check()
    out(f"modules loaded by this dry run from the checkout and the frozen tree: {check['n_files']}, not the same blob {bad or 'none'} (the children check again after loading torch, the repair, the certificate and evaluate.py)")
    problems += [f'loaded: {b}' for b in bad]
    out('--- the queue (the lead starts it):')
    out(shlex.join(queue_launch(sha)))
    out('--- children (the queue runs them, one at a time; HS\'s environment):')
    argv, _ = repair_argv(CODE, 2, plan()[0][1], sha)
    out(shlex.join(argv))
    out(shlex.join(eval_argv(CODE, 2)))
    out(f"torch imported by this dry run: {'torch' in sys.modules}; problems: {problems or 'none'}")
    return 8 if problems else 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    p = argparse.ArgumentParser(description='RP4: see the module docstring')
    sub = p.add_subparsers(dest='command', required=True)
    d = sub.add_parser('dry-run')
    d.add_argument('--commit', default=None)
    q = sub.add_parser('queue')
    q.add_argument('--commit', required=True)
    q.add_argument('--phase', choices=('all', 'repairs', 'evaluate'), default='all')
    r = sub.add_parser('repair-one')
    r.add_argument('--rep', type=int, choices=REPEATS, required=True)
    for name in ('--arm', '--tier', '--pair', '--out'):
        r.add_argument(name, required=True)
    r.add_argument('--device', default='cuda')
    r.add_argument('--code-sha', default='n/a')
    e = sub.add_parser('evaluate')
    e.add_argument('--rep', type=int, choices=REPEATS, required=True)
    e.add_argument('--root', required=True)
    o = p.parse_args(argv)
    if o.command == 'dry-run':
        return dry_run(o)
    if o.command == 'queue':
        return queue(o)
    if o.command == 'repair-one':
        return repair_child(o)
    return eval_child(o)


if __name__ == '__main__':
    sys.exit(main())
