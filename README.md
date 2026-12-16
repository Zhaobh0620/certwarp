# CertWarp

Code for the paper "Certificate-Gated Brain MRI Registration: Certified Output from an Uncertified Optimizer".

CertWarp registers two brain MRI scans in four stages: U-Net segmentation, GPU pre-optimization of the
displacement field, local repair of the field, and a certificate. The certificate is the whole-cell certificate
of [arXiv:2611.06954](https://arxiv.org/abs/2611.06954) (interval Bernstein bounds, run on the CPU in binary64).
It passes a field only if the boundary displacement is zero and, under the floating-point assumptions stated
there, the Jacobian determinant of the field's trilinear interpolant is positive on every closed grid cell. Only a
field that passes is returned. If a stage fails, the output is that of the frozen solver of arXiv:2611.06954,
certified again, and failing that the identity.

The code and documents call the method `Hx24-RF05-F1200-v4` and a configuration an *arm*. The package name
`bayesreg` and the description in `pyproject.toml` are left over from an earlier, Bayesian design of the project;
CertWarp itself is not a Bayesian method.

## Contents

| Path | Contents |
|---|---|
| `jd_curl/` | cell-wise Jacobian certificate, Q1 geometry, grids, image I/O |
| `bayesreg/` | input guards, segmenter, evaluation and decision code, and modules of the project's earlier solver that this code imports |
| `experiments/` | entry points of the two test-set runs and the code they call, including the pre-optimization (`experiments/mc0/mc0_core.py`), the repair (`experiments/ef/repair.py`) and the runners of the external comparators |
| `configs/` | settings and registries; the configuration tables of the two test sets are in `configs/frozen/` |
| `splits/` | subject lists |
| `docs/bayesreg/notes/` | the two pre-registrations and note V1 (floating-point assumptions of the certificate) |
| `docs/manuscript/midl/tools/make_tables.py` | prints rows of the paper's tables |
| `runs/` | result documents, scripts and tables of the two test sets and of the further checks in the paper |
| `scripts/` | Learn2Reg-style evaluation, folding metrics |
| `tests/` | unit and regression tests (see Tests) |

The pre-registrations, the result documents, note V1 and `splits/bayesreg_v1/README.md` are in Chinese.

## Code from arXiv:2611.06954

The fallback solver runs from a copy of the frozen commit of the code of arXiv:2611.06954. The pre-optimization is
in this repository: `optimize_k` in `experiments/mc0/mc0_core.py`, a multi-channel copy of that commit's
pre-optimizer written for an earlier probe and called by the method's entry point `experiments/he/run_hx.py`. It
imports from the frozen commit its configuration class, grid hierarchy, prolongation and boundary taper, and a
function that records the floating-point settings. The public
repository of that paper, github.com/Zhaobh0620/seq_vp_3d, contains every file that these two paths use. Of the 235
Python files under `jd_curl/` and `scripts/` at the frozen commit, 131 are byte-identical there and 13 differ only
in comments or docstrings; the other 91 are scripts that neither path imports, and they are not in that
repository. The code here checks the frozen files against their SHA-256
digests, so it refuses to run on a checkout of that repository.

The 37 files of `jd_curl/` here are byte-identical to the files of the same name there.

## Pre-registrations and results

Each test set was run once per pair and configuration, after its pre-registration had been committed. The digests
of the two plans are those printed in Appendix D of the paper.

| File | SHA-256 |
|---|---|
| `docs/bayesreg/notes/留出集预登记_20261107.md` (OASIS) | `df7b497887dc7b8290493c040635edf7334e9ae3be584e31a89177080836f493` |
| `configs/frozen/holdout_B_v1_arm_table.json` | `69cb1ddf3e2006116c3d2237f3a4912e68a7238f2ce813f7d67723e5eeb8d661` |
| `runs/20261119-hb-result/result.md` | `8a61f36e8fecd542a2ab748dd5654f7180effa96125bface2781595d2a02a954` |
| `docs/bayesreg/notes/LPBA40第二测试集预登记_20261119.md` (LPBA40) | `06121278d8b229401afea7cb86c841f80ba02f23bc40f8c5f5594c7da8d95643` |
| `configs/frozen/lpba40_test_v1_arm_table.json` | `c47bbbe25d748fa14115c251ea1ceb93514eae9136ae8319ba669eb5453a29ad` |
| `runs/20261122-lpba-result/result.md` | `8104dc342e9b095a21d25d480c4a9668c923c1efc6ead1571a3cf36b3f05f706` |

Sections headed 修订 (revision) 4, 4a, 4b and 5 (OASIS) and 修订 2 (LPBA40) were appended after the result
documents were finalized.

`python docs/manuscript/midl/tools/make_tables.py <subcommand>` prints rows of the paper's tables from the tables in
`runs/` and from a few constants whose sources are noted in the script; it writes nothing. The subcommands are `main`, `appb`, `audit`, `lpbanum`, `verdicts-oasis`,
`verdicts-lpba`, `lpba`, `jloc`, `names` and `groups`.

## Subject lists

- `splits/bayesreg_v1/`: the OASIS split. One run of `experiments/split/draw_split.py` on 2026-10-30
  (seed 20261030, `numpy.random.default_rng`, numpy 2.0.2) drew, from a pool of 206 subjects, 100 held-out
  subjects in 50 pairs and 106 subjects for training the segmenter, in two folds. The 16 calibration subjects of
  the two folds also served as a screening bench in a second development round (Appendix C of the paper).
  `folds_full_v2.json`, the folds of the final segmenter, was derived later from `folds.json`; it is not in
  `SHA256SUMS` but is pinned in `bayesreg/seg/unet/pins.py`.
- `splits/lpba40_test_v1/`: the 34 LPBA40 test subjects in 17 pairs, and one further pair of two subjects, listed
  in both directions, used only to check, without labels, that the pipeline runs.

The other files of both directories are listed in their `SHA256SUMS`. Development used the 19 Learn2Reg OASIS
validation pairs.

The subject numbers of two held-out sets of arXiv:2611.06954, H1 and H4, do not appear in this repository. Every
other subject of the 414-subject neurite-OASIS release is named somewhere here, so the union of H1 and H4 can be
inferred, though not which set a subject belongs to. Both sets were used for the evaluation in that paper.

## Data

Images, labels and segmentations are not included: the OASIS and LPBA40 data use agreements do not allow
redistribution. The segmenter weights and the displacement fields are not included either, so the test-set runs
cannot be repeated from this repository alone.

## Tests

The runs used Linux (WSL2) with Python 3.10.20, numpy 2.0.2, scipy 1.15.2, numba 0.65.0, torch 2.5.1 (CUDA),
nibabel 5.4.0, SimpleITK 2.5.3, Surface-Distance-Based-Measures 0.1 and ANTs 2.6.5; the tests also used
pytest 9.0.3 and sympy 1.14.0. From the root of
a clone:

```
python -m pytest -q
```

With `CUDA_VISIBLE_DEVICES` empty this gives 1426 passed and 51 skipped. Run it from a clone outside `/tmp` with
`TMPDIR` unset: the read/write policy in `experiments/xb/spy/` treats `/tmp` as the place for temporary files, and
three of its tests fail otherwise. The runners of the external comparators need their own packages (versions in Appendix B of the paper); the
tests do not.

## Code version

Each test-set run recorded the commit of the internal repository it ran from (it was *pinned*). The files in
`bayesreg/`, `jd_curl/`, `experiments/`, `scripts/`, `configs/` and `tests/` are the versions pinned by the LPBA40
run, except that in 22 files comments, docstrings or string constants that named internal documents
were reworded for this release. One of these edits changes code: in `experiments/he/he_core.py` the set
`REPO_TOP_LEVEL` no longer lists two internal files.

The OASIS run pinned an earlier commit. Of the files in these six directories, 20 changed after it and 18 were
added. At unsealing, the held-out subjects were added to the allow-list `configs/bayesreg/dev_subjects.json` and an
unsealing record was added to `splits/bayesreg_v1/`; neither is included here.

<details>
<summary>The 22 files reworded for this release</summary>

`bayesreg/backends/torch64/device.py`, `bayesreg/backends/torch64/model.py`, `bayesreg/cli/run_pair.py`,
`bayesreg/eval/cli.py`, `bayesreg/eval/fields.py`, `bayesreg/eval/truth.py`, `bayesreg/seg/unet/data.py`,
`experiments/hb/hb_configc.py`, `experiments/hb/hb_method.py`, `experiments/hb/hb_review.py`,
`experiments/he/he_core.py`, `experiments/hi/hi_core.py`, `experiments/holdout/holdout_common.py`,
`experiments/holdout/prep_stage.py`, `experiments/lpba/prep_lpba.py`, `experiments/mc0/decide_mc0p.py`,
`experiments/pq/pqh_replay.py`, `experiments/unv2/eval_seg.py`, `experiments/xb/v4seg_convention.py`,
`tests/test_bayesreg/pq/test_pq_core.py`, `tests/test_bayesreg/torch64/test_torch64.py`,
`tests/test_bayesreg/torch64/test_torch64_corners.py`.

</details>

<details>
<summary>Files changed or added after the commit pinned by the OASIS run</summary>

Changed: `bayesreg/eval/truth.py`, `bayesreg/io/code_identity.py`, `bayesreg/io/guard.py`, `bayesreg/io/pair.py`,
`bayesreg/io/rejudgment.py`, `experiments/hb/hb_configc.py`, `experiments/hb/hb_core.py`,
`experiments/hb/hb_method.py`, `experiments/hb/hb_review.py`, `experiments/hb/hb_store.py`,
`experiments/he/firewall_c.py`, `experiments/he/he_holdout.py`, `experiments/he/run_hx.py`,
`experiments/holdout/holdout_common.py`, `experiments/xb/delete_verified.sh`, `experiments/xb/spy/xb_policy.py`,
`experiments/xb/xb_chain.py`, `experiments/xb/xb_core.py`, `experiments/xb/xb_drive.py`,
`tests/test_bayesreg/holdout/test_pinned_code.py`.

Added: `bayesreg/eval/holdout_tet24.py`, `bayesreg/eval/lpba_decide.py`, `bayesreg/eval/lpba_eval.py`,
`experiments/hi/hi_lpba.py`, `experiments/lpba/atropos_lpba.py`, `experiments/lpba/c_record.py`,
`experiments/lpba/dxg_monitor.py`, `experiments/lpba/lpba_arm_table.py`, `experiments/lpba/lpba_arms.py`,
`experiments/lpba/lpba_common.py`, `experiments/lpba/make_eval_manifest_lpba.py`, `experiments/lpba/prep_lpba.py`,
`configs/bayesreg/lpba40_test_v1_allowlist.json`, `configs/frozen/lpba40_test_v1_arm_table.json`,
`tests/test_bayesreg/lpba/__init__.py`, `tests/test_bayesreg/lpba/test_c_record.py`,
`tests/test_bayesreg/lpba/test_lpba_code_identity.py`, `tests/test_bayesreg/lpba/test_lpba_decide.py`.

</details>

Files refer to documents and code that are not in this repository: internal notes, logs and development runs.
This repository has one commit; the internal history is not published.

## License

MIT, see `LICENSE`. The files of `jd_curl/` are also distributed under the BSD 3-Clause License in
github.com/Zhaobh0620/seq_vp_3d.
