"""MS-M2 item 4: one-sided 95% Clopper-Pearson upper bounds on the rate at which a pair leaves CertWarp's main path,
from 0 such pairs among n (HB section 4: OASIS 50/50 hx_certified, fallback 0; LP section 3.1: LPBA40 17/17, fallback 0).
With 0 events among n the exact bound is the p solving (1 - p)^n = .05, i.e. 1 - .05^(1/n); checked against the beta quantile.
Usage (repository root): python -I -B runs/20261125-ms-m2/cp_bounds.py > runs/20261125-ms-m2/cp_bounds.out"""
from scipy.stats import beta

for name, n in (('OASIS and LPBA40', 67), ('OASIS', 50), ('LPBA40', 17)):
    u = 1-.05**(1/n)
    assert abs(u-beta.ppf(.95, 1, n)) < 1e-12
    print(f'{name}: n {n}, failures 0, one-sided 95% upper bound 1 - .05^(1/n) = {u:.6f} ({100*u:.2f}%)')
