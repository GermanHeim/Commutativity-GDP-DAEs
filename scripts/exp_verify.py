# type: ignore
"""Check that DR/cs and RD/cs give the same model up to variable renaming.

Compares Jacobian sparsity, Hessian sparsity and LP relaxation signatures (no solver)
for every model x nfe x reform in {bigm, mbigm, hull}. Hull is N/A for models with
nonlinear disjunct bodies.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gdp_dae.benchmarks import BENCHMARKS
from gdp_dae.cs_reform import build_DR_cs, build_RD
from gdp_dae.metrics import same_relaxation, structural
from gdp_dae.sweep import write_csv

NFES = (10, 20, 40)
REFORMS = ("bigm", "mbigm", "hull")
FLAGS = ("jac_nnz_eq", "hess_nnz_eq", "degseq_eq", "con_sig_eq", "var_sig_eq", "iso")


def main():
    here = os.path.dirname(__file__)
    rows = []
    for mname, cfg in BENCHMARKS.items():
        for nfe in NFES:
            disc = dict(nfe=nfe, ncp=3, scheme="LAGRANGE-RADAU")
            for reform in REFORMS:
                try:
                    dr = build_DR_cs(cfg["spec"], disc, reform=reform)
                    rd = build_RD(cfg["spec"], disc, reform=reform, time_indexed=True)
                except NotImplementedError:
                    rows.append(dict(model=mname, nfe=nfe, reform=reform, note="N/A"))
                    continue

                r = same_relaxation(dr, rd)
                s = structural(dr)
                row = dict(
                    model=mname,
                    nfe=nfe,
                    reform=reform,
                    jac_nnz=s["jac_nnz"],
                    hess_nnz=s["hess_nnz"],
                    **{k: r[k] for k in FLAGS},
                )
                rows.append(row)
                print(
                    f"{mname:12s} nfe={nfe:<3d} {reform:5s}: iso={r['iso']}  "
                    f"jac_nnz={s['jac_nnz']} hess_nnz={s['hess_nnz']}"
                )

    write_csv(os.path.join(here, "..", "results", "verify.csv"), rows)
    n_iso = sum(1 for r in rows if r.get("iso") is True)
    n_ok = sum(1 for r in rows if "iso" in r)
    print(
        f"\n{n_iso}/{n_ok} configurations certified isomorphic "
        f"({sum(1 for r in rows if r.get('note') == 'N/A')} N/A)"
    )


if __name__ == "__main__":
    main()
