# type: ignore
"""Check DR/cs vs RD/cs isomorphism for several discretization schemes:

    collocation/LAGRANGE-RADAU    (ncp=3)
    collocation/LAGRANGE-LEGENDRE (ncp=3)
    finite_difference/BACKWARD    (backward Euler)
    finite_difference/FORWARD     (forward Euler)
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gdp_dae.benchmarks import BENCHMARKS
from gdp_dae.cs_reform import build_DR_cs, build_RD
from gdp_dae.metrics import same_relaxation
from gdp_dae.sweep import write_csv

NFE = 20
REFORMS = ("bigm", "mbigm", "hull")

# (label, disc-kwargs)
SCHEMES = [
    ("colloc-Radau", dict(xfrm="dae.collocation", ncp=3, scheme="LAGRANGE-RADAU")),
    (
        "colloc-Legendre",
        dict(xfrm="dae.collocation", ncp=3, scheme="LAGRANGE-LEGENDRE"),
    ),
    ("fd-backward", dict(xfrm="dae.finite_difference", scheme="BACKWARD")),
    ("fd-forward", dict(xfrm="dae.finite_difference", scheme="FORWARD")),
]


def main():
    here = os.path.dirname(__file__)
    rows = []
    for mname, cfg in BENCHMARKS.items():
        for label, dkw in SCHEMES:
            disc = dict(nfe=NFE, **dkw)
            for reform in REFORMS:
                try:
                    dr = build_DR_cs(cfg["spec"], disc, reform=reform)
                    rd = build_RD(cfg["spec"], disc, reform=reform, time_indexed=True)
                except NotImplementedError:
                    rows.append(
                        dict(model=mname, scheme=label, reform=reform, note="N/A")
                    )
                    continue
                except Exception as e:
                    rows.append(
                        dict(
                            model=mname,
                            scheme=label,
                            reform=reform,
                            note=f"ERR:{type(e).__name__}",
                        )
                    )
                    print(
                        f"{mname:12s} {label:16s} {reform:5s}: ERROR {type(e).__name__}: "
                        f"{str(e).splitlines()[0][:70]}"
                    )
                    continue

                r = same_relaxation(dr, rd)
                rows.append(
                    dict(
                        model=mname,
                        scheme=label,
                        reform=reform,
                        iso=r["iso"],
                        **{
                            k: r[k]
                            for k in (
                                "jac_nnz_eq",
                                "hess_nnz_eq",
                                "con_sig_eq",
                                "var_sig_eq",
                            )
                        },
                    )
                )
                print(f"{mname:12s} {label:16s} {reform:5s}: iso={r['iso']}")

    write_csv(os.path.join(here, "..", "results", "schemes.csv"), rows)
    ok = [r for r in rows if "iso" in r]
    print(
        f"\n{sum(1 for r in ok if r['iso'])}/{len(ok)} isomorphic across schemes "
        f"({sum(1 for r in rows if r.get('note', '').startswith('ERR'))} errors, "
        f"{sum(1 for r in rows if r.get('note') == 'N/A')} N/A)"
    )


if __name__ == "__main__":
    main()
