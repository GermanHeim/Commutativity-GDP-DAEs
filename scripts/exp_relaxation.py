# type: ignore
"""Relaxation quality vs discretization size.

Root bound and integrality gap (|obj - root|) as a function of nfe, per reform, on
the DR/cs side (deterministic, DR==RD).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gdp_dae.benchmarks import BENCHMARKS, HULL_OK
from gdp_dae.cs_reform import build_DR_cs
from gdp_dae.sweep import run_one, write_csv

NFES = (10, 20, 40, 80, 160)


def main():
    here = os.path.dirname(__file__)
    rows = []
    for mname, cfg in BENCHMARKS.items():
        reforms = ["bigm", "mbigm"] + (["hull"] if mname in HULL_OK else [])
        for nfe in NFES:
            disc = dict(nfe=nfe, ncp=3, scheme="LAGRANGE-RADAU")
            for reform in reforms:
                r = run_one(
                    build_DR_cs,
                    dict(reform=reform),
                    cfg["spec"],
                    disc,
                    cfg["objvar"],
                    cfg["ref"],
                )
                row = dict(
                    model=mname,
                    nfe=nfe,
                    reform=reform,
                    term=r.get("term"),
                    obj=r.get("obj"),
                    root=r.get("root"),
                    gap=r.get("gap"),
                    vars=r.get("vars"),
                    cons=r.get("cons"),
                )
                rows.append(row)
                g = "-" if r.get("gap") is None else f"{r['gap']:.4f}"
                print(
                    f"{mname:12s} nfe={nfe:<4d} {reform:5s}: "
                    f"root={'-' if r.get('root') is None else f'{r["root"]:.4f}'} gap={g}"
                )

    write_csv(os.path.join(here, "..", "results", "relaxation.csv"), rows)
    print(f"\nwrote results/relaxation.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
