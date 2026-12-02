# type: ignore
"""Render the paper figures from the CSVs.

    scalability.pdf  left : model size (Jacobian nnz) vs nfe, markers only, circle DR,
                            cross RD;
                     right: solve time vs nfe (mean +/- sigma over 15 seeds).
    relaxation.pdf   integrality gap vs nfe per reform, for two representative models.
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
    }
)
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "..", "results")
FIGDIR = os.path.join(HERE, "..", "paper", "figures")

PRETTY = {
    "tank": "Tank",
    "pipe": "Pipe",
    "bioreactor": "Bioreactor",
    "vandevusse": "Van de Vusse",
    "three_regime": "Three-Regime",
    "flash": "Flash",
}


def _load(name):
    with open(os.path.join(RESULTS, name), newline="") as fh:
        return list(csv.DictReader(fh))


def _f(x):
    return None if x in ("", "None", None) else float(x)


def _i(x):
    return None if x in ("", "None", None) else int(float(x))


def scalability():
    rows = _load("scalability.csv")
    models = sorted({r["model"] for r in rows})
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.2, 3.7))

    cyc = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, mname in enumerate(models):
        c = cyc[i % len(cyc)]
        dr = sorted(
            [r for r in rows if r["model"] == mname and r["order"] == "DR"],
            key=lambda r: _i(r["nfe"]),
        )
        rd = sorted(
            [r for r in rows if r["model"] == mname and r["order"] == "RD"],
            key=lambda r: _i(r["nfe"]),
        )
        axL.plot(
            [_i(r["nfe"]) for r in dr],
            [_i(r["jac_nnz"]) for r in dr],
            "o",
            mfc="none",
            mec=c,
            ms=8,
            mew=1.4,
            label=PRETTY.get(mname, mname),
            ls="none",
        )
        axL.plot(
            [_i(r["nfe"]) for r in rd],
            [_i(r["jac_nnz"]) for r in rd],
            "x",
            color=c,
            ms=6,
            mew=1.4,
            ls="none",
        )

    axL.set_xscale("log")
    axL.set_yscale("log")
    axL.set_xlabel("Finite Elements $N_{\\mathrm{fe}}$")
    axL.set_ylabel("Jacobian Nonzeros")
    axL.set_title("Model Size ($\\circ$: DR, $\\times$: RD)")
    axL.legend(fontsize=7, ncol=2)
    axL.grid(True, which="both", ls=":", alpha=0.4)

    timed = sorted({r["model"] for r in rows if r["n_seeds"] not in ("", "0")})
    mstyle = {
        "DR": dict(marker="o", mfc="none", ms=7, mew=1.4),
        "RD": dict(marker="x", ms=6, mew=1.4),
    }
    for i, mname in enumerate(timed):
        c = cyc[i % len(cyc)]
        for order in ("DR", "RD"):
            sub = sorted(
                [
                    r
                    for r in rows
                    if r["model"] == mname
                    and r["order"] == order
                    and r["solve_mean"] not in ("", None)
                ],
                key=lambda r: _i(r["nfe"]),
            )
            xs = [_i(r["nfe"]) for r in sub]
            ys = [_f(r["solve_mean"]) for r in sub]
            es = [_f(r["solve_std"]) for r in sub]
            axR.errorbar(
                xs,
                ys,
                yerr=es,
                ls="none",
                color=c,
                ecolor=c,
                capsize=2,
                label=f"{PRETTY.get(mname, mname)} ({order})",
                **mstyle[order],
            )

    axR.set_xscale("log")
    axR.set_yscale("log")
    axR.set_xlabel("Finite Elements $N_{\\mathrm{fe}}$")
    axR.set_ylabel("Solve Time [s]")
    axR.set_title(r"Runtime (Mean $\pm\ \sigma$)")
    axR.legend(fontsize=7)
    axR.grid(True, which="both", ls=":", alpha=0.4)

    fig.tight_layout()
    _save(fig, "scalability.pdf")


def relaxation():
    rows = _load("relaxation.csv")
    show = ["three_regime", "flash"]
    fig, axes = plt.subplots(1, len(show), figsize=(8.6, 3.6), sharey=False)
    cyc = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    style = {
        "bigm": dict(marker="o", ms=8, mew=1.4, filled=True),
        "mbigm": dict(marker="s", ms=7, mew=1.4),
        "hull": dict(marker="^", ms=7, mew=1.4),
    }
    label = {"bigm": "Big-M", "mbigm": "Multiple Big-M", "hull": "Hull"}
    for ax, mname in zip(axes, show):
        reforms = []
        for r in rows:
            if r["model"] == mname and r["reform"] not in reforms:
                reforms.append(r["reform"])

        for i, reform in enumerate(reforms):
            sub = sorted(
                [
                    r
                    for r in rows
                    if r["model"] == mname
                    and r["reform"] == reform
                    and _f(r["gap"]) is not None
                ],
                key=lambda r: _i(r["nfe"]),
            )
            if not sub:
                continue

            c = cyc[i % len(cyc)]
            st = dict(style.get(reform, dict(marker="o", ms=8, mew=1.4)))
            filled = st.pop("filled", False)
            ax.plot(
                [_i(r["nfe"]) for r in sub],
                [_f(r["gap"]) for r in sub],
                ls="none",
                mfc=c if filled else "none",
                mec=c,
                label=label.get(reform, reform),
                **st,
            )

        ax.set_xscale("log")
        ax.set_xlabel("Finite Elements $N_{\\mathrm{fe}}$")
        ax.set_ylabel("Absolute Integrality Gap")
        ax.set_title(mname.replace("_", "-").title())
        ax.legend(fontsize=8)
        ax.grid(True, which="both", ls=":", alpha=0.4)

    fig.tight_layout()
    _save(fig, "relaxation.pdf")


def _save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    path = os.path.join(FIGDIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {os.path.relpath(path)}")


if __name__ == "__main__":
    scalability()
    relaxation()
