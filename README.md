# Commutativity GDP + DAE

This repository contains the Pyomo implementation and benchmark models for *Commutation of
generalized disjunctive programming reformulations with differential-algebraic discretization*.

The models describe dynamic processes whose governing equations switch between regimes
(laminar/turbulent, kinetic/mass-transfer-limited, growth phases, ...). The central question is
whether discretize-then-reformulate (DR) and reformulate-then-discretize (RD) produce the same
algebraic program, and whether the order in which they are applied matters.

## Main files

- `src/gdp_dae/dae_patch.py`: patches that let `pyomo.dae` and `pyomo.gdp` transformations compose in both orders.
- `src/gdp_dae/cs_reform.py`: ContinuousSet-aware GDP reformulations and the DR/RD pipelines.
- `src/gdp_dae/models.py`, `src/gdp_dae/models_medium.py`: benchmark models.
- `src/gdp_dae/benchmarks.py`: registry of the six benchmark models shared by the experiment scripts.
- `src/gdp_dae/metrics.py`: structural metrics for DR/RD.

## Requirements

- [uv](https://docs.astral.sh/uv/)
- Python 3.14
- Gurobi with a license
- BARON with a license (for the nonlinear models)

The Python dependencies are pinned in `pyproject.toml` and `uv.lock`.

## Environment setup

Run from the repository root:

```
uv sync
```

Gurobi and BARON must be installed and licensed separately.
