# type: ignore
"""Patches that let pyomo.dae and pyomo.gdp transformations compose in both orders.

Pyomo failures:

  RD (reformulate -> discretize): dae.collocation's expand_components iterates
      ``set(blk.index_set())`` over every Block. The gdp container block is indexed
      by the infinite GlobalSet NonNegativeIntegers so we get TypeError.
      We fix this by skipping non-finite-indexed blocks since they are already fully
      constructed by gdp.

  DR (discretize -> reformulate): dae uses ``descend_into=True``, which only recurses
      into the Block ctype, so ContinuousSet-indexed constraints living inside Disjuncts
      are never expanded (silent under-constrained model).
      We fix this by temporarily reclassifying Disjunct -> Block around the dae transform.

Importing this module installs the expand_components guard.
Use ``discretize`` for the DR-side dae application.
``apply_gdp`` is a conv wrapper.
"""

from io import StringIO
import logging

from pyomo.common.collections import ComponentMap
from pyomo.common.log import LoggingIntercept
from pyomo.common.formatting import tostr
from pyomo.core import Block
from pyomo.core.base.block import SortComponents
from pyomo.environ import Constraint, TransformationFactory
from pyomo.gdp import Disjunct

import pyomo.dae.misc as _dae_misc
import pyomo.dae.plugins.colloc as _dae_colloc
from pyomo.dae.misc import update_contset_indexed_component
from pyomo.dae import DAE_Error

logger = logging.getLogger("pyomo.dae")


def _expand_components_guarded(block):
    """expand_components with a non-finite-index guard."""
    expansion_map = ComponentMap()
    redo_expansion = list()

    for blk in block.component_objects(Block, descend_into=True):
        # Skip blocks indexed by a non-finite set (e.g. the gdp container
        # indexed by NonNegativeIntegers).

        if not blk.index_set().isfinite():
            continue

        missing_idx = set(blk.index_set()) - set(blk._data.keys())
        if missing_idx:
            blk._dae_missing_idx = missing_idx

    try:
        buf = StringIO()
        with LoggingIntercept(buf, "pyomo.core", logging.ERROR):
            for c in block.component_objects(
                descend_into=True, sort=SortComponents.declOrder
            ):
                try:
                    update_contset_indexed_component(c, expansion_map)
                except AttributeError:
                    redo_expansion.append(c)

            N = len(redo_expansion)
            while N:
                for _ in range(N):
                    c = redo_expansion.pop()
                    try:
                        expansion_map[c](c)
                    except AttributeError:
                        redo_expansion.append(c)

                if len(redo_expansion) == N:
                    raise DAE_Error(
                        "Unable to fully discretize %s. Possible circular references "
                        "detected between components %s."
                        % (block, tostr(redo_expansion))
                    )

                N = len(redo_expansion)
    except Exception:
        logger.error(buf.getvalue())
        raise


_INSTALLED = False


def install():
    """Install the guarded expand_components into both dae namespaces."""
    global _INSTALLED
    if _INSTALLED:
        return

    _dae_misc.expand_components = _expand_components_guarded
    _dae_colloc.expand_components = _expand_components_guarded
    _INSTALLED = True


def discretize(m, xfrm="dae.collocation", **kw):
    """Apply a dae discretization that also descends into Disjuncts.

    ``xfrm`` is the discretization transformation name (e.g. "dae.collocation",
    "dae.finite_difference"). Remaining kwargs (nfe, ncp, scheme, ...) pass through.
    Disjuncts are temporarily reclassified to Block so dae expands ContinuousSet-indexed
    constraints inside them, then reclassified back so gdp transforms still work.
    """
    install()
    disjuncts = list(m.component_objects(Disjunct, descend_into=True))
    for d in disjuncts:
        d.parent_block().reclassify_component_type(d, Block)

    try:
        TransformationFactory(xfrm).apply_to(m, **kw)
    finally:
        for d in disjuncts:
            d.parent_block().reclassify_component_type(d, Disjunct)


def _has_nonlinear(m):
    """True if any active constraint body is nonlinear (degree None or > 1)."""
    for c in m.component_data_objects(Constraint, active=True, descend_into=True):
        d = c.body.polynomial_degree()
        if d is None or d > 1:
            return True

    return False


def apply_gdp(m, kind="bigm", m_solver="gurobi"):
    """Apply a stock gdp reformulation.

    kind in {bigm, hull, mbigm, psplit, cuttingplane}:
      - mbigm: Multiple Big-M. Tight M via subproblems solved with a V1-API `m_solver`
        (gurobi for linear, baron for nonlinear).
      - psplit: P-split/"between steps" (gdp.partition_disjuncts, num_partitions=2) followed
        by gdp.hull. partition_disjuncts is GDP->GDP: it adds an auxiliary
        var upper-bounding each partition's subexpression (per <= / >= side) and aggregates
        them, then gdp.hull reformulates the enlarged GDP. The aux-var bounds use Pyomo's
        default compute_bounds_method (FBBT), so no auxiliary solver is involved.
      - cuttingplane: big-M augmented with cutting planes separated from the hull relaxation
        (gdp.cuttingplane, separation solver name string). DR-only, fails on nonlinear due to hull.
    """
    install()
    if kind == "mbigm":
        from pyomo.environ import SolverFactory

        TransformationFactory("gdp.mbigm").apply_to(
            m, solver=SolverFactory(m_solver), threads=1, use_primal_bound=True
        )
    elif kind == "psplit":
        TransformationFactory("gdp.partition_disjuncts").apply_to(m, num_partitions=2)
        TransformationFactory("gdp.hull").apply_to(m)
    elif kind == "cuttingplane":
        if _has_nonlinear(m):
            raise NotImplementedError(
                "cuttingplane: nonlinear (hull-based) not supported"
            )

        TransformationFactory("gdp.cuttingplane").apply_to(m, solver="gurobi")
    else:
        TransformationFactory(f"gdp.{kind}").apply_to(m)


# install on import
install()
