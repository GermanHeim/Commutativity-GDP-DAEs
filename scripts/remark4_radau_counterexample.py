"""Reproduce the three-point Radau counterexample in Remark 4."""

from math import sqrt


def multiply(left: list[float], right: list[float]) -> list[float]:
    """Multiply polynomials stored in ascending-pow order."""
    result = [0.0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            result[i + j] += a * b

    return result


def evaluate_integral(coefficients: list[float], upper: float) -> float:
    """Integrate an ascending-pow poly from zero to ``upper``."""
    return sum(
        coefficient * upper ** (power + 1) / (power + 1)
        for power, coefficient in enumerate(coefficients)
    )


def integration_row(nodes: list[float], upper: float) -> list[float]:
    """Return the integrals of the Lagrange basis from zero to ``upper``."""
    row = []
    for i, node in enumerate(nodes):
        basis = [1.0]
        denominator = 1.0
        for j, other in enumerate(nodes):
            if i == j:
                continue

            basis = multiply(basis, [-other, 1.0])
            denominator *= node - other

        row.append(evaluate_integral([c / denominator for c in basis], upper))

    return row


def main() -> None:
    root6 = sqrt(6.0)
    c1 = 2.0 / 5.0 - root6 / 10.0
    c2 = 2.0 / 5.0 + root6 / 10.0
    nodes = [c1, c2, 1.0]
    q1 = integration_row(nodes, c1)

    paper_q1 = [
        11.0 / 45.0 - 7.0 * root6 / 360.0,
        37.0 / 225.0 - 169.0 * root6 / 1800.0,
        -2.0 / 225.0 + root6 / 75.0,
    ]
    for computed, stated in zip(q1, paper_q1):
        assert abs(computed - stated) < 1e-14

    m_rd = c1
    m_dr = sum(abs(coefficient) for coefficient in q1)
    paper_m_dr = 16.0 / 225.0 + 79.0 * root6 / 900.0
    assert abs(m_dr - paper_m_dr) < 1e-14
    assert abs(sum(q1) - c1) < 1e-14

    z_at_c1 = 0.1
    relaxed_y1 = 0.5
    alpha = z_at_c1 / c1
    rd_rhs = m_rd * (1.0 - relaxed_y1)
    dr_rhs = m_dr * (1.0 - relaxed_y1)

    assert alpha < 1.0
    assert z_at_c1 <= dr_rhs
    assert z_at_c1 > rd_rhs

    print(f"c1                          = {c1:.12f}")
    print(f"first Radau integration row = {q1}")
    print(f"M_RD                        = {m_rd:.12f}")
    print(f"M_DR                        = {m_dr:.12f}")
    print(f"witness control alpha       = {alpha:.12f}")
    print(f"RD right-hand side          = {rd_rhs:.12f}")
    print(f"DR right-hand side          = {dr_rhs:.12f}")


if __name__ == "__main__":
    main()
