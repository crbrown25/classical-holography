"""Reproduce Table I by sine projection (supplement, S6.1).

Run with Python 3 and mpmath. No data files or network access are used.
All arithmetic for the projections uses 40 decimal digits.
"""

from functools import lru_cache

from mpmath import mp


MODELS = ("Schwarzschild", "Area")
COARSE = (12, 48)
FINE = (24, 96)
PRECISION = 40


def widths():
    """The five widths in the dimensionless coordinate y."""
    return [mp.mpf("0.4") / 2**j for j in range(5)]


def geometry(y, model):
    """Return x and rho in Eq. (S29), with r0 = 1."""
    q0 = mp.atanh(1 / mp.sqrt(3))
    if model == "Schwarzschild":
        z = mp.tanh(q0 + y / 2)
        r = 2 / (3 * (1 - z*z))
        return r + mp.mpf(2)/3 * mp.log(3*r/2 - 1), r/z
    if model == "Area":
        z = mp.tanh(q0 - y / 2)
        r = 3 * (1 - z*z) / 2
        return r, r*z
    raise ValueError("Unknown model")


@lru_cache(maxsize=None)
def quadrature(nodes, digits):
    """Cache each quadrature at its requested precision."""
    with mp.workdps(digits):
        return mp.gauss_quadrature(nodes, "legendre")


def projected_q(h, model, modes, nodes):
    """Compute Q(h) using Eqs. (S28) and (S31)."""
    u, w = quadrature(nodes, mp.dps)
    x_left = geometry(-h/2, model)[0]
    length = geometry(h/2, model)[0] - x_left
    S = mp.matrix(modes, nodes)
    for i in range(nodes):
        x, rho = geometry(h*u[i]/2, model)
        xi = (x - x_left) / length
        weight = mp.sqrt(2*h*length*w[i]/rho)
        for j in range(modes):
            S[j, i] = weight * mp.sinpi((j+1)*xi)
    H = S * S.T
    for j in range(modes):
        H[j, j] += ((j+1) * mp.pi)**2
    F = mp.eigsy(H, eigvals_only=True)
    return 4*mp.pi**2 * (F[1] - F[0] - 3*mp.pi**2) / (3*h**4)


def main():
    with mp.workdps(PRECISION):
        maximum = mp.mpf(0)
        print("Q at 24 modes and 96 nodes, with changes from 12 modes and 48 nodes")
        print("     h    Schwarzschild        Area       max absolute change")
        for h in widths():
            row = [projected_q(h, model, *FINE) for model in MODELS]
            coarse = [projected_q(h, model, *COARSE) for model in MODELS]
            change = max(abs(a - b) for a, b in zip(row, coarse))
            maximum = max(maximum, change)
            print(f"{float(h):6.3f}   {float(row[0]):12.6f}  {float(row[1]):12.6f}"
                  f"       {mp.nstr(change, 9)}")
        print("Maximum change in Q:", mp.nstr(maximum, 12))
        assert maximum < mp.mpf("2.87e-10")


if __name__ == "__main__":
    main()
