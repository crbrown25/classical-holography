"""Independent Taylor shooting check of Table I (supplement, S6.2).

Run in the same directory as make_table.py with Python 3 and mpmath.
The root solver uses no projected eigenvalues or limiting values of Q.
"""

from mpmath import mp

from make_table import FINE, MODELS, PRECISION, projected_q, widths


DEGREES = (94, 120)
SHOOTING_PRECISION = 52


def coefficients(h, model, degree):
    """Return Taylor coefficients of D = R'/R and T = (R/mean R)^2."""
    sign = {"Schwarzschild": 1, "Area": -1}[model]
    z = [mp.tanh(mp.atanh(1 / mp.sqrt(3)) - sign*h/4)]
    inverse_z = [1 / z[0]]
    D = []
    # R is determined only up to a factor. Set R(0) = 1.
    R = [mp.mpf(1)]
    for j in range(degree):
        # In both models the formulas in S6.2 give D = h(3z - 1/z)/2.
        D.append(h * (3*z[j] - inverse_z[j]) / 2)
        R.append(mp.fdot(D, reversed(R)) / (j+1))
        # z' = sign*h*(1-z^2)/2 and z*(1/z) = 1.
        z.append(sign*h * (int(j == 0) - mp.fdot(z, reversed(z))) / (2*(j+1)))
        inverse_z.append(-mp.fdot(z[1:], reversed(inverse_z)) / z[0])
    mean = mp.fsum(r/(j+1) for j, r in enumerate(R))
    T = [mp.fdot(R[:j+1], R[j::-1]) / mean**2 for j in range(degree)]
    return D, T


def shooting_q(h, model, degree):
    """Use (S32) and (S33) to find the first two squared products."""
    D, T = coefficients(h, model, degree)
    shift = 2*h**2

    def endpoint(F):
        Y = [mp.mpf(0), mp.mpf(1)]
        derivative = [mp.mpf(1)]
        for j in range(degree-1):
            # [t^j] of D*Y' and T*Y, respectively.
            first = mp.fdot(D[:j+1], reversed(derivative))
            second = mp.fdot(T[:j+1], Y[j::-1])
            term = (shift*Y[j] + first - F*second) / ((j+1)*(j+2))
            Y.append(term)
            derivative.append((j+2)*term)
        return mp.fsum(Y)

    def root(n):
        guess = (n*mp.pi)**2 + shift
        return mp.findroot(endpoint, (guess, guess + mp.mpf("0.01")))

    return 4*mp.pi**2 * (root(2) - root(1) - 3*mp.pi**2) / (3*h**4)


def main():
    with mp.workdps(SHOOTING_PRECISION):
        maxima = [mp.mpf(0) for _ in DEGREES]
        print("Differences from the independently recomputed 24-mode projection")
        print("     h   model              Q (degree 120)    |error 94|     |error 120|")
        for h in widths():
            for model in MODELS:
                with mp.workdps(PRECISION):
                    reference = projected_q(+h, model, *FINE)
                values = [shooting_q(h, model, degree) for degree in DEGREES]
                errors = [abs(q - reference) for q in values]
                for j, err in enumerate(errors):
                    maxima[j] = max(maxima[j], err)
                    assert f"{float(values[j]):.6f}" == f"{float(reference):.6f}"
                print(f"{float(h):6.3f}   {model:14s}    {float(values[-1]):12.6f}"
                      f"       {mp.nstr(errors[0], 6):12s}   {mp.nstr(errors[1], 6)}")
        for degree, error in zip(DEGREES, maxima):
            print(f"Maximum difference in Q at degree {degree}: {mp.nstr(error, 12)}")
        assert maxima[-1] < mp.mpf("3.3e-12")


if __name__ == "__main__":
    main()
