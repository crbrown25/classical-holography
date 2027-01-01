"""Check the coefficient identities of Sections S1-S5 by exact arithmetic.

Run with Python and SymPy. Pass --details to print the rational functions.
The calculation checks finite algebraic identities. It does not test the
analytic arguments establishing regularity, perturbation theory or uniqueness.
"""

import argparse
from math import factorial

import sympy as sp

T, z = sp.symbols("t z")
p = sp.symbols("p0:6")  # p[j] denotes the jth derivative at the shell center.
B11, B13, B22 = sp.symbols("B11 B13 B22")
one = sp.Integer(1)
beta = 6 - z / 3
kappa = beta / 2


def check(actual, expected, label):
    residual = sp.cancel(actual - expected)
    if residual != 0:
        raise ArithmeticError(f"{label} gave residual {residual}")


def multiply(a, b):
    """Multiply coefficient lists through degree six."""
    return [sp.expand(sum(a[j] * b[i - j] for j in range(i + 1)))
            for i in range(7)]


def compose(outer, inner):
    """Compose polynomials modulo degree seven by Horner's rule."""
    result = [0] * 7
    for c in reversed(outer):
        result = multiply(result, inner)
        result[0] += c
    return result


def derivative(expr, variables, slopes):
    return sp.expand(sum(sp.diff(expr, x) * dx for x, dx in zip(variables, slopes)))


def potential_terms():
    """Expand V at the optical midpoint by first inverting x = X(s).

    Normalize X(0)=0 and X'(0)=1. Let speed be the Taylor coefficients
    of X'. Write inverse for the coefficients of X^{-1}. Then
    V(x) = [X'(X^{-1}(x))]^{-2}. This route avoids the q recurrence.
    """
    speed = [one]
    for i in range(6):
        speed.append(sp.expand(sum(p[j] * speed[i - j] / factorial(j)
                                   for j in range(i + 1)) / (i + 1)))
    x = [0] + [speed[i] / (i + 1) for i in range(7)]
    inverse = [0, one, 0, 0, 0, 0, 0]
    for j in range(2, 7):
        inverse[j] = -compose(x[:j + 1], inverse)[j]
    back = compose(x[:7], inverse)
    for i, coeff in enumerate(back):
        check(coeff, int(i == 1), f"X(X^(-1)) at degree {i}")
    speed_in_x = compose(speed, inverse)
    speed_in_x[0] -= 1
    potential = compose([(-1)**j * (j + 1) for j in range(7)], speed_in_x)

    # Verify the separate differential recurrences in (S3).
    q = tj = one
    for j in range(7):
        check(potential[j], q, f"q{j}")
        check(factorial(j) * speed[j], tj, f"T{j}")
        if j < 6:
            tj = sp.expand(derivative(tj, p, p[1:]) + p[0] * tj)
            q = sp.expand((derivative(q, p, p[1:]) - (j + 2) * p[0] * q) / (j + 1))

    # E=L/h, D=M at this normalization, and x(t)=D+hEt.
    E = [x[i + 1] / 2**i if i % 2 == 0 else 0 for i in range(7)]
    D = [x[i] / 2**i if i % 2 == 0 else 0 for i in range(7)]
    pos = [0] + [D[i] + T * E[i - 1] for i in range(1, 7)]
    U = multiply(multiply(E, E), compose(potential, pos))
    for i, term in enumerate(U):
        check(term.xreplace({T: -T}), (-1)**i * term, f"reflection at {i}")
    check(U[0], one, "leading coefficient")
    print("PASS  Taylor reversion, potential coefficients and reflection")
    return U, potential, speed, E, D


def moment_table():
    # C[j] is the cosine moment and M[j] the free eigenfunction moment.
    C, M = [0] * 7, [0] * 7
    M[0] = one
    for i in (2, 4, 6):
        C[i] = sp.expand(i * (one / 2**(i - 2) - (i - 1) * C[i - 2]) / (4 * z))
        M[i] = one / (2**i * (i + 1)) - C[i]
    check(M[2], one / 12 - 1 / (2*z), "M2")
    check(M[4], one / 80 - 1 / (4*z) + 3 / (2*z**2), "M4")
    check(M[6], one / 448 - 3 / (32*z) + 15 / (8*z**2) - 45 / (4*z**3), "M6")
    return C, M


C, M = moment_table()


def average(poly, moments=M):
    return sp.expand(sum(c * moments[i] for (i,), c in sp.Poly(poly, T).terms()))


def bilinear_terms():
    k = sp.sqrt(z)
    A = {1: (one/4 - T**2) / (4*k), 2: T*(one/4 - T**2) / (6*k)}
    D = {1: T / (4*z), 2: T**2 / (4*z)}
    for i in A:
        for endpoint in (-one/2, one/2):
            check(A[i].subs(T, endpoint), 0, "Dirichlet endpoint")
        check(sp.diff(A[i], T, 2) + 2*k*sp.diff(D[i], T), 0, "cosine term")
        check(sp.diff(D[i], T, 2) - 2*k*sp.diff(A[i], T), T**i-M[i], "sine term")
    result = {}
    for (i, j), symbol, expected in [
        ((1, 1), B11, (z - 15)/(48*z**2)),
        ((1, 3), B13, (z**2 - 55*z + 420)/(320*z**3)),
        ((2, 2), B22, (z**2 - 75*z + 630)/(720*z**3)),
    ]:
        v = T**j - M[j]
        response = average(v*D[i]) + average(sp.diff(v*A[i], T), C)/(2*k)
        check(response, expected, f"B{i}{j}")
        result[symbol] = sp.cancel(response)
    print("PASS  free moments and the three bilinear responses (S2), (S6)-(S8)")
    return result


def eigenvalue_terms(U, q, speed, E, D):
    # Compare all linear terms independently to the truncated expression (S5).
    w = sp.Symbol("w")
    e = sum(E[2*i] * w**i for i in range(4))
    d = sum(D[2*i] * w**i for i in range(4))
    reference = (e**2*(1+q[1]*d+q[2]*d**2+q[3]*d**3)
                 + w*e**4*M[2]*(q[2]+3*q[3]*d+6*q[4]*d**2)
                 + w**2*e**6*M[4]*(q[4]+5*q[5]*d) + w**3*e**8*M[6]*q[6])
    # Truncate in w before expanding any polynomial in the p derivatives.
    linear = sp.series(reference, w, 0, 4).removeO()
    for i in range(4):
        check(average(U[2*i]), linear.coeff(w, i), f"linear term (S5), i={i}")

    f4 = average(U[2])
    check(f4, (p[1]-beta*p[0]**2/2)/(2*z), "F4")
    j = 2*speed[2]*q[1]/8 + speed[1]*q[2]/4
    check(U[1], q[1]*T, "U3")
    check(U[2]-U[2].subs(T, 0), q[2]*T**2, "U4 without the constant")
    check(U[3], j*T+q[3]*T**3, "U5")
    f6 = average(U[4]) + U[1].coeff(T)**2*B11
    f8 = (average(U[6]) + 2*U[1].coeff(T)*(U[3].coeff(T)*B11+U[3].coeff(T, 3)*B13)
          + U[2].coeff(T, 2)**2*B22)
    print("PASS  linear averages and eigenvalue terms (S5), (S9)")
    return f6, f8


def generate(expr, variables, slopes, count):
    result = [expr]
    for _ in range(count):
        result.append(derivative(result[-1], variables, slopes))
    return dict(zip(p, result))


m, d, Z = sp.symbols("m d Z")


def sixth(f6, responses):
    m2, m3 = sp.symbols("m2 m3")
    jets = generate(m+d, (m, d, Z, m2), (Z, beta*m*d, m2, m3), 3)
    plus = sp.expand((-4*z)**2 * f6.xreplace(jets))
    delta = sp.expand((plus - plus.xreplace({d: -d}))/(2*d))
    den = z**2+30*z-405
    head = -2*den/45
    check(delta.coeff(m2), head, "C_*")
    check(delta.coeff(B11), 128*z**2*m, "bilinear part of (S11)")
    source = sp.cancel((head*m2 - delta.xreplace(responses)) / (head*m))
    polynomial = sp.Poly(source, Z, m, d)
    a, b, c, e = (sp.factor(polynomial.coeff_monomial(term))
                  for term in (Z, m**2, d**2, 1))
    check(source, a*Z+b*m**2+c*d**2+e, "sixth-order system")
    check(a, 5*(z**3-18*z**2+279*z-1890)/(3*den), "a")
    check(b, -(z-9)*(z**3+3*z**2-90*z+2160)/(9*den), "b")
    check(c, -2*(58*z**2-1185*z+6210)/den, "c")
    check(e, 60*(z-15)/den, "e")
    rates = [one*0, 2*beta.subs(z, 0), one*6, one*16/9]
    for r in rates[2:]:
        check(r**2 - a.subs(z, 0)*r - 2*b.subs(z, 0), 0, "root at z=0")
    if len(set(rates)) != 4 or sum(r+s == 2*rates[1] for r in rates for s in rates) != 1:
        raise ArithmeticError("rate separation failed")
    print("PASS  sixth-order equation and nonresonance at z=0 (S11)-(S14)")
    return a, b, c, e


def eighth(f8, constants):
    # Hold all constants independent while extracting the highest weight.
    a, b, c, e = sp.symbols("a b c e")
    be = sp.Symbol("beta")
    jets = generate(m+d, (m, d, Z), (Z, be*m*d, m*(a*Z+b*m**2+c*d**2+e)), 5)
    plus = sp.expand((-4*z)**3 * f8.xreplace(jets))
    delta = sp.Poly(plus - plus.xreplace({d: -d}), m, d, Z)
    u = sp.Symbol("u")
    quadratic = 0
    for (i, j, k), coeff in delta.terms():
        weight = i+j+2*k
        if i % 2 != 1 or j % 2 != 1 or weight > 6:
            raise ArithmeticError(f"unexpected powers {i,j,k}")
        if weight == 6:
            if coeff.has(e, B11, B13, B22):
                raise ArithmeticError("a lower-weight term entered the quadratic")
            quadratic += coeff * u**((i-1)//2) * (be*u)**k / 2
    av, bv, cv, ev = constants
    uv = sp.factor(cv/(2*beta**2-av*beta-bv))
    G = 4*z**4-99*z**3+288*z**2+8505*z-55890
    check(uv, -9*(58*z**2-1185*z+6210)/G, "u")
    value = sp.factor(quadratic.xreplace({a: av, b: bv, c: cv, be: beta, u: uv}))
    P = (1802*z**9-283172*z**8+17098002*z**7-558376155*z**6
         +11190947634*z**5-144911550447*z**4+1223147945520*z**3
         -6526291303980*z**2+20051930278800*z-27106041916800)
    check(value, -16*z*(z-6)*P/(63*G**2), "Q2(v)")
    check(value.subs(z, 0), 0, "obstruction at zero")
    check(sp.diff(value, z).subs(z, 0), -one*304128/23, "obstruction derivative")
    print("PASS  eighth-order obstruction (S15)-(S19) and derivative -304128/23")
    return uv, value


def initial_slope(U, f6, responses):
    # With p'=k p^2 and p(0)=1, the speed is (1-ks)^(-1/k).
    # Form the binomial series for (S21) in the variable alpha.
    k = sp.Symbol("kappa")
    jets = {p[j]: factorial(j)*k**j for j in range(6)}
    speed = [sp.prod(1+i*k for i in range(j))/sp.Integer(factorial(j))
             for j in range(7)]
    W = [speed[i]/((i+1)*2**i) if i % 2 == 0 else 0 for i in range(7)]
    C0 = [speed[i]/((i+1)*2**(i+1)) if i % 2 == 1 else 0 for i in range(7)]
    b = [sp.prod(i*(k-1)-2 for i in range(j))/sp.Integer(factorial(j))
         for j in range(7)]
    arg = [0] + [C0[i]+W[i]*T for i in range(6)]
    terms = multiply(multiply(W, W), compose(b, arg))
    for j in range(7):
        check(terms[j], U[j].xreplace(jets), f"initial-slope integrand order {j}")
    a_star = (z-6)*(4*z**2-75*z+360)/(12960*z)
    check(average(terms[2]).subs(k, kappa), 0, "quadratic coefficient in (S21)")
    check(average(terms[4]).subs(k, kappa), -a_star, "quartic coefficient in (S23)")

    theta, f = sp.symbols("theta f")
    forced = generate(theta, (theta,), (kappa*theta**2+f,), 3)
    poly = sp.expand(f6.xreplace(forced))
    b_star = 4*B11+f*(z**3-13*z**2+75*z-360)/(360*z**2)
    check(poly-poly.subs(theta, 0), b_star*theta**2-a_star*theta**4, "quartic in (S25)")
    b1 = b_star.subs(f, 3).xreplace(responses)
    check(b1, (z**3-13*z**2+85*z-510)/(120*z**2), "b_* for f=3")
    print("PASS  initial-slope integrand through degree six and the four-root example (S20)-(S25)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="print the rational functions")
    options = parser.parse_args()
    data = potential_terms()
    responses = bilinear_terms()
    f6, f8 = eigenvalue_terms(*data)
    constants = sixth(f6, responses)
    uv, value = eighth(f8, constants)
    initial_slope(data[0], f6, responses)
    if options.details:
        for key, result in zip(("a", "b", "c", "e", "u", "Q2(v)"), (*constants, uv, value)):
            print(key, "=", result)


if __name__ == "__main__":
    main()
