"""Synthetic checks of reconstruction at a fixed spherical boundary.

Run with Python 3, NumPy and SciPy (including cumulative_simpson).
Tested on Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. No network access.
Example: python3 fixed_wall.py

This script is a check of smooth, noiseless cases, not an estimator for
noisy data. z is inward optical depth. For the trace, a=(t+z)/2,
b=(t-z)/2, W is the impulse tail, G denotes its a derivative (J in the
article), and the sampled signal is D(2*z). All mass outputs are G*m/(c^2*R).

All radii use the outer radius R as unit and all times use R/c.
The solver sees either a frequency, a pair of readings, or a response trace.
The target profiles are used to synthesize data and to evaluate errors only.
"""
import numpy as np
from scipy.integrate import solve_ivp, cumulative_simpson
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline

def center_parameter(frequency):
    """Input: local angular frequency times R/c in the dipole ground mode."""
    def mismatch(alpha):
        # Regular solution u=s^2 sum c_j s^j. Multiply the ODE by 1-alpha*s.
        lam = frequency**2 / (1-alpha)
        c = [1.0]
        for j in range(1, 280):
            v = alpha*j*(j+1)*c[j-1]
            if j >= 2:
                v -= lam*c[j-2]
            if j >= 3:
                v += lam*alpha*c[j-3]
            c.append(v/(j*(j+3)))
        return sum(c)
    # Only the example below is intended. The bracket stays below the first
    # possible excited-state crossing since F^2/(1-alpha) < 4*pi^2 throughout this bracket.
    return brentq(mismatch, 0., 0.82, xtol=2e-15)

def shell_parameters(half_time, frequency):
    """Input: cT_R/R and angular frequency times R/c, with unknown reflector."""
    d = half_time
    product = d*frequency
    if not (np.pi < product < 2*np.pi):
        raise ValueError("This shooting routine is for the two examples only.")
    def mismatch(w):
        def rhs(t, y):
            V = 2*d*d / ((1-d*w*t)**2 * (1 + d*(1/w-w)*t))
            return y[1], (V - product**2)*y[0]
        return solve_ivp(rhs, [0.,1.], [0.,1.], method='DOP853',
                         rtol=2e-13, atol=2e-15).y[0,-1]
    w = brentq(mismatch, 0.025, 0.99*min(1.,1/d), xtol=2e-14)
    return 1.-w*w, 1.-d*w

def model(z, power):
    """Synthetic target m(r) = 3 r^(power+1)/8. Only used in the forward problem."""
    K = .75
    def clock_factor(r):
        return ((1-K)/(1-K*r**power))**(1/(2*power))
    def drdz(z, r):
        return -clock_factor(r)*np.sqrt(1-K*r**power)
    r = solve_ivp(drdz, [0., z[-1]], [1.], t_eval=z, method='DOP853',
                  rtol=1e-13, atol=1e-15).y[0]
    lapse = clock_factor(r)
    return r, lapse, .5*K*r**(power+1), 2*(lapse/r)**2

def simulate_response(depth, n, power, refinement=5):
    """Solve the forward wave equation on a finer grid in a,b.
    Data are the inward derivative of the returning field at the wall.
    The early tail at zero is the limiting value fixed by R and ell.
    """
    if refinement < 4:
        raise ValueError("The fourth-order backward stencil needs refinement >= 4.")
    m = refinement*n
    z = np.linspace(0., depth, m+1)
    h = depth/m
    q = model(z, power)[-1]
    front = -0.5*cumulative_simpson(q, x=z, initial=0.)
    scale = 1 - h*h*q/2
    initial_value = -0.5*q[0]
    # Sweep one diagonal a+b=k at a time. On that diagonal use b as index.
    # The data use -w_b(a,a) = w_a(a,a) at a=b, since w(a,a)=0.
    earlier = np.zeros(m+1)
    prev = np.zeros(m+1)
    samples = np.zeros((5,n+1))
    for k in range(1,2*m+1):
        row = np.zeros(m+1)
        if k <= m:
            row[0] = front[k]
        lo, hi = max(1,k-m), (k+1)//2
        if hi>lo:
            row[lo:hi] = ((prev[lo:hi]+prev[lo-1:hi-1]) *
                          scale[k-2*lo::-2][:hi-lo] - earlier[lo-1:hi-1])
        # At a=b the tail is zero. Keep its last four neighbors along a=const.
        j = (-k) % (2*refinement)
        i = (k+j)//(2*refinement)
        if j < 5 and i*refinement>=j:
            samples[j,i] = row[i*refinement-j]
        earlier,prev = prev,row
    deriv = np.array([0., 4., -3., 4./3., -.25]) @ samples / h
    deriv[0] = initial_value
    return deriv

def invert_trace(z, response):
    """Reconstruct without a density template. R=1, ell=1 and p_r=0."""
    h = z[1]-z[0]
    q = np.empty_like(z)
    q[0] = -2*response[0]
    W = np.zeros(1)
    G = np.array([response[0]])
    for i in range(1,len(z)):
        # Trapezoidal quadrature along a, then backward in b.
        base = np.r_[W + 0.5*h*G, 0.]
        W = base.copy()
        q[i] = q[i-1]
        for iteration in range(6):
            integrand = q[i::-1]*W
            integrals = 0.5*h*np.cumsum((integrand[1:]+integrand[:-1])[::-1])[::-1]
            G = response[i] + np.r_[integrals,0.]
            q[i] = -2*G[0]
            W[:-1] = base[:-1]+0.5*h*G[:-1]
    rho = np.sqrt(2/q)
    s = -np.gradient(rho,h,edge_order=2)
    v = (s+np.sqrt(s*s+3))/3
    r = np.exp(-cumulative_simpson(v/rho, x=z, initial=0.))
    return r, r/rho, r*(1.-v*v)/2, q

def constant_potential_check():
    """Independent trace for q=2. Invert it without running the wave solver."""
    from scipy.special import j1
    z = np.linspace(0., 1.1, 1001)
    t = 2*z[1:]
    # For constant q the decaying Laplace solution is exp(-z sqrt(s^2+q)).
    # Its regular derivative trace has transform s-sqrt(s^2+q).
    signal = np.r_[-1., -np.sqrt(2)*j1(np.sqrt(2)*t)/t]
    q = invert_trace(z,signal)[-1]
    error = np.max(np.abs(q-2))
    print("Independent constant-potential test. Max q error:", error)
    assert error < 1.e-5


def main():
    constant_potential_check()
    # Finite-energy center, Supplement S8. Convert to outer-clock units.
    freq = 0.5*5.007911344104430825
    alpha = center_parameter(freq)
    print("Center limit. R/H =",alpha)
    assert abs(alpha-0.75)<1e-11
    # The times are generated from the two reflector examples in Supplement S8.
    for d, product, pair in [(np.sqrt(10)/3, 3.345744020661217740, (.6,.9)),
                              (3*np.sqrt(5)/4, 4.024688444439515321, (.2,.8))]:
        alpha, inner = shell_parameters(d, product/d)
        print("Fixed shell. Inner/H and outer/H =",inner*alpha,alpha)
        assert np.allclose((inner*alpha,alpha),pair,atol=1e-10,rtol=0)
    print("Target power, grid intervals, max absolute errors in r/R, N, m/R and qR^2")
    for power in (1,2):
        for n in (250,500,1000):
            z = np.linspace(0.,1.1,n+1)
            data = simulate_response(z[-1], n, power)
            recovered = invert_trace(z,data)
            truth = model(z,power)
            err = np.max(np.abs(np.array(recovered)-np.array(truth)),axis=1)
            print(power,n,*['%.5g'%v for v in err])
        # Estimate the early-time derivatives from seven positive-time
        # samples and the known value at zero. These are a separate check
        # on the local identities, not inputs to the inversion.
        early = np.polynomial.Polynomial.fit(2*z[:8], data[:8], deg=4)
        D1, D2 = early.deriv()(0.), early.deriv(2)(0.)
        s0 = -D1
        v0 = (s0+np.sqrt(s0*s0+3))/3
        m0 = (1.-v0*v0)/2
        boundary_density = m0+2*(1.-2*D2-3*s0*s0)/(3+v0**-2)
        print("Initial D', D'', m(1), 4*pi*density(1):", D1, D2, m0, boundary_density)
        assert abs(D1-.25)<1e-6
        assert abs(D2-(13-21*power)/32)<1e-4
        assert abs(boundary_density-.375*(power+1))<1e-4
        r,N,m,q = recovered
        print('At z=1.1: r, N, m =',r[-1],N[-1],m[-1])
        mass = CubicSpline(r[::-1],m[::-1])
        fraction = mass(.5)/mass(1.)
        density_ratio = (mass(.5,1)/.5**2)/(mass(.9,1)/.9**2)
        print('m(0.5)/m(1) =',fraction, ' and density(0.5)/density(0.9) =', density_ratio)
        assert abs(fraction - 0.5**(power+1)) < 1e-5
        assert abs(density_ratio - (.5/.9)**(power-2)) < 1e-3
        assert max(err)<0.001

if __name__ == '__main__':
    main()
