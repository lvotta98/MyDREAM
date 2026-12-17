"""Direct integral reference for the five BK potentials in normalized momentum.

The axisymmetric source has units of number per cubic metre per unit d³p.
This quadrature is independent of radial equation solvers and harmonic expansions.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss


def _radial_kernels(y):
    """Return 4π sinh(y) times the BK kernels, where r = cosh(y)."""
    w = np.sinh(y)
    r = np.cosh(y)
    # y*cosh(y)-sinh(y) starts at y³/3 and loses precision at coincidence.
    ry_minus_w = np.where(y < 1e-2,
                          y**3 * (1/3 + y**2 * (1/30 + y**2/840)),
                          r*y - w)
    return np.array([-np.ones_like(y), -w*w/2, -ry_minus_w*w/8, -r, -y*w/2])


def direct_potentials(source, p, xi, pmax, order=32):
    """Evaluate (Upsilon0, Upsilon1, Upsilon2, Pi0, Pi1) at one point.

    Integrate the vectorized callable source(p_prime, xi_prime) over the ball
    of radius pmax. Assume zero continuation. The quadrature splits the radial
    integral at the target. In a frame with the polar axis along the target,
    the relative rapidity y absorbs the 1/sqrt(r²-1) kernel singularity.

    Double order to check convergence for narrow temperature or pitch scales.
    """
    if not (np.isfinite(p) and p >= 0 and np.isfinite(pmax) and pmax > 0
            and -1 <= xi <= 1 and order >= 2):
        raise ValueError("Invalid target, source domain, or quadrature order.")
    x, weight = leggauss(order)
    z, weight = (1+x)/2, weight/2
    eta = np.arcsinh(p)
    etamax = np.arcsinh(pmax)
    if p == 0:
        s = etamax*z
        pp = np.sinh(s)
        # At the origin y=s. After division by sinh(y), p'²dη' gives p'dη'.
        angular_mean = np.broadcast_to(source(pp[:, None], x), (order, order)) @ weight
        return _radial_kernels(s) @ (weight*etamax*pp*angular_mean)

    edges = sorted({0., min(eta, etamax), etamax})
    cosphi = np.cos(2*np.pi*np.arange(2*order)/(2*order))
    total = np.zeros(5)
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = lo + (hi-lo)*z
        pp = np.sinh(s)
        ymin = np.abs(s-eta)
        width = 2*np.minimum(s, eta)
        dy = width[:, None]*z
        y = ymin[:, None] + dy
        # cosh(y) - cosh(ymin) = p*p'*(1-cos(angle)).
        ommu = 2*np.sinh(ymin[:, None] + dy/2)*np.sinh(dy/2)/(p*pp[:, None])
        ommu = np.clip(ommu, 0, 2)
        mu = 1-ommu
        sin_angle = np.sqrt(ommu*(2-ommu))
        xip = xi*mu[:, :, None] + np.sqrt(1-xi**2)*sin_angle[:, :, None]*cosphi
        values = np.broadcast_to(source(pp[:, None, None], xip), xip.shape)
        angular_mean = values.mean(axis=-1)
        # d³p'/γ' = (p'/p) dη' sinh(y) dy dφ.
        radial_weight = (hi-lo)*weight*(pp/p)*width/2
        total += np.einsum("kij,ij,i,j->k", _radial_kernels(y), angular_mean,
                           radial_weight, weight)
    return total
