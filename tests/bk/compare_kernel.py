"""Compare the actual DREAM five-potential solver and face stencils to quadrature."""

import json
import subprocess
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from bk_reference import direct_potentials

ROOT = Path(__file__).resolve().parents[2]


def background(q, xi):
    z = q*xi
    return np.exp(-q*q)*(1-q*q/9)**2*(1+0.6*z+0.125*(3*z*z-q*q))


def direct_coefficients(p, xi, order=36, pmax=3., anisotropy=(0.6,-0.125,0.375)):
    """Independent Beliaev–Budker tensor integral, BK Eqs. 2–3, A removed.

    The test background and its normal derivative vanish at the outer edge, so
    integration by parts gives F = integral U grad' b / (8π). Components use
    grad p and grad xi as covectors to compare directly with the face stencils.
    """
    z, weights = leggauss(order)
    z, weights = (z+1)/2, weights/2
    phi = 2*np.pi*np.arange(2*order)/(2*order)
    cosphi, sinphi = np.cos(phi), np.sin(phi)
    eta, gamma = np.arcsinh(p), np.hypot(1, p)
    # Orthonormal frame e_p, e_increasing_xi, e_azimuth.
    ez = np.array([xi, np.sqrt(1-xi*xi), 0.])
    transform = np.array([1., ez[1]/p])
    F, D = np.zeros(2), np.zeros((2, 2))
    for lo, hi in ((0., eta), (eta, np.arcsinh(pmax))):
        for node, weight in zip(z, weights):
            s = lo+(hi-lo)*node
            q = np.sinh(s)
            width = 2*min(s, eta)
            dy = width*z
            ym = abs(s-eta)
            y = ym+dy
            r, w = np.cosh(y), np.sinh(y)
            ommu = 2*np.sinh(ym+dy/2)*np.sinh(dy/2)/(p*q)
            mu, sine = 1-ommu, np.sqrt(ommu*(2-ommu))
            qp = np.stack(np.broadcast_arrays(q*mu[:, None],
                                              q*sine[:, None]*cosphi,
                                              q*sine[:, None]*sinphi), axis=-1)
            qz = qp @ ez
            dipole,radial,parallel=anisotropy
            anis = 1+dipole*qz+radial*q*q+parallel*qz*qz
            shell = np.exp(-q*q)*(1-q*q/pmax**2)**2
            b = shell*anis
            grad_anis = (dipole+2*parallel*qz[..., None])*ez+2*radial*qp
            grad_shell = -2*np.exp(-q*q)*((1-q*q/pmax**2)**2 + 2*(1-q*q/pmax**2)/pmax**2)*qp
            grad_b = shell*grad_anis + anis[..., None]*grad_shell
            # U ∝ [I+p⊗p - v⊗v]/w. d³p' contributes a factor w.
            v = (qp-r[:, None, None]*np.array([p,0.,0.]))/w[:, None, None]
            metric = np.diag([gamma*gamma,1.,1.])
            tensor = metric-v[..., :, None]*v[..., None, :]
            factor = r*r/gamma * (q/p)*width*weight*weights*(hi-lo)/4
            D += np.einsum("i,ij,ijab->ab", factor, b, tensor[:, :, :2, :2])/phi.size
            F += np.einsum("i,ijab,ijb->a", factor, tensor[:, :, :2, :], grad_b)/phi.size
    return F*transform, D*np.outer(transform, transform)


def compare(exe, n, isotropic=False):
    state = "isotropic" if isotropic else "anisotropic"
    lines = subprocess.check_output([exe, str(n), state], text=True).splitlines()
    source = (lambda q, xi: np.exp(-q*q)*(1-q*q/9)**2) if isotropic else background
    potential_errors, odd_errors, flux_errors = [], [], []
    pair = []
    for line in lines:
        tag, *fields = line.split()
        p, xi, *actual = map(float, fields)
        if tag == "H":
            expected = direct_potentials(source, p, xi, 3.)
            potential_errors.append(np.abs(actual/expected-1))
            pair.append((np.array(actual), expected))
            if len(pair) == 2:
                # Scale near-origin signed odd modes by the full potential.
                odd_errors.append(np.abs((pair[0][0]-pair[1][0])-(pair[0][1]-pair[1][1]))
                                  /np.abs(expected))
                pair.clear()
        elif not isotropic:
            F, D = direct_coefficients(p, xi)
            d = 0 if tag == "P" else 1
            expected = np.r_[F[d], D[d, :]]
            flux_errors.extend(np.abs(actual/expected-1))
    if isotropic:
        return np.max(potential_errors, axis=0).tolist()
    return {
        "cells_per_coordinate": n,
        "max_relative_error_by_potential": np.max(potential_errors, axis=0).tolist(),
        "max_scaled_odd_error_by_potential": np.max(odd_errors, axis=0).tolist(),
        "relative_face_errors_Fp_Dpp_Dpx_Fx_Dxp_Dxx": flux_errors,
    }


def main():
    exe = ROOT / "build/tests/bk/bk_probe"
    results = []
    for n in (12, 24, 48, 96):
        result = compare(exe, n)
        result["isotropic_max_relative_error_by_potential"] = compare(exe, n, isotropic=True)
        results.append(result)
    print(json.dumps(results, indent=2, allow_nan=False))
    for name in results[-1]:
        if "error" in name:
            coarse, fine = np.array(results[0][name]), np.array(results[-1][name])
            if not (np.all(fine < coarse) and np.max(fine) < 1e-2):
                raise SystemExit(f"Independent refinement check failed for {name}.")


if __name__ == "__main__":
    main()
