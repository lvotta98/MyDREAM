"""Verification of the independent reference and audit. Run with python -m unittest."""

import unittest

import numpy as np
from numpy.polynomial.legendre import legval
from scipy.integrate import quad_vec

from bk_reference import direct_potentials
from relaxation_budget import (audit, continuum_prediction, counterstreams,
                               grid_budget, REST_KEV, temperature_kev)


def axial_potential(p, pmax, ell):
    """Original integral in (p',xi') with target on the positive polar axis."""
    def radial(q):
        def polar(mu):
            # Stable r-1 from the longitudinal rapidity gap and opening angle.
            rm1 = 2*np.sinh((np.arcsinh(q)-np.arcsinh(p))/2)**2 + p*q*(1-mu)
            r = 1+rm1
            w = np.sqrt(rm1*(2+rm1))
            y = np.arcsinh(w)
            kernels = np.array([-1/w, -w/2, -(r*y-w)/8, -r/w, -y/2])
            return legval(mu, [0]*ell+[1])*kernels
        angular = quad_vec(polar, -1, 1, epsrel=1e-8)[0]
        return 0.5*q*q/np.hypot(1, q)*np.exp(-2*q*q)*angular
    return quad_vec(radial, 0, pmax, points=[p], epsrel=1e-6)[0]


class ReferenceTests(unittest.TestCase):
    def test_origin(self):
        for theta in (0.01, 0.1, 1.):
            pmax = np.sqrt(50*theta*(2+50*theta))
            source = lambda p, xi: np.exp(-p**2/((1+np.hypot(1, p))*theta))
            result = direct_potentials(source, 0, 1, pmax, order=48)
            np.testing.assert_allclose(result[[0, 3, 1]], [
                -theta, -theta*(1+theta), -theta**2*(1+theta)], rtol=1e-12)
            self.assertLess(result[2], 0)

    def test_rotated_modes(self):
        p, xi, pmax = 0.62, -0.43, 2.
        for ell in (0, 1, 2):
            coeff = [0]*ell+[1]
            source = lambda q, mu: np.exp(-2*q*q)*legval(mu, coeff)
            expected = axial_potential(p, pmax, ell)*legval(xi, coeff)
            np.testing.assert_allclose(direct_potentials(source, p, xi, pmax),
                                       expected, rtol=2e-7, atol=1e-11)

    def test_norse_prediction(self):
        continuum = continuum_prediction()
        errors = []
        for n in (32, 64, 128):
            # Graded radial and pitch grids, as in the DREAM output budget.
            pf = 3*np.linspace(0, 1, n+1)**1.3
            xf = -np.cos(np.linspace(0, np.pi, n+1))
            p, xi = (pf[1:]+pf[:-1])/2, (xf[1:]+xf[:-1])/2
            w = 2*np.pi*p**2*np.diff(pf)*np.diff(xf)[:, None]
            f = counterstreams(p, xi[:, None])
            density, energy, momentum, unsigned = grid_budget(f, p, xi, w)
            errors.append(abs(temperature_kev(energy/density)/continuum["temperature_keV"] - 1))
            self.assertLess(abs(momentum)/unsigned, 2e-14)
        self.assertTrue(errors[0] > errors[1] > errors[2])
        self.assertLess(errors[-1], 1e-3)
        self.assertAlmostEqual(continuum["temperature_keV"], 61.2511, places=3)
        self.assertLess(abs(density/continuum["density_m-3"]-1), 1e-3)

        # A stationary shape fit measures relaxation independently of energy.
        theta = continuum["temperature_keV"]/REST_KEV
        equilibrium = np.broadcast_to(np.exp(-(np.hypot(1, p)-1)/theta), f.shape)
        history = np.stack([equilibrium, equilibrium])
        result = audit(history, p, xi, w)
        self.assertEqual(result["maximum_relative_energy_drift"], 0)
        self.assertAlmostEqual(result["stationary_shape_fit_final"]["temperature_keV"],
                               continuum["temperature_keV"], places=4)


if __name__ == "__main__":
    unittest.main()
