"""Predict and audit closed-box electron relaxation using cylindrical p,xi data."""

import argparse
import json

import h5py
import numpy as np
from scipy.constants import physical_constants
from scipy.optimize import brentq, minimize_scalar
from scipy.special import kve

REST_KEV = physical_constants["electron mass energy equivalent in MeV"][0]*1000
THETA_BEAM = 10/REST_KEV
P_BEAM = 3*np.sqrt(2*THETA_BEAM)
N_BEAM = 1e19


def counterstreams(p, xi, n_plus=N_BEAM, n_minus=N_BEAM):
    """NORSE Eq. (38) with proper densities and opposite three-thermal boosts."""
    norm = 4*np.pi*THETA_BEAM*kve(2, 1/THETA_BEAM)
    gamma = np.hypot(1, p)
    gamma_beam = np.hypot(1, P_BEAM)
    base = (1-gamma_beam*gamma)/THETA_BEAM
    shift = P_BEAM*p*xi/THETA_BEAM
    return (n_plus*np.exp(base+shift) + n_minus*np.exp(base-shift))/norm


def mean_kinetic_energy(theta):
    """Mean rest-frame Maxwell–Jüttner kinetic energy divided by m_e c²."""
    if theta < 1e-5:
        return theta*(1.5 + theta*(15/8 - 15*theta/8))
    return kve(1, 1/theta)/kve(2, 1/theta) + 3*theta - 1


def temperature_kev(energy_per_particle):
    if not np.isfinite(energy_per_particle) or energy_per_particle <= 0:
        raise ValueError("Positive mean kinetic energy required.")
    theta = brentq(lambda t: mean_kinetic_energy(t)-energy_per_particle,
                   energy_per_particle/4, energy_per_particle)
    return theta*REST_KEV


def continuum_prediction():
    """NORSE Eq. (39), total density and stationary equilibrium temperature."""
    g = np.hypot(1, P_BEAM)
    # Lorentz transform of the perfect-fluid stress-energy tensor.
    mean_e = g*(1 + mean_kinetic_energy(THETA_BEAM) + THETA_BEAM) - THETA_BEAM/g - 1
    return {"boost_p": P_BEAM, "density_m-3": 2*g*N_BEAM,
            "temperature_keV": temperature_kev(mean_e)}


def grid_budget(f, p, xi, volume):
    """Independent cell-centre moments, f in DREAM axis order [..., xi, p]."""
    f = np.asarray(f, dtype=float)
    p = np.asarray(p, dtype=float)
    xi = np.asarray(xi, dtype=float)
    if f.shape[-2:] != (xi.size, p.size) or volume.shape != f.shape[-2:]:
        raise ValueError("Expected the last two dimensions to be (xi, p).")
    if not np.all(np.isfinite(f)) or np.any(volume <= 0) or not np.all(np.isfinite(volume)):
        raise ValueError("Nonfinite distribution or invalid cylindrical cell weights.")
    weight = f*volume
    kinetic = p**2/(1+np.hypot(1, p))
    ppar = xi[:, None]*p
    return tuple(np.sum(weight*observable, axis=(-2, -1))
                 for observable in (1., kinetic, ppar, np.abs(ppar)))


def shape_fit(f, p, volume):
    """Fit a stationary Jüttner shape independently of the measured energy.

    Minimize total variation to a normalized positive model. Evaluate this
    discrepancy on signed cell masses, so negative tails contribute to it.
    """
    measure = f*volume
    mass = measure.sum()
    if mass <= 0:
        return None
    observed = measure/mass
    kinetic = p*p/(1+np.hypot(1, p))
    def distance(log_theta):
        shape = np.exp(-(kinetic-kinetic.min())/np.exp(log_theta))
        model = volume*shape
        return 0.5*np.sum(np.abs(model/model.sum()-observed))
    optimum = minimize_scalar(distance, bounds=(-18., 12.), method="bounded",
                              options={"xatol": 1e-10})
    return {"temperature_keV": float(np.exp(optimum.x)*REST_KEV),
            "total_variation_distance": float(optimum.fun)}


def audit(f, p, xi, volume):
    density, energy, momentum, abs_momentum = grid_budget(f, p, xi, volume)
    if f.ndim != 3 or np.any(density <= 0) or energy[0] <= 0 or abs_momentum[0] <= 0:
        raise ValueError("Expected a nondegenerate time series of electron distributions.")
    return {
        "density_initial_m-3": float(density[0]),
        "kinetic_energy_initial_mec2_per_m3": float(energy[0]),
        "parallel_momentum_initial_mec_per_m3": float(momentum[0]),
        "maximum_relative_density_drift": float(np.max(np.abs(density/density[0]-1))),
        "maximum_relative_energy_drift": float(np.max(np.abs(energy/energy[0]-1))),
        "maximum_parallel_momentum_change_over_initial_unsigned": float(
            np.max(np.abs(momentum-momentum[0]))/abs_momentum[0]),
        "maximum_negative_mass_fraction": float(np.max(
            np.sum(np.maximum(-f, 0)*volume, axis=(-2, -1))/density)),
        "minimum_f": float(f.min()),
        "minimum_f_over_initial_peak": float(f.min()/f[0].max()),
        "stationary_equivalent_initial_temperature_keV": temperature_kev(energy[0]/density[0]),
        "stationary_equivalent_final_temperature_keV": temperature_kev(energy[-1]/density[-1]),
        "stationary_shape_fit_final": shape_fit(f[-1], p, volume),
    }


def read_dream(path, radius):
    """Use saved DREAM weights exactly, including the spatial-volume division."""
    with h5py.File(path, "r") as handle:
        grid = handle["grid/hottail"]
        p, xi = grid["p1"][:], grid["p2"][:]
        if int(np.asarray(grid["type"]).item()) != 1:
            raise ValueError("Only p,xi momentum grids are supported.")
        geometry = grid["Vprime"][radius]/handle["grid/VpVol"][radius]
        if not np.allclose(geometry, 2*np.pi*p**2, atol=1e-14, rtol=1e-8):
            raise ValueError("The momentum budget requires constant-B cylindrical geometry.")
        vol = geometry*grid["dp2"][:][:, None]*grid["dp1"][:]
        f = handle["eqsys/f_hot"][:, radius, :, :]
    return f, p, xi, vol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", help="DREAM HDF5 output to audit")
    parser.add_argument("--radius", type=int, default=0)
    args = parser.parse_args()
    result = {"NORSE_continuum_prediction": continuum_prediction()}
    if args.output:
        result["DREAM_history"] = audit(*read_dream(args.output, args.radius))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
