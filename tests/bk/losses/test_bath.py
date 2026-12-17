"""Separate-bath balances, secondary deposition and weak recoil response."""
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from benchmark import benchmark, MODELS
from check_source import thermal_states
import quench

BUILD = quench.D / 'build/tests/bk'
EV = 1.60217662e-19
G = 4 * np.pi * 2.8179403227e-15**2 * 299792458 * 15
TOL = 1e-8


def samples():
    thermal = [[n, t, t, t, .15, 0] for n, t in thermal_states()]
    # n, T_c, T_hot, T_i, cold fraction, upper-grid packet flag.
    extra = [[1e20, 20, 20, Ti, .15, 0] for Ti in (1, 200)]
    extra.extend([[2e19, 50, 1e4, 1e4, .01, 0], [1e20, 10, 10, 10, .01, 1]])
    return np.vstack((thermal, extra))


def packet_secondary(energy, n, fraction):
    """Direct eight-point energy integral for a packet above the thermal taper.

    The impact prior in neon.dat is independent of density. The packet lies
    above all thresholds and correction windows at T_c = 10 eV. The four
    species have the same charge fractions as in source.cpp.
    """
    charge = sum(q / (1 + s + .3*q) for s, z in enumerate([1, 1, 1, 10])
                 for q in range(1, z+1))
    power = 0.
    first = .5 * .01 / 16
    minimum = 510998.95 * first**2 / (1 + np.hypot(1, first))
    with quench.table_path('neon.dat').open() as stream:
        magic, nd, nrows = stream.readline().split()
        if (magic, nd, nrows) != ("BKLOSS1", "8", "11"):
            raise ValueError("Unexpected kinetic loss table")
        stream.readline()
        for _ in range(int(nrows)):
            z, q, cost, _, _, count = stream.readline().split()
            cost, count = float(cost), int(count)
            if energy < cost + 24*10:
                raise ValueError("Packet falls in the thermal correction window")
            raw = np.loadtxt(stream, max_rows=count)
            fit = np.loadtxt(stream, max_rows=count*int(nd)).reshape(int(nd), count, 4)
            if not np.all(fit[:, :, 1] == fit[0, :, 1]):
                raise ValueError("Unexpected density-dependent prior")
            k = np.interp(energy, raw[:, 0], fit[0, :, 1])
            sample = np.array([np.interp(energy, raw[:, 0], x) for x in raw[:, 5:].T])
            w, probability = np.split(sample, 2)
            mean = np.average(np.clip(w, minimum, .5*(energy-cost)), weights=probability)
            for s in (range(3) if z == "1" else [3]):
                lower = n / charge / (1 + s + .3*int(q))
                power += n*(1-fraction)*lower*k*mean*EV
    return power


def face_work(a, faces):
    """Reconstruct signed cold-target work directly from the input spectrum."""
    p = (faces[1:] + faces[:-1]) / 2
    volume = 4*np.pi*p*p*np.diff(faces)
    energy = 510998.95*p*p/(1 + np.hypot(1, p))
    f = np.exp(-(energy - energy[0]) / a.Th[:, None])
    f[a.packet == 1] = (faces[:-1] == 1.2)
    f *= (a.n * (1-a.fraction) / (f * volume).sum(axis=1))[:, None]
    flow = 4*np.pi*G*(a.n*a.fraction)[:, None]*f*(1 + faces[:-1]**2)
    return flow[:, 0], EV*(flow*np.diff(np.r_[0, energy])).sum(axis=1)


def evaluate(path, planned, faces):
    a = np.genfromtxt(path, delimiter=",", names=True).view(np.recarray)
    if not all(np.isfinite(a[k]).all() for k in a.dtype.names):
        raise ValueError(f"{path.name} has nonfinite probe values")
    given = np.column_stack([a[k] for k in ("n", "Tc", "Th", "Ti", "fraction", "packet")])
    np.testing.assert_array_equal(given, planned)
    f0, drag = face_work(a, faces)
    kinetic = a.dn_lower + a.dn_upper
    number = f0 + a.ionization + a.capture
    atomic = a.photons + a.binding_up + a.binding_down
    work = atomic + abs(a.drag) + abs(a.recoil)
    if min(number.min(), work.min(), atomic.min()) <= 0:
        raise ValueError("Nonpositive balance scale")

    errors = {}
    def check(name, defect, scale):
        value = abs(defect) / scale
        errors[name] = float(np.max(value))
        if not np.isfinite(errors[name]) or errors[name] > TOL:
            raise AssertionError(f"{path.stem} {name} row {np.argmax(value)} "
                                 f"has scaled defect {errors[name]:.6g} above {TOL}")

    # dQ and dU use the charge-state source rows. Cold capture is
    # evaluated with f_hot=f_re=0 at the same n_e, n_c and T_c.
    check("origin_flow", f0 - 4*np.pi*G*a.n*a.fraction*a.origin_f, number)
    check("face_work", a.drag - drag, drag)
    check("charge_source", a.charge - a.ionization + a.capture, a.ionization + a.capture)
    check("ionization_energy", a.dU - a.binding_up + a.binding_down, atomic)
    check("ion_heat", a.dW_ions - a.recoil, work)
    check("resolved_number", kinetic + f0 + a.capture - a.cold_capture, number)
    check("implied_bath_number", a.dn_cold - f0 - a.ionization + a.cold_capture, number)
    check("combined_number", kinetic + a.dn_cold - a.charge, number)
    check("lower_moment", a.dn_lower - a.dn_hot, number)
    check("receiver", a.dn_upper - a.dn_re, np.maximum(abs(a.dn_upper), 1.))
    check("bath_only_energy", a.cold_row_only + a.cold_atomic + a.bath_recoil,
          abs(a.cold_atomic) + abs(a.bath_recoil))
    check("combined_energy", a.dW_hot + a.dW_cold + a.dW_ions + a.dU + a.photons, work)
    # Two equal electron populations in shape, first with colder ions
    # and then with hotter ions. Excite the matched recoil in both directions.
    if not (a.bath_recoil[-4] > 0 > a.bath_recoil[-3]):
        raise AssertionError("Bath recoil did not reverse with ion temperature")
    check("unequal_temperature_recoil", a.dW_ions[-4:-2] - a.recoil[-4:-2],
          abs(a.recoil[-4:-2]))
    check("recoil_partition", a.bath_recoil[-4:-2] - .15*a.recoil[-4:-2],
          abs(a.bath_recoil[-4:-2]))
    # Independent secondary energy and drag on a monoenergetic packet in
    # the first upper cell. The lower face of that cell is p = 1.2.
    energy = a.packet_energy[-1]
    secondary = packet_secondary(energy, a.n[-1], a.fraction[-1])
    check("secondary_energy", a.dW_cold[-1] - a.cold_row_only[-1] - drag[-1] - secondary,
          secondary)
    if not (a.dn_upper[-1] < 0 < a.dn_lower[-1]):
        raise AssertionError("Packet did not cross the kinetic interface")

    equal_shape = a.packet == 0
    equal_shape &= a.Th == a.Tc
    for key in ("ionization", "capture"):
        rate = a[key][equal_shape]
        check("bath_" + key, a["cold_" + key][equal_shape] - a.fraction[equal_shape]*rate,
              np.maximum(rate, 1.))

    # Negative controls reproduce the original kinetic-only test and
    # inject sign or ownership errors. Each must fail the same tolerance.
    negative = {
        "omit_bath_number": abs(kinetic - a.charge) / number,
        "omit_bath_energy": abs(a.dW_hot + a.dW_ions + a.dU + a.photons) / work,
        "omit_origin_flow": abs(a.dn_cold - a.ionization + a.cold_capture) / number,
        "omit_secondary_energy": abs(a.dW_cold[-1] - a.cold_row_only[-1] - a.drag[-1]) / secondary,
        "reverse_bath_recoil": abs(a.cold_row_only + a.cold_atomic - a.bath_recoil)
                                / (abs(a.cold_atomic) + abs(a.bath_recoil)),
    }
    negative = {k: float(np.max(v)) for k, v in negative.items()}
    if not all(np.isfinite(v) and v > TOL for v in negative.values()):
        raise AssertionError(f"An omitted term or reversed sign escaped detection {negative}")

    print(path.stem, len(a), 'states, largest scaled error', max(errors.values()),
          'smallest detected control defect', min(negative.values()), flush=True)


def check(work):
    states = samples()
    np.savetxt(work/'states', states, fmt='%.17g')
    for model in MODELS:
        case = benchmark(model)
        # Keep the original 128-cell source check. Include the released mesh
        # and a separate 192-cell focused control for the bath.
        meshes = [replace(case, grading='focused', mesh=128), case]
        if model.startswith('S'):
            meshes.append(replace(case, grading='focused'))
        for m in meshes:
            print(model, m.grading, m.mesh, flush=True)
            quench.settings(m).save(str(work/'settings.h5'))
            subprocess.run([BUILD/'bk_source', 'settings.h5', 'recoil', 'sweep.csv'],
                           cwd=work, check=True, timeout=120)
            sweep = np.genfromtxt(work/'sweep.csv', delimiter=',', names=True,
                                  dtype=None, encoding='utf8')
            rows = sweep[(sweep['block']=='f_re') & (sweep['eps']==1e-5)]
            if len(rows) != 1 or not np.isfinite(rows['relative_l1'][0]):
                raise AssertionError('Missing finite-difference comparison')
            print('Finite-difference discrepancy at 1e-5', rows['relative_l1'][0], flush=True)
            if model.startswith('S') and m.mesh == 128:
                output = work / (model+'.csv')
                subprocess.run([BUILD/'bk_bath_source', 'settings.h5', 'states', output],
                               cwd=work, check=True, timeout=180)
                evaluate(output, states, quench.faces(m))


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as work:
        check(Path(work))
