"""One-cell inductive benchmark, SI except temperatures in eV and p in m_e c."""
from pathlib import Path
import os
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ['DREAMPATH'] = str(ROOT)
sys.path.insert(0, str(ROOT/'py'))
from DREAM import DREAMSettings
import DREAM.Settings.Equations.HotElectronDistribution as H
import DREAM.Settings.Equations.DistributionFunction as F
import DREAM.Settings.Equations.IonSpecies as I
import DREAM.Settings.Equations.ElectricField as E
import DREAM.Settings.Equations.OhmicCurrent as J
import DREAM.Settings.Equations.RunawayElectrons as R
import DREAM.Settings.CollisionHandler as C
import DREAM.Settings.Solver as S

N, T0, TF, A, J0 = 2e19, 1e4, 10., .1, 1e6
ELECTRON_CHARGE, C_LIGHT, MASS = 1.60217662e-19, 299792458., 9.10938356e-31
REST, EPS = 510998.95, 8.85418782e-12
TAU = 100e-6
CLOCK = np.linspace(0., 14e-6, 8)
GAIN = 1e7


def log_lambda(T):
    return 14.9 - .5*np.log(N/1e20) + np.log(T/1000)


def initial_field():
    # Braams Z=1 column near the initial thermal energy.
    T = T0*ELECTRON_CHARGE
    s = np.interp(T/(MASS*C_LIGHT**2), [0, .01, .02], [7.4290, 7.2736, 7.1277])
    sigma = 4*np.pi*EPS**2*T**1.5*s/(np.sqrt(MASS)*ELECTRON_CHARGE**2*log_lambda(T0))
    return J0/sigma


def grids(ds):
    edges = [0, .04, .2, .4, .6, .8, 1., 1.2, 2.4, 3.6]
    counts = [13, 13, 10, 6, 6, 6, 6, 11, 9]
    pf = np.r_[0., np.concatenate([np.linspace(a, b, n+1)[1:]
                                    for a, b, n in zip(edges, edges[1:], counts)])]
    xf = np.linspace(-1, 1, 9)
    p = (pf[1:]+pf[:-1])/2
    xi = (xf[1:]+xf[:-1])/2
    beta = xi[:, None]*p/np.hypot(1, p)
    volume = 2*np.pi*np.diff(xf)[:, None]*np.diff(pf)*p**2
    f0 = np.exp(-REST*p**2/((1+np.hypot(1, p))*T0))
    f0 *= N/np.sum(volume*f0)
    # The odd part changes current while preserving every shell inventory.
    alpha = J0/(ELECTRON_CHARGE*C_LIGHT*np.sum(volume*f0*beta**2))
    f = f0*(1+alpha*beta)
    split = np.searchsorted(pf, 1.2)
    for grid, dist, a, b in [(ds.hottailgrid, ds.eqsys.f_hot, 0, split),
                             (ds.runawaygrid, ds.eqsys.f_re, split, len(p))]:
        grid.setCustomGrid(p_f=pf[a:b+1], xi_f=xf)
        dist.setInitialValue(f[None, :, a:b], r=[0.], p=p[a:b], xi=xi)
        dist.setBoundaryCondition(F.BC_F_0)
        dist.setAdvectionInterpolationMethod(ad_int=F.AD_INTERP_TCDF)


def inductive(family='bk', clock=CLOCK, feedback=True, isothermal=False):
    """Build the short 100 µs cooling-time example or its controls."""
    if family not in ('fluid', 'tp', 'bk'):
        raise ValueError(family)
    ds = DREAMSettings()
    coll, eq = ds.collisions, ds.eqsys
    ds.radialgrid.setB0(2.)
    ds.radialgrid.setMinorRadius(A)
    ds.radialgrid.setWallRadius(A)
    ds.radialgrid.setNr(1)
    eq.n_i.addIon(name='D', Z=1, iontype=I.IONS_PRESCRIBED_FULLY_IONIZED, n=N)
    eq.n_re.setAvalanche(R.AVALANCHE_MODE_NEGLECT)
    eq.n_re.setDreicer(R.DREICER_RATE_DISABLED)
    eq.j_ohm.setCorrectedConductivity(False)
    eq.j_ohm.setConductivityMode(J.CONDUCTIVITY_MODE_BRAAMS)
    T = np.full_like(clock, T0) if isothermal else np.maximum(TF, T0*np.exp(-clock/TAU))
    eq.T_cold.setPrescribedData(T[:, None], times=clock)
    eq.E_field.setType(E.TYPE_SELFCONSISTENT)
    eq.E_field.setInitialProfile(efield=initial_field())
    eq.E_field.setBoundaryCondition(bctype=E.BC_TYPE_PRESCRIBED, V_loop_wall_R0=0.)
    coll.lnlambda = C.LNLAMBDA_THERMAL
    coll.collfreq_type = C.COLLFREQ_TYPE_COMPLETELY_SCREENED
    ds.solver.setType(S.NONLINEAR)
    ds.solver.setLinearSolver(S.LINEAR_SOLVER_MKL)
    ds.solver.setMaxIterations(160)
    ds.solver.tolerance.set(reltol=1e-8)
    for name in ('j_hot', 'j_re', 'j_tot', 'j_ohm', 'I_p'):
        ds.solver.tolerance.set(name, abstol=1e-5)
    for name in ('E_field', 'psi_p', 'psi_edge', 'psi_wall', 'V_loop_w'):
        ds.solver.tolerance.set(name, abstol=1e-12)
    ds.solver.tolerance.set('n_re', abstol=1.)
    ds.hottailgrid.setEnabled(family!='fluid')
    ds.runawaygrid.setEnabled(family!='fluid')
    ds.other.include('fluid/conductivity', 'fluid/Ecfree', 'fluid/lnLambdaT')
    if family == 'fluid':
        eq.f_hot.setInitialProfiles(n0=N, T0=T0, rn0=[0.], rT0=[0.])
        eq.n_re.setHottail(R.HOTTAIL_MODE_ANALYTIC_ALT_PC)
        ds.other.include('fluid/gammaHottail', 'fluid/pCritHottail')
    else:
        grids(ds)
        eq.n_cold.setPrescribedData(N)
        eq.f_hot.setHotRegionThreshold(0., H.HOT_REGION_P_MODE_MC)
        eq.f_hot.setParticleSource(H.PARTICLE_SOURCE_ZERO)
        coll.collfreq_mode = C.COLLFREQ_MODE_FULL
        if family == 'bk':
            coll.kinetic_ee = C.KINETIC_EE_BK
            coll.bk_modes = 4
            coll.bk_fitted_flux = coll.bk_ions = coll.bk_thermal_log = True
            ds.solver.kinetic_krylov = 8
            ds.solver.kinetic_residual_tol = 1e-8
        coll.cooling_cutoff = .8
        if feedback:
            coll.setCoolingFeedback(GAIN)
            ds.solver.tolerance.set('cooling_nu', abstol=1e-6)
        ds.other.include('fluid/gammaFhot')
    ds.timestep.setTmax(clock[-1])
    ds.timestep.setNt(len(clock)-1)
    ds.output.setFilename('output.h5')
    return ds
