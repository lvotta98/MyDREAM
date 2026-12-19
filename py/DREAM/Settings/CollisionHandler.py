
from math import isfinite
import numpy as np

LOSSES_LEGACY = 0
LOSSES_ADAS_MATCHED = 1
LOSSES_MICROSCOPIC = 2
LOSSES_MICROSCOPIC_DRAG = 3
LOSSES_ADAS_MATCHED_JUMP = 4

KINETIC_EE_STOCK = 1
KINETIC_EE_BK = 2
KINETIC_EE_BK_LINEARIZED = 3
# Add resolved hot-hot collisions to the disjoint suprathermal bath model.
KINETIC_EE_BK_HOT_SELF = 4

COOLING_RADIAL = 0
COOLING_SMOOTH = 1
COOLING_BALANCED = 2

# Collisionality settings
BREMSSTRAHLUNG_MODE_NEGLECT = 1
BREMSSTRAHLUNG_MODE_STOPPING_POWER = 2

COLLFREQ_MODE_SUPERTHERMAL = 1
COLLFREQ_MODE_FULL = 2
COLLFREQ_MODE_ULTRA_RELATIVISTIC = 3

COLLFREQ_TYPE_COMPLETELY_SCREENED = 1
COLLFREQ_TYPE_NON_SCREENED = 2
COLLFREQ_TYPE_PARTIALLY_SCREENED = 3
COLLFREQ_TYPE_WALKOWIAK = 4

LNLAMBDA_CONSTANT = 1
LNLAMBDA_ENERGY_DEPENDENT = 2
LNLAMBDA_THERMAL = 3

PSTAR_MODE_COLLISIONAL = 1
PSTAR_MODE_COLLISIONLESS = 2

SCREENED_DIFFUSION_MODE_ZERO = 1
SCREENED_DIFFUSION_MODE_MAXWELLIAN = 2


class CollisionHandler:
    

    def __init__(self,
            bremsstrahlung_mode=BREMSSTRAHLUNG_MODE_NEGLECT,
            collfreq_mode=COLLFREQ_MODE_FULL, collfreq_type=COLLFREQ_TYPE_PARTIALLY_SCREENED,
            lnlambda=LNLAMBDA_THERMAL, pstar_mode=PSTAR_MODE_COLLISIONLESS, screened_diffusion=SCREENED_DIFFUSION_MODE_MAXWELLIAN):
        """
        Constructor.
        """
        self.bremsstrahlung_mode = bremsstrahlung_mode
        self.collfreq_mode = collfreq_mode
        self.collfreq_type = collfreq_type
        self.kinetic_losses = LOSSES_LEGACY
        self.loss_thermal_log = False
        self.loss_opaque = False
        self.loss_fitted_recoil = True
        self.loss_bath_recoil = False
        self.loss_table = ''
        self.kinetic_ee = KINETIC_EE_STOCK
        self.kinetic_log = 0.
        self.bk_orbits = 16
        self.bk_modes = 6
        self.bk_reference_n = 1e+19
        self.bk_reference_T = 1000.0
        self.bk_fitted_flux = False
        self.bk_reference_bulk = False
        # 0 uses the standard reference, 1 the prescribed tangent, 2 frozen coefficients.
        self.bk_prescribed_reference = 0
        self.p_core = 0.0
        self.cooling_gain = 0.0
        self.cooling_profile = COOLING_RADIAL
        self.cooling_times = np.array([])
        self.cooling_rates = np.array([])
        self.bk_thermal_log = False
        self.cooling_rate = 0.0
        self.cooling_cutoff = 1.0
        self.cooling_duration = 0.0
        self.bk_log = 15.0
        self.bk_ions = True
        self.lnlambda = lnlambda
        self.pstar_mode = pstar_mode
        self.screened_diffusion = screened_diffusion

    
    def setKineticLosses(self, model, table=''):
        """Select H/D/Ne losses on a single cylindrical surface.

        ADAS_MATCHED and ADAS_MATCHED_JUMP have identical rate functions.
        The latter deposits a primary at the post-impact energy instead
        of using the equivalent drag. The secondary spectrum is common.
        """
        self.kinetic_losses = model
        self.loss_table = str(table)

    def setCoolingFeedback(self, gain):
        """Control compact drag using the p < 0.2 energy moment.

        The nonnegative gain is in 1/s. Zero disables feedback. This
        option needs prescribed T_cold, a one-cell kinetic cylinder
        and a nonlinear solver. It cannot be combined with a pulse.
        """
        self.cooling_gain = float(gain)

    def setCoolingSchedule(self, times, rates):
        """Piecewise constant drag. N rates in 1/s between N+1 time edges in s.
        Outside the intervals the drag is zero. Times are local to this run.
        """
        self.cooling_times = np.asarray(times, dtype=float)
        self.cooling_rates = np.asarray(rates, dtype=float)
        self.cooling_rate = self.cooling_duration = 0.

    def setLossThermalLog(self, enabled=True):
        """Use DREAM's thermal Coulomb log for full BK, ion deflection and recoil."""
        self.loss_thermal_log = bool(enabled)

    def setLossOpacity(self, enabled=True):
        """Use Lyman-opaque AMJUEL targets for all hydrogen isotopes."""
        self.loss_opaque = bool(enabled)

    def fromdict(self, data):
        """
        Load settings from dictionary.
        """
        self.loss_table = ''
        self.bk_thermal_log = bool(np.asarray(data.get('bk_thermal_log', False)).item())
        self.cooling_gain = float(np.asarray(data.get('cooling_gain', 0.)).item())
        self.cooling_profile = np.asarray(data.get('cooling_profile', COOLING_RADIAL)).item()
        self.cooling_times = np.asarray(data.get('cooling_times', []), dtype=float)
        self.cooling_rates = np.asarray(data.get('cooling_rates', []), dtype=float)
        if 'loss_table' in data:
            value = np.asarray(data['loss_table']).item()
            self.loss_table = value.decode() if isinstance(value, bytes) else str(value)
        self.kinetic_losses = int(np.asarray(data.get('kinetic_losses', 0)).item())
        for key, default in [('loss_thermal_log', False), ('loss_opaque', False),
                             ('loss_fitted_recoil', True), ('loss_bath_recoil', False)]:
            setattr(self, key, bool(np.asarray(data.get(key, default)).item()))
        for key in ('kinetic_log', 'bk_reference_n', 'bk_reference_T', 'p_core', 'cooling_rate', 'cooling_cutoff', 'cooling_duration'):
            if key in data:
                setattr(self, key, float(np.asarray(data[key]).item()))
        for key, cast in (('kinetic_ee', int), ('bk_modes', int), ('bk_orbits', int), ('bk_prescribed_reference', int), ('bk_log', float), ('bk_ions', bool), ('bk_reference_bulk', bool), ('bk_fitted_flux', bool)):
            if key in data:
                setattr(self, key, cast(np.asarray(data[key]).item()))
        if 'bremsstrahlung_mode' in data:
            self.bremsstrahlung_mode = data['bremsstrahlung_mode']
        if 'collfreq_mode' in data:
            self.collfreq_mode = data['collfreq_mode']
        if 'collfreq_type' in data:
            self.collfreq_type = data['collfreq_type']
        if 'lnlambda' in data:
            self.lnlambda = data['lnlambda']
        if 'pstar_mode' in data:
            self.pstar_mode = data['pstar_mode']
        if 'screened_diffusion_mode' in data:
            self.screened_diffusion = data['screened_diffusion_mode']


    def todict(self, verify=True):
        """
        Returns these settings as a dictionary.
        """
        if verify:
            self.verifySettings()

        return {
            'kinetic_ee': self.kinetic_ee,
            'kinetic_log': self.kinetic_log,
            # The native HDF5 reader cannot load an empty path string.
            **({'kinetic_losses': self.kinetic_losses, 'loss_table': self.loss_table,
                'loss_thermal_log': self.loss_thermal_log, 'loss_opaque': self.loss_opaque,
                'loss_fitted_recoil': self.loss_fitted_recoil}
               if self.kinetic_losses else {}),
            **({'loss_bath_recoil': True} if self.loss_bath_recoil else {}),
            'bk_orbits': self.bk_orbits,
            'bk_modes': self.bk_modes,
            'bk_reference_n': self.bk_reference_n,
            'bk_reference_T': self.bk_reference_T,
            'bk_prescribed_reference': self.bk_prescribed_reference,
            'bk_reference_bulk': self.bk_reference_bulk,
            'bk_fitted_flux': self.bk_fitted_flux,
            'p_core': self.p_core,
            **({'bk_thermal_log': True} if self.bk_thermal_log else {}),
            **({'cooling_times': self.cooling_times, 'cooling_rates': self.cooling_rates}
               if self.cooling_times.size else {}),
            **({'cooling_gain': self.cooling_gain} if self.cooling_gain else {}),
            **({'cooling_profile': self.cooling_profile} if self.cooling_profile else {}),
            'cooling_rate': self.cooling_rate,
            'cooling_cutoff': self.cooling_cutoff,
            'cooling_duration': self.cooling_duration,
            'bk_log': self.bk_log,
            'bk_ions': self.bk_ions,
            'bremsstrahlung_mode': self.bremsstrahlung_mode,
            'collfreq_mode': self.collfreq_mode,
            'collfreq_type': self.collfreq_type,
            'lnlambda': self.lnlambda,
            'pstar_mode': self.pstar_mode,
            'screened_diffusion_mode': self.screened_diffusion
        }

    
    def verifySettings(self):
        """Validate the kinetic collision, core reconstruction and pulse settings."""
        prescribed = (self.kinetic_ee == KINETIC_EE_BK_LINEARIZED
                      and self.bk_prescribed_reference in (1, 2) and not self.p_core)
        if self.bk_thermal_log and ((self.kinetic_ee != KINETIC_EE_BK and not prescribed) or not self.bk_ions
                or self.kinetic_losses or self.kinetic_log or self.lnlambda != LNLAMBDA_THERMAL
                or self.collfreq_mode != COLLFREQ_MODE_FULL):
            raise ValueError('bk_thermal_log requires full BK or a prescribed BK reference with ions, thermal log and no atomic losses or fixed kinetic log')
        t, q = self.cooling_times, self.cooling_rates
        if type(self.cooling_profile) is not int or self.cooling_profile not in (
                COOLING_RADIAL, COOLING_SMOOTH, COOLING_BALANCED):
            raise ValueError('Unknown cooling profile')
        if self.cooling_profile and (not (self.cooling_gain or q.size) or self.p_core or
                self.collfreq_mode != COLLFREQ_MODE_FULL or self.kinetic_ee not in (KINETIC_EE_BK, KINETIC_EE_STOCK)):
            raise ValueError('Cooling controls require full BK or stock with feedback or a schedule')
        if not np.isfinite(self.cooling_gain) or self.cooling_gain < 0 or (
                self.cooling_gain and (t.size or q.size or self.cooling_rate or self.cooling_duration
                                       or self.kinetic_losses or self.cooling_cutoff <= .2)):
            raise ValueError('Core feedback needs a positive gain, cutoff above 0.2 and no scheduled, scalar or atomic losses')
        if t.size or q.size:
            if (t.ndim != 1 or q.ndim != 1 or not q.size or t.size != q.size+1 or t[0]<0
                    or not np.all(np.isfinite(t)) or not np.all(np.isfinite(q))
                    or np.any(np.diff(t)<=0) or np.any(q<0) or self.cooling_rate
                    or self.cooling_duration or self.kinetic_losses):
                raise ValueError('Cooling schedule needs increasing time edges and nonnegative rates without scalar pulse or kinetic losses')
        if self.loss_thermal_log and (not self.kinetic_losses or self.kinetic_ee != KINETIC_EE_BK):
            raise ValueError('The common thermal loss logarithm requires full kinetic BK losses')
        if self.loss_bath_recoil and (not self.kinetic_losses or not self.loss_fitted_recoil
                or self.kinetic_ee not in (KINETIC_EE_STOCK, KINETIC_EE_BK_HOT_SELF)
                or self.collfreq_mode != COLLFREQ_MODE_SUPERTHERMAL):
            raise ValueError('Matched bath recoil requires disjoint SUPERTHERMAL losses and fitted recoil')
        if self.loss_opaque and self.kinetic_losses not in (LOSSES_ADAS_MATCHED, LOSSES_ADAS_MATCHED_JUMP):
            raise ValueError('Lyman opacity requires projected atomic losses')
        if self.kinetic_losses not in (LOSSES_LEGACY, LOSSES_ADAS_MATCHED, LOSSES_MICROSCOPIC,
                                       LOSSES_MICROSCOPIC_DRAG, LOSSES_ADAS_MATCHED_JUMP):
            raise ValueError('Unrecognized kinetic loss model')
        if self.kinetic_losses and (not self.loss_table or self.cooling_rate or self.p_core
                or self.bremsstrahlung_mode != BREMSSTRAHLUNG_MODE_NEGLECT):
            raise ValueError('Kinetic losses require a table and exclusive energy accounting')
        values = (self.kinetic_log, self.p_core, self.cooling_rate, self.cooling_cutoff, self.cooling_duration)
        if not all(isfinite(v) for v in values) or self.kinetic_log < 0:
            raise ValueError("Kinetic log and core/cooling parameters must be finite, with a nonnegative log")
        if self.cooling_rate > 0 and self.cooling_duration <= 0:
            raise ValueError("An active cooling pulse requires a positive duration")
        if self.kinetic_ee not in (KINETIC_EE_STOCK, KINETIC_EE_BK, KINETIC_EE_BK_LINEARIZED, KINETIC_EE_BK_HOT_SELF):
            raise ValueError("Unknown kinetic electron collision model")
        if self.bk_prescribed_reference not in (0, 1, 2) or (self.bk_prescribed_reference and (
                self.kinetic_ee != KINETIC_EE_BK_LINEARIZED or self.bk_reference_bulk or not self.bk_fitted_flux)):
            raise ValueError("A prescribed BK reference requires fitted linearized BK without a following bulk")
        if self.p_core < 0 or self.cooling_rate < 0 or self.cooling_duration < 0 or self.cooling_cutoff <= 0:
            raise ValueError("Invalid core boundary or cooling parameters")
        if self.kinetic_ee == KINETIC_EE_BK_LINEARIZED and not all(
                isfinite(v) and v > 0 for v in (self.bk_reference_n, self.bk_reference_T)):
            raise ValueError("The BK reference density and temperature must be positive")
        if self.kinetic_ee != KINETIC_EE_STOCK:
            if int(self.bk_orbits) != self.bk_orbits or self.bk_orbits < 1:
                raise ValueError("bk_orbits must be a positive integer")
            if int(self.bk_modes) != self.bk_modes or self.bk_modes < 1:
                raise ValueError("bk_modes must be a positive integer")
            if not isfinite(self.bk_log) or self.bk_log <= 0:
                raise ValueError("bk_log must be finite and positive")

