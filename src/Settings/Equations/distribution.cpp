#include "DREAM/Equations/Kinetic/KineticLosses.hpp"
/**
 * General initialization of distribution functions.
 */

#include <string>
#include "DREAM/Settings/SimulationGenerator.hpp"
#include "DREAM/EquationSystem.hpp"
#include "DREAM/Equations/Kinetic/BCIsotropicSourcePXi.hpp"
#include "DREAM/Equations/Kinetic/BraamsKarneyTerm.hpp"
#include "DREAM/Equations/Kinetic/CoreCooling.hpp"
#include "DREAM/Equations/Kinetic/CoreCoolingFeedback.hpp"
#include "FVM/Equation/IdentityTerm.hpp"
#include "DREAM/Equations/Kinetic/WarmCore.hpp"
#include "DREAM/Equations/Kinetic/ElectricFieldTerm.hpp"
#include "DREAM/Equations/Kinetic/ElectricFieldDiffusionTerm.hpp"
#include "DREAM/Equations/Kinetic/EnergyDiffusionTerm.hpp"
#include "DREAM/Equations/Kinetic/PitchScatterTerm.hpp"
#include "DREAM/Equations/Kinetic/PrescribedKineticParameter.hpp"
#include "DREAM/Equations/Kinetic/RipplePitchScattering.hpp"
#include "DREAM/Equations/Kinetic/SlowingDownTerm.hpp"
#include "DREAM/Equations/Kinetic/SynchrotronTerm.hpp"
#include "DREAM/Equations/Kinetic/TimeVaryingBTerm.hpp"
#include "DREAM/IO.hpp"
#include "DREAM/Settings/SimulationGenerator.hpp"
#include "FVM/Equation/BoundaryConditions/PXiExternalKineticKinetic.hpp"
#include "FVM/Equation/BoundaryConditions/PXiExternalLoss.hpp"
#include "FVM/Equation/BoundaryConditions/PXiInternalTrapping.hpp"
#include "FVM/Equation/BoundaryConditions/PInternalBoundaryCondition.hpp"
#include "FVM/Equation/BoundaryConditions/XiInternalBoundaryCondition.hpp"
#include "FVM/Equation/Operator.hpp"
#include "FVM/Equation/TransientTerm.hpp"
#include "FVM/Interpolator1D.hpp"
#include "FVM/Interpolator3D.hpp"


using namespace DREAM;
using namespace std;


/**
 * Define options which are present for any distribution function.
 *
 * s:   Settings object to define settings in.
 * mod: Name of module to define settings for.
 */
void SimulationGenerator::DefineOptions_f_general(Settings *s, const string& mod) {
    // External boundary condition
    s->DefineSetting(mod + "/boundarycondition", "Type of boundary condition to use at pMax.", (int_t)FVM::BC::PXiExternalLoss::BC_PHI_CONST);

    // Flux limiter settings
    s->DefineSetting(mod + "/adv_interp/r", "Type of interpolation method to use in r-component of advection term of kinetic equation.", (int_t)FVM::AdvectionInterpolationCoefficient::AD_INTERP_CENTRED);
    s->DefineSetting(mod + "/adv_interp/r_jac", "Type of interpolation method to use in the jacobian of the r-component of advection term of kinetic equation.", (int_t)OptionConstants::AD_INTERP_JACOBIAN_LINEAR);
    s->DefineSetting(mod + "/adv_interp/p1", "Type of interpolation method to use in p1-component of advection term of kinetic equation.", (int_t)FVM::AdvectionInterpolationCoefficient::AD_INTERP_CENTRED);
    s->DefineSetting(mod + "/adv_interp/p1_jac", "Type of interpolation method to use in the jacobian of the p1-component of advection term of kinetic equation.", (int_t)OptionConstants::AD_INTERP_JACOBIAN_LINEAR);
    s->DefineSetting(mod + "/adv_interp/p2", "Type of interpolation method to use in p2-component of advection term of kinetic equation.", (int_t)FVM::AdvectionInterpolationCoefficient::AD_INTERP_CENTRED);
    s->DefineSetting(mod + "/adv_interp/p2_jac", "Type of interpolation method to use in the jacobian of the p2-component of advection term of kinetic equation.", (int_t)OptionConstants::AD_INTERP_JACOBIAN_LINEAR);
    s->DefineSetting(mod + "/adv_interp/fluxlimiterdamping", "Underrelaxation parameter that may be needed to achieve convergence with flux limiter methods", (real_t) 1.0);

    s->DefineSetting(mod + "/ripplemode", "Enables/disables pitch scattering due to the magnetic ripple", (int_t)OptionConstants::EQTERM_RIPPLE_MODE_NEGLECT);
    s->DefineSetting(mod + "/synchrotronmode", "Enables/disables synchrotron losses on the distribution function", (int_t)OptionConstants::EQTERM_SYNCHROTRON_MODE_NEGLECT);
	s->DefineSetting(mod + "/timevaryingbmode", "Enables/disabled the adiabatic compression force caused by a time varying magnetic field strength", (int_t)OptionConstants::EQTERM_TIMEVARYINGB_MODE_NEGLECT);

    s->DefineSetting(mod + "/mode", "Which model to use for distribution (analytical function or numerical resolved on kinetic grid)", (int_t) OptionConstants::UQTY_DISTRIBUTION_MODE_NUMERICAL);

    // Initial distribution
    DefineDataR(mod, s, "n0");
    DefineDataR(mod, s, "T0");
    DefineDataR2P(mod, s, "init");

    // Kinetic transport model
    DefineOptions_Transport(mod, s, true);

	// Prescribed distribution
	DefineDataTR2P(mod, s, "f_prescribed");

    // Approximate jacobian settings
    s->DefineSetting(mod + "/fullIonJacobian", "Enables/disables the ion jacobian.", (bool) true);
}

/**
 * Construct the equation for a general distribution function.
 *
 * s:                 Object to load settings from.
 * mod:               Name of module to load settings from.
 * eqsys:             Equation system of the simulation.
 * id_f:              ID in the eqsys of the distribution function to construct equation for.
 * grid:              Grid on which the distribution function lives.
 * gridtype:          Momentum coordinates used for the grid.
 * cqty:              Collision quantity handler to use for the kinetic equation.
 * addExternalBC:     If true, includes a regular external boundary condition on f.
 * addInternalBC:     If true, includes a regular internal boundary condition on f.
 * transport:         Alternative operator to use for adding radial transport to.
 * advective_bc:      Pointer to an object in which to store the advective transport boundary condition (if enabled).
 * diffusive_bc:      Pointer to an object in which to store the diffusive transport boundary condition (if enabled).
 * ripple_Dxx:        Pointer to an object in which to store the ripple pitch scattering term (if enabled).
 * rescaleMaxwellian: If true, rescales the initial distribution function so that it is consistent with the initial density.
 */
FVM::Operator *SimulationGenerator::ConstructEquation_f_general(
    Settings *s, const string& mod, EquationSystem *eqsys,
    len_t id_f, FVM::Grid *grid, enum OptionConstants::momentumgrid_type gridtype,
    CollisionQuantityHandler *cqty, bool addExternalBC, bool addInternalBC,
    FVM::Operator **transport,
    TransportAdvectiveBC **advective_bc, TransportDiffusiveBC **diffusive_bc,
    RipplePitchScattering **ripple_Dxx, SynchrotronTerm **synchrotron,
	TimeVaryingBTerm **timevaryingb, bool rescaleMaxwellian
) {
    FVM::Operator *eqn = new FVM::Operator(grid);

    // Add transient term
    eqn->AddTerm(new FVM::TransientTerm(grid, id_f));

    bool withFullIonJacobian = (bool) s->GetBool(mod + "/fullIonJacobian");

    string desc;
    bool isReducedEquation = 
        (gridtype == OptionConstants::MOMENTUMGRID_TYPE_PXI &&
        grid->GetMomentumGrid(0)->GetNp2() == 1);
    const auto model=s->GetInteger("collisions/kinetic_ee");
    const bool bk=model==OptionConstants::KINETIC_EE_BK || model==OptionConstants::KINETIC_EE_BK_LINEARIZED;
    const bool hotSelf=model==OptionConstants::KINETIC_EE_BK_HOT_SELF;
    if (hotSelf && s->GetInteger("collisions/collfreq_mode")!=OptionConstants::COLLQTY_COLLISION_FREQUENCY_MODE_SUPERTHERMAL)
        throw SettingsException("The additive hot-self operator requires a separate suprathermal population.");
    if (!bk && !hotSelf && model!=OptionConstants::KINETIC_EE_STOCK)
        throw SettingsException("Unknown kinetic electron collision model.");
    if (bk || hotSelf) {
        if (gridtype!=OptionConstants::MOMENTUMGRID_TYPE_PXI ||
            !eqsys->HasHotTailGrid() || (eqsys->HasRunawayGrid() &&
             eqsys->GetRunawayGridType()!=OptionConstants::MOMENTUMGRID_TYPE_PXI))
            throw SettingsException("BK requires a resolved hot p,xi grid at every radius.");
        if (s->GetInteger("solver/type")!=OptionConstants::SOLVER_TYPE_NONLINEAR)
            throw SettingsException("BK requires nonlinear iteration.");
        const auto modes=s->GetInteger("collisions/bk_modes");
        const auto logLambda=s->GetReal("collisions/bk_log");
        if (modes<1 || modes>(int_t)eqsys->GetHotTailGrid()->GetNp2(0) || !std::isfinite(logLambda) || logLambda<=0)
            throw SettingsException("Invalid BK mode count or Coulomb logarithm.");
        if (!eqsys->bkAssembly) eqsys->bkAssembly=std::make_shared<BKAssembly>(eqsys,s);
        eqn->AddTerm(new BraamsKarneyTerm(grid,eqsys->bkAssembly,grid==eqsys->GetHotTailGrid()?0:1));
    }
    const double cooling=s->GetReal("collisions/cooling_rate");
    len_t nt=0,nq=0;
    const auto *times=s->GetRealArray("collisions/cooling_times",1,&nt);
    const auto *rates=s->GetRealArray("collisions/cooling_rates",1,&nq);
    const double gain=s->GetReal("collisions/cooling_gain");
    const auto profile=s->GetInteger("collisions/cooling_profile");
    if (profile && (profile<1 || profile>2 || !(gain || nq) ||
        (model!=OptionConstants::KINETIC_EE_BK && model!=OptionConstants::KINETIC_EE_STOCK) ||
        s->GetInteger("collisions/collfreq_mode")!=OptionConstants::COLLQTY_COLLISION_FREQUENCY_MODE_FULL ||
        s->GetReal("collisions/p_core") || !eqsys->HasHotTailGrid() || !eqsys->HasRunawayGrid() ||
        s->GetInteger("solver/type")!=OptionConstants::SOLVER_TYPE_NONLINEAR ||
        s->GetInteger("radialgrid/type")!=OptionConstants::RADIALGRID_TYPE_CYLINDRICAL ||
        grid->GetNr()!=1 || s->GetInteger("eqsys/T_cold/type")!=OptionConstants::UQTY_T_COLD_EQN_PRESCRIBED))
        throw SettingsException("Cooling controls require two FULL kinetic grids, a single cylinder, prescribed temperature and feedback or scheduled drag.");
    if ((cooling>0 || nt || nq || gain) && grid==eqsys->GetHotTailGrid()) {
        double pc=s->GetReal("collisions/cooling_cutoff"),duration=s->GetReal("collisions/cooling_duration");
        if (gridtype!=OptionConstants::MOMENTUMGRID_TYPE_PXI || pc<=0 ||
            (!gain && !nq && duration<=0))
            throw SettingsException("The kinetic cooling pulse requires a positive duration and a cutoff inside the hot p,xi grid.");
        for (len_t ir=0;ir<grid->GetNr();ir++)
            if (pc>grid->GetMomentumGrid(ir)->GetP1_f(grid->GetNp1(ir)))
                throw SettingsException("Cooling cutoff exceeds the hot momentum domain at radius %zu.",ir);
        if (profile==2) {
            auto *g=grid->GetMomentumGrid(0);
            if (g->GetNp2()<2 || !std::binary_search(g->GetP1_f(),g->GetP1_f()+g->GetNp1()+1,pc))
                throw SettingsException("Balanced cooling requires resolved pitch and cutoff on a momentum face.");
        }
        if (gain) {
            if (nt || nq || cooling!=0 || duration!=0 || eqsys->losses || !(pc>.2))
                throw SettingsException("Feedback requires cutoff >0.2 and no other cooling.");
            auto *fg=eqsys->GetFluidGrid();
            len_t id=eqsys->GetUnknownID("cooling_nu");
            auto *drag=new CoreCooling(grid,0,pc,0);
            drag->SetProfile(profile);
            drag->UseFeedback(eqsys->GetUnknownHandler(),id);
            eqn->AddTerm(drag);
            auto *moment=new FVM::Operator(fg);
            eqsys->coolingFeedback=new CoreCoolingFeedback(fg,grid,id_f,
                eqsys->GetUnknownID(OptionConstants::UQTY_T_COLD),
                eqsys->GetUnknownID(OptionConstants::UQTY_N_TOT),gain);
            moment->AddTerm(eqsys->coolingFeedback);
            eqsys->SetOperator(id,id_f,moment,"Positive core energy excess times feedback gain");
            auto *diag=new FVM::Operator(fg);
            diag->AddTerm(new FVM::IdentityTerm(fg,-1.));
            eqsys->SetOperator(id,id,diag);
            eqsys->SetInitialValue(id,nullptr);
        } else if (nt || nq) {
            if (!nq || nt!=nq+1 || cooling!=0 || duration!=0 || eqsys->losses ||
                !(times[0]>=0) || !isfinite(pc))
                throw SettingsException("Invalid cooling schedule or conflicting scalar pulse or kinetic losses.");
            for (len_t i=0;i<nq;i++)
                if (!(times[i+1]>times[i]) || !isfinite(times[i+1]) ||
                    !isfinite(rates[i]) || rates[i]<0)
                    throw SettingsException("Invalid cooling interval %zu.",i);
            eqsys->scheduledCooling=new CoreCooling(grid,pc,times,rates,nq);
            eqsys->scheduledCooling->SetProfile(profile);
            eqn->AddTerm(eqsys->scheduledCooling);
        } else eqn->AddTerm(new CoreCooling(grid,cooling,pc,duration));
    }
    // Determine whether electric field acceleration should be
    // modelled with an advection or a diffusion term
    //
    // XXX Here we assume that all momentum grids have
    // the same grid points
    if (isReducedEquation) {        
        desc = "Reduced kinetic equation";

        eqn->AddTerm(new ElectricFieldDiffusionTerm(
            grid, cqty, eqsys->GetUnknownHandler(), withFullIonJacobian
        ));

    } else {
        desc = "3D kinetic equation";

        // Electric field term
        eqn->AddTerm(new ElectricFieldTerm(
            grid, eqsys->GetUnknownHandler(), gridtype
        ));

        // Pitch scattering term
        if (!bk) eqn->AddTerm(new PitchScatterTerm(
            grid, cqty, gridtype,
            eqsys->GetUnknownHandler(),
            withFullIonJacobian
        ));
        
        // Add ripple effects?
        if ((*ripple_Dxx = ConstructEquation_f_ripple(s, mod, grid, gridtype)) != nullptr)
            eqn->AddTerm(*ripple_Dxx);

		// Add pitch angle advection due to time-varying B?
		if ((*timevaryingb = ConstructEquation_f_timevaryingb(s, mod, grid)) != nullptr)
			eqn->AddTerm(*timevaryingb);

        // Add trapping boundary condition which mirrors the solution in the trapping region.
        // Only affects the dynamics in inhomogeneous magnetic fields.
        if(grid->HasTrapped())
            eqn->AddBoundaryCondition(new FVM::BC::PXiInternalTrapping(grid, eqn));
    }

    // ALWAYS PRESENT
    // Slowing down term
    if (eqsys->losses) eqn->AddTerm(new KineticLossTerm(grid,*eqsys->losses,id_f));
    else if (!bk) eqn->AddTerm(new SlowingDownTerm(
        grid, cqty, gridtype, 
        eqsys->GetUnknownHandler(),
        withFullIonJacobian
    ));

    // Energy diffusion
    if (!bk && !eqsys->losses) eqn->AddTerm(new EnergyDiffusionTerm(
        grid, cqty, gridtype,
        eqsys->GetUnknownHandler(),
        withFullIonJacobian
    ));

    // Synchrotron losses
    enum OptionConstants::eqterm_synchrotron_mode synchmode =
        (enum OptionConstants::eqterm_synchrotron_mode)s->GetInteger(mod + "/synchrotronmode");
    if (synchmode == OptionConstants::EQTERM_SYNCHROTRON_MODE_INCLUDE) {
		*synchrotron = new SynchrotronTerm(grid, gridtype);
        eqn->AddTerm(*synchrotron);
	}

    // Add transport term
    bool hasTransport = ConstructTransportTerm(
        eqn, mod, grid,
        gridtype, eqsys,
        s, true, false, advective_bc, diffusive_bc
    );

    // If a separate 'transport' operator is desired, repeat
    // for that operator...
    if (hasTransport && transport != nullptr) {
        *transport = new FVM::Operator(grid);
        ConstructTransportTerm(
            *transport, mod, grid,
            gridtype, eqsys,
            s, true, false
        );
        // The density moment needs the same radial flux as the kinetic
        // equation where an orbit is passing on one surface and trapped on
        // the next. The mirrored negative-pitch constraint rows have zero
        // phase-space volume.
        if (!isReducedEquation && grid->HasTrapped())
            (*transport)->AddBoundaryCondition(new FVM::BC::PXiInternalTrapping(grid, *transport));
    }

    // EXTERNAL BOUNDARY CONDITIONS
    // Lose particles to n_re?
	if (addExternalBC) {
		enum FVM::BC::PXiExternalLoss::bc_type bc =
			(enum FVM::BC::PXiExternalLoss::bc_type)s->GetInteger(mod + "/boundarycondition");

		eqn->AddBoundaryCondition(new FVM::BC::PXiExternalLoss(
			grid, eqn, id_f, nullptr,
			FVM::BC::PXiExternalLoss::BOUNDARY_KINETIC, bc
		));
	}

    // Set interpolation scheme for advection term
    enum FVM::AdvectionInterpolationCoefficient::adv_interpolation adv_interp_r =
			(enum FVM::AdvectionInterpolationCoefficient::adv_interpolation)s->GetInteger(mod + "/adv_interp/r");
    OptionConstants::adv_jacobian_mode adv_jac_mode_r = 
            (OptionConstants::adv_jacobian_mode)s->GetInteger(mod + "/adv_interp/r_jac");
    enum FVM::AdvectionInterpolationCoefficient::adv_interpolation adv_interp_p1 =
			(enum FVM::AdvectionInterpolationCoefficient::adv_interpolation)s->GetInteger(mod + "/adv_interp/p1");
    OptionConstants::adv_jacobian_mode adv_jac_mode_p1 = 
            (OptionConstants::adv_jacobian_mode)s->GetInteger(mod + "/adv_interp/p1_jac");
    enum FVM::AdvectionInterpolationCoefficient::adv_interpolation adv_interp_p2 =
			(enum FVM::AdvectionInterpolationCoefficient::adv_interpolation)s->GetInteger(mod + "/adv_interp/p2");
    OptionConstants::adv_jacobian_mode adv_jac_mode_p2 = 
            (OptionConstants::adv_jacobian_mode)s->GetInteger(mod + "/adv_interp/p2_jac");
    real_t fluxLimiterDamping = (real_t)s->GetReal(mod + "/adv_interp/fluxlimiterdamping");
    eqn->SetAdvectionInterpolationMethod(
        adv_interp_r,  adv_jac_mode_r,  FVM::FLUXGRIDTYPE_RADIAL, 
        id_f, fluxLimiterDamping
    );
    if (hasTransport && transport != nullptr)
        (*transport)->SetAdvectionInterpolationMethod(
            adv_interp_r, adv_jac_mode_r, FVM::FLUXGRIDTYPE_RADIAL,
            id_f, fluxLimiterDamping
        );
    eqn->SetAdvectionInterpolationMethod(
        adv_interp_p1, adv_jac_mode_p1, FVM::FLUXGRIDTYPE_P1, 
        id_f, fluxLimiterDamping
    );
    eqn->SetAdvectionInterpolationMethod(
        adv_interp_p2, adv_jac_mode_p2, FVM::FLUXGRIDTYPE_P2, 
        id_f, fluxLimiterDamping
    );

    // Set lower boundary condition to 'mirrored' so that interpolation coefficients can set
    // boundary condition at p=0
    if (addInternalBC)
        eqn->SetAdvectionBoundaryConditions(FVM::FLUXGRIDTYPE_P1, FVM::AdvectionInterpolationCoefficient::AD_BC_MIRRORED, FVM::AdvectionInterpolationCoefficient::AD_BC_DIRICHLET);

    eqsys->SetOperator(id_f, id_f, eqn, desc);


    // Set initial value of distribution
    //   First, we check whether the distribution has been specified numerically.
    //   If it hasn't, we prescribe a Maxwellian with the correct temperature.
    len_t nx[3];
    if (s->GetRealArray(mod + "/init/x", 3, nx, false) != nullptr) {
        FVM::Interpolator3D *interp = LoadDataR2P(mod, s, "init");
        enum FVM::Interpolator3D::momentumgrid_type momtype = GetInterp3DMomentumGridType(gridtype);
        const real_t *init = interp->Eval(grid, momtype);

        eqsys->SetInitialValue(id_f, init);

        delete [] init;
        delete interp;
    } else {
        real_t *n0 = LoadDataR(mod, grid->GetRadialGrid(), s, "n0");
        real_t *T0 = LoadDataR(mod, grid->GetRadialGrid(), s, "T0");

        ConstructEquation_f_maxwellian(id_f, eqsys, grid, n0, T0, rescaleMaxwellian);

		// Solving the steady-state FP equation in this way
		// does not appear to work...
		/*eqsys->initializer->AddRule(
			OptionConstants::UQTY_F_HOT,	// TODO: Could also be F_RE...
			EqsysInitializer::INITRULE_STEADY_STATE_SOLVE,
			nullptr,
			id_E_field
		);*/

		if (HasInitialJtot(eqsys, s) && !isReducedEquation)
			throw SettingsException(
				"distribution: Cannot prescribe an initial plasma current when running in kinetic mode."
			);

        delete [] T0;
        delete [] n0;
    }

    if (grid==eqsys->GetHotTailGrid() && s->GetReal("collisions/p_core")>0) {
        if (gridtype!=OptionConstants::MOMENTUMGRID_TYPE_PXI || grid->GetNp2(0)<3 ||
            s->GetInteger("solver/type")!=OptionConstants::SOLVER_TYPE_NONLINEAR)
            throw SettingsException("The three-moment warm core requires a pitch-resolved p,xi grid and nonlinear iteration.");
        eqsys->warmCore=std::make_shared<WarmCore>(grid,s->GetReal("collisions/p_core"));
    }
    return eqn;
}

/**
 * Construct and add the magnetic ripple pitch scattering
 * term (if enabled).
 */
RipplePitchScattering *SimulationGenerator::ConstructEquation_f_ripple(
    Settings *s, const std::string& mod, FVM::Grid *grid,
    enum OptionConstants::momentumgrid_type mgtype
) {
    enum OptionConstants::eqterm_ripple_mode rmode =
        (enum OptionConstants::eqterm_ripple_mode)s->GetInteger(mod + "/ripplemode");

    if (rmode == OptionConstants::EQTERM_RIPPLE_MODE_NEGLECT)
        return nullptr;

    len_t ncoils = s->GetInteger("radialgrid/ripple/ncoils");
    real_t deltaCoils = s->GetReal("radialgrid/ripple/deltacoils");

    if (ncoils == 0 && deltaCoils == 0)
        return nullptr;

    // Load in ripple
    len_t nModes_m, nModes_n;
    const int_t *m    = s->GetIntegerArray("radialgrid/ripple/m", 1, &nModes_m);
    const int_t *n    = s->GetIntegerArray("radialgrid/ripple/n", 1, &nModes_n);

    if (m == nullptr || n == nullptr)
        throw SettingsException("%s: Both 'm' and 'n' must be set.", mod.c_str());

    MultiInterpolator1D *dB_B = LoadDataIonRT("radialgrid", grid->GetRadialGrid(), s, nModes_m, "ripple");

    RipplePitchScattering *rps;
    if (ncoils > 0)
        rps = new RipplePitchScattering(
            grid, rmode, mgtype, (len_t)ncoils, nModes_m, m, n, dB_B
        );
    else
        rps = new RipplePitchScattering(
            grid, rmode, mgtype, (real_t)deltaCoils, nModes_m, m, n, dB_B
        );

    return rps;
}

/**
 * Construct an equation term for the time-varying magnetic field.
 */
TimeVaryingBTerm *SimulationGenerator::ConstructEquation_f_timevaryingb(
    Settings *s, const std::string& mod, FVM::Grid *grid
) {
	enum OptionConstants::eqterm_timevaryingb_mode bmode =
		(enum OptionConstants::eqterm_timevaryingb_mode)s->GetInteger(mod + "/timevaryingbmode");
	
	if (bmode == OptionConstants::EQTERM_TIMEVARYINGB_MODE_NEGLECT)
		return nullptr;
	
	FVM::Interpolator1D *dlnB0dt = LoadDataT("radialgrid", s, "dlnB0dt");
	TimeVaryingBTerm *tvbt = new TimeVaryingBTerm(grid, dlnB0dt);

	return tvbt;
}

/**
 * Construct an equation for f where it is prescribed in time.
 */
void SimulationGenerator::ConstructEquation_f_prescribed(
	const len_t id_f, EquationSystem *eqsys, FVM::Grid *grid,
	Settings *s, const std::string& mod
) {
	FVM::Operator *op = new FVM::Operator(grid);

	struct dream_4d_data *data = LoadDataTR2P(
		mod, s, "f_prescribed"
	);

	op->AddTerm(new PrescribedKineticParameter(grid, data));
    eqsys->SetOperator(id_f, id_f, op, "Prescribed");
}

/**
 * Initializes the electron distribution function as a
 * Maxwellian with the specified temperature and density
 * profiles.
 *
 * n0: Initial density profile of electrons.
 * T0: Initial temperature profile of electrons.
 */
void SimulationGenerator::ConstructEquation_f_maxwellian(
    len_t id_f, EquationSystem *eqsys, FVM::Grid *grid,
    const real_t *n0, const real_t *T0, bool rescaleMaxwellian
) {
    const len_t nr = grid->GetNr();
    real_t *init = new real_t[grid->GetNCells()];

    // Construct Maxwellian
    len_t offset = 0;
    for (len_t ir = 0; ir < nr; ir++) {
        const len_t np1 = grid->GetMomentumGrid(ir)->GetNp1();
        const len_t np2 = grid->GetMomentumGrid(ir)->GetNp2();
        const real_t *pvec = grid->GetMomentumGrid(ir)->GetP();

        // Define distribution offset vector
        real_t *f = init + offset;
        for (len_t j = 0; j < np2; j++) 
            for (len_t i = 0; i < np1; i++) {
                const real_t p = pvec[j*np1+i];
                f[j*np1 + i] = Constants::RelativisticMaxwellian(p, n0[ir], T0[ir]);
            }

        // f(p=0) = 0, this indicates that the momentum grid resolution
        // is way too low.
        if (f[0] == 0)
            DREAM::IO::PrintWarning(
                DREAM::IO::WARNING_P_UNDERRESOLVED,
                "The momentum grid resolution is so low that the initial "
                "Maxwellian cannot be accurately represented on the grid. "
                "The number of p grid points should be increased (or perhaps "
                "pMax could be decreased?)."
            );
    
        // Rescale initial distribution so that it integrates numerically exactly to n0
        if(rescaleMaxwellian){
            real_t normalizationFactor = n0[ir]/grid->IntegralMomentumAtRadius(ir,f);
            for (len_t i = 0; i < np1*np2; i++)
                f[i] *=  normalizationFactor;
        }
        offset += np1*np2;
    }
    eqsys->SetInitialValue(id_f, init);

    delete [] init;
}

