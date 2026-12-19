/**
 * Set up a collision quantity handler.
 */

#include <string>
#include "DREAM/Equations/CollisionQuantityHandler.hpp"
#include "DREAM/Settings/SimulationGenerator.hpp"


using namespace DREAM;
using namespace std;


#define MODNAME "collisions"

/**
 * Define options applying to collision models.
 *
 * name: Name of grid settings group to define options in.
 * s:    Settings object to define options in.
 */
void SimulationGenerator::DefineOptions_CollisionQuantityHandler(
    Settings *s
) {
    s->DefineSetting(MODNAME "/kinetic_losses", "0 legacy, 1 ADAS matched drag, 2 microscopic jumps, 3 microscopic drag, 4 ADAS matched jumps", (int_t)0);
    s->DefineSetting(MODNAME "/loss_thermal_log", "Use thermal log for full BK, scattering and recoil", false);
    s->DefineSetting(MODNAME "/loss_opaque", "Use Lyman-opaque hydrogen targets", false);
    s->DefineSetting(MODNAME "/loss_fitted_recoil", "Use finite ion speed and fitted recoil work", true);
    s->DefineSetting(MODNAME "/loss_bath_recoil", "Apply the common recoil kernel to the distinct thermal bath", false);
    s->DefineSetting(MODNAME "/loss_table", "Kinetic energy kernel table", std::string(""));
    s->DefineSetting(MODNAME "/kinetic_ee", "Kinetic free-electron collision operator", (int_t)OptionConstants::KINETIC_EE_STOCK);
    s->DefineSetting(MODNAME "/kinetic_log", "Prescribed stock kinetic Coulomb logarithm, zero selects stock formula", (real_t)0);
    s->DefineSetting(MODNAME "/bk_orbits", "Number of poloidal quadrature points for BK", (int_t)16);
    s->DefineSetting(MODNAME "/bk_reference_n", "BK reference density (m^-3)", (real_t)1e+19);
    s->DefineSetting(MODNAME "/bk_fitted_flux", "Use exponentially fitted face fluxes on the closed kinetic BK domain", false);
    s->DefineSetting(MODNAME "/bk_reference_bulk", "Update tangent about the local kinetic bulk temperature and density", false);
    s->DefineSetting(MODNAME "/bk_prescribed_reference", "Prescribed Maxwellian on a cylinder: 0 off, 1 two-term tangent, 2 frozen coefficients", (int_t)0);
    s->DefineSetting(MODNAME "/bk_reference_T", "BK reference temperature (eV)", (real_t)1000.0);
    s->DefineSetting(MODNAME "/p_core", "Warm-core interface (m_e c), zero disables", (real_t)0.0);
    s->DefineSetting(MODNAME "/bk_thermal_log", "Use the common thermal logarithm for BK with prescribed temperature", false);
    s->DefineSetting(MODNAME "/cooling_gain", "Implicit core temperature feedback gain (s^-1), 0 disables", (real_t)0);
    s->DefineSetting(MODNAME "/cooling_profile", "Cooling profile: 0 compact radial, 1 smooth radial, 2 pitch balanced", (int_t)0);
    s->DefineSetting(MODNAME "/cooling_times", "Local time edges of cooling intervals (s)", 0, (real_t*)nullptr);
    s->DefineSetting(MODNAME "/cooling_rates", "Cooling frequencies per interval (s^-1)", 0, (real_t*)nullptr);
    s->DefineSetting(MODNAME "/cooling_rate", "Low momentum cooling rate (s^-1)", (real_t)0.0);
    s->DefineSetting(MODNAME "/cooling_cutoff", "Outer cutoff for cooling drag (m_e c)", (real_t)1.0);
    s->DefineSetting(MODNAME "/cooling_duration", "End time of cooling pulse (s)", (real_t)0.0);
    s->DefineSetting(MODNAME "/bk_modes", "Number of Legendre harmonics", (int_t)6);
    s->DefineSetting(MODNAME "/bk_log", "Prescribed common kinetic Coulomb logarithm", (real_t)15);
    s->DefineSetting(MODNAME "/bk_ions", "Include ion and bound-electron collision terms", true);
    /*s->DefineSetting(mod + "/" MODNAME "/lnlambda", "Model to use when evaluating Coulomb logarithm", (int_t)OptionConstants::COLLQTY_LNLAMBDA_CONSTANT);
    s->DefineSetting(mod + "/" MODNAME "/collfreq_mode", "Mode in which to evaluate collision frequencies", (int_t)OptionConstants::COLLQTY_COLLISION_FREQUENCY_MODE_FULL);
    s->DefineSetting(mod + "/" MODNAME "/collfreq_type", "Model to use when evaluating collision frequencies", (int_t)OptionConstants::COLLQTY_COLLISION_FREQUENCY_TYPE_NON_SCREENED);
    s->DefineSetting(mod + "/" MODNAME "/bremsstrahlung", "Model to use for bremsstrahlung", (int_t)OptionConstants::EQTERM_BREMSSTRAHLUNG_MODE_NEGLECT);*/
    s->DefineSetting(MODNAME "/lnlambda", "Model to use when evaluating Coulomb logarithm", (int_t)OptionConstants::COLLQTY_LNLAMBDA_CONSTANT);
    s->DefineSetting(MODNAME "/collfreq_mode", "Mode in which to evaluate collision frequencies", (int_t)OptionConstants::COLLQTY_COLLISION_FREQUENCY_MODE_FULL);
    s->DefineSetting(MODNAME "/collfreq_type", "Model to use when evaluating collision frequencies", (int_t)OptionConstants::COLLQTY_COLLISION_FREQUENCY_TYPE_NON_SCREENED);
    s->DefineSetting(MODNAME "/bremsstrahlung_mode", "Model to use for bremsstrahlung", (int_t)OptionConstants::EQTERM_BREMSSTRAHLUNG_MODE_NEGLECT);
    s->DefineSetting(MODNAME "/pstar_mode", "Model to use for p_\\star", (int_t)OptionConstants::COLLQTY_PSTAR_MODE_COLLISIONLESS);
    s->DefineSetting(MODNAME "/screened_diffusion_mode", "Model to use for the energy diffusion frequency caused by bound electrons", (int_t)OptionConstants::COLLQTY_SCREENED_DIFFUSION_MODE_MAXWELLIAN);
}

/**
 * Construct a CollisionQuantityHandler object for the specified
 * grid object. Read settings from the named section of the settings.
 *
 * name:     Name of settings section to load options from.
 * grid:     Grid object for which to construct the collision handler.
 * unknowns: List of unknowns in the associated equation system.
 * s:        Settings describing how to construct the collision handler.
 */
CollisionQuantityHandler *SimulationGenerator::ConstructCollisionQuantityHandler(
    enum OptionConstants::momentumgrid_type gridtype, FVM::Grid *grid,
    FVM::UnknownQuantityHandler *unknowns, IonHandler *ionHandler,  Settings *s
) {
    struct CollisionQuantity::collqty_settings *cq =
        new CollisionQuantity::collqty_settings;

    cq->prescribedLog = s->GetReal(MODNAME "/kinetic_log");
    cq->collfreq_type       = (enum OptionConstants::collqty_collfreq_type)           s->GetInteger(MODNAME "/collfreq_type");
    cq->collfreq_mode       = (enum OptionConstants::collqty_collfreq_mode)           s->GetInteger(MODNAME "/collfreq_mode");
    cq->lnL_type            = (enum OptionConstants::collqty_lnLambda_type)           s->GetInteger(MODNAME "/lnlambda");
    cq->bremsstrahlung_mode = (enum OptionConstants::eqterm_bremsstrahlung_mode)      s->GetInteger(MODNAME "/bremsstrahlung_mode");
    cq->pstar_mode          = (enum OptionConstants::collqty_pstar_mode)              s->GetInteger(MODNAME "/pstar_mode");
    cq->screened_diffusion  = (enum OptionConstants::collqty_screened_diffusion_mode) s->GetInteger(MODNAME "/screened_diffusion_mode");

    CollisionQuantityHandler *cqh = new CollisionQuantityHandler(grid, unknowns, ionHandler,gridtype,cq);

    return cqh;
}

