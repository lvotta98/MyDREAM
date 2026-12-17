#ifndef DREAM_KINETIC_LOSSES_HPP
#define DREAM_KINETIC_LOSSES_HPP
#include <array>
#include <memory>
#include <vector>
#include "FVM/Equation/EquationTerm.hpp"

namespace DREAM {
class EquationSystem;
class Settings;
class ADAS;
class IonHandler;

/** One joint electron/ion source on a homogeneous p,xi grid. Rows of a
 * transition are built together, including crossings of the grid junction. */
class KineticLosses {
    using Vec = std::vector<double>;
    using Rates = std::array<double,4>; // line, ionization, capture, photons
    struct Reaction {
        len_t species, index, Z, q;
        double I, threshold;
        std::vector<Rates> data;
        Vec line, ionization, excitation, born;
        std::vector<std::array<double,8>> secondary, probability;
    };
    struct Block {len_t id, off, count;};
    struct Entry {len_t row, col; double value;};
    std::vector<Reaction> reactions;
    std::vector<Block> blocks;
    std::vector<Entry> jac;
    Vec E, p, weights, pitch, density, state, rhs;
    std::vector<len_t> base;
    int mode;
    bool full, recoil, fittedRecoil, bathRecoil, thermalLog, opaque, ready=false, differentiated=false;
    len_t nh, np, nx, nf, ni, wi, nc, tc, nz, ns;
    ADAS *adas;
    IonHandler *ions;
    double lnL;
    void read(const std::string&);
    void evaluate(const Vec&, Vec&, bool, double densityShift=0, len_t unitColumn=0);
    void differentiate();
public:
    enum { LINE, ION, CAPTURE, REC, FF, HOT_COLD, ION_HEAT, INTERFACE,
           MOMENT, THERMAL_ERROR, NPOWER };
    std::array<double,NPOWER> power{};
    Vec ionRate,recRate,stopping,linePower,continuumPower,recoilPower,bathRecoilPower;
    bool usesBathRecoil() const { return bathRecoil; }
    // Absolute miss and reference, in energy units, by thermal process.
    std::array<double,8> thermalBudget{};
    std::array<double,5> quenchChanges(FVM::UnknownQuantityHandler*,double,double&);
    KineticLosses(EquationSystem*, Settings*, ADAS*);
    void update(FVM::UnknownQuantityHandler*);
    len_t size() const { return state.size(); }
    void residual(len_t,double*) const;
    bool matrix(len_t,len_t,FVM::Matrix*);
};

class KineticLossTerm final : public FVM::EquationTerm {
    KineticLosses &loss;
    len_t row;
public:
    KineticLossTerm(FVM::Grid *g,KineticLosses &l,len_t id)
        : EquationTerm(g),loss(l),row(id) {SetName("KineticLossTerm");}
    void Rebuild(real_t,real_t,FVM::UnknownQuantityHandler *u) override {loss.update(u);}
    len_t GetNumberOfNonZerosPerRow() const override {return loss.size();}
    void SetVectorElements(real_t *v,const real_t*) override {loss.residual(row,v);}
    bool SetJacobianBlock(len_t,len_t col,FVM::Matrix *m,const real_t*) override {
        return loss.matrix(row,col,m);
    }
};
}
#endif
