#ifndef DREAM_KINETIC_BULK_TEMPERATURE_HPP
#define DREAM_KINETIC_BULK_TEMPERATURE_HPP
#include "DREAM/Constants.hpp"
#include "FVM/Equation/EquationTerm.hpp"

namespace DREAM {
    // Scalar pressure divided by number on the bulk-resolving grid, in eV.
    class KineticBulkTemperature : public FVM::EquationTerm {
        FVM::Grid *kinetic;
        const len_t fId;
        std::vector<real_t> weight, pressure, density, temperature;
    public:
        KineticBulkTemperature(FVM::Grid *fluid, FVM::Grid *kinetic, len_t fId)
            : EquationTerm(fluid), kinetic(kinetic), fId(fId) { GridRebuilt(); }
        bool GridRebuilt() override {
            weight.clear();
            pressure.clear();
            density.resize(kinetic->GetNr());
            temperature.resize(kinetic->GetNr());
            for (len_t ir=0; ir<kinetic->GetNr(); ir++) {
                auto *m=kinetic->GetMomentumGrid(ir);
                for (len_t j=0; j<m->GetNp2(); j++)
                    for (len_t i=0; i<m->GetNp1(); i++) {
                        real_t p=m->GetP(i,j);
                        pressure.push_back(Constants::mc2inEV*p*p/(3*m->GetGamma(i,j)));
                        weight.push_back(kinetic->GetVp(ir,i,j)*m->GetDp1(i)*m->GetDp2(j)/kinetic->GetVpVol(ir));
                    }
            }
            return true;
        }
        void Rebuild(real_t,real_t,FVM::UnknownQuantityHandler *u) override {
            const real_t *f=u->GetUnknownData(fId);
            len_t k=0;
            for (len_t ir=0; ir<kinetic->GetNr(); ir++) {
                real_t n=0, p=0;
                for (len_t j=0; j<kinetic->GetMomentumGrid(ir)->GetNCells(); j++,k++) {
                    n+=weight[k]*f[k];
                    p+=pressure[k]*weight[k]*f[k];
                }
                if (!(n>0 && p>0))
                    throw FVM::FVMException("Nonpositive kinetic bulk density or pressure on surface %zu.",ir);
                density[ir]=n;
                temperature[ir]=p/n;
            }
        }
        len_t GetNumberOfNonZerosPerRow() const override {
            len_t count=0;
            for (len_t ir=0; ir<kinetic->GetNr(); ir++)
                count=std::max(count,kinetic->GetMomentumGrid(ir)->GetNCells());
            return count;
        }
        void SetVectorElements(real_t *out,const real_t*) override {
            for (len_t ir=0; ir<kinetic->GetNr(); ir++) out[ir]+=temperature[ir];
        }
        bool SetJacobianBlock(len_t,len_t col,FVM::Matrix *mat,const real_t*) override {
            if (col!=fId) return false;
            len_t k=0;
            for (len_t ir=0; ir<kinetic->GetNr(); ir++)
                for (len_t j=0; j<kinetic->GetMomentumGrid(ir)->GetNCells(); j++,k++)
                    mat->SetElement(ir,k,weight[k]*(pressure[k]-temperature[ir])/density[ir]);
            return true;
        }
    };
}
#endif
