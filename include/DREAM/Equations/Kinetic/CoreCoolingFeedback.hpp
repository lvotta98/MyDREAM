#ifndef DREAM_CORE_COOLING_FEEDBACK_HPP
#define DREAM_CORE_COOLING_FEEDBACK_HPP
#include "DREAM/Constants.hpp"
#include "FVM/Equation/EquationTerm.hpp"
#include <cmath>
#include <vector>

namespace DREAM {
    // One-cell calibration of the compact drag. The prescribed Maxwellian
    // bath contributes zero to the centered moment, including in SUPERTHERMAL.
    // Normalize by d<E>_M / d log(T) = Var_M(E)/T and previous total density.
    class CoreCoolingFeedback : public FVM::EquationTerm {
        FVM::Grid *hot;
        const len_t idF, idT, idN;
        const real_t gain;
        std::vector<real_t> weights;
        real_t response=0;
        bool active=false;
    public:
        CoreCoolingFeedback(FVM::Grid *fluid,FVM::Grid *h,len_t f,len_t t,len_t n,real_t g)
            : EquationTerm(fluid), hot(h), idF(f), idT(t), idN(n), gain(g),
              weights(h->GetNCells(),0.) {
            SetName("CoreCoolingFeedback");
        }
        void Rebuild(real_t,real_t dt,FVM::UnknownQuantityHandler *u) override {
            response=0;
            active=false;
            if (dt<=0) return;
            auto *m=hot->GetMomentumGrid(0);
            const real_t T=u->GetUnknownData(idT)[0], n=u->GetUnknownDataPrevious(idN)[0];
            const real_t *f=u->GetUnknownData(idF);
            auto energy=[&](len_t i) {
                double p=m->GetP1(i);
                return Constants::mc2inEV*p*p/(1+std::hypot(1.,p));
            };
            real_t a=0,b=0,d=0;
            len_t nc=0;
            for (; nc<m->GetNp1() && m->GetP1(nc)<.2; nc++) {
                double E=energy(nc);
                double w=hot->GetVp(0,nc,0)*m->GetDp1(nc)*std::exp(-E/T);
                a+=w; b+=E*w; d+=E*E*w;
            }
            const double avg=b/a, slope=(d/a-avg*avg)/T;
            if (!(slope>0 && n>0 && nc>=2))
                throw FVM::EquationTermException("Degenerate thermal moment for core cooling.");
            for (len_t j=0;j<m->GetNp2();j++)
                for (len_t i=0;i<nc;i++) {
                    len_t k=j*m->GetNp1()+i;
                    double v=hot->GetVp(0,i,j)*m->GetDp1(i)*m->GetDp2(j)/hot->GetVpVol(0);
                    weights[k]=gain*v*(energy(i)-avg)/(n*slope);
                    response+=weights[k]*f[k];
                }
            // Semismooth active set for nu = max(0,response). Scale the
            // branch test by the implicit step response to avoid switching
            // off on an intermediate Newton iterate with a small overshoot.
            active=response+2*gain*dt*u->GetUnknownData("cooling_nu")[0]>0;
        }
        len_t GetNumberOfNonZerosPerRow() const override { return weights.size(); }
        // At an accepted state check the actual projected equation, including
        // the case of a small negative trial frequency on the inactive branch.
        real_t ProjectedResponse() const { return response < 0 ? 0 : response; }
        bool SetJacobianBlock(len_t,len_t col,FVM::Matrix *jac,const real_t*) override {
            if (col!=idF) return false;
            for (len_t k=0;k<weights.size();k++)
                if (weights[k]) jac->SetElement(0,k,active ? weights[k] : 0.);
            return true;
        }
        void SetVectorElements(real_t *v,const real_t*) override {
            if (active) v[0]+=response;
        }
    };
}
#endif
