#ifndef DREAM_CORE_COOLING_HPP
#define DREAM_CORE_COOLING_HPP
#include "FVM/Equation/EquationTerm.hpp"
#include <algorithm>
namespace DREAM {
    // Compact radial drag. Upwind donor on the high-p side of every
    // active face. The cell contributions share one signed particle flux.
    class CoreCooling : public FVM::EquationTerm {
        double frequency, cutoff, duration, fraction=0;
        template<class Insert> void Elements(Insert insert) const {
            len_t offset=0;
            for (len_t ir=0;ir<grid->GetNr();ir++) {
                auto *m=grid->GetMomentumGrid(ir);
                int np=m->GetNp1();
                for (len_t j=0;j<m->GetNp2();j++) {
                    if (grid->IsNegativePitchTrappedIgnorableCell(ir,j)) continue;
                    for (int i=1;i<np && m->GetP1_f(i)<cutoff;i++) {
                        double p=m->GetP1_f(i), z=1-p*p/(cutoff*cutoff);
                        double flux=-frequency*fraction*p*z*z*grid->GetVp_f1(ir,i,j);
                        int k=offset+j*np+i;
                        insert(k-1,k,flux/(grid->GetVp(ir,i-1,j)*m->GetDp1(i-1)));
                        insert(k,k,-flux/(grid->GetVp(ir,i,j)*m->GetDp1(i)));
                    }
                }
                offset+=m->GetNCells();
            }
        }
    public:
        CoreCooling(FVM::Grid *g,double nu,double pc,double end) : EquationTerm(g),
            frequency(nu),cutoff(pc),duration(end) { SetName("CoreCooling"); }
        void Rebuild(real_t t,real_t dt,FVM::UnknownQuantityHandler*) override {
            fraction=dt>0?std::clamp((duration-(t-dt))/dt,0.,1.):0.;
        }
        len_t GetNumberOfNonZerosPerRow() const override { return 2; }
        void SetMatrixElements(FVM::Matrix *m,real_t*) override {
            Elements([&](int i,int j,double w){m->SetElement(i,j,w);});
        }
        bool SetJacobianBlock(len_t id,len_t col,FVM::Matrix *m,const real_t*) override {
            if (id!=col) return false;
            SetMatrixElements(m,nullptr);
            return true;
        }
        void SetVectorElements(real_t *v,const real_t *f) override {
            Elements([&](int i,int j,double w){v[i]+=w*f[j];});
        }
    };
}
#endif
