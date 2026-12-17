#ifndef DREAM_CORE_COOLING_HPP
#define DREAM_CORE_COOLING_HPP
#include "FVM/Equation/EquationTerm.hpp"
#include <algorithm>
#include <vector>
namespace DREAM {
    // Compact radial drag. Upwind donor on the high-p side of every
    // active face. The cell contributions share one signed particle flux.
    class CoreCooling : public FVM::EquationTerm {
        double frequency, cutoff, duration, active=0;
        std::vector<real_t> times, rates;
        bool feedback=false;
        len_t idRate=0;
        template<class Insert> void Elements(double rate, Insert insert) const {
            len_t offset=0;
            for (len_t ir=0;ir<grid->GetNr();ir++) {
                auto *m=grid->GetMomentumGrid(ir);
                int np=m->GetNp1();
                for (len_t j=0;j<m->GetNp2();j++) {
                    if (grid->IsNegativePitchTrappedIgnorableCell(ir,j)) continue;
                    for (int i=1;i<np && m->GetP1_f(i)<cutoff;i++) {
                        double p=m->GetP1_f(i), z=1-p*p/(cutoff*cutoff);
                        double flux=-rate*p*z*z*grid->GetVp_f1(ir,i,j);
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
        CoreCooling(FVM::Grid *g,double pc,const real_t *edges,const real_t *nu,len_t n)
            : CoreCooling(g,0,pc,0) {
            times.assign(edges, edges+n+1);
            rates.assign(nu, nu+n);
        }
        void UseFeedback(FVM::UnknownQuantityHandler *u, len_t id) {
            feedback=true;
            idRate=id;
            AddUnknownForJacobian(u,id);
        }
        // Average over the actual backward Euler step, including steps
        // straddling several intervals. No history is kept across retries.
        void Rebuild(real_t t,real_t dt,FVM::UnknownQuantityHandler *u) override {
            active=0;
            if (dt<=0) return;
            if (feedback) { active=u->GetUnknownData(idRate)[0]; return; }
            if (rates.empty()) {
                active=frequency*std::clamp((duration-(t-dt))/dt,0.,1.);
                return;
            }
            auto edge=std::upper_bound(times.begin()+1,times.end(),t-dt);
            for (size_t i=edge-times.begin()-1;i<rates.size() && times[i]<t;i++)
                active+=rates[i]*(std::min(t,times[i+1])-std::max(t-dt,times[i]))/dt;
        }
        len_t GetNumberOfNonZerosPerRow() const override { return 2; }
        void SetMatrixElements(FVM::Matrix *m,real_t*) override {
            Elements(active,[&](int i,int j,double w){m->SetElement(i,j,w);});
        }
        bool SetJacobianBlock(len_t id,len_t col,FVM::Matrix *m,const real_t *f) override {
            if (feedback && col==idRate) {
                Elements(1.,[&](int i,int j,double w){m->SetElement(i,0,w*f[j]);});
                return true;
            }
            if (id!=col) return false;
            SetMatrixElements(m,nullptr);
            return true;
        }
        void SetVectorElements(real_t *v,const real_t *f) override {
            Elements(active,[&](int i,int j,double w){v[i]+=w*f[j];});
        }
    };
}
#endif
