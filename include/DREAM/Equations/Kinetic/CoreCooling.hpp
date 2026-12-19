#ifndef DREAM_CORE_COOLING_HPP
#define DREAM_CORE_COOLING_HPP
#include "FVM/Equation/EquationTerm.hpp"
#include "DREAM/Solver/SolverNonLinear.hpp"
#include <algorithm>
#include <cmath>
#include <vector>
namespace DREAM {
    // Compact radial drag. Upwind donor on the high-p side of every
    // active face. The cell contributions share one signed particle flux.
    class CoreCooling : public FVM::EquationTerm {
        double frequency, cutoff, duration, active=0;
        std::vector<real_t> times, rates;
        bool feedback=false;
        int profile=0;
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
                        double flux=profile==1 ? -rate*p*std::exp(-2*(1-z)/z)*grid->GetVp_f1(ir,i,j)
                            : -rate*p*z*z*grid->GetVp_f1(ir,i,j);
                        int k=offset+j*np+i;
                        insert(k-1,k,flux/(grid->GetVp(ir,i-1,j)*m->GetDp1(i-1)));
                        insert(k,k,-flux/(grid->GetVp(ir,i,j)*m->GetDp1(i)));
                    }
                }
                offset+=m->GetNCells();
            }
        }
        // Cancel the moment of each inward move in its donating p shell.
        // Work in integrated number rates. The residual is minus the source.
        // With a matrix, assemble either dR/df or dR/dnu (a single column).
        void Balance(const real_t *f, real_t *v, FVM::Matrix *jac, bool rateColumn) const {
            if (profile!=2 || (active==0 && !rateColumn)) return;
            auto *g=grid->GetMomentumGrid(0);
            const int np=g->GetNp1(), n=g->GetNp2();
            std::vector<PetscInt> col(n);
            std::vector<real_t> radial(n),w(n),dw(n),jump(n),dRatio(n),dFlux(n),volume(n);
            for (int i=1;i<np && g->GetP1_f(i)<cutoff;i++) {
                const double pf=g->GetP1_f(i), z=1-pf*pf/(cutoff*cutoff);
                const double scale=(rateColumn ? 1. : active)*pf*z*z
                    *(g->GetP1(i)-g->GetP1(i-1))/g->GetP1(i);
                double loss=0;
                for (int j=0;j<n;j++) {
                    col[j]=j*np+i;
                    volume[j]=grid->GetVp(0,i,j)*g->GetDp1(i)*g->GetDp2(j);
                    radial[j]=grid->GetVp_f1(0,i,j)*g->GetDp2(j);
                    loss+=radial[j]*g->GetP2(j)*f[col[j]];
                }
                const int s=loss<0 ? -1 : 1;
                const int first=s>0 ? 0 : 1, end=s>0 ? n-1 : n;
                double denom=0;
                for (int j=first;j<end;j++) {
                    const double edge=g->GetP2_f(j+(s>0));
                    jump[j]=std::abs(g->GetP2(j+s)-g->GetP2(j));
                    dw[j]=f[col[j]]>0 ? radial[j]*(1-edge*edge) : 0.;
                    w[j]=dw[j]*f[col[j]];
                    denom+=jump[j]*w[j];
                }
                if (loss==0 && (denom==0 || !jac || rateColumn)) continue;
                if (!(denom>0) || !std::isfinite(loss) || !std::isfinite(denom))
                    throw KineticStepFailure("No feasible pitch correction in cooling shell %d.",i);
                const double ratio=std::abs(loss)/denom;
                if (jac && !rateColumn)
                    for (int l=0;l<n;l++) {
                        const double dD=(l>=first && l<end ? jump[l]*dw[l] : 0.);
                        dRatio[l]=(s*radial[l]*g->GetP2(l)-ratio*dD)/denom;
                    }
                for (int j=first;j<end;j++) {
                    const int to=j+s;
                    const double flux=scale*ratio*w[j];
                    if (v) {
                        v[col[j]]+=flux/volume[j];
                        v[col[to]]-=flux/volume[to];
                    } else if (rateColumn) {
                        jac->SetElement(col[j],0,flux/volume[j]);
                        jac->SetElement(col[to],0,-flux/volume[to]);
                    } else {
                        for (int l=0;l<n;l++)
                            dFlux[l]=scale*(w[j]*dRatio[l]+(l==j ? ratio*dw[j] : 0.))/volume[j];
                        jac->SetRow(col[j],n,col.data(),dFlux.data());
                        for (auto& x : dFlux) x*=-volume[j]/volume[to];
                        jac->SetRow(col[to],n,col.data(),dFlux.data());
                    }
                }
            }
        }
    public:
        double ActiveRate() const { return active; }
        void SetProfile(int mode) { profile=mode; }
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
        len_t GetNumberOfNonZerosPerRow() const override {
            return profile==2 ? 1+grid->GetMomentumGrid(0)->GetNp2() : 2;
        }
        void SetMatrixElements(FVM::Matrix *m,real_t*) override {
            Elements(active,[&](int i,int j,double w){m->SetElement(i,j,w);});
        }
        bool SetJacobianBlock(len_t id,len_t col,FVM::Matrix *m,const real_t *f) override {
            if (feedback && col==idRate) {
                Elements(1.,[&](int i,int j,double w){m->SetElement(i,0,w*f[j]);});
                Balance(f,nullptr,m,true);
                return true;
            }
            if (id!=col) return false;
            SetMatrixElements(m,nullptr);
            Balance(f,nullptr,m,false);
            return true;
        }
        void SetVectorElements(real_t *v,const real_t *f) override {
            Elements(active,[&](int i,int j,double w){v[i]+=w*f[j];});
            Balance(f,v,nullptr,false);
        }
    };
}
#endif
