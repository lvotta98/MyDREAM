#ifndef DREAM_ATOMIC_ENERGY_LOSS_HPP
#define DREAM_ATOMIC_ENERGY_LOSS_HPP

#include "DREAM/ADAS.hpp"
#include "DREAM/NIST.hpp"
#include "DREAM/IonHandler.hpp"
#include "DREAM/Constants.hpp"
#include "FVM/Equation/EquationTerm.hpp"

namespace DREAM {
    // Redistribute electrons towards low p, with the energy moment fixed by
    // the optically thin photon power and change in ion binding energy.
    class AtomicEnergyLoss : public FVM::EquationTerm {
        struct Face {len_t left,right,r; real_t flux, invLeft, invRight, energyWeight;};
        std::vector<Face> faces;
        std::vector<real_t> rate;
        ADAS *adas;
        NIST *nist;
        IonHandler *ions;
        real_t cutoff;
        len_t idF,idI,idT,idS;
    public:
        AtomicEnergyLoss(FVM::Grid *g,FVM::UnknownQuantityHandler *u,ADAS *a,NIST *n,IonHandler *ions,real_t pc)
            : EquationTerm(g), adas(a), nist(n), ions(ions), cutoff(pc),
              idF(u->GetUnknownID(OptionConstants::UQTY_F_HOT)),idI(u->GetUnknownID(OptionConstants::UQTY_ION_SPECIES)),
              idT(u->GetUnknownID(OptionConstants::UQTY_T_COLD)),idS(u->GetUnknownID(OptionConstants::UQTY_S_PARTICLE)) {
            GridRebuilt();
        }
        bool GridRebuilt() override {
            faces.clear();
            rate.assign(grid->GetNr(),0.);
            for (len_t r=0,offset=0;r<grid->GetNr();r++) {
                auto *m=grid->GetMomentumGrid(r);
                for (len_t j=0;j<m->GetNp2();j++) {
                    if (grid->IsNegativePitchTrappedIgnorableCell(r,j)) continue;
                    for (len_t i=1;i<m->GetNp1() && m->GetP1_f(i)<cutoff;i++) {
                        real_t p=m->GetP1_f(i), z=1-p*p/(cutoff*cutoff);
                        real_t flux=p*z*z*grid->GetVp_f1(r,i,j);
                        real_t dW=Constants::ec*Constants::mc2inEV*(m->GetGamma(i,j)-m->GetGamma(i-1,j));
                        len_t k=offset+j*m->GetNp1()+i;
                        faces.push_back({k-1,k,r,flux,1/(grid->GetVp(r,i-1,j)*m->GetDp1(i-1)),
                                         1/(grid->GetVp(r,i,j)*m->GetDp1(i)),flux*dW*m->GetDp2(j)/grid->GetVpVol(r)});
                    }
                }
                offset+=m->GetNCells();
            }
            return true;
        }
        void Rebuild(real_t,real_t dt,FVM::UnknownQuantityHandler *u) override {
            std::fill(rate.begin(),rate.end(),0.);
            if (!(dt>0)) return;
            const auto nr=grid->GetNr();
            auto *f=u->GetUnknownData(idF), *ni=u->GetUnknownData(idI), *prev=u->GetUnknownDataPrevious(idI);
            auto *T=u->GetUnknownData(idT), *source=u->GetUnknownData(idS);
            for (len_t r=0;r<nr;r++) {
                double ne=ions->GetFreeElectronDensityFromQuasiNeutrality(r);
                double photon=0,ionization=0;
                for (len_t iz=0;iz<ions->GetNZ();iz++) {
                    const auto Z=ions->GetZ(iz);
                    double binding=0;
                    for (len_t q=0;q<=Z;q++) {
                        const auto k=nr*ions->GetIndex(iz,q)+r;
                        photon+=ne*ni[k]*(adas->GetPLT(Z)->Eval(q,ne,T[r])+adas->GetPRB(Z)->Eval(q,ne,T[r]));
                        ionization+=binding*(ni[k]-prev[k])/dt;
                        if (q<Z) binding+=nist->GetIonizationEnergy(Z,q)*Constants::ec;
                    }
                }
                // A delta source is represented in the first finite-energy cell.
                double birth=source[r]*Constants::ec*Constants::mc2inEV*(grid->GetMomentumGrid(r)->GetGamma(0,0)-1);
                rate[r]=photon+ionization+birth;
            }
            std::vector<double> unit(nr,0);
            for (const auto &a:faces) unit[a.r]+=a.energyWeight*f[rate[a.r]>=0?a.right:a.left];
            for (len_t r=0;r<nr;r++) {
                if (!(unit[r]>0)) throw FVM::FVMException("No resolved positive atomic energy donor at radius %zu.",r);
                rate[r]/=unit[r];
            }
        }
        len_t GetNumberOfNonZerosPerRow() const override {return 3;}
        bool SetJacobianBlock(len_t,len_t col,FVM::Matrix *m,const real_t*) override {
            if (col!=idF) return false;
            for (const auto &a:faces) {
                auto donor=rate[a.r]>=0?a.right:a.left;
                double F=rate[a.r]*a.flux;
                m->SetElement(a.left,donor,-F*a.invLeft);
                m->SetElement(a.right,donor,F*a.invRight);
            }
            return true;
        }
        void SetVectorElements(real_t *out,const real_t *f) override {
            for (const auto &a:faces) {
                double F=rate[a.r]*a.flux*f[rate[a.r]>=0?a.right:a.left];
                out[a.left]-=F*a.invLeft;
                out[a.right]+=F*a.invRight;
            }
        }
    };
}
#endif
