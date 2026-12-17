// Replay the two kinetic equations at saved states with the cooling term removed.
// The zero-field energy moment measures exchange with the prescribed collision
// background. Restoring E measures the field contribution on the actual mesh.
#include "DREAM/Init.h"
#include "DREAM/Settings/SFile.hpp"
#include "DREAM/Settings/SimulationGenerator.hpp"
#include "DREAM/Simulation.hpp"
#include "DREAM/Equations/Kinetic/BraamsKarneyTerm.hpp"
#include "FVM/Equation/BoundaryConditions/PXiExternalLoss.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace DREAM;
using Distribution = std::vector<double>;

static void checkReference(EquationSystem *eq, Settings *s, std::ostream &out) {
    auto *u=eq->GetUnknownHandler();
    auto *hot=eq->GetHotTailGrid(), *re=eq->GetRunawayGrid();
    s->SetSetting("collisions/bk_ions",false);
    s->SetSetting("collisions/bk_prescribed_reference",(int_t)0);
    s->SetSetting("collisions/kinetic_ee",(int_t)OptionConstants::KINETIC_EE_BK);
    BKAssembly full(eq,s);
    s->SetSetting("collisions/kinetic_ee",(int_t)OptionConstants::KINETIC_EE_BK_LINEARIZED);
    s->SetSetting("collisions/bk_prescribed_reference",(int_t)1);
    BKAssembly tangent(eq,s);
    s->SetSetting("collisions/bk_prescribed_reference",(int_t)2);
    BKAssembly frozen(eq,s);
    out<<"temperature_eV,perturbation,full_derivative_error,frozen_derivative_error,field_response_over_tangent,equilibrium_residual_over_response\n";
    for (double T:{10000.,1000.,10.}) {
        const double n=2e19;
        u->Store(eq->GetUnknownID("T_cold"),&T);
        u->Store(eq->GetUnknownID("n_cold"),&n);
        Distribution M,pert,vol;
        double number=0;
        for (auto *g:{hot,re}) {
            auto *m=g->GetMomentumGrid(0);
            for (len_t j=0;j<m->GetNp2();j++) for(len_t i=0;i<m->GetNp1();i++) {
                double p=m->GetP1(i),x=m->GetP2(j);
                double v=g->GetVp(0,i,j)*m->GetDp1(i)*m->GetDp2(j)/g->GetVpVol(0);
                double f=std::exp(-p*p/(1+std::hypot(1.,p))*Constants::mc2inEV/T);
                M.push_back(f); vol.push_back(v); number+=f*v;
                pert.push_back(.3*std::cos(p/std::sqrt(T/Constants::mc2inEV))+.1*x*x);
            }
        }
        for (auto &v:M) v*=n/number;
        auto residual=[&](BKAssembly &op, double amplitude) {
            Distribution state(M.size()),res(M.size());
            for(size_t k=0;k<M.size();k++) state[k]=M[k]*(1+amplitude*pert[k]);
            u->Store(eq->GetUnknownID("f_hot"),state.data());
            u->Store(eq->GetUnknownID("f_re"),state.data()+hot->GetNCells());
            op.Rebuild(u); op.Residual(0,res.data()); op.Residual(1,res.data()+hot->GetNCells());
            return res;
        };
        auto eqm=residual(full,0), t0=residual(tangent,0), f0=residual(frozen,0);
        auto t1=residual(tangent,1), f1=residual(frozen,1);
        for(double h:{.01,.001}) {
            auto plus=residual(full,h), minus=residual(full,-h);
            double diff=0,frozenDiff=0,field=0,norm=0,equilibrium=0;
            for(size_t k=0;k<M.size();k++) {
                double fd=(plus[k]-minus[k])/(2*h), a=t1[k]-t0[k], b=f1[k]-f0[k];
                diff+=vol[k]*std::pow(a-fd,2);
                frozenDiff+=vol[k]*std::pow(b-fd,2);
                field+=vol[k]*std::pow(a-b,2);
                norm+=vol[k]*fd*fd;
                equilibrium+=vol[k]*std::pow(std::max({std::abs(eqm[k]),std::abs(t0[k]),std::abs(f0[k])}),2);
            }
            out<<T<<','<<h<<','<<std::sqrt(diff/norm)<<','<<std::sqrt(frozenDiff/norm)<<','
               <<std::sqrt(field/norm)<<','<<std::sqrt(equilibrium/norm)<<'\n';
        }
    }
}

int main(int argc,char **argv) {
    if (argc!=4) return 1;
    dream_initialize();
    auto *s=SimulationGenerator::CreateSettings();
    SettingsSFile::LoadSettings(s,argv[1]);
    s->SetSetting("collisions/cooling_rate",0.);
    auto *sim=SimulationGenerator::ProcessSettings(s);
    auto *eq=sim->GetEquationSystem();
    auto *u=eq->GetUnknownHandler();
    std::ofstream out(argv[3]);
    out<<std::setprecision(17);
    if(std::string(argv[2])=="reference") {
        checkReference(eq,s,out);
    } else {
        const auto hf=eq->GetUnknownID("f_hot"),rf=eq->GetUnknownID("f_re");
        auto *hot=eq->GetHotTailGrid(), *re=eq->GetRunawayGrid();
        using Outer=FVM::BC::PXiExternalLoss;
        Outer outer(re,eq->GetOperator(rf,rf),rf,nullptr,Outer::BOUNDARY_KINETIC,Outer::BC_F_0);
        Distribution fhot(hot->GetNCells()), fre(re->GetNCells());
        double state[5];
        out<<"time_s,collision_W_m3,field_discrete_W_m3,outer_particles_m3_s\n";
        while(std::cin.read(reinterpret_cast<char*>(state),sizeof(state))) {
            std::cin.read(reinterpret_cast<char*>(fhot.data()),sizeof(double)*fhot.size());
            if(!std::cin.read(reinterpret_cast<char*>(fre.data()),sizeof(double)*fre.size()))return 2;
            u->Store(hf,fhot.data()); u->Store(rf,fre.data());
            u->Store(eq->GetUnknownID("T_cold"),state+2);
            u->Store(eq->GetUnknownID("n_cold"),state+3);
            u->SaveStep(state[0]-state[1],false);
            eq->GetHotTailCollisionHandler()->Rebuild();
            eq->GetRunawayCollisionHandler()->Rebuild();
            double power[2]={},escape=0;
            for(int pass=0;pass<2;pass++) {
                const double E=pass?state[4]:0.;
                u->Store(eq->GetUnknownID("E_field"),&E);
                for(auto id:{hf,rf}) for(const auto &entry:eq->GetEquation(id)->GetOperators())
                    entry.second->RebuildTerms(state[0],state[1],u);
                for (auto id:{hf,rf}) {
                    auto *grid=id==hf?hot:re;
                    auto *m=grid->GetMomentumGrid(0);
                    Distribution res(grid->GetNCells());
                    eq->GetEquation(id)->SetVectorElements(res.data(),u);
                    for(len_t j=0;j<m->GetNp2();j++) for(len_t i=0;i<m->GetNp1();i++) {
                        const double p=m->GetP1(i);
                        const double vol=grid->GetVp(0,i,j)*m->GetDp1(i)*m->GetDp2(j)/grid->GetVpVol(0);
                        power[pass]-=vol*res[j*m->GetNp1()+i]*Constants::ec*Constants::mc2inEV*p*p/(1+std::hypot(1.,p));
                    }
                }
                if(pass) {
                    Distribution edge(fre.size());
                    outer.AddToVectorElements(edge.data(),fre.data());
                    escape=re->IntegralMomentumAtRadius(0,edge.data());
                }
            }
            out<<state[0]<<','<<power[0]<<','<<power[1]-power[0]<<','<<escape<<'\n';
        }
    }
    delete sim; dream_finalize();
}
