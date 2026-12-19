// Test the installed cooling residual and both assembled columns on a graded cylinder.
#include "DREAM/Init.h"
#include "DREAM/Settings/SFile.hpp"
#include "DREAM/Settings/SimulationGenerator.hpp"
#include "DREAM/Simulation.hpp"
#include "DREAM/Equations/Kinetic/CoreCooling.hpp"
#include <iostream>
#include <memory>
#include <stdexcept>
using namespace DREAM;
using VecD=std::vector<real_t>;

static void check(bool valid,const char *label) {
    if (!valid) throw std::runtime_error(label);
}

static double distance(const VecD &x,const VecD &y) {
    double sum=0, diff=0;
    for (size_t i=0;i<x.size();i++) {
        sum+=std::abs(y[i]);
        diff+=std::abs(x[i]-y[i]);
    }
    return sum ? diff/sum : diff;
}

static void probe(EquationSystem *eq) {
    auto *u=eq->GetUnknownHandler();
    auto *grid=eq->GetHotTailGrid();
    auto *g=grid->GetMomentumGrid(0);
    const int np=g->GetNp1(),nx=g->GetNp2(),n=np*nx;
    const auto id=u->GetUnknownID("f_hot"),rate=u->GetUnknownID("cooling_nu");
    for (double pc:{.6,.8}) for (int mode:{1,2}) {
        CoreCooling term(grid,0.,pc,0.);
        term.SetProfile(mode);
        term.UseFeedback(u,rate);
        auto eval=[&](const VecD& f,double nu) {
            VecD v(n);
            *u->GetUnknownData(rate)=nu;
            term.Rebuild(1.e-6,1.e-6,u);
            term.SetVectorElements(v.data(),f.data());
            return v;
        };
        auto action=[&](const VecD& f,double nu,const VecD& direction,bool column) {
            eval(f,nu);
            FVM::Matrix J(n,n,nx+4);
            check(term.SetJacobianBlock(id,column?rate:id,&J,f.data()),"Jacobian block absent");
            J.Assemble();
            std::unique_ptr<real_t[]> out(J.Multiply(n,direction.data()));
            return VecD(out.get(),out.get()+n);
        };
        auto reflect=[&](const VecD& x){
            VecD y(n);
            for (int j=0;j<nx;j++)
                std::copy_n(&x[j*np],np,&y[(nx-1-j)*np]);
            return y;
        };
        double maxJ=0,maxRate=0,maxDefect=0;
        for (int test=0;test<6;test++) {
            VecD f(n),d(n);
            for (int j=0;j<nx;j++) for (int i=0;i<np;i++) {
                const double mu=g->GetP2(j);
                const double a[]={0.,.5,-.5,6.,-.25,0.};
                const double q=(test==4 ? 1e-80 : 1.)*std::exp(a[test]*mu);
                const int k=j*np+i;
                f[k]=q*(1.+i%3);
                d[k]=f[k]*(.3*mu+.4*std::sin(.1*i));
            }
            if (test==5) {
                f.assign(n,0.);
                f[np+3]=1.;
                f[(nx-2)*np+5]=1.;
            }
            const double nu=823.;
            auto v=eval(f,nu);
            check(distance(eval(f,0),VecD(n))==0.,"Zero rate");
            check(distance(eval(reflect(f),nu),reflect(v))<1.e-11,"Pitch reflection");
            double number=0,energy=0,torque=0,energyFace=0,absN=0,absP=0;
            for (int j=0;j<nx;j++) for (int i=0;i<np;i++) {
                const int k=j*np+i;
                const double p=g->GetP1(i),pf=g->GetP1_f(i);
                const double pop=-v[k]*grid->GetVp(0,i,j)*g->GetDp1(i)*g->GetDp2(j);
                number+=pop;
                absN+=std::abs(pop);
                torque+=pop*p*g->GetP2(j);
                absP+=std::abs(pop*p*g->GetP2(j));
                energy+=pop*(std::hypot(1.,p)-1.);
                if (f[k]==0) check(pop>=0.,"Outflow from empty donor");
                if (p>=pc) check(pop==0.,"Leak beyond cutoff");
                if (i>0 && pf<pc) {
                    const double x=pf/pc;
                    const double w=mode==1 ? std::exp(-2*x*x/(1-x*x)) : std::pow(1-x*x,2);
                    energyFace+=nu*pf*w*f[k]*grid->GetVp_f1(0,i,j)*g->GetDp2(j)
                        *(std::hypot(1.,g->GetP1(i-1))-std::hypot(1.,p));
                }
            }
            check(std::abs(number)<1e-12*absN,"Number moment");
            check(energy<0 && std::abs(energy-energyFace)<1e-10*std::abs(energyFace),"Energy moment");
            if (mode==2) {
                maxDefect=std::max(maxDefect,std::abs(torque)/absP);
                check(maxDefect<1e-10,"Momentum balance");
            }
            VecD rateDir(n);
            rateDir[0]=nu;
            const double h=1.e-6;
            VecD fd=eval(f,nu*(1+h)),minus=eval(f,nu*(1-h));
            for (int k=0;k<n;k++) fd[k]=(fd[k]-minus[k])/(2*h);
            maxRate=std::max(maxRate,distance(action(f,nu,rateDir,true),fd));
            if (test==5) continue;
            // Approach the pitch switch from both sides. Check each limiting
            // Jacobian against a one-sided difference from the isotropic state.
            if (test==0) {
                for (double s:{-1.,1.}) {
                    VecD fp=f;
                    for (int k=0;k<n;k++) fp[k]+=s*h*d[k];
                    auto jd=action(fp,nu,d,false);
                    fd=eval(fp,nu);
                    for (int k=0;k<n;k++) fd[k]=(fd[k]-v[k])/(s*h);
                    maxJ=std::max(maxJ,distance(jd,fd));
                }
                continue;
            }
            auto jd=action(f,nu,d,false);
            VecD fp=f,fm=f;
            for (int k=0;k<n;k++) {
                fp[k]+=h*d[k];
                fm[k]-=h*d[k];
            }
            fd=eval(fp,nu);
            minus=eval(fm,nu);
            for (int k=0;k<n;k++) fd[k]=(fd[k]-minus[k])/(2*h);
            maxJ=std::max(maxJ,distance(jd,fd));
        }
        check(distance(eval(VecD(n),1.),VecD(n))==0,"Empty distribution");
        if (mode==2) {
            VecD pole(n);
            pole[(nx-1)*np+2]=1.;
            bool infeasible=false;
            try { eval(pole,1.); } catch (const KineticStepFailure&) { infeasible=true; }
            check(infeasible,"Impossible compensation accepted");
        }
        std::cout<<"profile="<<mode<<" cutoff="<<pc<<" dF="<<maxJ
                 <<" dnu="<<maxRate<<" defect="<<maxDefect<<std::endl;
        check(maxJ<1.e-5 && maxRate<1.e-7,"Directional derivative");
    }
}
int main(int argc,char **argv) {
    if (argc!=2) return 1;
    dream_initialize();
    auto *settings=SimulationGenerator::CreateSettings();
    SettingsSFile::LoadSettings(settings,argv[1]);
    auto *sim=SimulationGenerator::ProcessSettings(settings);
    probe(sim->GetEquationSystem());
    delete sim;
    dream_finalize();
}
