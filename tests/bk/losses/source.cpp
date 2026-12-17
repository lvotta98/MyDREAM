// Exercise the linked DREAM loss source without a nonlinear time step.
#include "DREAM/Init.h"
#include "DREAM/Settings/SFile.hpp"
#include "DREAM/Settings/SimulationGenerator.hpp"
#include "DREAM/Simulation.hpp"
#include "DREAM/Constants.hpp"
#include "DREAM/Equations/Kinetic/KineticLosses.hpp"
#include <fstream>
#include <iomanip>
#include <numeric>
using namespace DREAM;
using Array=std::vector<double>;

int main(int argc,char **argv){
    if (argc!=4) return 1;
    dream_initialize();
    auto *s=SimulationGenerator::CreateSettings();
    SettingsSFile::LoadSettings(s,argv[1]);
    auto *sim=SimulationGenerator::ProcessSettings(s);
    auto *eq=sim->GetEquationSystem();
    auto *u=eq->GetUnknownHandler();
    auto &loss=*eq->losses;
    auto *ions=eq->GetIonHandler();
    auto id=[&](const std::string &name){return eq->GetUnknownID(name);};
    auto data=[&](const std::string &name){return u->GetUnknownData(id(name));};
    auto length=[&](const std::string &name){return u->GetUnknown(id(name))->NumberOfElements();};
    auto grid=[&](const std::string &name){return u->GetUnknown(id(name))->GetGrid();};
    const bool full=s->GetInteger("collisions/kinetic_ee")==2;
    const bool jac=std::string(argv[2])=="jac";
    std::ofstream out(argv[3]);
    out<<std::setprecision(16);
    const double e=Constants::ec;
    auto energy=[&](const std::string &key,len_t i) {
        auto *m=grid(key)->GetMomentumGrid(0);
        const double p=m->GetP1(i%m->GetNp1());
        return Constants::mc2inEV*p*p/(1+std::hypot(1.,p));
    };
    // Place all parent and daughter stages on a common thermal quadrature.
    auto initialize=[&](double n,double T) {
        *data("T_cold")=T;
        double norm=0;
        for (auto key:{"f_hot","f_re"}) {
            for(len_t i=0;i<length(key);i++) {
                double E=energy(key,i);
                data(key)[i]=std::exp(-E/T)+(jac?.013*std::exp(-E/(T+5.e3)):0.);
            }
            norm+=grid(key)->IntegralMomentumAtRadius(0,data(key));
        }
        const double nc=full?0:.15*n;
        *data("n_cold")=full?n:nc;
        for (auto key:{"f_hot","f_re"}) for(len_t i=0;i<length(key);i++)
            data(key)[i]*=(n-nc)/norm;
        double charge=0.;
        auto *ni=data("n_i");
        for (len_t z=0;z<ions->GetNZ();z++) for (len_t q=0;q<=ions->GetZ(z);q++) {
            double a=1./(1+z+.3*q);
            ni[ions->GetIndex(z,q)]=a;
            charge+=q*a;
        }
        for (len_t z=0;z<ions->GetNZ();z++) {
            double N=0;
            for (len_t q=0;q<=ions->GetZ(z);q++) N+=(ni[ions->GetIndex(z,q)]*=n/charge);
            data("W_i")[z]=1.5*e*N*(jac?(.43+.25*z)*T+.01:T);
        }
        loss.update(u);
    };
    if (std::string(argv[2]).rfind("spectrum:",0)==0) {
        // Evaluate each energy on the charge populations and pressure
        // of a saved state. Do not normalize on the evolving distribution.
        if (!full) return 3;
        std::ifstream input(std::string(argv[2]).substr(9));
        if (!input) return 4;
        out<<"t,T,n,i,E,lp,iz,cap,rec,ff,nu\n";
        double t,T,n;
        while(input>>t>>T>>n) {
            *data("T_cold")=T;
            *data("n_cold")=n;
            for (auto k:{"n_i","W_i"}) for(len_t j=0;j<length(k);j++)
                if (!(input>>data(k)[j])) return 5;
            len_t cell=0,base=0;
            for(auto part:{"f_hot","f_re"}) {
                const len_t np=grid(part)->GetMomentumGrid(0)->GetNp1();
                for(len_t i=0;i<np;i++,cell++) {
                    for(auto key:{"f_hot","f_re"}) std::fill_n(data(key),length(key),0.);
                    auto *f=data(part);
                    f[i]=1;
                    f[i]=n/grid(part)->IntegralMomentumAtRadius(0,f);
                    loss.update(u);
                    out<<t<<','<<T<<','<<n<<','<<cell<<','<<energy(part,i);
                    for(auto channel:{KineticLosses::LINE,KineticLosses::ION,KineticLosses::CAPTURE,
                                      KineticLosses::REC,KineticLosses::FF})
                        out<<','<<loss.power[channel]/n;
                    out<<','<<loss.stopping[base+i]<<'\n';
                }
                base+=length(part);
            }
        }
    } else if (std::string(argv[2])=="beam") {
        // A monoenergetic shell at fixed atomic parameters. This probes
        // the kinetic kernel, not a self-consistent thermodynamic state.
        if (!full) return 2;
        out<<"species,Z,q,n,T,Nlower,Nupper,i,E,lp,iz,rc,prb,nu,work,number\n";
        const double n=1.e21;
        for (double T:{.85732395125,2.,10.,50.,100.,200.,1.e3,9900.}) {
            initialize(n,T);
            len_t cell=0,base=0;
            for (auto part:{"f_hot","f_re"}) {
                const len_t np=grid(part)->GetMomentumGrid(0)->GetNp1();
                for (len_t i=0;i<np;i++,cell++) {
                    for (auto key:{"f_hot","f_re"})
                        std::fill_n(data(key),length(key),0.);
                    auto *f=data(part);
                    f[i]=1;
                    f[i]=n/grid(part)->IntegralMomentumAtRadius(0,f);
                    loss.update(u);
                    double work=0,number=0;
                    for (auto key:{"f_hot","f_re"}) {
                        Array y(length(key));
                        loss.residual(id(key),y.data());
                        number+=grid(key)->IntegralMomentumAtRadius(0,y.data());
                        for(len_t j=0;j<length(key);j++) y[j]*=energy(key,j)*e;
                        work+=grid(key)->IntegralMomentumAtRadius(0,y.data());
                    }
                    auto *ni=data("n_i");
                    for (len_t z=0;z<ions->GetNZ();z++) {
                        const auto Z=ions->GetZ(z);
                        for (len_t q=0;q<Z;q++) {
                            const len_t k=ions->GetIndex(z,q);
                            out<<ions->GetName(z)<<','<<Z<<','<<q<<','<<n<<','<<T<<','
                               <<ni[k]<<','<<ni[k+1]<<','<<cell<<','<<energy(part,i)<<','
                               <<loss.linePower[k]/(e*n*ni[k])<<','<<loss.ionRate[k]/(n*ni[k])<<','
                               <<loss.recRate[k+1]/(n*ni[k+1])<<','<<loss.continuumPower[k+1]/(e*n*ni[k+1])<<','
                               <<loss.stopping[base+i]<<','<<(work-loss.power[KineticLosses::ION_HEAT])/(n*e)
                               <<','<<-number/n<<'\n';
                        }
                    }
                }
                base+=length(part);
            }
        }
    } else if (jac) {
        std::vector<std::string> names={"f_hot","f_re","n_i","W_i","T_cold","n_re"};
        if (!full) names.push_back("n_cold");
        out<<"T,perturb,block,eps,relative_l1,norm,error\n";
        for (double T:{.793,3.737,37.31,742.95}) {
            initialize(3.21e20,T);
            std::vector<len_t> offset={0};
            Array x;
            for(auto &name:names) {
                for(len_t j=0;j<length(name);j++) x.push_back(data(name)[j]);
                offset.push_back(x.size());
            }
            FVM::Matrix M(x.size(),x.size(),x.size());
            for(len_t i=0;i<names.size();i++) for(len_t j=0;j<names.size();j++) {
                if (names[i]=="n_cold" || (full && names[i]=="T_cold")) continue;
                M.SetOffset(offset[i],offset[j]);
                loss.matrix(id(names[i]),id(names[j]),&M);
            }
            M.Assemble();
            for(auto part:{"all","n_i","W_i","T_cold","f","n_cold"}) {
                if (full && std::string(part)=="n_cold") continue;
                Array d(x.size());
                for(len_t k=0;k<names.size();k++)
                    if (names[k]==part || std::string(part)=="all" || (k<2 && std::string(part)=="f"))
                        for(len_t i=offset[k];i<offset[k+1];i++) d[i]=x[i]*std::cos(.735*(i+1));
                auto perturb=[&](double eps){
                    Array y(x.size());
                    for(len_t k=0;k<names.size();k++) for(len_t i=offset[k];i<offset[k+1];i++)
                        data(names[k])[i-offset[k]]=x[i]+eps*d[i];
                    loss.update(u);
                    for(len_t k=0;k<names.size();k++) if (names[k]!="n_cold" && !(full && names[k]=="T_cold"))
                        loss.residual(id(names[k]),y.data()+offset[k]);
                    return y;
                };
                auto *v=M.Multiply(x.size(),d.data());
                for(double eps:{1e-3,1e-4,1e-5}) {
                    auto plus=perturb(eps),minus=perturb(-eps);
                    for(len_t k=0;k<names.size();k++) {
                        double err=0,norm=0;
                        for(len_t j=offset[k];j<offset[k+1];j++) {
                            const double vfd=(plus[j]-minus[j])/(2*eps);
                            err+=std::abs(v[j]-vfd);
                            norm+=std::max(std::abs(v[j]),std::abs(vfd));
                        }
                        if (norm) out<<T<<","<<part<<","<<names[k]<<","<<eps<<","<<err/norm<<","<<norm<<","<<err<<"\n";
                    }
                }
                delete [] v;
            }
        }
    } else {
        out<<"species,Z,q,n,T,lp,iz,rc,prb,native_lp,native_iz,native_rc,native_prb,number_error,work_error,recoil_error\n";
        std::ifstream input(argv[2]);
        double n,T;
        while(input>>n>>T) {
            initialize(n,T);
            const auto &p=loss.power;
            double work=0,number=0;
            for (auto key:{"f_hot","f_re"}) {
                Array y(length(key));
                loss.residual(id(key),y.data());
                number+=grid(key)->IntegralMomentumAtRadius(0,y.data());
                for(len_t i=0;i<length(key);i++) y[i]*=energy(key,i)*e;
                work+=grid(key)->IntegralMomentumAtRadius(0,y.data());
            }
            double ion=std::accumulate(loss.ionRate.begin(),loss.ionRate.end(),0.);
            double cap=std::accumulate(loss.recRate.begin(),loss.recRate.end(),0.);
            double expected=p[0]+p[1]-p[2]+p[3]+p[4]+p[6];
            double scale=p[0]+p[1]+p[2]+p[3]+p[4]+std::abs(p[6]);
            auto *ni=data("n_i");
            for (len_t z=0;z<ions->GetNZ();z++) {
                const auto Z=ions->GetZ(z);
                const len_t A=Z==1?(ions->IsHydrogen(z)?1:2):0;
                for (len_t q=0;q<Z;q++) {
                    const len_t k=ions->GetIndex(z,q);
                    out<<ions->GetName(z)<<','<<Z<<','<<q<<','<<n<<','<<T<<','
                       <<loss.linePower[k]/(e*n*ni[k])<<','<<loss.ionRate[k]/(n*ni[k])<<','
                       <<loss.recRate[k+1]/(n*ni[k+1])<<','<<loss.continuumPower[k+1]/(e*n*ni[k+1])<<','
                       <<sim->GetADAS()->GetPLT(Z,A)->Eval(q,n,T)/e<<','<<sim->GetADAS()->GetSCD(Z,A)->Eval(q,n,T)<<','
                       <<sim->GetADAS()->GetACD(Z,A)->Eval(q+1,n,T)<<','<<sim->GetADAS()->GetPRB(Z,A)->Eval(q+1,n,T)/e<<','
                       <<(number+ion-cap)/(ion+cap)<<','<<(work-expected)/scale<<','<<p[6]/scale<<'\n';
                }
            }
        }
    }
    delete sim;
    dream_finalize();
}
