// Compare the active collision assembly against a fresh matched scalar log.
// Probe the electron tangent independently of the (linear) ion contribution.
#include "DREAM/Init.h"
#include "DREAM/Settings/SFile.hpp"
#include "DREAM/Settings/SimulationGenerator.hpp"
#include "DREAM/Simulation.hpp"
#include "DREAM/Equations/Kinetic/BraamsKarneyTerm.hpp"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace DREAM;
using Distribution = std::vector<double>;

static Distribution evaluate(EquationSystem *eq, BKAssembly &op) {
    auto h=eq->GetHotTailGrid()->GetNCells(), r=eq->GetRunawayGrid()->GetNCells();
    Distribution y(h+r+1);
    op.Rebuild(eq->GetUnknownHandler());
    op.Residual(0,y.data());
    op.Residual(1,y.data()+h);
    y.back()=op.Transfer();
    return y;
}

static void rates(EquationSystem *eq, Settings *s, std::ostream &out) {
    auto *u=eq->GetUnknownHandler();
    const bool bk=bool(eq->bkAssembly);
    const bool fixed=bk ? !s->GetBool("collisions/bk_thermal_log") : s->GetReal("collisions/kinetic_log")>0;
    out<<"step,T_eV,ion_n,grid,p,log,ee,ei,scatter_ion,slowing_ion,nuD_grid,nuD_point,nuS_grid,nuS_point,matched_residual_error\n";
    int step=0;
    for (double T:{10000.,1000.,100.,10.,10.,10.,10.}) {
        // Vary the density entering the logarithm alone at fixed reference n,T.
        double ni=step==5 ? 2.1e19 : 2.e19;
        double ions[]={0.,ni};
        u->Store(eq->GetUnknownID("n_i"),ions);
        eq->GetIonHandler()->Rebuild();
        u->Store(eq->GetUnknownID("T_cold"),&T);
        auto *low=eq->GetHotTailCollisionHandler(), *high=eq->GetRunawayCollisionHandler();
        low->Rebuild(); high->Rebuild();
        const double L=fixed ? 15. : 14.9-.5*std::log(ni/1.e20)+std::log(T/1.e3);
        double matched=0;
        if (bk) {
            // Keep the odd initial state fixed. Compare every hot and receiver
            // equation and the signed interface rate, including ion terms.
            auto a=evaluate(eq,*eq->bkAssembly);
            s->SetSetting("collisions/bk_thermal_log",false);
            s->SetSetting("collisions/bk_log",L);
            BKAssembly independent(eq,s);
            auto b=evaluate(eq,independent);
            for (size_t i=0;i<a.size();i++)
                matched=std::max(matched,std::abs(a[i]-b[i])/std::max(1.,std::abs(b[i])));
        }
        for (auto *c:{low,high}) {
            auto *g=(c==low ? eq->GetHotTailGrid() : eq->GetRunawayGrid())->GetMomentumGrid(0);
            auto *d=c->GetNuD(); auto *drag=c->GetNuS();
            for (len_t i:{len_t(1),len_t(g->GetNp1()/2),len_t(g->GetNp1()-1)}) {
                const double p=g->GetP1(i), face=g->GetP1_f(i);
                double ee=c->GetLnLambdaEE()->GetValue_f2(0,i,0);
                double ei=c->GetLnLambdaEI()->GetValue_f2(0,i,0);
                // BK uses its own scalar for both terms. The auxiliary
                // stock tables are only used by TP for the kinetic operator.
                if (bk) ee=ei=fixed ? 15. : c->GetLnLambdaEE()->evaluateLnLambdaT(0);
                out<<step<<','<<T<<','<<ni<<','<<(c==low?"hot":"re")<<','<<p<<','<<L<<','<<ee<<','<<ei<<','
                   <<d->evaluateIonAndBoundAtP(0,p,ei)<<','<<drag->evaluateIonAndBoundAtP(0,face,ei)<<','
                   <<d->GetValue_f2(0,i,0)<<','<<d->evaluateAtP(0,p)<<','
                   <<drag->GetValue_f1(0,i,0)<<','<<drag->evaluateAtP(0,face)<<','<<matched<<'\n';
            }
        }
        step++;
    }
}

// Use both native kinetic grids, including their common interface. The
// kinetic residual is the divergence of physical flux. Its receiver integral
// is minus the interface rate for this closed electron operator.
static void derivative(EquationSystem *eq, Settings *s, std::ostream &out) {
    auto *hot=eq->GetHotTailGrid(), *re=eq->GetRunawayGrid();
    auto *u=eq->GetUnknownHandler();
    auto *a=hot->GetMomentumGrid(0), *b=re->GetMomentumGrid(0);
    const int nh=a->GetNp1(), nr=b->GetNp1(), np=nh+nr, nx=a->GetNp2(), size=np*nx;
    const int modes=s->GetInteger("collisions/bk_modes");
    Distribution pf(a->GetP1_f(),a->GetP1_f()+nh+1), xf(a->GetP2_f(),a->GetP2_f()+nx+1);
    pf.insert(pf.end(),b->GetP1_f()+1,b->GetP1_f()+nr+1);
    BraamsKarney kernel(pf,xf,modes);
    const bool thermal=s->GetBool("collisions/bk_thermal_log");
    s->SetSetting("collisions/bk_thermal_log",false);
    s->SetSetting("collisions/bk_ions",false);
    auto packed=[&](int i) {
        const int j=i/np,k=i%np;
        return k<nh ? j*nh+k : nx*nh+j*nr+k-nh;
    };
    Distribution vol(size+1,1.);
    for (int i=0;i<size;i++) {
        const int k=i%np, j=i/np;
        auto *g=k<nh ? hot : re;
        auto *m=g->GetMomentumGrid(0);
        const int q=k<nh ? k : k-nh;
        vol[packed(i)]=g->GetVp(0,q,j)*m->GetDp1(q)*m->GetDp2(j)/g->GetVpVol(0);
    }
    out<<"T_eV,direction,method,amplitude,region,derivative_norm,fd_error,direct_norm,direct_error,field_norm,field_error,"
         "equilibrium,remainder,forward_error,backward_error,signed_derivative,signed_fd,outer_norm,outer_error,"
         "linear_norm,linear_defect,receiver_defect,log,separate_defect,core_error,core_norm\n";
    for (double T:{10000.,1000.,100.,10.}) {
        const double n=2.e19, theta=T/Constants::mc2inEV;
        const double L=thermal ? 14.9-.5*std::log(.2)+std::log(T/1.e3) : 15.;
        u->Store(eq->GetUnknownID("T_cold"),&T);
        u->Store(eq->GetUnknownID("n_cold"),&n);
        s->SetSetting("collisions/bk_log",L);
        s->SetSetting("collisions/bk_prescribed_reference",(int_t)0);
        s->SetSetting("collisions/kinetic_ee",(int_t)OptionConstants::KINETIC_EE_BK);
        BKAssembly full(eq,s);
        s->SetSetting("collisions/kinetic_ee",(int_t)OptionConstants::KINETIC_EE_BK_LINEARIZED);
        s->SetSetting("collisions/bk_prescribed_reference",(int_t)1);
        BKAssembly tangent(eq,s);
        s->SetSetting("collisions/bk_prescribed_reference",(int_t)2);
        BKAssembly frozen(eq,s);
        Distribution M(size),g(size),state(size);
        double total=0;
        for (int i=0;i<size;i++) {
            double p=kernel.Momentum()[i%np];
            M[i]=std::exp(-p*p/((1+std::hypot(1.,p))*theta));
            total+=M[i]*vol[packed(i)];
        }
        for (auto &v:M) v=n*v/total;
        auto residual=[&](BKAssembly &op,double h) {
            for (int i=0;i<size;i++) state[packed(i)]=M[i]+h*g[i];
            u->Store(eq->GetUnknownID("f_hot"),state.data());
            u->Store(eq->GetUnknownID("f_re"),state.data()+nx*nh);
            return evaluate(eq,op);
        };
        auto eqm=residual(full,0), t0=residual(tangent,0), f0=residual(frozen,0);
        auto perturb=[&](double h) {
            Distribution v(size);
            for (int i=0;i<size;i++) v[i]=M[i]+h*g[i];
            return v;
        };
        auto linear=[&](const Distribution &test,const Distribution &source) {
            Distribution y(size+1);
            for (const auto &face:kernel.Flux(source.data(),L)) {
                double flux=0.;
                for (auto [i,w]:face.stencil) flux+=test[i]*w;
                flux*=face.area*2*M_PI;
                int left=packed(face.left),right=packed(face.right);
                y[left]+=flux/vol[left];
                y[right]-=flux/vol[right];
                if (left<nx*nh && right>=nx*nh) y.back()+=flux;
            }
            return y;
        };
        auto outer=[&](const Distribution &v) {
            Distribution result;
            for (auto &potential:kernel.SolvePotentials(v.data()))
                for (int l=0;l<modes;l++) result.push_back(potential[l*(np+1)+np]);
            return result;
        };
        const auto MM=linear(M,M), edge0=outer(M);
        for (std::string direction:{"thermal","odd","interface","broad","injected","isotropic","strong"}) {
            const bool one=direction=="injected" || direction=="isotropic" || direction=="strong";
            if (one && T>100.) continue;
            double count=0.;
            for (int i=0;i<size;i++) {
                const double p=kernel.Momentum()[i%np], x=kernel.Pitch()[i/np], z=p/std::sqrt(theta);
                const double r=(p-1.2)/(direction=="broad"?.65:.15);
                if (direction=="thermal") g[i]=M[i]*.7*std::cos(z);
                else if (direction=="odd") g[i]=M[i]*.7*x*std::tanh(z);
                else g[i]=(one ? 1. : M[i])*(direction=="isotropic"?.6:.6+.3*x)*std::pow(std::max(0.,1-r*r),3);
                count+=g[i]*vol[packed(i)];
            }
            // Additional one-sided probe in empty cold cells. A negative
            // increment there would not be an admissible physical state.
            if (one) for (auto &v:g) v*=(direction=="strong"?1.e-3:1.e-6)*n/count;
            auto t1=residual(tangent,1), f1=residual(frozen,1), edge=outer(g);
            const auto gM=linear(g,M), Mg=linear(M,g), gg=linear(g,g);
            auto v=perturb(.01), actual=linear(v,v);
            const auto vM=linear(v,M), vg=linear(v,g);
            for (double h:{.01,.005,.0025,.001,.0005,.00025,.0001,.00005,.000025,.00001,.000005,.0000025,.000001}) {
                auto plus=residual(full,h), minus=one?eqm:residual(full,-h);
                auto fp=residual(frozen,h), fm=one?f0:residual(frozen,-h);
                auto ep=outer(perturb(h)), em=one?edge0:outer(perturb(-h));
                const double span=one?h:2*h;
                double outerNorm=0,outerErr=0;
                for (size_t i=0;i<edge.size();i++) {
                    outerNorm=std::hypot(outerNorm,edge[i]);
                    outerErr=std::hypot(outerErr,(ep[i]-em[i])/span-edge[i]);
                }
                for (int region=0;region<3;region++) {
                    const int start=region==0 ? 0 : region==1 ? nx*nh : size;
                    const int end=region==0 ? nx*nh : region==1 ? size : size+1;
                    double norms[10]={},signedD=0,signedFD=0,linSize=0,linDefect=0;
                    double separated=0,coreError=0,coreNorm=0;
                    for (int i=start;i<end;i++) {
                        const double fd=(plus[i]-minus[i])/span, d=t1[i]-t0[i], direct=f1[i]-f0[i];
                        const double frozenFD=(fp[i]-fm[i])/span;
                        const double w=std::sqrt(vol[i]);
                        double values[]={d,fd-d,direct,frozenFD-direct,d-direct,(fd-frozenFD)-(d-direct),
                            std::max({std::abs(eqm[i]),std::abs(t0[i]),std::abs(f0[i])}),
                            plus[i]-eqm[i]-h*d,(plus[i]-eqm[i])/h-d,one?0.:(eqm[i]-minus[i])/h-d};
                        for (int j=0;j<10;j++) norms[j]=std::hypot(norms[j],w*values[j]);
                        signedD+=vol[i]*d;
                        signedFD+=vol[i]*fd;
                        const double expansion=MM[i]+.01*(gM[i]+Mg[i])+.0001*gg[i];
                        linSize=std::hypot(linSize,w*expansion);
                        linDefect=std::hypot(linDefect,w*(actual[i]-expansion));
                        separated=std::hypot(separated,w*(vM[i]+.01*vg[i]-expansion));
                        if (region==0 && a->GetP1(i%nh)<.2) {
                            coreError=std::hypot(coreError,w*(fd-d));
                            coreNorm=std::hypot(coreNorm,w*d);
                        }
                    }
                    out<<T<<','<<direction<<','<<(one?"forward":"centered")<<','<<h<<','
                       <<(region==0?"hot":region==1?"receiver":"interface");
                    for (auto z:norms) out<<','<<z;
                    out<<','<<signedD<<','<<signedFD<<','<<outerNorm<<','<<outerErr<<','<<linSize<<','
                       <<linDefect<<','<<(region==1 ? signedD+t1.back()-t0.back() : 0.)<<','<<L<<','
                       <<separated<<','<<coreError<<','<<coreNorm<<'\n';
                }
            }
        }
    }
}

int main(int argc,char **argv) {
    if (argc!=4) return 1;
    dream_initialize();
    auto *s=SimulationGenerator::CreateSettings();
    SettingsSFile::LoadSettings(s,argv[1]);
    auto *sim=SimulationGenerator::ProcessSettings(s);
    auto *eq=sim->GetEquationSystem();
    // The test writes two D charge-state densities and one reference
    // temperature, and packs the same pitch cells on both grids.
    auto *ions=eq->GetIonHandler();
    if (!eq->HasHotTailGrid() || !eq->HasRunawayGrid() ||
        eq->GetHotTailGrid()->GetNr()!=1 || !ions ||
        ions->GetNZ()!=1 || ions->GetZ(0)!=1 ||
        s->GetInteger("radialgrid/type")!=OptionConstants::RADIALGRID_TYPE_CYLINDRICAL) {
        std::cerr<<"Expected two grids on one cylinder with one Z=1 ion species.\n";
        delete sim; dream_finalize(); return 2;
    }
    auto *h=eq->GetHotTailGrid()->GetMomentumGrid(0), *r=eq->GetRunawayGrid()->GetMomentumGrid(0);
    if (h->GetNp1()<2 || r->GetNp1()<2 || h->GetNp2()!=r->GetNp2() ||
        !std::equal(h->GetP2_f(),h->GetP2_f()+h->GetNp2()+1,r->GetP2_f()) ||
        h->GetP1_f(h->GetNp1())!=r->GetP1_f(0)) {
        std::cerr<<"Expected adjoining momentum grids with matching pitch faces.\n";
        delete sim; dream_finalize(); return 2;
    }
    std::ofstream out(argv[3]);
    out<<std::setprecision(17);
    if (std::string(argv[2])=="rates") rates(eq,s,out);
    else if (std::string(argv[2])=="derivative") derivative(eq,s,out);
    else { delete sim; dream_finalize(); return 2; }
    delete sim;
    dream_finalize();
}
