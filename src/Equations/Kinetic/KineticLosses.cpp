#include "DREAM/Equations/Kinetic/KineticLosses.hpp"
#include "DREAM/EquationSystem.hpp"
#include "DREAM/Constants.hpp"
#include "DREAM/NIST.hpp"
#include "DREAM/ADAS.hpp"
#include "DREAM/AMJUEL.hpp"
#include "DREAM/Equations/Kinetic/ElectronIonRecoil.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
using namespace DREAM;
using OC = OptionConstants;

KineticLosses::KineticLosses(EquationSystem *eq,Settings *s,ADAS *a)
    : adas(a),ions(eq->GetIonHandler()) {
    mode=s->GetInteger("collisions/kinetic_losses");
    full=s->GetInteger("eqsys/T_cold/type")==OC::UQTY_T_COLD_KINETIC;
    recoil=s->GetInteger("eqsys/n_i/typeTi")==OC::UQTY_T_I_INCLUDE;
    lnL=s->GetReal("collisions/bk_log");
    thermalLog=s->GetBool("collisions/loss_thermal_log");
    opaque=s->GetBool("collisions/loss_opaque");
    fittedRecoil=s->GetBool("collisions/loss_fitted_recoil");
    bathRecoil=s->GetBool("collisions/loss_bath_recoil");
    if (bathRecoil && (full || !recoil || !fittedRecoil))
        throw SettingsException("Matched bath recoil requires a distinct cold bath, ion heat and fitted recoil.");
    auto *hot=eq->GetHotTailGrid(), *upper=eq->GetRunawayGrid();
    int ee=s->GetInteger("collisions/kinetic_ee");
    if (mode<1 || mode>4 || !hot || hot->GetNr()!=1 || hot->HasTrapped() ||
        hot->GetRadialGrid()->GetBmin(0)!=hot->GetRadialGrid()->GetBmax(0) ||
        eq->GetHotTailGridType()!=OC::MOMENTUMGRID_TYPE_PXI ||
        (upper && eq->GetRunawayGridType()!=OC::MOMENTUMGRID_TYPE_PXI) ||
        s->GetInteger("solver/type")!=OC::SOLVER_TYPE_NONLINEAR ||
        s->GetInteger("collisions/collfreq_type")!=OC::COLLQTY_COLLISION_FREQUENCY_TYPE_PARTIALLY_SCREENED ||
        s->GetInteger("collisions/bremsstrahlung_mode")!=OC::EQTERM_BREMSSTRAHLUNG_MODE_NEGLECT ||
        s->GetBool("eqsys/T_cold/kinetic_atomic_power") || s->GetReal("collisions/p_core") ||
        s->GetReal("collisions/cooling_rate") || !(lnL>0) ||
        s->GetInteger("eqsys/n_i/ionization")!=OC::EQTERM_IONIZATION_MODE_KINETIC)
        throw SettingsException("Kinetic losses require one cylindrical p,xi surface, nonlinear solver, partially screened collisions, kinetic ionization and exclusive radiation.");
    if (full) {
        bool transport=s->GetInteger("eqsys/f_hot/transport/type")!=OC::EQTERM_TRANSPORT_NONE ||
            (upper && s->GetInteger("eqsys/f_re/transport/type")!=OC::EQTERM_TRANSPORT_NONE);
        const auto src=s->GetInteger("eqsys/f_hot/particleSource");
        if (ee!=OC::KINETIC_EE_BK || !s->GetBool("collisions/bk_ions") ||
            (!transport && src!=OC::EQTERM_PARTICLE_SOURCE_ZERO) ||
            (transport && (src!=OC::EQTERM_PARTICLE_SOURCE_IMPLICIT ||
             s->GetInteger("eqsys/f_hot/particleSourceShape")!=OC::EQTERM_PARTICLE_SOURCE_SHAPE_DELTA)))
            throw SettingsException("Full BK supplies reaction electrons. Disable S_particle for closed runs, or use implicit delta return for radial escape.");
    } else if (s->GetInteger("eqsys/T_cold/type")!=OC::UQTY_T_COLD_SELF_CONSISTENT ||
               s->GetInteger("collisions/collfreq_mode")!=OC::COLLQTY_COLLISION_FREQUENCY_MODE_SUPERTHERMAL ||
               (ee!=OC::KINETIC_EE_BK_HOT_SELF && ee!=OC::KINETIC_EE_STOCK) ||
               s->GetReal("collisions/kinetic_log")!=lnL)
        throw SettingsException("Use a self-consistent separate bath, SUPERTHERMAL, stock or additive BK and equal prescribed logarithms.");
    auto *h=hot->GetMomentumGrid(0);
    nh=h->GetNp1();
    nx=h->GetNp2();
    if (nx<2 || h->GetP1_f(0)!=0) throw SettingsException("Resolve pitch and include the origin.");
    for (len_t j=0;j<nx;j++) pitch.push_back(h->GetDp2(j)*.5);
    for (auto *g:{hot,upper}) if (g) {
        auto *m=g->GetMomentumGrid(0);
        if (m->GetNp2()!=nx || (g==upper && std::abs(m->GetP1_f(0)-h->GetP1_f(nh))>1e-12))
            throw SettingsException("Kinetic losses require joined grids with identical pitch faces.");
        for (len_t j=0;j<=nx;j++) if (std::abs(h->GetP2_f(j)-m->GetP2_f(j))>1e-12)
            throw SettingsException("Pitch grids differ.");
        blocks.push_back({eq->GetUnknownID(g==hot?OC::UQTY_F_HOT:OC::UQTY_F_RE),p.size()*nx,m->GetNCells()});
        for (len_t i=0;i<m->GetNp1();i++) {
            double pi=m->GetP1(i);
            p.push_back(pi);
            E.push_back(Constants::mc2inEV*pi*pi/(std::hypot(1.,pi)+1));
            weights.push_back(g->GetVp(0,i,0)*m->GetDp1(i)*2/g->GetVpVol(0));
            base.push_back((g==hot?0:nh*nx)+i);
        }
    }
    np=p.size();
    nf=np*nx;
    nz=ions->GetNZ();
    ns=0;
    for (len_t z=0;z<nz;z++) ns+=ions->GetZ(z)+1;
    ni=nf; wi=ni+ns; nc=wi+(recoil?nz:0); tc=nc+1;
    blocks.push_back({eq->GetUnknownID(OC::UQTY_ION_SPECIES),ni,ns});
    if (recoil) blocks.push_back({eq->GetUnknownID(OC::UQTY_WI_ENER),wi,nz});
    if (!full) blocks.push_back({eq->GetUnknownID(OC::UQTY_N_COLD),nc,1});
    blocks.push_back({eq->GetUnknownID(OC::UQTY_T_COLD),tc,1});
    if (upper) blocks.push_back({eq->GetUnknownID(OC::UQTY_N_RE),tc+1,1});
    state.resize(tc+1+(upper!=nullptr));
    for (len_t z=0;z<nz;z++) if (ions->IsTritium(z))
        throw SettingsException("Kinetic losses have no tritium data.");
    ionRate.resize(ns); recRate.resize(ns);
    linePower.resize(ns); continuumPower.resize(ns); recoilPower.resize(nz);
    if (bathRecoil) bathRecoilPower.resize(nz);
    read(s->GetString("collisions/loss_table"));
}

// Interpolate in kinetic energy once, then in log density at each residual.
void KineticLosses::read(const std::string &name) {
    std::ifstream in(name);
    std::string magic;
    len_t nd=0,nr=0;
    if (!(in>>magic>>nd>>nr) || magic!="BKLOSS1" || nd<2 || nd>100 || nr!=11)
        throw SettingsException("Invalid kinetic loss table '%s'.",name.c_str());
    auto number=[&](){
        double x;
        if (!(in>>x) || !std::isfinite(x) || x<0) throw SettingsException("Invalid kinetic loss table value.");
        return x;
    };
    for (len_t i=0;i<nd;i++) {
        double n=number();
        if (n<=0 || (i && n<=density.back())) throw SettingsException("Invalid density knots.");
        density.push_back(n);
    }
    NIST nist;
    for (len_t t=0;t<nr;t++) {
        len_t Z,q,count,n;
        double I,d;
        if (!(in>>Z>>q>>I>>d>>count>>n) || Z!=(t?10u:1u) || q!=(t?t-1:0) ||
            !count || n<2 || n>100000 || !(d>0) || std::abs(I-nist.GetIonizationEnergy(Z,q))>1e-4)
            throw SettingsException("Invalid kinetic loss charge state or NIST energy.");
        using Row=std::array<double,21>;
        std::vector<Row> grid(n);
        for (auto &row:grid) for (auto &x:row) x=number();
        for (len_t i=1;i<n;i++) if (grid[i][0]<=grid[i-1][0])
            throw SettingsException("Invalid energy knots.");
        std::vector<Rates> fit(n*nd);
        for (auto &row:fit) for (auto &x:row) x=number();
        if (E.front()<grid.front()[0] || E.back()>grid.back()[0])
            throw SettingsException("Momentum grid extends outside the collision data.");
        for (len_t z=0;z<nz;z++) if (ions->GetZ(z)==Z) {
            Reaction r{};
            r.species=z; r.index=ions->GetIndex(z,q); r.Z=Z; r.q=q; r.I=I; r.threshold=d;
            r.data.resize(nd*np); r.secondary.resize(np); r.probability.resize(np);
            for (len_t i=0,k=1;i<np;i++) {
                while (grid[k][0]<E[i]) k++;
                double b=(E[i]-grid[k-1][0])/(grid[k][0]-grid[k-1][0]);
                auto value=[&](len_t j){return (1-b)*grid[k-1][j]+b*grid[k][j];};
                r.line.push_back(value(1)); r.ionization.push_back(value(2));
                r.excitation.push_back(value(3)); r.born.push_back(value(4));
                double sum=0;
                for (len_t j=0;j<8;j++) {
                    r.secondary[i][j]=value(5+j);
                    sum+=r.probability[i][j]=value(13+j);
                }
                if (std::abs(sum-1)>1e-7) throw SettingsException("Unnormalized secondary spectrum.");
                for (auto &x:r.probability[i]) x/=sum;
                for (len_t l=0;l<nd;l++) for (len_t j=0;j<4;j++)
                    r.data[l*np+i][j]=(1-b)*fit[l*n+k-1][j]+b*fit[l*n+k][j];
            }
            reactions.push_back(std::move(r));
        }
    }
    if (reactions.size()+nz!=ns) throw SettingsException("Only dynamic H, D and Ne are supported.");
}

void KineticLosses::update(FVM::UnknownQuantityHandler *u) {
    bool changed=!ready;
    for (const auto &b:blocks) {
        const auto *x=u->GetUnknownData(b.id);
        changed=changed || !std::equal(x,x+b.count,state.begin()+b.off);
        std::copy(x,x+b.count,state.begin()+b.off);
    }
    if (changed) {
        jac.clear();
        evaluate(state,rhs,true);
        ready=true;
        differentiated=false;
    }
}

// Compare a converged candidate with the previous accepted state. The
// kinetic temperature used for the atomic targets is a pressure moment.
// The quench diagnostic uses all electron kinetic energy on both grids.
std::array<double,5> KineticLosses::quenchChanges(
    FVM::UnknownQuantityHandler *u,double dt,double &initialEnergy
) {
    update(u);
    Vec prev(state.size());
    for (const auto &b:blocks)
        std::copy_n(u->GetUnknownDataPrevious(b.id),b.count,prev.begin()+b.off);
    auto moments=[&](const Vec &x) {
        double n=0,w=full?0:1.5*x[nc]*x[tc];
        for (len_t z=0;z<nz;z++) for (len_t q=1;q<=ions->GetZ(z);q++)
            n+=q*x[ni+ions->GetIndex(z,q)];
        for (len_t i=0;i<np;i++) for (len_t j=0;j<nx;j++)
            w+=E[i]*weights[i]*pitch[j]*x[base[i]+j*(i<nh?nh:np-nh)];
        if (!(n>0 && w>0 && x[tc]>0 && std::isfinite(n+w+x[tc])))
            throw FVM::FVMException("Invalid kinetic quench electron moments.");
        return std::array<double,2>{n,w*Constants::ec};
    };
    const auto old=moments(prev), now=moments(state);
    if (now[0]<density.front() || now[0]>density.back() || state[tc]<.2001 || state[tc]>1.e4)
        throw FVM::FVMException("Quench state outside atomic table domain (n=%.8g m^-3, T=%.8g eV).",now[0],state[tc]);
    if (!initialEnergy) initialEnergy=old[1];
    double tv=0;
    for (len_t z=0;z<nz;z++) {
        const len_t a=ni+ions->GetIndex(z,0),b=a+ions->GetZ(z)+1;
        double N0=std::accumulate(prev.begin()+a,prev.begin()+b,0.);
        double N1=std::accumulate(state.begin()+a,state.begin()+b,0.);
        if (N0==0 && N1==0) continue;
        if (!(N0>0 && N1>0)) throw FVM::FVMException("Invalid quench species inventory.");
        double change=0;
        for (len_t j=a;j<b;j++) change+=std::abs(state[j]/N1-prev[j]/N0);
        tv=std::max(tv,.5*change);
    }
    double photons=dt*(power[LINE]+power[REC]+power[FF])/initialEnergy;
    if (!std::isfinite(photons)) throw FVM::FVMException("Invalid photon power.");
    double dn=std::abs(now[0]/old[0]-1);
    double dT=std::abs((now[1]/old[1])/(now[0]/old[0])-1);
    // In the disjoint model a small bath can change by order unity while
    // total moments hardly move. Protect the actual atomic bath as well.
    if (!full) {
        if (!(state[nc]>0 && prev[nc]>0))
            throw FVM::FVMException("A kinetic quench requires a positive separate bath.");
        dn=std::max(dn,std::abs(state[nc]/prev[nc]-1));
        dT=std::max(dT,std::abs(state[tc]/prev[tc]-1));
    }
    return {dn,std::abs(now[1]/old[1]-1),dT,tv,5*std::abs(photons)};
}

void KineticLosses::residual(len_t id,double *v) const {
    for (const auto &b:blocks) if (b.id==id)
        for (len_t k=0;k<b.count;k++) v[k]+=rhs[b.off+k];
}

void KineticLosses::differentiate() {
    // At fixed plasma state the kinetic columns are exact. All reaction
    // coefficients share the same two independent arguments n_e and T.
    // Difference each of those once. The remaining ion-population
    // derivatives are unit-target responses, including secondary births.
    Vec trial=state,plus,minus;
    auto put=[&](len_t col,const Vec &v) {
        for (len_t i=0;i<v.size();i++) if (v[i]) jac.push_back({i,col,v[i]});
    };
    auto derivative=[&](len_t col,double h,len_t unit=0) {
        trial[col]=state[col]+h;
        evaluate(trial,plus,false,0,unit);
        trial[col]=state[col]-h;
        evaluate(trial,minus,false,0,unit);
        trial[col]=state[col];
        Vec response(state.size());
        for (len_t i=0;i<state.size();i++) response[i]=(plus[i]-minus[i])/(2*h);
        return response;
    };
    put(tc,derivative(tc,1.e-5*std::max(.1,std::abs(state[tc]))));
    if (!full) put(nc,derivative(nc,1.e-5*std::max(1.e17,std::abs(state[nc]))));
    double n=0;
    for (len_t z=0;z<nz;z++) for (len_t q=1;q<=ions->GetZ(z);q++)
        n+=q*state[ni+ions->GetIndex(z,q)];
    const double h=1.e-5*std::max(n,1.e17);
    evaluate(state,plus,false,h);
    evaluate(state,minus,false,-h);
    Vec dn(state.size());
    for (len_t i=0;i<state.size();i++) dn[i]=(plus[i]-minus[i])/(2*h);
    for (len_t z=0;z<nz;z++) {
        Vec dW(state.size());
        double energyPerIon=0;
        if (recoil) {
            double N=0;
            for (len_t q=0;q<=ions->GetZ(z);q++) N+=state[ni+ions->GetIndex(z,q)];
            const auto j=wi+z;
            dW=derivative(j,1.e-5*std::max(std::abs(state[j]),1.e-10),j);
            put(j,dW);
            if (N>0) energyPerIon=state[j]/N;
        }
        for (len_t q=0;q<=ions->GetZ(z);q++) {
            len_t j=ni+ions->GetIndex(z,q);
            Vec direct;
            evaluate(state,direct,false,0,j);
            // dT_i/dn_iq at fixed W_i is -(W_i/N_i) dT_i/dW_i.
            for (len_t i=0;i<direct.size();i++)
                direct[i]+=q*dn[i]-energyPerIon*dW[i];
            put(j,direct);
        }
    }
    differentiated=true;
}

bool KineticLosses::matrix(len_t row,len_t col,FVM::Matrix *m) {
    const Block *r=nullptr,*c=nullptr;
    for (const auto &b:blocks) {
        if (b.id==row) r=&b;
        if (b.id==col) c=&b;
    }
    if (!c || !r) return false;
    if (!differentiated) differentiate();
    for (const auto &x:jac)
        if (x.row>=r->off && x.row<r->off+r->count && x.col>=c->off && x.col<c->off+c->count)
            m->SetElement(x.row-r->off,x.col-c->off,x.value);
    return true;
}

// All local powers below use kinetic eV. One multiplication by e converts
// to joules at the fluid boundary. Kinetic residuals use +df/dt, while
// DREAM's transient ion rows use -dn/dt and -dW/dt.
void KineticLosses::evaluate(const Vec &x,Vec &out,bool record,double densityShift,len_t unitColumn) {
    // A unit population column isolates the explicit target at fixed
    // density and ion temperatures. A heat column requires recoil alone.
    const bool targetColumn=unitColumn>=ni && unitColumn<wi;
    const bool heatColumn=unitColumn>=wi;
    const bool project=mode==1 || mode==4;
    const bool jump=mode==2 || mode==4;
    const double e=Constants::ec,mc=Constants::mc2inEV;
    double ne=densityShift;
    for (len_t z=0;z<nz;z++) for (len_t q=1;q<=ions->GetZ(z);q++)
        ne+=q*x[ni+ions->GetIndex(z,q)];
    const double T=std::clamp(x[tc],.2001,10000.),n=std::clamp(ne,density.front(),density.back());
    // Use the same trial density and temperature as the BK logarithm.
    // A numerical ion or temperature column must perturb this factor too.
    const double logL=thermalLog?14.9-.5*std::log(std::max(ne,1.)/1e20)
        +std::log(std::max(x[tc],1.e-6)/1e3):lnL;
    const double G=4*M_PI*Constants::r0*Constants::r0*Constants::c*logL;
    const len_t l=std::clamp<len_t>(std::upper_bound(density.begin(),density.end(),n)-density.begin(),1,density.size()-1);
    const double u=std::log(n/density[l-1])/std::log(density[l]/density[l-1]);
    out.assign(x.size(),0);
    if (record) {
        power.fill(0);
        thermalBudget.fill(0);
        std::fill(linePower.begin(),linePower.end(),0);
        std::fill(continuumPower.begin(),continuumPower.end(),0);
        std::fill(recoilPower.begin(),recoilPower.end(),0);
        std::fill(bathRecoilPower.begin(),bathRecoilPower.end(),0);
        stopping.assign(nf,0);
        std::fill(ionRate.begin(),ionRate.end(),0);
        std::fill(recRate.begin(),recRate.end(),0);
    }
    // Kinetic transfers preserve incident pitch, except isotropic births.
    // Matrices act on cell inventories and are mapped to native f at the end.
    Vec primary(np*np),birth(np*np),fluid((x.size()-nf)*np),thermal(np),particles(np);
    auto index=[&](len_t i,len_t j){return base[i]+j*(i<nh?nh:np-nh);};
    for (len_t i=0;i<np;i++) {
        thermal[i]=weights[i]*std::exp(-(E[i]-E.front())/T);
        for (len_t j=0;j<nx;j++) particles[i]+=weights[i]*pitch[j]*x[index(i,j)];
    }
    double norm=std::accumulate(thermal.begin(),thermal.end(),0.);
    for (auto &v:thermal) v/=norm;
    auto move=[&](len_t i,len_t k,double coeff) {
        primary[i*np+i]+=coeff;
        primary[i*np+k]-=coeff;
    };
    auto drag=[&](len_t i,double P,double targets) {
        // Choose the donor from the signed work per target. This keeps
        // the response linear even for an unpopulated charge state.
        if (P>0 && i) move(i,i-1,targets*P/(E[i]-E[i-1]));
        else if (P<0 && i+1<np) move(i,i+1,-targets*P/(E[i+1]-E[i]));
    };
    auto deposit=[&](Vec &a,len_t from,double energy,double rate) {
        auto it=std::lower_bound(E.begin(),E.end(),energy);
        len_t k=std::clamp<len_t>(it-E.begin(),1,np-1);
        double b=std::clamp((energy-E[k-1])/(E[k]-E[k-1]),0.,1.);
        a[from*np+k-1]-=rate*(1-b);
        a[from*np+k]-=rate*b;
    };
    auto source=[&](len_t row,len_t i,double v){fluid[(row-nf)*np+i]+=v;};
    std::vector<Rates> rates(np);
    Vec taper(np),freeFree(np);
    if (!heatColumn) for (const auto &r:reactions) {
        const len_t a=r.index;
        const double lower=targetColumn?double(unitColumn==ni+a):x[ni+a];
        const double upper=targetColumn?double(unitColumn==ni+a+1):x[ni+a+1];
        if (targetColumn && !lower && !upper) continue;
        Rates soft{},hard{};
        double ffSoft=0,ffFast=0;
        // ADF11 recombination includes density-dependent processes. Its
        // narrow low-energy inverse can be entirely between mesh points.
        // Use a smooth 1/v capture prior there and the independently
        // integrated Born spectrum as the free-free shape.
        const double edgeWidth=std::min(T,8000.);
        for (len_t i=0;i<np;i++) {
            auto &k=rates[i];
            for (len_t j=0;j<4;j++) k[j]=(1-u)*r.data[(l-1)*np+i][j]+u*r.data[l*np+i][j];
            if (!project) {k[0]=r.line[i]; k[1]=r.ionization[i];}
            if (E[i]<r.threshold+E[0]) k[0]=0;
            if (E[i]<r.I+2*E[0]) k[1]=0;
            // Leave fast electrons unchanged. Apply only a local thermal
            // correction to the Maxwellian moment of the tabulated shape.
            double y=std::clamp((E[i]-r.I-12*edgeWidth)/(12*edgeWidth),0.,1.);
            taper[i]=1-y*y*(3-2*y);
            k[2]=1/std::sqrt(E[i]+.01);
            k[3]=k[2]*(r.I+E[i]);
            ffSoft+=thermal[i]*taper[i]*r.born[i];
            ffFast+=thermal[i]*(1-taper[i])*r.born[i];
            for (len_t j=0;j<4;j++) {
                soft[j]+=thermal[i]*taper[i]*k[j];
                hard[j]+=thermal[i]*(1-taper[i])*k[j];
            }
        }
        const len_t A=r.Z==1?(ions->IsHydrogen(r.species)?1:2):0;
        Rates target{adas->GetPLT(r.Z,A)->Eval(r.q,n,T)/e,adas->GetSCD(r.Z,A)->Eval(r.q,n,T),
                     adas->GetACD(r.Z,A)->Eval(r.q+1,n,T),adas->GetPRB(r.Z,A)->Eval(r.q+1,n,T)/e};
        if (opaque && r.Z==1) {
            AMJUEL amjuel;
            target[1]=amjuel.getIonizLyOpaque(0,n,T);
            // AMJUEL's first loss includes binding. Recombination photons
            // exclude bremsstrahlung. Follow DREAM's fluid convention.
            target[0]=std::max(0.,amjuel.getIonizLossLyOpaque(0,n,T)/e-r.I*target[1]);
            target[2]=amjuel.getRecLyOpaque(1,n,T);
            target[3]=amjuel.getRecRadLyOpaque(1,n,T)/e+ffSoft+ffFast;
        }
        // A positive effective rate need not admit a temperature-independent
        // inverse. Above the safe rescaling range add the missing moment on
        // a smooth thresholded shape restricted to the same thermal window.
        Rates factor{1,1,1,1}, extra{};
        const double ffFraction=ffSoft>0?std::clamp((target[3]-ffFast)/ffSoft,0.,1.):0.;
        hard[2]=0;
        hard[3]=ffFast+ffFraction*ffSoft;
        auto support=[&](len_t j,len_t i) {
            double threshold=j==0?r.threshold+E[0]:r.I+2*E[0];
            return taper[i]*std::max(0.,1-threshold/E[i]);
        };
        for (len_t j=project?0:2;j<4;j++) {
            double deficit=std::max(0.,target[j]-hard[j]);
            if (soft[j]>0) factor[j]=deficit/soft[j];
            if (j<2 && target[j]<=(j==0?1e-22:1e-28)) {
                // A small target forbids amplifying a vanishing tail.
                // It must still suppress a large prior (e.g. low-energy
                // Ne+ fine structure below 1 eV).
                factor[j]=soft[j]>0?std::min(1.,deficit/soft[j]):0.;
                continue;
            }
            double recovered=0;
            if (j<2 && deficit>100*soft[j]) {
                factor[j]=100;
                double available=0;
                for (len_t i=0;i<np;i++) available+=thermal[i]*support(j,i);
                // Tiny effective ADF11 floors far below threshold must
                // never be divided by an exponentially small population.
                // Resolve only thermally populated support and bound the
                // added coefficient. This is a closure uncertainty, not a
                // measured cross section. Report a missed moment below.
                if (available>1e-10) {
                    double peak=0;
                    for (const auto &k:rates) peak=std::max(peak,k[j]);
                    extra[j]=std::min(1000*peak,(deficit-100*soft[j])/available);
                    recovered=extra[j]*available;
                }
            }
            if (record && target[j]>(j==0 || j==3?1e-22:1e-28))
                power[THERMAL_ERROR]=std::max(power[THERMAL_ERROR],std::abs((soft[j]*factor[j]+hard[j]+recovered)/target[j]-1));
        }
        for (len_t i=0;i<np;i++) {
            Rates k=rates[i];
            for (len_t j=0;j<2;j++)
                k[j]=k[j]*((1-taper[i])+factor[j]*taper[i])+extra[j]*support(j,i);
            k[2]*=factor[2]*taper[i];
            freeFree[i]=r.born[i]*(1+(ffFraction-1)*taper[i]);
            k[3]*=factor[3]*taper[i];
            rates[i]=k;
        }
        // The lowest finite-volume state can lose an electron but cannot
        // supply additional kinetic energy. Shift the inaccessible photon
        // coefficient to the first interior face, preserving its Maxwellian
        // moment. This change uses no normalization of the evolving f.
        const double excess=std::max(0.,rates[0][3]-(r.I+E[0])*rates[0][2]);
        if (thermal[1]<=0 || thermal[0]/thermal[1]>1.e12)
            throw FVM::FVMException("Resolve the low-energy end of the atomic grid.");
        rates[0][3]-=excess;
        rates[1][3]+=excess*thermal[0]/thermal[1];
        freeFree[1]+=freeFree[0]*thermal[0]/thermal[1];
        freeFree[0]=0;
        Rates reconstructed{};
        for (len_t i=0;i<np;i++) {
            Rates k=rates[i];
            k[3]+=freeFree[i];
            if (record) for (len_t j=0;j<4;j++) reconstructed[j]+=thermal[i]*k[j];
            const double L=lower*k[0],ion=lower*k[1],cap=upper*k[2],photons=upper*k[3];
            const double bath=full?0:x[nc]*thermal[i],total=particles[i]+bath;
            source(ni+a,i,cap-ion); source(ni+a+1,i,ion-cap);
            out[ni+a]+=bath*(cap-ion); out[ni+a+1]+=bath*(ion-cap);
            if (!full) out[tc]+=bath*e*(L+r.I*(ion-cap)+photons);
            if (record) {
                linePower[a]+=total*L*e;
                continuumPower[a+1]+=total*photons*e;
                ionRate[a]+=total*ion;
                recRate[a+1]+=total*cap;
                power[LINE]+=total*L*e;
                power[ION]+=total*ion*r.I*e;
                power[CAPTURE]+=total*cap*r.I*e;
                // PRB is inclusive. Only its remaining power belongs to capture.
                const double ff=upper*freeFree[i];
                power[FF]+=total*ff*e;
                power[REC]+=total*(photons-ff)*e;
            }
            if (jump && L!=0) {
                // Use the event-weighted mean excitation energy from the
                // independent shape. On support supplied by projection
                // alone, use the lowest transition energy. Rescale the
                // number of events to give exactly the prescribed work.
                double meanLine=(r.excitation[i]>0 && r.line[i]>0) ?
                    r.line[i]/r.excitation[i] : r.threshold;
                double d=std::min(E[i]-E[0],meanLine);
                primary[i*np+i]+=L/d;
                deposit(primary,i,E[i]-d,L/d);
            } else drag(i,k[0],lower);
            double mean=0;
            if (ion!=0) {
                for (len_t j=0;j<8;j++) {
                    double w=std::clamp(r.secondary[i][j],E.front(),(E[i]-r.I)*.5);
                    double rate=ion*r.probability[i][j];
                    mean+=w*k[1]*r.probability[i][j];
                    if (jump) deposit(primary,i,E[i]-r.I-w,rate);
                    if (full) deposit(birth,i,w,rate);
                }
                if (jump) primary[i*np+i]+=ion;
                else drag(i,r.I*k[1]+mean,lower);
                mean*=lower;
                if (!full) source(tc,i,-e*mean);
            }
            if (record) {
                // Equivalent primary force, including secondary kinetic energy.
                const double nu=(L+r.I*ion+mean)*std::hypot(1.,p[i])/(mc*p[i]*p[i]);
                for (len_t j=0;j<nx;j++) stopping[index(i,j)]+=nu;
            }
            // Removing the captured electron already removes its kinetic
            // energy. The signed remainder includes three-body heating.
            primary[i*np+i]+=cap;
            drag(i,k[3]-(r.I+E[i])*k[2],upper);
        }
        if (record) for (len_t j=0;j<4;j++) {
            const double scale=e*ne*std::abs(j<2?lower:upper)*((j==1 || j==2)?r.I:1.);
            thermalBudget[j]+=scale*std::abs(target[j]-reconstructed[j]);
            thermalBudget[4+j]+=scale*target[j];
        }
    }
    if (!full && !unitColumn) {
        // Cold-target v^-2 drag on the disjoint hot population. Use the
        // identical face work in the bath, including the origin outflow.
        double face=0;
        for (len_t i=0;i<np;i++) {
            double rate=4*M_PI*G*x[nc]*(1+face*face)/weights[i];
            double work=rate*(E[i]-(i?E[i-1]:0))*e;
            if (i) move(i,i-1,rate);
            else primary[0]+=rate;
            source(tc,i,-work);
            if (record) power[HOT_COLD]+=work*particles[i];
            face=2*p[i]-face;
        }
    }
    // Leading heavy-ion recoil with the Einstein partner at the species
    // temperature. The two directions obey discrete detailed balance.
    if (recoil) for (len_t z=0;z<nz;z++) {
        if (heatColumn && unitColumn!=wi+z) continue;
        double nZ=0,nZ2=0;
        for (len_t q=0;q<=ions->GetZ(z);q++) {
            const len_t j=ni+ions->GetIndex(z,q);
            nZ+=x[j];
            nZ2+=(targetColumn?double(unitColumn==j):x[j])*q*q;
        }
        if (!(nZ>0) || nZ2==0) continue;
        double Ti=std::max(1e-5,x[wi+z]/(1.5*e*nZ));
        double pref=G*nZ2*Constants::me/ions->GetIonSpeciesMass(z)*mc;
        for (len_t i=1;i<np;i++) {
            double d=E[i]-E[i-1],s=.5*(p[i]+p[i-1]);
            double down=fittedRecoil ? pref/mc*ElectronIonRecoil::downward(
                E[i-1],E[i],weights[i],Ti,T,mc,ions->GetIonSpeciesMass(z)/Constants::me,i==1) :
                pref*std::hypot(1.,s)/s/d/(-std::expm1(-d/Ti));
            double up=down*weights[i]/weights[i-1]*std::exp(-d/Ti);
            move(i,i-1,down); move(i-1,i,up);
            source(wi+z,i,e*d*down); source(wi+z,i-1,-e*d*up);
            // The disjoint bath contributes a discrete Maxwellian on
            // the same faces. Put the identical power into +dW_c/dt
            // and -dW_i/dt rows. No bath electrons enter the hot grid.
            double bathHeat=0;
            if (bathRecoil) {
                bathHeat=e*d*x[nc]*(down*thermal[i]-up*thermal[i-1]);
                out[tc]+=bathHeat;
                out[wi+z]+=bathHeat;
            }
            if (record) {
                const double Q=e*d*(down*particles[i]-up*particles[i-1])+bathHeat;
                power[ION_HEAT]+=Q;
                recoilPower[z]+=Q;
                if (bathRecoil) bathRecoilPower[z]+=bathHeat;
            }
        }
    }
    auto apply=[&](len_t r,len_t col,double v){
        out[r]+=v*x[col];
        if (record) jac.push_back({r,col,v});
    };
    for (len_t i=0;i<np;i++) {
        for (len_t k=0;k<np;k++) {
            double a=primary[i*np+k],b=birth[i*np+k];
            if (!a && !b) continue;
            // n_re evolves a separate receiver inventory.
            if (k>=nh) source(tc+1,i,a+b);
            if (record) {
                power[MOMENT]+=e*E[k]*(a+b)*particles[i];
                if (k>=nh) power[INTERFACE]-=(a+b)*particles[i];
            }
            for (len_t j=0;j<nx;j++) {
                if (a) apply(index(k,j),index(i,j),a*weights[i]/weights[k]);
                if (b) for (len_t l=0;l<nx;l++)
                    apply(index(k,l),index(i,j),b*weights[i]/weights[k]*pitch[j]);
            }
        }
        for (len_t k=nf;k<x.size();k++) if (double v=fluid[(k-nf)*np+i])
            for (len_t j=0;j<nx;j++) apply(k,index(i,j),v*weights[i]*pitch[j]);
    }
}
