#include "DREAM/Equations/Kinetic/BraamsKarneyTerm.hpp"
#include "BraamsKarneyProfile.hpp"
#include "DREAM/Constants.hpp"
#include "DREAM/EquationSystem.hpp"
#include "DREAM/Settings/Settings.hpp"
#include "FVM/Equation/BoundaryConditions/PXiExternalLoss.hpp"
#include <algorithm>
#include <cstring>
using namespace DREAM;

namespace {
    using Vector=BraamsKarney::Vector;
    Vector faces(FVM::Grid *g,len_t ir,bool pitch) {
        auto *m=g->GetMomentumGrid(ir);
        const auto *f=pitch?m->GetP2_f():m->GetP1_f();
        return Vector(f,f+(pitch?m->GetNp2():m->GetNp1())+1);
    }
    void appendVolumes(Vector &v,FVM::Grid *g,len_t ir) {
        auto *m=g->GetMomentumGrid(ir);
        for (len_t j=0;j<m->GetNp2();j++) for (len_t i=0;i<m->GetNp1();i++)
            v.push_back(g->GetVp(ir,i,j)*m->GetDp1(i)*m->GetDp2(j)/(2*M_PI*g->GetVpVol(ir)));
    }
    int pitchCell(const Vector &faces,double x) {
        return std::clamp<int>(std::upper_bound(faces.begin(),faces.end(),x)-faces.begin()-1,0,faces.size()-2);
    }
}

BKSurface::BKSurface(EquationSystem *eq,Settings *s,len_t ir,len_t hOff,len_t rOff)
    : hot(eq->GetHotTailGrid()),runaway(eq->GetRunawayGrid()),
      ions(s->GetInteger("collisions/kinetic_ee")!=OptionConstants::KINETIC_EE_BK_HOT_SELF && s->GetBool("collisions/bk_ions")?eq->GetHotTailCollisionHandler():nullptr),
      hotId(eq->GetUnknownID(OptionConstants::UQTY_F_HOT)),
      reId(runaway?eq->GetUnknownID(OptionConstants::UQTY_F_RE):hotId),ir(ir),hotOffset(hOff),reOffset(rOff),split(hot->GetMomentumGrid(ir)->GetNCells()),
      logLambda(s->GetReal("collisions/bk_log")),
      referenceTemperature(s->GetReal("collisions/bk_reference_T")),
      fittedFlux(s->GetBool("collisions/bk_fitted_flux")),
      followBulk(s->GetBool("collisions/bk_reference_bulk")),
      atomicPower(eq->losses || s->GetBool("eqsys/T_cold/kinetic_atomic_power")),
      kineticTemperature(s->GetInteger("eqsys/T_cold/type")==OptionConstants::UQTY_T_COLD_KINETIC),
      thermalLog(s->GetBool("collisions/loss_thermal_log") || s->GetBool("collisions/bk_thermal_log")) {
    prescribedReference=s->GetInteger("collisions/bk_prescribed_reference");
    const bool prescribedLogAllowed = prescribedReference && runaway && hot->GetNr()==1 &&
        s->GetInteger("radialgrid/type")==OptionConstants::RADIALGRID_TYPE_CYLINDRICAL &&
        !s->GetReal("collisions/p_core");
    if (s->GetBool("collisions/bk_thermal_log") && (!ions || eq->losses ||
        (s->GetInteger("collisions/kinetic_ee")!=OptionConstants::KINETIC_EE_BK && !prescribedLogAllowed) ||
        s->GetInteger("collisions/collfreq_mode")!=OptionConstants::COLLQTY_COLLISION_FREQUENCY_MODE_FULL ||
        s->GetInteger("collisions/lnlambda")!=OptionConstants::COLLQTY_LNLAMBDA_THERMAL ||
        s->GetReal("collisions/kinetic_log")!=0 ||
        s->GetInteger("eqsys/T_cold/type")!=OptionConstants::UQTY_T_COLD_EQN_PRESCRIBED))
        throw SettingsException("Thermal BK logarithm requires prescribed temperature, FULL BK or its prescribed cylindrical reference with ions, thermal log and no kinetic losses.");
    if (prescribedReference && (prescribedReference<1 || prescribedReference>2 || followBulk || !fittedFlux ||
        s->GetInteger("collisions/kinetic_ee")!=OptionConstants::KINETIC_EE_BK_LINEARIZED ||
        s->GetInteger("eqsys/T_cold/type")!=OptionConstants::UQTY_T_COLD_EQN_PRESCRIBED ||
        s->GetInteger("eqsys/n_cold/type")!=OptionConstants::UQTY_N_COLD_EQN_PRESCRIBED ||
        hot->GetRadialGrid()->GetBmin(ir)!=hot->GetRadialGrid()->GetBmax(ir)))
        throw SettingsException("Prescribed BK reference requires a cylindrical fitted tangent and prescribed n_cold and T_cold.");
    if (followBulk && (s->GetInteger("eqsys/T_cold/type")!=OptionConstants::UQTY_T_COLD_KINETIC ||
                      s->GetInteger("collisions/kinetic_ee")!=OptionConstants::KINETIC_EE_BK_LINEARIZED))
        throw SettingsException("A following BK tangent requires the kinetic bulk temperature and linearized BK.");
    Vector pf=faces(hot,ir,false), hotPitch=faces(hot,ir,true), rePitch, edges=hotPitch;
    appendVolumes(volume,hot,ir);
    if (runaway) {
        const auto upper=faces(runaway,ir,false);
        if (std::abs(upper.front()-pf.back())>1e-12*pf.back())
            throw SettingsException("BK hot and runaway momentum grids must share their boundary.");
        pf.insert(pf.end(),upper.begin()+1,upper.end());
        rePitch=faces(runaway,ir,true);
        if (prescribedReference && rePitch!=hotPitch)
            throw SettingsException("Prescribed BK reference needs matching pitch faces.");
        edges.insert(edges.end(),rePitch.begin(),rePitch.end());
        appendVolumes(volume,runaway,ir);
    }
    if (pf.front()!=0) throw SettingsException("The BK domain must include the origin.");
    if (pf.size()<6) throw SettingsException("BK requires at least five combined momentum cells.");
    std::sort(edges.begin(),edges.end());
    edges.erase(std::unique(edges.begin(),edges.end(),[](double a,double b){return std::abs(a-b)<1e-13;}),edges.end());
    const int modes=s->GetInteger("collisions/bk_modes");
    auto *rg=hot->GetRadialGrid();
    bool cylinder=rg->GetBmin(ir)==rg->GetBmax(ir);
    const int nq=cylinder?1:s->GetInteger("collisions/bk_orbits");
    if (nq<1) throw SettingsException("BK poloidal quadrature requires at least one point.");
    auto *avg=rg->GetFluxSurfaceAverager();
    double norm=0;
    for (int k=0;k<nq;k++) {
        const double theta=2*M_PI*(k+.5)/nq;
        const auto fg=FVM::FLUXGRIDTYPE_DISTRIBUTION;
        const double ratio=cylinder?1:avg->BAtTheta(ir,theta,fg)/rg->GetBmin(ir);
        const double weight=cylinder?1:avg->JacobianAtTheta(ir,theta,fg);
        Vector local;
        if (cylinder) local=edges;
        else {
            local.push_back(-1);
            for (auto x0:edges) {
                const double q=1-(1-x0*x0)*ratio;
                if (q>0 && std::abs(x0)<1)
                    local.push_back(std::copysign(std::sqrt(q),x0));
            }
            local.push_back(0);
            local.push_back(1);
            std::sort(local.begin(),local.end());
            local.erase(std::unique(local.begin(),local.end()),local.end());
        }
        if (local.size()<4) throw SettingsException("BK local pitch grid is unresolved at a poloidal node.");
        orbits.push_back({BraamsKarney(pf,local,std::min<int>(modes,local.size()-1)),weight,{},{},{}});
        auto &o=orbits.back();
        if (!runaway && s->GetInteger("collisions/kinetic_ee")==OptionConstants::KINETIC_EE_BK_HOT_SELF) {
            if (s->GetInteger("eqsys/f_hot/boundarycondition")!=FVM::BC::PXiExternalLoss::BC_F_0)
                throw SettingsException("Single-grid suprathermal BK requires the absorbing BC_F_0 outer face.");
            // The fitted kinetic-loss closure uses a closed BK domain,
            // also when both parts of the distribution share one grid.
            if (!eq->losses || !fittedFlux) o.kernel.SetAbsorbingOuterFace();
        }
        if (fittedFlux) o.kernel.PrepareFittedFlux();
        norm+=weight;
        if (s->GetInteger("collisions/kinetic_ee")==OptionConstants::KINETIC_EE_BK_LINEARIZED) {
            double n=s->GetReal("collisions/bk_reference_n"), T=s->GetReal("collisions/bk_reference_T");
            if (!(std::isfinite(n) && n>0 && std::isfinite(T) && T>0)) throw SettingsException("Invalid reference Juttner distribution.");
            for (size_t j=0;j<o.kernel.Pitch().size();j++) for (double p:o.kernel.Momentum())
                o.reference.push_back(Constants::RelativisticMaxwellian(p,n,T));
            o.referenceFlux=fittedFlux ? o.kernel.FittedFlux(o.reference.data(),logLambda,T/Constants::mc2inEV) : o.kernel.Flux(o.reference.data(),logLambda);
        }
        for (double x:o.kernel.Pitch()) for (int i=0;i<(int)pf.size()-1;i++) {
            const bool upper=i>=(int)hot->GetNp1(ir);
            auto *g=upper?runaway:hot;
            const auto &native=upper?rePitch:hotPitch;
            const int np=g->GetNp1(ir), nxi=g->GetNp2(ir);
            // Each local pitch interval is the image of an accessible
            // reference-pitch interval. Particle flux integrated over it
            // already includes the pitch Jacobian (d xi/d xi0).
            double x0=cylinder?x:std::copysign(std::sqrt(std::max(0.,1-(1-x*x)/ratio)),x);
            int j=pitchCell(native,x0);
            if (g->IsNegativePitchTrappedIgnorableCell(ir,j)) { x0=-x0; j=pitchCell(native,x0); }
            const double centre=g->GetMomentumGrid(ir)->GetP2(j);
            int near=std::clamp(j+(x0>centre?1:-1),0,nxi-1);
            if (g->IsNegativePitchTrappedIgnorableCell(ir,near)) near=j;
            double fraction=fittedFlux || near==j?0:(x0-centre)/(g->GetMomentumGrid(ir)->GetP2(near)-centre);
            const int base=upper ? split+i-hot->GetNp1(ir) : i;
            o.samples.push_back({base+j*np,base+near*np,fraction});
        }
    }
    if (fittedFlux && kineticTemperature) {
        const auto np=hot->GetNp1(ir);
        thermalWeight.resize(np);
        for (len_t k=0;k<(len_t)split;k++) thermalWeight[k%np]+=2*M_PI*volume[k];
        for (double p:orbits.front().kernel.Momentum()) {
            const double g=std::hypot(1.,p);
            particleEnergy.push_back(p*p/(g+1));
            particlePressure.push_back(p*p/(3*g));
        }
    }
    for (auto &o:orbits) o.weight/=norm;
    values.resize(volume.size());
    fieldResidual.resize(volume.size());
    hotTransfer.resize(hot->GetNp2(ir));
    if (runaway) reTransfer.resize(runaway->GetNp2(ir));
    rows.resize(volume.size());
}

BKSurface::IonRates BKSurface::EvaluateIonRates(const Orbit &o) const {
    IonRates rates;
    if (!ions) return rates;
    BKProfile::Timer timer(BKProfile::Get().ionRates);
    const auto &p=o.kernel.Momentum(), &pf=o.kernel.MomentumFaces();
    const int np=p.size();
    const auto *settings=ions->GetCollisionQuantitySettings();
    rates.boundDiffusion=settings->collfreq_mode==OptionConstants::COLLQTY_COLLISION_FREQUENCY_MODE_FULL
        && settings->screened_diffusion==OptionConstants::COLLQTY_SCREENED_DIFFUSION_MODE_MAXWELLIAN;
    rates.slowing.resize(np);
    rates.scatter.resize(np);
    for (int i=0;i<np;i++) {
        if (i && !atomicPower) rates.slowing[i]=ions->GetNuS()->evaluateIonAndBoundAtP(ir,pf[i],logLambda);
        rates.scatter[i]=ions->GetNuD()->evaluateIonAndBoundAtP(ir,p[i],logLambda);
    }
    return rates;
}

void BKSurface::AddIons(Orbit &o,std::vector<BraamsKarney::Face>& f,double temperature,const IonRates &rates) {
    if (!ions) return;
    BKProfile::Timer timer(BKProfile::Get().ions);
    const auto &p=o.kernel.Momentum(), &x=o.kernel.Pitch();
    const int np=p.size();
    const auto &pf=o.kernel.MomentumFaces(), &xf=o.kernel.PitchFaces();
    const auto &[boundDiffusion,slowing,scatter]=rates;
    for (auto &face:f) {
        int i=face.right%np,j=face.right/np;
        bool radial=face.right-face.left==1;
        double drag=0,diffusion,spacing,w;
        if (radial) {
            spacing=p[i]-p[i-1];
            w=(p[i]-pf[i])/spacing;
            drag=-pf[i]*slowing[i];
            diffusion=boundDiffusion?slowing[i]*std::hypot(1.,pf[i])*temperature/Constants::mc2inEV:0;
        } else {
            spacing=x[j]-x[j-1];
            w=(x[j]-xf[j])/spacing;
            diffusion=.5*(1-xf[j]*xf[j])*scatter[i];
        }
        double rate=3.759274274473965e-19*logLambda;
        if (fittedFlux) {
            // Positive upwind ion drag and centered ion diffusion share the
            // fitted electron face. Keep the drift separate from stiff diffusion.
            face.stencil[0].second+=(std::max(0.,drag)+diffusion/spacing)/rate;
            face.stencil[1].second+=(std::min(0.,drag)-diffusion/spacing)/rate;
            const long double ion=drag/rate;
            // Opposing drifts contribute to both one-way rates.
            face.common+=diffusion/spacing/rate;
            if ((face.drift>0 && ion<0) || (face.drift<0 && ion>0))
                face.common+=std::min(std::abs(face.drift),std::abs(ion));
            face.drift+=ion;
            continue;
        }
        face.stencil.emplace_back(face.left,(w*drag+diffusion/spacing)/rate);
        face.stencil.emplace_back(face.right,((1-w)*drag-diffusion/spacing)/rate);
    }
}

// Fit a sampled Juttner distribution to the native hot-grid density and
// pressure. This makes the physical pressure closure and the fitted flux agree
// at equilibrium even with a finite cutoff or a cold, graded mesh.
double BKSurface::MatchBulkTemperature(double target,Vector &shape) const {
    auto pressure=[&](double theta) {
        double number=0,moment=0;
        for (size_t i=0;i<thermalWeight.size();i++) {
            double w=thermalWeight[i]*std::exp(-(particleEnergy[i]-particleEnergy[0])/theta);
            number+=w; moment+=w*particlePressure[i];
        }
        return moment/number;
    };
    double low=std::max((particleEnergy[1]-particleEnergy[0])/1000.,1e-16);
    double high=std::max(2*target,2*low);
    while (pressure(high)<target && high<1e7) high*=2;
    if (pressure(high)<target)
        throw FVM::FVMException("No finite-temperature Juttner state matches the bulk pressure at radius %zu.",ir);
    for (int k=0;k<50;k++) {
        double mid=.5*(low+high);
        if (pressure(mid)>target) high=mid;
        else low=mid;
    }
    double theta=.5*(low+high),density=0;
    shape.resize(particleEnergy.size());
    for (size_t i=0;i<shape.size();i++) {
        shape[i]=std::exp(-(particleEnergy[i]-particleEnergy[0])/theta);
        if (i<thermalWeight.size()) density+=thermalWeight[i]*shape[i];
    }
    for (auto &x:shape) x/=density;
    return theta;
}

void BKSurface::Rebuild(FVM::UnknownQuantityHandler *u) {
    BKProfile::Timer timer(BKProfile::Get().rebuild);
    const bool reuse=BKProfile::OptimizationLevel()>=1 && fittedFlux;
    if (thermalLog) {
        logLambda=ions->GetLnLambdaEE()->evaluateLnLambdaT(ir);
        if (!(logLambda>0 && std::isfinite(logLambda)))
            throw FVM::FVMException("Invalid thermal Coulomb log on BK surface.");
    }
    const double temperature=u->GetUnknownData(OptionConstants::UQTY_T_COLD)[ir];
    const auto *fh=u->GetUnknownData(hotId)+hotOffset;
    const auto *fr=runaway ? u->GetUnknownData(reId)+reOffset : nullptr;
    // All orbits share momentum faces. Evaluate the actual ion and bound
    // rates even on a potential cache hit, including any screening changes.
    auto rates=EvaluateIonRates(orbits.front());
    const bool cache=reuse && BKProfile::OptimizationLevel()>=2 &&
        orbits.size()==1 && orbits.front().reference.empty();
    auto identical=[](const Vector& a,const Vector& b) {
        return a.size()==b.size() && (a.empty() || !std::memcmp(a.data(),b.data(),a.size()*sizeof(double)));
    };
    const bool same=cache && cacheValid && temperature==lastTemperature && logLambda==lastLog &&
        !std::memcmp(fh,values.data(),split*sizeof(double)) &&
        (!fr || !std::memcmp(fr,values.data()+split,(volume.size()-split)*sizeof(double))) &&
        rates.boundDiffusion==lastRates.boundDiffusion &&
        identical(rates.slowing,lastRates.slowing) && identical(rates.scatter,lastRates.scatter);
    cacheValid=false; // Also invalidate on a failed or rejected trial.
    if (same) BKProfile::Get().hits++;
    else {
        std::copy_n(fh,split,values.begin());
        if (fr) std::copy_n(fr,volume.size()-split,values.begin()+split);
        for (auto &row:rows) {
            // Fitted two-point faces have fixed connectivity on this surface.
            if (reuse) for (auto &entry:row) entry.second=0.;
            else row.clear();
        }
        boundary.clear();
    }
    fieldResidual.assign(volume.size(),0);
    fieldTransfer=0;
    hotTransfer.assign(hot->GetNp2(ir),0);
    if (runaway) reTransfer.assign(runaway->GetNp2(ir),0);
    auto record=[&](int left,int right,double amount) {
        hotTransfer[left/hot->GetNp1(ir)]+=amount;
        if (right>=split) reTransfer[(right-split)/runaway->GetNp1(ir)]+=amount;
    };
    double bulkTheta=temperature/Constants::mc2inEV;
    Vector bulkReference;
    if (fittedFlux && kineticTemperature && (followBulk || orbits.front().reference.empty()))
        bulkTheta=MatchBulkTemperature(bulkTheta,bulkReference);
    if (followBulk) {
        const double n=hot->IntegralMomentumAtRadius(ir,values.data());
        if (!(temperature>0 && n>0)) throw SettingsException("Invalid kinetic tangent reference on surface %zu.",ir);
        if (bulkReference.empty()) {
            for (double p:orbits.front().kernel.Momentum())
                bulkReference.push_back(Constants::RelativisticMaxwellian(p,n,temperature));
        } else for (auto &v:bulkReference) v*=n;
    }
    const double density=prescribedReference ? u->GetUnknownData(OptionConstants::UQTY_N_COLD)[ir] : 0.;
    if (prescribedReference && (!(density>0) || !(temperature>0)))
        throw SettingsException("Nonpositive prescribed BK reference.");
    for (auto &o:orbits) {
        const double theta=(o.reference.empty() || followBulk || prescribedReference) ? bulkTheta : referenceTemperature/Constants::mc2inEV;
        auto electronFlux=[&](const double *b,const double *ref=nullptr) {
            return fittedFlux ? o.kernel.FittedFlux(b,logLambda,theta,ref,ref?&o.referenceFlux:nullptr) : o.kernel.Flux(b,logLambda);
        };
        if (prescribedReference && (temperature!=cachedTemperature || density!=cachedDensity || logLambda!=cachedLog)) {
            // Use the physical density on this pair of native grids. The cylinder
            // has one orbit and the hot and receiver pitch faces coincide in the pilot.
            Vector shape;
            for (double p:o.kernel.Momentum())
                shape.push_back(std::exp(-p*p/((1+std::hypot(1.,p))*theta)));
            double integral=0;
            for (size_t k=0;k<o.samples.size();k++)
                integral+=2*M_PI*volume[o.samples[k].cell]*shape[k%shape.size()];
            for (size_t k=0;k<o.reference.size();k++)
                o.reference[k]=density*shape[k%shape.size()]/integral;
            o.referenceFlux=electronFlux(o.reference.data());
            cachedTemperature=temperature;
            cachedDensity=density;
            cachedLog=logLambda;
        }
        if (followBulk) {
            for (size_t j=0;j<o.kernel.Pitch().size();j++)
                std::copy(bulkReference.begin(),bulkReference.end(),o.reference.begin()+j*bulkReference.size());
            o.referenceFlux=electronFlux(o.reference.data());
        }
        Vector source;
        auto &b=reuse ? sourceWork : source;
        if (!same) {
            b.clear();
            b.reserve(o.samples.size());
            for (auto s:o.samples) b.push_back((1-s.fraction)*values[s.cell]+s.fraction*values[s.neighbour]);
        }
        std::vector<BraamsKarney::Face> fresh;
        auto &flux=reuse ? fluxWork : fresh;
        if (o.reference.empty()) {
            if (!reuse) flux=electronFlux(b.data());
            else if (!same) o.kernel.FittedFluxInto(flux,b.data(),logLambda,theta);
        }
        else if (prescribedReference==2) flux=o.referenceFlux;
        else {
            // Affine tangent Q(f,F0) + Q(F0,f-F0), including the
            // equilibrium discretization residual and both boundary integrals.
            flux=o.referenceFlux;
            for (size_t i=0;i<b.size();i++) b[i]-=o.reference[i];
            for (const auto &face:electronFlux(b.data(),o.reference.data())) {
                int left=o.samples[face.left].cell,right=o.samples[face.right].cell;
                if (left==right) continue;
                double value=0;
                for (auto [k,v]:face.stencil) value+=v*o.reference[k];
                value*=face.area*o.weight;
                fieldResidual[left]+=value/volume[left];
                fieldResidual[right]-=value/volume[right];
                if (left<split && right>=split) {
                    fieldTransfer+=2*M_PI*value;
                    record(left,right,2*M_PI*value);
                }
            }
        }
        if (!same) AddIons(o,flux,temperature,rates);
        BKProfile::Timer assemblyTimer(BKProfile::Get().assembly);
        for (const auto &face:flux) {
            int left=o.samples[face.left].cell, right=face.right<0?-1:o.samples[face.right].cell;
            if (left==right) continue;
            const bool interface=right<0 || (left<split && right>=split);
            if (fittedFlux) {
                // Evaluate the flux before its divergence. Summing matrix rows
                // first loses the much smaller physical transport in a cold,
                // almost isotropic plasma at the trapped-passing boundary.
                const double net=face.FittedNet(values[left],values[right])*face.area*o.weight;
                fieldResidual[left]+=net/volume[left];
                fieldResidual[right]-=net/volume[right];
                if (interface) {
                    fieldTransfer+=2*M_PI*net;
                    record(left,right,2*M_PI*net);
                }
                // Re-evaluate the residual and transfers on every call.
                // Only the identical sparse matrix is already available.
                if (same) continue;
            }
            for (auto [k,v]:face.stencil) {
                const double amount=v*face.area*o.weight;
                const auto sample=o.samples[k];
                auto add=[&](int col,double value) {
                    rows[left][col]+=value/volume[left];
                    if (right>=0) rows[right][col]-=value/volume[right];
                    if (interface) {
                        boundary[col]+=2*M_PI*value;
                        if (!fittedFlux) record(left,right,2*M_PI*value*values[col]);
                    }
                };
                add(sample.cell,amount*(1-sample.fraction));
                if (sample.fraction!=0) add(sample.neighbour,amount*sample.fraction);
            }
        }
    }
    if (cache) {
        lastTemperature=temperature;
        lastLog=logLambda;
        lastRates=std::move(rates);
        cacheValid=true;
    }
}

void BKSurface::Residual(int row,double *out) const {
    if (row==2) { out[ir]-=Transfer(); return; }
    const int start=row?split:0, end=row?values.size():split;
    for (int i=start;i<end;i++) {
        out[(row?reOffset:hotOffset)+i-start]+=fieldResidual[i];
        if (!fittedFlux) for (auto [k,v]:rows[i]) out[(row?reOffset:hotOffset)+i-start]+=v*values[k];
    }
}

bool BKSurface::MatrixElements(int row,len_t col,FVM::Matrix *mat) const {
    if (col!=hotId && (!runaway || col!=reId)) return false;
    BKProfile::Timer timer(BKProfile::Get().matrix);
    int begin=col==hotId?0:split,end=col==hotId?split:values.size();
    auto add=[&](int i,int k,double v) {if (k>=begin && k<end) mat->SetElement(i+(row==2?ir:row==1?reOffset:hotOffset),k-begin+(col==hotId?hotOffset:reOffset),v);};
    if (row==2) {
        for (auto [k,v]:boundary) add(0,k,-v);
    } else {
        int start=row?split:0,stop=row?values.size():split;
        for (int i=start;i<stop;i++) for (auto [k,v]:rows[i]) add(i-start,k,v);
    }
    return true;
}

double BKSurface::RoundingScale(int row,len_t cell) const {
    if (!fittedFlux) return 0;
    double bound=0.;
    for (const auto &[k,a]:rows[(row?split:0)+cell]) {
        double magnitude=std::abs(values[k]);
        bound+=std::abs(a)*.5*(std::nextafter(magnitude,INFINITY)-magnitude);
    }
    return bound;
}

double BKSurface::Transfer() const {
    if (fittedFlux) return fieldTransfer;
    double flux=fieldTransfer;
    for (auto [k,v]:boundary) flux+=v*values[k];
    return flux;
}
len_t BKSurface::Nonzeros(int row) const {
    return row==2 ? volume.size() : std::min<size_t>(volume.size(),64);
}

BKAssembly::BKAssembly(EquationSystem *eq,Settings *s) {
    auto *hot=eq->GetHotTailGrid(), *re=eq->GetRunawayGrid();
    len_t hOffset=0,rOffset=0;
    surfaces.reserve(hot->GetNr());
    for (len_t ir=0;ir<hot->GetNr();ir++) {
        for (auto *grid:{hot,re})
            if (grid && (grid->GetNp1(ir)<2 || grid->GetNp2(ir)<3))
                throw SettingsException("BK requires two momentum cells and three pitch cells on each grid at radius %zu.",ir);
        // DREAM's pitch-resolved fluid diagnostics use one multiplicity for all radii.
        if (hot->GetNp2(ir)!=hot->GetNp2(0) || (re && re->GetNp2(ir)!=re->GetNp2(0)))
            throw SettingsException("BK requires the same pitch cell count across radii on each grid.");
        surfaces.emplace_back(eq,s,ir,hOffset,rOffset);
        hOffset+=hot->GetMomentumGrid(ir)->GetNCells();
        if (re) rOffset+=re->GetMomentumGrid(ir)->GetNCells();
    }
    hotPitch.resize(hot->GetNr()*hot->GetNp2(0));
    if (re) runawayPitch.resize(re->GetNr()*re->GetNp2(0));
}

void BKAssembly::Rebuild(FVM::UnknownQuantityHandler *u) {
    for (size_t ir=0;ir<surfaces.size();ir++) {
        auto &surface=surfaces[ir];
        surface.Rebuild(u);
        for (bool receiver:{false,true}) {
            const auto &local=surface.PitchTransfer(receiver);
            auto &packed=receiver?runawayPitch:hotPitch;
            for (size_t j=0;j<local.size();j++) packed[j*surfaces.size()+ir]=local[j];
        }
    }
}

void BKAssembly::Residual(int row,double *out) const {
    for (const auto &surface:surfaces) surface.Residual(row,out);
}

bool BKAssembly::MatrixElements(int row,len_t col,FVM::Matrix *mat) const {
    bool contributes=false;
    for (const auto &surface:surfaces) contributes|=surface.MatrixElements(row,col,mat);
    return contributes;
}

len_t BKAssembly::Nonzeros(int row) const {
    len_t count=0;
    for (const auto &surface:surfaces) count=std::max(count,surface.Nonzeros(row));
    return count;
}
