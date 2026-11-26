#include "DREAM/Equations/Kinetic/BraamsKarneyTerm.hpp"
#include "DREAM/Constants.hpp"
#include "DREAM/EquationSystem.hpp"
#include "DREAM/Settings/Settings.hpp"
#include "FVM/Equation/BoundaryConditions/PXiExternalLoss.hpp"
#include <algorithm>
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
      logLambda(s->GetReal("collisions/bk_log")) {
    Vector pf=faces(hot,ir,false), hotPitch=faces(hot,ir,true), rePitch, edges=hotPitch;
    appendVolumes(volume,hot,ir);
    if (runaway) {
        const auto upper=faces(runaway,ir,false);
        if (std::abs(upper.front()-pf.back())>1e-12*pf.back())
            throw SettingsException("BK hot and runaway momentum grids must share their boundary.");
        pf.insert(pf.end(),upper.begin()+1,upper.end());
        rePitch=faces(runaway,ir,true);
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
            o.kernel.SetAbsorbingOuterFace();
        }
        norm+=weight;
        if (s->GetInteger("collisions/kinetic_ee")==OptionConstants::KINETIC_EE_BK_LINEARIZED) {
            double n=s->GetReal("collisions/bk_reference_n"), T=s->GetReal("collisions/bk_reference_T");
            if (!(std::isfinite(n) && n>0 && std::isfinite(T) && T>0)) throw SettingsException("Invalid reference Juttner distribution.");
            for (size_t j=0;j<o.kernel.Pitch().size();j++) for (double p:o.kernel.Momentum())
                o.reference.push_back(Constants::RelativisticMaxwellian(p,n,T));
            o.referenceFlux=o.kernel.Flux(o.reference.data(),logLambda);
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
            double fraction=near==j?0:(x0-centre)/(g->GetMomentumGrid(ir)->GetP2(near)-centre);
            const int base=upper ? split+i-hot->GetNp1(ir) : i;
            o.samples.push_back({base+j*np,base+near*np,fraction});
        }
    }
    for (auto &o:orbits) o.weight/=norm;
    values.resize(volume.size());
    fieldResidual.resize(volume.size());
    hotTransfer.resize(hot->GetNp2(ir));
    if (runaway) reTransfer.resize(runaway->GetNp2(ir));
    rows.resize(volume.size());
}

void BKSurface::AddIons(Orbit &o,std::vector<BraamsKarney::Face>& f,double temperature) {
    if (!ions) return;
    const auto &p=o.kernel.Momentum(), &x=o.kernel.Pitch();
    const int np=p.size();
    const auto *settings=ions->GetCollisionQuantitySettings();
    bool boundDiffusion=settings->collfreq_mode==OptionConstants::COLLQTY_COLLISION_FREQUENCY_MODE_FULL
        && settings->screened_diffusion==OptionConstants::COLLQTY_SCREENED_DIFFUSION_MODE_MAXWELLIAN;
    Vector slowing(np),scatter(np);
    const auto &pf=o.kernel.MomentumFaces(), &xf=o.kernel.PitchFaces();
    for (int i=0;i<np;i++) {
        if (i) slowing[i]=ions->GetNuS()->evaluateIonAndBoundAtP(ir,pf[i],logLambda);
        scatter[i]=ions->GetNuD()->evaluateIonAndBoundAtP(ir,p[i],logLambda);
    }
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
        face.stencil.emplace_back(face.left,(w*drag+diffusion/spacing)/rate);
        face.stencil.emplace_back(face.right,((1-w)*drag-diffusion/spacing)/rate);
    }
}

void BKSurface::Rebuild(FVM::UnknownQuantityHandler *u) {
    std::copy_n(u->GetUnknownData(hotId)+hotOffset,split,values.begin());
    if (runaway) std::copy_n(u->GetUnknownData(reId)+reOffset,volume.size()-split,values.begin()+split);
    for (auto &row:rows) row.clear();
    boundary.clear();
    fieldResidual.assign(volume.size(),0);
    fieldTransfer=0;
    hotTransfer.assign(hot->GetNp2(ir),0);
    if (runaway) reTransfer.assign(runaway->GetNp2(ir),0);
    auto record=[&](int left,int right,double amount) {
        hotTransfer[left/hot->GetNp1(ir)]+=amount;
        if (right>=split) reTransfer[(right-split)/runaway->GetNp1(ir)]+=amount;
    };
    for (auto &o:orbits) {
        Vector b;
        b.reserve(o.samples.size());
        for (auto s:o.samples) b.push_back((1-s.fraction)*values[s.cell]+s.fraction*values[s.neighbour]);
        std::vector<BraamsKarney::Face> flux;
        if (o.reference.empty()) flux=o.kernel.Flux(b.data(),logLambda);
        else {
            // Affine tangent Q(f,F0) + Q(F0,f-F0), including the
            // equilibrium discretization residual and both boundary integrals.
            flux=o.referenceFlux;
            for (size_t i=0;i<b.size();i++) b[i]-=o.reference[i];
            for (const auto &face:o.kernel.Flux(b.data(),logLambda)) {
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
        AddIons(o,flux,u->GetUnknownData(OptionConstants::UQTY_T_COLD)[ir]);
        for (const auto &face:flux) {
            int left=o.samples[face.left].cell, right=face.right<0?-1:o.samples[face.right].cell;
            if (left==right) continue;
            const bool interface=right<0 || (left<split && right>=split);
            for (auto [k,v]:face.stencil) {
                const double amount=v*face.area*o.weight;
                const auto sample=o.samples[k];
                auto add=[&](int col,double value) {
                    rows[left][col]+=value/volume[left];
                    if (right>=0) rows[right][col]-=value/volume[right];
                    if (interface) {
                        boundary[col]+=2*M_PI*value;
                        record(left,right,2*M_PI*value*values[col]);
                    }
                };
                add(sample.cell,amount*(1-sample.fraction));
                if (sample.fraction!=0) add(sample.neighbour,amount*sample.fraction);
            }
        }
    }
}

void BKSurface::Residual(int row,double *out) const {
    if (row==2) { out[ir]-=Transfer(); return; }
    const int start=row?split:0, end=row?values.size():split;
    for (int i=start;i<end;i++) {
        out[(row?reOffset:hotOffset)+i-start]+=fieldResidual[i];
        for (auto [k,v]:rows[i]) out[(row?reOffset:hotOffset)+i-start]+=v*values[k];
    }
}

bool BKSurface::MatrixElements(int row,len_t col,FVM::Matrix *mat) const {
    if (col!=hotId && (!runaway || col!=reId)) return false;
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

double BKSurface::Transfer() const {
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
