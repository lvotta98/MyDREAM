// Braams & Karney (1989), equations (4)-(8). The signs below define a
// physical particle flux F*a - D*grad(a). All five potentials carry density.
#include "DREAM/Equations/Kinetic/BraamsKarney.hpp"
#include "BraamsKarneyProfile.hpp"
#include <gsl/gsl_integration.h>
#include <gsl/gsl_linalg.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace DREAM;
using Vector = BraamsKarney::Vector;
namespace {
    // Legendre polynomial and its first two derivatives, including at poles.
    std::array<double,3> legendre(int l, double x) {
        std::array<double,3> a{1,0,0}, b{x,1,0};
        if (!l) return a;
        for (int n=2; n<=l; n++) {
            const double c=(2.*n-1)/n, d=(n-1.)/n;
            std::array<double,3> next{c*x*b[0]-d*a[0],
                c*(b[0]+x*b[1])-d*a[1], c*(2*b[1]+x*b[2])-d*a[2]};
            a=b; b=next;
        }
        return b;
    }

    Vector invert(Vector a, int n) {
        Vector inverse(n*n);
        auto m=gsl_matrix_view_array(a.data(), n, n);
        auto inv=gsl_matrix_view_array(inverse.data(), n, n);
        auto *perm=gsl_permutation_alloc(n);
        int sign;
        gsl_linalg_LU_decomp(&m.matrix, perm, &sign);
        gsl_linalg_LU_invert(&m.matrix, perm, &inv.matrix);
        gsl_permutation_free(perm);
        return inverse;
    }

    // Interleave eight adjacent rows so the compiler can vectorize across
    // independent outputs without reassociating any row's dot product.
    constexpr int lanes=8;
    Vector interleave(const Vector& matrix,int n) {
        Vector packed(matrix.size());
        for (int i=0;i<n;i+=lanes) {
            const int count=std::min(lanes,n-i);
            for (int j=0;j<n;j++) for (int k=0;k<count;k++)
                packed[i*n+j*count+k]=matrix[(i+k)*n+j];
        }
        return packed;
    }

    void applyInterleaved(const double *matrix,const double *rhs,double *out,int n) {
        int i=0;
        for (;i+lanes<=n;i+=lanes) {
            std::array<double,lanes> sum{};
            for (int j=0;j<n;j++) {
                for (int k=0;k<lanes;k++) sum[k]+=matrix[k]*rhs[j];
                matrix+=lanes;
            }
            std::copy(sum.begin(),sum.end(),out+i);
        }
        // No padding on the final partial block, including small grids.
        for (int j=0;j<n;j++) for (int k=i;k<n;k++)
            out[k]+=(*matrix++)*rhs[j];
    }

    // Interpolate both the value and its normal derivative with the same
    // local polynomial. The two-point derivative gives secular Jüttner
    // cooling even when the independently verified coefficients balance.
    void normalFlux(BraamsKarney::Face& face, const Vector& nodes,
        int right, double location, int start, int stride, double drag, double diffusion) {
        const int count=std::min(4,static_cast<int>(nodes.size()));
        const int first=std::clamp(right-2,0,static_cast<int>(nodes.size())-count);
        for (int k=first;k<first+count;k++) {
            double value=1, derivative=0;
            for (int j=first;j<first+count;j++) if (k!=j) {
                const double d=nodes[k]-nodes[j], z=(location-nodes[j])/d;
                derivative=derivative*z+value/d;
                value*=z;
            }
            face.stencil.emplace_back(start+k*stride,drag*value-diffusion*derivative);
        }
    }

    // Three-point derivative of interpolating polynomial on a nonuniform grid.
    void gradient(BraamsKarney::Face& face, const Vector& nodes, int at,
        int start, int stride, double scale) {
        const int first=std::clamp(at-1,0,static_cast<int>(nodes.size())-3);
        for (int k=first; k<first+3; k++) {
            const int a=first+(k-first+1)%3, b=first+(k-first+2)%3;
            double w=(2*nodes[at]-nodes[a]-nodes[b])/((nodes[k]-nodes[a])*(nodes[k]-nodes[b]));
            face.stencil.emplace_back(start+k*stride,scale*w);
        }
    }
}

BraamsKarney::Stencil BraamsKarney::radialStencil(double point, int centre, int l) const {
    // Even/odd continuation through zero imposes regularity of each harmonic.
    // The final nodal value lives exactly at the outer face.
    const int first=std::min(centre-2,np-4);
    Stencil s{};
    std::array<double,5> nodes, parity;
    for (int j=0;j<5;j++) {
        const int k=first+j;
        s.index[j]=(k<0 ? -k-1 : k);
        nodes[j]=(k<0 ? -p[-k-1] : (k==np ? pf.back() : p[k]));
        parity[j]=(k<0 && l%2 ? -1 : 1);
    }
    for (int j=0;j<5;j++) {
        // Product rule for the Lagrange basis at point.
        double a=1,b=0,c=0;
        for (int k=0;k<5;k++) if (k!=j) {
            const double d=nodes[j]-nodes[k], z=(point-nodes[k])/d;
            c=c*z+2*b/d; b=b*z+a/d; a*=z;
        }
        s.weights[0][j]=parity[j]*a;
        s.weights[1][j]=parity[j]*b;
        s.weights[2][j]=parity[j]*c;
    }
    return s;
}

BraamsKarney::BraamsKarney(Vector momentumFaces, Vector pitchFaces, int harmonics)
    : pf(std::move(momentumFaces)), xf(std::move(pitchFaces)),
      np(pf.size()-1), nx(xf.size()-1), modes(harmonics),
      optimization(BKProfile::OptimizationLevel()) {
    auto ordered=[](const Vector& v) {
        for (size_t i=1;i<v.size();i++) if (!(v[i]>v[i-1])) return false;
        return true;
    };
    if (np<5 || nx<3 || modes<1 || modes>nx || !ordered(pf) || !ordered(xf)
        || pf.front()!=0 || xf.front()!=-1 || xf.back()!=1)
        throw std::invalid_argument("BK requires a full ordered p,xi grid with >=5x3 cells and 1..Nxi harmonics.");
    for (int i=0;i<np;i++) p.push_back((pf[i]+pf[i+1])/2);
    for (int j=0;j<nx;j++) x.push_back((xf[j]+xf[j+1])/2);
    for (int j=0;j<nx;j++) for (int i=0;i<np;i++)
        volume.push_back(p[i]*p[i]*(pf[i+1]-pf[i])*(xf[j+1]-xf[j]));
    for (int dir=0;dir<2;dir++) for (double xi:(dir==0?x:xf))
        for (int l=0;l<modes;l++) angularBasis[dir].push_back(legendre(l,xi));
    // Weighted least-squares projection from DREAM pitch centres.
    Vector basis(modes*nx), gram(modes*modes);
    for (int l=0;l<modes;l++) for (int j=0;j<nx;j++) basis[l*nx+j]=legendre(l,x[j])[0];
    for (int l=0;l<modes;l++) for (int k=0;k<modes;k++) for (int j=0;j<nx;j++)
        gram[l*modes+k]+=basis[l*nx+j]*basis[k*nx+j]*(xf[j+1]-xf[j]);
    auto inv=invert(gram,modes);
    project.resize(modes*nx);
    for (int l=0;l<modes;l++) for (int j=0;j<nx;j++) for (int k=0;k<modes;k++)
        project[l*nx+j]+=inv[l*modes+k]*basis[k*nx+j]*(xf[j+1]-xf[j]);

    for (int i=0;i<=np;i++) for (int parity=0;parity<2;parity++) {
        faceStencil.push_back(radialStencil(pf[i],i,parity));
        if (i<np) centreStencil.push_back(radialStencil(p[i],i,parity));
    }
    systems.resize(modes);
    const int n=np+1, nq=std::max(32,2*modes+8);
    auto *quadrature=gsl_integration_glfixed_table_alloc(nq);
    for (int l=0;l<modes;l++) {
        auto &sys=systems[l];
        for (int s=0;s<=2;s++) {
            Vector matrix(n*n);
            for (int i=0;i<np;i++) {
                const double u=p[i], g2=1+u*u;
                const auto &st=centreStencil[2*i+l%2];
                for (int k=0;k<5;k++)
                    matrix[i*n+st.index[k]]+=g2*st.weights[2][k]+(2/u+3*u)*st.weights[1][k];
                matrix[i*n+i]+=1-s*s-l*(l+1)/(u*u);
            }
            matrix[np*n+np]=1;
            sys.inverse[s]=invert(matrix,n);
            if (optimization>=3) sys.inverse[s]=interleave(sys.inverse[s],n);
        }
        // Funk-Hecke reduction of each integral. Use relative rapidity t:
        // r=cosh(t), w=sinh(t), |d cos(angle)|=w dt/(p*p').
        for (auto &v:sys.boundary) v.resize(np);
        const double edge=pf.back(), eta=std::asinh(edge);
        for (int i=0;i<np;i++) {
            const double u=p[i], ep=std::asinh(u), gamma=std::hypot(1.,u);
            for (int k=0;k<nq;k++) {
                double t,weight;
                gsl_integration_glfixed_point(eta-ep,eta+ep,k,&t,&weight,quadrature);
                const double w=std::sinh(t), r=std::cosh(t);
                const double mu=1-2*std::sinh((t+eta-ep)/2)*std::sinh((t-eta+ep)/2)/(edge*u);
                const double factor=-weight*u*(pf[i+1]-pf[i])*legendre(l,mu)[0]/(2*edge*gamma);
                const std::array<double,5> kernel{1,w*w/2,w*(r*t-w)/8,r,w*t/2};
                for (int h=0;h<5;h++) sys.boundary[h][i]+=factor*kernel[h];
            }
        }
    }
    gsl_integration_glfixed_table_free(quadrature);
}

BraamsKarney::Potentials BraamsKarney::SolvePotentials(const double *b) const {
    BKProfile::Timer timer(BKProfile::Get().potential);
    const int n=np+1;
    Potentials h;
    for (auto &v:h) v.resize(n*modes);
    Vector source(n),rhs(n);
    for (int l=0;l<modes;l++) {
        for (int i=0;i<np;i++) {
            // Remove the exactly constant pitch component before projection.
            // Differentiating a spurious higher harmonic is severe near p=0.
            source[i]=l==0 ? b[i] : 0;
            for (int j=1;j<nx;j++)
                source[i]+=project[l*nx+j]*(b[j*np+i]-b[i]);
        }
        if (std::none_of(source.begin(),source.end(),[](double v){return v!=0;})) continue;
        for (int k=0;k<5;k++) {
            const int order=std::array<int,5>{0,2,2,1,1}[k];
            if (k==0 || k==3) rhs=source;
            else std::copy_n(h[k-1].data()+l*n,np,rhs.begin());
            rhs[np]=0;
            for (int i=0;i<np;i++) rhs[np]+=source[i]*systems[l].boundary[k][i];
            const auto &inverse=systems[l].inverse[order];
            if (optimization>=3)
                applyInterleaved(inverse.data(),rhs.data(),h[k].data()+l*n,n);
            else for (int i=0;i<n;i++) for (int j=0;j<n;j++)
                h[k][l*n+i]+=inverse[i*n+j]*rhs[j];
        }
    }
    return h;
}

// Symmetric energy projection of the angularly integrated Beliaev--Budker
// tensor. With v=d(gamma)/dp, the kernel is p^2 q^2 int v.U.v dmu/4.
// Relative rapidity removes the integrable singularity at p=q, mu=1.
void BraamsKarney::PrepareFittedFlux() {
    if (absorbingOuter) throw std::invalid_argument("Fitted BK requires a closed combined momentum domain.");
    pairKernel.assign(np*np,0.);
    const int order=32;
    auto *quad=gsl_integration_glfixed_table_alloc(order);
    for (int i=1;i<np;i++) for (int k=1;k<=i;k++) {
        double u=pf[i], q=pf[k], g=std::hypot(1.,u), gp=std::hypot(1.,q);
        double lo=std::asinh(u)-std::asinh(q), hi=std::asinh(u)+std::asinh(q), integral=0;
        for (int a=0;a<order;a++) {
            double y,weight;
            gsl_integration_glfixed_point(lo,hi,a,&y,&weight,quad);
            double ommu=2*std::sinh((y+lo)/2)*std::sinh((y-lo)/2)/(u*q);
            double opmu=2*std::sinh((hi+y)/2)*std::sinh((hi-y)/2)/(u*q);
            double rw=1./std::tanh(y);
            integral+=weight*rw*rw*ommu*opmu;
        }
        pairKernel[i*np+k]=pairKernel[k*np+i]=.25*std::pow(u*q,3)/(g*gp)*integral;
    }
    gsl_integration_glfixed_table_free(quad);
    if (optimization>=1) {
        // The two quotients intentionally retain their original rounding.
        // Scale each row only after all symmetric kernel entries are filled.
        fittedVelocity.resize(np);
        fittedEnergyGap.resize(np);
        for (int i=1;i<np;i++) {
            double denom=std::hypot(1.,p[i])+std::hypot(1.,p[i-1]);
            fittedVelocity[i]=(p[i]+p[i-1])/denom;
            fittedEnergyGap[i]=(p[i]-p[i-1])*(p[i]+p[i-1])/denom;
            for (int k=1;k<np;k++)
                pairKernel[i*np+k]/=pf[i]*pf[i]*fittedVelocity[i];
        }
    }
}

namespace {
    // B(z) and the left weight of the exponentially fitted face average.
    double bernoulli(double z) {
        if (std::abs(z)<1e-4) return 1-z/2+z*z/12;
        if (z>50) return z*std::exp(-z);
        return z/std::expm1(z);
    }
    double leftWeight(double z) {
        if (z<1e-4) return .5-z/12+z*z*z/720;
        return (1-bernoulli(z))/z;
    }
    double logSlope(const double *b,int index,int step,const Vector& nodes,int at,const Vector& logs) {
        const int lo=std::max(0,at-1),hi=std::min(int(nodes.size())-1,at+1);
        const int a=index+(lo-at)*step,c=index+(hi-at)*step;
        if (!(b[a]>0 && b[c]>0)) return 0.;
        double delta=logs.empty() ? std::log(b[c])-std::log(b[a]) : logs[c]-logs[a];
        return delta/(nodes[hi]-nodes[lo]);
    }
}
std::vector<BraamsKarney::Face> BraamsKarney::Flux(const double *b,double log) const {
    std::vector<Face> faces;
    BuildFlux(faces,b,log,0,nullptr);
    return faces;
}
namespace {
    long double commonRate(long double drift,long double conductance) {
        if (!(conductance>0)) return 0;
        const long double z=std::abs(drift)/conductance;
        if (z>=700) return 0;
        if (z<0.001L) return conductance*(1-z/2+z*z*(1.L/12-z*z/720));
        return conductance*z/std::expm1(z);
    }

    void updateRates(BraamsKarney::Face &f) {
        f.common=commonRate(f.drift,f.conductance);
        f.stencil[0].second=f.common+std::max(0.L,f.drift);
        f.stencil[1].second=-f.common+std::min(0.L,f.drift);
    }
}
std::vector<BraamsKarney::Face> BraamsKarney::FittedFlux(const double *b,double log,double theta,
    const double *ref,const std::vector<Face> *test) const {
    std::vector<Face> faces;
    FittedFluxInto(faces,b,log,theta,ref,test);
    return faces;
}
void BraamsKarney::FittedFluxInto(std::vector<Face>& faces,const double *b,double log,double theta,
    const double *ref,const std::vector<Face> *test) const {
    if (!(theta>0) || !std::isfinite(theta) || pairKernel.empty())
        throw std::invalid_argument("Invalid temperature or grid for fitted BK flux.");
    if (&faces==test) throw std::invalid_argument("BK test flux aliases the output buffer.");
    BuildFlux(faces,b,log,theta,ref);
    BKProfile::Timer timer(BKProfile::Get().projection);
    const int radial=nx*(np-1);
    Vector gap;
    if (optimization<1) {
        gap.resize(np);
        for (int i=1;i<np;i++) gap[i]=(p[i]-p[i-1])*(p[i]+p[i-1])/(std::hypot(1.,p[i])+std::hypot(1.,p[i-1]));
    }
    const Vector &de=optimization>=1 ? fittedEnergyGap : gap;
    if (ref) {
        if (!test || test->size()!=faces.size()) throw std::invalid_argument("Missing BK test-particle flux.");
        // Implicit derivative of the energy constraint at detailed balance.
        long double defect=0,response=0;
        for (int k=0;k<radial;k++) {
            const auto &f=faces[k];
            const auto &base=(*test)[k];
            long double e=de[f.right%np],weight=f.area*e;
            defect+=weight*(base.FittedNet(b[f.left],b[f.right])
                +static_cast<long double>(f.stencil[0].second)*ref[f.left]);
            response+=weight*e*base.stencil[0].second*ref[f.left];
        }
        if (response>0) for (int k=0;k<radial;k++)
            faces[k].stencil[0].second-=defect/response*de[faces[k].right%np]*(*test)[k].stencil[0].second;
        return;
    }
    // A scalar energy Lagrange multiplier tilts the normal SG rates. Thus the
    // closed-domain energy moment vanishes without introducing negative rates.
    // For a signed Newton trial only the metric of this projection uses f_+.
    auto moment=[&](long double lambda) {
        long double energy=0,scale=0;
        for (int k=0;k<radial;k++) {
            auto &f=faces[k];
            const long double e=de[f.right%np],d=f.drift+lambda*e*f.conductance;
            const long double c=lambda==0 ? f.common : commonRate(d,f.conductance);
            const long double L=std::max(0.,b[f.left]),R=std::max(0.,b[f.right]);
            const long double up=d*(d>=0 ? L : R);
            energy+=f.area*e*(c*(L-R)+up);
            scale+=f.area*e*(c*(L+R)+std::abs(up));
        }
        return std::pair<long double,long double>(energy,scale);
    };
    auto [defect,scale]=moment(0);
    // Project every nonzero energy defect. A finite activation threshold
    // would remove the derivative of the tilt at detailed balance.
    if (defect==0) return;
    // The first/last occupied energy level can lie at an endpoint of
    // the realizable interval (e.g. a cold delta source).
    bool lower=false,upper=false;
    for (int k=0;k<radial;k++) {
        auto &f=faces[k];
        lower|=b[f.right]>0 && f.conductance>0;
        upper|=b[f.left]>0 && f.conductance>0;
    }
    if (!lower || !upper) {
        for (int k=0;k<radial;k++) {
            auto &f=faces[k];
            if (!lower) f.stencil[0].second=0;
            if (!upper) f.stencil[1].second=0;
            f.drift=f.stencil[0].second+f.stencil[1].second;
            f.common=0;
        }
        return;
    }
    long double lo=0,hi=0,step=1.L/theta,flo=defect,fhi=defect;
    // Retain both endpoint evaluations. One is the zero-tilt moment
    // above, the other is already available from the bracket search.
    if (defect>0) {
        lo=-step;
        flo=moment(lo).first;
        for (int k=0;k<60 && flo>0;k++) { lo*=2; flo=moment(lo).first; }
    } else {
        hi=step;
        fhi=moment(hi).first;
        for (int k=0;k<60 && fhi<0;k++) { hi*=2; fhi=moment(hi).first; }
    }
    // A safeguarded secant step is fast for near-thermal states. Stop on
    // the energy defect relative to the one-way energy traffic.
    long double lambda=0;
    if (flo>0 || fhi<0) throw std::runtime_error("Fitted BK energy projection has no finite bracket.");
    for (int k=0;k<100;k++) {
        lambda=(lo*fhi-hi*flo)/(fhi-flo);
        if (!(lambda>lo && lambda<hi) || k%5==4) lambda=(lo+hi)/2;
        auto [value,norm]=moment(lambda);
        if (std::abs(value)<=32*std::numeric_limits<long double>::epsilon()*norm) break;
        if (k==99 || lambda==lo || lambda==hi) {
            if (std::abs(value)>2e-13L*norm)
                throw std::runtime_error("Fitted BK energy projection failed to converge.");
            break;
        }
        if (value>0) {hi=lambda; fhi=value;}
        else {lo=lambda; flo=value;}
    }
    for (int k=0;k<radial;k++) {
        auto &f=faces[k];
        f.drift+=lambda*de[f.right%np]*f.conductance;
        updateRates(f);
    }
}
void BraamsKarney::BuildFlux(std::vector<Face>& faces,const double *background,double coulombLog,
    double theta,const double *reference) const {
    if (!(coulombLog>0) || !std::isfinite(coulombLog)) throw std::invalid_argument("Invalid BK Coulomb logarithm.");
    const auto h=SolvePotentials(background);
    BKProfile::Timer timer(BKProfile::Get().flux);
    Vector velocity(np);
    std::vector<long double> isoDrag(np),isoDiffusion(np);
    if (theta>0) {
        Vector isotropic(np),faceSource(np),energySlope(np);
        for (int i=0;i<np;i++) for (int j=0;j<nx;j++)
            isotropic[i]+=.5*(xf[j+1]-xf[j])*background[j*np+i];
        for (int k=1;k<np;k++) {
            double dp=p[k]-p[k-1];
            velocity[k]=optimization>=1 ? fittedVelocity[k] :
                (p[k]+p[k-1])/(std::hypot(1.,p[k])+std::hypot(1.,p[k-1]));
            double de=dp*velocity[k],w=leftWeight(de/theta);
            faceSource[k]=dp*(w*isotropic[k-1]+(1-w)*isotropic[k]);
            energySlope[k]=(isotropic[k]-isotropic[k-1])/velocity[k];
        }
        for (int i=1;i<np;i++) for (int k=1;k<np;k++) {
            double weight=pairKernel[i*np+k];
            if (optimization<1) weight/=pf[i]*pf[i]*velocity[i];
            isoDrag[i]+=weight*energySlope[k];
            isoDiffusion[i]+=weight*faceSource[k]/velocity[i];
        }
    }
    const auto *state=reference?reference:background;
    Vector logs;
    if (optimization>=1 && theta>0) {
        logs.resize(nx*np);
        for (int k=0;k<nx*np;k++) if (state[k]>0) logs[k]=std::log(state[k]);
    }
    const double rate=3.759274274473965e-19*coulombLog;
    // Potential derivatives depend on momentum and harmonic alone. Evaluate each
    // once for all local pitch faces on this orbit.
    struct Harmonic {double mixed, drag, diffusion, angular;};
    std::array<std::vector<Harmonic>,2> coeff;
    for (int dir=0;dir<2;dir++) {
        bool radial=dir==0;
        coeff[dir].resize((np+1)*modes);
        for (int i=radial?1:0;i<np+(radial && absorbingOuter);i++) {
            double u=radial?pf[i]:p[i],g=std::hypot(1.,u);
            for (int l=(radial && theta>0)?1:0;l<modes;l++) {
                const auto &st=(radial?faceStencil:centreStencil)[2*i+l%2];
                double U=0,Up=0,Upp=0,V=0,Pi=0,Pip=0;
                for (int k=0;k<5;k++) {
                    const int off=l*(np+1)+st.index[k];
                    const double H=4*h[2][off]-h[1][off], G=2*h[4][off]-h[3][off];
                    U+=st.weights[0][k]*H;
                    Up+=st.weights[1][k]*H;
                    Upp+=st.weights[2][k]*H;
                    V+=st.weights[0][k]*(4*h[2][off]+h[1][off]);
                    Pi+=st.weights[0][k]*G;
                    Pip+=st.weights[1][k]*G;
                }
                auto &c=coeff[dir][i*modes+l];
                c.mixed=g/(u*u)*(Up-U/u);
                if (radial) {
                    c.drag=g*Pip;
                    c.diffusion=g*(g*g*Upp+u*Up-V);
                } else {
                    c.drag=Pi/(g*u*u);
                    c.diffusion=(g*g*Up/u-V)/(g*u*u);
                    c.angular=U/(g*u*u*u*u);
                }
            }
        }
    }
    faces.resize((np-1+absorbingOuter)*nx+np*(nx-1));
    size_t index=0;
    for (int dir=0;dir<2;dir++) for (int j=dir;j<nx;j++) for (int i=1-dir;i<np+(dir==0 && absorbingOuter);i++) {
        const bool radial=dir==0;
        const double u=radial?pf[i]:p[i], xi=radial?x[j]:xf[j],s2=1-xi*xi;
        bool directMonopole=radial && theta>0;
        // Keep the original accumulation precision on unfitted faces.
        auto accumulate=[&](auto &value,double increment) {
            value=theta>0 ? value+increment : static_cast<double>(value)+increment;
        };
        long double friction=directMonopole?isoDrag[i]:0, diagonal=directMonopole?isoDiffusion[i]:0;
        double mixed=0;
        for (int l=directMonopole?1:0;l<modes;l++) {
            const auto &c=coeff[dir][i*modes+l];
            const auto &a=angularBasis[dir][j*modes+l];
            mixed+=s2*c.mixed*a[1];
            if (radial) {
                accumulate(friction,c.drag*a[0]);
                accumulate(diagonal,c.diffusion*a[0]);
            } else {
                accumulate(friction,s2*c.drag*a[1]);
                accumulate(diagonal,s2*(c.diffusion*a[0]+c.angular*(s2*a[2]-xi*a[1])));
            }
        }
        const int right=j*np+i, left=right-(radial?1:np);
        const double area=radial?u*u*(xf[j+1]-xf[j]):u*u*(pf[i+1]-pf[i]);
        auto &f=faces[index++];
        f.left=left;
        f.right=right;
        f.area=area*rate;
        f.drift=f.conductance=f.common=0;
        f.stencil.clear();
        if (radial && i==np) {
            // DREAM BC_F_0 places the zero ghost one centre spacing beyond
            // the last centre. Average the tangential gradient with that ghost.
            f.right=-1;
            f.stencil.emplace_back(left,std::max(0.,double(friction))+double(diagonal)/(p[np-1]-p[np-2]));
            gradient(f,x,j,np-1,np,-.5*mixed);
            continue;
        }
        const double spacing=radial?p[i]-p[i-1]:x[j]-x[j-1];
        const double w=radial?(p[i]-u)/spacing:(x[j]-xi)/spacing;
        if (theta>0) {
            // Treat the transverse diffusion as a drift with a lagged logarithmic
            // gradient. Each frozen face then has nonnegative transition rates.
            if (mixed!=0) {
                const auto &transverse=radial?x:p;
                const int step=radial?np:1,at=radial?j:i;
                friction-=mixed*(w*logSlope(state,left,step,transverse,at,logs)
                                +(1-w)*logSlope(state,right,step,transverse,at,logs));
            }
            if (reference) {
                // At a Juttner reference the normal Peclet number is known
                // exactly. Differentiate the two SG rates including D[b].
                double slope=radial ? -velocity[i]/theta : 0.;
                f.stencil.emplace_back(left,bernoulli(-slope*spacing)*(friction-diagonal*slope));
            } else {
                const long double conductance=diagonal/spacing;
                f.drift=friction;
                f.conductance=std::max(0.L,conductance);
                f.stencil.emplace_back(left,0.);
                f.stencil.emplace_back(right,0.);
                updateRates(f);
            }
            continue;
        }
        if (radial) normalFlux(f,p,i,u,j*np,1,friction,diagonal);
        else normalFlux(f,x,j,xi,i,np,friction,diagonal);
        if (radial) {
            gradient(f,x,j,i-1,np,-mixed*w);
            gradient(f,x,j,i,np,-mixed*(1-w));
        } else {
            gradient(f,p,i,(j-1)*np,1,-mixed*w);
            gradient(f,p,i,j*np,1,-mixed*(1-w));
        }
    }
    // No normal flux at closed outer face, origin or either pitch pole.
}
