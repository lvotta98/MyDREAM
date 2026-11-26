// Braams & Karney (1989), equations (4)-(8). The signs below define a
// physical particle flux F*a - D*grad(a). All five potentials carry density.
#include "DREAM/Equations/Kinetic/BraamsKarney.hpp"
#include <gsl/gsl_integration.h>
#include <gsl/gsl_linalg.h>
#include <algorithm>
#include <cmath>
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
      np(pf.size()-1), nx(xf.size()-1), modes(harmonics) {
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
    const int n=np+1;
    Potentials h;
    for (auto &v:h) v.resize(n*modes);
    for (int l=0;l<modes;l++) {
        Vector source(n),rhs(n);
        for (int i=0;i<np;i++) for (int j=0;j<nx;j++)
            source[i]+=project[l*nx+j]*b[j*np+i];
        for (int k=0;k<5;k++) {
            const int order=std::array<int,5>{0,2,2,1,1}[k];
            if (k==0 || k==3) rhs=source;
            else std::copy_n(h[k-1].data()+l*n,np,rhs.begin());
            rhs[np]=0;
            for (int i=0;i<np;i++) rhs[np]+=source[i]*systems[l].boundary[k][i];
            for (int i=0;i<n;i++) for (int j=0;j<n;j++)
                h[k][l*n+i]+=systems[l].inverse[order][i*n+j]*rhs[j];
        }
    }
    return h;
}

std::vector<BraamsKarney::Face> BraamsKarney::Flux(const double *background, double coulombLog) const {
    if (!(coulombLog>0) || !std::isfinite(coulombLog)) throw std::invalid_argument("Invalid BK Coulomb logarithm.");
    const auto h=SolvePotentials(background);
    std::vector<Face> faces;
    const double rate=3.759274274473965e-19*coulombLog;
    for (int dir=0;dir<2;dir++) for (int j=dir;j<nx;j++) for (int i=1-dir;i<np+(dir==0 && absorbingOuter);i++) {
        const bool radial=dir==0;
        const double u=radial?pf[i]:p[i], xi=radial?x[j]:xf[j];
        const double g=std::hypot(1.,u), s2=1-xi*xi;
        double friction=0, diagonal=0, mixed=0;
        for (int l=0;l<modes;l++) {
            const auto &st=(radial?faceStencil:centreStencil)[2*i+l%2];
            auto angular=legendre(l,xi);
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
            mixed+=g*s2/(u*u)*(Up-U/u)*angular[1];
            if (radial) {
                friction+=g*Pip*angular[0];
                diagonal+=g*(g*g*Upp+u*Up-V)*angular[0];
            } else {
                friction+=s2/(g*u*u)*Pi*angular[1];
                diagonal+=s2/(g*u*u)*((s2*angular[2]-xi*angular[1])*U/(u*u)
                    +(g*g*Up/u-V)*angular[0]);
            }
        }
        const int right=j*np+i, left=right-(radial?1:np);
        const double area=radial?u*u*(xf[j+1]-xf[j]):u*u*(pf[i+1]-pf[i]);
        if (radial && i==np) {
            // DREAM BC_F_0 places the zero ghost one centre spacing beyond
            // the last centre. Average the tangential gradient with that ghost.
            Face edge{left,-1,area*rate,{}};
            edge.stencil.emplace_back(left,std::max(0.,friction)+diagonal/(p[np-1]-p[np-2]));
            gradient(edge,x,j,np-1,np,-.5*mixed);
            faces.push_back(std::move(edge));
            continue;
        }
        const double spacing=radial?p[i]-p[i-1]:x[j]-x[j-1];
        const double w=radial?(p[i]-u)/spacing:(x[j]-xi)/spacing;
        Face f{left,right,area*rate,{}};
        if (radial) normalFlux(f,p,i,u,j*np,1,friction,diagonal);
        else normalFlux(f,x,j,xi,i,np,friction,diagonal);
        if (radial) {
            gradient(f,x,j,i-1,np,-mixed*w);
            gradient(f,x,j,i,np,-mixed*(1-w));
        } else {
            gradient(f,p,i,(j-1)*np,1,-mixed*w);
            gradient(f,p,i,j*np,1,-mixed*(1-w));
        }
        faces.push_back(std::move(f));
    }
    // No normal flux at closed outer face, origin or either pitch pole.
    return faces;
}
