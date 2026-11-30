#ifndef DREAM_ANDERSON_ACCELERATION_HPP
#define DREAM_ANDERSON_ACCELERATION_HPP
#include <algorithm>
#include <cmath>
#include <gsl/gsl_linalg.h>
#include <vector>

namespace DREAM {
    // Anderson mixing of the preconditioned Newton corrections. Scale each
    // unknown separately so f, E and circuit quantities enter in their own units.
    class AndersonAcceleration {
        using Vector=std::vector<double>;
        size_t depth;
        std::vector<size_t> ends;
        std::vector<Vector> states, corrections;
    public:
        AndersonAcceleration(size_t depth,std::vector<size_t> ends) : depth(depth),ends(std::move(ends)) {}
        Vector Direction(const double *x,const double *d) {
            size_t n=ends.back(), m=states.size();
            Vector direction(d,d+n);
            if (m) {
                const size_t width=m;
                Vector gram(m*m), rhs(m), scale(m), coeff(m);
                Vector previous(m);
                for (size_t block=0;block<ends.size();block++) {
                    size_t start=block?ends[block-1]:0, stop=ends[block];
                    double norm=0;
                    for (size_t i=start;i<stop;i++)
                        norm=std::max({norm,std::abs(x[i]),std::abs(d[i]),std::abs(corrections.back()[i])});
                    if (!norm) continue;
                    const double inverse=1/(norm*std::sqrt(double(stop-start)));
                    for (size_t i=start;i<stop;i++) {
                        for (size_t j=0;j<m;j++)
                            previous[j]=((j+1<m?corrections[j+1][i]:d[i])-corrections[j][i])*inverse;
                        for (size_t j=0;j<m;j++) {
                            rhs[j]+=previous[j]*(d[i]*inverse);
                            for (size_t k=0;k<=j;k++) gram[j*width+k]+=previous[j]*previous[k];
                        }
                    }
                }
                // Normalize secant columns before diagonal regularization.
                for (size_t j=0;j<m;j++) scale[j]=std::sqrt(std::max(gram[j*m+j],1e-100));
                for (size_t j=0;j<m;j++) {
                    rhs[j]/=scale[j];
                    for (size_t k=0;k<=j;k++)
                        gram[k*m+j]=gram[j*m+k]=gram[j*m+k]/(scale[j]*scale[k]);
                    gram[j*m+j]+=1e-7;
                }
                auto A=gsl_matrix_view_array(gram.data(),m,m);
                auto b=gsl_vector_view_array(rhs.data(),m);
                auto g=gsl_vector_view_array(coeff.data(),m);
                if (gsl_linalg_cholesky_decomp1(&A.matrix)==0) {
                    gsl_linalg_cholesky_solve(&A.matrix,&b.vector,&g.vector);
                    double total=0;
                    for (size_t j=0;j<m;j++) { coeff[j]/=scale[j]; total+=std::abs(coeff[j]); }
                    if (std::isfinite(total) && total<100)
                        for (size_t j=0;j<m;j++) {
                            const double *xn=j+1<m?states[j+1].data():x;
                            const double *dn=j+1<m?corrections[j+1].data():d;
                            for (size_t i=0;i<n;i++)
                                direction[i]+=coeff[j]*((xn[i]-states[j][i])-(dn[i]-corrections[j][i]));
                        }
                }
            }
            if (m==depth) {states.erase(states.begin()); corrections.erase(corrections.begin());}
            states.emplace_back(x,x+n);
            corrections.emplace_back(d,d+n);
            return direction;
        }
    };
}
#endif
