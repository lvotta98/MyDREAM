// Left-preconditioned GMRES for the coupled Newton correction. Use the assembled
// Jacobian for fluid equations and numerical directional derivatives for the
// kinetic rows. The existing sparse MKL factors are reused for every direction.
#include "DREAM/Solver/SolverNonLinear.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
using namespace DREAM;
namespace {
    using Array=std::vector<real_t>;
    struct WorkVec {
        Vec v;
        explicit WorkVec(Vec prototype) { VecDuplicate(prototype,&v); }
        WorkVec(const WorkVec&)=delete;
        WorkVec& operator=(const WorkVec&)=delete;
        ~WorkVec() { VecDestroy(&v); }
    };
}
void SolverNonLinear::RefineKineticStep(int depth) {
    if (!requireKineticResidual || linearSolver!=OptionConstants::LINEAR_SOLVER_MKL || depth>24)
        throw SolverException("Kinetic Krylov requires native kinetic BK, MKL, and a dimension of 1..24.");
    const size_t n=matrix_size;
    struct Block {len_t id; size_t start,size; double scale;};
    std::vector<Block> blocks,kinetic;
    for (size_t i=0;i<nontrivial_unknowns.size();i++) {
        len_t id=nontrivial_unknowns[i];
        size_t start=jacobian->GetOffset(i),size=unknowns->GetUnknown(id)->NumberOfElements();
        double scale=convChecker->GetAbsoluteTolerance(id);
        for (size_t k=start;k<start+size;k++) scale=std::max({scale,std::abs(x0[k]),std::abs(dx[k])});
        blocks.push_back({id,start,size,std::max(scale,1e-60)});
        auto &name=unknowns->GetUnknown(id)->GetName();
        if (name==OptionConstants::UQTY_F_HOT || name==OptionConstants::UQTY_F_RE || name==OptionConstants::UQTY_N_RE)
            kinetic.push_back(blocks.back());
    }
    auto dot=[&](const Array &a,const Array &b) {
        double sum=0;
        for (auto &block:blocks) {
            double blockSum=0;
            for (size_t k=block.start;k<block.start+block.size;k++)
                blockSum+=(a[k]/block.scale)*(b[k]/block.scale);
            sum+=blockSum/block.size;
        }
        return sum;
    };
    Array base(n),trial(n),b(dx,dx+n);
    const double norm=std::sqrt(dot(b,b));
    if (!(norm>0) || !std::isfinite(norm)) return;
    ++residuals;
    for (auto &block:kinetic)
        unknown_equations->at(block.id)->SetVectorElements(base.data()+block.start,unknowns);
    WorkVec v(petsc_dx),product(petsc_dx),rounding(petsc_dx),sol(petsc_dx);
    auto action=[&](const Array &direction) {
        // Normalize the perturbation by the largest fractional block change.
        double peak=0;
        for (auto &block:blocks) for (size_t k=block.start;k<block.start+block.size;k++)
            peak=std::max(peak,std::abs(direction[k])/block.scale);
        const double h=1e-5/peak;
        real_t *data;
        VecGetArray(v.v,&data);
        std::copy(direction.begin(),direction.end(),data);
        VecRestoreArray(v.v,&data);
        if (diag_prec) diag_prec->ScaleUnknownVector(v.v);
        MatMult(jacobian->mat(),v.v,product.v);
        // R(x+h*v) sees the representable displacement of x. Correct its
        // direction using the analytic sparse Jacobian, whose stiff angular
        // diffusion and transient entries otherwise amplify rounding by 1/h.
        VecGetArray(v.v,&data);
        for (size_t k=0;k<n;k++) {
            trial[k]=x0[k]+h*direction[k];
            data[k]=direction[k]-(trial[k]-x0[k])/h;
        }
        VecRestoreArray(v.v,&data);
        if (diag_prec) diag_prec->ScaleUnknownVector(v.v);
        MatMult(jacobian->mat(),v.v,rounding.v);
        StoreSolution(trial.data());
        RebuildTerms(t,dt);
        ++krylovProducts;
        ++residuals;
        Array finiteDifference(n);
        for (auto &block:kinetic) {
            Array r(block.size);
            unknown_equations->at(block.id)->SetVectorElements(r.data(),unknowns);
            double denom=h*(diag_prec?diag_prec->GetEquationScale(block.id):1.);
            for (size_t i=0;i<block.size;i++) finiteDifference[block.start+i]=(r[i]-base[block.start+i])/denom;
        }
        const real_t *correction;
        VecGetArrayRead(rounding.v,&correction);
        VecGetArray(product.v,&data);
        for (const auto &block:kinetic) for (size_t k=block.start;k<block.start+block.size;k++)
            data[k]=finiteDifference[k]+correction[k];
        VecRestoreArray(product.v,&data);
        VecRestoreArrayRead(rounding.v,&correction);
        if (inverter->SolveFactored(product.v,sol.v))
            throw SolverException("MKL factor application failed in kinetic Krylov solve.");
        if (diag_prec) diag_prec->UnscaleUnknownVector(sol.v);
        VecGetArray(sol.v,&data);
        Array result(data,data+n);
        VecRestoreArray(sol.v,&data);
        return result;
    };
    std::vector<Array> basis{b},H(depth+1,Array(depth));
    for (auto &x:basis[0]) x/=norm;
    Array cs(depth),sn(depth),g(depth+1); g[0]=norm;
    int used=0;
    try {
        for (int j=0;j<depth;j++) {
            Array w=action(basis[j]);
            for (int pass=0;pass<2;pass++) for (int i=0;i<=j;i++) {
                double a=dot(w,basis[i]); H[i][j]+=a;
                for (size_t k=0;k<n;k++) w[k]-=a*basis[i][k];
            }
            H[j+1][j]=std::sqrt(dot(w,w));
            if (!std::isfinite(H[j+1][j])) break;
            bool terminate=H[j+1][j]<1e-12;
            if (!terminate) {
                for (auto &x:w) x/=H[j+1][j];
                basis.push_back(std::move(w));
            }
            for (int i=0;i<j;i++) {
                double a=H[i][j],z=H[i+1][j];
                H[i][j]=cs[i]*a+sn[i]*z; H[i+1][j]=-sn[i]*a+cs[i]*z;
            }
            double r=std::hypot(H[j][j],H[j+1][j]);
            if (!(r>1e-18)) break;
            cs[j]=H[j][j]/r; sn[j]=H[j+1][j]/r; H[j][j]=r;
            g[j+1]=-sn[j]*g[j]; g[j]*=cs[j];
            used=j+1;
            if (terminate || std::abs(g[j+1])<.04*norm) break;
        }
    } catch (FVM::FVMException&) {
        // A directional trial may leave the admissible density/temperature
        // domain. The original Newton correction is still available.
        used=0;
    }
    StoreSolution(x0);
    // In the cooling solve the next operation is the correction followed
    // by a full rebuild at the new iterate. Callbacks still see fresh terms.
    if (!recovery || !callbacks_iterationFinished.empty()) RebuildTerms(t,dt);
    if (!used || std::abs(g[used])>.8*norm) return;
    Array coeff(used);
    for (int i=used-1;i>=0;i--) {
        double rhs=g[i];
        for (int j=i+1;j<used;j++) rhs-=H[i][j]*coeff[j];
        coeff[i]=rhs/H[i][i];
    }
    std::fill_n(dx,n,0.);
    for (int i=0;i<used;i++) for (size_t k=0;k<n;k++) dx[k]+=coeff[i]*basis[i][k];
}
