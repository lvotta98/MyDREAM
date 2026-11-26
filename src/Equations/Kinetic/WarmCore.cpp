#include "DREAM/Equations/Kinetic/WarmCore.hpp"
#include "DREAM/Constants.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
using namespace DREAM;

WarmCoreSurface::WarmCoreSurface(FVM::Grid *g,double cut,len_t ir,len_t offset) : escale(cut*cut/(1+std::hypot(1.,cut))),pscale(cut) {
    auto *m=g->GetMomentumGrid(ir);
    int end=0;
    while (end<(int)m->GetNp1() && m->GetP1(end)<cut) end++;
    if (end<2 || end==(int)m->GetNp1() || std::abs(m->GetP1_f(end)-cut)>1e-10*cut)
        throw FVM::FVMException("The warm-core interface must be an interior hot-grid face enclosing at least two momentum cells.");
    for (len_t j=0;j<m->GetNp2();j++) for (int i=0;i<end;i++) {
        const double vol=g->GetVp(ir,i,j)/g->GetVpVol(ir)*m->GetDp1(i)*m->GetDp2(j);
        if (vol==0 || g->IsNegativePitchTrappedIgnorableCell(ir,j)) continue;
        const double p=m->GetP1(i);
        const double pitch=m->GetP2(j)*g->GetBA_xi_f1(ir)[j*(m->GetNp1()+1)+i+1];
        index.push_back(offset+j*m->GetNp1()+i);
        volume.push_back(vol);
        moment.push_back({1,p*p/((1+std::hypot(1.,p))*escale),p*pitch/pscale});
    }
    model.resize(index.size());
    lift.resize(index.size());
}

void WarmCoreSurface::Reconstruct(const double *f) {
    Triple moments{};
    for (size_t i=0;i<index.size();i++) for (int k=0;k<3;k++)
        moments[k]+=volume[i]*f[index[i]]*moment[i][k];
    const double density=moments[0];
    if (!(density>0) || !std::isfinite(density))
        throw FVM::FVMException("Warm-core moments require finite positive density.");
    energy=moments[1]*escale*Constants::me*Constants::c*Constants::c;
    double targetE=moments[1]/density,targetP=moments[2]/density;
    double beta=0,flow=0;
    // Damped Newton minimization of the log-partition function. Scale out
    // density before computing the covariance, including for dilute cores.
    auto evaluate=[&](double b,double h,Triple &cov,double &e,double &p) {
        double shift=-std::numeric_limits<double>::infinity();
        for (auto v:moment) shift=std::max(shift,b*v[1]+h*v[2]);
        double z=0;
        e=p=0;
        cov={};
        for (size_t i=0;i<index.size();i++) {
            auto v=moment[i];
            model[i]=std::exp(b*v[1]+h*v[2]-shift);
            double n=volume[i]*model[i];
            z+=n;
            e+=n*v[1];
            p+=n*v[2];
        }
        e/=z; p/=z;
        for (size_t i=0;i<index.size();i++) {
            model[i]/=z;
            double n=volume[i]*model[i],de=moment[i][1]-e,dp=moment[i][2]-p;
            cov[0]+=n*de*de; cov[1]+=n*dp*de; cov[2]+=n*dp*dp;
        }
        return std::hypot(e-targetE,p-targetP);
    };
    Triple cv;
    double e,p;
    double norm=evaluate(beta,flow,cv,e,p);
    for (int iter=0;norm>3e-14;iter++) {
        const double det=cv[0]*cv[2]-cv[1]*cv[1];
        if (iter>=80 || !(det>0)) throw FVM::FVMException("Warm-core moments lie outside the resolved moment domain.");
        double db=(cv[2]*(targetE-e)-cv[1]*(targetP-p))/det;
        double dh=(cv[0]*(targetP-p)-cv[1]*(targetE-e))/det;
        double step=1,trial;
        do {
            trial=evaluate(beta+step*db,flow+step*dh,cv,e,p);
            if (trial<norm) break;
            step*=.5;
        } while (step>1e-10);
        if (!(trial<norm)) throw FVM::FVMException("Maximum-entropy warm-core reconstruction did not converge.");
        beta+=step*db; flow+=step*dh; norm=trial;
    }
    double det=cv[0]*cv[2]-cv[1]*cv[1];
    for (size_t i=0;i<index.size();i++) {
        double de=moment[i][1]-e,dp=moment[i][2]-p;
        double a=(de*cv[2]-dp*cv[1])/det,b=(dp*cv[0]-de*cv[1])/det;
        lift[i]={model[i]*(1-a*e-b*p),model[i]*a,model[i]*b};
        model[i]*=density;
    }
    SelectMomentRows();
    double invTheta=-beta/escale,boost=flow/pscale;
    if (!(invTheta>std::abs(boost))) throw FVM::FVMException("Warm-core maximum entropy fit has no positive rest-frame temperature.");
    const double metric=invTheta*invTheta-boost*boost;
    temperature=Constants::mc2inEV/std::sqrt(metric);
    dTemperature.resize(index.size()); dEnergy.resize(index.size());
    for (size_t i=0;i<index.size();i++) {
        const double de=moment[i][1]-e,dp=moment[i][2]-p;
        const double db=(cv[2]*de-cv[1]*dp)/det/escale;
        const double dh=(cv[0]*dp-cv[1]*de)/det/pscale;
        dTemperature[i]=temperature*(invTheta*db+boost*dh)/metric*volume[i]/density;
        dEnergy[i]=volume[i]*moment[i][1]*escale*Constants::me*Constants::c*Constants::c;
    }
}

void WarmCoreSurface::Initialize(double *f) {
    Reconstruct(f);
    for (size_t i=0;i<index.size();i++) f[index[i]]=model[i];
}

// Choose three independent rows of L by pivoted orthogonalization. These
// rows span the three-dimensional image of the moment reconstruction.
void WarmCoreSurface::SelectMomentRows() {
    using T = Triple;
    const auto dot=[](const T& a,const T& b) {return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];};
    const auto cross=[](const T& a,const T& b) -> T {
        return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
    };
    std::array<T,3> orthogonal;
    for (int k=0;k<3;k++) {
        double best=0;
        for (size_t i=0;i<lift.size();i++) {
            T v=lift[i];
            for (int j=0;j<k;j++) {
                double projection=dot(v,orthogonal[j]);
                for (int m=0;m<3;m++) v[m]-=projection*orthogonal[j][m];
            }
            double norm=dot(v,v);
            if (norm>best) { best=norm; pivot[k]=i; orthogonal[k]=v; }
        }
        if (!(best>0)) throw FVM::FVMException("Singular warm-core moment lift.");
        for (double &entry:orthogonal[k]) entry/=std::sqrt(best);
    }
    std::array<T,3> dual;
    for (int k=0;k<3;k++) dual[k]=cross(lift[pivot[(k+1)%3]],lift[pivot[(k+2)%3]]);
    double determinant=dot(lift[pivot[0]],dual[0]);
    interpolateLift.resize(index.size());
    for (size_t i=0;i<index.size();i++) for (int k=0;k<3;k++)
        interpolateLift[i][k]=dot(lift[i],dual[k])/determinant;
}

void WarmCoreSurface::ProjectResidual(const double *f,double *r,double dt,bool solveBasis) const {
    Triple rate{}, defect{};
    for (int k=0;k<3;k++) defect[k]=(f[index[pivot[k]]]-model[pivot[k]])/dt;
    for (size_t j=0;j<index.size();j++) for (int k=0;k<3;k++)
        rate[k]+=volume[j]*moment[j][k]*r[index[j]];
    for (size_t i=0;i<index.size();i++) {
        double value=(f[index[i]]-model[i])/dt;
        if (!solveBasis) {
            for (int k=0;k<3;k++) value+=lift[i][k]*rate[k];
        } else if (std::find(pivot.begin(),pivot.end(),i)!=pivot.end()) {
            value=0;
            for (int k=0;k<3;k++) value+=lift[i][k]*rate[k];
        } else {
            for (int k=0;k<3;k++) value-=interpolateLift[i][k]*defect[k];
        }
        r[index[i]]=value;
    }
}

void WarmCoreSurface::ProjectMatrix(FVM::Matrix *matrix,int offset,double dt) const {
    // Left-transform the projected Picard system before factorization.
    // B L = I, B(f-M) = 0. Three rows enforce B R = 0. Subtracting
    // L_i (L_pivot)^-1 times the pivot defects gives a four-entry
    // algebraic row at every other core cell. The accepted-state check
    // evaluates the original physical projected residual.
    Mat mat=matrix->mat();
    std::map<PetscInt,Triple> integrated;
    std::vector<PetscInt> active;
    for (size_t j=0;j<index.size();j++) {
        PetscInt row=offset+index[j],n;
        active.push_back(row);
        const PetscInt *cols;
        const PetscScalar *v;
        MatGetRow(mat,row,&n,&cols,&v);
        for (PetscInt c=0;c<n;c++) for (int k=0;k<3;k++)
            integrated[cols[c]][k]+=volume[j]*moment[j][k]*v[c];
        MatRestoreRow(mat,row,&n,&cols,&v);
    }
    MatSetOption(mat,MAT_NEW_NONZERO_ALLOCATION_ERR,PETSC_FALSE);
    MatZeroRows(mat,active.size(),active.data(),0,nullptr,nullptr);
    for (size_t i=0;i<index.size();i++) {
        if (std::find(pivot.begin(),pivot.end(),i)!=pivot.end()) {
            for (const auto &[col,a]:integrated) {
                double value=0;
                for (int k=0;k<3;k++) value+=lift[i][k]*a[k];
                MatSetValue(mat,active[i],col,value,INSERT_VALUES);
            }
        } else {
            PetscInt cols[4]={active[i],active[pivot[0]],active[pivot[1]],active[pivot[2]]};
            PetscScalar vals[4]={1/dt,-interpolateLift[i][0]/dt,-interpolateLift[i][1]/dt,-interpolateLift[i][2]/dt};
            MatSetValues(mat,1,&active[i],4,cols,vals,INSERT_VALUES);
        }
    }
    MatAssemblyBegin(mat,MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(mat,MAT_FINAL_ASSEMBLY);
    MatSetOption(mat,MAT_NEW_NONZERO_ALLOCATION_ERR,PETSC_TRUE);
}
