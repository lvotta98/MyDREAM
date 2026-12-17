// Test the instantaneous self-collision residual on closed cylindrical boxes.
// Outputs signed rates per relativistic collision time, nu=A*n/(4*pi).
#include "DREAM/Equations/Kinetic/BraamsKarney.hpp"

#include <cmath>
#include <iostream>
#include <string>

using BK = DREAM::BraamsKarney;

void check(int np, int nx, double pmax, const std::string &state) {
    BK::Vector pf, xf;
    for (int i=0; i<=np; ++i)
        pf.push_back(pmax*std::pow(static_cast<double>(i)/np,1.15));
    for (int j=0; j<=nx; ++j)
        xf.push_back(-std::cos(M_PI*j/nx));
    BK kernel(pf, xf, state=="beams" ? std::min(24,nx/2) : 3);
    const auto &p=kernel.Momentum(), &x=kernel.Pitch(), &vol=kernel.Volumes();
    BK::Vector f, energy, parallel, perturb;
    double n=0, w=0, unsignedMomentum=0;
    const double thetaB=10/510.99895, boost=3*std::sqrt(2*thetaB);
    for (double mu : x) for (double q : p) {
        const double gamma=std::hypot(1.,q), kinetic=q*q/(gamma+1);
        const double z=q*mu;
        const double fMax=std::exp(-kinetic/0.12);
        const double thetaFactor=0.02*std::cos(8*q)*0.5*(3*mu*mu-1);
        double value=fMax;
        if (state=="perturbation") value*=1+thetaFactor;
        if (state=="beams") {
            const double base=(1-std::hypot(1.,boost)*gamma)/thetaB;
            const double shift=boost*z/thetaB;
            value=std::exp(base+shift)+0.40*std::exp(base-shift);
        }
        const auto i=f.size();
        f.push_back(value);
        energy.push_back(kinetic);
        parallel.push_back(z);
        perturb.push_back(thetaFactor);
        n+=vol[i]*value;
        w+=vol[i]*value*kinetic;
        unsignedMomentum+=vol[i]*value*std::abs(z);
    }
    const double nu=3.759274274473965e-19*n/2;  // n excludes the common 2π
    double dN=0,dW=0,dP=0,pairFlux=0,fluxAbs=0,decay=0;
    BK::Vector change(f.size(),0);
    for (const auto &face : kernel.Flux(f.data(),1)) {
        double flux=0;
        for (auto [cell,coefficient] : face.stencil) flux+=coefficient*f[cell];
        flux*=face.area;
        change[face.left]-=flux;
        change[face.right]+=flux;
        fluxAbs+=std::abs(flux)*std::abs(energy[face.right]-energy[face.left]);
        pairFlux+=flux*(energy[face.right]-energy[face.left]);
    }
    for (size_t i=0;i<f.size();i++) {
        dN+=change[i];
        dW+=change[i]*energy[i];
        dP+=change[i]*parallel[i];
        decay+=change[i]*perturb[i];
    }
    if (std::abs(dW-pairFlux)>1e-10*nu*w)
        throw std::runtime_error("Face and cell energy quadratures disagree.");
    std::cout<<np<<','<<nx<<','<<pmax<<','<<state<<','<<dN/(nu*n)<<','
             <<dW/(nu*w)<<','<<dP/(nu*unsignedMomentum)<<','<<fluxAbs/(nu*w)
             <<','<<decay/(nu*n)<<'\n';
}

int main() {
    std::cout << "np,nxi,pmax,initial_state,dN_over_nu_N,dW_over_nu_W,"
              << "dP_over_nu_Punsigned,absolute_face_energy_flux_over_nu_W,"
              << "perturbation_projection_over_nu_N\n";
    for (auto state : {"equilibrium","perturbation","beams"}) {
        for (auto n : {24,48,96}) check(n,n/2,3.,state);
        check(128,48,4.,state);
    }
}
