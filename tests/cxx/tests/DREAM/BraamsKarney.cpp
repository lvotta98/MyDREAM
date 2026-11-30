#include "BraamsKarney.hpp"
#include "DREAM/Equations/Kinetic/BraamsKarney.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

bool DREAMTESTS::_DREAM::BraamsKarney::Run(bool) {
    using Kernel=DREAM::BraamsKarney;
    Kernel::Vector pf, xf;
    constexpr int np=24, nx=14;
    for (int i=0; i<=np; i++) pf.push_back(3*std::pow(double(i)/np,1.3));
    for (int j=0; j<=nx; j++) xf.push_back(-std::cos(M_PI*j/nx));
    Kernel kernel(pf,xf,5);
    Kernel::Vector initial, reflected;
    for (double xi : kernel.Pitch()) for (double p : kernel.Momentum()) {
        const double thermal=1e19*std::exp(-p*p);
        initial.push_back(thermal*(1+.2*xi*p));
        reflected.push_back(thermal*(1-.2*xi*p));
    }
    auto rate=[&](const Kernel::Vector &f) {
        Kernel::Vector result(f.size());
        for (const auto &face : kernel.Flux(f.data(),15.)) {
            double flux=0;
            for (auto [cell,weight] : face.stencil) flux+=weight*f[cell];
            result[face.left]-=face.area*flux;
            result[face.right]+=face.area*flux;
        }
        return result;
    };
    const auto forward=rate(initial), backward=rate(reflected);
    double error=0, norm=0;
    for (int j=0;j<nx;j++) for (int i=0;i<np;i++) {
        error+=std::abs(forward[j*np+i]-backward[(nx-1-j)*np+i]);
        norm+=std::abs(forward[j*np+i]);
    }
    const double balance=std::abs(std::accumulate(forward.begin(),forward.end(),0.));
    if (!(norm>0 && balance<1e-13*norm && error<1e-8*norm)) {
        PrintError("BK reflection or closed-box conservation failed (%.3e, %.3e).",error/norm,balance/norm);
        return false;
    }
    PrintOK("BK preserves pitch reflection and particle balance on a graded grid.");
    kernel.PrepareFittedFlux();
    Kernel::Vector delta(initial.size(),0);
    for (int j=0;j<nx;j++) delta[j*np]=1e21;
    for (const auto &f:{initial,delta}) {
        double energy=0,throughput=0;
        for (const auto &face:kernel.FittedFlux(f.data(),15.,.04)) {
            const double l=face.stencil[0].second,r=face.stencil[1].second;
            if (!(l>=0 && r<=0)) {PrintError("BK transition rate changes sign."); return false;}
            const double a=kernel.Momentum()[face.left%np], b=kernel.Momentum()[face.right%np];
            double de=(b-a)*(b+a)/(std::hypot(1.,a)+std::hypot(1.,b));
            double amount=de*face.area*(l*f[face.left]+r*f[face.right]);
            energy+=amount; throughput+=std::abs(amount);
        }
        if (std::abs(energy)>1e-10*throughput) {PrintError("Fitted BK violates energy conservation."); return false;}
    }
    PrintOK("Fitted BK preserves nonnegative face rates and the closed energy moment.");
    return true;
}
