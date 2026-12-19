#include "BraamsKarney.hpp"
#include "DREAM/Equations/Kinetic/BraamsKarney.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace {
    // A weak positive tail in initially empty cells probes the derivative
    // of the energy constraint below the old activation threshold.
    std::pair<double,double> weakTail(double temperature) {
        using Kernel = DREAM::BraamsKarney;
        const int np=120, nx=8;
        const double theta=temperature/510998.95;
        Kernel::Vector pf(np+1), xf(nx+1), base, tail;
        for (int i=0;i<=np;i++) pf[i]=1.8*std::pow(double(i)/np,1.55);
        for (int j=0;j<=nx;j++) xf[j]=2.*j/nx-1.;
        Kernel kernel(pf,xf,6);
        kernel.PrepareFittedFlux();
        const auto &vol=kernel.Volumes();
        for (double x:kernel.Pitch()) for (double p:kernel.Momentum()) {
            double r=(p-1.2)/.15;
            base.push_back(std::exp(-p*p/(theta*(1+std::hypot(1.,p)))));
            tail.push_back((.6+.3*x)*std::pow(std::max(0.,1-r*r),3));
        }
        auto normalize=[&](Kernel::Vector &f,double n) {
            double total=2*M_PI*std::inner_product(f.begin(),f.end(),vol.begin(),0.);
            for (double &v:f) v*=n/total;
        };
        normalize(base,2e19);
        normalize(tail,2e13);
        const auto test=kernel.FittedFlux(base.data(),15.,theta);
        const auto field=kernel.FittedFlux(tail.data(),15.,theta,base.data(),&test);
        double worst=0.,balance=0.;
        for (double h:{.01,.005}) {
            auto state=base;
            for (size_t i=0;i<state.size();i++) state[i]+=h*tail[i];
            const auto full=kernel.FittedFlux(state.data(),15.,theta);
            long double energy=0,traffic=0,defect=0,norm=0;
            for (size_t k=0;k<full.size();k++) {
                const auto &face=full[k];
                int l=face.left, r=face.right;
                long double flux=face.FittedNet(state[l],state[r]);
                long double fd=(flux-test[k].FittedNet(base[l],base[r]))/h;
                long double linear=test[k].FittedNet(tail[l],tail[r])
                    +field[k].stencil[0].second*base[l];
                defect+=face.area*std::abs(fd-linear);
                norm+=face.area*std::abs(linear);
                double a=kernel.Momentum()[l%np], b=kernel.Momentum()[r%np];
                double w=face.area*(b-a)*(b+a)/(std::hypot(1.,a)+std::hypot(1.,b));
                energy+=w*flux;
                traffic+=w*(face.stencil[0].second*state[l]-face.stencil[1].second*state[r]);
            }
            if (!(norm>0 && traffic>0 && defect>=0 && std::isfinite(energy))) return {1,1};
            worst=std::max(worst,double(defect/norm));
            balance=std::max(balance,double(std::abs(energy)/traffic));
        }
        return {worst,balance};
    }

    // Collision-only equilibrium check on the same graded cylindrical grids as
    // tests/physics/bk_relaxation. Return rates per reference thermal time.
    std::pair<double,double> driftingResidual(int np, int nx) {
        using Kernel = DREAM::BraamsKarney;
        const double theta = 0.08, boost = 0.28, density = 2e19, logLambda = 15;
        Kernel::Vector pf(np+1), xf(nx+1);
        for (int i=0; i<=np; i++) pf[i] = 4*std::pow(double(i)/np, 1.25);
        for (int j=0; j<=nx; j++) xf[j] = -std::cos(M_PI*j/nx);
        Kernel kernel(pf, xf, 12);
        kernel.PrepareFittedFlux();
        Kernel::Vector f, parallel;
        for (double xi : kernel.Pitch()) for (double p : kernel.Momentum()) {
            parallel.push_back(p*xi);
            f.push_back(std::exp((1-std::hypot(1.,boost)*std::hypot(1.,p)+boost*p*xi)/theta));
        }
        const auto &volume = kernel.Volumes();
        double integral = 2*M_PI*std::inner_product(f.begin(), f.end(), volume.begin(), 0.);
        for (auto &value : f) value *= density/integral;

        // Each entry holds the time derivative of integrated cell population.
        Kernel::Vector rate(f.size(), 0.);
        for (const auto &face : kernel.FittedFlux(f.data(), logLambda, theta)) {
            const double flux = 2*M_PI*face.area*(face.stencil[0].second*f[face.left]
                + face.stencil[1].second*f[face.right]);
            rate[face.left] -= flux;
            rate[face.right] += flux;
        }
        double l1 = 0., momentum = 0., momentumRate = 0.;
        for (size_t i=0; i<f.size(); i++) {
            l1 += std::abs(rate[i]);
            momentum += 2*M_PI*volume[i]*parallel[i]*f[i];
            momentumRate += parallel[i]*rate[i];
        }
        const double nu = density*3.759274274473965e-19*logLambda/(4*M_PI);
        const double tau = std::pow(2*theta, 1.5)/nu;
        return {tau*l1/density, tau*momentumRate/momentum};
    }
}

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
    for (double T:{100.,10.}) {
        auto [relative,energy]=weakTail(T);
        PrintStatus("Weak BK tail %.0f eV: face error %.6e, energy defect %.6e",T,relative,energy);
        if (!(relative<1e-5 && energy<2e-14)) {
            PrintError("Weak BK tail derivative or closed energy balance failed.");
            return false;
        }
    }
    double coarse = 0.;
    for (auto [npTest,nxTest] : {std::pair{24,16}, {48,16}, {24,32}, {48,32}, {96,64}}) {
        auto [error, momentumRate] = driftingResidual(npTest, nxTest);
        PrintStatus("Drifting equilibrium %dx%d: tau ||C||_1/n = %.6e, tau Pdot/P = %+.6e",
            npTest, nxTest, error, momentumRate);
        if (npTest==24 && nxTest==16) coarse = error;
        if (!(std::isfinite(error) && std::isfinite(momentumRate)) ||
            (npTest==96 && (error > std::max(1e-10, 0.25*coarse) || error > 0.01 || std::abs(momentumRate) > 5e-4))) {
            PrintError("Fitted BK drifting-equilibrium residual failed refinement.");
            return false;
        }
    }
    return true;
}
