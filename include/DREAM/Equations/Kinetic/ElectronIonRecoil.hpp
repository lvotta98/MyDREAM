#ifndef DREAM_ELECTRON_ION_RECOIL_HPP
#define DREAM_ELECTRON_ION_RECOIL_HPP
#include <cmath>

namespace DREAM::ElectronIonRecoil {
    inline double phi(double x) {
        return x==0 ? 1 : -std::expm1(-x)/x;
    }

    // Fraction of a nonrelativistic Maxwellian ion population slower than
    // the test particle. The small-x expansion avoids subtracting two O(x)
    // terms in a result of order x^3.
    inline double slower(double x) {
        if (x>6) return 1.;
        const double a=2/std::sqrt(M_PI), y=x*x;
        if (x<.02) return 2*a*x*y*(1./3+y*(-1./5+y*(1./14-y/54)));
        return std::erf(x)-a*x*std::exp(-y);
    }

    // Average P(3/2,a u) with weight exp(-u), u=E/Tstar. Integration
    // by parts resolves the whole low-speed transition even if it lies
    // inside the first cell. Use the complementary CDF for the last term.
    inline double meanSlower(double a,double l,double r) {
        if (a*l>36) return 1.;
        auto upper=[](double t) {
            double x=std::sqrt(t);
            return std::erfc(x)+2/std::sqrt(M_PI)*x*std::exp(-t);
        };
        double b=a/(1+a);
        double value=slower(std::sqrt(a*l))-std::exp(l-r)*slower(std::sqrt(a*r))+
            b*std::sqrt(b)*std::exp(l)*(upper((1+a)*l)-upper((1+a)*r));
        return value/(-std::expm1(l-r));
    }

    // Downward coefficient for a cell inventory. Multiply by
    // 4 pi r_e^2 c lnLambda * sum(n_q q^2) * m_e/m_i. Energies are eV.
    // The upward coefficient follows by discrete detailed balance.
    inline double downward(double left,double right,double volume,
            double Ti,double Tstar,double mc2,double massRatio,bool first) {
        const double d=right-left,z=d/Ti, low=first?0.:left;
        const double mid=.5*(low+right), gamma=1+mid/mc2;
        // Freeze the two slowly varying relativistic factors at the
        // interval midpoint. Integrate the Maxwellian speed factor.
        const double a=massRatio*(Tstar/Ti)*(1+mid/(2*mc2))/(gamma*gamma);
        const double bare=slower(std::sqrt(a*mid/Tstar));
        const double sg=4*M_PI*gamma*gamma/(volume*(-std::expm1(-z)));
        // Integrate the fitted thermal work over the energy interval.
        // Include [0,E_0] in the first interval. Fade this quadrature
        // correction out in the tail so fast particles see the bare rate.
        const double r=right/Tstar;
        if (r>=24) return sg*bare;
        const double y=d/Tstar;
        const double fit=(right-low)/d*phi(-(right-low)/Tstar)*phi(z)/phi(z-y);
        const double u=r<=12?0.:(r-12)/12;
        const double w=u*u*(3-2*u);
        return sg*(w*bare+(1-w)*fit*meanSlower(a,low/Tstar,r));
    }
}
#endif
