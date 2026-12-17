// Exercise the production BK kernel at interior faces of a graded cylinder.
#include "DREAM/Equations/Kinetic/BraamsKarney.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    const bool fitted = std::string(argv[2])=="fitted";
    const bool isotropic = fitted || std::string(argv[2])=="isotropic";
    using BK = DREAM::BraamsKarney;
    const int n = std::stoi(argv[1]);
    BK::Vector pf, xf;
    for (int k=0; k<=n; ++k) {
        const double fraction = static_cast<double>(k)/n;
        pf.push_back(3*std::pow(fraction, 1.3));
        xf.push_back(-std::cos(M_PI*fraction));
    }
    BK kernel(pf, xf, 3);
    const auto &p=kernel.Momentum(), &x=kernel.Pitch();
    BK::Vector background;
    for (double xi : x) for (double q : p) {
        const double z=q*xi;
        const double anisotropy=isotropic ? 1.0 : 1+0.6*z+0.125*(3*z*z-q*q);
        background.push_back(std::exp(-q*q)*std::pow(1-q*q/9, 2)*anisotropy);
    }
    if (fitted) {
        kernel.PrepareFittedFlux();
        auto flux=kernel.FittedFlux(background.data(),1.,.25);
        for (auto &face:flux) if (face.right==n*(n/3)+n/2 && face.right-face.left==1) {
            std::cout<<std::setprecision(16)<<pf[n/2]<<' '<<x[n/3]<<' '<<face.drift<<' '
                <<face.conductance*(p[n/2]-p[n/2-1])<<' '<<face.stencil[0].second+face.stencil[1].second<<'\n';
        }
        return 0;
    }
    const auto h=kernel.SolvePotentials(background.data());
    const auto faces=kernel.Flux(background.data(), 1.0);
    std::cout << std::setprecision(16);
    for (int i : {0,n/2,n-1,n}) for (double xi : {-0.52,0.52}) {
        std::cout << "H " << (i==n ? pf.back() : p[i]) << ' ' << xi;
        for (const auto &v : h) {
            const double value=v[i]+xi*v[n+1+i]+0.5*(3*xi*xi-1)*v[2*(n+1)+i];
            std::cout << ' ' << value;
        }
        std::cout << '\n';
    }
    for (const auto &face : faces) {
        const int i=face.right%n, j=face.right/n;
        if (i!=n/2 || j!=n/3) continue;
        const bool radial = face.right-face.left==1;
        const double q=radial ? pf[i] : p[i], xi=radial ? x[j] : xf[j];
        double friction=0, d_p=0, d_x=0;
        // For affine test functions the gradient and face interpolation are exact.
        for (auto [cell,coefficient] : face.stencil) {
            friction+=coefficient;
            d_p-=coefficient*(p[cell%n]-q);
            d_x-=coefficient*(x[cell/n]-xi);
        }
        std::cout << (radial ? "P " : "X ") << q << ' ' << xi << ' '
                  << friction << ' ' << d_p << ' ' << d_x << '\n';
    }
}
