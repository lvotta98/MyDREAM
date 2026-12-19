#ifndef DREAM_BRAAMSKARNEY_HPP
#define DREAM_BRAAMSKARNEY_HPP

#include <array>
#include <vector>

namespace DREAM {
    /** Local gyrotropic free-electron operator. Momenta are in m_e*c,
     * b is density per dimensionless momentum volume. The outer potential
     * kernels assume zero density beyond the last face. */
    class BraamsKarney {
    public:
        using Vector = std::vector<double>;
        using Potentials = std::array<Vector,5>;
        struct Face {
            int left, right;
            double area;
            std::vector<std::pair<int,double>> stencil;
            // Fitted physical flux = common*(aL-aR) + drift*a_upwind.
            // Keep the low bits until this subtraction, even though the
            // two entries of the frozen solver matrix are doubles.
            long double drift=0, conductance=0, common=0;
            long double FittedNet(long double aL, long double aR) const {
                return common*(aL-aR) + drift*(drift>=0 ? aL : aR);
            }
        };
        BraamsKarney(Vector momentumFaces, Vector pitchFaces, int modes);
        void SetAbsorbingOuterFace() { absorbingOuter=true; }
        Potentials SolvePotentials(const double *background) const;
        // Stencils give outward physical flux for a test distribution a.
        std::vector<Face> Flux(const double *background, double coulombLog) const;
        // Closed-grid positive two-point flux. At fixed theta, 'reference'
        // selects the field-particle derivative acting on that Maxwellian.
        std::vector<Face> FittedFlux(const double *background, double coulombLog,
            double theta, const double *reference=nullptr, const std::vector<Face> *test=nullptr) const;
        // Reuse caller-owned stencil storage across solver evaluations.
        void FittedFluxInto(std::vector<Face>&,const double *background,double coulombLog,
            double theta,const double *reference=nullptr,const std::vector<Face> *test=nullptr) const;
        void PrepareFittedFlux();
        const Vector& Volumes() const { return volume; }
        const Vector& MomentumFaces() const { return pf; }
        const Vector& PitchFaces() const { return xf; }
        const Vector& Momentum() const { return p; }
        const Vector& Pitch() const { return x; }
    private:
        bool absorbingOuter=false;
        Vector pf, xf, p, x, volume, project, pairKernel;
        Vector fittedVelocity, fittedEnergyGap;
        void BuildFlux(std::vector<Face>&,const double*, double, double, const double*) const;
        int np, nx, modes, optimization;
        struct Mode {
            Potentials boundary;
            std::array<Vector,3> inverse;
        };
        std::vector<Mode> systems;
        std::array<std::vector<std::array<double,3>>,2> angularBasis;
        struct Stencil {
            std::array<int,5> index;
            std::array<std::array<double,5>,3> weights;
        };
        std::vector<Stencil> centreStencil, faceStencil;
        Stencil radialStencil(double point, int centre, int mode) const;
    };
}
#endif
