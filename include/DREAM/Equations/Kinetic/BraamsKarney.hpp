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
        };
        BraamsKarney(Vector momentumFaces, Vector pitchFaces, int modes);
        void SetAbsorbingOuterFace() { absorbingOuter=true; }
        Potentials SolvePotentials(const double *background) const;
        // Stencils give outward physical flux for a test distribution a.
        std::vector<Face> Flux(const double *background, double coulombLog) const;
        const Vector& Volumes() const { return volume; }
        const Vector& MomentumFaces() const { return pf; }
        const Vector& PitchFaces() const { return xf; }
        const Vector& Momentum() const { return p; }
        const Vector& Pitch() const { return x; }
    private:
        bool absorbingOuter=false;
        Vector pf, xf, p, x, volume, project;
        int np, nx, modes;
        struct Mode {
            Potentials boundary;
            std::array<Vector,3> inverse;
        };
        std::vector<Mode> systems;
        struct Stencil {
            std::array<int,5> index;
            std::array<std::array<double,5>,3> weights;
        };
        std::vector<Stencil> centreStencil, faceStencil;
        Stencil radialStencil(double point, int centre, int mode) const;
    };
}
#endif
