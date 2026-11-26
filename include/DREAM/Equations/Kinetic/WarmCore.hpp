#ifndef DREAM_WARM_CORE_HPP
#define DREAM_WARM_CORE_HPP
#include "FVM/Grid/Grid.hpp"
#include "FVM/Matrix.hpp"
#include <array>
#include <vector>
namespace DREAM {
    /** Three-moment closure stored on the original cells for restart and for
     * existing DREAM distribution moments. Only three combinations have time
     * derivatives. All orthogonal combinations obey algebraic constraints. */
    class WarmCoreSurface {
        using Triple=std::array<double,3>;
        std::vector<int> index;
        std::vector<Triple> moment,lift;
        std::vector<double> volume,model,dTemperature,dEnergy;
        std::array<size_t,3> pivot;
        std::vector<Triple> interpolateLift;
        void SelectMomentRows();
        double escale,pscale,temperature,energy;
    public:
        WarmCoreSurface(FVM::Grid*,double,len_t ir,len_t offset);
        void Reconstruct(const double*);
        void Initialize(double*);
        void ProjectResidual(const double*,double*,double,bool solveBasis=false) const;
        void ProjectMatrix(FVM::Matrix*,int,double) const;
        void DiagnosticJacobian(FVM::Matrix *m,bool thermal,len_t ir) const {
            const auto &d=thermal?dTemperature:dEnergy;
            for (size_t i=0;i<index.size();i++) m->SetElement(ir,index[i],d[i]);
        }
        len_t CellCount() const { return index.size(); }
        double Temperature() const { return temperature; }
        double Energy() const { return energy; }
    };

    class WarmCore {
        std::vector<WarmCoreSurface> surfaces;
    public:
        WarmCore(FVM::Grid *g,double cut) {
            len_t offset=0;
            for (len_t ir=0;ir<g->GetNr();ir++) {
                surfaces.emplace_back(g,cut,ir,offset);
                offset+=g->GetMomentumGrid(ir)->GetNCells();
            }
        }
        void Reconstruct(const double *f) { for (auto &s:surfaces) s.Reconstruct(f); }
        void Initialize(double *f) { for (auto &s:surfaces) s.Initialize(f); }
        void ProjectResidual(const double *f,double *r,double dt,bool solveBasis=false) const {
            for (const auto &s:surfaces) s.ProjectResidual(f,r,dt,solveBasis);
        }
        void ProjectMatrix(FVM::Matrix *m,int offset,double dt) const {
            for (const auto &s:surfaces) s.ProjectMatrix(m,offset,dt);
        }
        void DiagnosticJacobian(FVM::Matrix *m,bool thermal) const {
            for (len_t ir=0;ir<surfaces.size();ir++) surfaces[ir].DiagnosticJacobian(m,thermal,ir);
        }
        len_t CellCount() const {
            len_t count=0;
            for (const auto &s:surfaces) count=std::max(count,s.CellCount());
            return count;
        }
        double Temperature(len_t ir=0) const { return surfaces.at(ir).Temperature(); }
        double Energy(len_t ir=0) const { return surfaces.at(ir).Energy(); }
    };
}
#endif
