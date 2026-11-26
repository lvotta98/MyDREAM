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
    class WarmCore {
        using Triple=std::array<double,3>;
        std::vector<int> index;
        std::vector<Triple> moment,lift;
        std::vector<double> volume,model,dTemperature,dEnergy;
        std::array<size_t,3> pivot;
        std::vector<Triple> interpolateLift;
        void SelectMomentRows();
        double escale,pscale,temperature,energy;
    public:
        WarmCore(FVM::Grid*,double);
        void Reconstruct(const double*);
        void Initialize(double*);
        void ProjectResidual(const double*,double*,double,bool solveBasis=false) const;
        void ProjectMatrix(FVM::Matrix*,int,double) const;
        void DiagnosticJacobian(FVM::Matrix *m,bool thermal) const {
            const auto &d=thermal?dTemperature:dEnergy;
            for (size_t i=0;i<index.size();i++) m->SetElement(0,index[i],d[i]);
        }
        len_t CellCount() const { return index.size(); }
        double Temperature() const { return temperature; }
        double Energy() const { return energy; }
    };
}
#endif
