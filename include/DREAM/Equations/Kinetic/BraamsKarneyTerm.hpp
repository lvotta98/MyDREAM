#ifndef DREAM_BRAAMSKARNEYTERM_HPP
#define DREAM_BRAAMSKARNEYTERM_HPP
#include "DREAM/Equations/CollisionQuantityHandler.hpp"
#include "DREAM/Equations/Kinetic/BraamsKarney.hpp"
#include "FVM/Equation/EquationTerm.hpp"
#include <map>
#include <memory>

namespace DREAM {
    class EquationSystem;
    class Settings;
    class BKSurface {
        using Vector=BraamsKarney::Vector;
        struct Sample {
            int cell, neighbour;
            double fraction;
        };
        struct Orbit {
            BraamsKarney kernel;
            double weight;
            std::vector<Sample> samples;
            Vector reference;
            std::vector<BraamsKarney::Face> referenceFlux;
        };
        FVM::Grid *hot, *runaway;
        CollisionQuantityHandler *ions;
        len_t hotId, reId;
        len_t ir, hotOffset, reOffset;
        int split;
        double logLambda, referenceTemperature;
        bool fittedFlux, followBulk, atomicPower, kineticTemperature, thermalLog;
        int prescribedReference;
        double cachedDensity = -1, cachedTemperature = -1, cachedLog = -1;
        Vector thermalWeight, particleEnergy, particlePressure;
        double MatchBulkTemperature(double pressure,Vector &shape) const;
        Vector volume, values, fieldResidual, hotTransfer, reTransfer;
        Vector sourceWork;
        std::vector<BraamsKarney::Face> fluxWork;
        // The last full fitted operator is reusable on a single orbit only
        // if the input populations and all external coefficients agree.
        bool cacheValid=false;
        double lastTemperature=0, lastLog=0;
        struct IonRates {
            bool boundDiffusion=false;
            Vector slowing,scatter;
        };
        IonRates lastRates;
        double fieldTransfer=0;
        std::vector<Orbit> orbits;
        std::vector<std::map<int,double>> rows;
        std::map<int,double> boundary;
        IonRates EvaluateIonRates(const Orbit&) const;
        void AddIons(Orbit&,std::vector<BraamsKarney::Face>&,double,const IonRates&);
    public:
        BKSurface(EquationSystem*,Settings*,len_t radius,len_t hotOffset,len_t reOffset);
        void Rebuild(FVM::UnknownQuantityHandler*);
        void Residual(int,double*) const;
        bool MatrixElements(int,len_t,FVM::Matrix*) const;
        double Transfer() const;
        double RoundingScale(int row,len_t cell) const;
        const Vector& PitchTransfer(bool receiver) const {return receiver?reTransfer:hotTransfer;}
        len_t Nonzeros(int row) const;
    };

    /** Independent local collision blocks in DREAM's packed radial ordering. */
    class BKAssembly {
        std::vector<BKSurface> surfaces;
        std::vector<double> hotPitch, runawayPitch;
    public:
        BKAssembly(EquationSystem*,Settings*);
        void Rebuild(FVM::UnknownQuantityHandler*);
        void Residual(int,double*) const;
        bool MatrixElements(int,len_t,FVM::Matrix*) const;
        double RoundingScale(int row,len_t ir,len_t cell) const {return surfaces.at(ir).RoundingScale(row,cell);}
        double Transfer(len_t ir=0) const { return surfaces.at(ir).Transfer(); }
        const std::vector<double>& PitchTransfer(bool receiver) const {return receiver?runawayPitch:hotPitch;}
        len_t Nonzeros(int row) const;
    };

    class BraamsKarneyTerm : public FVM::EquationTerm {
        std::shared_ptr<BKAssembly> assembly;
        int row; // 0 hot, 1 runaway, 2 fluid transfer counter
    public:
        BraamsKarneyTerm(FVM::Grid *g,std::shared_ptr<BKAssembly> a,int row)
            : EquationTerm(g),assembly(std::move(a)),row(row) { SetName("BraamsKarneyTerm"); }
        void Rebuild(real_t,real_t,FVM::UnknownQuantityHandler *u) override {
            if (row==0) assembly->Rebuild(u);
        }
        len_t GetNumberOfNonZerosPerRow() const override { return assembly->Nonzeros(row); }
        bool SetJacobianBlock(len_t,len_t col,FVM::Matrix *m,const real_t*) override {
            return assembly->MatrixElements(row,col,m);
        }
        void SetVectorElements(real_t *v,const real_t*) override { assembly->Residual(row,v); }
    };
}
#endif
