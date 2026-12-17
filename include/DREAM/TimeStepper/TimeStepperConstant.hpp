#ifndef _DREAM_TIME_STEPPER_CONSTANT_HPP
#define _DREAM_TIME_STEPPER_CONSTANT_HPP

#include <iostream>
#include "DREAM/TimeStepper/TimeStepper.hpp"
#include "FVM/FVMException.hpp"
#include "FVM/UnknownQuantityHandler.hpp"

namespace DREAM {
    class TimeStepperConstant : public TimeStepper {
    private:
        len_t tIndex = 0;
        real_t dt;
        real_t t0 = 0;
        real_t tMax;
        len_t Nt;
        // Right endpoints are stacked right child first. A successful left
        // child is saved and becomes the next child's backward Euler history.
        struct Interval { real_t end; unsigned depth; };
        std::vector<Interval> pending;
        real_t accepted = 0;
        bool recovery = false;

        // Number of time steps to save to output...
        len_t nSaveSteps = 0, nextSaveStep_l = 0;
        real_t dSaveStep = 0, nextSaveStep = 0;

    public:
        TimeStepperConstant(const real_t, const real_t, FVM::UnknownQuantityHandler*, EquationSystem*, const len_t nSaveSteps=0);
        TimeStepperConstant(const real_t, const len_t, FVM::UnknownQuantityHandler*, EquationSystem*, const len_t nSaveSteps=0);

        void InitSaveSteps();
        void EnableKineticRecovery() { recovery = true; }
        virtual void HandleException(FVM::FVMException&) override;

        virtual real_t CurrentTime() const override;
        virtual bool IsFinished() override;
        virtual bool IsSaveStep() override;
        virtual real_t MaxTime() const override;
        virtual real_t NextTime() override;
        virtual void PrintProgress() override;
        virtual void ValidateStep() override;
    };
}

#endif/*_DREAM_TIME_STEPPER_CONSTANT_HPP*/
