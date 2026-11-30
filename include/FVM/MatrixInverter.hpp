#ifndef _DREAM_FVM_MATRIX_INVERTER_HPP
#define _DREAM_FVM_MATRIX_INVERTER_HPP

#include <petscksp.h>
#include <petscvec.h>
#include "FVM/Matrix.hpp"

namespace DREAM::FVM {
	class MatrixInverter {
	protected:
		Vec *solution = nullptr;
        KSP ksp;

        PetscInt errorcode=0;
	public:
		MatrixInverter() {}
        virtual ~MatrixInverter() {}

        virtual int_t GetReturnCode() { return this->errorcode; }
		virtual void Invert(Matrix*, Vec*, Vec*) = 0;

        PetscErrorCode SolveFactored(Vec rhs,Vec solution) { return KSPSolve(ksp,rhs,solution); }
        virtual void PrintInfo();
	};
}

#endif/*_FVM_MATRIX_INVERTER_HPP*/
