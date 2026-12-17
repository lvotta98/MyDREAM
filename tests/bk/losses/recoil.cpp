#include "DREAM/Equations/Kinetic/ElectronIonRecoil.hpp"

extern "C" void rate(double *down,int n,const double *energy,const double *volume,
        double Ti,double T,double mc,double m) {
    for (int i=1;i<n;i++)
        down[i-1]=DREAM::ElectronIonRecoil::downward(
            energy[i-1],energy[i],volume[i],Ti,T,mc,m,i==1);
}
