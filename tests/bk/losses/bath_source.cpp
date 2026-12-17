// Static source probe for the separate bath. No time steps or Newton solves.
// The loss term uses +df/dt and +dW_c/dt, but -dn_i/dt and -dW_i/dt.
// Output rates below are physical source rates. Power is in W/m^3.
#include "DREAM/Init.h"
#include "DREAM/Settings/SFile.hpp"
#include "DREAM/Settings/SimulationGenerator.hpp"
#include "DREAM/Simulation.hpp"
#include "DREAM/Constants.hpp"
#include "DREAM/NIST.hpp"
#include "DREAM/Equations/Kinetic/KineticLosses.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <stdexcept>

using namespace DREAM;
using Array = std::vector<double>;

static double sum(const Array &a) {
    return std::accumulate(a.begin(), a.end(), 0.);
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    dream_initialize();
    auto *s = SimulationGenerator::CreateSettings();
    SettingsSFile::LoadSettings(s, argv[1]);
    auto *simulation = SimulationGenerator::ProcessSettings(s);
    auto *eq = simulation->GetEquationSystem();
    auto *u = eq->GetUnknownHandler();
    auto *ions = eq->GetIonHandler();
    if (!eq->losses || !eq->losses->usesBathRecoil() || ions->GetNZ() != 4)
        throw std::runtime_error("Expected matched recoil with four species");
    auto &loss = *eq->losses;
    NIST nist;
    const double e = Constants::ec;
    auto id = [&](const char *key) {return eq->GetUnknownID(key);};
    auto data = [&](const char *key) {return u->GetUnknownData(id(key));};
    auto size = [&](const char *key) {return u->GetUnknown(id(key))->NumberOfElements();};
    auto grid = [&](const char *key) {return u->GetUnknown(id(key))->GetGrid();};
    auto energy = [&](const char *key, len_t i) {
        const auto *m = grid(key)->GetMomentumGrid(0);
        const double p = m->GetP1(i % m->GetNp1());
        return Constants::mc2inEV*p*p/(1 + std::hypot(1., p));
    };
    auto source = [&](const char *key, double sign) {
        Array y(size(key));
        loss.residual(id(key), y.data());
        for (auto &v : y) v *= sign;
        return y;
    };
    // Evaluate the block the settings actually installed, including any
    // extra term on this block. Only scalar fluid rows are selected here.
    auto block = [&](const char *row, const char *col, const double *x) {
        if (size(row) != 1) throw std::runtime_error("Expected a scalar row");
        auto *op = eq->GetEquation(id(row))->GetOperatorUnsafe(id(col));
        op->RebuildTerms(0., 1., u);
        double result = 0;
        op->SetVectorElements(&result, x);
        return result;
    };
    std::ifstream input(argv[2]);
    std::ofstream out(argv[3]);
    if (!input || !out) throw std::runtime_error("Cannot open probe files");
    out << std::setprecision(17)
        << "n,Tc,Th,Ti,fraction,packet,dn_lower,dn_upper,dn_hot,dn_re,dn_cold,"
           "charge,dU,dW_hot,dW_cold,dW_ions,photons,ionization,capture,binding_up,"
           "binding_down,drag,recoil,bath_recoil,cold_ionization,cold_capture,"
           "cold_atomic,cold_row_only,origin_f,packet_energy\n";

    double n, Tc, Th, Ti, fraction;
    int packet;
    while (input >> n >> Tc >> Th >> Ti >> fraction >> packet) {
        *data("T_cold") = Tc;
        *data("n_cold") = fraction*n;
        *data("W_cold") = 1.5*e*fraction*n*Tc;
        // Same ion population ratios as tests/source.cpp.
        auto *ni = data("n_i");
        double charge = 0;
        for (len_t z=0; z<ions->GetNZ(); ++z)
            for (len_t q=0; q<=ions->GetZ(z); ++q) {
                ni[ions->GetIndex(z,q)] = 1./(1 + z + .3*q);
                charge += q*ni[ions->GetIndex(z,q)];
            }
        for (len_t z=0; z<ions->GetNZ(); ++z) {
            double count = 0;
            for (len_t q=0; q<=ions->GetZ(z); ++q)
                count += (ni[ions->GetIndex(z,q)] *= n/charge);
            data("W_i")[z] = 1.5*e*count*Ti;
        }

        // Isolate the fluid contribution at fixed atomic n_e (from the
        // charges), T_c and n_c. This auxiliary input is a linear probe.
        for (auto key : {"f_hot", "f_re"}) std::fill_n(data(key), size(key), 0.);
        loss.update(u);
        const double coldIon = sum(loss.ionRate), coldCap = sum(loss.recRate);
        const auto &p = loss.power;
        auto photons = [&]() {
            return p[KineticLosses::LINE] + p[KineticLosses::REC] + p[KineticLosses::FF];
        };
        const double coldAtomic = photons() + p[KineticLosses::ION] - p[KineticLosses::CAPTURE];
        const double coldOnly = -block("T_cold", "n_cold", data("n_cold"));

        double norm = 0;
        for (auto key : {"f_hot", "f_re"}) {
            const auto *m = grid(key)->GetMomentumGrid(0);
            for (len_t i=0; i<size(key); ++i) {
                const bool firstUpper = id(key)==id("f_re") && i % m->GetNp1()==0;
                data(key)[i] = packet ? double(firstUpper) : std::exp(-energy(key,i)/Th);
            }
            norm += grid(key)->IntegralMomentumAtRadius(0, data(key));
        }
        if (!(norm>0)) throw std::runtime_error("Empty kinetic population");
        for (auto key : {"f_hot", "f_re"})
            for (len_t i=0; i<size(key); ++i) data(key)[i] *= n*(1-fraction)/norm;
        *data("n_hot") = grid("f_hot")->IntegralMomentumAtRadius(0, data("f_hot"));
        *data("n_re") = grid("f_re")->IntegralMomentumAtRadius(0, data("f_re"));
        loss.update(u);
        const auto lower = source("f_hot",-1.), upper = source("f_re",-1.);
        const auto dni = source("n_i",1.), dWi = source("W_i",1.);
        const double dnLower = grid("f_hot")->IntegralMomentumAtRadius(0, lower.data());
        const double dnUpper = grid("f_re")->IntegralMomentumAtRadius(0, upper.data());
        const double dnHot = block("n_hot","f_hot",lower.data());
        const double dnRe = source("n_re",-1.)[0];
        // n_cold has an algebraic equation. Apply its linear operators
        // directly to the rate vector to solve for the implied bath rate.
        const double one = 1;
        const double dnCold = -(block("n_cold","n_hot",&dnHot)
                              + block("n_cold","n_re",&dnRe)
                              + block("n_cold","n_i",dni.data()))
                              / block("n_cold","n_cold",&one);
        const double dWcold = -block("T_cold","n_cold",data("n_cold"));
        auto work = [&](const char *key, Array rate) {
            for (len_t i=0; i<rate.size(); ++i) rate[i] *= energy(key,i)*e;
            return grid(key)->IntegralMomentumAtRadius(0, rate.data());
        };
        const double dWhot = work("f_hot",lower) + work("f_re",upper);
        double dU = 0, dQ = 0;
        for (len_t z=0; z<ions->GetNZ(); ++z) {
            double stored = 0;
            for (len_t q=1; q<=ions->GetZ(z); ++q) {
                stored += e*nist.GetIonizationEnergy(ions->GetZ(z), q-1);
                dU += stored*dni[ions->GetIndex(z,q)];
                dQ += q*dni[ions->GetIndex(z,q)];
            }
        }
        out << n << ',' << Tc << ',' << Th << ',' << Ti << ',' << fraction << ',' << packet
            << ',' << dnLower << ',' << dnUpper << ',' << dnHot << ',' << dnRe << ',' << dnCold
            << ',' << dQ << ',' << dU << ',' << dWhot << ',' << dWcold << ',' << sum(dWi)
            << ',' << photons() << ',' << sum(loss.ionRate) << ',' << sum(loss.recRate)
            << ',' << p[KineticLosses::ION] << ',' << p[KineticLosses::CAPTURE]
            << ',' << p[KineticLosses::HOT_COLD] << ',' << p[KineticLosses::ION_HEAT]
            << ',' << sum(loss.bathRecoilPower) << ',' << coldIon << ',' << coldCap
            << ',' << coldAtomic << ',' << coldOnly << ',' << data("f_hot")[0]
            << ',' << (packet ? energy("f_re",0) : 0.) << '\n';
    }
    if (!input.eof() || !out) throw std::runtime_error("Invalid probe I/O");
    delete simulation;
    dream_finalize();
}
