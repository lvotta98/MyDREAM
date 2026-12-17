// Directional checks on DREAM's installed one-cell equations at fixed previous state.
// Invoke via test_cooling.py. Keep T, ion populations and the timestep fixed
// throughout each sweep. Rebuild the joined BK coefficients on every displacement.
#include "DREAM/Init.h"
#include "DREAM/Settings/SFile.hpp"
#include "DREAM/Settings/SimulationGenerator.hpp"
#include "DREAM/Simulation.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace DREAM;
using Values = std::vector<real_t>;

static void check(bool ok, const char *test) {
    if (!ok) throw std::runtime_error(test);
}

static Values difference(Values a, const Values &b, double h) {
    for (size_t i=0; i<a.size(); i++) a[i] = (a[i]-b[i])/h;
    return a;
}

static double norm(const Values &x) {
    double sum = 0;
    for (double v : x) sum += std::abs(v);
    return sum;
}

static double error(const Values &x, const Values &ref) {
    return norm(difference(x,ref,1.)) / norm(ref);
}

static void probe(EquationSystem *eq) {
    auto *u = eq->GetUnknownHandler();
    const double dt = 2.e-6;
    auto id = [&](const char *name) { return u->GetUnknownID(name); };
    auto size = [&](const char *name) { return u->GetUnknown(id(name))->NumberOfElements(); };
    auto data = [&](const char *name) { return u->GetUnknownData(id(name)); };
    auto rebuild = [&](double t) {
        eq->GetIonHandler()->Rebuild();
        if (eq->HasHotTailGrid()) eq->GetHotTailCollisionHandler()->Rebuild();
        if (eq->HasRunawayGrid()) eq->GetRunawayCollisionHandler()->Rebuild();
        eq->GetREFluid()->Rebuild(t);
        for (auto k : *eq->GetNonTrivialUnknowns())
            eq->GetEquation(k)->RebuildEquations(t,dt,u);
    };
    auto residual = [&](const char *row) {
        Values v(size(row));
        eq->GetEquation(id(row))->SetVectorElements(v.data(),u);
        return v;
    };
    auto action = [&](const char *row, const char *col, const Values &d) {
        // FVM initializes every diagonal. Embed a tall column in a square system.
        const auto n = std::max(size(row),size(col));
        FVM::Matrix J(n,n,n);
        auto &ops = eq->GetEquation(id(row))->GetOperators();
        for (auto [k, op] : ops)
            op->SetJacobianBlock(k,id(col),&J,u->GetUnknownData(k));
        J.PartialAssemble();
        for (auto [k, op] : ops)
            op->SetJacobianBlockBC(k,id(col),&J,u->GetUnknownData(k));
        J.Assemble();
        Values padded = d;
        padded.resize(n,0.);
        std::unique_ptr<real_t[]> y(J.Multiply(n,padded.data()));
        return Values(y.get(),y.get()+size(row));
    };
    const char *field = "E_field", *hot = "f_hot", *rate = "cooling_nu";
    auto displaced = [&](const char *row, const char *col, const Values &d, double h) {
        Values x(data(col), data(col)+size(col));
        for (size_t i=0; i<d.size(); i++) data(col)[i] += h*d[i];
        rebuild(2*dt);
        auto y = residual(row);
        std::copy(x.begin(),x.end(),data(col));
        return y;
    };
    auto central = [&](const char *row, const char *col, const Values &d, double h) {
        auto plus = displaced(row,col,d,h);
        auto minus = displaced(row,col,d,-h);
        return difference(plus,minus,2*h);
    };
    auto test = [&](const char *row, const char *col, const Values &d, double bound, bool active=true) {
        rebuild(2*dt);
        auto Jd = action(row,col,d);
        auto fd = central(row,col,d,1e-4);
        std::cout << row << " <- " << col << " |Jd|_1 " << norm(Jd)
                  << " |FD|_1 " << norm(fd);
        if (active) {
            double e = error(Jd,fd);
            std::cout << " relative error " << e << std::endl;
            check(norm(fd)>0 && e<bound,"Directional derivative mismatch");
        } else {
            std::cout << " inactive" << std::endl;
            check(norm(fd)==0 && norm(Jd)==0,"Nonzero inactive derivative");
        }
    };
    if (!eq->HasHotTailGrid()) {
        // Keep p_crit of the previous step fixed. Raising E reduces p_crit,
        // lowering E clips the source. The root derivative uses a forward step.
        *data("tau_coll") = .003;
        *data(field) = .04;
        rebuild(dt);
        *data(field) = .05;
        test("n_re",field,{.05},.005);
        *data(field) = .035;
        test("n_re",field,{.035},0,false);
        return;
    }
    *data(field) = .04;
    *data(rate) = 4000.;
    *data("T_cold") = 9000.;
    // Advance past the initial upwind rebuild. Both sides must use TCDF.
    rebuild(2*dt);
    rebuild(2*dt);
    test(hot,rate,{4000.},1e-7);
    test(hot,field,{.04},1e-6);
    test(rate,rate,{4000.},1e-7);

    auto *m = eq->GetHotTailGrid()->GetMomentumGrid(0);
    Values d(size(hot));
    for (len_t i=0; i<d.size(); i++) {
        const double p = m->GetP1(i%m->GetNp1());
        if (p<.2) d[i] = data(hot)[i]*std::cos(24*p);
    }
    test(rate,hot,d,1e-7);
    // No interface stencil touches the core. A nonzero response in f_re
    // therefore requires the potential-mediated response of the full operator.
    const char *receiver = "f_re";
    rebuild(2*dt);
    auto base = residual(receiver);
    auto forward = difference(displaced(receiver,hot,d,1e-5),base,1e-5);
    auto ref = central(receiver,hot,d,1e-4);
    check(norm(ref)>0,"Missing nonlocal response");
    for (double h : {1e-3,1e-4,1e-5,1e-6}) {
        auto fd = central(receiver,hot,d,h);
        double e = error(forward,fd);
        std::cout << "f_re <- core h " << h << " |FD|_1 " << norm(fd)
                  << " forward(1e-5) relative error " << e << std::endl;
        check(error(fd,ref)<1e-4 && e<1e-4,"Kinetic derivative mismatch");
    }
    *data("T_cold") = 11000.;
    *data(rate) = 0.;
    test(rate,hot,d,0,false);
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    dream_initialize();
    auto *settings = SimulationGenerator::CreateSettings();
    SettingsSFile::LoadSettings(settings,argv[1]);
    auto *sim = SimulationGenerator::ProcessSettings(settings);
    probe(sim->GetEquationSystem());
    delete sim;
    dream_finalize();
}
