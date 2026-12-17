#ifndef DREAM_BRAAMSKARNEY_PROFILE_HPP
#define DREAM_BRAAMSKARNEY_PROFILE_HPP

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace DREAM::BKProfile {
    // Cumulative stages for controlled comparisons with the original code.
    // Read once, so a kernel always consumes the layout that it constructed.
    inline int OptimizationLevel() {
        static const int level=[]() {
            const char *s=std::getenv("DREAM_BK_OPT");
            if (!s || !*s) return 0;
            if (s[0]<'0' || s[0]>'3' || s[1])
                throw std::invalid_argument("DREAM_BK_OPT must be 0, 1, 2 or 3.");
            return s[0]-'0';
        }();
        return level;
    }

    using Clock = std::chrono::steady_clock;
    struct Measure {
        Clock::duration time{};
        unsigned long long calls=0;
    };

    // Per-thread totals. The serial solver emits one record even when it
    // exits through a caught exception. No clock reads unless requested.
    struct Totals {
        const char *setting=std::getenv("DREAM_BK_PROFILE");
        bool enabled=setting && !std::strcmp(setting,"1");
        Measure potential, flux, projection, ionRates, ions, assembly, matrix, rebuild;
        unsigned long long hits=0;

        ~Totals() {
            if (!enabled || (!flux.calls && !potential.calls && !rebuild.calls)) return;
            auto seconds=[](Clock::duration d){return std::chrono::duration<double>(d).count();};
            std::fprintf(stderr,
                "BK_PROFILE potential_s=%.9f potential_calls=%llu flux_s=%.9f flux_calls=%llu "
                "projection_s=%.9f projection_calls=%llu ion_rates_s=%.9f ion_rates_calls=%llu "
                "ions_s=%.9f ions_calls=%llu "
                "assembly_s=%.9f assembly_calls=%llu matrix_s=%.9f matrix_calls=%llu "
                "rebuild_s=%.9f rebuild_calls=%llu cache_hits=%llu\n",
                seconds(potential.time),potential.calls,seconds(flux.time),flux.calls,
                seconds(projection.time),projection.calls,seconds(ionRates.time),ionRates.calls,
                seconds(ions.time),ions.calls,
                seconds(assembly.time),assembly.calls,seconds(matrix.time),matrix.calls,
                seconds(rebuild.time),rebuild.calls,hits);
        }
    };
    inline Totals& Get() {
        static thread_local Totals totals;
        return totals;
    }

    struct Timer {
        Measure& metric;
        bool enabled=Get().enabled;
        Clock::time_point start;

        explicit Timer(Measure& m) : metric(m) {
            if (enabled) start=Clock::now();
        }
        ~Timer() {
            if (enabled) {
                metric.time+=Clock::now()-start;
                metric.calls++;
            }
        }
    };
}
#endif
