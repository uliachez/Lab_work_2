#include "lab4.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

static double measure(Option o, uint64_t n, Generator g, int p, double *price, int *actual) {
    double times[3];
    *price = monte_carlo(o, n, g, p, actual);
    for (int i = 0; i < 3; i++) {
        double start = omp_get_wtime();
        *price = monte_carlo(o, n, g, p, actual);
        times[i] = omp_get_wtime() - start;
    }
    return times[0] + times[1] + times[2] -
           fmin(times[0], fmin(times[1], times[2])) -
           fmax(times[0], fmax(times[1], times[2]));
}

int main(int argc, char **argv) {
    Option o = {100.0, 110.0, 0.05, 0.2, 1.0};
    const uint64_t sizes[] = {
        1024,
        16384,
        262144,
        4194304,
    };
    const int threads[] = {1, 2, 4, 8};
    const char *names[] = {"MCG59", "Sobol"};
    const int size_count = sizeof(sizes) / sizeof(sizes[0]);
    const int thread_count = sizeof(threads) / sizeof(threads[0]);
    if (argc == 6) {
        double *params[] = {&o.s0, &o.k, &o.r, &o.sigma, &o.t};
        for (int i = 0; i < 5; i++) {
            char *end;
            *params[i] = strtod(argv[i + 1], &end);
            if (end == argv[i + 1] || *end || !isfinite(*params[i])) {
                fprintf(stderr, "Invalid option parameter.\n");
                return 1;
            }
        }
    } else if (argc != 1) {
        fprintf(stderr, "Usage: %s [S0 K r sigma T]\n", argv[0]);
        return 1;
    }
    if (o.s0 <= 0 || o.k <= 0 || o.sigma < 0 || o.t < 0) {
        fprintf(stderr, "S0 and K must be positive; sigma and T nonnegative.\n");
        return 1;
    }
    omp_set_dynamic(0);
   
    const int analytic_repeats = 100000;
    volatile double result = 0.0;
    double start = omp_get_wtime();
    for (int i = 0; i < analytic_repeats; i++)
        result = black_scholes(o);
    double analytic_time = (omp_get_wtime() - start) / analytic_repeats;
    double exact = result;
    if (!isfinite(exact)) {
        fprintf(stderr, "Analytical price is not finite. Check model parameters.\n");
        return 1;
    }
    printf("S0=%g K=%g r=%g sigma=%g T=%g\n", o.s0, o.k, o.r, o.sigma, o.t);
    printf("Black-Scholes: %.10f\n", exact);
    printf("Black-Scholes mean time per call: %.9g s\n\n", analytic_time);

    printf("ACCURACY (absolute error)\n");
    printf("%10s %14s %14s %14s %14s\n", "N", "MCG59 price", "MCG59 error", "Sobol price", "Sobol error");
    for (int i = 0; i < size_count; i++) {
        uint64_t n = sizes[i];
        int actual;
        double mcg = monte_carlo(o, n, MCG59, 1, &actual);
        double sobol = monte_carlo(o, n, SOBOL, 1, &actual);
        if (!isfinite(mcg) || !isfinite(sobol)) return 1;
        printf("%10llu %14.9f %14.7g %14.9f %14.7g\n", (unsigned long long)n,
               mcg, fabs(mcg - exact), sobol, fabs(sobol - exact));
    }

    printf("\nPERFORMANCE (median of 3 runs)\n");
    printf("%10s %8s %7s %14s %10s %12s\n", "N", "Method", "Threads", "Time (s)", "Speedup", "Efficiency %");
    for (int i = 0; i < size_count; i++) {
        for (int g = 0; g < 2; g++) {
            double t1 = 0, reference = 0;
            for (int j = 0; j < thread_count; j++) {
                int p = threads[j], actual;
                double price;
                double time = measure(o, sizes[i], (Generator)g, p, &price, &actual);
                if (actual != p || time <= 0 || !isfinite(price)) {
                    fprintf(stderr, "Timing failed or requested thread count unavailable (%d).\n", p);
                    return 1;
                }
                if (p == 1) { t1 = time; reference = price; }
                if (fabs(price - reference) > 1e-8 * fmax(1.0, fabs(reference))) {
                    fprintf(stderr, "Serial and parallel results differ unexpectedly.\n");
                    return 1;
                }
                double speedup = t1 / time;
                printf("%10llu %8s %7d %14.8f %10.3f %12.2f\n",
                       (unsigned long long)sizes[i], names[g], p, time, speedup, 100.0 * speedup / p);
            }
        }
        printf("\n");
    }
    return 0;
}
