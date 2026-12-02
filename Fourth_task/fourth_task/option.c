#include "lab4.h"
#include <math.h>
#include <omp.h>

static double normal_cdf(double x) {
    return 0.5 * erfc(-x / sqrt(2.0));
}

double black_scholes(Option o) {
    if (o.t == 0) return fmax(o.s0 - o.k, 0.0);
    if (o.sigma == 0) return fmax(o.s0 - o.k * exp(-o.r * o.t), 0.0);
    double vol = o.sigma * sqrt(o.t);
    double d1 = ((log(o.s0) - log(o.k)) + o.r * o.t + 0.5 * vol * vol) / vol;
    double d2 = d1 - vol;
    return fmax(o.s0 * normal_cdf(d1) - o.k * exp(-o.r * o.t) * normal_cdf(d2), 0.0);
}

static double sum_block(Option o, uint64_t begin, uint64_t end, Generator g) {
    double sum = 0.0;
    double drift = (o.r - o.sigma * o.sigma / 2.0) * o.t;
    double vol = o.sigma * sqrt(o.t);
    uint64_t state = (g == MCG59) ? mcg_at(begin) : sobol_at(begin);

    for (uint64_t i = begin; i < end; i++) {
        double u;
        if (g == MCG59) {
            state = mcg_next(state);
            u = uniform(state >> 7);   
        } else {
            u = uniform(state >> 12); 
            if (i + 1 < end) state = sobol_next(state, i + 1);
        }
        double z = normal_inverse(u);
        double st = o.s0 * exp(drift + vol * z);
        sum += fmax(st - o.k, 0.0);
    }
    return sum;
}

double monte_carlo(Option o, uint64_t n, Generator g, int threads, int *actual) {
    double sum = 0.0;
    *actual = 1;
    if (threads == 1) {
        sum = sum_block(o, 0, n, g);
    } else {
        #pragma omp parallel num_threads(threads) reduction(+:sum)
        {
            int id = omp_get_thread_num();
            int p = omp_get_num_threads();
            if (id == 0) *actual = p;
            uint64_t begin = n * (uint64_t)id / (uint64_t)p;
            uint64_t end = n * (uint64_t)(id + 1) / (uint64_t)p;
            sum += sum_block(o, begin, end, g);
        }
    }
    return exp(-o.r * o.t) * sum / (double)n;
}

