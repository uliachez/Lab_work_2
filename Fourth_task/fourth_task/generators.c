#include "lab4.h"
#include <math.h>

#define A UINT64_C(302875106592253)  // 13^13
#define MASK ((UINT64_C(1) << 59) - 1)
#define SEED UINT64_C(12345)        


uint64_t mcg_next(uint64_t x) {
    return (A * x) & MASK;
}

uint64_t mcg_at(uint64_t k) {
    uint64_t x = SEED, a = A;
    while (k > 0) {
        if (k & 1) x = (x * a) & MASK;
        a = (a * a) & MASK;
        k >>= 1;
    }
    return x;
}

uint64_t sobol_at(uint64_t i) {
    uint64_t gray = i ^ (i >> 1), x = 0;
    for (uint64_t v = UINT64_C(1) << 63; gray; gray >>= 1, v >>= 1)
        if (gray & 1) x ^= v;
    return x;
}

uint64_t sobol_next(uint64_t x, uint64_t next_index) {
    return x ^ (UINT64_C(1) << (63 - __builtin_ctzll(next_index)));
}

double uniform(uint64_t bits52) {
    return ((double)bits52 + 0.5) * 0x1p-52;
}

double normal_inverse(double u) {
    const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02,
        -2.759285104469687e+02, 1.383577518672690e+02,
        -3.066479806614716e+01, 2.506628277459239e+00};
    const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02,
        -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01};
    const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00};
    const double d[] = {7.784695709041462e-03, 3.224671290700398e-01,
         2.445134137142996e+00, 3.754408661907416e+00};
    if (u < 0.02425 || u > 0.97575) {
        double q = sqrt(-2.0 * (u < 0.02425 ? log(u) : log1p(-u)));
        double z = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
                   ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
        return u < 0.02425 ? z : -z;
    }
    double q = u - 0.5, r = q*q;
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q /
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
}

