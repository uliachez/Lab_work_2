#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

static double rnd(unsigned long long *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return (*s >> 11) * (1.0 / 9007199254740992.0);
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        printf("usage: %s npoints nthreads\n", argv[0]);
        return 1;
    }
    long long n = atoll(argv[1]);
    int nthreads = atoi(argv[2]);
    if (n <= 0 || nthreads <= 0) {
        printf("npoints and nthreads must be positive\n");
        return 1;
    }
    omp_set_num_threads(nthreads);

    long long hits = 0;
    double t0 = omp_get_wtime();

    #pragma omp parallel reduction(+:hits)
    {
        unsigned long long seed = 88172645463325252ULL + 1000003ULL * (omp_get_thread_num() + 1);

        #pragma omp for
        for (long long i = 0; i < n; i++) {
            double x = 2.0 * rnd(&seed) - 1.0;
            double y = 2.0 * rnd(&seed) - 1.0;
            if (x * x + y * y <= 1.0)
                hits++;
        }
    }

    double t = omp_get_wtime() - t0;
    double pi = 4.0 * (double)hits / (double)n;

    printf("pi = %.10f\n", pi);
    printf("error = %.10f\n", fabs(pi - 3.14159265358979323846));
    printf("time = %.6f\n", t);
    return 0;
}
