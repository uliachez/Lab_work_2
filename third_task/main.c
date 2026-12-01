#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#define C 0.0
#define EPS 1e-6
#define MAX_ITER 100000

double f(double x, double y) {
    return 1.0;
}

#define U(i, j) u[(i) * (N + 1) + (j)] // макрос для доступа к элементам сетки

int main(int argc, char *argv[]) {

    int N = 500; // размер сетки 
    int B = 32; // размер блока 

    if (argc > 1)
        N = atoi(argv[1]);

    if (argc > 2)
        B = atoi(argv[2]);

    if (N < 2 || B < 1) {
        printf("Incorrect grid or block size!\n");
        return 1;
    }

    double h = 1.0 / N; 
    double h2 = h * h;

    double *u = (double*)malloc((N + 1) * (N + 1) * sizeof(double));

    if (u == NULL) {
        printf("Memory allocation error!\n");
        return 1;
    }

    for (int i = 0; i <= N; i++) {
        for (int j = 0; j <= N; j++) {
            U(i, j) = C;
        }
    }

    int blocks = (N - 1 + B - 1) / B; 

    double *block_diff = (double*)calloc(blocks * blocks, sizeof(double)); // макс изм температуры в блоках

    if (block_diff == NULL) {
        free(u);
        return 1;
    }

    double max_diff = 0.0;
    int iterations = 0;
    int converged = 0;

    double start_time = omp_get_wtime();

    #pragma omp parallel shared(u, block_diff, max_diff, iterations, converged)
    {
        for (int iter = 0; iter < MAX_ITER; iter++) {

            for (int d = 0; d <= 2 * blocks - 2; d++) {

                int bi_min = (d - (blocks - 1) > 0) ? d - (blocks - 1) : 0; //мин номер строки блока
                int bi_max = (d < blocks - 1) ? d : blocks - 1;  //макс номер строки блока

                #pragma omp for schedule(static)
                for (int bi = bi_min; bi <= bi_max; bi++) {
                    
                    // bj+bi=d
                    int bj = d - bi;

                    int i_start = 1 + bi * B;
                    int i_end = (bi + 1) * B;

                    if (i_end > N - 1)
                        i_end = N - 1;

                    int j_start = 1 + bj * B;
                    int j_end = (bj + 1) * B;

                    if (j_end > N - 1)
                        j_end = N - 1;

                    double local_diff = 0.0;

                    for (int i = i_start; i <= i_end; i++) {
                        for (int j = j_start; j <= j_end; j++) {

                            double old_value = U(i, j);

                            double new_value = 0.25 * (
                                U(i - 1, j) +
                                U(i + 1, j) +
                                U(i, j - 1) +
                                U(i, j + 1) -
                                h2 * f(i * h, j * h)
                            );

                            U(i, j) = new_value;

                            double diff = fabs(new_value - old_value);

                            if (diff > local_diff)
                                local_diff = diff;
                        }
                    }

                    block_diff[bi * blocks + bj] = local_diff;
                }
            }

            #pragma omp single
            {
                max_diff = 0.0;

                for (int k = 0; k < blocks * blocks; k++) {
                    if (block_diff[k] > max_diff)
                        max_diff = block_diff[k];
                }

                iterations = iter + 1;

                if (max_diff < EPS)
                    converged = 1;
            }

            if (converged)
                break;
        }
    }

    double end_time = omp_get_wtime();

    if (!converged)
        printf("Maximum number of iterations reached!\n");

    printf("Grid size: %d x %d\n", N, N);
    printf("Block size: %d x %d\n", B, B);  
    printf("The number of threads: %d\n", omp_get_max_threads());
    printf("Execution time: %.6f seconds\n", end_time - start_time);

    printf("\nTemperature values:\n");

    int step = N / 4;
    if (step < 1)
        step = 1;

    for (int i = 0; i <= N; i += step) {
        for (int j = 0; j <= N; j += step) {
            printf("%12.6f ", U(i, j));
        }
        printf("\n");
    }

    free(block_diff);
    free(u);

    return 0;
}