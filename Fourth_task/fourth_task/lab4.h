#ifndef LAB4_H
#define LAB4_H

#include <stdint.h>

typedef struct {
    double s0;     // Начальная цена акции
    double k;      // цена исполнения опциона
    double r;      // Процентная ставка
    double sigma;  // Волатильность - степень случайности процессов на рынке
    double t;      // срок испольнения
} Option;

typedef enum { MCG59, SOBOL } Generator;

uint64_t mcg_next(uint64_t x);
uint64_t mcg_at(uint64_t k);
uint64_t sobol_at(uint64_t i);
uint64_t sobol_next(uint64_t x, uint64_t next_index);
double uniform(uint64_t bits52);
double normal_inverse(double u);

double black_scholes(Option o);
double monte_carlo(Option o, uint64_t n, Generator g, int threads, int *actual);

#endif
