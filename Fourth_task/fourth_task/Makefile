
ifeq ($(shell uname -s),Darwin)
CC = clang
OMP = $(shell brew --prefix libomp)
OMP_FLAGS = -Xpreprocessor -fopenmp -I"$(OMP)/include"
OMP_LIBS = -L"$(OMP)/lib" -Wl,-rpath,"$(OMP)/lib" -lomp
else
CC = gcc
OMP_FLAGS = -fopenmp
OMP_LIBS = -fopenmp
endif

CFLAGS = -O3 -std=c11 -Wall -Wextra

.PHONY: all run clean
all: option

option: main.c generators.c option.c lab4.h
	$(CC) $(CFLAGS) $(OMP_FLAGS) main.c generators.c option.c $(OMP_LIBS) -lm -o option

run: option
	./option

clean:
	rm -f option
