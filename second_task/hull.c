#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <omp.h>

#define HULL_CUTOFF 10000
#define SORT_CUTOFF 32768

typedef struct { double x, y; } Point;

static double cross(Point o, Point a, Point b)
{
    return (a.x-o.x)*(b.y-o.y) - (a.y-o.y)*(b.x-o.x);
}

static int cmp(const void *aa, const void *bb)
{
    const Point *a = aa, *b = bb;
    if (a->x < b->x) return -1;
    if (a->x > b->x) return 1;
    if (a->y < b->y) return -1;
    if (a->y > b->y) return 1;
    return 0;
}

static double dist2(Point a, Point b)
{
    double dx=a.x-b.x, dy=a.y-b.y;
    return dx*dx + dy*dy;
}

static int better(Point o, Point a, Point b, int sign)
{
    double c = cross(o, a, b) * sign;
    return c < 0 || (c == 0 && dist2(o,b) > dist2(o,a));
}

static void parallel_sort(Point *p, Point *tmp, size_t n)
{
    if (n <= SORT_CUTOFF) {
        qsort(p, n, sizeof(*p), cmp);
        return;
    }

    size_t mid = n / 2;
    #pragma omp taskgroup
    {
        #pragma omp task shared(p, tmp) firstprivate(mid) if (n > 2 * SORT_CUTOFF)
        parallel_sort(p, tmp, mid);

        #pragma omp task shared(p, tmp) firstprivate(mid, n) if (n > 2 * SORT_CUTOFF)
        parallel_sort(p + mid, tmp + mid, n - mid);
    }

    size_t i=0, j=mid, k=0;
    while (i < mid && j < n) {
        if (cmp(&p[i], &p[j]) <= 0) tmp[k++] = p[i++];
        else tmp[k++] = p[j++];
    }
    while (i < mid) tmp[k++] = p[i++];
    while (j < n) tmp[k++] = p[j++];
    memcpy(p, tmp, n * sizeof(*p));
}

static int merge(Point *L, int nl, Point *R, int nr, Point *res)
{
    int il=0, ir=0;
    for (int k=1; k<nl; ++k) if (cmp(&L[k], &L[il]) > 0) il=k;
    for (int k=1; k<nr; ++k) if (cmp(&R[k], &R[ir]) < 0) ir=k;

    int i=il, j=ir, changed=1;
    while (changed) {
        changed=0;
        while (better(R[j], L[i], L[(i+1)%nl], 1)) {
            i=(i+1)%nl;
            changed=1;
        }
        while (better(L[i], R[j], R[(j-1+nr)%nr], -1)) {
            j=(j-1+nr)%nr;
            changed=1;
        }
    }
    int ltop=i, rtop=j;

    i=il; j=ir; changed=1;
    while (changed) {
        changed=0;
        while (better(R[j], L[i], L[(i-1+nl)%nl], -1)) {
            i=(i-1+nl)%nl;
            changed=1;
        }
        while (better(L[i], R[j], R[(j+1)%nr], 1)) {
            j=(j+1)%nr;
            changed=1;
        }
    }
    int lbot=i, rbot=j;

    int m=0;
    for (int k=ltop;;k=(k+1)%nl) {
        res[m++]=L[k];
        if (k==lbot) break;
    }
    for (int k=rbot;;k=(k+1)%nr) {
        res[m++]=R[k];
        if (k==rtop) break;
    }
    return m;
}

static int hull(Point *p, int n, Point *out, Point *scratch)
{
    if (n==1) { out[0]=p[0]; return 1; }
    if (n==2) { out[0]=p[0]; out[1]=p[1]; return 2; }
    if (n==3) {
        double c=cross(p[0], p[1], p[2]);
        if (c==0) { out[0]=p[0]; out[1]=p[2]; return 2; }
        out[0]=p[0];
        out[1]=(c>0 ? p[1] : p[2]);
        out[2]=(c>0 ? p[2] : p[1]);
        return 3;
    }

    int mid=n/2, nl=0, nr=0;
    #pragma omp taskgroup
    {
        #pragma omp task shared(nl) if (n > HULL_CUTOFF)
        nl=hull(p, mid, out, scratch);

        #pragma omp task shared(nr) if (n > HULL_CUTOFF)
        nr=hull(p+mid, n-mid, out+mid, scratch+mid);
    }

    int m=merge(out, nl, out+mid, nr, scratch);
    memcpy(out, scratch, (size_t)m * sizeof(*out));
    return m;
}

int main(int argc, char **argv)
{
    if (argc > 2) {
        fprintf(stderr, "usage: %s [nthreads]\n", argv[0]);
        return 1;
    }
    int nthreads=argc==2 ? atoi(argv[1]) : omp_get_max_threads();
    if (nthreads<=0) {
        fprintf(stderr, "nthreads must be positive\n");
        return 1;
    }
    omp_set_num_threads(nthreads);

    int n;
    if (scanf("%d", &n)!=1 || n<=0 || (size_t)n>SIZE_MAX/sizeof(Point)) {
        fprintf(stderr, "bad point count\n");
        return 1;
    }
    size_t bytes=(size_t)n*sizeof(Point);
    Point *p=malloc(bytes), *out=malloc(bytes), *tmp=malloc(bytes);
    if (!p || !out || !tmp) {
        fprintf(stderr, "not enough memory\n");
        free(p); free(out); free(tmp);
        return 1;
    }
    for (int i=0;i<n;++i) {
        if (scanf("%lf %lf", &p[i].x, &p[i].y)!=2 ||
            !isfinite(p[i].x) || !isfinite(p[i].y)) {
            fprintf(stderr, "bad coordinates at point %d\n", i+1);
            free(p); free(out); free(tmp);
            return 1;
        }
    }

    double t0=omp_get_wtime();
    #pragma omp parallel
    {
        #pragma omp single
        parallel_sort(p, tmp, (size_t)n);
    }
    double t1=omp_get_wtime();

    int m=0;
    #pragma omp parallel
    {
        #pragma omp single
        m=hull(p, n, out, tmp);
    }
    double t2=omp_get_wtime();

    printf("%d\n",m);
    for (int i=0;i<m;++i) printf("%.6f %.6f\n",out[i].x,out[i].y);
    fprintf(stderr,"sort time = %.6f\nhull time = %.6f\n",t1-t0,t2-t1);
    free(p); free(out); free(tmp);
    return 0;
}
