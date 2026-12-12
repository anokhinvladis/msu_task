// Задача Пуассона в трапеции, вариант 4. Последовательная и OpenMP-версии.
// Контрольное решение u = sin(x+y) соответствует правой части f = 2 sin(x+y).
#include <algorithm>
#include <climits>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#ifdef _OPENMP          // макрос определён, только если компилируем с -fopenmp
#include <omp.h>
#endif
using namespace std;

// Текущее время в секундах: с OpenMP - omp_get_wtime(), без него - часы std::chrono
double get_time() {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

// Число нитей, на которых работает программа (без OpenMP - одна)
int get_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// ---------- прямоугольник Π и трапеция ----------
const double A1 = -3, B1 = 3, A2 = 0, B2 = 3;
const double PX[4] = {-3, 3, 2, -2};   // вершины трапеции (обход против часовой стрелки)
const double PY[4] = {0, 0, 3, 3};

// ---------- глобальные параметры ----------
int M, N;               // число интервалов сетки
double h1, h2, eps2;    // шаги сетки и epsilon^2
int exact_test = 0;     // 1 - тест с точным решением

// Все внутренние узлы сетки (i=1..M-1, j=1..N-1) хранятся в одном массиве.
// Вокруг них по одному слою нулевых узлов (граница), поэтому размер строки ld = N+1.
int nx, ny, ld;

int idx(int li, int lj) { return li * ld + lj; }

double v0(double x, double y) { return sin(x + y); }

double f(double x, double y) {
    if (exact_test) return 2 * sin(x + y);
    return 1.0;
}

// ---------- геометрия ----------
// Площадь пересечения прямоугольника [xa,xb]x[ya,yb] с трапецией.
// Прямоугольник по очереди отсекается полуплоскостью каждой стороны трапеции.
double intersect_area(double xa, double xb, double ya, double yb) {
    double px[20] = {xa, xb, xb, xa};
    double py[20] = {ya, ya, yb, yb};
    int n = 4;
    for (int e = 0; e < 4; e++) {
        double ax = PX[e], ay = PY[e];
        double bx = PX[(e + 1) % 4], by = PY[(e + 1) % 4];
        double qx[20], qy[20];
        int m = 0;
        for (int k = 0; k < n; k++) {
            int k2 = (k + 1) % n;
            // знак s > 0, если точка лежит слева от стороны (то есть внутри)
            double s1 = (bx - ax) * (py[k] - ay) - (by - ay) * (px[k] - ax);
            double s2 = (bx - ax) * (py[k2] - ay) - (by - ay) * (px[k2] - ax);
            if (s1 >= 0) {
                qx[m] = px[k];
                qy[m] = py[k];
                m++;
            }
            if ((s1 >= 0) != (s2 >= 0)) {   // сторона пересекает прямую
                double t = s1 / (s1 - s2);
                qx[m] = px[k] + t * (px[k2] - px[k]);
                qy[m] = py[k] + t * (py[k2] - py[k]);
                m++;
            }
        }
        n = m;
        for (int k = 0; k < n; k++) {
            px[k] = qx[k];
            py[k] = qy[k];
        }
    }
    double area = 0;    // формула площади многоугольника
    for (int k = 0; k < n; k++) {
        int k2 = (k + 1) % n;
        area += (px[k] - xa) * (py[k2] - ya) - (px[k2] - xa) * (py[k] - ya);
    }
    return fabs(area) / 2;
}

double cell_fraction(double x, double y) {
    double xa = x - h1 / 2, xb = x + h1 / 2, ya = y - h2 / 2, yb = y + h2 / 2;
    double inner_width = 3 - yb / 3, outer_width = 3 - ya / 3;
    if (xa >= -inner_width && xb <= inner_width) return 1;
    if (xb <= -outer_width || xa >= outer_width) return 0;
    return max(0.0, min(1.0, intersect_area(xa, xb, ya, yb) / (h1 * h2)));
}

bool inside_D(double x, double y) {
    return y > 0 && y < 3 && fabs(x) < 3 - y / 3;
}

// ---------- операции метода ----------
// Скалярное произведение (8).
double dot(vector<double> &a, vector<double> &b) {
    double s = 0;
#pragma omp parallel for reduction(+ : s)
    for (int li = 1; li <= nx; li++)
        for (int lj = 1; lj <= ny; lj++)
            s += a[idx(li, lj)] * b[idx(li, lj)];
    s = s * h1 * h2;
    return s;
}

// y = A x, оператор из формулы (12). Значения на границе равны 0.
void apply_A(vector<double> &x, vector<double> &y, vector<double> &Q) {
#pragma omp parallel for
    for (int li = 1; li <= nx; li++)
        for (int lj = 1; lj <= ny; lj++) {
            double c = x[idx(li, lj)];
            double dxx = (x[idx(li + 1, lj)] - 2 * c + x[idx(li - 1, lj)]) / (h1 * h1);
            double dyy = (x[idx(li, lj + 1)] - 2 * c + x[idx(li, lj - 1)]) / (h2 * h2);
            y[idx(li, lj)] = -dxx - dyy + Q[idx(li, lj)] * c;
        }
}

// Коэффициенты Q, диагональ D оператора и правая часть B.
void fill_coefficients(vector<double> &Q, vector<double> &D, vector<double> &B) {
#pragma omp parallel for
    for (int li = 1; li <= nx; li++)
        for (int lj = 1; lj <= ny; lj++) {
            int i = li;
            int j = lj;
            double x = A1 + i * h1;
            double y = A2 + j * h2;
            double fraction = cell_fraction(x, y);
            double F = fraction * f(x, y);
            double q = (1 - fraction) / eps2;
            double b = F;
            if (q != 0) b += q * v0(x, y);
            // значения на границе Π известны, переносим их в правую часть
            if (i == 1) b += v0(A1, y) / (h1 * h1);
            if (i == M - 1) b += v0(B1, y) / (h1 * h1);
            if (j == 1) b += v0(x, A2) / (h2 * h2);
            if (j == N - 1) b += v0(x, B2) / (h2 * h2);

            Q[idx(li, lj)] = q;
            B[idx(li, lj)] = b;
            D[idx(li, lj)] = 2 / (h1 * h1) + 2 / (h2 * h2) + q;
        }
}

// Метод сопряжённых градиентов с диагональным предобуславливанием.
enum Phase { INIT, COEFF, WORKSPACE, PRECOND, DOT_Z, DIRECTION, OPERATOR,
             DOT_AP, UPDATE, DOT_P, RESULT, OUTPUT, CLEANUP, SOLVE, TOTAL, PHASES };
const char *const phase_names[] = {
    "init", "coeff", "workspace", "precond", "dot_z", "direction", "operator",
    "dot_ap", "update", "dot_p", "result", "output", "cleanup", "solve", "total"
};
double times[PHASES] = {};

struct SolveResult { int iters; bool converged; };

SolveResult solve(vector<double> &w, vector<double> &B, vector<double> &Q, vector<double> &D,
                  int limit, double delta) {
    double t = get_time();
    vector<double> r(B), z(w.size()), p(w.size()), Ap(w.size());
    times[WORKSPACE] += get_time() - t;

    double zr_old = 0;
    for (int it = 1; it <= limit; it++) {
        t = get_time();
#pragma omp parallel for
        for (int li = 1; li <= nx; li++)
            for (int lj = 1; lj <= ny; lj++)
                z[idx(li, lj)] = r[idx(li, lj)] / D[idx(li, lj)];
        times[PRECOND] += get_time() - t;

        t = get_time();
        double zr = dot(z, r);
        times[DOT_Z] += get_time() - t;
        if (zr == 0) return {it - 1, true};
        if (!isfinite(zr) || zr < 0) return {-1, false};

        double beta = it == 1 ? 0 : zr / zr_old;
        t = get_time();
#pragma omp parallel for
        for (int li = 1; li <= nx; li++)
            for (int lj = 1; lj <= ny; lj++)
                p[idx(li, lj)] = z[idx(li, lj)] + beta * p[idx(li, lj)];
        times[DIRECTION] += get_time() - t;

        t = get_time();
        apply_A(p, Ap, Q);
        times[OPERATOR] += get_time() - t;

        t = get_time();
        double pap = dot(Ap, p);
        times[DOT_AP] += get_time() - t;
        if (!isfinite(pap) || pap <= 0) return {-1, false};
        double alpha = zr / pap;

        t = get_time();
#pragma omp parallel for
        for (int li = 1; li <= nx; li++)
            for (int lj = 1; lj <= ny; lj++) {
                w[idx(li, lj)] += alpha * p[idx(li, lj)];
                r[idx(li, lj)] -= alpha * Ap[idx(li, lj)];
            }
        times[UPDATE] += get_time() - t;
        zr_old = zr;

        t = get_time();
        double step = fabs(alpha) * sqrt(dot(p, p));
        times[DOT_P] += get_time() - t;
        if (!isfinite(step)) return {-1, false};
        if (step < delta) return {it, true};
    }
    return {limit, false};
}

int main(int argc, char **argv) {
    double started = get_time();
    if (argc < 4 || argc > 7) {
        printf("usage: %s M N delta [exact] [file|-] [max_iters]\n", argv[0]);
        return 1;
    }
    char *m_end, *n_end, *d_end, *limit_end = nullptr;
    long m = strtol(argv[1], &m_end, 10), n = strtol(argv[2], &n_end, 10);
    double delta = strtod(argv[3], &d_end);
    long limit = argc > 6 ? strtol(argv[6], &limit_end, 10) : INT_MAX;
    if (*m_end || *n_end || *d_end || m < 2 || n < 2 || m >= INT_MAX || n >= INT_MAX ||
        (m + 1LL) * (n + 1LL) > INT_MAX || !isfinite(delta) || delta <= 0 ||
        (limit_end && *limit_end) || limit < 1 || limit > INT_MAX) {
        fprintf(stderr, "invalid grid dimensions, delta or iteration limit\n");
        return 1;
    }
    M = m;
    N = n;
#ifdef _OPENMP
    omp_set_dynamic(0);
#endif
    if (argc > 4) exact_test = atoi(argv[4]);

    h1 = (B1 - A1) / M;
    h2 = (B2 - A2) / N;
    double h = h1;
    if (h2 > h) h = h2;
    eps2 = h * h * h * h;       // epsilon = h^2

    nx = M - 1;
    ny = N - 1;
    ld = ny + 2;
    int total = (nx + 2) * ld;
    vector<double> w(total, 0), B(total, 0), Q(total, 0), D(total, 1);
    times[INIT] = get_time() - started;
    double t = get_time();
    fill_coefficients(Q, D, B);
    times[COEFF] = get_time() - t;

    t = get_time();
    SolveResult solved = solve(w, B, Q, D, min<long>(limit, nx * ny), delta);
    times[SOLVE] = get_time() - t;
    if (solved.iters < 0) {
        fprintf(stderr, "conjugate gradient breakdown\n");
        return 1;
    }
    t = get_time();

    // норма решения и (для теста) погрешность в узлах внутри D
    double wmax = 0, err = 0;
    for (int li = 1; li <= nx; li++)
        for (int lj = 1; lj <= ny; lj++) {
            double x = A1 + li * h1;
            double y = A2 + lj * h2;
            double value = w[idx(li, lj)];
            if (fabs(value) > wmax) wmax = fabs(value);
            if (exact_test && inside_D(x, y)) {
                double e = fabs(value - sin(x + y));
                if (e > err) err = e;
            }
        }
    double wnorm = sqrt(dot(w, w));

    times[RESULT] = get_time() - t;

    // запись решения в файл: во внутренних узлах найденное w, на границе v0
    if (argc > 5 && strcmp(argv[5], "-") != 0) {
        t = get_time();
        FILE *out = fopen(argv[5], "w");
        if (!out) {
            perror(argv[5]);
            return 1;
        }
        for (int i = 0; i <= M; i++)
            for (int j = 0; j <= N; j++) {
                double x = A1 + i * h1;
                double y = A2 + j * h2;
                double value;
                if (i == 0 || i == M || j == 0 || j == N) value = v0(x, y);
                else value = w[idx(i, j)];
                fprintf(out, "%.5f %.5f %.8f\n", x, y, value);
            }
        if (fclose(out) != 0) {
            perror(argv[5]);
            return 1;
        }
        times[OUTPUT] = get_time() - t;
    }
    t = get_time();
    for (auto *array : {&w, &Q, &D, &B}) vector<double>().swap(*array);
    times[CLEANUP] = get_time() - t;
    times[TOTAL] = get_time() - started;
    printf("M=%d N=%d procs=1 threads=%d iters=%d time=%.6f s  |w|_C=%.8f |w|_E=%.8f",
           M, N, get_threads(), solved.iters, times[SOLVE], wmax, wnorm);
    if (exact_test) printf(" err_C=%.3e", err);
    printf(" converged=%d\n", solved.converged);
    printf("PROFILE");
    for (int k = 0; k < PHASES; ++k) printf(" %s=%.9f", phase_names[k], times[k]);
    printf("\n");
    return 0;
}
