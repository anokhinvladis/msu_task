// Задача 1, вариант 4.
// Уравнение -Δu = f в трапеции A(-3,0) B(3,0) C(2,3) D(-2,3), u = sin(x+y) на границе.
// Метод фиктивных областей + разностная схема + метод сопряжённых градиентов.
// Один файл для двух версий:
//   последовательная: g++ -O2 -std=c++11 poisson.cpp -o serial (строки #pragma omp игнорируются)
//   OpenMP:           g++ -O2 -std=c++11 -fopenmp poisson.cpp -o omp (число нитей: export OMP_NUM_THREADS=4)
// Запуск: ./omp M N delta [exact] [file]
//   exact = 1 - тест с известным решением u = sin(x+y) (тогда f = 2 sin(x+y))
//   file      - записать решение в файл (строки "x y w", включая границу) для рисунка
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
        area += px[k] * py[k2] - px[k2] * py[k];
    }
    return fabs(area) / 2;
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
            double cell = h1 * h2;
            double S = intersect_area(x - h1 / 2, x + h1 / 2, y - h2 / 2, y + h2 / 2);

            double F = S / cell * f(x, y);
            double q = (cell - S) / cell / eps2;
            double b = F + q * v0(x, y);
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

// Метод сопряжённых градиентов с диагональным предобуславливанием. Возвращает число итераций.
int solve(vector<double> &w, vector<double> &B, vector<double> &Q, vector<double> &D, double delta) {
    int total = (nx + 2) * ld;
    vector<double> r(total, 0), z(total, 0), p(total, 0), Ap(total, 0);

    for (int k = 0; k < total; k++) r[k] = B[k];    // w = 0, значит r = B
    double zr_old = 0;
    int max_iter = (M - 1) * (N - 1);
    int it;
    for (it = 1; it <= max_iter; it++) {
        // z = D^{-1} r
#pragma omp parallel for
        for (int li = 1; li <= nx; li++)
            for (int lj = 1; lj <= ny; lj++)
                z[idx(li, lj)] = r[idx(li, lj)] / D[idx(li, lj)];
        double zr = dot(z, r);

        // направление спуска (на первой итерации p = z)
        double beta = 0;
        if (it > 1) beta = zr / zr_old;
#pragma omp parallel for
        for (int li = 1; li <= nx; li++)
            for (int lj = 1; lj <= ny; lj++)
                p[idx(li, lj)] = z[idx(li, lj)] + beta * p[idx(li, lj)];

        apply_A(p, Ap, Q);
        double alpha = zr / dot(Ap, p);

#pragma omp parallel for
        for (int li = 1; li <= nx; li++)
            for (int lj = 1; lj <= ny; lj++) {
                w[idx(li, lj)] += alpha * p[idx(li, lj)];
                r[idx(li, lj)] -= alpha * Ap[idx(li, lj)];
            }
        zr_old = zr;

        // условие остановки (16): ||w(k+1) - w(k)|| = |alpha| * ||p||
        double step = fabs(alpha) * sqrt(dot(p, p));
        if (step < delta) break;
    }
    return it;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        printf("usage: %s M N delta [exact] [file]\n", argv[0]);
        return 1;
    }
    M = atoi(argv[1]);
    N = atoi(argv[2]);
    double delta = atof(argv[3]);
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
    fill_coefficients(Q, D, B);

    double t0 = get_time();

    int iters = solve(w, B, Q, D, delta);

    double t1 = get_time();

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

    int threads = get_threads();
    printf("M=%d N=%d procs=1 threads=%d iters=%d time=%.6f s  |w|_C=%.8f |w|_E=%.8f",
           M, N, threads, iters, t1 - t0, wmax, wnorm);
    if (exact_test) printf(" err_C=%.3e", err);
    printf("\n");

    // запись решения в файл: во внутренних узлах найденное w, на границе v0
    if (argc > 5) {
        FILE *out = fopen(argv[5], "w");
        for (int i = 0; i <= M; i++)
            for (int j = 0; j <= N; j++) {
                double x = A1 + i * h1;
                double y = A2 + j * h2;
                double value;
                if (i == 0 || i == M || j == 0 || j == N) value = v0(x, y);
                else value = w[idx(i, j)];
                fprintf(out, "%.5f %.5f %.8f\n", x, y, value);
            }
        fclose(out);
    }
    return 0;
}
