// Задача Пуассона в трапеции, вариант 4. Решатель MPI+OpenMP.
// MPI распределяет поддомены между процессами, OpenMP — узлы поддомена между нитями.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <climits>
#include <chrono>
#include <vector>
#include <mpi.h>
#ifdef _OPENMP          // макрос определён, только если компилируем с -fopenmp
#include <omp.h>
#endif
#include <sched.h>      // sched_getaffinity: сколько ядер выделено процессу
using namespace std;

// Число нитей в каждом процессе (без OpenMP - одна)
int get_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// Число логических процессоров в объединении масок привязки нитей.
int allowed_cpus() {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    int failed = 0;
#pragma omp parallel reduction(| : failed)
    {
        cpu_set_t thread_cpus;
        if (sched_getaffinity(0, sizeof(thread_cpus), &thread_cpus) != 0) failed = 1;
        else {
#pragma omp critical
            CPU_OR(&allowed, &allowed, &thread_cpus);
        }
    }
    return failed ? -1 : CPU_COUNT(&allowed);
}

// ---------- прямоугольник Π и трапеция ----------
const double A1 = -3, B1 = 3, A2 = 0, B2 = 3;
const double PX[4] = {-3, 3, 2, -2};   // вершины трапеции (обход против часовой стрелки)
const double PY[4] = {0, 0, 3, 3};

// ---------- глобальные параметры ----------
int M, N;               // число интервалов сетки
double h1, h2, eps2;    // шаги сетки и epsilon^2
int exact_test = 0;     // 1 - тест с точным решением

// Локальный блок узлов: nx*ny внутренних узлов плюс по одному "призрачному" слою с каждой стороны.
// Локальный узел (li,lj), li=1..nx, lj=1..ny, глобальный номер (gi0+li-1, gj0+lj-1).
int nx, ny, gi0, gj0, ld;
int my_rank = 0, nprocs = 1;
int dims[2];                                // сетка процессов: dims[0] по x, dims[1] по y
int nb_left, nb_right, nb_down, nb_up;      // номера соседей (MPI_PROC_NULL, если соседа нет)
MPI_Comm cart;                              // коммуникатор с двумерной топологией
MPI_Datatype column;

enum Phase { INIT, COEFF, WORKSPACE, PRECOND, DIRECTION, OPERATOR, UPDATE,
             HALO, REDUCE, RESULT, CLEANUP, SOLVE, TOTAL, PHASES };
const char *const phase_names[] = {
    "init", "coeff", "workspace", "residual_dot", "direction", "operator", "update",
    "halo_mpi", "reduce_mpi", "result", "cleanup", "solve", "total"
};
double times[PHASES] = {};

double wall_time() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}

struct SolveResult { int iters; bool converged; };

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

// ---------- разбиение узлов по процессам ----------
// Делит n узлов на parts частей так, что размеры отличаются не больше чем на 1.
void split(int n, int parts, int number, int &start, int &count) {
    int base = n / parts;
    int rest = n % parts;
    count = base;
    if (number < rest) count++;
    start = number * base;
    if (number < rest) start += number; else start += rest;
}

// Выбор сетки процессов px*py. Нужно, чтобы отношение числа узлов домена по x и по y
// лежало в [1/2, 2]; из подходящих разбиений берём то, где оно ближе всего к 1.
// Узлы домена считаются вместе с окаймляющим слоем (+2 по каждому направлению).
// Возвращает false, если подходящего разбиения нет.
bool choose_dims(int &px, int &py) {
    px = 1;
    py = nprocs;
    double best = 1e30;
    for (int p = 1; p <= nprocs; p++) {
        if (nprocs % p != 0) continue;
        int q = nprocs / p;
        // наименьший и наибольший размеры доменов по x и по y
        int start, x_min, x_max, y_min, y_max;
        split(M - 1, p, p - 1, start, x_min);
        split(M - 1, p, 0, start, x_max);
        split(N - 1, q, q - 1, start, y_min);
        split(N - 1, q, 0, start, y_max);
        double r_min = (x_min + 2.0) / (y_max + 2.0);
        double r_max = (x_max + 2.0) / (y_min + 2.0);
        if (x_min < 1 || y_min < 1) continue;       // процессов больше, чем узлов
        if (r_min < 0.5 || r_max > 2) continue;     // условие задания не выполнено
        double bad = fabs(log(r_min * r_max));      // 0, если домены квадратные
        if (bad < best) {
            best = bad;
            px = p;
            py = q;
        }
    }
    return best < 1e30;
}

bool setup_decomposition() {
    int coords[2];
    int periods[2] = {0, 0};
    if (!choose_dims(dims[0], dims[1])) return false;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    MPI_Comm_rank(cart, &my_rank);
    MPI_Cart_coords(cart, my_rank, 2, coords);
    MPI_Cart_shift(cart, 0, 1, &nb_left, &nb_right);
    MPI_Cart_shift(cart, 1, 1, &nb_down, &nb_up);
    split(M - 1, dims[0], coords[0], gi0, nx);
    split(N - 1, dims[1], coords[1], gj0, ny);
    gi0 = gi0 + 1;   // внутренние узлы нумеруются с 1
    gj0 = gj0 + 1;
    ld = ny + 2;
    MPI_Type_vector(nx, 1, ld, MPI_DOUBLE, &column);
    MPI_Type_commit(&column);
    return true;
}

// ---------- обмен граничными слоями ----------
// Отправляет крайний слой соседу и принимает его слой в "призрачные" клетки.
void exchange(vector<double> &v) {
    double start = wall_time();
    if (dims[0] > 1) {
        MPI_Sendrecv(&v[idx(nx, 1)], ny, MPI_DOUBLE, nb_right, 0,
                     &v[idx(0, 1)], ny, MPI_DOUBLE, nb_left, 0, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[idx(1, 1)], ny, MPI_DOUBLE, nb_left, 1,
                     &v[idx(nx + 1, 1)], ny, MPI_DOUBLE, nb_right, 1, cart, MPI_STATUS_IGNORE);
    }
    if (dims[1] > 1) {
        MPI_Sendrecv(&v[idx(1, ny)], 1, column, nb_up, 2,
                     &v[idx(1, 0)], 1, column, nb_down, 2, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[idx(1, 1)], 1, column, nb_down, 3,
                     &v[idx(1, ny + 1)], 1, column, nb_up, 3, cart, MPI_STATUS_IGNORE);
    }
    times[HALO] += wall_time() - start;
}

// ---------- операции метода ----------
// Скалярное произведение (8) с учётом всех процессов.
double dot(vector<double> &a, vector<double> &b) {
    double s = 0;
#pragma omp parallel for reduction(+ : s)
    for (int li = 1; li <= nx; li++)
        for (int lj = 1; lj <= ny; lj++)
            s += a[idx(li, lj)] * b[idx(li, lj)];
    s = s * h1 * h2;
    double total;
    MPI_Allreduce(&s, &total, 1, MPI_DOUBLE, MPI_SUM, cart);
    s = total;
    return s;
}

// Ap = A p. Произведения (Ap,p) и (p,p) собираем за один обмен.
void apply_A(const vector<double> &p, vector<double> &Ap, const vector<double> &Q, double (&sums)[2]) {
    double start = wall_time();
    double pap = 0, pp = 0;
#pragma omp parallel for reduction(+ : pap, pp)
    for (int li = 1; li <= nx; li++)
        for (int lj = 1; lj <= ny; lj++) {
            int i = idx(li, lj);
            double c = p[i];
            double dxx = (p[i + ld] - 2 * c + p[i - ld]) / (h1 * h1);
            double dyy = (p[i + 1] - 2 * c + p[i - 1]) / (h2 * h2);
            Ap[i] = -dxx - dyy + Q[i] * c;
            pap += Ap[i] * c;
            pp += c * c;
        }
    double local[2] = {pap * h1 * h2, pp * h1 * h2};
    times[OPERATOR] += wall_time() - start;
    start = wall_time();
    MPI_Allreduce(local, sums, 2, MPI_DOUBLE, MPI_SUM, cart);
    times[REDUCE] += wall_time() - start;
}

// Коэффициенты Q, диагональ D оператора и правая часть B.
void fill_coefficients(vector<double> &Q, vector<double> &D, vector<double> &B) {
#pragma omp parallel for
    for (int li = 1; li <= nx; li++)
        for (int lj = 1; lj <= ny; lj++) {
            int i = gi0 + li - 1;
            int j = gj0 + lj - 1;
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
SolveResult solve(vector<double> &w, const vector<double> &B, const vector<double> &Q,
                  const vector<double> &D, int limit, double delta) {
    double start = wall_time();
    int total = (nx + 2) * ld;
    vector<double> r(B), z(total, 0), p(total, 0), Ap(total, 0);
    times[WORKSPACE] += wall_time() - start;
    double zr_old = 0;
    for (int it = 1; it <= limit; it++) {
        start = wall_time();
        // z = D^{-1} r
        double zr_local = 0;
#pragma omp parallel for reduction(+ : zr_local)
        for (int li = 1; li <= nx; li++)
            for (int lj = 1; lj <= ny; lj++) {
                int i = idx(li, lj);
                z[i] = r[i] / D[i];
                zr_local += z[i] * r[i];
            }
        zr_local *= h1 * h2;
        double zr;
        times[PRECOND] += wall_time() - start;
        start = wall_time();
        MPI_Allreduce(&zr_local, &zr, 1, MPI_DOUBLE, MPI_SUM, cart);
        times[REDUCE] += wall_time() - start;
        if (zr == 0) return {it - 1, true};
        if (!isfinite(zr) || zr < 0) return {-1, false};

        // направление спуска (на первой итерации p = z)
        double beta = 0;
        if (it > 1) beta = zr / zr_old;
        start = wall_time();
#pragma omp parallel for
        for (int li = 1; li <= nx; li++)
            for (int lj = 1; lj <= ny; lj++)
                p[idx(li, lj)] = z[idx(li, lj)] + beta * p[idx(li, lj)];

        times[DIRECTION] += wall_time() - start;
        if (nprocs > 1) exchange(p);
        double sums[2];
        apply_A(p, Ap, Q, sums);
        if (!isfinite(sums[0]) || sums[0] <= 0) return {-1, false};
        double alpha = zr / sums[0];
        double step = fabs(alpha) * sqrt(sums[1]);
        if (!isfinite(step)) return {-1, false};
        start = wall_time();

#pragma omp parallel for
        for (int li = 1; li <= nx; li++)
            for (int lj = 1; lj <= ny; lj++) {
                w[idx(li, lj)] += alpha * p[idx(li, lj)];
                r[idx(li, lj)] -= alpha * Ap[idx(li, lj)];
            }
        times[UPDATE] += wall_time() - start;
        zr_old = zr;

        // условие остановки (16): ||w(k+1) - w(k)|| = |alpha| * ||p||
        if (step < delta) return {it, true};
    }
    return {limit, false};
}

int main(int argc, char **argv) {
    double started = wall_time();
    // MPI вызывается только главной нитью и только вне параллельных областей
    int provided;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) return 1;
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    if (provided < MPI_THREAD_FUNNELED) {
        if (my_rank == 0) fprintf(stderr, "MPI_THREAD_FUNNELED is unavailable\n");
        MPI_Finalize();
        return 1;
    }
    if (argc < 4 || argc > 6) {
        if (my_rank == 0) printf("usage: %s M N delta [exact] [max_iters]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    char *m_end, *n_end, *delta_end, *limit_end = nullptr;
    long m = strtol(argv[1], &m_end, 10), n = strtol(argv[2], &n_end, 10);
    double delta = strtod(argv[3], &delta_end);
    long limit = argc > 5 ? strtol(argv[5], &limit_end, 10) : INT_MAX;
    if (*m_end || *n_end || *delta_end || m < 2 || n < 2 ||
        m >= INT_MAX || n >= INT_MAX || (m + 1LL) * (n + 1LL) > INT_MAX ||
        !isfinite(delta) || delta <= 0 || (limit_end && *limit_end) || limit < 1 || limit > INT_MAX) {
        if (my_rank == 0) fprintf(stderr, "invalid grid dimensions, delta or iteration limit\n");
        MPI_Finalize();
        return 1;
    }
    M = m;
    N = n;
    if (argc > 4) exact_test = atoi(argv[4]);
#ifdef _OPENMP
    omp_set_dynamic(0);
#endif

    h1 = (B1 - A1) / M;
    h2 = (B2 - A2) / N;
    double h = h1;
    if (h2 > h) h = h2;
    eps2 = h * h * h * h;       // epsilon = h^2

    if (!setup_decomposition()) {
        if (my_rank == 0) printf("no decomposition for %d processes\n", nprocs);
        MPI_Finalize();
        return 1;
    }
    int total = (nx + 2) * ld;
    vector<double> w(total, 0), B(total, 0), Q(total, 0), D(total, 1);
    times[INIT] = wall_time() - started;
    double t = wall_time();
    fill_coefficients(Q, D, B);
    times[COEFF] = wall_time() - t;

    MPI_Barrier(cart);
    t = wall_time();
    SolveResult solved = solve(w, B, Q, D, min<long>(limit, (M - 1) * (N - 1)), delta);
    times[SOLVE] = wall_time() - t;
    if (solved.iters < 0) {
        if (my_rank == 0) fprintf(stderr, "Conjugate gradient breakdown\n");
        MPI_Type_free(&column);
        MPI_Comm_free(&cart);
        MPI_Finalize();
        return 1;
    }

    t = wall_time();
    double wmax = 0, err = 0;
    for (int li = 1; li <= nx; li++)
        for (int lj = 1; lj <= ny; lj++) {
            double x = A1 + (gi0 + li - 1) * h1;
            double y = A2 + (gj0 + lj - 1) * h2;
            double value = w[idx(li, lj)];
            if (fabs(value) > wmax) wmax = fabs(value);
            if (exact_test && inside_D(x, y)) {
                double e = fabs(value - sin(x + y));
                if (e > err) err = e;
            }
        }
    double wnorm = sqrt(dot(w, w));
    double tmp;
    int cpus = allowed_cpus(), min_cpus;
    MPI_Allreduce(&cpus, &min_cpus, 1, MPI_INT, MPI_MIN, cart);
    MPI_Allreduce(&wmax, &tmp, 1, MPI_DOUBLE, MPI_MAX, cart);
    wmax = tmp;
    MPI_Allreduce(&err, &tmp, 1, MPI_DOUBLE, MPI_MAX, cart);
    err = tmp;

    times[RESULT] = wall_time() - t;

    t = wall_time();
    for (auto *array : {&w, &Q, &D, &B}) vector<double>().swap(*array);
    MPI_Type_free(&column);
    MPI_Comm_free(&cart);
    times[CLEANUP] = wall_time() - t;
    times[TOTAL] = wall_time() - started;
    double max_times[PHASES];
    MPI_Reduce(times, max_times, PHASES, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    t = wall_time();
    MPI_Finalize();
    double finalize = wall_time() - t;

    if (my_rank == 0) {
        printf("M=%d N=%d procs=%d threads=%d iters=%d time=%.6f s  |w|_C=%.8f |w|_E=%.8f",
               M, N, nprocs, get_threads(), solved.iters, max_times[SOLVE], wmax, wnorm);
        if (exact_test) printf(" err_C=%.3e", err);
        printf(" grid=%dx%d cpus=%d converged=%d\n", dims[0], dims[1], min_cpus, solved.converged);
        printf("PROFILE");
        for (int k = 0; k < PHASES; ++k) printf(" %s=%.9f", phase_names[k], max_times[k]);
        printf(" mpi_finalize_root=%.9f\n", finalize);
    }
    return 0;
}
