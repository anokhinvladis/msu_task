// Задача Пуассона в трапеции, вариант 4. MPI-решатель с двумерным разбиением сетки.
// Контрольное решение u = sin(x+y) соответствует правой части f = 2 sin(x+y).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <mpi.h>
using namespace std;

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
    return true;
}

// ---------- обмен граничными слоями ----------
// Отправляет крайний слой соседу и принимает его слой в "призрачные" клетки.
void exchange(vector<double> &v) {
    vector<double> sbuf(ny), rbuf(ny);
    // по x: вправо, затем влево
    for (int lj = 1; lj <= ny; lj++) sbuf[lj - 1] = v[idx(nx, lj)];
    MPI_Sendrecv(&sbuf[0], ny, MPI_DOUBLE, nb_right, 0, &rbuf[0], ny, MPI_DOUBLE, nb_left, 0, cart, MPI_STATUS_IGNORE);
    if (nb_left != MPI_PROC_NULL) for (int lj = 1; lj <= ny; lj++) v[idx(0, lj)] = rbuf[lj - 1];
    for (int lj = 1; lj <= ny; lj++) sbuf[lj - 1] = v[idx(1, lj)];
    MPI_Sendrecv(&sbuf[0], ny, MPI_DOUBLE, nb_left, 1, &rbuf[0], ny, MPI_DOUBLE, nb_right, 1, cart, MPI_STATUS_IGNORE);
    if (nb_right != MPI_PROC_NULL) for (int lj = 1; lj <= ny; lj++) v[idx(nx + 1, lj)] = rbuf[lj - 1];

    // по y: вверх, затем вниз
    vector<double> sb2(nx), rb2(nx);
    for (int li = 1; li <= nx; li++) sb2[li - 1] = v[idx(li, ny)];
    MPI_Sendrecv(&sb2[0], nx, MPI_DOUBLE, nb_up, 2, &rb2[0], nx, MPI_DOUBLE, nb_down, 2, cart, MPI_STATUS_IGNORE);
    if (nb_down != MPI_PROC_NULL) for (int li = 1; li <= nx; li++) v[idx(li, 0)] = rb2[li - 1];
    for (int li = 1; li <= nx; li++) sb2[li - 1] = v[idx(li, 1)];
    MPI_Sendrecv(&sb2[0], nx, MPI_DOUBLE, nb_down, 3, &rb2[0], nx, MPI_DOUBLE, nb_up, 3, cart, MPI_STATUS_IGNORE);
    if (nb_up != MPI_PROC_NULL) for (int li = 1; li <= nx; li++) v[idx(li, ny + 1)] = rb2[li - 1];
}

// ---------- операции метода ----------
// Скалярное произведение (8) с учётом всех процессов.
double dot(vector<double> &a, vector<double> &b) {
    double s = 0;
    for (int li = 1; li <= nx; li++)
        for (int lj = 1; lj <= ny; lj++)
            s += a[idx(li, lj)] * b[idx(li, lj)];
    s = s * h1 * h2;
    double total;
    MPI_Allreduce(&s, &total, 1, MPI_DOUBLE, MPI_SUM, cart);
    s = total;
    return s;
}

// y = A x, оператор из формулы (12). В призрачных клетках x должны быть актуальные значения.
void apply_A(vector<double> &x, vector<double> &y, vector<double> &Q) {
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
    for (int li = 1; li <= nx; li++)
        for (int lj = 1; lj <= ny; lj++) {
            int i = gi0 + li - 1;
            int j = gj0 + lj - 1;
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
        for (int li = 1; li <= nx; li++)
            for (int lj = 1; lj <= ny; lj++)
                z[idx(li, lj)] = r[idx(li, lj)] / D[idx(li, lj)];
        double zr = dot(z, r);

        // направление спуска (на первой итерации p = z)
        double beta = 0;
        if (it > 1) beta = zr / zr_old;
        for (int li = 1; li <= nx; li++)
            for (int lj = 1; lj <= ny; lj++)
                p[idx(li, lj)] = z[idx(li, lj)] + beta * p[idx(li, lj)];

        exchange(p);
        apply_A(p, Ap, Q);
        double alpha = zr / dot(Ap, p);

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
    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    if (argc < 4) {
        if (my_rank == 0) printf("usage: %s M N delta [exact]\n", argv[0]);
        MPI_Finalize();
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

    if (!setup_decomposition()) {
        if (my_rank == 0) printf("no decomposition for %d processes\n", nprocs);
        MPI_Finalize();
        return 1;
    }
    int total = (nx + 2) * ld;
    vector<double> w(total, 0), B(total, 0), Q(total, 0), D(total, 1);
    fill_coefficients(Q, D, B);

    MPI_Barrier(cart);
    double t0 = MPI_Wtime();

    int iters = solve(w, B, Q, D, delta);

    double t1 = MPI_Wtime();

    // время решения - наибольшее по всем процессам
    double my_time = t1 - t0, solve_time;
    MPI_Allreduce(&my_time, &solve_time, 1, MPI_DOUBLE, MPI_MAX, cart);

    // норма решения и (для теста) погрешность в узлах внутри D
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
    MPI_Allreduce(&wmax, &tmp, 1, MPI_DOUBLE, MPI_MAX, cart);
    wmax = tmp;
    MPI_Allreduce(&err, &tmp, 1, MPI_DOUBLE, MPI_MAX, cart);
    err = tmp;

    if (my_rank == 0) {
        printf("M=%d N=%d procs=%d threads=1 iters=%d time=%.6f s  |w|_C=%.8f |w|_E=%.8f",
               M, N, nprocs, iters, solve_time, wmax, wnorm);
        if (exact_test) printf(" err_C=%.3e", err);
        printf(" grid=%dx%d\n", dims[0], dims[1]);
    }
    MPI_Finalize();
    return 0;
}
