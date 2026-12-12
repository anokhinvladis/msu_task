// Задача Пуассона в трапеции, вариант 4. Решатель MPI+CUDA.
#include <algorithm>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <mpi.h>
#include <cuda_runtime.h>

using namespace std;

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
        area += (px[k] - xa) * (py[k2] - ya) - (px[k2] - xa) * (py[k] - ya);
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

constexpr int block_size = 128;
constexpr int warp_size = 32;

struct Grid {
    int nx, ny, ld, count;
    double inv_h1sq, inv_h2sq;

    __device__ int index(int k) const { return (k / ny + 1) * ld + k % ny + 1; }
};

struct Sums { double first, second; };

// В редукции участвуют все нити warp. Частичные суммы записываются в глобальную память.
__device__ double warp_sum(double value) {
    for (int offset = warp_size / 2; offset; offset /= 2) {
#if CUDART_VERSION >= 9000
        value += __shfl_down_sync(0xffffffffu, value, offset);
#else
        int hi = __shfl_down(__double2hiint(value), offset);
        int lo = __shfl_down(__double2loint(value), offset);
        value += __hiloint2double(hi, lo);
#endif
    }
    return value;
}

__device__ void write_partial(Sums value, Sums *out) {
    value.first = warp_sum(value.first);
    value.second = warp_sum(value.second);
    if (threadIdx.x % warp_size == 0)
        out[(blockIdx.x * blockDim.x + threadIdx.x) / warp_size] = value;
}

__global__ void residual_dot(Grid g, const double *r, const double *inv_diag, Sums *out) {
    double sum = 0;
    for (long long k = blockIdx.x * blockDim.x + threadIdx.x; k < g.count; k += blockDim.x * gridDim.x) {
        int i = g.index(k);
        sum += r[i] * (inv_diag[i] * r[i]);
    }
    write_partial({sum, 0}, out);
}

__global__ void direction(Grid g, const double *r, const double *inv_diag, double beta, double *p) {
    for (long long k = blockIdx.x * blockDim.x + threadIdx.x; k < g.count; k += blockDim.x * gridDim.x) {
        int i = g.index(k);
        p[i] = inv_diag[i] * r[i] + beta * p[i];
    }
}

__global__ void apply_operator(Grid g, const double *p, const double *q, double *ap, Sums *out) {
    Sums sum = {0, 0};
    for (long long k = blockIdx.x * blockDim.x + threadIdx.x; k < g.count; k += blockDim.x * gridDim.x) {
        int i = g.index(k);
        double c = p[i];
        double dxx = (p[i + g.ld] - 2 * c + p[i - g.ld]) * g.inv_h1sq;
        double dyy = (p[i + 1] - 2 * c + p[i - 1]) * g.inv_h2sq;
        ap[i] = -dxx - dyy + q[i] * c;
        sum.first += ap[i] * c;
        sum.second += c * c;
    }
    write_partial(sum, out);
}

__global__ void sum_partials(const Sums *partial, int count, double area, Sums *result) {
    Sums sum = {0, 0};
    for (int k = threadIdx.x; k < count; k += warp_size) {
        sum.first += partial[k].first;
        sum.second += partial[k].second;
    }
    sum.first = warp_sum(sum.first);
    sum.second = warp_sum(sum.second);
    if (threadIdx.x == 0) *result = {sum.first * area, sum.second * area};
}

__global__ void update(Grid g, double alpha, const double *p, const double *ap, double *w, double *r) {
    for (long long k = blockIdx.x * blockDim.x + threadIdx.x; k < g.count; k += blockDim.x * gridDim.x) {
        int i = g.index(k);
        w[i] += alpha * p[i];
        r[i] -= alpha * ap[i];
    }
}

// Порядок граничных слоёв в буфере: слева, справа, снизу, сверху. Углы не передаются.
__global__ void pack(Grid g, const double *p, double *packet) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < g.ny) {
        packet[k] = p[g.ld + k + 1];
        packet[g.ny + k] = p[g.nx * g.ld + k + 1];
    }
    if (k < g.nx) {
        packet[2 * g.ny + k] = p[(k + 1) * g.ld + 1];
        packet[2 * g.ny + g.nx + k] = p[(k + 1) * g.ld + g.ny];
    }
}

__global__ void unpack(Grid g, const double *packet, double *p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < g.ny) {
        p[k + 1] = packet[k];
        p[(g.nx + 1) * g.ld + k + 1] = packet[g.ny + k];
    }
    if (k < g.nx) {
        p[(k + 1) * g.ld] = packet[2 * g.ny + k];
        p[(k + 1) * g.ld + g.ny + 1] = packet[2 * g.ny + g.nx + k];
    }
}

void check(cudaError_t code, const char *operation) {
    if (code != cudaSuccess) {
        fprintf(stderr, "rank %d: %s: %s\n", my_rank, operation, cudaGetErrorString(code));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

template<typename T>
T *device_buffer(size_t count) {
    T *ptr;
    check(cudaMalloc(&ptr, count * sizeof(T)), "cudaMalloc");
    return ptr;
}

double wall_time() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}

enum Phase { INIT, COEFF, H2D, D2H, HALO, REDUCE, RESULT, OUTPUT, CLEANUP, SOLVE, TOTAL, PHASES };
const char *const phase_names[] = {
    "init", "coeff", "h2d", "d2h", "halo_mpi", "reduce_mpi",
    "result", "output", "cleanup", "solve", "total"
};
double times[PHASES] = {};

struct KernelTime {
    cudaEvent_t start, stop;
    double seconds = 0;

    void create() {
        check(cudaEventCreate(&start), "cudaEventCreate");
        check(cudaEventCreate(&stop), "cudaEventCreate");
    }
    void begin() { check(cudaEventRecord(start), "kernel start"); }
    void end() {
        check(cudaGetLastError(), "kernel launch");
        check(cudaEventRecord(stop), "kernel end");
    }
    void collect() {
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
        seconds += ms * 0.001;
    }
    void destroy() {
        check(cudaEventDestroy(start), "cudaEventDestroy");
        check(cudaEventDestroy(stop), "cudaEventDestroy");
    }
};

enum Kernel { RESIDUAL_DOT, DIRECTION, OPERATOR, SUM_Z, SUM_AP, UPDATE, PACK, UNPACK, KERNELS };
const char *const kernel_names[] = {
    "residual_dot", "direction", "operator", "sum_z", "sum_ap", "update", "pack", "unpack"
};
KernelTime kernels[KERNELS];

void copy_timed(void *dst, const void *src, size_t bytes, cudaMemcpyKind direction, Phase phase) {
    double start = wall_time();
    check(cudaMemcpy(dst, src, bytes, direction), "cudaMemcpy");
    times[phase] += wall_time() - start;
}

void exchange(Grid g, double *p, double *send_device, double *recv_device,
              double *send_host, double *recv_host) {
    size_t bytes = 2ULL * (g.nx + g.ny) * sizeof(double);
    int blocks = (max(g.nx, g.ny) - 1) / block_size + 1;
    kernels[PACK].begin();
    pack<<<blocks, block_size>>>(g, p, send_device);
    kernels[PACK].end();
    // Упаковка заканчивается до начала замера копирования GPU → CPU.
    check(cudaEventSynchronize(kernels[PACK].stop), "halo pack");
    copy_timed(send_host, send_device, bytes, cudaMemcpyDeviceToHost, D2H);

    double start = wall_time();
    if (dims[0] > 1) {
        MPI_Sendrecv(send_host + ny, ny, MPI_DOUBLE, nb_right, 0,
                     recv_host, ny, MPI_DOUBLE, nb_left, 0, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(send_host, ny, MPI_DOUBLE, nb_left, 1,
                     recv_host + ny, ny, MPI_DOUBLE, nb_right, 1, cart, MPI_STATUS_IGNORE);
    }
    if (dims[1] > 1) {
        MPI_Sendrecv(send_host + 2 * ny + nx, nx, MPI_DOUBLE, nb_up, 2,
                     recv_host + 2 * ny, nx, MPI_DOUBLE, nb_down, 2, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(send_host + 2 * ny, nx, MPI_DOUBLE, nb_down, 3,
                     recv_host + 2 * ny + nx, nx, MPI_DOUBLE, nb_up, 3, cart, MPI_STATUS_IGNORE);
    }
    times[HALO] += wall_time() - start;
    copy_timed(recv_device, recv_host, bytes, cudaMemcpyHostToDevice, H2D);
    kernels[UNPACK].begin();
    unpack<<<blocks, block_size>>>(g, recv_device, p);
    kernels[UNPACK].end();
}

Sums reduce(Sums *partial, int parts, Sums *result, int count, Kernel kernel) {
    kernels[kernel].begin();
    sum_partials<<<1, warp_size>>>(partial, parts, h1 * h2, result);
    kernels[kernel].end();
    check(cudaEventSynchronize(kernels[kernel].stop), "local reduction");
    Sums local, global = {0, 0};
    copy_timed(&local, result, sizeof(local), cudaMemcpyDeviceToHost, D2H);
    double values[2] = {local.first, local.second}, totals[2];
    double start = wall_time();
    MPI_Allreduce(values, totals, count, MPI_DOUBLE, MPI_SUM, cart);
    times[REDUCE] += wall_time() - start;
    global.first = totals[0];
    if (count == 2) global.second = totals[1];
    return global;
}

struct DeviceData {
    double *w, *r, *p, *ap, *q, *inv_diag;
    double *send_device, *recv_device, *send_host, *recv_host;
    Sums *partial, *scalar;
};

struct SolveResult { int iters; bool converged; };

SolveResult solve(Grid g, const DeviceData &d, int blocks, int limit, double delta) {
    int parts = blocks * block_size / warp_size;
    double previous_zr = 0;
    for (int it = 0; it < limit; ++it) {
        kernels[RESIDUAL_DOT].begin();
        residual_dot<<<blocks, block_size>>>(g, d.r, d.inv_diag, d.partial);
        kernels[RESIDUAL_DOT].end();
        double zr = reduce(d.partial, parts, d.scalar, 1, SUM_Z).first;
        if (it > 0) kernels[UPDATE].collect();
        kernels[RESIDUAL_DOT].collect();
        kernels[SUM_Z].collect();
        if (zr == 0) return {it, true};
        if (!std::isfinite(zr) || zr < 0) return {-1, false};

        double beta = it == 0 ? 0 : zr / previous_zr;
        kernels[DIRECTION].begin();
        direction<<<blocks, block_size>>>(g, d.r, d.inv_diag, beta, d.p);
        kernels[DIRECTION].end();
        if (nprocs > 1) exchange(g, d.p, d.send_device, d.recv_device, d.send_host, d.recv_host);
        kernels[OPERATOR].begin();
        apply_operator<<<blocks, block_size>>>(g, d.p, d.q, d.ap, d.partial);
        kernels[OPERATOR].end();
        Sums sums = reduce(d.partial, parts, d.scalar, 2, SUM_AP);
        kernels[DIRECTION].collect();
        kernels[OPERATOR].collect();
        kernels[SUM_AP].collect();
        if (nprocs > 1) {
            kernels[PACK].collect();
            kernels[UNPACK].collect();
        }
        if (!std::isfinite(sums.first) || sums.first <= 0) return {-1, false};
        double alpha = zr / sums.first;
        double step = fabs(alpha) * sqrt(sums.second);
        if (!std::isfinite(step)) return {-1, false};

        kernels[UPDATE].begin();
        update<<<blocks, block_size>>>(g, alpha, d.p, d.ap, d.w, d.r);
        kernels[UPDATE].end();
        if (step < delta || it + 1 == limit) {
            check(cudaEventSynchronize(kernels[UPDATE].stop), "final update");
            kernels[UPDATE].collect();
            return {it + 1, step < delta};
        }
        previous_zr = zr;
    }
    return {0, false};
}

void fill_coefficients(Grid g, double *q, double *inv_diag, double *rhs) {
    double cell = h1 * h2;
    for (int li = 1; li <= nx; ++li) {
        double x = A1 + (gi0 + li - 1) * h1;
        for (int lj = 1; lj <= ny; ++lj) {
            double y = A2 + (gj0 + lj - 1) * h2;
            double xa = x - h1 / 2, xb = x + h1 / 2, ya = y - h2 / 2, yb = y + h2 / 2;
            double inner_width = 3 - yb / 3, outer_width = 3 - ya / 3;
            double fraction;
            if (xa >= -inner_width && xb <= inner_width) fraction = 1;
            else if (xb <= -outer_width || xa >= outer_width) fraction = 0;
            else fraction = max(0.0, min(1.0, intersect_area(xa, xb, ya, yb) / cell));
            int i = idx(li, lj);
            q[i] = (1 - fraction) / eps2;
            rhs[i] = fraction * f(x, y);
            if (q[i] != 0) rhs[i] += q[i] * v0(x, y);
            if (gi0 + li == 2) rhs[i] += v0(A1, y) * g.inv_h1sq;
            if (gi0 + li == M) rhs[i] += v0(B1, y) * g.inv_h1sq;
            if (gj0 + lj == 2) rhs[i] += v0(x, A2) * g.inv_h2sq;
            if (gj0 + lj == N) rhs[i] += v0(x, B2) * g.inv_h2sq;
            inv_diag[i] = 1 / (2 * g.inv_h1sq + 2 * g.inv_h2sq + q[i]);
        }
    }
}

bool save_solution(const vector<double> &w, const char *path) {
    vector<double> local(nx * ny);
    for (int i = 0; i < nx; ++i)
        copy_n(&w[idx(i + 1, 1)], ny, &local[i * ny]);
    vector<int> counts, offsets;
    vector<double> gathered;
    if (my_rank == 0) {
        counts.resize(nprocs);
        offsets.resize(nprocs);
        int offset = 0;
        for (int rank = 0; rank < nprocs; ++rank) {
            int coords[2], x0, y0, xcount, ycount;
            MPI_Cart_coords(cart, rank, 2, coords);
            split(M - 1, dims[0], coords[0], x0, xcount);
            split(N - 1, dims[1], coords[1], y0, ycount);
            counts[rank] = xcount * ycount;
            offsets[rank] = offset;
            offset += counts[rank];
        }
        gathered.resize(offset);
    }
    MPI_Gatherv(local.data(), nx * ny, MPI_DOUBLE, gathered.data(), counts.data(), offsets.data(),
                MPI_DOUBLE, 0, cart);
    int success = 1;
    if (my_rank == 0) {
        vector<double> interior((M - 1) * (N - 1));
        for (int rank = 0; rank < nprocs; ++rank) {
            int coords[2], x0, y0, xcount, ycount;
            MPI_Cart_coords(cart, rank, 2, coords);
            split(M - 1, dims[0], coords[0], x0, xcount);
            split(N - 1, dims[1], coords[1], y0, ycount);
            for (int i = 0; i < xcount; ++i)
                copy_n(&gathered[offsets[rank] + i * ycount], ycount,
                       &interior[(x0 + i) * (N - 1) + y0]);
        }
        FILE *out = fopen(path, "w");
        if (out) {
            for (int i = 0; i <= M; ++i)
                for (int j = 0; j <= N; ++j) {
                    double x = A1 + i * h1, y = A2 + j * h2;
                    double value = i == 0 || i == M || j == 0 || j == N
                        ? v0(x, y) : interior[(i - 1) * (N - 1) + j - 1];
                    fprintf(out, "%.5f %.5f %.8f\n", x, y, value);
                }
            success = fclose(out) == 0;
        } else success = 0;
        if (!success) perror(path);
    }
    MPI_Bcast(&success, 1, MPI_INT, 0, cart);
    return success != 0;
}

int select_gpu() {
    MPI_Comm local;
    MPI_Comm_split_type(cart, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local);
    int local_rank, local_size, count;
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_size(local, &local_size);
    check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    int device = count == 1 ? 0 : local_rank;
    if (device >= count) {
        fprintf(stderr, "rank %d has %d visible GPUs, unable to bind GPU %d\n", my_rank, count, device);
        MPI_Abort(cart, 1);
    }
    check(cudaSetDevice(device), "cudaSetDevice");
    constexpr int id_size = 32;
    char id[id_size] = {};
    vector<char> ids(local_size * id_size);
    check(cudaDeviceGetPCIBusId(id, id_size, device), "cudaDeviceGetPCIBusId");
    MPI_Allgather(id, id_size, MPI_CHAR, ids.data(), id_size, MPI_CHAR, local);
    for (int i = 0; i < local_rank; ++i) {
        if (strcmp(id, &ids[i * id_size]) == 0) {
            fprintf(stderr, "rank %d: multiple MPI ranks selected GPU %s\n", my_rank, id);
            MPI_Abort(cart, 1);
        }
    }
    MPI_Comm_free(&local);
    return device;
}

int main(int argc, char **argv) {
    double started = wall_time();
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    if (argc < 4 || argc > 7) {
        if (my_rank == 0) fprintf(stderr, "usage: %s M N delta [exact] [file|-] [max_iters]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    char *m_end, *n_end, *d_end, *limit_end = nullptr;
    long m = strtol(argv[1], &m_end, 10), n = strtol(argv[2], &n_end, 10);
    double delta = strtod(argv[3], &d_end);
    long limit = argc > 6 ? strtol(argv[6], &limit_end, 10) : INT_MAX;
    if (*m_end || *n_end || *d_end || m < 2 || n < 2 || m >= INT_MAX || n >= INT_MAX ||
        (m + 1LL) * (n + 1LL) > INT_MAX || !std::isfinite(delta) || delta <= 0 ||
        (limit_end && *limit_end) || limit < 1 || limit > INT_MAX) {
        if (my_rank == 0) fprintf(stderr, "invalid grid dimensions, delta or iteration limit\n");
        MPI_Finalize();
        return 1;
    }
    M = m;
    N = n;
    if (argc > 4) exact_test = atoi(argv[4]);
    h1 = (B1 - A1) / M;
    h2 = (B2 - A2) / N;
    double h = max(h1, h2);
    eps2 = h * h * h * h;
    if (!setup_decomposition()) {
        if (my_rank == 0) fprintf(stderr, "no decomposition for %d processes\n", nprocs);
        MPI_Finalize();
        return 1;
    }
    int device = select_gpu();
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
    Grid g = {nx, ny, ld, nx * ny, 1 / (h1 * h1), 1 / (h2 * h2)};
    int blocks = min((g.count - 1) / block_size + 1, 16 * prop.multiProcessorCount);
    size_t elements = (nx + 2ULL) * ld, bytes = elements * sizeof(double);
    DeviceData d = {};
    d.w = device_buffer<double>(elements);
    d.r = device_buffer<double>(elements);
    d.p = device_buffer<double>(elements);
    d.ap = device_buffer<double>(elements);
    d.q = device_buffer<double>(elements);
    d.inv_diag = device_buffer<double>(elements);
    d.partial = device_buffer<Sums>(blocks * block_size / warp_size);
    d.scalar = device_buffer<Sums>(1);
    if (nprocs > 1) {
        size_t count = 2ULL * (nx + ny);
        d.send_device = device_buffer<double>(count);
        d.recv_device = device_buffer<double>(count);
        check(cudaMallocHost(&d.send_host, count * sizeof(double)), "allocate send halo");
        check(cudaMallocHost(&d.recv_host, count * sizeof(double)), "allocate receive halo");
        fill_n(d.recv_host, count, 0.0);
    }
    for (auto &kernel : kernels) kernel.create();
    check(cudaMemset(d.w, 0, bytes), "zero w");
    check(cudaMemset(d.p, 0, bytes), "zero p");
    check(cudaDeviceSynchronize(), "initialization");
    times[INIT] = wall_time() - started;

    {
        double start = wall_time();
        vector<double> q(elements), inv_diag(elements), rhs(elements);
        fill_coefficients(g, q.data(), inv_diag.data(), rhs.data());
        times[COEFF] = wall_time() - start;
        copy_timed(d.q, q.data(), bytes, cudaMemcpyHostToDevice, H2D);
        copy_timed(d.inv_diag, inv_diag.data(), bytes, cudaMemcpyHostToDevice, H2D);
        copy_timed(d.r, rhs.data(), bytes, cudaMemcpyHostToDevice, H2D);
    }
    MPI_Barrier(cart);
    double start = wall_time();
    SolveResult solved = solve(g, d, blocks, min<long>(limit, (M - 1) * (N - 1)), delta);
    times[SOLVE] = wall_time() - start;
    if (solved.iters < 0) {
        if (my_rank == 0) fprintf(stderr, "conjugate gradient breakdown\n");
        MPI_Abort(cart, 1);
    }

    vector<double> w(elements);
    copy_timed(w.data(), d.w, bytes, cudaMemcpyDeviceToHost, D2H);
    start = wall_time();
    double norms[3] = {0, 0, 0}, maxima[2], ww;
    for (int i = 1; i <= nx; ++i)
        for (int j = 1; j <= ny; ++j) {
            double value = w[idx(i, j)];
            norms[0] = max(norms[0], fabs(value));
            norms[2] += value * value;
            if (exact_test) {
                double x = A1 + (gi0 + i - 1) * h1, y = A2 + (gj0 + j - 1) * h2;
                if (inside_D(x, y)) norms[1] = max(norms[1], fabs(value - v0(x, y)));
            }
        }
    MPI_Reduce(norms, maxima, 2, MPI_DOUBLE, MPI_MAX, 0, cart);
    MPI_Reduce(norms + 2, &ww, 1, MPI_DOUBLE, MPI_SUM, 0, cart);
    times[RESULT] = wall_time() - start;
    int status = 0;
    if (argc > 5 && strcmp(argv[5], "-") != 0) {
        start = wall_time();
        if (!save_solution(w, argv[5])) status = 1;
        times[OUTPUT] = wall_time() - start;
    }

    start = wall_time();
    for (auto &kernel : kernels) kernel.destroy();
    for (auto p : {d.w, d.r, d.p, d.ap, d.q, d.inv_diag, d.send_device, d.recv_device})
        if (p) check(cudaFree(p), "free grid or halo buffer");
    check(cudaFree(d.partial), "free partial");
    check(cudaFree(d.scalar), "free scalar");
    if (nprocs > 1) {
        check(cudaFreeHost(d.send_host), "free send halo");
        check(cudaFreeHost(d.recv_host), "free receive halo");
    }
    vector<double>().swap(w);
    MPI_Comm_free(&cart);
    times[CLEANUP] = wall_time() - start;
    times[TOTAL] = wall_time() - started;

    double max_times[PHASES], local_kernel_times[KERNELS], max_kernel_times[KERNELS];
    for (int k = 0; k < KERNELS; ++k) local_kernel_times[k] = kernels[k].seconds;
    MPI_Reduce(times, max_times, PHASES, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_kernel_times, max_kernel_times, KERNELS, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    start = wall_time();
    MPI_Finalize();
    double finalize = wall_time() - start;
    if (my_rank == 0) {
        printf("M=%d N=%d procs=%d threads=1 iters=%d time=%.6f s  |w|_C=%.8f |w|_E=%.8f",
               M, N, nprocs, solved.iters, max_times[SOLVE], maxima[0], sqrt(ww * h1 * h2));
        if (exact_test) printf(" err_C=%.3e", maxima[1]);
        printf(" grid=%dx%d converged=%d gpu=\"%s\"\n", dims[0], dims[1], solved.converged, prop.name);
        printf("PROFILE");
        for (int k = 0; k < PHASES; ++k) printf(" %s=%.9f", phase_names[k], max_times[k]);
        for (int k = 0; k < KERNELS; ++k) printf(" %s=%.9f", kernel_names[k], max_kernel_times[k]);
        printf(" mpi_finalize_root=%.9f gpu_arrays_mib=%.2f\n", finalize, 6.0 * bytes / (1024 * 1024));
    }
    return status;
}
