// Device code of the k*b^n+c IBDWT engine: weighting, pointwise products, unweighting, rounding,
// constants, carry, digit split for careful products and the device error record.
// The algorithm is the one of DwtRefEngine and DwtRefArithmetic (arith_dwtref.cpp);
// see docs/arithmetic-dwt.md.

#include <stdio.h>
#include <string.h>
#include <cmath>
#include <string>
#include <unordered_set>
#include <vector>
#include <cuda_runtime.h>
#include "dwt_engine.h"

namespace
{
    thread_local std::string g_error;

    const int BLOCK = 128;      // threads per block
    const int SEGMENT = 32;     // minimum words per thread in the carry kernels
    const double SEGMENT_BITS = 64; // minimum bits of the word bases of a segment before its last word
    const int MAX_WRAPS = 64;       // carry wraps of a single-segment carry pass

    // Porting (docs/arithmetic-dwt.md, porting notes): __int128 needs a host compiler with 128-bit
    // integers (not MSVC), and record_op_err() assumes 32-lane warps (not wave64 HIP).
    typedef __int128 int128;

    struct DeviceRecord
    {
        unsigned long long op_err; // bits of the (non-negative) round-off of the current op
        unsigned long long max_err;
        unsigned long long careful_max_err;
        int bad_op_count;
        int bad_ops[DWT_ENGINE_MAX_BAD_OPS];
        int careful_failed;
    };

    // Engine constants passed to every kernel by value.
    struct Tables
    {
        int L;
        int H;                  // complex FFT length (negacyclic) or L/2 + 1 (cyclic)
        int segments;           // carry segments, see segment_starts()
        const int* seg_start;   // first word of each segment, seg_start[segments] = L
        int negacyclic;
        int64_t c;
        int64_t top_unit;
        double suspect;
        const double2* twist;
        const double* scale;
        const int64_t* base;
        const int64_t* rep_one;
        int64_t* cout;          // carry out of each segment
        DeviceRecord* rec;
    };

    __device__ __forceinline__ void record_max(unsigned long long* p, double v)
    {
        atomicMax(p, (unsigned long long)__double_as_longlong(v));
    }

    __device__ __forceinline__ bool fits64(int128 x)
    {
        return x >= (int128)INT64_MIN && x <= (int128)INT64_MAX;
    }

    // floor(X/B), B > 0.
    __device__ __forceinline__ int128 floor_div(int128 X, int64_t B)
    {
        if (X >= (int128)(INT64_MIN/2) && X <= (int128)(INT64_MAX/2))
        {
            long long x = (long long)X;
            long long q = x/B;
            if (x - q*B < 0)
                q--;
            return q;
        }
        int128 q = X/B;
        if (X - q*B < 0)
            q--;
        return q;
    }

    // Digit j of rep(s) == s*k^-1 mod N0, as added by DwtLayout::add_constant.
    __device__ __forceinline__ int128 rep(const Tables& t, int64_t s, int j)
    {
        if (s == 0)
            return 0;
        if (t.rep_one != nullptr)
            return (int128)s*t.rep_one[j];
        return j == t.L - 1 ? (int128)s*t.top_unit : 0;
    }

    // Unweighted inverse transform output for word j (before rounding).
    __device__ __forceinline__ double unweight(const Tables& t, const void* f, int j)
    {
        if (t.negacyclic)
        {
            const double2* z = (const double2*)f;
            int i = j < t.H ? j : j - t.H;
            double2 v = z[i];
            double2 r = t.twist[i];
            double x = j < t.H ? v.x*r.x - v.y*r.y : v.x*r.y + v.y*r.x;
            return x*t.scale[j];
        }
        return ((const double*)f)[j]*t.scale[j];
    }

    // Same rule as DwtRefEngine::inverse_round.
    __device__ __forceinline__ int64_t round_word(double val, double& err)
    {
        if (!(fabs(val) < 4e18))
        {
            err = 1.0;
            return 0;
        }
        double r = rint(val);
        err = fmax(err, fabs(val - r));
        return (int64_t)r;
    }

    // Warp-reduced maximum into the current op's round-off. All threads of the warp must call it.
    __device__ __forceinline__ void record_op_err(const Tables& t, double err, bool overflow)
    {
        if (overflow)
        {
            err = 1.0;
            record_max(&t.rec->max_err, 1.0);
        }
        for (int offset = 16; offset > 0; offset /= 2)
            err = fmax(err, __shfl_down_sync(0xFFFFFFFF, err, offset));
        if ((threadIdx.x & 31) == 0 && err > 0)
            record_max(&t.rec->op_err, err);
    }

    // c > 0: u_j = (a_j*d_j + i*a_{j+H}*d_{j+H})*theta^j. SPLIT: transform h and l of d = h*S + l.
    template<bool SPLIT>
    __global__ void weight_negacyclic(Tables t, const int64_t* d, const double2* w0, const double2* w1, int shift, double2* zh, double2* zl)
    {
        int j = blockIdx.x*blockDim.x + threadIdx.x;
        if (j >= t.H)
            return;
        double2 a = w0[j];
        double2 b = w1[j];
        int64_t x = d[j];
        int64_t y = d[j + t.H];
        if (!SPLIT)
        {
            zh[j] = make_double2(x*a.x + y*b.x, x*a.y + y*b.y);
            return;
        }
        int64_t S = (int64_t)1 << shift;
        int64_t xh = (x + S/2) >> shift;
        int64_t yh = (y + S/2) >> shift;
        double xl = (double)(x - xh*S);
        double yl = (double)(y - yh*S);
        zh[j] = make_double2(xh*a.x + yh*b.x, xh*a.y + yh*b.y);
        zl[j] = make_double2(xl*a.x + yl*b.x, xl*a.y + yl*b.y);
    }

    // c < 0: real a_j*d_j.
    template<bool SPLIT>
    __global__ void weight_cyclic(Tables t, const int64_t* d, const double* w, int shift, double* zh, double* zl)
    {
        int j = blockIdx.x*blockDim.x + threadIdx.x;
        if (j >= t.L)
            return;
        int64_t x = d[j];
        if (!SPLIT)
        {
            zh[j] = x*w[j];
            return;
        }
        int64_t S = (int64_t)1 << shift;
        int64_t xh = (x + S/2) >> shift;
        zh[j] = xh*w[j];
        zl[j] = (x - xh*S)*w[j];
    }

    __device__ __forceinline__ double2 cmul(double2 a, double2 b)
    {
        return make_double2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
    }

    __global__ void pointwise(int count, const double2* a, const double2* b, double2* res)
    {
        int j = blockIdx.x*blockDim.x + threadIdx.x;
        if (j >= count)
            return;
        res[j] = cmul(a[j], b[j]);
    }

    __global__ void pointwise_split(int count, const double2* ha, const double2* la, const double2* hb, const double2* lb, double2* hh, double2* hl, double2* ll)
    {
        int j = blockIdx.x*blockDim.x + threadIdx.x;
        if (j >= count)
            return;
        double2 xh = ha[j];
        double2 xl = la[j];
        double2 yh = hb[j];
        double2 yl = lb[j];
        double2 p = cmul(xh, yl);
        double2 q = cmul(xl, yh);
        hh[j] = cmul(xh, yh);
        hl[j] = make_double2(p.x + q.x, p.y + q.y);
        ll[j] = cmul(xl, yl);
    }

    // Z = round(product) or Z = Z*S + round(product).
    __global__ void round_product(Tables t, const void* f, int64_t* Z, int64_t S)
    {
        int j = blockIdx.x*blockDim.x + threadIdx.x;
        double err = 0;
        bool overflow = false;
        if (j < t.L)
        {
            int64_t r = round_word(unweight(t, f, j), err);
            if (S == 0)
                Z[j] = r;
            else
            {
                int128 x = (int128)Z[j]*S + r;
                overflow = !fits64(x);
                Z[j] = overflow ? 0 : (int64_t)x;
            }
        }
        record_op_err(t, err, overflow);
    }

    // Carry pass 1: X_j = ((input_j + rep(addin)_j)*mulby + rep(postaddin)_j), balanced digits within
    // each segment, the carry out of the segment goes to t.cout.
    // MODE 0: input is the rounded product in f. MODE 1: input is ca*A_j + cb*B_j.
    template<int MODE>
    __global__ void carry_pass1(Tables t, const void* f, const int64_t* A, int64_t ca, const int64_t* B, int64_t cb, int64_t* d, int64_t mulby, int64_t addin, int64_t postaddin)
    {
        int s = blockIdx.x*blockDim.x + threadIdx.x;
        double err = 0;
        bool overflow = false;
        if (s < t.segments)
        {
            int j1 = t.seg_start[s + 1];
            int128 carry = 0;
            for (int j = t.seg_start[s]; j < j1; j++)
            {
                int128 X;
                if (MODE == 0)
                    X = round_word(unweight(t, f, j), err);
                else
                {
                    X = (int128)ca*A[j];
                    if (B != nullptr)
                        X += (int128)cb*B[j];
                }
                X += rep(t, addin, j);
                if (mulby != 1)
                    X *= mulby;
                X += rep(t, postaddin, j) + carry;
                int64_t base = t.base[j];
                int128 q = floor_div(X + base/2, base);
                d[j] = (int64_t)(X - q*base);
                carry = q;
            }
            if (!fits64(carry))
            {
                overflow = true;
                carry = 0;
            }
            t.cout[s] = (int64_t)carry;
        }
        record_op_err(t, err, overflow);
    }

    // Carry pass 2: add the carry of the previous segment (for the first segment, the carry out of
    // the top word, in units of k*b^n == -c) and ripple it until it is absorbed. The word bases of a
    // segment hold at least SEGMENT_BITS bits before its last word, so whatever reaches that word is
    // at most about 1 and stays there: the digits are valid but not strictly balanced.
    // With a single segment (tiny N) the carry out of the top word wraps again until it is absorbed:
    // each wrap divides it by k*b^n/|c| >= 2, so MAX_WRAPS passes leave at most 1 in the top word
    // (2|c| close to k*b^n, as in 1*2^20+524287, needs about 20 wraps).
    // finish != 0 closes the op: 1 normal, 2 careful.
    __global__ void carry_pass2(Tables t, int64_t* d, int finish, int op)
    {
        int s = blockIdx.x*blockDim.x + threadIdx.x;
        if (s < t.segments)
        {
            int128 carry = s == 0 ? -(int128)t.c*t.cout[t.segments - 1] : (int128)t.cout[s - 1];
            int j0 = t.seg_start[s];
            int j1 = t.seg_start[s + 1];
            for (int pass = 0; carry != 0; pass++)
            {
                bool wrap = t.segments == 1 && pass < MAX_WRAPS;
                int j;
                for (j = j0; j < j1 && carry != 0; j++)
                {
                    int128 X = d[j] + carry;
                    if (j == j1 - 1 && !wrap)
                    {
                        if (!fits64(X))
                        {
                            record_max(&t.rec->max_err, 1.0);
                            X = 0;
                        }
                        d[j] = (int64_t)X;
                        carry = 0;
                        break;
                    }
                    int64_t base = t.base[j];
                    int128 q = floor_div(X + base/2, base);
                    d[j] = (int64_t)(X - q*base);
                    carry = q;
                }
                if (carry != 0)
                {
                    if (!fits64(carry))
                    {
                        record_max(&t.rec->max_err, 1.0);
                        carry = 0;
                    }
                    carry = -(int128)t.c*carry;
                }
            }
        }
        if (finish != 0 && s == 0)
        {
            DeviceRecord* r = t.rec;
            double err = __longlong_as_double((long long)r->op_err);
            r->op_err = 0;
            if (finish == 2)
            {
                record_max(&r->careful_max_err, err);
                if (err > t.suspect)
                    r->careful_failed = 1;
            }
            else
            {
                record_max(&r->max_err, err);
                if (op >= 0 && err > t.suspect)
                {
                    if (r->bad_op_count < DWT_ENGINE_MAX_BAD_OPS)
                        r->bad_ops[r->bad_op_count] = op;
                    r->bad_op_count++;
                }
            }
        }
    }

    inline int blocks(int count)
    {
        return (count + BLOCK - 1)/BLOCK;
    }

    int fail(const char* what, cudaError_t err)
    {
        g_error = std::string(what) + ": " + cudaGetErrorString(err);
        // A failed runtime call (an out-of-memory cudaMalloc, say) leaves its error pending, and the
        // next LAUNCH_CHECK would report it. Sticky errors stay set either way.
        (void)cudaGetLastError();
        return 1;
    }

    // Clears the pending error of unchecked calls (cleanup paths).
    void clear_pending_error()
    {
        (void)cudaGetLastError();
    }
}

#define CUDA_CHECK(what, x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) return fail(what, err_); } while (0)
#define LAUNCH_CHECK(what) CUDA_CHECK(what, cudaGetLastError())

// Operations the host may queue ahead of the device. Each op ends with an event; before
// queueing more, the host sleeps on the event of the op INFLIGHT_OPS back. Without this
// the host runs ahead until the launch queue is full and then spins inside the driver.
#define INFLIGHT_OPS 3

// Make the host sleep instead of spin while it waits for the device. The flag must be set
// before the primary context is created; if it already exists, keep its flags.
static void set_blocking_sync()
{
    static bool done = false;
    if (done)
        return;
    done = true;
    if (cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync) != cudaSuccess)
        cudaGetLastError();
}

struct DwtEngine
{
    int device = 0;
    int L = 0;
    int negacyclic = 0;
    Tables t;
    cudaStream_t stream = nullptr;
    cudaEvent_t inflight[INFLIGHT_OPS] = {};
    long long ops_queued = 0;
    DwtFFT* fft = nullptr;
    size_t fft_bytes = 0;
    // Tables, allocated once for L and reloaded by dwt_engine_reset().
    int* seg_start = nullptr;
    void* weight0 = nullptr;
    void* weight1 = nullptr;
    double2* twist = nullptr;
    double* scale = nullptr;
    int64_t* base = nullptr;
    int64_t* rep_one = nullptr;
    std::vector<void*> tables;
    // Number buffers from dwt_engine_alloc().
    std::unordered_set<void*> allocations;
};

extern "C" void dwt_engine_set_error(const char* error)
{
    g_error = error;
}

extern "C" const char* dwt_engine_last_error(void)
{
    return g_error.data();
}

extern "C" int dwt_engine_device_info(int device, char* buf, size_t size)
{
    int count = 0;
    set_blocking_sync();
    CUDA_CHECK("cudaGetDeviceCount", cudaGetDeviceCount(&count));
    if (device < 0 || device >= count)
    {
        g_error = "device " + std::to_string(device) + " not found (" + std::to_string(count) + " devices)";
        return 1;
    }
    cudaDeviceProp prop;
    CUDA_CHECK("cudaGetDeviceProperties", cudaGetDeviceProperties(&prop, device));
    int runtime = 0;
    CUDA_CHECK("cudaRuntimeGetVersion", cudaRuntimeGetVersion(&runtime));
    char fft[64] = "cuFFT ?";
    if (dwt_fft_version(fft, sizeof(fft)) != 0)
        return 1;
    snprintf(buf, size, "%s, CUDA %d.%d, %s", prop.name, runtime/1000, (runtime%1000)/10, fft);
    return 0;
}

namespace
{
    template<class T>
    int alloc_table(DwtEngine* e, size_t count, T** res)
    {
        void* p = nullptr;
        CUDA_CHECK("cudaMalloc", cudaMalloc(&p, count*sizeof(T)));
        e->tables.push_back(p);
        *res = (T*)p;
        return 0;
    }

    // Queued on the engine stream: the legacy NULL stream does not order against a non-blocking
    // stream. load_tables() synchronizes before the host vectors are freed.
    template<class T>
    int upload_table(DwtEngine* e, T* dst, const T* src, size_t count)
    {
        CUDA_CHECK("cudaMemcpyAsync", cudaMemcpyAsync(dst, src, count*sizeof(T), cudaMemcpyHostToDevice, e->stream));
        return 0;
    }

    // Carry segments: at least SEGMENT words, and at least SEGMENT_BITS bits of word bases before
    // the last word of the segment, so a carry entering the segment is absorbed in it.
    // Zero-width words (base 1) hold no bits.
    std::vector<int> segment_starts(const int64_t* base, int L)
    {
        std::vector<int> starts(1, 0);
        double bits = 0;
        for (int j = 0; j < L; j++)
        {
            if (j - starts.back() >= SEGMENT && bits - std::log2((double)base[j - 1]) >= SEGMENT_BITS)
            {
                starts.push_back(j);
                bits = 0;
            }
            bits += std::log2((double)base[j]);
        }
        // The last segment must satisfy the same rule, else it is merged into the previous one.
        if (starts.size() > 1 && bits - std::log2((double)base[L - 1]) < SEGMENT_BITS)
            starts.pop_back();
        starts.push_back(L);
        return starts;
    }

    // Stream, FFT plan and table buffers for (device, L, transform type).
    int create(const DwtEngineParams* p, DwtEngine* e)
    {
        set_blocking_sync();
        CUDA_CHECK("cudaSetDevice", cudaSetDevice(p->device));
        CUDA_CHECK("cudaStreamCreate", cudaStreamCreateWithFlags(&e->stream, cudaStreamNonBlocking));
        for (int i = 0; i < INFLIGHT_OPS; i++)
            CUDA_CHECK("cudaEventCreate", cudaEventCreateWithFlags(&e->inflight[i], cudaEventBlockingSync | cudaEventDisableTiming));
        int L = p->L;
        e->L = L;
        e->negacyclic = p->negacyclic != 0;
        int H = e->negacyclic ? L/2 : L/2 + 1;
        e->fft_bytes = (size_t)H*sizeof(double2);
        int max_segments = L/SEGMENT + 1;
        Tables& t = e->t;
        if (alloc_table(e, max_segments + 1, &e->seg_start) != 0 || alloc_table(e, max_segments, &t.cout) != 0 || alloc_table(e, 1, &t.rec) != 0)
            return 1;
        double2* w;
        double* wr;
        if (e->negacyclic)
        {
            if (alloc_table(e, H, &w) != 0)
                return 1;
            e->weight0 = w;
            if (alloc_table(e, H, &w) != 0)
                return 1;
            e->weight1 = w;
            if (alloc_table(e, H, &e->twist) != 0)
                return 1;
        }
        else
        {
            if (alloc_table(e, L, &wr) != 0)
                return 1;
            e->weight0 = wr;
        }
        if (alloc_table(e, L, &e->scale) != 0 || alloc_table(e, L, &e->base) != 0 || alloc_table(e, L, &e->rep_one) != 0)
            return 1;
        if (dwt_fft_create(e->negacyclic ? L/2 : L, !e->negacyclic, e->stream, &e->fft) != 0)
            return 1;
        return 0;
    }

    // Loads the tables of a number and clears the error record, on the engine stream, and waits for
    // the copies: the next work on the stream sees the new tables, and the host arrays of p may be freed.
    int load_tables(const DwtEngineParams* p, DwtEngine* e)
    {
        int L = e->L;
        Tables& t = e->t;
        t.L = L;
        t.negacyclic = e->negacyclic;
        t.H = t.negacyclic ? L/2 : L/2 + 1;
        std::vector<int> starts = segment_starts(p->base, L);
        t.segments = (int)starts.size() - 1;
        if (upload_table(e, e->seg_start, starts.data(), starts.size()) != 0)
            return 1;
        t.seg_start = e->seg_start;
        t.c = p->c;
        t.top_unit = p->top_unit;
        t.suspect = p->suspect_roundoff;
        if (t.negacyclic)
        {
            if (upload_table(e, (double2*)e->weight0, (const double2*)p->weight0, t.H) != 0 || upload_table(e, (double2*)e->weight1, (const double2*)p->weight1, t.H) != 0 ||
                upload_table(e, e->twist, (const double2*)p->twist, t.H) != 0)
                return 1;
            t.twist = e->twist;
        }
        else if (upload_table(e, (double*)e->weight0, p->weight0, L) != 0)
            return 1;
        if (upload_table(e, e->scale, p->out_scale, L) != 0 || upload_table(e, e->base, p->base, L) != 0)
            return 1;
        t.scale = e->scale;
        t.base = e->base;
        t.rep_one = nullptr;
        if (p->rep_one != nullptr)
        {
            if (upload_table(e, e->rep_one, p->rep_one, L) != 0)
                return 1;
            t.rep_one = e->rep_one;
        }
        CUDA_CHECK("cudaMemsetAsync", cudaMemsetAsync(t.rec, 0, sizeof(DeviceRecord), e->stream));
        CUDA_CHECK("cudaStreamSynchronize", cudaStreamSynchronize(e->stream));
        return 0;
    }
}

extern "C" int dwt_engine_create(const DwtEngineParams* params, DwtEngine** res)
{
    DwtEngine* e = new DwtEngine();
    memset(&e->t, 0, sizeof(e->t));
    e->device = params->device;
    if (create(params, e) != 0 || load_tables(params, e) != 0)
    {
        std::string error = g_error;
        dwt_engine_destroy(e);
        g_error = error;
        return 1;
    }
    *res = e;
    return 0;
}

extern "C" int dwt_engine_compatible(DwtEngine* e, const DwtEngineParams* params)
{
    return e->device == params->device && e->L == params->L && e->negacyclic == (params->negacyclic != 0);
}

extern "C" int dwt_engine_reset(DwtEngine* e, const DwtEngineParams* params)
{
    if (!dwt_engine_compatible(e, params))
    {
        g_error = "dwt_engine_reset: incompatible parameters";
        return 1;
    }
    if (dwt_engine_free_buffers(e) != 0)
        return 1;
    return load_tables(params, e);
}

extern "C" int dwt_engine_free_buffers(DwtEngine* e)
{
    CUDA_CHECK("cudaStreamSynchronize", cudaStreamSynchronize(e->stream));
    for (void* p : e->allocations)
        cudaFree(p);
    e->allocations.clear();
    clear_pending_error();
    return 0;
}

extern "C" void dwt_engine_destroy(DwtEngine* e)
{
    if (e == nullptr)
        return;
    if (e->stream != nullptr)
        cudaStreamSynchronize(e->stream);
    dwt_fft_destroy(e->fft);
    for (void* p : e->allocations)
        cudaFree(p);
    for (void* p : e->tables)
        cudaFree(p);
    for (int i = 0; i < INFLIGHT_OPS; i++)
        if (e->inflight[i] != nullptr)
            cudaEventDestroy(e->inflight[i]);
    if (e->stream != nullptr)
        cudaStreamDestroy(e->stream);
    clear_pending_error();
    delete e;
}

extern "C" size_t dwt_engine_fft_bytes(DwtEngine* e)
{
    return e->fft_bytes;
}

extern "C" int dwt_engine_alloc(DwtEngine* e, size_t bytes, void** res)
{
    void* p = nullptr;
    CUDA_CHECK("cudaMalloc", cudaMalloc(&p, bytes));
    e->allocations.insert(p);
    *res = p;
    return 0;
}

extern "C" int dwt_engine_upload(DwtEngine* e, void* dst, const void* src, size_t bytes)
{
    // Pageable source: returns once the data is staged, the caller may reuse src.
    CUDA_CHECK("upload", cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, e->stream));
    return 0;
}

extern "C" int dwt_engine_download(DwtEngine* e, void* dst, const void* src, size_t bytes)
{
    CUDA_CHECK("download", cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, e->stream));
    CUDA_CHECK("download", cudaStreamSynchronize(e->stream));
    return 0;
}

extern "C" int dwt_engine_copy(DwtEngine* e, void* dst, const void* src, size_t bytes)
{
    CUDA_CHECK("copy", cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, e->stream));
    return 0;
}

extern "C" int dwt_engine_zero(DwtEngine* e, void* dst, size_t bytes)
{
    CUDA_CHECK("memset", cudaMemsetAsync(dst, 0, bytes, e->stream));
    return 0;
}

namespace
{
    int forward(DwtEngine* e, const int64_t* d, int shift, void* fh, void* fl)
    {
        const Tables& t = e->t;
        if (t.negacyclic)
        {
            if (fl == nullptr)
                weight_negacyclic<false><<<blocks(t.H), BLOCK, 0, e->stream>>>(t, d, (const double2*)e->weight0, (const double2*)e->weight1, 0, (double2*)fh, nullptr);
            else
                weight_negacyclic<true><<<blocks(t.H), BLOCK, 0, e->stream>>>(t, d, (const double2*)e->weight0, (const double2*)e->weight1, shift, (double2*)fh, (double2*)fl);
        }
        else
        {
            if (fl == nullptr)
                weight_cyclic<false><<<blocks(t.L), BLOCK, 0, e->stream>>>(t, d, (const double*)e->weight0, 0, (double*)fh, nullptr);
            else
                weight_cyclic<true><<<blocks(t.L), BLOCK, 0, e->stream>>>(t, d, (const double*)e->weight0, shift, (double*)fh, (double*)fl);
        }
        LAUNCH_CHECK("weight kernel");
        if (dwt_fft_forward(e->fft, fh) != 0)
            return 1;
        if (fl != nullptr && dwt_fft_forward(e->fft, fl) != 0)
            return 1;
        return 0;
    }

    int carry(DwtEngine* e, const void* f, const int64_t* A, int64_t ca, const int64_t* B, int64_t cb, int64_t* d, int64_t mulby, int64_t addin, int64_t postaddin, int finish, int op)
    {
        const Tables& t = e->t;
        if (f != nullptr)
            carry_pass1<0><<<blocks(t.segments), BLOCK, 0, e->stream>>>(t, f, nullptr, 0, nullptr, 0, d, mulby, addin, postaddin);
        else
            carry_pass1<1><<<blocks(t.segments), BLOCK, 0, e->stream>>>(t, nullptr, A, ca, B, cb, d, mulby, addin, postaddin);
        LAUNCH_CHECK("carry kernel");
        carry_pass2<<<blocks(t.segments), BLOCK, 0, e->stream>>>(t, d, finish, op);
        LAUNCH_CHECK("carry kernel");
        // Every op ends here: bound how far the host runs ahead (see INFLIGHT_OPS).
        cudaEvent_t& ev = e->inflight[e->ops_queued % INFLIGHT_OPS];
        if (e->ops_queued >= INFLIGHT_OPS)
            CUDA_CHECK("cudaEventSynchronize", cudaEventSynchronize(ev));
        CUDA_CHECK("cudaEventRecord", cudaEventRecord(ev, e->stream));
        e->ops_queued++;
        return 0;
    }
}

extern "C" int dwt_engine_forward(DwtEngine* e, const int64_t* d, void* f)
{
    return forward(e, d, 0, f, nullptr);
}

extern "C" int dwt_engine_forward_split(DwtEngine* e, const int64_t* d, int64_t S, void* fh, void* fl)
{
    int shift = 0;
    while (((int64_t)1 << shift) < S)
        shift++;
    return forward(e, d, shift, fh, fl);
}

extern "C" int dwt_engine_pointwise(DwtEngine* e, const void* fa, const void* fb, void* res)
{
    pointwise<<<blocks(e->t.H), BLOCK, 0, e->stream>>>(e->t.H, (const double2*)fa, (const double2*)fb, (double2*)res);
    LAUNCH_CHECK("pointwise kernel");
    return 0;
}

extern "C" int dwt_engine_pointwise_split(DwtEngine* e, const void* ha, const void* la, const void* hb, const void* lb, void* hh, void* hl, void* ll)
{
    pointwise_split<<<blocks(e->t.H), BLOCK, 0, e->stream>>>(e->t.H, (const double2*)ha, (const double2*)la, (const double2*)hb, (const double2*)lb, (double2*)hh, (double2*)hl, (double2*)ll);
    LAUNCH_CHECK("pointwise kernel");
    return 0;
}

extern "C" int dwt_engine_inverse_round(DwtEngine* e, void* f, int64_t* Z, int64_t S)
{
    if (dwt_fft_inverse(e->fft, f) != 0)
        return 1;
    round_product<<<blocks(e->t.L), BLOCK, 0, e->stream>>>(e->t, f, Z, S);
    LAUNCH_CHECK("round kernel");
    return 0;
}

extern "C" int dwt_engine_mul_carry(DwtEngine* e, void* f, int64_t* d, int64_t mulby, int64_t addin, int64_t postaddin, int careful, int op)
{
    if (dwt_fft_inverse(e->fft, f) != 0)
        return 1;
    return carry(e, f, nullptr, 0, nullptr, 0, d, mulby, addin, postaddin, careful ? 2 : 1, op);
}

extern "C" int dwt_engine_carry(DwtEngine* e, const int64_t* Z, int64_t* d, int64_t mulby, int64_t addin, int64_t postaddin, int careful, int op)
{
    return carry(e, nullptr, Z, 1, nullptr, 0, d, mulby, addin, postaddin, careful ? 2 : 1, op);
}

extern "C" int dwt_engine_combine(DwtEngine* e, int64_t* res, int64_t ca, const int64_t* a, int64_t cb, const int64_t* b, int64_t s)
{
    return carry(e, nullptr, a, ca, b, cb, res, 1, s, 0, 0, -1);
}

extern "C" int dwt_engine_read_errors(DwtEngine* e, DwtEngineErrors* res)
{
    DeviceRecord r;
    CUDA_CHECK("error record", cudaMemcpyAsync(&r, e->t.rec, sizeof(r), cudaMemcpyDeviceToHost, e->stream));
    CUDA_CHECK("error record", cudaStreamSynchronize(e->stream));
    memset(res, 0, sizeof(*res));
    memcpy(&res->max_err, &r.max_err, sizeof(double));
    memcpy(&res->careful_max_err, &r.careful_max_err, sizeof(double));
    res->bad_op_count = r.bad_op_count;
    for (int i = 0; i < DWT_ENGINE_MAX_BAD_OPS && i < r.bad_op_count; i++)
        res->bad_ops[i] = r.bad_ops[i];
    res->careful_failed = r.careful_failed;
    return 0;
}

extern "C" int dwt_engine_write_errors(DwtEngine* e, const DwtEngineErrors* rec)
{
    DeviceRecord r;
    memset(&r, 0, sizeof(r));
    memcpy(&r.max_err, &rec->max_err, sizeof(double));
    memcpy(&r.careful_max_err, &rec->careful_max_err, sizeof(double));
    r.bad_op_count = rec->bad_op_count;
    for (int i = 0; i < DWT_ENGINE_MAX_BAD_OPS; i++)
        r.bad_ops[i] = rec->bad_ops[i];
    r.careful_failed = rec->careful_failed;
    CUDA_CHECK("error record", cudaMemcpyAsync(e->t.rec, &r, sizeof(r), cudaMemcpyHostToDevice, e->stream));
    CUDA_CHECK("error record", cudaStreamSynchronize(e->stream));
    return 0;
}

extern "C" int dwt_engine_clear_errors(DwtEngine* e)
{
    CUDA_CHECK("error record", cudaMemsetAsync(e->t.rec, 0, sizeof(DeviceRecord), e->stream));
    return 0;
}

extern "C" int dwt_engine_sync(DwtEngine* e)
{
    CUDA_CHECK("cudaStreamSynchronize", cudaStreamSynchronize(e->stream));
    return 0;
}
