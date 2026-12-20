#pragma once

#include <stddef.h>
#include <stdint.h>

// Small C ABI between the host classes of the "cuda" arithmetic (arith_cuda.cpp, compiled by the
// host C++ compiler, no CUDA headers) and the device code (cuda/*.cu, compiled by nvcc).
//
// Every function returns 0 on success and nonzero on failure; dwt_engine_last_error() describes
// the last failure of the calling thread. Device operations are queued on the engine's stream and
// run asynchronously. These calls wait for the device: dwt_engine_create(), dwt_engine_reset(),
// dwt_engine_free_buffers(), dwt_engine_destroy(), dwt_engine_download(), dwt_engine_read_errors(),
// dwt_engine_write_errors() and dwt_engine_sync().
//
// Digits are int64 vectors of L words, FFT buffers hold dwt_engine_fft_bytes() bytes. Number
// buffers come from dwt_engine_alloc() and are freed by dwt_engine_free_buffers(),
// dwt_engine_reset() or dwt_engine_destroy(). The stream, the FFT plan and the table buffers live
// as long as the engine, so another number of the same length reuses them (dwt_engine_reset()).
// See docs/arithmetic-dwt.md for the math.

#ifdef __cplusplus
extern "C" {
#endif

#define DWT_ENGINE_MAX_BAD_OPS 8

typedef struct DwtEngine DwtEngine;

typedef struct DwtEngineParams
{
    int device;
    int L;                      // real words, even
    int negacyclic;             // c > 0: right-angle transform, complex length L/2; c < 0: real transform of length L
    int64_t c;
    double suspect_roundoff;    // round-off of a product above which its op is recorded as suspect
    const double* weight0;      // negacyclic: L/2 complex a_j*theta^j as (re, im) pairs; cyclic: L real a_j
    const double* weight1;      // negacyclic: L/2 complex i*a_{j+L/2}*theta^j; cyclic: unused
    const double* twist;        // negacyclic: L/2 complex theta^-j; cyclic: unused
    const double* out_scale;    // L: k/(size*a_j), size the complex FFT length
    const int64_t* base;        // L word bases, k*b^w for the top word
    const int64_t* rep_one;     // L digits of k^-1 mod N0 (rep(s) = s*rep_one), or NULL if |c| = 1
    int64_t top_unit;           // |c| = 1: rep(s) is s*top_unit in the top word
} DwtEngineParams;

// Device error record, read at host sync points.
typedef struct DwtEngineErrors
{
    double max_err;             // maximum round-off of normal products; 1 for NaN/inf or integer overflow
    double careful_max_err;     // maximum round-off of careful products
    int bad_op_count;           // normal products with op >= 0 over the suspect threshold
    int bad_ops[DWT_ENGINE_MAX_BAD_OPS]; // the first of them
    int careful_failed;         // a careful product exceeded the suspect threshold
} DwtEngineErrors;

const char* dwt_engine_last_error(void);
// Device name, CUDA runtime and cuFFT versions. Initializes CUDA.
int dwt_engine_device_info(int device, char* buf, size_t size);

int dwt_engine_create(const DwtEngineParams* params, DwtEngine** res);
void dwt_engine_destroy(DwtEngine* e);
// Nonzero if dwt_engine_reset(e, params) can be used: same device, L and transform type.
int dwt_engine_compatible(DwtEngine* e, const DwtEngineParams* params);
// Frees every number buffer and loads the tables of params. The error record is cleared.
int dwt_engine_reset(DwtEngine* e, const DwtEngineParams* params);
// Frees every number buffer (waits for the device).
int dwt_engine_free_buffers(DwtEngine* e);

size_t dwt_engine_fft_bytes(DwtEngine* e);
int dwt_engine_alloc(DwtEngine* e, size_t bytes, void** res);
int dwt_engine_upload(DwtEngine* e, void* dst, const void* src, size_t bytes);
int dwt_engine_download(DwtEngine* e, void* dst, const void* src, size_t bytes);
int dwt_engine_copy(DwtEngine* e, void* dst, const void* src, size_t bytes);
int dwt_engine_zero(DwtEngine* e, void* dst, size_t bytes);

// f = weighted forward transform of digits d.
int dwt_engine_forward(DwtEngine* e, const int64_t* d, void* f);
// Split d = h*S + l (S a power of 2, h = floor((d + S/2)/S)) and transform both halves.
int dwt_engine_forward_split(DwtEngine* e, const int64_t* d, int64_t S, void* fh, void* fl);
// res = fa*fb pointwise. Buffers may alias.
int dwt_engine_pointwise(DwtEngine* e, const void* fa, const void* fb, void* res);
// hh = ha*hb, hl = ha*lb + la*hb, ll = la*lb pointwise. Buffers may alias.
int dwt_engine_pointwise_split(DwtEngine* e, const void* ha, const void* la, const void* hb, const void* lb, void* hh, void* hl, void* ll);
// Inverse transform of f (destroyed), unweight and round: Z = round if S == 0, else Z = Z*S + round.
// The round-off is accumulated into the current op.
int dwt_engine_inverse_round(DwtEngine* e, void* f, int64_t* Z, int64_t S);
// d = normalize(((product) + rep(addin))*mulby + rep(postaddin)), the product being the inverse
// transform of f (destroyed). Closes the current op: careful != 0 records a careful product,
// otherwise a normal one with Reliable op id op (op < 0: none).
int dwt_engine_mul_carry(DwtEngine* e, void* f, int64_t* d, int64_t mulby, int64_t addin, int64_t postaddin, int careful, int op);
// Same with the product given as integers Z (from dwt_engine_inverse_round). Z may alias d.
int dwt_engine_carry(DwtEngine* e, const int64_t* Z, int64_t* d, int64_t mulby, int64_t addin, int64_t postaddin, int careful, int op);
// res = normalize(ca*a + cb*b + rep(s)). b may be NULL, res may alias a or b. Not an op.
int dwt_engine_combine(DwtEngine* e, int64_t* res, int64_t ca, const int64_t* a, int64_t cb, const int64_t* b, int64_t s);

int dwt_engine_read_errors(DwtEngine* e, DwtEngineErrors* res);
int dwt_engine_clear_errors(DwtEngine* e);
// Overwrites the error record. Used by tests to inject errors.
int dwt_engine_write_errors(DwtEngine* e, const DwtEngineErrors* rec);
int dwt_engine_sync(DwtEngine* e);

// FFT adapter, implemented by cuda/fft_cufft.cu, used by cuda/dwt_kernels.cu only.
// real == 0: in-place complex transform of size; real != 0: in-place real transform of size reals,
// (size/2 + 1) complex. Both unnormalized.
typedef struct DwtFFT DwtFFT;
int dwt_fft_create(int size, int real, void* stream, DwtFFT** res);
int dwt_fft_forward(DwtFFT* fft, void* data);
int dwt_fft_inverse(DwtFFT* fft, void* data);
void dwt_fft_destroy(DwtFFT* fft);
int dwt_fft_version(char* buf, size_t size);
void dwt_engine_set_error(const char* error);

#ifdef __cplusplus
}
#endif
