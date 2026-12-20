// FFT adapter of the DWT engine: cuFFT.
// cuFFT is loaded at run time with dlopen, so a binary with the cuda arithmetic starts and runs
// the CPU arithmetics on machines without a GPU or without the CUDA libraries.
// The loader is POSIX only (dlopen, libcufft.so.12, $CUDA_PATH/lib64); the Windows build (M3) needs
// a LoadLibrary/GetProcAddress path for cufft64_12.dll (docs/arithmetic-dwt.md, porting notes).

#ifdef _WIN32
#error "fft_cufft.cu: the cuFFT loader is POSIX only, port it to LoadLibrary for Windows."
#endif
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <mutex>
#include <string>
#include <cuda_runtime.h>
#include <cufft.h>
#include "dwt_engine.h"

namespace
{
    struct CufftApi
    {
        void* handle = nullptr;
        std::string error;
        cufftResult (*plan1d)(cufftHandle*, int, cufftType, int) = nullptr;
        cufftResult (*set_stream)(cufftHandle, cudaStream_t) = nullptr;
        cufftResult (*exec_z2z)(cufftHandle, cufftDoubleComplex*, cufftDoubleComplex*, int) = nullptr;
        cufftResult (*exec_d2z)(cufftHandle, cufftDoubleReal*, cufftDoubleComplex*) = nullptr;
        cufftResult (*exec_z2d)(cufftHandle, cufftDoubleComplex*, cufftDoubleReal*) = nullptr;
        cufftResult (*destroy)(cufftHandle) = nullptr;
        cufftResult (*get_version)(int*) = nullptr;

        template<class T>
        bool sym(T& f, const char* name)
        {
            f = (T)dlsym(handle, name);
            if (f == nullptr)
                error = std::string("symbol ") + name + " not found in cuFFT";
            return f != nullptr;
        }

        void load()
        {
            const char* names[] = { "libcufft.so.12", "libcufft.so", nullptr };
            std::string tried;
            for (int i = 0; names[i] != nullptr && handle == nullptr; i++)
            {
                handle = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
                tried += (i > 0 ? ", " : "") + std::string(names[i]);
            }
            if (handle == nullptr)
            {
                // Not in the library path: try the toolkit directory.
                const char* cuda_path = getenv("CUDA_PATH");
                std::string path = std::string(cuda_path != nullptr ? cuda_path : "/usr/local/cuda") + "/lib64/libcufft.so.12";
                handle = dlopen(path.data(), RTLD_NOW | RTLD_LOCAL);
                tried += ", " + path;
            }
            if (handle == nullptr)
            {
                error = "cuFFT not found (tried " + tried + ")";
                return;
            }
            if (!sym(plan1d, "cufftPlan1d") || !sym(set_stream, "cufftSetStream") || !sym(exec_z2z, "cufftExecZ2Z") ||
                !sym(exec_d2z, "cufftExecD2Z") || !sym(exec_z2d, "cufftExecZ2D") || !sym(destroy, "cufftDestroy") ||
                !sym(get_version, "cufftGetVersion"))
            {
                dlclose(handle);
                handle = nullptr;
            }
        }
    };

    CufftApi* api()
    {
        static CufftApi a;
        static std::once_flag once;
        std::call_once(once, [] { a.load(); });
        if (a.handle == nullptr)
        {
            dwt_engine_set_error(a.error.data());
            return nullptr;
        }
        return &a;
    }

    int fail(const char* what, cufftResult r)
    {
        char buf[100];
        snprintf(buf, sizeof(buf), "%s failed (cuFFT error %d)", what, (int)r);
        dwt_engine_set_error(buf);
        return 1;
    }
}

struct DwtFFT
{
    cufftHandle plan = 0;
    cufftHandle plan_inverse = 0; // real transforms need a second plan
    bool real = false;
};

extern "C" int dwt_fft_create(int size, int real, void* stream, DwtFFT** res)
{
    CufftApi* a = api();
    if (a == nullptr)
        return 1;
    DwtFFT* fft = new DwtFFT();
    fft->real = real != 0;
    cufftResult r;
    if ((r = a->plan1d(&fft->plan, size, real ? CUFFT_D2Z : CUFFT_Z2Z, 1)) != CUFFT_SUCCESS)
    {
        delete fft;
        return fail("cufftPlan1d", r);
    }
    if (real && (r = a->plan1d(&fft->plan_inverse, size, CUFFT_Z2D, 1)) != CUFFT_SUCCESS)
    {
        a->destroy(fft->plan);
        delete fft;
        return fail("cufftPlan1d", r);
    }
    if ((r = a->set_stream(fft->plan, (cudaStream_t)stream)) != CUFFT_SUCCESS || (real && (r = a->set_stream(fft->plan_inverse, (cudaStream_t)stream)) != CUFFT_SUCCESS))
    {
        dwt_fft_destroy(fft);
        return fail("cufftSetStream", r);
    }
    *res = fft;
    return 0;
}

extern "C" int dwt_fft_forward(DwtFFT* fft, void* data)
{
    CufftApi* a = api();
    cufftResult r;
    if (fft->real)
        r = a->exec_d2z(fft->plan, (cufftDoubleReal*)data, (cufftDoubleComplex*)data);
    else
        r = a->exec_z2z(fft->plan, (cufftDoubleComplex*)data, (cufftDoubleComplex*)data, CUFFT_FORWARD);
    return r == CUFFT_SUCCESS ? 0 : fail("forward FFT", r);
}

extern "C" int dwt_fft_inverse(DwtFFT* fft, void* data)
{
    CufftApi* a = api();
    cufftResult r;
    if (fft->real)
        r = a->exec_z2d(fft->plan_inverse, (cufftDoubleComplex*)data, (cufftDoubleReal*)data);
    else
        r = a->exec_z2z(fft->plan, (cufftDoubleComplex*)data, (cufftDoubleComplex*)data, CUFFT_INVERSE);
    return r == CUFFT_SUCCESS ? 0 : fail("inverse FFT", r);
}

extern "C" void dwt_fft_destroy(DwtFFT* fft)
{
    if (fft == nullptr)
        return;
    CufftApi* a = api();
    if (a != nullptr)
    {
        if (fft->plan != 0)
            a->destroy(fft->plan);
        if (fft->plan_inverse != 0)
            a->destroy(fft->plan_inverse);
    }
    delete fft;
}

extern "C" int dwt_fft_version(char* buf, size_t size)
{
    CufftApi* a = api();
    if (a == nullptr)
        return 1;
    int version = 0;
    a->get_version(&version);
    snprintf(buf, size, "cuFFT %d.%d.%d", version/1000, (version/100)%10, version%100); // CUFFT_VERSION = major*1000 + minor*100 + patch
    return 0;
}
