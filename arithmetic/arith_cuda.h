#pragma once

#include <vector>

#include "arithmetic.h"
#include "dwt_layout.h"
#include "cuda/dwt_engine.h"

// CUDA implementation of the k*b^n+c IBDWT arithmetic ("cuda"). The algorithm and the semantics
// are those of the CPU reference "dwtref" (arith_dwtref.h); the device code is behind the C ABI
// of cuda/dwt_engine.h, so this file is compiled by the normal C++ compiler.
// Registered only when compiled with -DARITH_CUDA. No CUDA call is made before setup().

namespace arithmetic
{
#ifdef ARITH_CUDA
    class CudaState;
    class CarefulCudaArithmetic;

    class ArithmeticCUDA : public ArithmeticGPU
    {
    public:
        ArithmeticCUDA()
        {
            _name = "cuda";
            _version = "CUDA IBDWT (cuFFT)";
            _author = "PRST contributors";

            _max_int_mul = 1 << 20;
            _max_max_const_mulby = 1 << 16;
        }

    public:
        virtual ModelState* create_state() override;
    };

    // A number: digits on the device, always valid, and an optional cached forward transform.
    struct CudaNum
    {
        int64_t* d = nullptr;
        void* f = nullptr;
        bool fft = false;
        uint64_t generation = 0; // setup() of the state the buffers belong to
    };

    // Round-off measured on the device for one length (design section 5).
    struct CudaCalibration
    {
        double random = -1;     // maximum round-off of a chain of random squarings with mul-by-const
        double extreme = -1;    // squarings of digits at +-B/2 with random signs, N-1, b^m; reported only
        double coherent = -1;   // squarings of digits all at -B/2, alternating, (N-1)/2; reported only
        int squarings = 0;      // length of the random chain
        bool cached = false;    // read from the calibration cache

        bool valid() const { return squarings > 0; }
        // The length is accepted on the random chain with the tail factor. Adversarial inputs (digits
        // at +-B/2) exceed the hard limit at the selected lengths of CRUS-size numbers, as with dwtref
        // (docs/arithmetic-dwt.md, section 9): they do not arise from squarings of random-looking
        // residues, and the hard limit reports them if they do.
        bool accepted(double limit) const { return random*DwtLayout::TAIL_FACTOR <= limit; }
    };

    class CudaState : public ModelState
    {
        friend class ArithmeticCUDA;
        friend class CudaArithmetic;
        friend class ReliableCudaArithmetic;
    protected:
        CudaState(ArithmeticCUDA* arithmetic) : ModelState(arithmetic)
        {
        }

    public:
        // Round-off of a normal op above which it is suspect.
        static constexpr double SUSPECT_ROUNDOFF = DwtLayout::SUSPECT_ROUNDOFF;
        // Round-off that throws ArithmeticException at the next sync point.
        static constexpr double HARD_ROUNDOFF = DwtLayout::HARD_ROUNDOFF;
        // Calibration: random squarings per length, log2(N)/16 of them within these bounds, so that a
        // test of a small number spends at most a few percent in it, and adversarial squarings.
        static constexpr int CALIBRATION_SQUARINGS = 4096;
        static constexpr int CALIBRATION_MIN_SQUARINGS = 256;
        static constexpr int CALIBRATION_ADVERSARIAL = 64;
        // Changes when the device code, DwtLayout or the predictor change the round-off of a length;
        // invalidates calibrations in the ARITH_CUDA_CALIBRATION file.
        static constexpr int ENGINE_VERSION = 1;
        // Test hook: called on every calibration setup() uses, cached or new; may change it.
        static void (*calibration_hook)(const DwtLayout& layout, CudaCalibration& res);

        virtual ~CudaState();

        ArithmeticCUDA* arithmetic() { return static_cast<ArithmeticCUDA*>(_arithmetic); }
        virtual ModelArithmetic* create_arithmetic() override;
        virtual ModelArithmetic* create_careful_arithmetic() override;
        virtual ModelArithmetic* create_reliable_arithmetic() override;

        virtual void setup(uint64_t k, uint64_t b, uint64_t n, int64_t c) override;
        virtual void setup(const Giant& g) override;
        virtual void done() override;

        virtual bool is_near_transform_limit(double pct) override;
        virtual double ops() override { return _fft_count/2.0; }
        virtual void set_next_ops_carefully(int count) override { _careful_count = count; }

        DwtLayout& layout() { return _layout; }
        // S of the careful digit split, for the final length.
        int64_t careful_split() const { return _careful_split; }
        // The device engine, loaded on first use if setup() did not load it (information only).
        DwtEngine* engine();
        // Calibration of the current length; not valid if setup() ran with information_only.
        const CudaCalibration& calibration() { return _calibration; }
        // Runs the calibration of the current length on the device (not cached).
        CudaCalibration calibrate();
        // Reads the device error record (synchronizes).
        void read_errors(DwtEngineErrors& res);
        void clear_errors();
        // Throws ArithmeticException if the recorded round-off exceeds HARD_ROUNDOFF.
        void check_errors();

    protected:
        // Creates the engine, or reuses it if the length is the same, and loads the tables of the layout.
        void load_engine();
        void destroy_engine();
        // Frees the buffers of the numbers, keeps the engine.
        void free_numbers();
        // Cached calibration of the current length, or a new one.
        CudaCalibration cached_calibration();
        int64_t* alloc_digits();
        void* alloc_fft();
        void* scratch_fft(int i);
        int64_t* scratch_digits();

    protected:
        DwtLayout _layout;
        DwtEngine* _engine = nullptr;
        bool _engine_loaded = false; // the engine holds the tables of _layout
        std::string _device_info;
        CudaCalibration _calibration;
        uint64_t _generation = 1;
        double _predicted_roundoff = 0;
        double _fft_count = 0;
        int _careful_count = 0;
        int64_t _careful_split = 0; // S of the careful digit split
        std::vector<int64_t*> _free_digits;
        std::vector<void*> _free_fft;
        void* _scratch_fft[4] = {};
        int64_t* _scratch_digits = nullptr;
    };

    class CudaArithmetic : public ModelArithmetic
    {
    protected:
        CudaArithmetic(CudaState* state, CarefulCudaArithmetic* careful) : ModelArithmetic(state), _careful(careful) { }
    public:
        CudaArithmetic(CudaState* state);
        virtual ~CudaArithmetic();

        CudaState& state() { return *static_cast<CudaState*>(_state); }
        virtual ModelArithmetic* carefully() override;

    public:
        // Essential part
        virtual void alloc(NumModel& a) override;
        virtual void free(NumModel& a) override;
        virtual void copy(const NumModel& a, NumModel& res) override;
        virtual void move(NumModel&& a, NumModel& res) override;
        virtual void init(int32_t a, NumModel& res) override;
        virtual void init(const std::string& a, NumModel& res) override;
        virtual void init(const Giant& a, NumModel& res) override;
        virtual void init(const SerializedModel& a, NumModel& res) override;
        virtual std::string to_string(const NumModel& a) override;
        virtual void to_Giant(const NumModel& a, Giant& res) override;
        virtual void serialize(const NumModel& a, std::vector<uint32_t>& res) override;
        virtual void transform(NumModel& a, NumModel& res) override;
        virtual void untransform(NumModel& a, NumModel& res) override;
        virtual int cmp(const NumModel& a, const NumModel& b) override;
        virtual int cmp(const NumModel& a, int32_t b) override;
        virtual int cmp(const NumModel& a, const Giant& b) override;

        // Operations
        using ModelArithmetic::add;
        virtual void add(NumModel& a, int32_t b, NumModel& res) override;
        virtual void add(NumModel& a, NumModel& b, NumModel& res, int options) override;
        using ModelArithmetic::sub;
        virtual void sub(NumModel& a, int32_t b, NumModel& res) override;
        virtual void sub(NumModel& a, NumModel& b, NumModel& res, int options) override;
        virtual void neg(NumModel& a, NumModel& res) override;
        using ModelArithmetic::mul;
        virtual void mul(NumModel& a, int32_t b, NumModel& res) override;
        virtual void mul(NumModel& a, NumModel& b, NumModel& res, int options) override;

    protected:
        // Multiplication with constants and carry. careful: 3-product digit split. op: Reliable op id or -1.
        void mul_internal(NumModel& a, NumModel& b, NumModel& res, int options, bool careful, int op);

        // Digits of a number, for reading. Throws if the number belongs to an earlier setup().
        CudaNum& num(const NumModel& a);
        // A number about to be overwritten: buffers of the current setup(), cached transform dropped.
        CudaNum& prepare(NumModel& res);
        void download(const CudaNum& a, std::vector<int64_t>& d);
        void upload(const std::vector<int64_t>& d, NumModel& res);
        void ensure_fft(CudaNum& a);

    protected:
        CarefulCudaArithmetic* _careful = nullptr;
    };

    class CarefulCudaArithmetic : public CudaArithmetic
    {
    public:
        CarefulCudaArithmetic(CudaState* state) : CudaArithmetic(state, this) { }
        virtual ~CarefulCudaArithmetic() { }

        virtual bool is_careful() override { return true; }

        using CudaArithmetic::mul;
        virtual void mul(NumModel& a, NumModel& b, NumModel& res, int options) override;
    };

    // Deferred Reliable protocol, the same as ReliableDwtRefArithmetic (design section 6.3):
    // ops are not synchronized one by one, check() reads the device error record at every commit.
    class ReliableCudaArithmetic : public CudaArithmetic, public Reliable
    {
    public:
        ReliableCudaArithmetic(CudaState* state) : CudaArithmetic(state) { }

        using CudaArithmetic::mul;
        virtual void mul(NumModel& a, NumModel& b, NumModel& res, int options) override;

        virtual void reset() override;
        virtual void check() override;
        virtual void restart(int op = 0) override;
    };
#endif
}
