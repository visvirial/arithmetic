#pragma once

#include <complex>
#include <stack>

#include "arithmetic.h"
#include "dwt_layout.h"

// CPU reference implementation of the k*b^n+c IBDWT arithmetic ("dwtref").
// It runs the same algorithm as the GPU backend with a plain double FFT and is meant
// as a GPU-free oracle for tests. Registered only when compiled with -DARITH_DWT_REF.

namespace arithmetic
{
#ifdef ARITH_DWT_REF
    class DwtRefState;
    class CarefulDwtRefArithmetic;

    class ArithmeticDwtRef : public ArithmeticCPU
    {
    public:
        ArithmeticDwtRef()
        {
            _name = "dwtref";
            _version = "CPU reference IBDWT";
            _author = "PRST contributors";

            _max_int_mul = 1 << 20;
            _max_max_const_mulby = 1 << 16;
        }

    public:
        virtual ModelState* create_state() override;
    };

    // Simple mixed-radix complex FFT in double, sizes 2^a*3^b*5^c, unnormalized.
    class DwtRefFFT
    {
    public:
        void init(int size);
        int size() const { return _size; }
        void forward(std::vector<std::complex<double>>& a) { transform(a, false); }
        void inverse(std::vector<std::complex<double>>& a) { transform(a, true); }

    private:
        void transform(std::vector<std::complex<double>>& a, bool inverse);
        void pass(const std::complex<double>* in, int istride, std::complex<double>* out, int n, int fi, bool inverse);

    private:
        int _size = 0;
        std::vector<int> _factors;
        std::vector<std::complex<double>> _roots; // e^(-2*pi*i*t/size)
        std::vector<std::complex<double>> _scratch;
    };

    // CPU stand-in for the device engine: weighting, transforms, pointwise products, unweighting and rounding.
    // c > 0: negacyclic right-angle transform, complex length L/2.
    // c < 0: cyclic transform of real data, complex length L.
    class DwtRefEngine
    {
    public:
        void init(const DwtLayout& layout);
        void done();

        // Weighted forward transform of digits d.
        void forward(const int64_t* d, std::vector<std::complex<double>>& res);
        // Inverse transform (destroys f), unweight and round to Z. Returns the maximum round-off.
        double inverse_round(std::vector<std::complex<double>>& f, int64_t* Z);

    private:
        int _L = 0;
        bool _negacyclic = true;
        DwtRefFFT _fft;
        std::vector<std::complex<double>> _in_weight0; // c > 0: a_j*theta^j; c < 0: a_j
        std::vector<std::complex<double>> _in_weight1; // c > 0: i*a_{j+H}*theta^j
        std::vector<std::complex<double>> _out_twist; // c > 0: theta^-j
        std::vector<double> _out_scale; // k/(size*a_j)
    };

    struct DwtRefNum
    {
        std::vector<int64_t> d; // balanced digits, always valid
        std::vector<std::complex<double>> f; // cached transform, valid if fft
        bool fft = false;
    };

    // Device-style error record: maximum round-off, the ops over the threshold (the first
    // MAX_BAD_OPS of them, and their count) and the careful failure flag.
    struct DwtErrorRecord
    {
        static constexpr int MAX_BAD_OPS = DwtLayout::MAX_BAD_OPS;

        double max_err = 0;
        double careful_max_err = 0;
        int bad_op_count = 0;
        int bad_ops[MAX_BAD_OPS] = {};
        bool careful_failed = false;

        void clear() { *this = DwtErrorRecord(); }
    };

    class DwtRefState : public ModelState
    {
        friend class ArithmeticDwtRef;
        friend class DwtRefArithmetic;
        friend class ReliableDwtRefArithmetic;
    protected:
        DwtRefState(ArithmeticDwtRef* arithmetic) : ModelState(arithmetic)
        {
        }

    public:
        // Round-off of a normal op above which it is suspect.
        static constexpr double SUSPECT_ROUNDOFF = DwtLayout::SUSPECT_ROUNDOFF;
        // Round-off that throws ArithmeticException at the next sync point.
        static constexpr double HARD_ROUNDOFF = DwtLayout::HARD_ROUNDOFF;

        virtual ~DwtRefState();

        ArithmeticDwtRef* arithmetic() { return static_cast<ArithmeticDwtRef*>(_arithmetic); }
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
        DwtRefEngine& engine() { return _engine; }
        DwtErrorRecord& error_record() { return _errors; }
        // Throws ArithmeticException if the recorded round-off exceeds HARD_ROUNDOFF.
        void check_errors();

    protected:
        DwtLayout _layout;
        DwtRefEngine _engine;
        DwtErrorRecord _errors;
        double _predicted_roundoff = 0;
        double _fft_count = 0;
        int _careful_count = 0;
        std::stack<std::unique_ptr<DwtRefNum>> _pool;
    };

    class DwtRefArithmetic : public ModelArithmetic
    {
    protected:
        DwtRefArithmetic(DwtRefState* state, CarefulDwtRefArithmetic* careful) : ModelArithmetic(state), _careful(careful) { }
    public:
        DwtRefArithmetic(DwtRefState* state);
        virtual ~DwtRefArithmetic();

        DwtRefState& state() { return *static_cast<DwtRefState*>(_state); }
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
        // Multiplication with constants and carry. careful: 3-product digit split. Returns the round-off.
        double mul_internal(NumModel& a, NumModel& b, NumModel& res, int options, bool careful, int op);
        void apply_constants(int64_t* Z, int options);

        inline DwtRefNum& num(const NumModel& a) { return *(DwtRefNum*)payload(a); }
        inline void set_num(DwtRefNum* a, NumModel& res) { set_payload(a, res); }
        DwtRefNum& prepare(NumModel& res);

    protected:
        CarefulDwtRefArithmetic* _careful = nullptr;
    };

    class CarefulDwtRefArithmetic : public DwtRefArithmetic
    {
    public:
        CarefulDwtRefArithmetic(DwtRefState* state) : DwtRefArithmetic(state, this) { }
        virtual ~CarefulDwtRefArithmetic() { }

        virtual bool is_careful() override { return true; }

        using DwtRefArithmetic::mul;
        virtual void mul(NumModel& a, NumModel& b, NumModel& res, int options) override;
    };

    // Deferred Reliable protocol (design section 6.3): ops are not synchronized one by one,
    // check() reads the error record at every commit. A careful op over the threshold,
    // a normal op over HARD_ROUNDOFF or more than MAX_BAD_OPS suspect ops in one commit window
    // set failure_flag (the length is too small, Task moves to the next one); otherwise
    // every recorded suspect op is replayed carefully after a restart.
    class ReliableDwtRefArithmetic : public DwtRefArithmetic, public Reliable
    {
    public:
        ReliableDwtRefArithmetic(DwtRefState* state) : DwtRefArithmetic(state) { }

        using DwtRefArithmetic::mul;
        virtual void mul(NumModel& a, NumModel& b, NumModel& res, int options) override;

        virtual void reset() override;
        virtual void check() override;
        virtual void restart(int op = 0) override;
    };
#endif
}
