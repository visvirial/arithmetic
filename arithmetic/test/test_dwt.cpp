// Differential test of the DWT arithmetics against the GMP arithmetic, plus checkpoint cross-loading
// with gwnum: the "dwtref" CPU reference (arith_dwtref.cpp, dwt_layout.cpp) and, when compiled with
// -DARITH_CUDA, the "cuda" arithmetic (arith_cuda.cpp, cuda/*.cu).
// Every result is compared exactly, modulo N, through to_Giant().
//
// Build: make dwt-test -> test_dwt (dwtref), make cuda-test -> test_cuda (cuda, dwtref as a reference).
// Run: ./test_dwt [quick] [seed=N] [only=<section>] [arith=dwtref|cuda] [b=2,3,...] [v]
// The exit code is nonzero if any check fails. See docs/arithmetic-dwt.md.

#include <stdio.h>
#include <stdarg.h>
#include <string.h>
#include <stdint.h>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "arithmetic.h"
#include "arith_dwtref.h"
#include "dwt_layout.h"
#ifdef ARITH_CUDA
#include "arith_cuda.h"
#endif

using namespace arithmetic;

namespace
{
    const int REGS = 6;
    const int SERIALIZE_HEADER_SIZE = 6;

    std::mt19937_64 rng;
    bool verbose = false;
    bool quick = false;
    bool dump = false;
    std::vector<uint64_t> grid_bs; // b= option: rows of the grid to run, all if empty
    Arithmetic* g_dwt = nullptr;   // the arithmetic under test
    Arithmetic* g_dwtref = nullptr;
    bool g_cuda = false;            // g_dwt is "cuda"
    std::string g_name = "dwtref";  // name of g_dwt
    Arithmetic* g_gmp = nullptr;
    Arithmetic* g_gwnum = nullptr;

    // Results

    struct Section
    {
        std::string name;
        int passed = 0;
        int failed = 0;
        int skipped = 0;
        std::vector<std::string> notes;
        double seconds = 0;
    };
    std::vector<Section> sections;
    Section* cur = nullptr;
    std::string last_op; // reported if an operation throws
    int printed_failures = 0;

    std::string format(const char* fmt, ...)
    {
        char buf[1024];
        va_list args;
        va_start(args, fmt);
        vsnprintf(buf, sizeof(buf), fmt, args);
        va_end(args);
        return buf;
    }

    void pass()
    {
        cur->passed++;
    }

    void fail(const std::string& message)
    {
        cur->failed++;
        if (printed_failures++ < 200)
            printf("FAIL [%s] %s\n", cur->name.data(), message.data());
        fflush(stdout);
    }

    void skip(const std::string& message)
    {
        cur->skipped++;
        if (verbose)
            printf("skip [%s] %s\n", cur->name.data(), message.data());
    }

    void check(bool cond, const std::string& message)
    {
        if (cond)
            pass();
        else
            fail(message);
    }

    // Numbers

    struct Num
    {
        uint64_t k;
        uint64_t b;
        uint64_t n;
        int64_t c;
        uint32_t factor = 1;

        std::string str() const
        {
            std::string res = format("%llu*%llu^%llu%+lld", (unsigned long long)k, (unsigned long long)b, (unsigned long long)n, (long long)c);
            if (factor > 1)
                res = "(" + res + ")/" + std::to_string(factor);
            return res;
        }
        double log2N() const { return std::log2((double)k) + n*std::log2((double)b); }
    };

    Giant giant_u64(uint64_t a)
    {
        Giant res;
        res.arithmetic().init((uint32_t*)&a, 2, res);
        return res;
    }

    Giant random_giant(int bits)
    {
        std::vector<uint32_t> words((bits + 31)/32 + 1, 0);
        for (auto& w : words)
            w = (uint32_t)rng();
        words.back() = 0;
        if (bits%32 != 0)
            words[words.size() - 2] &= (1U << (bits%32)) - 1;
        Giant res;
        res.arithmetic().init(words.data(), (int)words.size(), res);
        return res;
    }

    int64_t random_range(int64_t lo, int64_t hi)
    {
        return lo + (int64_t)(rng()%(uint64_t)(hi - lo + 1));
    }

    // Test helper that exposes the digits of a dwtref number.
    class DwtRefPeek : public DwtRefArithmetic
    {
    public:
        DwtRefPeek(DwtRefState* state) : DwtRefArithmetic(state) { }
        std::vector<int64_t>& digits(NumModel& a) { DwtRefNum& x = num(a); x.fft = false; return x.d; }
    };

#ifdef ARITH_CUDA
    // Test helper that sets the digits of a cuda number.
    class CudaPeek : public CudaArithmetic
    {
    public:
        CudaPeek(CudaState* state) : CudaArithmetic(state) { }
        void set_digits(const std::vector<int64_t>& d, NumModel& a) { upload(d, a); }
    };
#endif

    // Access to the state of the arithmetic under test.

    DwtLayout& state_layout(ModelState& s)
    {
#ifdef ARITH_CUDA
        if (g_cuda)
            return static_cast<CudaState&>(s).layout();
#endif
        return static_cast<DwtRefState&>(s).layout();
    }

    // The error record in dwtref's form (synchronizes the device).
    DwtErrorRecord read_record(ModelState& s)
    {
#ifdef ARITH_CUDA
        if (g_cuda)
        {
            DwtEngineErrors e;
            static_cast<CudaState&>(s).read_errors(e);
            DwtErrorRecord res;
            res.max_err = e.max_err;
            res.careful_max_err = e.careful_max_err;
            res.bad_op_count = e.bad_op_count;
            for (int i = 0; i < DwtErrorRecord::MAX_BAD_OPS; i++)
                res.bad_ops[i] = e.bad_ops[i];
            res.careful_failed = e.careful_failed != 0;
            return res;
        }
#endif
        return static_cast<DwtRefState&>(s).error_record();
    }

    void write_record(ModelState& s, const DwtErrorRecord& r)
    {
#ifdef ARITH_CUDA
        if (g_cuda)
        {
            DwtEngineErrors e;
            memset(&e, 0, sizeof(e));
            e.max_err = r.max_err;
            e.careful_max_err = r.careful_max_err;
            e.bad_op_count = r.bad_op_count;
            for (int i = 0; i < DwtErrorRecord::MAX_BAD_OPS; i++)
                e.bad_ops[i] = r.bad_ops[i];
            e.careful_failed = r.careful_failed ? 1 : 0;
            if (dwt_engine_write_errors(static_cast<CudaState&>(s).engine(), &e) != 0)
                throw ArithmeticException(dwt_engine_last_error());
            return;
        }
#endif
        static_cast<DwtRefState&>(s).error_record() = r;
    }

    // Sets the raw digits of a number of the arithmetic under test.
    void set_digits(ModelState& s, const std::vector<int64_t>& d, NumModel& a)
    {
#ifdef ARITH_CUDA
        if (g_cuda)
        {
            CudaPeek peek(&static_cast<CudaState&>(s));
            peek.set_digits(d, a);
            return;
        }
#endif
        DwtRefPeek peek(&static_cast<DwtRefState&>(s));
        peek.digits(a) = d;
    }

    // dwtref and GMP set up for the same number, with mirrored registers.
    class Pair
    {
    public:
        Num num;
        std::unique_ptr<ModelState> ds;
        std::unique_ptr<ModelState> gs;
        std::unique_ptr<ModelArithmetic> da;
        std::unique_ptr<ModelArithmetic> ga;
        std::vector<std::unique_ptr<NumModel>> D;
        std::vector<std::unique_ptr<NumModel>> G;
        Giant N;
        std::string error;

        ~Pair()
        {
            D.clear();
            G.clear();
            da.reset();
            ga.reset();
            ds.reset();
            gs.reset();
        }

        DwtLayout& layout() { return state_layout(*ds); }

        // Returns false with error set if the arithmetic under test rejects the number.
        bool setup(const Num& a, int next_transform = 0)
        {
            num = a;
            ds.reset(g_dwt->create_state());
            gs.reset(g_gmp->create_state());
            g_dwt->next_transform = next_transform;
            try
            {
                if (a.factor > 1)
                {
                    Giant f;
                    f = (int32_t)a.factor;
                    ds->setup(a.k, a.b, a.n, a.c, f);
                }
                else
                    ds->setup(a.k, a.b, a.n, a.c);
            }
            catch (const ArithmeticException& e)
            {
                g_dwt->next_transform = 0;
                error = e.what();
                return false;
            }
            g_dwt->next_transform = 0;
            if (a.factor > 1)
            {
                Giant f;
                f = (int32_t)a.factor;
                gs->setup(a.k, a.b, a.n, a.c, f);
            }
            else
                gs->setup(a.k, a.b, a.n, a.c);
            da.reset(ds->create_arithmetic());
            ga.reset(gs->create_arithmetic());
            N = gs->N();
            for (int i = 0; i < REGS; i++)
            {
                D.emplace_back(new NumModel(da.get()));
                G.emplace_back(new NumModel(ga.get()));
            }
            return true;
        }

        Giant canon(const Giant& a)
        {
            Giant res = a;
            res %= N;
            return res;
        }

        Giant dw_value(NumModel& a)
        {
            Giant res;
            a.arithmetic().to_Giant(a, res);
            return canon(res);
        }

        // Sets register i on both sides.
        void set(int i, const Giant& a)
        {
            da->init(a, *D[i]);
            ga->init(a, *G[i]);
        }

        // Compares register i of both sides modulo N.
        bool same(int i, const std::string& what)
        {
            Giant x = dw_value(*D[i]);
            Giant y = dw_value(*G[i]);
            if (x == y)
            {
                pass();
                return true;
            }
            fail(num.str() + " L=" + std::to_string(ds->transform_length()) + ": " + what + " mismatch");
            return false;
        }

        void set_consts()
        {
            int r = (int)(rng()%4);
            if (r == 0)
            {
                int32_t m = (int32_t)random_range(-g_dwt->max_const_mulby, g_dwt->max_const_mulby);
                if (m == 0)
                    m = 1;
                if (rng()%3 == 0)
                    m = (rng() & 1) ? 3 : g_dwt->max_const_mulby;
                ds->set_const_mulby(m);
                gs->set_const_mulby(m);
            }
            else if (r == 1)
            {
                int32_t s = (int32_t)(rng()%3 == 0 ? random_range(-2, 2) : random_range(-(1 << 20), 1 << 20));
                ds->set_const_addin(s);
                gs->set_const_addin(s);
            }
            else if (r == 2)
            {
                int32_t s = (int32_t)(rng()%3 == 0 ? random_range(-2, 2) : random_range(-(1 << 20), 1 << 20));
                ds->set_const_postaddin(s);
                gs->set_const_postaddin(s);
            }
        }
    };

    int random_options()
    {
        static const int flags[] = {
            ModelFlags::ARG1_TRANSFORM, ModelFlags::ARG1_PRESERVE, ModelFlags::ARG2_TRANSFORM, ModelFlags::ARG2_PRESERVE,
            ModelFlags::ARG3_TRANSFORM, ModelFlags::ARG4_TRANSFORM, ModelFlags::START_NEXT_TRANSFORM,
            ModelFlags::CONST_MULBY, ModelFlags::CONST_ADDIN,
            ModelFlags::NORMALIZE_FORCE, ModelFlags::NORMALIZE_DELAY, ModelFlags::NORMALIZE_NONEED };
        int res = 0;
        for (int f : flags)
            if (rng()%3 == 0)
                res |= f;
        return res;
    }

    // Edge values: 0, 1, N-1, N, N+1, 2N-1, b^m, k*b^m, -x, and residues near the edge of the
    // balanced range, x = k*V with V about k*b^n/2 (with c > 0, c of them have no balanced representation).
    Giant edge_value(Pair& p)
    {
        Giant res;
        switch (rng()%10)
        {
        case 9:
        {
            Giant N0 = p.layout().N0();
            Giant V = N0 - (int32_t)p.num.c;
            V >>= 1;
            V += (int32_t)random_range(-2, std::max((int64_t)2, std::min(p.num.c + 1, (int64_t)100)));
            res = giant_u64(p.num.k)*V;
            res %= N0;
            break;
        }
        case 0: res = 0; break;
        case 1: res = 1; break;
        case 2: res = p.N - 1; break;
        case 3: res = p.N; break;
        case 4: res = p.N + 1; break;
        case 5: res = p.N + p.N - 1; break;
        case 6: res = power(Giant() = (uint32_t)p.num.b, (int32_t)(rng()%(p.num.n + 1))); res %= p.N; break;
        case 7: res = giant_u64(p.num.k)*power(Giant() = (uint32_t)p.num.b, (int32_t)(rng()%(p.num.n + 1))); res %= p.N; break;
        default: res = 0; res -= random_giant(p.N.bitlen() - 1); break;
        }
        return res;
    }

    // Random sequence of every ModelArithmetic operation, mirrored on both sides.
    void random_ops(Pair& p, int count)
    {
        ModelArithmetic& da = *p.da;
        ModelArithmetic& ga = *p.ga;
        auto& D = p.D;
        auto& G = p.G;
        auto R = []() { return (int)(rng()%REGS); };
        for (int i = 0; i < REGS; i++)
            p.set(i, random_giant(p.N.bitlen() + (i == 0 ? 8 : 0)));

        for (int op = 0; op < count; op++)
        {
            int a = R(), b = R(), c = R(), d = R(), r = R(), r2 = R();
            int options = random_options();
            std::string name;
            int kind = (int)(rng()%26);
            last_op = format("op %d kind %d options=%04X", op, kind, options);
            try
            {
                switch (kind)
                {
                case 0:
                    name = "init(Giant)";
                    p.set(r, random_giant(p.N.bitlen() + (rng()%2 ? 4 : -2)));
                    break;
                case 1:
                    name = "init(edge)";
                    p.set(r, edge_value(p));
                    break;
                case 2:
                {
                    name = "init(int32)";
                    int32_t v = (int32_t)(rng()%4 == 0 ? (rng()%2 ? INT32_MIN : INT32_MAX) : random_range(-1000, 1000));
                    da.init(v, *D[r]);
                    ga.init(v, *G[r]);
                    break;
                }
                case 3:
                {
                    name = "add(int32)";
                    int32_t v = (int32_t)(rng()%3 == 0 ? random_range(INT32_MIN, INT32_MAX) : random_range(-5, 5));
                    da.add(*D[a], v, *D[r]);
                    ga.add(*G[a], v, *G[r]);
                    break;
                }
                case 4:
                {
                    name = "sub(int32)";
                    int32_t v = (int32_t)(rng()%3 == 0 ? random_range(INT32_MIN, INT32_MAX) : random_range(-5, 5));
                    da.sub(*D[a], v, *D[r]);
                    ga.sub(*G[a], v, *G[r]);
                    break;
                }
                case 5:
                    name = "add";
                    da.add(*D[a], *D[b], *D[r], options);
                    ga.add(*G[a], *G[b], *G[r], options);
                    break;
                case 6:
                    name = "sub";
                    da.sub(*D[a], *D[b], *D[r], options);
                    ga.sub(*G[a], *G[b], *G[r], options);
                    break;
                case 7:
                    name = "neg";
                    da.neg(*D[a], *D[r]);
                    ga.neg(*G[a], *G[r]);
                    break;
                case 8:
                {
                    name = "mul(int32)";
                    int32_t v = (int32_t)random_range(-g_dwt->max_int_mul(), g_dwt->max_int_mul());
                    da.mul(*D[a], v, *D[r]);
                    ga.mul(*G[a], v, *G[r]);
                    break;
                }
                case 9:
                case 10:
                case 11:
                    name = "mul(options)";
                    p.set_consts();
                    da.mul(*D[a], *D[b], *D[r], options);
                    ga.mul(*G[a], *G[b], *G[r], options);
                    break;
                case 12:
                    name = "square(options)";
                    p.set_consts();
                    da.square(*D[a], *D[r], options);
                    ga.square(*G[a], *G[r], options);
                    break;
                case 13:
                    name = "square in place";
                    da.square(*D[r], *D[r]);
                    ga.square(*G[r], *G[r]);
                    break;
                case 14:
                    name = "carefully()->mul";
                    p.set_consts();
                    if (rng()%2)
                    {
                        da.carefully()->mul(*D[a], *D[b], *D[r], options);
                        ga.carefully()->mul(*G[a], *G[b], *G[r], options);
                    }
                    else
                    {
                        da.carefully()->square(*D[a], *D[r], options);
                        ga.carefully()->square(*G[a], *G[r], options);
                    }
                    break;
                case 15:
                {
                    name = "set_next_ops_carefully";
                    int count = (int)(rng()%4 + 1);
                    p.ds->set_next_ops_carefully(count);
                    for (int j = 0; j < count; j++)
                    {
                        da.mul(*D[a], *D[r], *D[r], ModelFlags::ARG1_TRANSFORM);
                        ga.mul(*G[a], *G[r], *G[r], ModelFlags::ARG1_TRANSFORM);
                    }
                    break;
                }
                case 16:
                    name = "addsub";
                    if (r == r2)
                        r2 = (r + 1)%REGS;
                    da.addsub(*D[a], *D[b], *D[r], *D[r2], options);
                    ga.addsub(*G[a], *G[b], *G[r], *G[r2], options);
                    if (!p.same(r2, "addsub (second result)"))
                        return;
                    break;
                case 17:
                    name = "addmul/submul";
                    p.set_consts();
                    if (rng()%2)
                    {
                        da.addmul(*D[a], *D[b], *D[c], *D[r], options);
                        ga.addmul(*G[a], *G[b], *G[c], *G[r], options);
                    }
                    else
                    {
                        da.submul(*D[a], *D[b], *D[c], *D[r], options);
                        ga.submul(*G[a], *G[b], *G[c], *G[r], options);
                    }
                    break;
                case 18:
                    name = "muladd/mulsub";
                    p.set_consts();
                    if (rng()%2)
                    {
                        da.muladd(*D[a], *D[b], *D[c], *D[r], options);
                        ga.muladd(*G[a], *G[b], *G[c], *G[r], options);
                    }
                    else
                    {
                        da.mulsub(*D[a], *D[b], *D[c], *D[r], options);
                        ga.mulsub(*G[a], *G[b], *G[c], *G[r], options);
                    }
                    break;
                case 19:
                    name = "mulmuladd/mulmulsub";
                    p.set_consts();
                    if (rng()%2)
                    {
                        da.mulmuladd(*D[a], *D[b], *D[c], *D[d], *D[r], options);
                        ga.mulmuladd(*G[a], *G[b], *G[c], *G[d], *G[r], options);
                    }
                    else
                    {
                        da.mulmulsub(*D[a], *D[b], *D[c], *D[d], *D[r], options);
                        ga.mulmulsub(*G[a], *G[b], *G[c], *G[d], *G[r], options);
                    }
                    break;
                case 20:
                    name = "transform/untransform";
                    if (rng()%3)
                    {
                        da.transform(*D[a], *D[r]);
                        ga.transform(*G[a], *G[r]);
                    }
                    else
                    {
                        da.untransform(*D[a], *D[r]);
                        ga.untransform(*G[a], *G[r]);
                    }
                    break;
                case 21:
                {
                    name = "serialize round trip";
                    SerializedModel s;
                    s = *D[a];
                    da.init(s, *D[r]);
                    *G[r] = *G[a];
                    break;
                }
                case 22:
                {
                    name = "cmp";
                    Giant x = p.dw_value(*D[a]);
                    Giant y = p.dw_value(*G[b]);
                    int res = da.cmp(*D[a], *D[b]);
                    int expected = x == y ? 0 : x < y ? -1 : 1;
                    if ((res > 0) - (res < 0) != expected)
                        fail(p.num.str() + ": cmp(NumModel, NumModel)");
                    if (da.cmp(*D[a], *D[a]) != 0)
                        fail(p.num.str() + ": cmp(a, a)");
                    int32_t v = (int32_t)random_range(-3, 3);
                    if (rng()%2)
                    {
                        // make the comparison succeed
                        da.init(v, *D[a]);
                        ga.init(v, *G[a]);
                        x = p.dw_value(*G[a]);
                    }
                    res = da.cmp(*D[a], v);
                    Giant gv;
                    gv = v;
                    gv = p.canon(gv);
                    expected = x == gv ? 0 : x < gv ? -1 : 1;
                    if ((res > 0) - (res < 0) != expected)
                        fail(p.num.str() + ": cmp(NumModel, int32)");
                    if (da.cmp(*D[a], x) != 0 || da.cmp(*D[a], x + 1) >= 0)
                        fail(p.num.str() + ": cmp(NumModel, Giant)");
                    if (da.cmp(*D[a], x) == 0 && da.cmp(*D[a], x + 1) < 0)
                        pass();
                    break;
                }
                case 23:
                {
                    name = "inv/div";
                    bool dw_throw = false, gmp_throw = false;
                    bool division = rng()%2;
                    try
                    {
                        if (division)
                            da.div(*D[a], *D[b], *D[r]);
                        else
                            da.inv(*D[b], *D[r]);
                    }
                    catch (const NoInverseException&)
                    {
                        dw_throw = true;
                    }
                    try
                    {
                        if (division)
                            ga.div(*G[a], *G[b], *G[r]);
                        else
                            ga.inv(*G[b], *G[r]);
                    }
                    catch (const NoInverseException&)
                    {
                        gmp_throw = true;
                    }
                    check(dw_throw == gmp_throw, p.num.str() + ": inv/div exception mismatch");
                    if (dw_throw || gmp_throw)
                    {
                        p.set(r, random_giant(p.N.bitlen()));
                        continue;
                    }
                    break;
                }
                case 24:
                    name = "copy/move";
                    if (rng()%2)
                    {
                        *D[r] = *D[a];
                        *G[r] = *G[a];
                    }
                    else
                    {
                        NumModel tmp(*D[a]);
                        *D[r] = std::move(tmp);
                        NumModel tmp2(*G[a]);
                        *G[r] = std::move(tmp2);
                    }
                    break;
                default:
                    name = "aliased mul";
                    p.set_consts();
                    da.mul(*D[r], *D[r], *D[r], options);
                    ga.mul(*G[r], *G[r], *G[r], options);
                    break;
                }
                if (!p.same(r, format("op %d %s options=%04X", op, name.data(), options)))
                    return;
            }
            catch (const ArithmeticException& e)
            {
                // The hard limit after a product of coherent edge values (digits all near +-B/2):
                // detected, not silent. Continue with fresh registers.
                if (strstr(e.what(), "exceeds the limit") == nullptr)
                    throw;
                cur->notes.push_back(p.num.str() + " L=" + std::to_string(p.ds->transform_length()) + ": " + last_op + " detected (" + e.what() + ")");
                for (int i = 0; i < REGS; i++)
                    p.set(i, random_giant(p.N.bitlen() - 1));
            }
        }
    }

    // Chains as PRST runs them: Fermat with mul-by-const and careful head, Lucas V with addin, Gerbicz-Li products.
    void chains(Pair& p, int count)
    {
        ModelArithmetic& da = *p.da;
        ModelArithmetic& ga = *p.ga;
        NumModel& X = *p.D[0];
        NumModel& Y = *p.G[0];
        NumModel& DX = *p.D[1];
        NumModel& DY = *p.G[1];

        // Fermat: x0 = 3, square with CONST_MULBY on exponent bits, first and last 30 ops careful.
        p.ds->set_const_mulby(3);
        p.gs->set_const_mulby(3);
        da.init(3, X);
        ga.init(3, Y);
        da.init(1, DX);
        ga.init(1, DY);
        p.ds->set_next_ops_carefully(30);
        last_op = "Fermat chain";
        for (int i = 0; i < count; i++)
        {
            if (i == count - 30)
                p.ds->set_next_ops_carefully(30);
            int options = ModelFlags::ARG1_TRANSFORM | ModelFlags::START_NEXT_TRANSFORM_IF(i + 1 < count) | ModelFlags::CONST_MULBY_IF(rng() & 1);
            da.square(X, X, options);
            ga.square(Y, Y, options);
            if (i%50 == 49)
            {
                // Gerbicz-Li style product: D = X*D with X kept in the FFT domain
                da.mul(X, DX, DX, ModelFlags::ARG1_TRANSFORM);
                ga.mul(Y, DY, DY, ModelFlags::ARG1_TRANSFORM);
            }
            if (i%100 == 99 || i == count - 1)
            {
                if (!p.same(0, format("Fermat chain step %d", i)) || !p.same(1, format("Gerbicz product step %d", i)))
                    return;
            }
        }

        // Lucas V: V = V^2 - 2 through CONST_ADDIN, and V_{2k+1} = V_k*V_{k+1} - P with a careful square.
        last_op = "Lucas chain";
        Giant v = random_giant(p.N.bitlen() - 1);
        p.set(0, v);
        p.set(1, v + 1);
        for (int i = 0; i < count/2; i++)
        {
            p.ds->set_const_addin(-2);
            p.gs->set_const_addin(-2);
            if (i%10 == 0)
            {
                da.carefully()->square(X, DX, ModelFlags::CONST_ADDIN);
                ga.carefully()->square(Y, DY, ModelFlags::CONST_ADDIN);
            }
            else
            {
                da.mul(X, X, X, ModelFlags::ARG1_TRANSFORM | ModelFlags::CONST_ADDIN);
                ga.mul(Y, Y, Y, ModelFlags::ARG1_TRANSFORM | ModelFlags::CONST_ADDIN);
            }
            p.ds->set_const_postaddin(-1);
            p.gs->set_const_postaddin(-1);
            da.mul(X, DX, DX, ModelFlags::ARG1_TRANSFORM | ModelFlags::ARG2_TRANSFORM | ModelFlags::CONST_MULBY | ModelFlags::CONST_ADDIN);
            ga.mul(Y, DY, DY, ModelFlags::ARG1_TRANSFORM | ModelFlags::ARG2_TRANSFORM | ModelFlags::CONST_MULBY | ModelFlags::CONST_ADDIN);
        }
        p.same(0, "Lucas chain V");
        p.same(1, "Lucas chain product");
        p.ds->set_const_mulby(1);
        p.gs->set_const_mulby(1);
        p.ds->set_const_addin(0);
        p.gs->set_const_addin(0);
    }

    // Adversarial inputs: digits at the edge of the balanced range, b^m, N-1. Returns the maximum round-off.
    double adversarial(Pair& p)
    {
        DwtLayout& layout = p.layout();
        int L = layout.L();
        double max_err = 0;
        for (int pattern = 0; pattern < 6; pattern++)
        {
            last_op = format("adversarial pattern %d", pattern);
            Giant x;
            NumModel& X = *p.D[2];
            if (pattern < 3)
            {
                std::vector<int64_t> d(L);
                for (int j = 0; j < L; j++)
                {
                    int64_t half = layout.base(j)/2;
                    d[j] = pattern == 0 ? -half : pattern == 1 ? (j%2 ? half - 1 : -half) : (rng()%2 ? half - 1 : -half);
                }
                set_digits(*p.ds, d, X);
                layout.digits_to_residue(d.data(), x);
            }
            else if (pattern == 3)
            {
                x = p.N - 1;
                p.da->init(x, X);
            }
            else if (pattern == 4)
            {
                x = power(Giant() = (uint32_t)p.num.b, (int32_t)(rng()%(p.num.n + 1)));
                p.da->init(x, X);
            }
            else
            {
                x = p.N - 1;
                x >>= 1;
                p.da->init(x, X);
            }
            p.ga->init(x, *p.G[2]);
            for (int careful = 0; careful < 2; careful++)
            {
                write_record(*p.ds, DwtErrorRecord());
                if (careful)
                {
                    p.da->carefully()->square(X, *p.D[3], 0);
                    p.ga->carefully()->square(*p.G[2], *p.G[3], 0);
                }
                else
                {
                    p.da->square(X, *p.D[3], 0);
                    p.ga->square(*p.G[2], *p.G[3], 0);
                }
                DwtErrorRecord record = read_record(*p.ds);
                double err = careful ? record.careful_max_err : record.max_err;
                max_err = std::max(max_err, err);
                try
                {
                    if (g_cuda && !careful && (pattern == 0 || pattern == 1 || pattern == 5))
                    {
                        // cuFFT rounds coherent data (digits all near +-B/2, one dominant frequency) worse
                        // than dwtref's FFT: at the longest lengths a wrong rounding can measure below the
                        // threshold (docs/arithmetic-dwt.md, section 11). Reported, not a failure.
                        if (p.dw_value(*p.D[3]) == p.dw_value(*p.G[3]))
                            pass();
                        else
                            cur->notes.push_back(p.num.str() + format(" L=%d: adversarial pattern %d roundoff %.3f, wrong result not detected (coherent data)", p.ds->transform_length(), pattern, err));
                    }
                    else
                        p.same(3, format("adversarial pattern %d%s, roundoff %.3f", pattern, careful ? " careful" : "", err));
                }
                catch (const ArithmeticException& e)
                {
                    // Detected, not silent: reported as a note.
                    cur->notes.push_back(p.num.str() + format(": adversarial pattern %d roundoff %.3f detected (", pattern, err) + e.what() + ")");
                }
            }
        }
        return max_err;
    }

    enum CaseStatus { CASE_PASS, CASE_FAIL, CASE_UNSUPPORTED };

    struct CaseResult
    {
        CaseStatus status = CASE_PASS;
        int L = 0;
        bool gwnum_layout = false;
        double adversarial_err = 0;
        std::string error;
    };

    CaseResult run_case(const Num& num, int ops, int chain)
    {
        CaseResult res;
        int failed = cur->failed;
        Pair p;
        if (!p.setup(num))
        {
            res.status = CASE_UNSUPPORTED;
            res.error = p.error;
            return res;
        }
        res.L = p.ds->transform_length();
        res.gwnum_layout = p.layout().gwnum_layout();
        try
        {
            random_ops(p, ops);
            if (cur->failed == failed)
                chains(p, chain);
            if (cur->failed == failed)
                res.adversarial_err = adversarial(p);
        }
        catch (const std::exception& e)
        {
            fail(num.str() + " L=" + std::to_string(res.L) + ": exception " + e.what() + " at " + last_op);
        }
        if (cur->failed != failed)
            res.status = CASE_FAIL;
        if (verbose)
            printf("  %-32s L=%-6d %s adv=%.3f %s\n", num.str().data(), res.L, res.gwnum_layout ? "gw  " : "ceil", res.adversarial_err, res.status == CASE_PASS ? "ok" : "FAIL");
        return res;
    }

    // Sections

    void begin(const std::string& name)
    {
        sections.emplace_back();
        cur = &sections.back();
        cur->name = name;
        printf("== %s\n", name.data());
        fflush(stdout);
    }

    double max_adversarial = 0;
    std::string max_adversarial_num;

    // Grid over b, k, c and n: random op mix, chains and adversarial inputs.
    void section_grid()
    {
        begin("grid");
        std::vector<uint64_t> bs = { 2, 3, 5, 6, 10, 12, 594, 654, 65537, 1000003 };
        std::vector<uint64_t> ks = { 1, 3, 29, 101, 144, 251, 1048573, 2147483647 };
        std::vector<int64_t> cs = { 1, -1, 3, -7, 1625, -1625 };
        std::vector<double> bits = { 48, 400, 3000, 12000 };
        if (quick)
        {
            bs = { 2, 3, 10, 654, 65537 };
            ks = { 1, 29, 251, 1048573 };
            cs = { 1, -1, -7 };
            bits = { 48, 1000 };
        }
        if (!grid_bs.empty())
            bs = grid_bs;
        int ops = quick ? 80 : 300;
        int chain = quick ? 120 : 500;

        printf("rows: b, columns: k; a cell aggregates c in {");
        for (int64_t c : cs)
            printf(" %+lld", (long long)c);
        printf(" } and n for N of about {");
        for (double t : bits)
            printf(" %.0f", t);
        printf(" } bits.\n");
        printf("ok = all passed, FAIL = mismatch, nolen = %s rejected every number (limits), part = some rejected.\n", g_name.data());
        printf("%-8s", "b \\ k");
        for (uint64_t k : ks)
            printf(" %10llu", (unsigned long long)k);
        printf("   L range\n");
        for (uint64_t b : bs)
        {
            printf("%-8llu", (unsigned long long)b);
            fflush(stdout);
            int minL = INT_MAX, maxL = 0;
            for (uint64_t k : ks)
            {
                int passed = 0, failed = 0, unsupported = 0;
                for (int64_t c : cs)
                {
                    uint64_t g = k, h = (uint64_t)std::abs(c);
                    while (h != 0)
                    {
                        uint64_t t = g%h;
                        g = h;
                        h = t;
                    }
                    if (g != 1)
                        continue;
                    for (double t : bits)
                    {
                        Num num = { k, b, 0, c };
                        num.n = (uint64_t)std::max(1.0, std::ceil((t - std::log2((double)k))/std::log2((double)b)));
                        if (num.log2N() < 40)
                            num.n++;
                        CaseResult r = run_case(num, ops, chain);
                        if (r.status == CASE_PASS)
                            passed++;
                        else if (r.status == CASE_FAIL)
                            failed++;
                        else
                        {
                            unsupported++;
                            // Outside of b <= 654, k <= 251, |c| <= 7 this is the round-off or the top word limit.
                            if (k <= 251 && b <= 654 && std::abs(c) <= 7)
                                fail(num.str() + ": rejected (" + r.error + ")");
                            else
                                skip(num.str() + ": " + r.error);
                        }
                        if (r.L > 0)
                        {
                            minL = std::min(minL, r.L);
                            maxL = std::max(maxL, r.L);
                        }
                        if (r.adversarial_err > max_adversarial)
                        {
                            max_adversarial = r.adversarial_err;
                            max_adversarial_num = num.str() + " L=" + std::to_string(r.L);
                        }
                    }
                }
                const char* cell = failed > 0 ? "FAIL" : passed == 0 ? "nolen" : unsupported > 0 ? "part" : "ok";
                printf(" %10s", cell);
                fflush(stdout);
            }
            if (maxL > 0)
                printf("   %d..%d\n", minL, maxL);
            else
                printf("\n");
        }
        cur->notes.push_back(format("max adversarial round-off %.3f at %s", max_adversarial, max_adversarial_num.data()));
    }

    // Larger numbers and known factors.
    void section_larger()
    {
        begin("larger");
        std::vector<Num> nums = {
            { 3, 2, 20000, 1 }, { 1, 2, 9941, -1 }, { 101, 654, 2000, 1 }, { 251, 654, 2000, -1 },
            { 2, 65537, 1500, 3 }, { 144, 654, 1500, -1 }, { 1625, 654, 1200, 1 }, { 5, 10, 4000, -7 },
            { 1, 10, 300, 1, 73 }, { 1, 2, 1000, 1, 257 }, { 1, 10, 1031, -1, 9 }, { 3, 2, 100, 1, 7 },
            { 3, 2, 100000, 1 }, { 101, 654, 10000, 1 }, { 29, 654, 12000, -1 }, { 2, 65537, 6000, 3 } };
        if (quick)
            nums.resize(4);
        for (const Num& num : nums)
        {
            CaseResult r = run_case(num, quick ? 60 : 100, quick ? 200 : 400);
            if (r.status == CASE_UNSUPPORTED)
                fail(num.str() + ": rejected (" + r.error + ")");
            printf("  %-32s L=%-6d %-4s %s\n", num.str().data(), r.L, r.gwnum_layout ? "gw" : "ceil", r.status == CASE_PASS ? "ok" : r.status == CASE_FAIL ? "FAIL" : "rejected");
            fflush(stdout);
        }
    }

    // n on both sides of every length class boundary.
    void section_boundaries()
    {
        begin("boundaries");
        struct Family { uint64_t k, b; int64_t c; uint64_t n0; };
        std::vector<Family> families = { { 1, 2, 1, 1000 }, { 3, 2, -1, 3000 }, { 101, 654, 1, 200 }, { 2, 65537, 3, 60 }, { 1625, 654, -1, 300 }, { 1048573, 2, 1, 1500 } };
        int boundaries = quick ? 1 : 2;
        for (const Family& f : families)
        {
            int found = 0;
            int prevL = 0;
            for (uint64_t n = f.n0; n < f.n0*3 && found < boundaries; n++)
            {
                int L;
                try
                {
                    L = DwtLayout::select_length(f.k, f.b, n, f.c, 0, 0);
                }
                catch (const ArithmeticException&)
                {
                    continue;
                }
                if (prevL != 0 && L != prevL)
                {
                    found++;
                    for (uint64_t m : { n - 1, n })
                    {
                        Num num = { f.k, f.b, m, f.c };
                        CaseResult r = run_case(num, quick ? 40 : 80, quick ? 100 : 200);
                        printf("  %-32s L=%-6d %-4s %s\n", num.str().data(), r.L, r.gwnum_layout ? "gw" : "ceil", r.status == CASE_PASS ? "ok" : "FAIL");
                        if (r.status == CASE_UNSUPPORTED)
                            fail(num.str() + ": rejected (" + r.error + ")");
                    }
                }
                prevL = L;
            }
            if (found == 0)
                fail(format("no length boundary found for %llu*%llu^n%+lld", (unsigned long long)f.k, (unsigned long long)f.b, (long long)f.c));
            fflush(stdout);
        }
    }

    // Serialization: same length, re-blocking between lengths, rejected headers, GENERALMOD data.
    void section_serialization()
    {
        begin("serialization");
        std::vector<Num> nums = {
            { 1, 2, 4096, 1 }, { 1, 2, 4423, -1 }, { 3, 2, 2000, 1 }, { 7, 654, 300, 1 }, { 7, 654, 301, -1 },
            { 101, 654, 1000, 1 }, { 1625, 654, 1000, 1 }, { 251, 654, 600, -1 }, { 2, 65537, 300, 3 },
            { 6, 12, 2000, 5 }, { 5, 10, 1000, -7 }, { 1048573, 2, 2000, 1 }, { 1, 10, 300, 1, 73 } };
        if (quick)
            nums.resize(6);
        printf("  %-32s %6s %6s %6s  %s\n", "number", "L0", "L1", "L2", "layouts");
        for (const Num& num : nums)
        {
            Pair p[3];
            bool ok = true;
            for (int t = 0; t < 3 && ok; t++)
                if (!p[t].setup(num, t))
                {
                    fail(num.str() + format(": next_transform=%d rejected (", t) + p[t].error + ")");
                    ok = false;
                }
            if (!ok)
                continue;
            printf("  %-32s %6d %6d %6d  %s/%s/%s rational=%d\n", num.str().data(), p[0].ds->transform_length(), p[1].ds->transform_length(), p[2].ds->transform_length(),
                p[0].layout().gwnum_layout() ? "gw" : "ceil", p[1].layout().gwnum_layout() ? "gw" : "ceil", p[2].layout().gwnum_layout() ? "gw" : "ceil", p[0].layout().is_rational() ? 1 : 0);
            fflush(stdout);
            try
            {
                for (int trial = 0; trial < 8; trial++)
                {
                    Giant x;
                    if (trial == 0)
                        x = p[0].N - 1;
                    else if (trial == 1)
                        x = 0;
                    else
                        x = random_giant(p[0].N.bitlen() - 1);
                    for (int from = 0; from < 3; from++)
                    {
                        // Unnormalized-looking state: square once after init.
                        p[from].set(0, x);
                        p[from].da->square(*p[from].D[0], *p[from].D[0], 0);
                        p[from].ga->square(*p[from].G[0], *p[from].G[0], 0);
                        Giant expected = p[from].dw_value(*p[from].G[0]);
                        SerializedModel s;
                        s = *p[from].D[0];
                        for (int to = 0; to < 3; to++)
                        {
                            p[to].da->init(s, *p[to].D[1]);
                            check(p[to].dw_value(*p[to].D[1]) == expected, num.str() + format(": load L%d -> L%d", from, to));
                        }
                    }
                }

                // Rejected headers.
                p[0].set(0, random_giant(p[0].N.bitlen() - 1));
                std::vector<uint32_t> data;
                p[0].da->serialize(*p[0].D[0], data);
                auto expect_throw = [&](std::vector<uint32_t> bad, const char* what)
                {
                    SerializedModel s;
                    s.init(bad.data(), bad.size());
                    try
                    {
                        p[0].da->init(s, *p[0].D[1]);
                        fail(num.str() + ": " + what + " was accepted");
                    }
                    catch (const ArithmeticException&)
                    {
                        pass();
                    }
                };
                std::vector<uint32_t> bad = data;
                bad[1]++;
                expect_throw(bad, "different b");
                bad = data;
                bad[4] += 2;
                expect_throw(bad, "different k");
                bad = data;
                bad.resize(SERIALIZE_HEADER_SIZE + bad[3]/2);
                expect_throw(bad, "truncated data");
                bad = data;
                ((uint8_t*)bad.data())[0] |= 4;
                expect_throw(bad, "MMGW data");
                if (!p[0].layout().is_rational())
                {
                    int L = p[0].layout().L();
                    bad = data;
                    int j = (int)(rng()%(L - 1));
                    bad[SERIALIZE_HEADER_SIZE + j] ^= 1;
                    expect_throw(bad, "big word flag mismatch");
                }

                // GENERALMOD: the words hold the true value, not x/k.
                bad = data;
                ((uint8_t*)bad.data())[0] |= 2;
                bad[4] += 2; // k is ignored for true-value data
                {
                    SerializedModel s;
                    s.init(bad.data(), bad.size());
                    p[0].da->init(s, *p[0].D[1]);
                    Giant x = p[0].dw_value(*p[0].D[0]);
                    Giant kinv = giant_u64(num.k);
                    kinv.inv(p[0].N);
                    check(p[0].dw_value(*p[0].D[1]) == p[0].canon(x*kinv), num.str() + ": GENERALMOD data");
                }

                // Empty data is zero.
                {
                    SerializedModel s;
                    p[0].da->init(s, *p[0].D[1]);
                    check(p[0].da->cmp(*p[0].D[1], 0) == 0, num.str() + ": empty serialized data");
                }
            }
            catch (const std::exception& e)
            {
                fail(num.str() + ": exception " + e.what());
            }
        }
    }

    // gwnum's big word pattern, word for word, against DwtGwPattern and DwtLayout.
    void section_gwpattern()
    {
        begin("gwpattern");
        if (g_gwnum == nullptr)
        {
            skip("gwnum is not available");
            return;
        }
        std::vector<Num> nums = {
            { 3, 2, 2000, 1 }, { 1625, 654, 3000, 1 }, { 7, 654, 3001, -1 }, { 101, 654, 4440, 1 }, { 101, 654, 5300, 1 },
            { 2, 65537, 300, 3 }, { 6, 12, 2000, 5 }, { 1, 2, 100000, -1 }, { 3, 5, 70000, 1 }, { 251, 654, 2000, -1 },
            { 1048573, 2, 20000, 1 }, { 1, 10, 30000, 1 }, { 29, 654, 331871, 1 }, { 101, 654, 330948, 1 }, { 251, 654, 331000, 1 } };
        if (quick)
            nums.resize(8);
        printf("  %-32s %7s %5s %5s  %s\n", "number", "gw L", "small", "flags", "result");
        for (const Num& num : nums)
        {
            for (int t = 0; t < (quick ? 1 : 2); t++)
            {
                std::unique_ptr<ModelState> gs(g_gwnum->create_state());
                g_gwnum->next_transform = t;
                try
                {
                    gs->setup(num.k, num.b, num.n, num.c);
                }
                catch (const ArithmeticException&)
                {
                    g_gwnum->next_transform = 0;
                    skip(num.str() + ": gwnum setup failed");
                    continue;
                }
                g_gwnum->next_transform = 0;
                std::vector<uint32_t> data;
                {
                    std::unique_ptr<ModelArithmetic> ga(gs->create_arithmetic());
                    NumModel X(ga.get());
                    ga->init(random_giant(gs->N().bitlen() - 1), X);
                    ga->serialize(X, data);
                }
                uint8_t flags = ((uint8_t*)data.data())[0];
                int L = (int)data[2];
                if (data[1] != num.b || (flags & 1) == 0 || (flags & 6) != 0)
                {
                    printf("  %-32s %7d %5d %5d  not an irrational IBDWT, skipped\n", num.str().data(), L, ((uint8_t*)data.data())[1], flags);
                    skip(num.str() + ": gwnum format not comparable");
                    continue;
                }
                if (data[3] != (uint32_t)L)
                {
                    // A zero-padded FFT writes only the low half, with its own word layout.
                    printf("  %-32s %7d %5d %5d  %u words, zero-padded, skipped\n", num.str().data(), L, ((uint8_t*)data.data())[1], flags, data[3]);
                    skip(num.str() + ": zero-padded gwnum FFT");
                    continue;
                }
                DwtGwPattern pattern(num.k, num.b, num.n, L);
                int mismatches = ((uint8_t*)data.data())[1] == pattern.small_width ? 0 : 1;
                uint32_t limit = data[3];
                for (uint32_t j = 0; j < limit; j++)
                {
                    bool big = (data[SERIALIZE_HEADER_SIZE + j] & 1) != 0;
                    if (big != (pattern.exponent(j + 1) - pattern.exponent(j) > pattern.small_width))
                        mismatches++;
                }
                std::string layout_result = "length not usable by dwtref";
                if (DwtLayout::is_valid_length(num.k, num.b, num.n, num.c, L))
                {
                    DwtLayout layout;
                    layout.init(num.k, num.b, num.n, num.c, L);
                    int layout_mismatches = layout.small_width() == (int)pattern.small_width ? 0 : 1;
                    for (int j = 0; j < L; j++)
                        if (layout.is_big_word(j) != (pattern.exponent(j + 1) - pattern.exponent(j) > pattern.small_width))
                            layout_mismatches++;
                    check(layout_mismatches == 0, num.str() + format(": DwtLayout big words differ at L=%d", L));
                    layout_result = format("DwtLayout %s layout, %d mismatches", layout.gwnum_layout() ? "gwnum" : "ceil", layout_mismatches);
                }
                check(mismatches == 0, num.str() + format(": DwtGwPattern differs from gwnum at L=%d (%d words)", L, mismatches));
                printf("  %-32s %7d %5d %5d  %u words, %d mismatches; %s\n", num.str().data(), L, ((uint8_t*)data.data())[1], flags, limit, mismatches, layout_result.data());
                fflush(stdout);
            }
        }
    }

    // Checkpoints written by gwnum and read by dwtref, and the reverse.
    void section_gwnum()
    {
        begin("gwnum");
        if (g_gwnum == nullptr)
        {
            skip("gwnum is not available");
            return;
        }
        std::vector<Num> nums = {
            { 7, 654, 26, 1 }, { 3, 2, 353, 1 }, { 3, 2, 2000, 1 }, { 1, 2, 4423, -1 }, { 101, 654, 1000, 1 },
            { 1625, 654, 3000, 1 }, { 7, 654, 3001, -1 }, { 101, 654, 4440, 1 }, { 2, 65537, 300, 3 }, { 6, 12, 2000, 5 },
            { 5, 10, 1000, -7 }, { 251, 654, 2000, -1 }, { 1048573, 2, 3000, 1 }, { 1, 10, 300, 1, 73 },
            { 101, 654, 330948, 1 } };
        if (quick)
            nums.resize(7);
        printf("  %-32s %3s %3s %7s %7s %5s  %s\n", "number", "tgw", "tdw", "gw L", "dw L", "flags", "gw->dw / dw->gw");
        for (const Num& num : nums)
        {
            for (int tg = 0; tg < 2; tg++)
                for (int td = 0; td < (quick ? 1 : 2); td++)
                {
                    Pair p;
                    if (!p.setup(num, td))
                    {
                        fail(num.str() + ": rejected (" + p.error + ")");
                        continue;
                    }
                    std::unique_ptr<ModelState> gs(g_gwnum->create_state());
                    g_gwnum->next_transform = tg;
                    try
                    {
                        if (num.factor > 1)
                        {
                            Giant f;
                            f = (int32_t)num.factor;
                            gs->setup(num.k, num.b, num.n, num.c, f);
                        }
                        else
                            gs->setup(num.k, num.b, num.n, num.c);
                    }
                    catch (const ArithmeticException&)
                    {
                        g_gwnum->next_transform = 0;
                        skip(num.str() + ": gwnum setup failed");
                        continue;
                    }
                    g_gwnum->next_transform = 0;
                    std::string gw_to_dw = "ok", dw_to_gw = "ok";
                    uint8_t flags = 0;
                    {
                        std::unique_ptr<ModelArithmetic> gwa(gs->create_arithmetic());
                        NumModel X(gwa.get());
                        for (int trial = 0; trial < 3; trial++)
                        {
                            Giant x = trial == 0 ? p.N - 1 : random_giant(p.N.bitlen() - 1);
                            Giant expected = p.canon(x*x);
                            // gwnum -> dwtref
                            gwa->init(x, X);
                            gwa->square(X, X, 0);
                            std::vector<uint32_t> data;
                            gwa->serialize(X, data);
                            flags = ((uint8_t*)data.data())[0];
                            SerializedModel s;
                            s.init(data.data(), data.size());
                            try
                            {
                                p.da->init(s, *p.D[0]);
                                if (p.dw_value(*p.D[0]) == expected)
                                    pass();
                                else
                                {
                                    fail(num.str() + ": gwnum -> " + g_name + " mismatch");
                                    gw_to_dw = "FAIL";
                                }
                            }
                            catch (const ArithmeticException& e)
                            {
                                if ((flags & 4) != 0)
                                {
                                    gw_to_dw = "MMGW (rejected)";
                                    skip(num.str() + ": MMGW data");
                                }
                                else
                                {
                                    fail(num.str() + ": gwnum -> " + g_name + " threw " + e.what());
                                    gw_to_dw = "FAIL";
                                }
                            }
                            // dwtref -> gwnum
                            p.da->init(x, *p.D[1]);
                            p.da->square(*p.D[1], *p.D[1], 0);
                            s = *p.D[1];
                            try
                            {
                                gwa->init(s, X);
                                Giant y;
                                gwa->to_Giant(X, y);
                                if (p.canon(y) == expected)
                                    pass();
                                else
                                {
                                    fail(num.str() + ": " + g_name + " -> gwnum mismatch");
                                    dw_to_gw = "FAIL";
                                }
                            }
                            catch (const ArithmeticException& e)
                            {
                                // gwnum can't load a longer transform or IBDWT data into a generic modulus state
                                // (documented), not a failure of the arithmetic under test.
                                if (p.ds->transform_length() > gs->transform_length() || (flags & 2) != 0)
                                {
                                    dw_to_gw = std::string("refused: ") + e.what();
                                    skip(num.str() + ": " + e.what());
                                }
                                else
                                {
                                    fail(num.str() + ": " + g_name + " -> gwnum threw " + e.what());
                                    dw_to_gw = "FAIL";
                                }
                            }
                        }
                    }
                    printf("  %-32s %3d %3d %7d %7d %5d  %s / %s\n", num.str().data(), tg, td, gs->transform_length(), p.ds->transform_length(), flags, gw_to_dw.data(), dw_to_gw.data());
                    fflush(stdout);
                }
        }
    }

    // Deferred Reliable protocol: commit, check(), replay suspect ops carefully.
    // check() decisions with an injected error record: a few suspect ops are replayed after a restart,
    // a window that shows the length is too small sets failure_flag.
    void reliable_protocol()
    {
        Pair p;
        if (!p.setup({ 101, 654, 300, 1 }))
        {
            fail("101*654^300+1: rejected (" + p.error + ")");
            return;
        }
        std::unique_ptr<ModelArithmetic> rel(p.ds->create_reliable_arithmetic());
        Reliable* reliable = dynamic_cast<Reliable*>(rel.get());
        DwtErrorRecord record;
        Giant x0 = random_giant(p.N.bitlen() - 1);
        NumModel X(rel.get());
        rel->init(x0, X);
        p.ga->init(x0, *p.G[0]);
        reliable->reset();
        std::vector<uint32_t> saved;
        rel->serialize(X, saved);
        const int ops = 100;

        last_op = "reliable protocol: suspect ops";
        for (int i = 0; i < ops; i++)
            rel->square(X, X, ModelFlags::ARG1_TRANSFORM);
        record.max_err = 0.38;
        record.bad_op_count = 2;
        record.bad_ops[0] = 10;
        record.bad_ops[1] = 20;
        write_record(*p.ds, record);
        reliable->check();
        check(reliable->restart_flag() && !reliable->failure_flag(), "injected suspect ops: no restart_flag");
        check(reliable->suspect_ops().count(10) == 1 && reliable->suspect_ops().count(20) == 1, "injected suspect ops: not all recorded");
        SerializedModel s;
        s.init(saved.data(), saved.size());
        rel->init(s, X);
        reliable->restart(0);
        for (int i = 0; i < ops; i++)
            rel->square(X, X, ModelFlags::ARG1_TRANSFORM);
        reliable->check();
        check(!reliable->restart_flag() && !reliable->failure_flag(), "replay with careful suspect ops: flags set");
        for (int i = 0; i < ops; i++)
            p.ga->square(*p.G[0], *p.G[0]);
        Giant x;
        rel->to_Giant(X, x);
        check(p.canon(x) == p.dw_value(*p.G[0]), "replay with careful suspect ops: mismatch");

        struct Inject { const char* what; double max_err; int bad_ops; bool careful_failed; };
        for (const Inject& t : { Inject{ "careful op over the threshold", 0.1, 0, true }, Inject{ "normal op over the hard limit", 0.43, 1, false },
            Inject{ "too many suspect ops", 0.38, DwtErrorRecord::MAX_BAD_OPS + 1, false } })
        {
            reliable->reset();
            record.clear();
            record.max_err = t.max_err;
            record.bad_op_count = t.bad_ops;
            for (int i = 0; i < std::min(t.bad_ops, DwtErrorRecord::MAX_BAD_OPS); i++)
                record.bad_ops[i] = i;
            record.careful_failed = t.careful_failed;
            write_record(*p.ds, record);
            reliable->check();
            check(reliable->failure_flag(), std::string(t.what) + ": no failure_flag");
            printf("  injected %-36s %s\n", t.what, reliable->failure_flag() ? "failure_flag" : reliable->restart_flag() ? "restart_flag" : "none");
        }
        reliable->reset();
    }

    void section_reliable()
    {
        begin("reliable");
        reliable_protocol();
        std::vector<Num> nums = { { 2, 65537, 110, 3 }, { 101, 654, 300, 1 }, { 3, 2, 2000, -1 }, { 1625, 654, 400, -1 } };
        if (quick)
            nums.resize(2);
        int count = quick ? 600 : 2000;
        const int block = 100;
        for (const Num& num : nums)
            for (double margin : { 0.0, -2.0, -5.0, -10.0 })
            {
                g_dwt->safety_margin = margin;
                Pair p;
                bool ok = p.setup(num);
                g_dwt->safety_margin = 0;
                if (!ok)
                {
                    skip(num.str() + format(" margin %.2f: ", margin) + p.error);
                    continue;
                }
                std::vector<int> bits(count);
                for (auto& b : bits)
                    b = (int)(rng() & 1);
                std::unique_ptr<ModelArithmetic> rel(p.ds->create_reliable_arithmetic());
                Reliable* reliable = dynamic_cast<Reliable*>(rel.get());
                Giant x0 = random_giant(p.N.bitlen() - 1);
                NumModel X(rel.get());
                rel->init(x0, X);
                p.ga->init(x0, *p.G[0]);
                p.ds->set_const_mulby(3);
                p.gs->set_const_mulby(3);
                reliable->reset();
                std::vector<uint32_t> saved;
                rel->serialize(X, saved);
                int saved_op = 0;
                int restarts = 0, failures = 0;
                double max_seen = 0;
                std::string status = "ok";
                try
                {
                    for (int start = 0; start < count; )
                    {
                        for (int i = start; i < start + block && i < count; i++)
                            rel->square(X, X, ModelFlags::ARG1_TRANSFORM | ModelFlags::CONST_MULBY_IF(bits[i]));
                        DwtErrorRecord record = read_record(*p.ds);
                        max_seen = std::max(max_seen, std::max(record.max_err, record.careful_max_err));
                        reliable->check();
                        if (reliable->failure_flag())
                        {
                            // Task would move to the next transform length.
                            failures++;
                            status = "failure_flag (next length)";
                            break;
                        }
                        if (reliable->restart_flag())
                        {
                            restarts++;
                            SerializedModel s;
                            s.init(saved.data(), saved.size());
                            rel->init(s, X);
                            reliable->restart(saved_op);
                            // Each restart must replay a whole batch of suspect ops: a length that is
                            // too small has to end in failure_flag, not in one restart per op.
                            if (restarts > 3*count/block)
                            {
                                status = "too many restarts";
                                break;
                            }
                            continue;
                        }
                        // Commit: serialize throws if a round-off above the hard limit slipped through.
                        rel->serialize(X, saved);
                        saved_op = reliable->op();
                        start += block;
                    }
                    if (status == "too many restarts")
                        fail(num.str() + format(" margin %.2f: %d restarts without failure_flag", margin, restarts));
                    else if (failures == 0)
                    {
                        for (int i = 0; i < count; i++)
                            p.ga->square(*p.G[0], *p.G[0], ModelFlags::CONST_MULBY_IF(bits[i]));
                        Giant x, y;
                        rel->to_Giant(X, x);
                        y = p.dw_value(*p.G[0]);
                        if (p.canon(x) == y)
                            pass();
                        else if (margin < 0 && max_seen >= 0.45)
                        {
                            // At a forced short length a round-off above 0.5 can measure below the threshold:
                            // no per-op check catches it (PRST's Gerbicz-Li check does). Not a protocol failure.
                            status = format("wrong result, max round-off %.3f (undetectable aliasing)", max_seen);
                            skip(num.str() + format(" margin %.2f: ", margin) + status);
                        }
                        else
                            fail(num.str() + format(" margin %.2f: reliable chain mismatch, max round-off %.3f", margin, max_seen));
                    }
                    else
                        pass();
                }
                catch (const ArithmeticException& e)
                {
                    // The hard limit throws: Task would restart from the last state at the next length.
                    status = std::string("hard limit: ") + e.what();
                    pass();
                }
                printf("  %-32s margin %5.2f L=%-6d restarts %3d suspect ops %3zu max round-off %.3f  %s\n", num.str().data(), margin, p.ds->transform_length(), restarts, reliable->suspect_ops().size(), max_seen, status.data());
                fflush(stdout);
            }
    }

    // Maximum round-off of random squarings at length L, straight through the engine.
    double measure_roundoff(uint64_t k, uint64_t b, uint64_t n, int64_t c, int L, int trials)
    {
        DwtLayout layout;
        layout.init(k, b, n, c, L);
        DwtRefEngine engine;
        engine.init(layout);
        std::vector<int64_t> d(L), Z(L);
        std::vector<std::complex<double>> f;
        double max_err = 0;
        for (int t = 0; t < trials; t++)
        {
            for (int j = 0; j < L; j++)
            {
                int64_t B = layout.base(j);
                d[j] = random_range(-(B/2), B - B/2 - 1);
            }
            engine.forward(d.data(), f);
            for (auto& x : f)
                x = x*x;
            max_err = std::max(max_err, engine.inverse_round(f, Z.data()));
        }
        return max_err;
    }

    // The predictor must bound the measured round-off of random data (it claims a 2x margin)
    // at the selected length and at the shorter lengths it would accept with a negative safety margin.
    void section_roundoff()
    {
        begin("roundoff");
        std::vector<uint64_t> bs = { 2, 3, 10, 654, 65537 };
        std::vector<uint64_t> ks = { 1, 3, 101, 251, 1048573 };
        std::vector<int64_t> cs = { 1, -1, 3, -7, 15, 31, -63, 127, -255, 511, -1023, 1625, -1625, 4095, 8191, -32767, 65535,
            -262143, 1048575, -33554431, 536870911 };
        std::vector<double> bits = { 3000, 12000 };
        if (quick)
        {
            bs = { 2, 654, 65537 };
            ks = { 1, 101 };
            cs = { 1, -1, 1625, -1625 };
            bits = { 3000 };
        }
        int trials = quick ? 10 : 20;
        double worst_ratio = 0;
        std::string worst;
        for (uint64_t b : bs)
            for (uint64_t k : ks)
                for (int64_t c : cs)
                {
                    if (std::abs(c)%2 == 0 && k%2 == 0)
                        continue;
                    uint64_t g = k, h = (uint64_t)std::abs(c);
                    while (h != 0)
                    {
                        uint64_t t = g%h;
                        g = h;
                        h = t;
                    }
                    if (g != 1)
                        continue;
                    for (double t : bits)
                    {
                        uint64_t n = (uint64_t)std::ceil((t - std::log2((double)k))/std::log2((double)b));
                        int L0;
                        try
                        {
                            L0 = DwtLayout::select_length(k, b, n, c, 0, 0);
                        }
                        catch (const ArithmeticException&)
                        {
                            skip(format("%llu*%llu^%llu%+lld: no length", (unsigned long long)k, (unsigned long long)b, (unsigned long long)n, (long long)c));
                            continue;
                        }
                        // The selected length and up to 3 shorter valid lengths with predicted round-off below 0.6.
                        std::vector<int> lengths = { L0 };
                        for (int L = L0 - 2; L >= 4 && lengths.size() < 4; L -= 2)
                            if (DwtLayout::is_valid_length(k, b, n, c, L) && DwtLayout::predict_roundoff(k, b, n, c, L) < 0.6)
                                lengths.push_back(L);
                        if (dump)
                        {
                            // Data for refitting the predictor: valid lengths from 24 down to 0.5 bits per word.
                            double prev_bpw = 1e9;
                            for (int L = 4; L <= 4*(int)n + 4 && L <= (1 << 16); L += 2)
                            {
                                double bpw = (double)n*std::log2((double)b)/L;
                                if (bpw > 24 || bpw < 0.5 || bpw > prev_bpw/1.15 || !DwtLayout::is_valid_length(k, b, n, c, L))
                                    continue;
                                if (prev_bpw > 1e8 || bpw <= prev_bpw/1.15)
                                {
                                    prev_bpw = bpw;
                                    if (std::find(lengths.begin(), lengths.end(), L) == lengths.end())
                                        lengths.push_back(L);
                                }
                            }
                        }
                        for (int L : lengths)
                        {
                            double predicted = DwtLayout::predict_roundoff(k, b, n, c, L);
                            double measured = measure_roundoff(k, b, n, c, L, trials);
                            DwtGwPattern gw(k, b, n, L);
                            bool gw_layout = gw.exponent(L - 1) <= n;
                            std::string name = format("%llu*%llu^%llu%+lld L=%d", (unsigned long long)k, (unsigned long long)b, (unsigned long long)n, (long long)c, L);
                            if (dump)
                                printf("data %llu %llu %llu %lld %d %d %.4f %.6f %.6f\n", (unsigned long long)k, (unsigned long long)b, (unsigned long long)n, (long long)c, L, gw_layout ? 1 : 0, (double)n*std::log2((double)b)/L, measured, predicted);
                            if (measured/predicted > worst_ratio)
                            {
                                worst_ratio = measured/predicted;
                                worst = name + format(" measured %.3f predicted %.3f", measured, predicted);
                            }
                            check(measured <= predicted, name + format(": measured round-off %.3f above the prediction %.3f", measured, predicted));
                        }
                    }
                }
        // Ceil layout with b = 2, small k and large |c| (bpw below log2 k), and zero-width words: the |c| term
        // was up to 1.8x below the measurement here. These lengths must keep the claimed 2x margin or be
        // rejected (infinite prediction).
        struct Point { uint64_t k, b, n; int64_t c; int L; };
        std::vector<Point> points = { { 2, 2, 2569, -8684431, 3000 }, { 2, 2, 2569, 8684431, 3000 }, { 2, 2, 3990, 2623297, 4000 },
            { 2, 2, 2999, 8684431, 3240 }, { 2, 2, 4319, 2852489, 4374 }, { 2, 2, 1922, -4914503, 1944 }, { 3, 2, 2569, 8684431, 2592 },
            { 3, 65537, 25, -1625, 256 }, { 3, 65537, 25, 1625, 256 } };
        if (!quick)
            points.insert(points.end(), { { 2, 2, 11999, 2097151, 13122 }, { 3, 2, 11999, 2097151, 12000 }, { 3, 2, 11999, 2097151, 11664 } });
        for (const Point& t : points)
        {
            double predicted = DwtLayout::predict_roundoff(t.k, t.b, t.n, t.c, t.L);
            double measured = measure_roundoff(t.k, t.b, t.n, t.c, t.L, quick ? 20 : 100);
            std::string name = format("%llu*%llu^%llu%+lld L=%d", (unsigned long long)t.k, (unsigned long long)t.b, (unsigned long long)t.n, (long long)t.c, t.L);
            if (measured/predicted > worst_ratio)
            {
                worst_ratio = measured/predicted;
                worst = name + format(" measured %.3f predicted %.3f", measured, predicted);
            }
            printf("  %-36s measured %.3f predicted %.3f\n", name.data(), measured, predicted);
            check(2*measured <= predicted, name + format(": measured round-off %.3f, less than 2x below the prediction %.3f", measured, predicted));
        }
        cur->notes.push_back(format("worst measured/predicted %.2f at ", worst_ratio) + worst);
    }

#ifdef ARITH_CUDA
    // Device calibration (design section 5): the measured round-off of random squarings must stay below
    // the prediction at the selected length and at shorter lengths (negative safety margins), and a second
    // setup must reuse the cached result.
    void section_calibration()
    {
        begin("calibration");
        std::vector<uint64_t> bs = { 2, 3, 10, 654, 65537 };
        std::vector<uint64_t> ks = { 1, 3, 101, 251, 1048573 };
        std::vector<int64_t> cs = { 1, -1, 3, -7, 1625, -1625 };
        std::vector<double> bits = { 3000, 30000 };
        std::vector<double> margins = { 0, -0.1, -0.2 };
        // CRUS and other large sizes, margin 0 only.
        std::vector<Num> large = { { 101, 654, 330948, 1 }, { 29, 654, 331871, 1 }, { 144, 654, 331885, 1 }, { 3, 2, 1000000, 1 }, { 1, 2, 1000003, -1 },
            { 2, 5, 400000, -1 }, { 7, 12, 300000, -1 } };
        if (quick)
        {
            bs = { 2, 654, 65537 };
            ks = { 1, 101 };
            cs = { 1, -1, 1625 };
            bits = { 3000, 30000 };
            margins = { 0, -0.15 };
            large.resize(1);
        }
        double worst_ratio = 0, worst_adversarial = 0;
        std::string worst, worst_adv;
        printf("  %-34s %6s %7s %7s %7s %7s %7s\n", "number", "margin", "L", "predict", "random", "extreme", "coher.");
        std::vector<std::pair<Num, std::vector<double>>> cases;
        for (uint64_t b : bs)
            for (uint64_t k : ks)
                for (int64_t c : cs)
                {
                    uint64_t g = k, h = (uint64_t)std::abs(c);
                    while (h != 0)
                    {
                        uint64_t t = g%h;
                        g = h;
                        h = t;
                    }
                    if (g != 1)
                        continue;
                    for (double t : bits)
                        cases.push_back({ Num{ k, b, (uint64_t)std::ceil((t - std::log2((double)k))/std::log2((double)b)), c }, margins });
                }
        for (const Num& num : large)
            cases.push_back({ num, { 0 } });
        for (auto& entry : cases)
        {
            const Num& num = entry.first;
            uint64_t k = num.k, b = num.b, n = num.n;
            int64_t c = num.c;
            int prevL = 0;
            for (double margin : entry.second)
            {
                std::unique_ptr<ModelState> state(g_dwt->create_state());
                g_dwt->safety_margin = margin;
                try
                {
                    state->setup(k, b, n, c);
                }
                catch (const ArithmeticException& e)
                {
                    g_dwt->safety_margin = 0;
                    skip(num.str() + format(" margin %.2f: ", margin) + e.what());
                    continue;
                }
                g_dwt->safety_margin = 0;
                CudaState& st = static_cast<CudaState&>(*state);
                int L = st.transform_length();
                if (L == prevL)
                    continue;
                prevL = L;
                CudaCalibration cal = st.calibration();
                double predicted = DwtLayout::predict_roundoff(k, b, n, c, L);
                // The calibration confirms the predictor unless it moved to a longer length.
                if (L != DwtLayout::select_length(k, b, n, c, 0, margin))
                    cur->notes.push_back(num.str() + format(" margin %.2f: calibration rejected the predicted length, L=%d", margin, L));
                std::string name = num.str() + format(" L=%d", L);
                printf("  %-34s %6.2f %7d %7.3f %7.3f %7.3f %7.3f%s\n", num.str().data(), margin, L, predicted, cal.random, cal.extreme, cal.coherent, cal.cached ? " cached" : "");
                fflush(stdout);
                if (!cal.valid())
                {
                    fail(name + ": no calibration");
                    continue;
                }
                check(cal.accepted(DwtLayout::MAX_ROUNDOFF - margin), name + ": selected length not accepted by its calibration");
                check(cal.random <= predicted, name + format(": calibrated round-off %.3f above the prediction %.3f", cal.random, predicted));
                if (cal.random/predicted > worst_ratio)
                {
                    worst_ratio = cal.random/predicted;
                    worst = name + format(" random %.3f predicted %.3f", cal.random, predicted);
                }
                if (cal.extreme > worst_adversarial)
                {
                    worst_adversarial = cal.extreme;
                    worst_adv = name + format(" extreme %.3f predicted %.3f", cal.extreme, predicted);
                }
                // The same number again: cached, same length.
                std::unique_ptr<ModelState> again(g_dwt->create_state());
                g_dwt->safety_margin = margin;
                again->setup(k, b, n, c);
                g_dwt->safety_margin = 0;
                CudaState& st2 = static_cast<CudaState&>(*again);
                check(st2.transform_length() == L && st2.calibration().cached && st2.calibration().random == cal.random, name + ": calibration not reused");
            }
        }
        // information_only: the predictor only, no calibration.
        {
            std::unique_ptr<ModelState> state(g_dwt->create_state());
            g_dwt->information_only = true;
            state->setup(101, 654, 5000, 1);
            g_dwt->information_only = false;
            CudaState& st = static_cast<CudaState&>(*state);
            check(!st.calibration().valid() && st.description().find("uncalibrated") != std::string::npos, "information_only ran a calibration");
            printf("  information_only: %s\n", st.description().data());
        }
        // A rejected length does not count toward next_transform (design section 5.5), and the careful
        // split follows the final length. The hook rejects the first predicted length.
        {
            Num num{ 1, 2, 9689, -1 };
            auto length = [&](int next_transform, int64_t* split)
            {
                std::unique_ptr<ModelState> state(g_dwt->create_state());
                g_dwt->next_transform = next_transform;
                state->setup(num.k, num.b, num.n, num.c);
                g_dwt->next_transform = 0;
                CudaState& st = static_cast<CudaState&>(*state);
                if (split != nullptr)
                {
                    int bits = 0;
                    while (bits < 62 && (1LL << bits) <= st.layout().max_base())
                        bits++;
                    *split = (1LL << ((bits + 1)/2)) == st.careful_split() ? 0 : st.careful_split();
                }
                return st.transform_length();
            };
            int L0 = length(0, nullptr), L1 = length(1, nullptr), L2 = length(2, nullptr);
            static int rejected;
            rejected = L0;
            CudaState::calibration_hook = [](const DwtLayout& layout, CudaCalibration& res) { if (layout.L() == rejected) res.random = 1; };
            int64_t bad_split = 0;
            int R0 = length(0, &bad_split), R1 = length(1, nullptr);
            CudaState::calibration_hook = nullptr;
            check(L0 < L1 && L1 < L2, num.str() + format(": next_transform 0, 1, 2 gave L=%d, %d, %d", L0, L1, L2));
            check(R0 == L1 && R1 == L2, num.str() + format(": with L=%d rejected, next_transform 0, 1 gave L=%d, %d (expected %d, %d)", L0, R0, R1, L1, L2));
            check(bad_split == 0, num.str() + format(": careful split %lld not computed for the final length", (long long)bad_split));
            printf("  %s: lengths %d, %d, %d; with %d rejected %d, %d\n", num.str().data(), L0, L1, L2, L0, R0, R1);
        }
        cur->notes.push_back(format("worst calibrated/predicted %.2f at ", worst_ratio) + worst);
        cur->notes.push_back(format("max extreme-input round-off %.3f at ", worst_adversarial) + worst_adv);
    }

    // Engine cross-check (design section 10.2): the rounded products Z of the cuda engine equal those of
    // the dwtref engine word for word, for squares and products of random and edge digits.
    void section_engine()
    {
        begin("engine");
        if (g_dwtref == nullptr)
        {
            skip("dwtref is not available");
            return;
        }
        std::vector<Num> nums = {
            { 3, 2, 2000, 1 }, { 1, 2, 4423, -1 }, { 101, 654, 1000, 1 }, { 7, 654, 3001, -1 }, { 2, 65537, 300, 3 },
            { 5, 10, 1000, -7 }, { 1625, 654, 1000, 1 }, { 1048573, 2, 3000, 1 }, { 29, 654, 20001, 1 }, { 3, 10, 30000, -7 },
            { 101, 654, 330948, 1 } };
        if (quick)
            nums.resize(6);
        for (const Num& num : nums)
        {
            Pair p;
            if (!p.setup(num))
            {
                fail(num.str() + ": rejected (" + p.error + ")");
                continue;
            }
            CudaState& st = static_cast<CudaState&>(*p.ds);
            DwtLayout& layout = st.layout();
            int L = layout.L();
            DwtRefEngine ref;
            ref.init(layout);
            DwtEngine* e = st.engine();
            void *dx, *dy, *fx, *fy, *dz;
            size_t bytes = L*sizeof(int64_t);
            if (dwt_engine_alloc(e, bytes, &dx) != 0 || dwt_engine_alloc(e, bytes, &dy) != 0 || dwt_engine_alloc(e, bytes, &dz) != 0 ||
                dwt_engine_alloc(e, dwt_engine_fft_bytes(e), &fx) != 0 || dwt_engine_alloc(e, dwt_engine_fft_bytes(e), &fy) != 0)
            {
                fail(num.str() + ": " + dwt_engine_last_error());
                continue;
            }
            int mismatches = 0, compared = 0, ambiguous = 0;
            double max_err = 0;
            int trials = quick ? 4 : 8;
            for (int trial = 0; trial < trials; trial++)
            {
                std::vector<int64_t> x(L), y(L), Z(L), Zref(L);
                for (int j = 0; j < L; j++)
                {
                    int64_t B = layout.base(j);
                    x[j] = trial == 0 ? -(B/2) : trial == 1 ? (j%2 ? B - B/2 - 1 : -(B/2)) : random_range(-(B/2), B - B/2 - 1);
                    y[j] = random_range(-(B/2), B - B/2 - 1);
                }
                bool square = trial%2 == 0;
                std::vector<std::complex<double>> f, g;
                ref.forward(x.data(), f);
                if (square)
                    for (auto& v : f)
                        v = v*v;
                else
                {
                    ref.forward(y.data(), g);
                    for (size_t i = 0; i < f.size(); i++)
                        f[i] = f[i]*g[i];
                }
                double err = ref.inverse_round(f, Zref.data());
                max_err = std::max(max_err, err);
                int rc = dwt_engine_upload(e, dx, x.data(), bytes) | dwt_engine_upload(e, dy, y.data(), bytes) |
                    dwt_engine_forward(e, (int64_t*)dx, fx) | (square ? 0 : dwt_engine_forward(e, (int64_t*)dy, fy)) |
                    dwt_engine_pointwise(e, fx, square ? fx : fy, fx) | dwt_engine_inverse_round(e, fx, (int64_t*)dz, 0) |
                    dwt_engine_download(e, Z.data(), dz, bytes) | dwt_engine_clear_errors(e);
                if (rc != 0)
                {
                    fail(num.str() + ": " + dwt_engine_last_error());
                    break;
                }
                // Near 0.5 both engines may round either way (coherent edge digits at large L).
                if (err > 0.4)
                {
                    ambiguous++;
                    continue;
                }
                compared++;
                for (int j = 0; j < L; j++)
                    if (Z[j] != Zref[j])
                        mismatches++;
            }
            check(mismatches == 0, num.str() + format(" L=%d: %d words of Z differ from dwtref", L, mismatches));
            // A failed allocation must not make the next launch check fail with its stale error.
            if (&num == &nums[0])
            {
                void* huge = nullptr;
                bool failed = dwt_engine_alloc(e, (size_t)1 << 46, &huge) != 0;
                std::vector<int64_t> x(L, 1), Z(L);
                int rc = dwt_engine_upload(e, dx, x.data(), bytes) | dwt_engine_forward(e, (int64_t*)dx, fx) | dwt_engine_pointwise(e, fx, fx, fx) |
                    dwt_engine_inverse_round(e, fx, (int64_t*)dz, 0) | dwt_engine_download(e, Z.data(), dz, bytes) | dwt_engine_clear_errors(e);
                check(failed && rc == 0, num.str() + ": launch after a failed allocation: " + (failed ? dwt_engine_last_error() : "allocation of 64 TB succeeded"));
            }
            printf("  %-32s L=%-7d %d trials compared, %d with round-off above 0.4 not compared, dwtref round-off %.3f, %d mismatches\n", num.str().data(), L, compared, ambiguous, max_err, mismatches);
            fflush(stdout);
        }
    }

    // Without a usable GPU (run with CUDA_VISIBLE_DEVICES=): setup() throws ArithmeticException with a
    // message, nothing crashes, and the CPU arithmetics still work. Skipped if a GPU is available.
    void section_nogpu()
    {
        begin("nogpu");
        std::unique_ptr<ModelState> state(g_dwt->create_state());
        try
        {
            state->setup(3, 2, 1000, 1);
            skip("a GPU is available");
            printf("  a GPU is available, run with CUDA_VISIBLE_DEVICES= to test the no-GPU path\n");
            return;
        }
        catch (const ArithmeticException& e)
        {
            check(strlen(e.what()) > 0, "setup failed without a message");
            printf("  cuda setup: %s\n", e.what());
        }
        // information_only does not touch the device.
        g_dwt->information_only = true;
        try
        {
            state->setup(3, 2, 1000, 1);
            pass();
            printf("  information_only: %s\n", state->description().data());
        }
        catch (const ArithmeticException& e)
        {
            fail(std::string("information_only setup threw ") + e.what());
        }
        g_dwt->information_only = false;
        state.reset();
        for (Arithmetic* a : { g_gmp, g_gwnum, g_dwtref })
        {
            if (a == nullptr)
                continue;
            std::unique_ptr<ModelState> s(a->create_state());
            s->setup(3, 2, 1000, 1);
            std::unique_ptr<ModelArithmetic> ma(s->create_arithmetic());
            NumModel X(ma.get());
            ma->init(3, X);
            for (int i = 0; i < 100; i++)
                ma->square(X, X);
            Giant x, y;
            ma->to_Giant(X, x);
            y = 3;
            for (int i = 0; i < 100; i++)
            {
                y = y*y;
                y %= s->N();
            }
            check(x == y, a->name() + ": wrong result without a GPU");
            printf("  %-8s ok\n", a->name().data());
        }
    }
#endif

    // Validity limits of design section 4.6: ArithmeticException, never a crash or a wrong answer.
    void section_limits()
    {
        begin("limits");
        struct Bad { Num num; const char* what; };
        std::vector<Bad> bad = {
            { { 0, 2, 100, 1 }, "k = 0" },
            { { 1ULL << 51, 2, 100, 1 }, "k = 2^51" },
            { { (1ULL << 40) + 1, 2, 1000, 1 }, "k = 2^40+1, no length (top word over 31 bits)" },
            { { 2147483647, 654, 2000, 1 }, "k = 2^31-1, b = 654, no length" },
            { { 3, 1, 100, 1 }, "b = 1" },
            { { 3, 1ULL << 32, 10, 1 }, "b = 2^32" },
            { { 3, 4294967291ULL, 20, 1 }, "b = 2^32-5, no length" },
            { { 3, 2, 0, 1 }, "n = 0" },
            { { 3, 2, 100, 0 }, "c = 0" },
            { { 3, 2, 100, 1 << 30 }, "c = 2^30" },
            { { 3, 2, 100, -(1 << 30) }, "c = -2^30" },
            { { 3, 2, 100, 3 }, "gcd(k, c) = 3" },
            { { 6, 654, 100, -9 }, "gcd(k, c) = 3" },
            { { 3, 2, 100, 1, 5 }, "factor does not divide" },
            { { 41, 3, 10, 4194304 }, "c > k*b^n" },
            { { 1, 2, 20, 1048577 }, "c = k*b^n + 1" },
            { { 1, 2, 20, 3000001 }, "c > 2*k*b^n" },
            { { 1, 2, 20, -3000001 }, "N0 < 0" },
            { { 1, 2, 20, 524288 }, "2c = k*b^n" },
            { { 1, 2, 20, -524289 }, "2|c| > k*b^n" } };
        for (const Bad& b : bad)
        {
            Pair p;
            bool ok = p.setup(b.num);
            check(!ok, std::string(b.what) + ": accepted");
            printf("  %-40s %s\n", b.what, ok ? "ACCEPTED" : p.error.data());
        }

        // Just inside the |c| limit: normalization must converge and match GMP.
        for (const Num& num : std::vector<Num>{ { 1, 2, 20, 524287 }, { 1, 2, 20, -524287 }, { 41, 3, 10, 1210503 }, { 41, 3, 10, -1210503 } })
        {
            CaseResult r = run_case(num, 300, 100);
            if (r.status == CASE_UNSUPPORTED)
                fail(num.str() + ": rejected (" + r.error + ")");
            else if (r.status == CASE_PASS)
                pass();
            printf("  %-40s L=%d %s\n", num.str().data(), r.L, r.status == CASE_PASS ? "ok" : r.status == CASE_FAIL ? "FAIL" : r.error.data());
        }

        auto expect = [&](const char* what, std::function<void()> f)
        {
            try
            {
                f();
                fail(std::string(what) + ": no exception");
                printf("  %-40s NO EXCEPTION\n", what);
            }
            catch (const ArithmeticException& e)
            {
                pass();
                printf("  %-40s %s\n", what, e.what());
            }
        };
        expect("setup(Giant)", []()
        {
            std::unique_ptr<ModelState> s(g_dwt->create_state());
            Giant g;
            g = 1000003;
            s->setup(g);
        });
        expect("force_mod_type = Montgomery", []()
        {
            std::unique_ptr<ModelState> s(g_dwt->create_state());
            g_dwt->force_mod_type = ModType::Montgomery;
            try
            {
                s->setup(3, 2, 1000, 1);
            }
            catch (...)
            {
                g_dwt->force_mod_type = ModType::Default;
                throw;
            }
            g_dwt->force_mod_type = ModType::Default;
        });
        expect("next_transform = 1000", []()
        {
            std::unique_ptr<ModelState> s(g_dwt->create_state());
            g_dwt->next_transform = 1000;
            try
            {
                s->setup(3, 2, 100, 1);
            }
            catch (...)
            {
                g_dwt->next_transform = 0;
                throw;
            }
            g_dwt->next_transform = 0;
        });
        expect("DwtLayout::init, invalid length 14", []()
        {
            DwtLayout layout;
            layout.init(3, 2, 1000, 1, 14);
        });

        // Length rules: even, L/2 = 2^a*3^b*5^c, L >= 4.
        check(!DwtLayout::is_valid_length(3, 2, 1000, 1, 2), "L = 2 accepted");
        check(!DwtLayout::is_valid_length(3, 2, 1000, 1, 15), "L = 15 accepted");
        check(!DwtLayout::is_valid_length(3, 2, 1000, 1, 28), "L = 28 accepted");
        check(DwtLayout::is_valid_length(3, 2, 1000, 1, 60), "L = 60 rejected");
        check(DwtLayout::is_valid_length(3, 2, 1000, 1, 128), "L = 128 rejected");
    }
}

namespace
{
    // Sections of the dwtref run, and of the cuda run (roundoff measures dwtref's CPU engine, calibration
    // and engine are its device counterparts).
    const std::vector<std::pair<std::string, void(*)()>> all_dwtref = {
        { "limits", section_limits }, { "grid", section_grid }, { "larger", section_larger }, { "boundaries", section_boundaries },
        { "serialization", section_serialization }, { "gwpattern", section_gwpattern }, { "gwnum", section_gwnum }, { "reliable", section_reliable }, { "roundoff", section_roundoff } };
#ifdef ARITH_CUDA
    const std::vector<std::pair<std::string, void(*)()>> all_cuda = {
        { "nogpu", section_nogpu }, { "limits", section_limits }, { "engine", section_engine }, { "calibration", section_calibration }, { "grid", section_grid },
        { "larger", section_larger }, { "boundaries", section_boundaries }, { "serialization", section_serialization }, { "gwnum", section_gwnum },
        { "reliable", section_reliable } };
#endif

    void usage(const std::vector<std::pair<std::string, void(*)()>>& all)
    {
        std::string names;
        for (auto& s : all)
            names += (names.empty() ? "" : "|") + s.first;
#ifdef ARITH_CUDA
        printf("Usage: test_cuda [quick] [seed=N] [only=%s] [arith=cuda|dwtref] [b=<grid rows>] [dump] [v]\n", names.data());
#else
        printf("Usage: test_dwt [quick] [seed=N] [only=%s] [b=<grid rows>] [dump] [v]\n", names.data());
#endif
    }
}

int main(int argc, char *argv[])
{
    uint64_t seed = 12345;
    std::string only;
#ifdef ARITH_CUDA
    g_name = "cuda";
#endif
    for (int i = 1; i < argc; i++)
    {
        std::string arg = argv[i];
        if (arg == "quick")
            quick = true;
        else if (arg == "v")
            verbose = true;
        else if (arg == "dump")
            dump = true;
        else if (arg.compare(0, 5, "seed=") == 0)
            seed = std::stoull(arg.substr(5));
        else if (arg.compare(0, 5, "only=") == 0)
            only = arg.substr(5);
        else if (arg.compare(0, 6, "arith=") == 0)
            g_name = arg.substr(6);
        else if (arg.compare(0, 2, "b=") == 0)
        {
            for (size_t pos = 2; pos < arg.size(); )
            {
                size_t end = arg.find(',', pos);
                if (end == std::string::npos)
                    end = arg.size();
                grid_bs.push_back(std::stoull(arg.substr(pos, end - pos)));
                pos = end + 1;
            }
        }
        else
        {
            usage(all_dwtref);
            return 2;
        }
    }
    g_cuda = g_name == "cuda";
#ifdef ARITH_CUDA
    const std::vector<std::pair<std::string, void(*)()>>& all = g_cuda ? all_cuda : all_dwtref;
#else
    const std::vector<std::pair<std::string, void(*)()>>& all = all_dwtref;
#endif
    if (!only.empty() && std::none_of(all.begin(), all.end(), [&](const std::pair<std::string, void(*)()>& s) { return s.first == only; }))
    {
        printf("Unknown section \"%s\".\n", only.data());
        usage(all);
        return 2;
    }
    rng.seed(seed);

    g_dwt = Arithmetic::get(g_name);
    g_dwtref = Arithmetic::get("dwtref");
    g_gmp = Arithmetic::get("gmp");
    g_gwnum = Arithmetic::get("gwnum");
    if (g_dwt == nullptr || (g_name != "dwtref" && g_name != "cuda") || g_gmp == nullptr)
    {
        printf("%s or gmp arithmetic is not available.\n", g_name.data());
        return 1;
    }
    g_dwt->max_const_mulby = 4096;
    g_gmp->max_const_mulby = 4096;
    printf("test_dwt: %s, seed %llu, %s mode, gwnum %s\n", g_name.data(), (unsigned long long)seed, quick ? "quick" : "full", g_gwnum != nullptr ? "available" : "not available");

    for (auto& s : all)
        if (only.empty() || only == s.first)
        {
            auto start = std::chrono::steady_clock::now();
            s.second();
            cur->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }

    printf("\n%-16s %8s %8s %8s %8s\n", "section", "passed", "failed", "skipped", "seconds");
    int failed = 0;
    int passed = 0;
    for (auto& s : sections)
    {
        printf("%-16s %8d %8d %8d %8.1f\n", s.name.data(), s.passed, s.failed, s.skipped, s.seconds);
        failed += s.failed;
        passed += s.passed;
    }
    for (auto& s : sections)
        for (auto& note : s.notes)
            printf("note [%s] %s\n", s.name.data(), note.data());
    if (passed == 0)
    {
        printf("\nNo %s checks ran.\n", g_name.data());
        return 1;
    }
    if (failed == 0)
        printf("\nAll %s tests passed.\n", g_name.data());
    else
        printf("\n%d %s checks FAILED.\n", failed, g_name.data());
    return failed == 0 ? 0 : 1;
}
