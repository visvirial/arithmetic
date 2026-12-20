#include <stdlib.h>
#include <stdio.h>
#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <random>
#include "arith_cuda.h"

namespace arithmetic
{
#ifdef ARITH_CUDA
    static_assert(DWT_ENGINE_MAX_BAD_OPS == DwtLayout::MAX_BAD_OPS, "the device record and DwtLayout disagree on MAX_BAD_OPS");

    bool cudaArithmeticInit()
    {
        Arithmetic::arithmetics().emplace_back(new ArithmeticCUDA());
        return true;
    }
    bool cudaArithmeticInited = cudaArithmeticInit();

    namespace
    {
        void check(int rc)
        {
            if (rc != 0)
                throw ArithmeticException(std::string("cuda: ") + dwt_engine_last_error() + ".");
        }
    }

    ModelState* ArithmeticCUDA::create_state()
    {
        return new CudaState(this);
    }

    // State

    CudaState::~CudaState()
    {
        done();
        destroy_engine();
    }

    ModelArithmetic* CudaState::create_arithmetic()
    {
        return new CudaArithmetic(this);
    }

    ModelArithmetic* CudaState::create_careful_arithmetic()
    {
        return new CarefulCudaArithmetic(this);
    }

    ModelArithmetic* CudaState::create_reliable_arithmetic()
    {
        return new ReliableCudaArithmetic(this);
    }

    void CudaState::setup(uint64_t k, uint64_t b, uint64_t n, int64_t c)
    {
        if (arithmetic()->force_mod_type != ModType::Default)
            throw ArithmeticException("cuda: forced mod type not supported.");
        _N.reset();
        free_numbers();
        _layout.done();
        _engine_loaded = false;
        _calibration = CudaCalibration();

        int next_transform = arithmetic()->next_transform;
        double safety_margin = arithmetic()->safety_margin;
        bool calibrate_lengths = !arithmetic()->information_only;
        int L = DwtLayout::select_length(k, b, n, c, calibrate_lengths ? 0 : next_transform, safety_margin);
        _layout.init(k, b, n, c, L);

        Giant g = _layout.N0();
        if (!_factor.empty() && _factor > 1)
        {
            if (g%_factor != 0)
            {
                done();
                throw ArithmeticException();
            }
            g /= _factor;
        }

        // Design section 5: the predictor proposes the lengths, a calibration on the device confirms
        // them. next_transform = j skips j accepted lengths (design section 5.5), so a length the
        // calibration rejects does not count. information_only skips predicted lengths, uncalibrated.
        if (calibrate_lengths)
        {
            try
            {
                int accepted = 0;
                for (int skip = 0; ; skip++)
                {
                    if (skip > 0)
                    {
                        L = DwtLayout::select_length(k, b, n, c, skip, safety_margin);
                        _layout.init(k, b, n, c, L);
                        _engine_loaded = false;
                    }
                    load_engine();
                    _calibration = cached_calibration();
                    if (_calibration.accepted(DwtLayout::MAX_ROUNDOFF - safety_margin) && accepted++ == next_transform)
                        break;
                }
            }
            catch (const ArithmeticException&)
            {
                done();
                throw;
            }
        }

        // The careful split uses S = 2^ceil(bits/2) for digits up to the largest word base of the
        // final length.
        int bits = 0;
        while (bits < 62 && (1LL << bits) <= _layout.max_base())
            bits++;
        _careful_split = 1LL << ((bits + 1)/2);

        _N.reset(new Giant(std::move(g)));
        _fingerprint = N()%3417905339UL;
        _predicted_roundoff = DwtLayout::predict_roundoff(k, b, n, c, L);
        char buf[400];
        std::string calibrated = "uncalibrated";
        if (_calibration.valid())
        {
            snprintf(buf, sizeof(buf), "calibrated %.3g%s", _calibration.random*DwtLayout::TAIL_FACTOR, _calibration.cached ? " (cached)" : "");
            calibrated = buf;
        }
        snprintf(buf, sizeof(buf), "CUDA IBDWT%s%s, %s transform length %d, max roundoff predicted %.3g, %s", _device_info.empty() ? "" : " on ", _device_info.data(),
            c > 0 ? "negacyclic" : "cyclic", L, _predicted_roundoff*DwtLayout::TAIL_FACTOR, calibrated.data());
        _description = buf;
        _transform_length = L;
        _careful_count = 0;
        _const_addin = 0;
        _const_mulby = 1;
        _const_postaddin = 0;
    }

    void CudaState::setup(const Giant& g)
    {
        throw ArithmeticException("cuda: generic modulus not supported.");
    }

    void CudaState::done()
    {
        // Frees the numbers only: the engine (stream, FFT plan, tables) is reused by the next setup()
        // of the same length.
        ModelState::done();
        free_numbers();
        _layout.done();
        _engine_loaded = false;
        _calibration = CudaCalibration();
        _description.clear();
        _transform_length = 0;
        _careful_count = 0;
    }

    void CudaState::load_engine()
    {
        int device = arithmetic()->device_id;
        char info[256];
        check(dwt_engine_device_info(device, info, sizeof(info)));
        _device_info = info;

        // The tables of DwtRefEngine::init, rounded once from double-double.
        int L = _layout.L();
        bool negacyclic = _layout.c() > 0;
        int size = negacyclic ? L/2 : L;
        const std::vector<DwtDD>& a = _layout.weights();
        DwtDD dk((double)_layout.k());
        DwtDD dsize((double)size);
        std::vector<double> out_scale(L);
        for (int j = 0; j < L; j++)
            out_scale[j] = (dk/(dsize*a[j])).to_double();
        std::vector<double> weight0, weight1, twist;
        if (negacyclic)
        {
            int H = size;
            std::vector<DwtDD> cs, sn;
            DwtLayout::unit_roots(1, L, H, cs, sn);
            weight0.resize(2*H);
            weight1.resize(2*H);
            twist.resize(2*H);
            for (int j = 0; j < H; j++)
            {
                weight0[2*j] = (a[j]*cs[j]).to_double();
                weight0[2*j + 1] = (a[j]*sn[j]).to_double();
                weight1[2*j] = -(a[j + H]*sn[j]).to_double();
                weight1[2*j + 1] = (a[j + H]*cs[j]).to_double();
                twist[2*j] = cs[j].to_double();
                twist[2*j + 1] = -sn[j].to_double();
            }
        }
        else
        {
            weight0.resize(L);
            for (int j = 0; j < L; j++)
                weight0[j] = a[j].to_double();
        }
        std::vector<int64_t> base(L);
        for (int j = 0; j < L; j++)
            base[j] = _layout.base(j);
        // rep(1), as DwtLayout::add_constant adds it.
        std::vector<int64_t> one(L, 0);
        _layout.add_constant(1, one.data());

        DwtEngineParams params;
        params.device = device;
        params.L = L;
        params.negacyclic = negacyclic ? 1 : 0;
        params.c = _layout.c();
        params.suspect_roundoff = SUSPECT_ROUNDOFF;
        params.weight0 = weight0.data();
        params.weight1 = negacyclic ? weight1.data() : nullptr;
        params.twist = negacyclic ? twist.data() : nullptr;
        params.out_scale = out_scale.data();
        params.base = base.data();
        params.rep_one = std::abs(_layout.c()) != 1 ? one.data() : nullptr;
        params.top_unit = std::abs(_layout.c()) == 1 ? one[L - 1] : 0;

        // Buffers of earlier numbers are freed either way.
        _generation++;
        _free_digits.clear();
        _free_fft.clear();
        for (auto& p : _scratch_fft)
            p = nullptr;
        _scratch_digits = nullptr;
        _engine_loaded = false;
        if (_engine != nullptr && dwt_engine_compatible(_engine, &params))
            check(dwt_engine_reset(_engine, &params));
        else
        {
            destroy_engine();
            check(dwt_engine_create(&params, &_engine));
        }
        _engine_loaded = true;
    }

    void CudaState::free_numbers()
    {
        if (_engine != nullptr)
            dwt_engine_free_buffers(_engine);
        _generation++;
        _free_digits.clear();
        _free_fft.clear();
        for (auto& p : _scratch_fft)
            p = nullptr;
        _scratch_digits = nullptr;
    }

    void CudaState::destroy_engine()
    {
        // Frees every device buffer: numbers of this setup become stale.
        if (_engine != nullptr)
            dwt_engine_destroy(_engine);
        _engine = nullptr;
        _engine_loaded = false;
        _generation++;
        _free_digits.clear();
        _free_fft.clear();
        for (auto& p : _scratch_fft)
            p = nullptr;
        _scratch_digits = nullptr;
    }

    DwtEngine* CudaState::engine()
    {
        if (!_engine_loaded)
        {
            if (!_layout.is_valid())
                throw ArithmeticException("cuda: not set up.");
            load_engine();
        }
        return _engine;
    }

    // Calibration (design section 5)

    namespace
    {
        // Process-wide calibration cache, kept in memory. ARITH_CUDA_CALIBRATION names a text file that
        // backs it (opt-in, design section 5.4); unset, empty or "none" keeps it in memory only. Each
        // line holds the key fields and the result, tab-separated: version, device, k, b, c, L,
        // round(1000*n/L), random, extreme, coherent, squarings. ENGINE_VERSION invalidates old lines.
        class CalibrationCache
        {
        public:
            bool find(const std::string& key, CudaCalibration& res)
            {
                std::lock_guard<std::mutex> lock(_mutex);
                load();
                auto it = _entries.find(key);
                if (it == _entries.end())
                    return false;
                res = it->second;
                return true;
            }

            void store(const std::string& key, const CudaCalibration& res)
            {
                std::lock_guard<std::mutex> lock(_mutex);
                load();
                _entries[key] = res;
                if (_path.empty())
                    return;
                FILE* f = fopen(_path.data(), "a");
                if (f == nullptr)
                    return;
                fprintf(f, "%s\t%.6f\t%.6f\t%.6f\t%d\n", key.data(), res.random, res.extreme, res.coherent, res.squarings);
                fclose(f);
            }

        private:
            void load()
            {
                if (_loaded)
                    return;
                _loaded = true;
                const char* env = getenv("ARITH_CUDA_CALIBRATION");
                _path = env != nullptr ? env : "";
                if (_path == "none")
                    _path.clear();
                if (_path.empty())
                    return;
                FILE* f = fopen(_path.data(), "r");
                if (f == nullptr)
                    return;
                char line[1024];
                while (fgets(line, sizeof(line), f) != nullptr)
                {
                    std::string str(line);
                    while (!str.empty() && (str.back() == '\n' || str.back() == '\r'))
                        str.pop_back();
                    // The key is the first 7 fields.
                    size_t pos = 0;
                    for (int i = 0; i < 7 && pos != std::string::npos; i++)
                        pos = str.find('\t', pos + (i > 0 ? 1 : 0));
                    if (pos == std::string::npos || str[0] == '#')
                        continue;
                    CudaCalibration res;
                    if (sscanf(str.data() + pos + 1, "%lf\t%lf\t%lf\t%d", &res.random, &res.extreme, &res.coherent, &res.squarings) != 4 || !res.valid())
                        continue;
                    _entries[str.substr(0, pos)] = res;
                }
                fclose(f);
            }

        private:
            std::mutex _mutex;
            bool _loaded = false;
            std::string _path;
            std::map<std::string, CudaCalibration> _entries;
        };

        CalibrationCache& calibration_cache()
        {
            static CalibrationCache cache;
            return cache;
        }
    }

    CudaCalibration CudaState::cached_calibration()
    {
        char buf[512];
        snprintf(buf, sizeof(buf), "%d\t%s\t%llu\t%llu\t%lld\t%d\t%ld", ENGINE_VERSION, _device_info.data(), (unsigned long long)_layout.k(), (unsigned long long)_layout.b(),
            (long long)_layout.c(), _layout.L(), std::lround(1000.0*_layout.n()/_layout.L()));
        std::string key = buf;
        CudaCalibration res;
        if (calibration_cache().find(key, res))
            res.cached = true;
        else
        {
            res = calibrate();
            calibration_cache().store(key, res);
        }
        if (calibration_hook != nullptr)
            calibration_hook(_layout, res);
        return res;
    }

    void (*CudaState::calibration_hook)(const DwtLayout& layout, CudaCalibration& res) = nullptr;

    CudaCalibration CudaState::calibrate()
    {
        DwtEngine* e = engine();
        int L = _layout.L();
        std::mt19937_64 rng(0x5EEDCA1Bu + L);
        std::vector<int64_t> d(L);
        auto random_digits = [&](bool extreme)
        {
            for (int j = 0; j < L; j++)
            {
                int64_t B = _layout.base(j);
                if (extreme)
                    d[j] = (rng() & 1) ? B - B/2 - 1 : -(B/2);
                else
                    d[j] = (int64_t)(rng()%(uint64_t)B) - B/2;
            }
        };
        int64_t* X = alloc_digits();
        void* f = scratch_fft(0);
        auto square = [&](int64_t mulby)
        {
            check(dwt_engine_forward(e, X, f));
            check(dwt_engine_pointwise(e, f, f, f));
            check(dwt_engine_mul_carry(e, f, X, mulby, 0, 0, 0, -1));
        };
        DwtEngineErrors record;
        CudaCalibration res;

        // A chain of random squarings, mul-by-const on every other one, as in a Fermat test.
        random_digits(false);
        check(dwt_engine_upload(e, X, d.data(), L*sizeof(int64_t)));
        check(dwt_engine_clear_errors(e));
        double bits = std::log2((double)_layout.k()) + _layout.n()*std::log2((double)_layout.b());
        int squarings = (int)std::min((double)CALIBRATION_SQUARINGS, std::max((double)CALIBRATION_MIN_SQUARINGS, bits/16));
        for (int i = 0; i < squarings; i++)
            square((i & 1) ? 3 : 1);
        check(dwt_engine_read_errors(e, &record));
        res.random = record.max_err;
        res.squarings = squarings;

        // Adversarial inputs. Coherent: all digits at -B/2, alternating -B/2 and B/2, (N-1)/2 (for odd b
        // every digit is about B/2). Extreme: N-1, powers of b and digits at +-B/2 with random signs.
        check(dwt_engine_clear_errors(e));
        Giant N0 = _layout.N0();
        for (int i = 0; i < CALIBRATION_ADVERSARIAL; i++)
        {
            if (i == 0 || i == 1)
            {
                for (int j = 0; j < L; j++)
                {
                    int64_t half = _layout.base(j)/2;
                    d[j] = i == 0 || j%2 == 0 ? -half : _layout.base(j) - half - 1;
                }
            }
            else if (i == 2 || i == 3)
            {
                Giant x = N0 - 1;
                if (i == 2)
                    x >>= 1;
                _layout.residue_to_digits(x, d.data());
            }
            else if (i < 8)
            {
                Giant x;
                x = (uint32_t)_layout.b();
                x = power(std::move(x), (int32_t)(rng()%(_layout.n() + 1)));
                x %= N0;
                _layout.residue_to_digits(x, d.data());
            }
            else
                random_digits(true);
            check(dwt_engine_upload(e, X, d.data(), L*sizeof(int64_t)));
            square(1);
            if (i == 2)
            {
                check(dwt_engine_read_errors(e, &record));
                res.coherent = record.max_err;
                check(dwt_engine_clear_errors(e));
            }
        }
        check(dwt_engine_read_errors(e, &record));
        res.extreme = record.max_err;
        check(dwt_engine_clear_errors(e));
        _free_digits.push_back(X);
        return res;
    }

    int64_t* CudaState::alloc_digits()
    {
        DwtEngine* e = engine();
        if (!_free_digits.empty())
        {
            int64_t* p = _free_digits.back();
            _free_digits.pop_back();
            return p;
        }
        void* p;
        check(dwt_engine_alloc(e, _layout.L()*sizeof(int64_t), &p));
        return (int64_t*)p;
    }

    void* CudaState::alloc_fft()
    {
        DwtEngine* e = engine();
        if (!_free_fft.empty())
        {
            void* p = _free_fft.back();
            _free_fft.pop_back();
            return p;
        }
        void* p;
        check(dwt_engine_alloc(e, dwt_engine_fft_bytes(e), &p));
        return p;
    }

    void* CudaState::scratch_fft(int i)
    {
        if (_scratch_fft[i] == nullptr)
            _scratch_fft[i] = alloc_fft();
        return _scratch_fft[i];
    }

    int64_t* CudaState::scratch_digits()
    {
        if (_scratch_digits == nullptr)
            _scratch_digits = alloc_digits();
        return _scratch_digits;
    }

    bool CudaState::is_near_transform_limit(double pct)
    {
        return _predicted_roundoff*DwtLayout::TAIL_FACTOR > DwtLayout::MAX_ROUNDOFF*(1 - pct/100);
    }

    void CudaState::read_errors(DwtEngineErrors& res)
    {
        if (_engine == nullptr)
        {
            res = DwtEngineErrors();
            return;
        }
        check(dwt_engine_read_errors(_engine, &res));
    }

    void CudaState::clear_errors()
    {
        if (_engine != nullptr)
            check(dwt_engine_clear_errors(_engine));
    }

    void CudaState::check_errors()
    {
        DwtEngineErrors record;
        read_errors(record);
        double err = std::max(record.max_err, record.careful_max_err);
        if (err > HARD_ROUNDOFF)
        {
            clear_errors();
            throw ArithmeticException("cuda: roundoff " + std::to_string(err) + " exceeds the limit.");
        }
    }

    // Arithmetic

    CudaArithmetic::CudaArithmetic(CudaState* state) : ModelArithmetic(state)
    {
        _careful = new CarefulCudaArithmetic(state);
    }

    CudaArithmetic::~CudaArithmetic()
    {
        if (_careful != nullptr && (CudaArithmetic*)_careful != this)
        {
            delete _careful;
            _careful = nullptr;
        }
    }

    ModelArithmetic* CudaArithmetic::carefully()
    {
        return _careful;
    }

    CudaNum& CudaArithmetic::num(const NumModel& a)
    {
        CudaNum& x = *(CudaNum*)payload(a);
        if (x.d == nullptr || x.generation != state()._generation)
            throw ArithmeticException("cuda: number is not valid for the current setup.");
        return x;
    }

    CudaNum& CudaArithmetic::prepare(NumModel& res)
    {
        CudaState& st = state();
        CudaNum& r = *(CudaNum*)payload(res);
        if (r.d == nullptr || r.generation != st._generation)
        {
            r.d = nullptr;
            r.f = nullptr;
            r.d = st.alloc_digits();
            r.generation = st._generation;
        }
        r.fft = false;
        return r;
    }

    void CudaArithmetic::ensure_fft(CudaNum& a)
    {
        if (a.f == nullptr)
            a.f = state().alloc_fft();
    }

    void CudaArithmetic::download(const CudaNum& a, std::vector<int64_t>& d)
    {
        int L = state().layout().L();
        d.resize(L);
        check(dwt_engine_download(state().engine(), d.data(), a.d, L*sizeof(int64_t)));
    }

    void CudaArithmetic::upload(const std::vector<int64_t>& d, NumModel& res)
    {
        CudaNum& r = prepare(res);
        check(dwt_engine_upload(state().engine(), r.d, d.data(), d.size()*sizeof(int64_t)));
    }

    void CudaArithmetic::alloc(NumModel& a)
    {
        CudaState& st = state();
        CudaNum* x = new CudaNum();
        set_payload(x, a);
        if (st.layout().is_valid())
        {
            x->d = st.alloc_digits();
            x->generation = st._generation;
            check(dwt_engine_zero(st.engine(), x->d, st.layout().L()*sizeof(int64_t)));
        }
    }

    void CudaArithmetic::free(NumModel& a)
    {
        if (!a.empty())
        {
            CudaState& st = state();
            CudaNum* x = (CudaNum*)payload(a);
            // Buffers of an earlier setup() were freed with its engine.
            if (x->generation == st._generation)
            {
                if (x->d != nullptr)
                    st._free_digits.push_back(x->d);
                if (x->f != nullptr)
                    st._free_fft.push_back(x->f);
            }
            delete x;
        }
        set_payload(nullptr, a);
    }

    void CudaArithmetic::copy(const NumModel& a, NumModel& res)
    {
        if (&a == &res)
            return;
        if (res.empty())
            res.arithmetic().alloc(res);
        CudaState& st = state();
        CudaNum& na = num(a);
        CudaNum& r = prepare(res);
        check(dwt_engine_copy(st.engine(), r.d, na.d, st.layout().L()*sizeof(int64_t)));
        if (na.fft)
        {
            ensure_fft(r);
            check(dwt_engine_copy(st.engine(), r.f, na.f, dwt_engine_fft_bytes(st.engine())));
            r.fft = true;
        }
    }

    void CudaArithmetic::move(NumModel&& a, NumModel& res)
    {
        if (&a == &res)
            return;
        if (!res.empty())
            free(res);
        set_payload(payload(a), res);
        set_payload(nullptr, a);
    }

    void CudaArithmetic::init(int32_t a, NumModel& res)
    {
        DwtLayout& layout = state().layout();
        std::vector<int64_t> d(layout.L(), 0);
        layout.add_constant(a, d.data());
        layout.normalize(d.data());
        upload(d, res);
    }

    void CudaArithmetic::init(const std::string& a, NumModel& res)
    {
        Giant g;
        g = a;
        init(g, res);
    }

    void CudaArithmetic::init(const Giant& a, NumModel& res)
    {
        std::vector<int64_t> d(state().layout().L());
        state().layout().residue_to_digits(a, d.data());
        upload(d, res);
    }

    void CudaArithmetic::init(const SerializedModel& a, NumModel& res)
    {
        if (a.empty())
        {
            init(0, res);
            return;
        }
        std::vector<int64_t> d(state().layout().L());
        state().layout().deserialize(a.data(), a.size(), d.data());
        upload(d, res);
    }

    std::string CudaArithmetic::to_string(const NumModel& a)
    {
        Giant g;
        to_Giant(a, g);
        return g.to_string();
    }

    void CudaArithmetic::to_Giant(const NumModel& a, Giant& res)
    {
        state().check_errors();
        std::vector<int64_t> d;
        download(num(a), d);
        state().layout().digits_to_residue(d.data(), res);
        if (N() <= res)
            res %= N();
    }

    void CudaArithmetic::serialize(const NumModel& a, std::vector<uint32_t>& res)
    {
        state().check_errors();
        std::vector<int64_t> d;
        download(num(a), d);
        state().layout().normalize(d.data());
        state().layout().serialize(d.data(), res);
    }

    void CudaArithmetic::transform(NumModel& a, NumModel& res)
    {
        copy(a, res);
        CudaNum& r = num(res);
        if (r.fft)
            return;
        ensure_fft(r);
        check(dwt_engine_forward(state().engine(), r.d, r.f));
        r.fft = true;
        state()._fft_count++;
    }

    void CudaArithmetic::untransform(NumModel& a, NumModel& res)
    {
        copy(a, res);
        num(res).fft = false;
    }

    int CudaArithmetic::cmp(const NumModel& a, const NumModel& b)
    {
        if (&a == &b)
            return 0;
        Giant ga, gb;
        to_Giant(a, ga);
        to_Giant(b, gb);
        return ga.arithmetic().cmp(ga, gb);
    }

    int CudaArithmetic::cmp(const NumModel& a, int32_t b)
    {
        Giant ga;
        to_Giant(a, ga);
        if (b >= 0)
            return ga.arithmetic().cmp(ga, b);
        else
            return ga.arithmetic().cmp(ga, N() + b);
    }

    int CudaArithmetic::cmp(const NumModel& a, const Giant& b)
    {
        Giant ga;
        to_Giant(a, ga);
        return ga.arithmetic().cmp(ga, b);
    }

    // Operations. Digits are combined and normalized on the device.

    void CudaArithmetic::add(NumModel& a, int32_t b, NumModel& res)
    {
        const int64_t* d = num(a).d;
        CudaNum& r = prepare(res);
        check(dwt_engine_combine(state().engine(), r.d, 1, d, 0, nullptr, b));
    }

    void CudaArithmetic::add(NumModel& a, NumModel& b, NumModel& res, int options)
    {
        const int64_t* da = num(a).d;
        const int64_t* db = num(b).d;
        CudaNum& r = prepare(res);
        check(dwt_engine_combine(state().engine(), r.d, 1, da, 1, db, 0));
    }

    void CudaArithmetic::sub(NumModel& a, int32_t b, NumModel& res)
    {
        const int64_t* d = num(a).d;
        CudaNum& r = prepare(res);
        check(dwt_engine_combine(state().engine(), r.d, 1, d, 0, nullptr, -(int64_t)b));
    }

    void CudaArithmetic::sub(NumModel& a, NumModel& b, NumModel& res, int options)
    {
        const int64_t* da = num(a).d;
        const int64_t* db = num(b).d;
        CudaNum& r = prepare(res);
        check(dwt_engine_combine(state().engine(), r.d, 1, da, -1, db, 0));
    }

    void CudaArithmetic::neg(NumModel& a, NumModel& res)
    {
        const int64_t* d = num(a).d;
        CudaNum& r = prepare(res);
        check(dwt_engine_combine(state().engine(), r.d, -1, d, 0, nullptr, 0));
    }

    void CudaArithmetic::mul(NumModel& a, int32_t b, NumModel& res)
    {
        const int64_t* d = num(a).d;
        CudaNum& r = prepare(res);
        check(dwt_engine_combine(state().engine(), r.d, b, d, 0, nullptr, 0));
    }

    void CudaArithmetic::mul(NumModel& a, NumModel& b, NumModel& res, int options)
    {
        if (state()._careful_count > 0)
        {
            state()._careful_count--;
            mul_internal(a, b, res, options, true, -1);
        }
        else
            mul_internal(a, b, res, options, false, -1);
    }

    void CudaArithmetic::mul_internal(NumModel& a, NumModel& b, NumModel& res, int options, bool careful, int op)
    {
        CudaState& st = state();
        DwtEngine* e = st.engine();
        CudaNum& na = num(a);
        CudaNum& nb = num(b);
        bool square = &na == &nb;

        // ((a*b) [+addin]) [*mulby] [+postaddin], the constants of DwtRefArithmetic::apply_constants.
        int64_t mulby = (options & ModelFlags::CONST_MULBY) && st.const_mulby() != 0 ? st.const_mulby() : 1;
        int64_t addin = (options & ModelFlags::CONST_ADDIN) ? st.const_addin() : 0;
        int64_t postaddin = (options & ModelFlags::CONST_ADDIN) ? st.const_postaddin() : 0;

        if (!careful)
        {
            void* s0 = st.scratch_fft(0);
            void* s1 = st.scratch_fft(1);
            void* fa = na.f;
            void* fb = nb.f;
            if (!na.fft)
            {
                if (options & ModelFlags::ARG1_TRANSFORM)
                {
                    ensure_fft(na);
                    fa = na.f;
                }
                else
                    fa = s0;
                check(dwt_engine_forward(e, na.d, fa));
                st._fft_count++;
                if (fa == na.f)
                    na.fft = true;
            }
            if (square)
                fb = fa;
            else if (!nb.fft)
            {
                if (options & ModelFlags::ARG2_TRANSFORM)
                {
                    ensure_fft(nb);
                    fb = nb.f;
                }
                else
                    fb = s1;
                check(dwt_engine_forward(e, nb.d, fb));
                st._fft_count++;
                if (fb == nb.f)
                    nb.fft = true;
            }
            // The product goes to s0, which is fa or unused; cached transforms are preserved.
            check(dwt_engine_pointwise(e, fa, fb, s0));
            CudaNum& r = prepare(res);
            check(dwt_engine_mul_carry(e, s0, r.d, mulby, addin, postaddin, 0, op));
            st._fft_count++;
        }
        else
        {
            // Split d = h*S + l, transform the halves, round hh, hl + lh and ll separately.
            int64_t S = st._careful_split;
            void* ha = st.scratch_fft(0);
            void* la = st.scratch_fft(1);
            void* hb = st.scratch_fft(2);
            void* lb = st.scratch_fft(3);
            check(dwt_engine_forward_split(e, na.d, S, ha, la));
            st._fft_count += 2;
            if (square)
                check(dwt_engine_pointwise_split(e, ha, la, ha, la, ha, la, hb));
            else
            {
                check(dwt_engine_forward_split(e, nb.d, S, hb, lb));
                st._fft_count += 2;
                check(dwt_engine_pointwise_split(e, ha, la, hb, lb, ha, la, hb));
            }
            int64_t* Z = st.scratch_digits();
            check(dwt_engine_inverse_round(e, ha, Z, 0));
            check(dwt_engine_inverse_round(e, la, Z, S));
            check(dwt_engine_inverse_round(e, hb, Z, S));
            st._fft_count += 3;
            CudaNum& r = prepare(res);
            check(dwt_engine_carry(e, Z, r.d, mulby, addin, postaddin, 1, op));
        }
    }

    void CarefulCudaArithmetic::mul(NumModel& a, NumModel& b, NumModel& res, int options)
    {
        mul_internal(a, b, res, options, true, -1);
    }

    // Reliable

    void ReliableCudaArithmetic::mul(NumModel& a, NumModel& b, NumModel& res, int options)
    {
        bool careful = _suspect_ops.count(_op) != 0;
        if (!careful && state()._careful_count > 0)
        {
            state()._careful_count--;
            careful = true;
        }
        // A suspect op runs carefully with all its options.
        mul_internal(a, b, res, options, careful, _op);
        _op++;
    }

    void ReliableCudaArithmetic::reset()
    {
        Reliable::reset();
        state().clear_errors();
    }

    void ReliableCudaArithmetic::check()
    {
        DwtEngineErrors record;
        state().read_errors(record);
        // A careful op over the threshold, a normal op over the hard limit or many suspect ops
        // in one window mean the length is too small: restarting at it would replay one op at a time.
        if (record.careful_failed || record.max_err > CudaState::HARD_ROUNDOFF || record.bad_op_count > DWT_ENGINE_MAX_BAD_OPS)
            _failure_flag = true;
        else if (record.bad_op_count > 0)
        {
            for (int i = 0; i < record.bad_op_count; i++)
                _suspect_ops.insert(record.bad_ops[i]);
            _restart_flag = true;
        }
        state().clear_errors();
    }

    void ReliableCudaArithmetic::restart(int op)
    {
        Reliable::restart(op);
        state().clear_errors();
    }
#endif
}
