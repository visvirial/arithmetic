
#include <stdlib.h>
#include <stdio.h>
#include <algorithm>
#include <cmath>
#include "arith_dwtref.h"

namespace arithmetic
{
#ifdef ARITH_DWT_REF
    bool dwtrefInit()
    {
        Arithmetic::arithmetics().emplace_back(new ArithmeticDwtRef());
        return true;
    }
    bool dwtrefInited = dwtrefInit();

    namespace
    {
        typedef std::complex<double> cplx;

        // Plain complex product, without the NaN/Inf recovery of operator*.
        inline cplx cmul(const cplx& a, const cplx& b)
        {
            return cplx(a.real()*b.real() - a.imag()*b.imag(), a.real()*b.imag() + a.imag()*b.real());
        }
    }

    ModelState* ArithmeticDwtRef::create_state()
    {
        return new DwtRefState(this);
    }

    // FFT

    void DwtRefFFT::init(int size)
    {
        _size = size;
        _factors.clear();
        int m = size;
        for (int p : { 5, 3, 2 })
            while (m%p == 0)
            {
                _factors.push_back(p);
                m /= p;
            }
        if (m != 1)
            throw ArithmeticException("dwtref: unsupported FFT length.");
        std::vector<DwtDD> cs, sn;
        DwtLayout::unit_roots(2, size, size, cs, sn);
        _roots.resize(size);
        for (int t = 0; t < size; t++)
            _roots[t] = cplx(cs[t].to_double(), -sn[t].to_double());
        _scratch.resize(size);
    }

    void DwtRefFFT::transform(std::vector<cplx>& a, bool inverse)
    {
        _scratch.resize(_size);
        pass(a.data(), 1, _scratch.data(), _size, 0, inverse);
        a.swap(_scratch);
    }

    // Recursive decimation in time: out[0..n) = DFT of in[0], in[istride], ...
    void DwtRefFFT::pass(const cplx* in, int istride, cplx* out, int n, int fi, bool inverse)
    {
        if (n == 1)
        {
            out[0] = in[0];
            return;
        }
        int p = _factors[fi];
        int m = n/p;
        for (int r = 0; r < p; r++)
            pass(in + r*istride, istride*p, out + r*m, m, fi + 1, inverse);
        int rstride = _size/n;
        int pstride = _size/p;
        cplx t[5];
        cplx y[5];
        for (int k = 0; k < m; k++)
        {
            for (int r = 0; r < p; r++)
            {
                cplx w = _roots[r*k*rstride];
                t[r] = cmul(out[r*m + k], inverse ? std::conj(w) : w);
            }
            for (int q = 0; q < p; q++)
            {
                cplx s = t[0];
                for (int r = 1; r < p; r++)
                {
                    cplx w = _roots[((r*q)%p)*pstride];
                    s += cmul(t[r], inverse ? std::conj(w) : w);
                }
                y[q] = s;
            }
            for (int q = 0; q < p; q++)
                out[k + q*m] = y[q];
        }
    }

    // Engine

    void DwtRefEngine::init(const DwtLayout& layout)
    {
        _L = layout.L();
        _negacyclic = layout.c() > 0;
        int size = _negacyclic ? _L/2 : _L;
        _fft.init(size);
        const std::vector<DwtDD>& a = layout.weights();
        DwtDD dk((double)layout.k());
        DwtDD dsize((double)size);
        _out_scale.resize(_L);
        for (int j = 0; j < _L; j++)
            _out_scale[j] = (dk/(dsize*a[j])).to_double();
        _in_weight0.resize(size);
        if (_negacyclic)
        {
            // Right-angle transform: u_j = (a_j*d_j + i*a_{j+H}*d_{j+H})*theta^j, theta = e^(i*pi/L).
            int H = size;
            std::vector<DwtDD> cs, sn;
            DwtLayout::unit_roots(1, _L, H, cs, sn);
            _in_weight1.resize(H);
            _out_twist.resize(H);
            for (int j = 0; j < H; j++)
            {
                _in_weight0[j] = cplx((a[j]*cs[j]).to_double(), (a[j]*sn[j]).to_double());
                _in_weight1[j] = cplx(-(a[j + H]*sn[j]).to_double(), (a[j + H]*cs[j]).to_double());
                _out_twist[j] = cplx(cs[j].to_double(), -sn[j].to_double());
            }
        }
        else
        {
            _in_weight1.clear();
            _out_twist.clear();
            for (int j = 0; j < _L; j++)
                _in_weight0[j] = cplx(a[j].to_double(), 0);
        }
    }

    void DwtRefEngine::done()
    {
        _L = 0;
        _in_weight0.clear();
        _in_weight1.clear();
        _out_twist.clear();
        _out_scale.clear();
    }

    void DwtRefEngine::forward(const int64_t* d, std::vector<cplx>& res)
    {
        int size = _fft.size();
        res.resize(size);
        if (_negacyclic)
            for (int j = 0; j < size; j++)
                res[j] = (double)d[j]*_in_weight0[j] + (double)d[j + size]*_in_weight1[j];
        else
            for (int j = 0; j < size; j++)
                res[j] = cplx((double)d[j]*_in_weight0[j].real(), 0);
        _fft.forward(res);
    }

    double DwtRefEngine::inverse_round(std::vector<cplx>& f, int64_t* Z)
    {
        int size = _fft.size();
        _fft.inverse(f);
        double max_err = 0;
        auto round = [&](double val, int64_t& res)
        {
            if (!(std::abs(val) < 4e18))
            {
                max_err = 1.0;
                res = 0;
                return;
            }
            double r = std::nearbyint(val);
            double err = std::abs(val - r);
            if (err > max_err)
                max_err = err;
            res = (int64_t)r;
        };
        if (_negacyclic)
            for (int j = 0; j < size; j++)
            {
                cplx v = cmul(f[j], _out_twist[j]);
                round(v.real()*_out_scale[j], Z[j]);
                round(v.imag()*_out_scale[j + size], Z[j + size]);
            }
        else
            for (int j = 0; j < size; j++)
                round(f[j].real()*_out_scale[j], Z[j]);
        return max_err;
    }

    // State

    DwtRefState::~DwtRefState()
    {
        done();
    }

    ModelArithmetic* DwtRefState::create_arithmetic()
    {
        return new DwtRefArithmetic(this);
    }

    ModelArithmetic* DwtRefState::create_careful_arithmetic()
    {
        return new CarefulDwtRefArithmetic(this);
    }

    ModelArithmetic* DwtRefState::create_reliable_arithmetic()
    {
        return new ReliableDwtRefArithmetic(this);
    }

    void DwtRefState::setup(uint64_t k, uint64_t b, uint64_t n, int64_t c)
    {
        if (arithmetic()->force_mod_type != ModType::Default)
            throw ArithmeticException("dwtref: forced mod type not supported.");
        _N.reset();
        _layout.done();
        _engine.done();
        while (!_pool.empty())
            _pool.pop();

        int L = DwtLayout::select_length(k, b, n, c, arithmetic()->next_transform, arithmetic()->safety_margin);
        _layout.init(k, b, n, c, L);
        _engine.init(_layout);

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

        _N.reset(new Giant(std::move(g)));
        _fingerprint = N()%3417905339UL;
        _predicted_roundoff = DwtLayout::predict_roundoff(k, b, n, c, L);
        char buf[200];
        snprintf(buf, sizeof(buf), "DWT reference (CPU), %s transform length %d, predicted max roundoff %.3g", c > 0 ? "negacyclic" : "cyclic", L, _predicted_roundoff*DwtLayout::TAIL_FACTOR);
        _description = buf;
        _transform_length = L;
        _errors.clear();
        _careful_count = 0;
        _const_addin = 0;
        _const_mulby = 1;
        _const_postaddin = 0;
    }

    void DwtRefState::setup(const Giant& g)
    {
        throw ArithmeticException("dwtref: generic modulus not supported.");
    }

    void DwtRefState::done()
    {
        ModelState::done();
        _layout.done();
        _engine.done();
        while (!_pool.empty())
            _pool.pop();
        _description.clear();
        _transform_length = 0;
        _errors.clear();
        _careful_count = 0;
    }

    bool DwtRefState::is_near_transform_limit(double pct)
    {
        return _predicted_roundoff*DwtLayout::TAIL_FACTOR > DwtLayout::MAX_ROUNDOFF*(1 - pct/100);
    }

    void DwtRefState::check_errors()
    {
        double err = std::max(_errors.max_err, _errors.careful_max_err);
        if (err > HARD_ROUNDOFF)
        {
            _errors.clear();
            throw ArithmeticException("dwtref: roundoff " + std::to_string(err) + " exceeds the limit.");
        }
    }

    // Arithmetic

    DwtRefArithmetic::DwtRefArithmetic(DwtRefState* state) : ModelArithmetic(state)
    {
        _careful = new CarefulDwtRefArithmetic(state);
    }

    DwtRefArithmetic::~DwtRefArithmetic()
    {
        if (_careful != nullptr && (DwtRefArithmetic*)_careful != this)
        {
            delete _careful;
            _careful = nullptr;
        }
    }

    ModelArithmetic* DwtRefArithmetic::carefully()
    {
        return _careful;
    }

    void DwtRefArithmetic::alloc(NumModel& a)
    {
        DwtRefNum* x;
        if (state()._pool.empty())
            x = new DwtRefNum();
        else
        {
            x = state()._pool.top().release();
            state()._pool.pop();
        }
        x->d.assign(state().layout().L(), 0);
        x->fft = false;
        set_num(x, a);
    }

    void DwtRefArithmetic::free(NumModel& a)
    {
        if (!a.empty())
            state()._pool.emplace(&num(a));
        set_num(nullptr, a);
    }

    void DwtRefArithmetic::copy(const NumModel& a, NumModel& res)
    {
        if (&a == &res)
            return;
        if (res.empty())
            res.arithmetic().alloc(res);
        num(res) = num(a);
    }

    void DwtRefArithmetic::move(NumModel&& a, NumModel& res)
    {
        if (&a == &res)
            return;
        if (!res.empty())
            free(res);
        set_num(&num(a), res);
        set_num(nullptr, a);
    }

    DwtRefNum& DwtRefArithmetic::prepare(NumModel& res)
    {
        DwtRefNum& r = num(res);
        r.fft = false;
        r.d.resize(state().layout().L());
        return r;
    }

    void DwtRefArithmetic::init(int32_t a, NumModel& res)
    {
        DwtRefNum& r = prepare(res);
        std::fill(r.d.begin(), r.d.end(), 0);
        state().layout().add_constant(a, r.d.data());
        state().layout().normalize(r.d.data());
    }

    void DwtRefArithmetic::init(const std::string& a, NumModel& res)
    {
        Giant g;
        g = a;
        init(g, res);
    }

    void DwtRefArithmetic::init(const Giant& a, NumModel& res)
    {
        DwtRefNum& r = prepare(res);
        state().layout().residue_to_digits(a, r.d.data());
    }

    void DwtRefArithmetic::init(const SerializedModel& a, NumModel& res)
    {
        if (a.empty())
        {
            init(0, res);
            return;
        }
        DwtRefNum& r = prepare(res);
        state().layout().deserialize(a.data(), a.size(), r.d.data());
    }

    std::string DwtRefArithmetic::to_string(const NumModel& a)
    {
        Giant g;
        to_Giant(a, g);
        return g.to_string();
    }

    void DwtRefArithmetic::to_Giant(const NumModel& a, Giant& res)
    {
        state().check_errors();
        state().layout().digits_to_residue(num(a).d.data(), res);
        if (N() <= res)
            res %= N();
    }

    void DwtRefArithmetic::serialize(const NumModel& a, std::vector<uint32_t>& res)
    {
        state().check_errors();
        state().layout().serialize(num(a).d.data(), res);
    }

    void DwtRefArithmetic::transform(NumModel& a, NumModel& res)
    {
        copy(a, res);
        DwtRefNum& r = num(res);
        if (r.fft)
            return;
        state().engine().forward(r.d.data(), r.f);
        r.fft = true;
        state()._fft_count++;
    }

    void DwtRefArithmetic::untransform(NumModel& a, NumModel& res)
    {
        copy(a, res);
        num(res).fft = false;
    }

    int DwtRefArithmetic::cmp(const NumModel& a, const NumModel& b)
    {
        if (&a == &b)
            return 0;
        Giant ga, gb;
        to_Giant(a, ga);
        to_Giant(b, gb);
        return ga.arithmetic().cmp(ga, gb);
    }

    int DwtRefArithmetic::cmp(const NumModel& a, int32_t b)
    {
        Giant ga;
        to_Giant(a, ga);
        if (b >= 0)
            return ga.arithmetic().cmp(ga, b);
        else
            return ga.arithmetic().cmp(ga, N() + b);
    }

    int DwtRefArithmetic::cmp(const NumModel& a, const Giant& b)
    {
        Giant ga;
        to_Giant(a, ga);
        return ga.arithmetic().cmp(ga, b);
    }

    // Operations

    void DwtRefArithmetic::add(NumModel& a, int32_t b, NumModel& res)
    {
        copy(a, res);
        DwtRefNum& r = prepare(res);
        state().layout().add_constant(b, r.d.data());
        state().layout().normalize(r.d.data());
    }

    void DwtRefArithmetic::add(NumModel& a, NumModel& b, NumModel& res, int options)
    {
        DwtRefNum& na = num(a);
        DwtRefNum& nb = num(b);
        DwtRefNum& r = prepare(res);
        for (size_t j = 0; j < r.d.size(); j++)
            r.d[j] = na.d[j] + nb.d[j];
        state().layout().normalize(r.d.data());
    }

    void DwtRefArithmetic::sub(NumModel& a, int32_t b, NumModel& res)
    {
        copy(a, res);
        DwtRefNum& r = prepare(res);
        state().layout().add_constant(-(int64_t)b, r.d.data());
        state().layout().normalize(r.d.data());
    }

    void DwtRefArithmetic::sub(NumModel& a, NumModel& b, NumModel& res, int options)
    {
        DwtRefNum& na = num(a);
        DwtRefNum& nb = num(b);
        DwtRefNum& r = prepare(res);
        for (size_t j = 0; j < r.d.size(); j++)
            r.d[j] = na.d[j] - nb.d[j];
        state().layout().normalize(r.d.data());
    }

    void DwtRefArithmetic::neg(NumModel& a, NumModel& res)
    {
        DwtRefNum& na = num(a);
        DwtRefNum& r = prepare(res);
        for (size_t j = 0; j < r.d.size(); j++)
            r.d[j] = -na.d[j];
        state().layout().normalize(r.d.data());
    }

    void DwtRefArithmetic::mul(NumModel& a, int32_t b, NumModel& res)
    {
        DwtRefNum& na = num(a);
        DwtRefNum& r = prepare(res);
        for (size_t j = 0; j < r.d.size(); j++)
            r.d[j] = na.d[j]*b;
        state().layout().normalize(r.d.data());
    }

    void DwtRefArithmetic::mul(NumModel& a, NumModel& b, NumModel& res, int options)
    {
        if (state()._careful_count > 0)
        {
            state()._careful_count--;
            mul_internal(a, b, res, options, true, -1);
        }
        else
            mul_internal(a, b, res, options, false, -1);
    }

    double DwtRefArithmetic::mul_internal(NumModel& a, NumModel& b, NumModel& res, int options, bool careful, int op)
    {
        DwtRefState& st = state();
        DwtRefEngine& engine = st.engine();
        int L = st.layout().L();
        DwtRefNum& na = num(a);
        DwtRefNum& nb = num(b);
        bool square = &na == &nb;
        std::vector<int64_t> Z(L);
        double err;

        if (!careful)
        {
            std::vector<cplx> tmp_a, tmp_b;
            std::vector<cplx>* fa = &na.f;
            std::vector<cplx>* fb = &nb.f;
            if (!na.fft)
            {
                if (!(options & ModelFlags::ARG1_TRANSFORM))
                    fa = &tmp_a;
                engine.forward(na.d.data(), *fa);
                st._fft_count++;
                if (fa == &na.f)
                    na.fft = true;
            }
            if (square)
                fb = fa;
            else if (!nb.fft)
            {
                if (!(options & ModelFlags::ARG2_TRANSFORM))
                    fb = &tmp_b;
                engine.forward(nb.d.data(), *fb);
                st._fft_count++;
                if (fb == &nb.f)
                    nb.fft = true;
            }
            std::vector<cplx> prod(fa->size());
            for (size_t j = 0; j < prod.size(); j++)
                prod[j] = cmul((*fa)[j], (*fb)[j]);
            err = engine.inverse_round(prod, Z.data());
            st._fft_count++;
        }
        else
        {
            // Split d = h*S + l, transform the halves, round hh, hl + lh and ll separately.
            int64_t max_digit = 1;
            for (int j = 0; j < L; j++)
                max_digit = std::max(max_digit, std::max(std::abs(na.d[j]), std::abs(nb.d[j])));
            int bits = 0;
            while ((1LL << bits) <= max_digit)
                bits++;
            int64_t S = 1LL << ((bits + 1)/2);
            auto split = [&](const std::vector<int64_t>& d, std::vector<cplx>& fh, std::vector<cplx>& fl)
            {
                std::vector<int64_t> h(L), l(L);
                for (int j = 0; j < L; j++)
                {
                    int64_t x = d[j] + S/2;
                    h[j] = x >= 0 ? x/S : -((S - 1 - x)/S);
                    l[j] = d[j] - h[j]*S;
                }
                engine.forward(h.data(), fh);
                engine.forward(l.data(), fl);
                st._fft_count += 2;
            };
            std::vector<cplx> ha, la, hb, lb;
            split(na.d, ha, la);
            if (!square)
                split(nb.d, hb, lb);
            std::vector<cplx>& hb_ = square ? ha : hb;
            std::vector<cplx>& lb_ = square ? la : lb;
            size_t size = ha.size();
            std::vector<cplx> hh(size), hl(size), ll(size);
            for (size_t j = 0; j < size; j++)
            {
                hh[j] = cmul(ha[j], hb_[j]);
                hl[j] = cmul(ha[j], lb_[j]) + cmul(la[j], hb_[j]);
                ll[j] = cmul(la[j], lb_[j]);
            }
            std::vector<int64_t> Zhl(L), Zll(L);
            err = engine.inverse_round(hh, Z.data());
            err = std::max(err, engine.inverse_round(hl, Zhl.data()));
            err = std::max(err, engine.inverse_round(ll, Zll.data()));
            st._fft_count += 3;
            for (int j = 0; j < L; j++)
                Z[j] = (Z[j]*S + Zhl[j])*S + Zll[j];
        }

        DwtErrorRecord& record = st.error_record();
        if (careful)
        {
            record.careful_max_err = std::max(record.careful_max_err, err);
            if (err > DwtRefState::SUSPECT_ROUNDOFF)
                record.careful_failed = true;
        }
        else
        {
            record.max_err = std::max(record.max_err, err);
            if (op >= 0 && err > DwtRefState::SUSPECT_ROUNDOFF)
            {
                if (record.bad_op_count < DwtErrorRecord::MAX_BAD_OPS)
                    record.bad_ops[record.bad_op_count] = op;
                record.bad_op_count++;
            }
        }

        DwtRefNum& r = num(res);
        r.d.swap(Z);
        r.fft = false;
        apply_constants(r.d.data(), options);
        return err;
    }

    // ((a*b) [+addin]) [*mulby] [+postaddin], the order of GMPModelArithmetic.
    void DwtRefArithmetic::apply_constants(int64_t* Z, int options)
    {
        DwtRefState& st = state();
        DwtLayout& layout = st.layout();
        if ((options & ModelFlags::CONST_ADDIN) && st.const_addin() != 0)
            layout.add_constant(st.const_addin(), Z);
        layout.normalize(Z);
        if ((options & ModelFlags::CONST_MULBY) && st.const_mulby() != 0 && st.const_mulby() != 1)
        {
            int64_t m = st.const_mulby();
            for (int j = 0; j < layout.L(); j++)
                Z[j] *= m;
            layout.normalize(Z);
        }
        if ((options & ModelFlags::CONST_ADDIN) && st.const_postaddin() != 0)
        {
            layout.add_constant(st.const_postaddin(), Z);
            layout.normalize(Z);
        }
    }

    void CarefulDwtRefArithmetic::mul(NumModel& a, NumModel& b, NumModel& res, int options)
    {
        mul_internal(a, b, res, options, true, -1);
    }

    // Reliable

    void ReliableDwtRefArithmetic::mul(NumModel& a, NumModel& b, NumModel& res, int options)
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

    void ReliableDwtRefArithmetic::reset()
    {
        Reliable::reset();
        state().error_record().clear();
    }

    void ReliableDwtRefArithmetic::check()
    {
        DwtErrorRecord& record = state().error_record();
        // A careful op over the threshold, a normal op over the hard limit or many suspect ops
        // in one window mean the length is too small: restarting at it would replay one op at a time.
        if (record.careful_failed || record.max_err > DwtRefState::HARD_ROUNDOFF || record.bad_op_count > DwtErrorRecord::MAX_BAD_OPS)
            _failure_flag = true;
        else if (record.bad_op_count > 0)
        {
            for (int i = 0; i < record.bad_op_count; i++)
                _suspect_ops.insert(record.bad_ops[i]);
            _restart_flag = true;
        }
        record.clear();
    }

    void ReliableDwtRefArithmetic::restart(int op)
    {
        Reliable::restart(op);
        state().error_record().clear();
    }
#endif
}
