
#include <algorithm>
#include <cstring>
#include <climits>
#include <map>
#include <gmp.h>
#include "exception.h"
#include "dwt_layout.h"

namespace arithmetic
{
    namespace
    {
        const uint8_t SERIALIZE_FLAG_IRRATIONAL = 1;
        const uint8_t SERIALIZE_FLAG_GENERALMOD = 2;
        const uint8_t SERIALIZE_FLAG_MMGW_MOD = 4;
        const int SERIALIZE_HEADER_SIZE = 6;

        const DwtDD DD_PI(3.141592653589793116e+00, 1.224646799147353207e-16);

        struct Mpz
        {
            mpz_t v;
            Mpz() { mpz_init(v); }
            ~Mpz() { mpz_clear(v); }
            Mpz(const Mpz&) = delete;
            Mpz& operator = (const Mpz&) = delete;
        };

        void giant_to_mpz(const Giant& a, mpz_t res)
        {
            mpz_import(res, (size_t)a.size(), -1, sizeof(uint32_t), 0, 0, a.data());
            if (a.arithmetic().cmp(a, (int32_t)0) < 0)
                mpz_neg(res, res);
        }

        void mpz_to_giant(const mpz_t a, Giant& res)
        {
            size_t count = (mpz_sizeinbase(a, 2) + 31)/32;
            std::vector<uint32_t> data(count + 1);
            mpz_export(data.data(), &count, -1, sizeof(uint32_t), 0, 0, a);
            res.arithmetic().init(data.data(), (int)count, res);
            if (mpz_sgn(a) < 0)
                res.arithmetic().neg(res, res);
        }

        int64_t floor_div(int64_t a, int64_t b)
        {
            int64_t q = a/b;
            if (a%b < 0)
                q--;
            return q;
        }

        // b^e, or 0 if it does not fit below limit.
        uint64_t power_below(uint64_t b, uint64_t e, uint64_t limit)
        {
            uint64_t res = 1;
            for (uint64_t i = 0; i < e; i++)
            {
                if (res > limit/b)
                    return 0;
                res *= b;
            }
            return res < limit ? res : 0;
        }

        DwtDD dd_pow(DwtDD x, uint64_t e)
        {
            DwtDD res(1.0);
            while (e > 0)
            {
                if (e & 1)
                    res = res*x;
                x = x*x;
                e >>= 1;
            }
            return res;
        }

        // Root x = (a/b)^(1/L) by Newton iteration in double-double.
        DwtDD dd_root(uint64_t a, uint64_t b, int L)
        {
            if (a == b)
                return DwtDD(1.0);
            DwtDD x(std::pow((double)a/(double)b, 1.0/L));
            DwtDD da((double)a);
            DwtDD db((double)b);
            DwtDD dL((double)L);
            for (int i = 0; i < 3; i++)
            {
                DwtDD p = dd_pow(x, L);
                x = x - x*(db*p - da)/(dL*db*p);
            }
            return x;
        }

        // sin(pi*num/den), cos(pi*num/den).
        void dd_sincospi(int64_t num, int64_t den, DwtDD& s, DwtDD& c)
        {
            num %= 2*den;
            if (num < 0)
                num += 2*den;
            bool neg_s = false;
            bool neg_c = false;
            bool swap = false;
            if (num >= den)
            {
                num -= den;
                neg_s = !neg_s;
                neg_c = !neg_c;
            }
            if (2*num > den)
            {
                num = den - num;
                neg_c = !neg_c;
            }
            if (4*num > den)
            {
                num = den - 2*num;
                den = 2*den;
                swap = true;
            }
            DwtDD theta = DD_PI*DwtDD::from_int(num)/DwtDD::from_int(den);
            DwtDD t2 = theta*theta;
            DwtDD s0 = theta;
            DwtDD term = theta;
            for (int m = 1; m < 40 && std::abs(term.hi) > 1e-40; m++)
            {
                term = -term*t2/DwtDD((double)((2*m)*(2*m + 1)));
                s0 = s0 + term;
            }
            DwtDD c0(1.0);
            term = DwtDD(1.0);
            for (int m = 1; m < 40 && std::abs(term.hi) > 1e-40; m++)
            {
                term = -term*t2/DwtDD((double)((2*m - 1)*(2*m)));
                c0 = c0 + term;
            }
            s = swap ? c0 : s0;
            c = swap ? s0 : c0;
            if (neg_s)
                s = -s;
            if (neg_c)
                c = -c;
        }

        // x^t for t in [0, count), built from two tables of about sqrt(count) entries.
        void dd_power_table(DwtDD x, int count, std::vector<DwtDD>& res)
        {
            int T = 1;
            while ((int64_t)T*T < count)
                T++;
            std::vector<DwtDD> lo(T);
            lo[0] = DwtDD(1.0);
            for (int i = 1; i < T; i++)
                lo[i] = lo[i - 1]*x;
            DwtDD xT = dd_pow(x, T);
            res.resize(count);
            DwtDD hi(1.0);
            for (int u = 0; u*T < count; u++, hi = hi*xT)
                for (int i = 0; i < T && u*T + i < count; i++)
                    res[u*T + i] = hi*lo[i];
        }
    }

    struct DwtLayout::Impl
    {
        Mpz N0;
        Mpz kinv;
        std::map<uint64_t, std::unique_ptr<Mpz>> powers;

        const mpz_t& power(uint64_t b, uint64_t e)
        {
            auto it = powers.find(e);
            if (it == powers.end())
            {
                it = powers.emplace(e, std::unique_ptr<Mpz>(new Mpz())).first;
                mpz_ui_pow_ui(it->second->v, b, e);
            }
            return it->second->v;
        }

        // res = sum d_j*b^(e_j - e_lo), j in [lo, hi).
        void eval(uint64_t b, const int64_t* d, const uint64_t* e, int lo, int hi, mpz_t res)
        {
            if (hi - lo <= 16)
            {
                mpz_set_si(res, (long)d[hi - 1]);
                for (int j = hi - 2; j >= lo; j--)
                {
                    if (e[j + 1] != e[j])
                        mpz_mul(res, res, power(b, e[j + 1] - e[j]));
                    if (d[j] >= 0)
                        mpz_add_ui(res, res, (unsigned long)d[j]);
                    else
                        mpz_sub_ui(res, res, (unsigned long)(-d[j]));
                }
                return;
            }
            int mid = (lo + hi)/2;
            Mpz high;
            eval(b, d, e, lo, mid, res);
            eval(b, d, e, mid, hi, high.v);
            mpz_addmul(res, high.v, power(b, e[mid] - e[lo]));
        }

        // Digits d_j in [0, b^(e_{j+1} - e_j)) of a nonnegative V, the last one takes the rest.
        void split(uint64_t b, mpz_t V, const uint64_t* e, int lo, int hi, int64_t* d)
        {
            if (hi - lo <= 16)
            {
                Mpz r;
                for (int j = lo; j < hi - 1; j++)
                {
                    mpz_fdiv_qr(V, r.v, V, power(b, e[j + 1] - e[j]));
                    d[j] = (int64_t)mpz_get_si(r.v);
                }
                if (!mpz_fits_slong_p(V))
                    throw ArithmeticException("DWT: digit overflow.");
                d[hi - 1] = (int64_t)mpz_get_si(V);
                return;
            }
            int mid = (lo + hi)/2;
            Mpz low;
            mpz_fdiv_qr(V, low.v, V, power(b, e[mid] - e[lo]));
            split(b, low.v, e, lo, mid, d);
            split(b, V, e, mid, hi, d);
        }
    };

    DwtLayout::DwtLayout()
    {
    }

    DwtLayout::~DwtLayout()
    {
    }

    std::string DwtLayout::check_number(uint64_t k, uint64_t b, uint64_t n, int64_t c)
    {
        if (k < 1 || k >= (1ULL << 51))
            return "k out of range";
        if (b < 2 || b >= (1ULL << 32))
            return "b out of range";
        if (n < 1 || n >= (1ULL << 31))
            return "n out of range";
        uint64_t c_abs = (uint64_t)std::abs(c);
        if (c == 0 || c_abs >= (1ULL << 30))
            return "c out of range";
        uint64_t x = k, y = c_abs;
        while (y != 0)
        {
            uint64_t t = x%y;
            x = y;
            y = t;
        }
        if (x != 1)
            return "gcd(k, c) != 1";
        return "";
    }

    bool DwtLayout::is_valid_length(uint64_t k, uint64_t b, uint64_t n, int64_t c, int L)
    {
        if (L < 4 || (L & 1))
            return false;
        int m = L/2;
        while (m%2 == 0)
            m /= 2;
        while (m%3 == 0)
            m /= 3;
        while (m%5 == 0)
            m /= 5;
        if (m != 1)
            return false;
        // Every serialized word must fit 31 bits with the big word flag: |d| <= B/2 < 2^30.
        uint64_t w_max = (n + L - 1)/L;
        if (power_below(b, w_max, 1ULL << 31) == 0)
            return false;
        uint64_t w_top = n - (n*(L - 1) + L - 1)/L;
        uint64_t B_top = power_below(b, w_top, 1ULL << 31);
        if (B_top == 0 || k >= (1ULL << 31)/B_top)
            return false;
        return true;
    }

    double DwtLayout::predict_roundoff(uint64_t k, uint64_t b, uint64_t n, int64_t c, int L)
    {
        // Empirical model, made about 2x more conservative than the measurements it is fitted to.
        // The output scale k/a_m reaches k*max(k,|c|)/|c| and the weighted inputs reach |c|*B,
        // so the error grows like k*max(k,|c|). The spread of the fractional weights and the b^delta
        // factor of the products grow with b. Three fits, the largest one is used:
        // (1) the b=654 prototype measurements (section 5 of the design) and the classic b=2 limits;
        // (2) b=654 and b=65537 measured with the reference engine;
        // (3) the worst b=65537 lengths, where the error jumps once n/L > 1/2.
        double log2b = std::log2((double)b);
        double bpw = (double)n*log2b/L;
        double log2k = std::log2((double)k);
        double log2kc = std::max(log2k, std::log2((double)std::abs(c)));
        double common = 2*bpw + 0.95*(log2k + log2kc) + 0.5*std::log2((double)L);
        double log2err = std::max(std::max(common + 1.37*log2b - 50.4, common + 1.66*log2b - 53.1), common + 2*log2b - 56.0);
        return std::exp2(log2err);
    }

    int DwtLayout::select_length(uint64_t k, uint64_t b, uint64_t n, int64_t c, int skip, double safety_margin)
    {
        std::string error = check_number(k, b, n, c);
        if (!error.empty())
            throw ArithmeticException("DWT: " + error + ".");
        uint64_t max_L = std::max(4*n, (uint64_t)256);
        if (max_L > (1ULL << 30))
            max_L = 1ULL << 30;
        std::vector<uint64_t> candidates;
        for (uint64_t p2 = 2; p2 <= max_L; p2 *= 2)
            for (uint64_t p3 = p2; p3 <= max_L; p3 *= 3)
                for (uint64_t p5 = p3; p5 <= max_L; p5 *= 5)
                    candidates.push_back(p5);
        std::sort(candidates.begin(), candidates.end());
        double limit = (MAX_ROUNDOFF - safety_margin)/TAIL_FACTOR;
        for (uint64_t L : candidates)
        {
            if (!is_valid_length(k, b, n, c, (int)L))
                continue;
            if (predict_roundoff(k, b, n, c, (int)L) > limit)
                continue;
            if (skip == 0)
                return (int)L;
            skip--;
        }
        throw ArithmeticException("DWT: no transform length found.");
    }

    void DwtLayout::init(uint64_t k, uint64_t b, uint64_t n, int64_t c, int L)
    {
        std::string error = check_number(k, b, n, c);
        if (!error.empty())
            throw ArithmeticException("DWT: " + error + ".");
        if (!is_valid_length(k, b, n, c, L))
            throw ArithmeticException("DWT: invalid transform length.");
        done();
        _impl.reset(new Impl());
        _k = k;
        _b = b;
        _n = n;
        _c = c;
        _L = L;

        _e.resize(L + 1);
        _w.resize(L);
        _base.resize(L);
        for (int j = 0; j <= L; j++)
            _e[j] = (n*(uint64_t)j + L - 1)/L;
        _max_base = 0;
        for (int j = 0; j < L; j++)
        {
            _w[j] = (int)(_e[j + 1] - _e[j]);
            _base[j] = (int64_t)power_below(b, _w[j], 1ULL << 62);
            if (j == L - 1)
                _base[j] *= (int64_t)k;
            _max_base = std::max(_max_base, _base[j]);
        }

        // N0 = k*b^n + c, k^-1 mod N0.
        mpz_t& N0 = _impl->N0.v;
        mpz_ui_pow_ui(N0, b, n);
        mpz_mul_ui(N0, N0, (unsigned long)k);
        if (c > 0)
            mpz_add_ui(N0, N0, (unsigned long)c);
        else
            mpz_sub_ui(N0, N0, (unsigned long)(-c));
        mpz_to_giant(N0, _N0);
        mpz_set_ui(_impl->kinv.v, (unsigned long)k);
        if (mpz_invert(_impl->kinv.v, _impl->kinv.v, N0) == 0)
            throw ArithmeticException("DWT: k is not invertible.");

        // a_j = b^(t_j/L) * (|c|/k)^(j/L), t_j = e_j*L - n*j in [0, L).
        std::vector<DwtDD> b_powers, r_powers;
        dd_power_table(dd_root(b, 1, L), L, b_powers);
        dd_power_table(dd_root((uint64_t)std::abs(c), k, L), L, r_powers);
        _weights.resize(L);
        for (int j = 0; j < L; j++)
            _weights[j] = b_powers[_e[j]*L - n*j]*r_powers[j];

        _rep_one.clear();
        if (std::abs(c) != 1)
        {
            Mpz V;
            mpz_set(V.v, _impl->kinv.v);
            _rep_one.resize(L);
            _impl->split(b, V.v, _e.data(), 0, L, _rep_one.data());
            normalize(_rep_one.data());
        }
    }

    void DwtLayout::done()
    {
        _impl.reset();
        _L = 0;
        _e.clear();
        _w.clear();
        _base.clear();
        _weights.clear();
        _rep_one.clear();
    }

    void DwtLayout::unit_roots(int64_t mult, int64_t den, int count, std::vector<DwtDD>& cs, std::vector<DwtDD>& sn)
    {
        int T = 1;
        while ((int64_t)T*T < count)
            T++;
        std::vector<DwtDD> lo_c(T), lo_s(T);
        for (int i = 0; i < T; i++)
            dd_sincospi(mult*i, den, lo_s[i], lo_c[i]);
        cs.resize(count);
        sn.resize(count);
        for (int u = 0; u*T < count; u++)
        {
            DwtDD hi_c, hi_s;
            dd_sincospi(mult*u*(int64_t)T, den, hi_s, hi_c);
            for (int i = 0; i < T && u*T + i < count; i++)
            {
                cs[u*T + i] = hi_c*lo_c[i] - hi_s*lo_s[i];
                sn[u*T + i] = hi_s*lo_c[i] + hi_c*lo_s[i];
            }
        }
    }

    void DwtLayout::normalize(int64_t* d) const
    {
        int64_t wrap = 0; // pending carry out of the top word, in units of k*b^n == -c
        int64_t wrap_max = (INT64_MAX/4)/std::abs(_c);
        for (int pass = 0; ; pass++)
        {
            if (pass > 100)
                throw ArithmeticException("DWT: normalization does not converge.");
            int64_t q = wrap > wrap_max ? wrap_max : wrap < -wrap_max ? -wrap_max : wrap;
            wrap -= q;
            int64_t carry = -_c*q;
            for (int j = 0; j < _L; j++)
            {
                if (pass > 0 && carry == 0)
                    break;
                int64_t B = _base[j];
                int64_t X = d[j] + carry;
                carry = floor_div(X + B/2, B);
                d[j] = X - carry*B;
            }
            wrap += carry;
            if (wrap == 0)
                break;
        }
    }

    void DwtLayout::add_constant(int64_t s, int64_t* d) const
    {
        if (s == 0)
            return;
        if (std::abs(_c) == 1)
            d[_L - 1] += -_c*s*(_base[_L - 1]/(int64_t)_k); // k^-1 == -c*b^n
        else
            for (int j = 0; j < _L; j++)
                d[j] += s*_rep_one[j];
    }

    void DwtLayout::digits_to_value(const int64_t* d, Giant& V) const
    {
        Mpz r;
        _impl->eval(_b, d, _e.data(), 0, _L, r.v);
        mpz_to_giant(r.v, V);
    }

    void DwtLayout::value_to_digits(const Giant& V, int64_t* d) const
    {
        Mpz r;
        giant_to_mpz(V, r.v);
        mpz_mod(r.v, r.v, _impl->N0.v);
        _impl->split(_b, r.v, _e.data(), 0, _L, d);
        normalize(d);
    }

    void DwtLayout::digits_to_residue(const int64_t* d, Giant& x) const
    {
        Mpz r;
        _impl->eval(_b, d, _e.data(), 0, _L, r.v);
        mpz_mul_ui(r.v, r.v, (unsigned long)_k);
        mpz_mod(r.v, r.v, _impl->N0.v);
        mpz_to_giant(r.v, x);
    }

    void DwtLayout::residue_to_digits(const Giant& x, int64_t* d) const
    {
        Mpz r;
        giant_to_mpz(x, r.v);
        mpz_mod(r.v, r.v, _impl->N0.v);
        mpz_mul(r.v, r.v, _impl->kinv.v);
        mpz_mod(r.v, r.v, _impl->N0.v);
        _impl->split(_b, r.v, _e.data(), 0, _L, d);
        normalize(d);
    }

    void DwtLayout::serialize(const int64_t* d, std::vector<uint32_t>& res) const
    {
        res.assign(SERIALIZE_HEADER_SIZE + _L, 0);
        bool irrational = !is_rational();
        for (int j = 0; j < _L; j++)
        {
            if (d[j] >= (1LL << 30) || d[j] < -(1LL << 30))
                throw ArithmeticException("DWT: can't serialize unnormalized data.");
            uint32_t val = (uint32_t)(int32_t)d[j];
            if (irrational)
                val = (val << 1) | (is_big_word(j) ? 1 : 0);
            res[SERIALIZE_HEADER_SIZE + j] = val;
        }
        uint8_t* header = (uint8_t*)res.data();
        if (irrational)
            header[0] |= SERIALIZE_FLAG_IRRATIONAL;
        header[1] = (uint8_t)small_width();
        res[1] = (uint32_t)_b;
        res[2] = (uint32_t)_L;
        res[3] = (uint32_t)_L;
        uint64_t k = _k;
        memcpy(res.data() + 4, &k, sizeof(uint64_t));
    }

    void DwtLayout::deserialize(const uint32_t* data, size_t size, int64_t* d) const
    {
        if (size < SERIALIZE_HEADER_SIZE || data[2] == 0)
            throw ArithmeticException("DWT: can't deserialize, invalid header.");
        const uint8_t* header = (const uint8_t*)data;
        bool irrational = (header[0] & SERIALIZE_FLAG_IRRATIONAL) != 0;
        bool general_mod = (header[0] & SERIALIZE_FLAG_GENERALMOD) != 0;
        uint32_t limit = data[3];
        uint64_t k;
        memcpy(&k, data + 4, sizeof(uint64_t));
        if ((header[0] & SERIALIZE_FLAG_MMGW_MOD) != 0)
            throw ArithmeticException("DWT: can't deserialize MMGW data.");
        if (data[1] != _b)
            throw ArithmeticException("DWT: can't deserialize, different base.");
        if (limit > size - SERIALIZE_HEADER_SIZE)
            throw ArithmeticException("DWT: can't deserialize, truncated data.");
        if (!general_mod && k != _k)
            throw ArithmeticException("DWT: can't deserialize, different k.");
        const uint32_t* words = data + SERIALIZE_HEADER_SIZE;

        // Same layout: direct copy, the big word flags are checked.
        if (irrational == !is_rational() && !general_mod && header[1] == small_width() && data[2] == (uint32_t)_L && limit == (uint32_t)_L)
        {
            for (int j = 0; j < _L; j++)
            {
                int32_t val = (int32_t)words[j];
                if (irrational)
                {
                    if (((val & 1) != 0) != is_big_word(j))
                        throw ArithmeticException("DWT: can't deserialize, big word mismatch.");
                    val >>= 1;
                }
                d[j] = val;
            }
            normalize(d);
            return;
        }

        // Any other length: evaluate the value exactly and re-block it.
        if (limit == 0)
        {
            std::fill(d, d + _L, 0);
            return;
        }
        std::vector<int64_t> vals(limit);
        std::vector<uint64_t> e(limit + 1);
        e[0] = 0;
        for (uint32_t i = 0; i < limit; i++)
        {
            int32_t val = (int32_t)words[i];
            int bs = header[1];
            if (irrational)
            {
                if (val & 1)
                    bs++;
                val >>= 1;
            }
            vals[i] = val;
            e[i + 1] = e[i] + bs;
        }
        Mpz r;
        _impl->eval(_b, vals.data(), e.data(), 0, (int)limit, r.v);
        Giant V;
        mpz_to_giant(r.v, V);
        if (general_mod) // true value
            residue_to_digits(V, d);
        else
            value_to_digits(V, d);
    }
}
