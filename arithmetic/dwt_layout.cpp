
#include <algorithm>
#include <cstring>
#include <climits>
#include <limits>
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
        const DwtDD DD_LN2(6.931471805599452862e-01, 2.319046813846299558e-17);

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

        double dd_floor(const DwtDD& a)
        {
            double f = std::floor(a.hi);
            if (f == a.hi && a.lo < 0)
                f -= 1;
            return f;
        }

        // Natural logarithm of an integer x < 2^53.
        DwtDD dd_log(uint64_t x)
        {
            int e;
            double m = std::frexp((double)x, &e);
            DwtDD dm(2*m);
            e--;
            // log(m) = 2*atanh(z), z = (m - 1)/(m + 1) <= 1/3
            DwtDD z = (dm - DwtDD(1.0))/(dm + DwtDD(1.0));
            DwtDD z2 = z*z;
            DwtDD term = z;
            DwtDD sum = z;
            for (int i = 1; i < 60 && std::abs(term.hi) > 1e-40; i++)
            {
                term = term*z2;
                sum = sum + term/DwtDD((double)(2*i + 1));
            }
            return DwtDD(2.0)*sum + DwtDD((double)e)*DD_LN2;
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

    DwtGwPattern::DwtGwPattern(uint64_t k, uint64_t b, uint64_t n, int L)
    {
        DwtDD lambda = k == 1 ? DwtDD(0.0) : dd_log(k)/dd_log(b);
        DwtDD beta = (DwtDD::from_int((int64_t)n) + lambda)/DwtDD((double)L);
        double floor_beta = dd_floor(beta);
        small_width = (uint32_t)floor_beta;
        DwtDD f = beta - DwtDD(floor_beta);
        for (int i = 0; i < 3; i++)
        {
            f = f*DwtDD(4294967296.0);
            double limb = std::min(std::max(dd_floor(f), 0.0), 4294967295.0);
            frac[i] = (uint32_t)limb;
            f = f - DwtDD(limb);
        }
    }

    uint64_t DwtGwPattern::exponent(uint64_t j) const
    {
        // Integer part of (2^96 - 1) + j*frac, j < 2^31.
        uint64_t t = j*frac[2] + 0xFFFFFFFFULL;
        t = j*frac[1] + 0xFFFFFFFFULL + (t >> 32);
        t = j*frac[0] + 0xFFFFFFFFULL + (t >> 32);
        return j*small_width + (t >> 32);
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
        // A wrap of the top carry adds -c*q to word 0; normalization converges only if |c| is
        // well inside the balanced range of k*b^n. Require 2|c| < k*b^n (this also keeps N0 > 0).
        uint64_t bn = power_below(b, n, (1ULL << 62)/k); // 0 if k*b^n >= 2^62
        if (bn != 0 && k*bn <= 2*c_abs)
            return "c too large for k*b^n";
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
        DwtGwPattern gw(k, b, n, L);
        bool has_big = gw.frac[0] != 0 || gw.frac[1] != 0 || gw.frac[2] != 0;
        if (power_below(b, gw.small_width + (has_big ? 1 : 0), 1ULL << 31) == 0)
            return false;
        uint64_t e_top = gw.exponent(L - 1);
        if (e_top > n)
        {
            // Own layout e_j = ceil(n*j/L).
            uint64_t w_max = (n + L - 1)/L;
            if (power_below(b, w_max, 1ULL << 31) == 0)
                return false;
            e_top = (n*(L - 1) + L - 1)/L;
        }
        uint64_t B_top = power_below(b, n - e_top, 1ULL << 31);
        if (B_top == 0 || k >= (1ULL << 31)/B_top)
            return false;
        return true;
    }

    double DwtLayout::predict_roundoff(uint64_t k, uint64_t b, uint64_t n, int64_t c, int L)
    {
        // Empirical model, fitted to random squarings with the reference engine
        // (b = 2, 3, 5, 10, 12, 594, 654, 65537; k = 1..2^20; |c| = 1..7; n = 3000..200000)
        // and made 2x more conservative than the worst measurement.
        // The spread of the fractional weights and the b^delta factor of the products grow with b,
        // three fits of that term are combined. The output scale k/a_m grows with k: linearly with
        // gwnum's layout, where the top word is short, and quadratically with ceil(n*j/L),
        // where the top word is k times longer.
        // The |c| term was refitted with test_dwt (only=roundoff dump, |c| = 1..2^29-1, 12953 lengths):
        // the weight spread (|c|/k)^(j/L) costs up to 3.7 bits more than log2|c| from |c| = 2^3.5
        // in gwnum's layout, and up to 3 bits more from |c| = 2^16 in the ceil layout.
        // Above |c| = 512 a second term takes over at small b-per-word, where the large products
        // of the wrapped part (scaled by c) drown the small ones. It is a least squares fit
        // moved up by the largest residual plus 1 bit. In the ceil layout the fit underestimated
        // b = 2 with k = 2, 3 and |c| >= 2^21 (bpw below log2 k, often zero-width words) by up to
        // 0.74 bits (a probe of 4032 ceil-layout lengths, k = 2..255, b = 2..654, |c| = 1625..2^29,
        // 3000 and 12000 bits, 10 squarings each; 0.91 bits with 30), so the ceil
        // layout with b = 2 gets a 2.5 bit offset for a 2x margin. With b = 3..6 and k = 2..5 the fit
        // is at least 2.4 bits high, for larger b or k more (up to 11 bits for b = 654).
        // The L term is extrapolated: above about 10^5 bits it overestimates by orders of magnitude.
        double log2b = std::log2((double)b);
        double bpw = (double)n*log2b/L;
        double log2k = std::log2((double)k);
        double log2c = std::log2((double)std::abs(c));
        double log2err = 2*bpw + 0.5*std::log2((double)L);
        log2err += std::max(std::max(1.37*log2b - 50.4, 1.66*log2b - 53.1), 2*log2b - 56.0);
        DwtGwPattern gw(k, b, n, L);
        if (gw.exponent(L - 1) <= n)
            log2err += log2k + log2c + std::min(std::max(log2c - 3.5, 0.0), 3.7) + 2.7;
        else
            log2err += 2*log2k + log2c + std::min(std::max(log2c - 16.0, 0.0), 3.0) - 2.0;
        // Ceil layout with zero-width words (n < L) and |c| > 512: the |c| term is not reliable there,
        // 3*65537^25-1625 at L = 256 (90% of the words empty) measures 1.8x above it and failed a chain.
        // Such lengths are never selected.
        if (std::abs(c) > 512 && gw.exponent(L - 1) > n && n < (uint64_t)L)
            return std::numeric_limits<double>::infinity();
        if (std::abs(c) > 512)
        {
            double log2err_c = -54.84 + 1.724*log2c + 0.789*std::log2((double)L) + 1.942*bpw + 0.836*log2k + 1.483*log2b;
            if (gw.exponent(L - 1) <= n)
                log2err_c += 3.431;
            else if (b == 2)
                log2err_c += 2.5;
            log2err = std::max(log2err, log2err_c);
        }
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

        DwtGwPattern gw(k, b, n, L);
        _gw_small = gw.small_width;
        _gw_e.resize(L + 1);
        for (int j = 0; j <= L; j++)
            _gw_e[j] = gw.exponent(j);
        // gwnum's layout puts about log_b(k) more digits into the words below the top word,
        // so the top word base k*b^(n - e_{L-1}) is short. Possible only if e_{L-1} <= n.
        _gwnum_layout = _gw_e[L - 1] <= n;
        _e.resize(L + 1);
        _w.resize(L);
        _base.resize(L);
        for (int j = 0; j <= L; j++)
            _e[j] = _gwnum_layout ? (j < L ? _gw_e[j] : n) : (n*(uint64_t)j + L - 1)/L;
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

        // a_j = b^(t_j/L) * (|c|/k)^(j/L), t_j = e_j*L - n*j >= 0 (below L for e_j = ceil(n*j/L)).
        std::vector<DwtDD> b_powers, r_powers;
        uint64_t max_t = 0;
        for (int j = 0; j < L; j++)
            max_t = std::max(max_t, _e[j]*L - n*j);
        dd_power_table(dd_root(b, 1, L), (int)max_t + 1, b_powers);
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
            if (pass > 0 && (q == 1 || q == -1) && carry != 0 && (carry > 0) != (q > 0))
            {
                // Wrapping once moved the value from above the balanced range to below it (or back):
                // the residue has no strictly balanced representation, there are k*b^n of them
                // for N0 = k*b^n + c residues. Keep the top digit just outside the range.
                d[_L - 1] += carry*_base[_L - 1];
                carry = 0;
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
        std::vector<int64_t> words;
        if (!_gwnum_layout)
        {
            // Re-block into gwnum's layout, the top word takes the rest.
            Mpz V;
            _impl->eval(_b, d, _e.data(), 0, _L, V.v);
            mpz_mod(V.v, V.v, _impl->N0.v);
            words.resize(_L);
            _impl->split(_b, V.v, _gw_e.data(), 0, _L, words.data());
            for (int j = 0; j < _L - 1; j++)
            {
                int64_t B = (int64_t)power_below(_b, _gw_e[j + 1] - _gw_e[j], 1ULL << 62);
                if (words[j] >= B - B/2)
                {
                    words[j] -= B;
                    words[j + 1]++;
                }
            }
            d = words.data();
        }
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
        // True-value data of a generic modulus state may use another base (gwnum uses 2).
        uint64_t data_b = data[1];
        if (data_b < 2 || (!general_mod && data_b != _b))
            throw ArithmeticException("DWT: can't deserialize, different base.");
        if (limit > size - SERIALIZE_HEADER_SIZE)
            throw ArithmeticException("DWT: can't deserialize, truncated data.");
        if (!general_mod && k != _k)
            throw ArithmeticException("DWT: can't deserialize, different k.");
        if (limit == 0)
        {
            std::fill(d, d + _L, 0);
            return;
        }

        const uint32_t* words = data + SERIALIZE_HEADER_SIZE;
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

        // Same layout: the big word flags must match, then the words are copied directly.
        if (irrational == !is_rational() && !general_mod && header[1] == small_width() && data[2] == (uint32_t)_L && limit == (uint32_t)_L)
        {
            if (!std::equal(e.begin(), e.end(), _gw_e.begin()))
                throw ArithmeticException("DWT: can't deserialize, big word mismatch.");
            if (_gwnum_layout)
            {
                std::copy(vals.begin(), vals.end(), d);
                normalize(d);
                return;
            }
        }

        // Any other layout: evaluate the value exactly and re-block it.
        Mpz r;
        if (data_b == _b)
            _impl->eval(_b, vals.data(), e.data(), 0, (int)limit, r.v);
        else
        {
            Impl other; // separate cache of powers of data_b
            other.eval(data_b, vals.data(), e.data(), 0, (int)limit, r.v);
        }
        Giant V;
        mpz_to_giant(r.v, V);
        if (general_mod) // true value
            residue_to_digits(V, d);
        else
            value_to_digits(V, d);
    }
}
