#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "giant.h"

// Host-side layout of the k*b^n+c irrational-base discrete weighted transform (IBDWT).
// Shared by every DWT engine (the CPU reference "dwtref" and, later, GPU engines).
// See docs/arithmetic-dwt.md for the math.

namespace arithmetic
{
    // Double-double number: unevaluated sum hi + lo, about 106 bits of precision.
    // Used to build the weight and root tables, which are rounded to double only once.
    struct DwtDD
    {
        double hi = 0;
        double lo = 0;

        DwtDD() { }
        DwtDD(double a) : hi(a), lo(0) { }
        DwtDD(double a, double b) : hi(a), lo(b) { }

        static DwtDD two_sum(double a, double b)
        {
            double s = a + b;
            double bb = s - a;
            return DwtDD(s, (a - (s - bb)) + (b - bb));
        }
        static DwtDD quick_two_sum(double a, double b)
        {
            double s = a + b;
            return DwtDD(s, b - (s - a));
        }
        static DwtDD two_prod(double a, double b)
        {
            double p = a*b;
            return DwtDD(p, std::fma(a, b, -p));
        }
        static DwtDD from_int(int64_t a)
        {
            double hi = (double)a;
            return DwtDD(hi, (double)(a - (int64_t)hi));
        }

        friend DwtDD operator + (const DwtDD& a, const DwtDD& b)
        {
            DwtDD s = two_sum(a.hi, b.hi);
            DwtDD t = two_sum(a.lo, b.lo);
            s.lo += t.hi;
            s = quick_two_sum(s.hi, s.lo);
            s.lo += t.lo;
            return quick_two_sum(s.hi, s.lo);
        }
        friend DwtDD operator - (const DwtDD& a)
        {
            return DwtDD(-a.hi, -a.lo);
        }
        friend DwtDD operator - (const DwtDD& a, const DwtDD& b)
        {
            return a + (-b);
        }
        friend DwtDD operator * (const DwtDD& a, const DwtDD& b)
        {
            DwtDD p = two_prod(a.hi, b.hi);
            p.lo += a.hi*b.lo + a.lo*b.hi;
            return quick_two_sum(p.hi, p.lo);
        }
        friend DwtDD operator / (const DwtDD& a, const DwtDD& b)
        {
            double q1 = a.hi/b.hi;
            DwtDD r = a - b*DwtDD(q1);
            double q2 = r.hi/b.hi;
            r = r - b*DwtDD(q2);
            double q3 = r.hi/b.hi;
            return quick_two_sum(q1, q2) + DwtDD(q3);
        }
        double to_double() const { return hi + lo; }
    };

    // Word layout of gwnum: b-per-word beta = (n + log_b(k))/L, word j is big if the 96-bit fixed point
    // counter (1 - 2^-96) + j*frac(beta) carries into the integer part when frac(beta) is added.
    struct DwtGwPattern
    {
        uint32_t small_width = 0; // floor(beta)
        uint32_t frac[3] = { 0, 0, 0 }; // frac(beta)*2^96, most significant limb first

        DwtGwPattern(uint64_t k, uint64_t b, uint64_t n, int L);
        // Exponent of word j, j in [0, L]: j*small_width + number of big words before j.
        uint64_t exponent(uint64_t j) const;
    };

    class DwtLayout
    {
    public:
        // Acceptance limit of the predicted round-off, before the tail factor and the safety margin.
        static constexpr double MAX_ROUNDOFF = 0.35;
        // Ratio of the full-run maximum to the predicted (or calibrated) round-off.
        static constexpr double TAIL_FACTOR = 1.4;
        // Error checks shared by every DWT engine (dwtref, cuda): round-off of a normal op above which
        // it is suspect, round-off that throws at the next sync point, and the suspect ops a Reliable
        // commit window tolerates (the device record keeps the first MAX_BAD_OPS of them).
        static constexpr double SUSPECT_ROUNDOFF = 0.35;
        static constexpr double HARD_ROUNDOFF = 0.42;
        static constexpr int MAX_BAD_OPS = 8;

        DwtLayout();
        ~DwtLayout();

        // Validity limits of section 4.6 that do not depend on the length. Empty string if valid.
        static std::string check_number(uint64_t k, uint64_t b, uint64_t n, int64_t c);
        // True if a transform of L real words can be used: even L, L/2 is 2^a*3^b*5^c, words fit int32 serialization.
        static bool is_valid_length(uint64_t k, uint64_t b, uint64_t n, int64_t c, int L);
        // Conservative predicted maximum round-off of one random squaring at length L.
        static double predict_roundoff(uint64_t k, uint64_t b, uint64_t n, int64_t c, int L);
        // Smallest accepted length after skipping `skip` accepted lengths. Throws ArithmeticException if none.
        static int select_length(uint64_t k, uint64_t b, uint64_t n, int64_t c, int skip, double safety_margin);

        void init(uint64_t k, uint64_t b, uint64_t n, int64_t c, int L);
        void done();
        bool is_valid() const { return _L > 0; }

        uint64_t k() const { return _k; }
        uint64_t b() const { return _b; }
        uint64_t n() const { return _n; }
        int64_t c() const { return _c; }
        int L() const { return _L; }
        const Giant& N0() const { return _N0; }

        // Word exponents e_j, e_L = n. If gwnum_layout(), e_j for j < L is gwnum's layout and the top
        // word is short. Otherwise e_j = ceil(n*j/L) and the top word is k times longer.
        uint64_t exponent(int j) const { return _e[j]; }
        int width(int j) const { return _w[j]; } // w_j = e_{j+1} - e_j
        int64_t base(int j) const { return _base[j]; } // b^{w_j}, times k for the top word
        bool gwnum_layout() const { return _gwnum_layout; }
        // Serialized words always follow gwnum's layout.
        int small_width() const { return (int)_gw_small; }
        bool is_big_word(int j) const { return _gw_e[j + 1] - _gw_e[j] > _gw_small; }
        bool is_rational() const { return _n%_L == 0 && _k == 1 && std::abs(_c) == 1; }
        int64_t max_base() const { return _max_base; }

        // Weight a_j = b^((e_j*L - n*j)/L) * (|c|/k)^(j/L) in double-double.
        const std::vector<DwtDD>& weights() const { return _weights; }
        // cos(pi*mult*t/den), sin(pi*mult*t/den) for t in [0, count), in double-double.
        static void unit_roots(int64_t mult, int64_t den, int count, std::vector<DwtDD>& cs, std::vector<DwtDD>& sn);

        // Exact, balanced normalization of digits d[0..L-1] modulo N0.
        // Carry out of the top word is in units of k*b^n == -c and wraps into word 0.
        // With c > 0, c residues have no strictly balanced representation: their top digit is left
        // just outside the balanced range.
        void normalize(int64_t* d) const;
        // d += rep(s), where rep(s) == s*k^-1 mod N0. Not normalized.
        void add_constant(int64_t s, int64_t* d) const;

        // Raw value V = sum d_j*b^e_j, not reduced.
        void digits_to_value(const int64_t* d, Giant& V) const;
        // Normalized digits of V mod N0.
        void value_to_digits(const Giant& V, int64_t* d) const;
        // x = k*V mod N0, the residue represented by d.
        void digits_to_residue(const int64_t* d, Giant& x) const;
        // Normalized digits of x*k^-1 mod N0.
        void residue_to_digits(const Giant& x, int64_t* d) const;

        // gwnum-compatible serialization. d must be normalized.
        void serialize(const int64_t* d, std::vector<uint32_t>& res) const;
        // Reads data written by this layout at any length, by gwnum for the same k, b,
        // or true-value (GENERALMOD) data in any base. Throws on other data.
        void deserialize(const uint32_t* data, size_t size, int64_t* d) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> _impl;

        uint64_t _k = 0;
        uint64_t _b = 0;
        uint64_t _n = 0;
        int64_t _c = 0;
        int _L = 0;
        Giant _N0;
        bool _gwnum_layout = false;
        std::vector<uint64_t> _e;
        uint64_t _gw_small = 0;
        std::vector<uint64_t> _gw_e; // gwnum's word exponents, used by serialization
        std::vector<int> _w;
        std::vector<int64_t> _base;
        int64_t _max_base = 0;
        std::vector<DwtDD> _weights;
        std::vector<int64_t> _rep_one; // digits of k^-1 mod N0, used by add_constant() when |c| > 1
    };
}
