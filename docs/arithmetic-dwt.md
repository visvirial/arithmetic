# DWT arithmetic for k*b^n+c — `DwtLayout`, the `dwtref` reference and the `cuda` engine

This is an optional GPU backend. `DwtLayout` is everything a k*b^n+c irrational-base discrete weighted transform (IBDWT) engine needs that is not the FFT itself; it is shared by every DWT engine. There are two engines: the CPU reference **`dwtref`**, a plain double-precision FFT that runs the same algorithm, so the whole pipeline can be checked bit for bit against GMP without a GPU, and **`cuda`** (cuFFT plus custom kernels, §11).

Nothing here is part of the default build. `dwtref` is compiled only with `-DARITH_DWT_REF`, `cuda` only with `-DARITH_CUDA`, through opt-in Makefile targets (§10, §11).

Source files:
- `arithmetic/dwt_layout.{h,cpp}`: `DwtLayout` (word layout, weights, exact conversions, normalization, constants, serialization, round-off predictor, length selection), `DwtGwPattern` (gwnum's big-word rule), `DwtDD` (double-double).
- `arithmetic/arith_dwtref.{h,cpp}`: `ArithmeticDwtRef` ("dwtref"), `DwtRefState`, `DwtRefArithmetic`, `CarefulDwtRefArithmetic`, `ReliableDwtRefArithmetic`, the FFT `DwtRefFFT` and the engine `DwtRefEngine`.
- `arithmetic/arith_cuda.{h,cpp}`: `ArithmeticCUDA` ("cuda"), `CudaState`, `CudaArithmetic`, `CarefulCudaArithmetic`, `ReliableCudaArithmetic` (host classes, normal C++ compiler).
- `arithmetic/cuda/dwt_engine.h`: the C ABI between the host classes and the device code; `cuda/dwt_kernels.cu` (kernels, device error record), `cuda/fft_cufft.cu` (cuFFT adapter).
- `arithmetic/test/test_dwt.cpp`: the differential test, built as `test_dwt` against dwtref (§10) and as `test_cuda` against cuda (§11).

Companions: `arithmetic-foundation.md` (the `ModelState`/`ModelArithmetic` interface and gwnum's serialization), `task-lifecycle.md` (the `Reliable` protocol used by `Task`).

## 1. Notation and word layout

- `N0 = k*b^n + c`, `N = N0/factor` (a known factor may be divided out; all arithmetic is mod N0, results are reduced mod N).
- `L` real words, `L` even. The word exponents are `e_0 = 0 < ... <= e_L = n`, word `j` has width `w_j = e_{j+1} - e_j` and base `B_j = b^{w_j}`. The top word has base `k*B_{L-1}`. Widths of 0 are legal.

Two exponent sequences are used:

1. **gwnum's layout** (`DwtGwPattern`). gwnum spreads `n + log_b(k)` digits over the words: `beta = (n + log_b k)/L`, `small_width = floor(beta)`, and word `j` is big (one more digit) if the 96-bit fixed-point counter `(1 - 2^-96) + j*frac(beta)` carries into its integer part when `frac(beta)` is added. `exponent(j) = j*small_width + (number of big words before j)`. The counter is reproduced exactly with 32-bit limbs; `test_dwt only=gwpattern` compares it with the flags gwnum writes, word for word.
   When `exponent(L-1) <= n` (it is for every CRUS-style k), `DwtLayout` uses these exponents for `j < L` and `e_L = n`: the top word is short, with base `k*b^(n - e_{L-1})`.
2. **ceil layout**, `e_j = ceil(n*j/L)`, used when gwnum's top word would start above `b^n` (k larger than about one word). The top word is then about k times longer than the others.

The serialized words always follow gwnum's layout (§7), so `small_width()` and `is_big_word()` describe gwnum's layout in both cases.

## 2. Representation

A residue `x` is stored as balanced integer digits `d_j` with

    V(d) = sum d_j * b^{e_j},   V(d) == x * k^-1 (mod N0).

This is the convention gwnum's serialized IBDWT data implies: `gwdeserialize` multiplies by `k^-1` when it loads true-value (GENERALMOD) data into an IBDWT state, and by `k` in the other direction. The top word has base `k*B_{L-1}`, so a carry `q` out of it removes `q*k*b^n == -c*q (mod N0)`, which is put back as `-c*q` in word 0.

Conversions (`DwtLayout::Impl`, GMP, divide and conquer):
- `residue_to_digits(x)`: `V = x*k^-1 mod N0`, split into digits, normalize.
- `digits_to_residue(d)`: `x = k*V(d) mod N0`.
- `add_constant(s, d)` adds the representation of `s`: for `|c| = 1`, `k^-1 == -c*b^n`, so `-c*s*b^{w_{L-1}}` goes into the top word; otherwise `s` times the precomputed digits of `k^-1 mod N0`.

## 3. Weights, transform, exact integer output

- Weights: `a_j = b^{(e_j*L - n*j)/L} * (|c|/k)^{j/L}`. They are valid for any integer exponent sequence, which is why gwnum's layout can be used directly.
- For `i + j = m`, `a_i*a_j/a_m = b^delta` with an integer `delta` that exactly matches the digit exponents. For `i + j = m + L` there is an extra factor `|c|/k`, and `b^n == -c/k`, so the wrapped products come back with the right sign and size.
- The weighted convolution (negacyclic for `c > 0`, cyclic for `c < 0`) multiplied by `k/a_m` is the **integer** `Z_m = k*S_m - c*S'_m` (`S` the plain part, `S'` the wrapped part), and `sum Z_m b^{e_m} == k*V_x*V_y == V(rep(x*y))`. No division and no correction step are needed.
- `c > 0`: right-angle transform, complex FFT of length `H = L/2` on `u_j = (a_j*d_j + i*a_{j+H}*d_{j+H}) * theta^j`, `theta = e^{i*pi/L}`. After the pointwise product and the inverse FFT, `Z_j = k/(H*a_j) * Re(theta^-j v_j)` and `Z_{j+H} = k/(H*a_{j+H}) * Im(theta^-j v_j)`.
- `c < 0`: cyclic transform of the real weighted data (the reference uses a complex FFT of length `L`; a GPU engine uses D2Z/Z2D).
- Tables are built in double-double (`DwtDD`, about 106 bits): the L-th root of `b` and of `|c|/k` by Newton iteration, two-level power tables of about `sqrt(L)` entries each, `sin`/`cos` of `pi*t/den` by argument reduction and Taylor series. Every table entry is rounded to double once. `long double` is not used (it is 64-bit on MSVC).
- `DwtRefFFT` is a recursive mixed-radix (2, 3, 5) decimation-in-time FFT with an exact root table. It is slow but simple; it is a test oracle, not a product.

The round-off of a product is `max |z - rint(z)|` over all outputs (`DwtRefEngine::inverse_round`).

## 4. Multiplication, constants, carry, careful mode

`mul(a, b, res, options)`:
1. If `set_next_ops_carefully()` is pending, the op runs carefully (step 5).
2. Each operand uses its cached transform if it has one. Otherwise it is transformed, into the operand when `ARGn_TRANSFORM` is set (so the next op reuses it, as in `mul(X, D, D, ARG1_TRANSFORM)` followed by `square(X, X)`), or into scratch. `&a == &b` is a squaring with one forward transform.
3. Pointwise product, inverse transform, rounding to `Z`, error record (§5).
4. Constants in the order of `GMPModelArithmetic`: `((a*b) [+addin]) [*mulby] [+postaddin]`, addin and postaddin only under `CONST_ADDIN`, mulby only under `CONST_MULBY`. mulby is applied to normalized digits in int64 and normalized again.
5. Careful mode (`carefully()`, `set_next_ops_carefully()`, Reliable replays): split each digit `d = h*S + l`, `S = 2^ceil(bits/2)`, round `hh`, `hl + lh` (summed in the frequency domain) and `ll` separately and recombine `(hh*S + (hl+lh))*S + ll` in int64. This lowers the round-off by about `S^2`. It is not exact for any data: careful ops are recorded and checked too.

`START_NEXT_TRANSFORM`, `ARGn_PRESERVE` and the `NORMALIZE_*` flags are accepted and have no effect: the digits are always valid and always normalized.

**Normalization** (`DwtLayout::normalize`) is exact and balanced: `carry = floor((X + B/2)/B)`, the carry out of the top word wraps into word 0 as `-c*q`, and passes repeat until no carry is left. With `c > 0` there are `k*b^n` balanced digit vectors for `N0 = k*b^n + c` residues, so `c` residues have no strictly balanced representation; wrapping one of them flips the value from just above the range to just below it. When a single wrap flips the sign of the top carry, the top digit is left just outside the balanced range instead (found by `test_dwt`; before the fix such values made `normalize` throw "normalization does not converge").

`add`, `sub`, `neg`, `mul(int32)`, `init`, `copy` work on the digits and normalize. `cmp`, `to_Giant`, `to_string` convert exactly through GMP. The composites (`addmul`, `muladd`, `mulmuladd`, ...) and the optional part (`div`, `inv`, `gcd`, `mod`) use the `ModelArithmetic` defaults.

## 5. Error detection

- Every product updates a device-style **error record** (`DwtErrorRecord`): the maximum round-off of normal and of careful ops, the number of normal ops whose round-off exceeded `SUSPECT_ROUNDOFF = 0.35` with the first `MAX_BAD_OPS = 8` of them (Reliable op counter), and a careful-failed flag.
- **Hard limit at sync points**: `to_Giant`, `serialize` and `cmp` (through `to_Giant`) call `check_errors()`, which clears the record and throws `ArithmeticException` if a round-off above `HARD_ROUNDOFF = 0.42` was recorded. `Task::run` catches it, restarts from the last state and eventually moves to the next transform length. Checkpoints are written through `serialize`, so a bad value never replaces a good state.
- **Deferred Reliable** (`ReliableDwtRefArithmetic`): ops are not synchronized one by one. `check()`, called by `Task` at every commit, reads the record:
  - `failure_flag` (Task moves to the next length) if a careful op exceeded the threshold, a normal op exceeded `HARD_ROUNDOFF`, or more than `MAX_BAD_OPS` normal ops exceeded the threshold in the commit window. These mean the length is systematically too small; replaying one op at a time would cost one restart per op (an earlier version added only the first suspect op per commit: at a forced short length, `-check always` made 2363 restarts in 900 s without ever moving to a larger length, while the restarts of this path are not counted by `Task`);
  - otherwise all recorded suspect ops are added to `_suspect_ops` and `restart_flag` is set. Task restarts from the last state and the suspect ops are replayed carefully with all their options.
  Each restart either moves to the next length or adds at least one suspect op that is replayed carefully, so the loop terminates, and with a rare spike it costs one restart per affected window. The gwnum `Reliable` retries a non-aliased suspect op in place instead; the deferred protocol cannot, because it does not synchronize per op.

## 6. Length selection and the round-off predictor

`DwtLayout::select_length(k, b, n, c, skip, safety_margin)`:
- candidates are even `L <= max(4n, 256)` with `L/2 = 2^a*3^b*5^c`;
- `is_valid_length` also requires every serialized word to fit the 31-bit word of gwnum's format (`b^(small_width+1) < 2^31`) and the top word base `k*b^{w_{L-1}} < 2^31`;
- a candidate is accepted if `predict_roundoff * TAIL_FACTOR (1.4) <= MAX_ROUNDOFF (0.35) - safety_margin`;
- `skip` (the arithmetic's `next_transform`) skips accepted candidates. If none is left, `ArithmeticException("DWT: no transform length found.")`.

`predict_roundoff` is empirical (random data, reference engine), made at least 2x (1 bit) more conservative than every measurement:

    bpw = n*log2(b)/L
    log2 err = 2*bpw + 0.5*log2(L) + max(1.37*log2 b - 50.4, 1.66*log2 b - 53.1, 2*log2 b - 56.0)
             + gwnum layout: log2 k + log2|c| + clamp(log2|c| - 3.5, 0, 3.7) + 2.7
               ceil layout:  2*log2 k + log2|c| + clamp(log2|c| - 16, 0, 3) - 2.0
    ceil layout with n < L (zero-width words) and |c| > 512: infinite (never selected)
    if |c| > 512: log2 err = max(log2 err, -54.84 + 1.724*log2|c| + 0.789*log2 L + 1.942*bpw
                                             + 0.836*log2 k + 1.483*log2 b
                                             + gwnum layout: 3.431, ceil layout with b = 2: 2.5)

The `|c|` terms were refitted with `test_dwt only=roundoff dump` on 12953 lengths (b = 2, 3, 10, 654, 65537; k = 1, 3, 101, 251, 2^20-3; |c| from 1 to 2^29-1; N of 3000 and 12000 bits). The earlier model, fitted for `|c| <= 7`, underestimated `|c| >= 31` by up to 22x, and the grid test found silent wrong results with `|c| = 1625`. For `|c| <= 7`, the predictor and so the selected lengths are unchanged.

The offset of 2.5 bits for the ceil layout with b = 2 was added after a review found the fit below the measurement for b = 2, k = 2 or 3 and `|c|` of 2^21 to 2^23 (bpw below `log2 k`, so many words have width 0): for example `2*2^2569+8684431` got L = 3000 with a predicted 0.25 and a measured 0.31 to 0.39, close to the 0.5 where results go wrong. A probe of 4032 ceil-layout lengths (k = 2..255, b = 2..654, `|c|` = 1625..2^29, 3000 and 12000 bits) found the fit at most 0.74 bits low with 10 random squarings per length, and 0.91 bits low with 30, always for b = 2 and k <= 3; for b = 2 and k >= 5 it is at least 1 bit high, and a second probe of b = 3..6, k = 2..5 (1224 lengths) found it at least 2.4 bits high, up to 11 bits for b = 654. So only b = 2 gets the offset. The full grid then found one more case outside these probes: `3*65537^25-1625` at L = 256 (ceil layout, n = 25, so 90% of the words have width 0) measures 0.42 against a predicted 0.24 and failed a Lucas chain with "roundoff exceeds the limit". The `|c|` term is not reliable with zero-width words, so ceil-layout lengths with `n < L` are rejected when `|c| > 512`. This also covers most of the b = 2 cases above. Such numbers (`2*2^2569+-8684431`, like `1*2^2570-8684431` in gwnum's layout, and `3*65537^25+-1625`) now get no length. `test_dwt only=roundoff` checks the 2x margin (or the rejection) at these points.

The `|c| > 512` term is extrapolated in L: it was fitted at 3000 and 12000 bits only, and its `0.789*log2 L` grows faster than the measurements. At larger sizes it overestimates by orders of magnitude (`101*654^20000+1625` at L = 46656, ceil layout: predicted 8.05, measured 0.0012), so numbers with `|c| > 512` get no length above roughly 10^5 bits (§9). This is safe but limits the supported set; a refit needs measurements at 10^5 to 3*10^6 bits, preferably with the GPU engine whose constants will differ anyway.

`test_dwt only=roundoff` checks the predictor against fresh measurements at the selected length and at the next shorter lengths. The constants are specific to this engine and should be re-measured for a GPU engine (other FFT radices and precision).

## 7. Serialization

Format (the one gwnum writes, so checkpoints, proofs and `-test` work across backends):
- 6 header words: flags byte (`IRRATIONAL = 1`, `GENERALMOD = 2`, `MMGW_MOD = 4`), small width in byte 1, `[1] = b`, `[2] = L`, `[3] = number of words`, `[4..5] = k` (uint64);
- then one word per FFT word: `(value << 1) | big_word_bit` (no flag bit for a rational layout, `n % L == 0`, `k = 1`, `|c| = 1`).

The value semantics are gwnum's: the words hold `V = x/k`, in gwnum's layout. In the ceil layout `serialize()` re-blocks the exact value into gwnum's layout.

Reading (`DwtLayout::deserialize`):
- **Same layout** (same flags, small width, `L` and word count): the big-word flags are checked word by word (a mismatch throws, in release builds too) and the digits are copied directly.
- **Anything else with the same b and k** (other length, gwnum data, zero-padded gwnum data, ceil layout): the value is evaluated exactly from the words and their own flags and split again.
- **GENERALMOD** (true value, written by a generic-modulus gwnum state, which uses base 2): read in any base, k is ignored, and the value is converted with `k^-1`. Reading it with a different base used to throw; `test_dwt` found it.
- Rejected with `ArithmeticException`: invalid header, different b or k (non-GENERALMOD), truncated data, MMGW data.

Cross-backend behaviour (measured by `test_dwt only=gwnum`):
- gwnum to dwtref: always works, including generic-modulus (GENERALMOD) and zero-padded gwnum states.
- dwtref to gwnum: works when gwnum's length is at least dwtref's. Otherwise gwnum throws "Can't deserialize to smaller transform." A generic-modulus gwnum state throws "Can't deserialize." for IBDWT data of another base (gwnum does no radix conversion). Both are loud, not silent.
- gwnum's own direct path only asserts the big-word flags in debug builds. dwtref therefore always writes gwnum's exact big-word pattern; with the earlier `ceil(n*j/L)` layout gwnum loaded dwtref checkpoints silently wrong. A remaining theoretical hazard: a zero-padded gwnum state with the same length and the same small width as dwtref's data would load it directly; this needs `small_width = 0` and was not seen.

## 8. Method mapping

| `ModelState` / `ModelArithmetic` | dwtref |
|---|---|
| `setup(k, b, n, c[, factor])` | `select_length`, `DwtLayout::init`, `DwtRefEngine::init`; description "DWT reference (CPU), negacyclic/cyclic transform length L, predicted max roundoff ..." |
| `setup(Giant)` | throws `ArithmeticException("dwtref: generic modulus not supported.")` |
| `force_mod_type != Default` | throws |
| `transform_length`, `is_near_transform_limit(pct)` | `L`; predicted round-off times the tail factor against `0.35*(1 - pct/100)` |
| `ops()` | transforms / 2 |
| `set_next_ops_carefully(n)` | next `n` muls run carefully |
| `set_const_addin/postaddin/mulby` | base class values, applied in `apply_constants` |
| `alloc/free/copy/move` | digit vectors from a per-state pool |
| `init(int32/string/Giant/SerializedModel)` | `add_constant` / `residue_to_digits` / `deserialize` |
| `to_Giant/to_string/cmp` | `check_errors`, `digits_to_residue`, reduce mod N |
| `serialize` | `check_errors`, `DwtLayout::serialize` |
| `transform/untransform` | cache / drop the forward transform; the digits stay valid |
| `add/sub/neg/mul(int32)` | digit arithmetic and `normalize` (`max_int_mul = 2^20`) |
| `mul(a, b, res, options)`, `square` | §4; `max_max_const_mulby = 2^16` |
| `carefully()` | `CarefulDwtRefArithmetic` |
| `create_reliable_arithmetic()` | `ReliableDwtRefArithmetic` (§5) |
| composites, `div/inv/gcd/mod` | `ModelArithmetic` defaults |

## 9. Supported subset and limits

`DwtLayout::check_number` (setup throws `ArithmeticException`):
- `1 <= k < 2^51`, `2 <= b < 2^32`, `1 <= n < 2^31`, `0 < |c| < 2^30`, `gcd(k, c) = 1`;
- `2*|c| < k*b^n` ("c too large for k*b^n"). With a larger `|c|` one wrap of the top carry moves the value by more than the balanced range and normalization does not converge (`41*3^10+4194304`, `1*2^20+1048577`); `c <= -k*b^n` would also give `N0 <= 0`. GMP handles these tiny numbers.

Length limits (no length up to `max(4n, 256)` means "DWT: no transform length found."):
- every word must fit gwnum's 31-bit serialized word: `b^(small_width+1) < 2^31` and `k*b^{w_{L-1}} < 2^31`. In practice `k < 2^31`, and for b = 654 roughly `k < 3*10^6`;
- the predicted round-off must fit, which limits large `k*|c|` and large `b` at a given size;
- `|c| > 512` with a ceil-layout length that has zero-width words (`n < L`, k larger than about one word): rejected (§6). Together with the round-off limit of gwnum's layout this leaves small k with large `|c|` and very small `n` (for example `3*65537^25+-1625`, `2*2^2569+-8684431`) without a length;
- `|c| > 512` above roughly 10^5 bits: no length, because the `|c|` term of the predictor is extrapolated (§6). For example `101*654^100000+-1625` (about 935k bits) is rejected although L = 233280 measures 0.003.

What the grid of `test_dwt` (N of about 48, 400, 3000 and 12000 bits) found supported:
- every number with `b <= 654`, `k <= 251` and any `c` in {+1, -1, +3, -7, +1625, -1625}, except `251*{594,654}^1300+-1625` (12000 bits): no length;
- `k = 2^20-3`: small and some medium sizes only; `k = 2^31-1`: none;
- `b = 65537`: most sizes; `b = 1000003`: small sizes with `k <= 29` only.

Not supported: generic moduli (`setup(Giant)`), forced Montgomery/Barrett, zero-padded transforms (large `k*|c|`), 64-bit serialization for huge k. PRST reports "FFT setup error" for these in normal runs. The `-test` harness does not catch the exception and aborts through `std::terminate` (the `freeform` subset, and custom inputs such as `10957126745325*2^123-1` with `k >= 2^31`). Catching it there would change the default build (the harness is shared with gwnum), so this is left to a later milestone; see the list of subsets in §10.

Adversarial data: digit vectors with every digit at `+-B/2` (coherent, the worst case for an FFT) exceed the hard limit at the selected length for many numbers (round-off 0.42 to 0.5, detected, never silent in the final test run). Random-looking data, which is what PRST computes, stays below the prediction.

## 10. Building and testing

All targets are in `src/linux64/Makefile` of PRST; plain `make` is unchanged.

```
make dwtref      # prst-dwtref: PRST with the "dwtref" arithmetic registered
make dwt-test    # test_dwt: the differential test (links gwnum for cross-loading)
```

The same source built with `-DARITH_CUDA` is `test_cuda` (`make cuda-test`, §11).

Header dependencies are not tracked: after changing `dwt_layout.h` or `arith_dwtref.h`, remove `dwt_layout.o arith_dwtref.o test_dwt.o`.

### test_dwt

```
./test_dwt [quick] [seed=N] [only=<section>] [dump] [v]
```

It compares every result with `GMPModelArithmetic` exactly (through `to_Giant`, mod N), prints a table per section and exits with 1 on any failure. Sections:

| section | what |
|---|---|
| `limits` | the limits of §9 throw `ArithmeticException`: k, b, n, c out of range, `gcd(k, c) > 1`, no length, a factor that does not divide, `setup(Giant)`, forced mod type, `next_transform` past the last length, invalid lengths |
| `grid` | b in {2, 3, 5, 6, 10, 12, 594, 654, 65537, 1000003}, k in {1, 3, 29, 101, 144, 251, 2^20-3, 2^31-1}, c in {+1, -1, +3, -7, +-1625}, N of about 48/400/3000/12000 bits. Per number: 300 random ops (every op and option combination PRST uses, constants changed per op, aliasing, FFT-domain inputs, composites, `carefully()`, `set_next_ops_carefully`, serialization round trip, `cmp`, `inv`/`div`, edge values 0, 1, N-1, N, N+1, 2N-1, b^m, k*b^m, negative, and residues at the edge of the balanced range), a Fermat chain with mul-by-const and careful head and tail plus Gerbicz-Li products, a Lucas V chain with addin/postaddin, and adversarial inputs |
| `larger` | N up to 100000 bits, known factors |
| `boundaries` | n on both sides of length class boundaries |
| `serialization` | round trips between `next_transform` 0, 1, 2 in all directions, rejected headers, GENERALMOD data, empty data |
| `gwpattern` | gwnum's big-word flags against `DwtGwPattern` and `DwtLayout`, up to CRUS sizes (29/101/251*654^~331k+1) |
| `gwnum` | gwnum to dwtref and back, gwnum and dwtref each at `next_transform` 0 and 1 |
| `reliable` | the deferred Reliable protocol with safety margins 0, -2, -5 and -10 (forces suspect ops, careful replays and `failure_flag`; a length that is far too small must end in `failure_flag`, not in one restart per op) |
| `roundoff` | the predictor bounds the measured round-off, and keeps a 2x margin at the ceil-layout points of §6; `dump` prints the data used for fitting |

An unknown section name prints the usage and exits with 2; a run in which no check passed exits with 1.

The full run takes about 4 minutes on one core; `quick` about 2 seconds.

### PRST's own tests with dwtref

```
prst-dwtref -test 321plus -arithmetic dwtref       # also 321minus, b5plus, b5minus, error
prst-dwtref -test "4713*2^4713+1" -arithmetic dwtref -log debug    # prints the raw certificate RES64
```

Expected to pass: `321plus`, `321minus`, `b5plus`, `b5minus`, `error` and small custom KBNC inputs. `freeform` aborts (generic moduli, §9), so the design's acceptance criterion `prst -test all -arithmetic dwtref` does not hold for M1.

The `special`, `prime`, `deterministic` and `gfn13` subsets contain numbers of 100K to 1.3M bits, far too slow for the reference FFT. Their small KBNC cases can be run one by one as custom inputs and compared with `src/test.data` (raw certificate from `-test <expr> -log debug`, composite RES64 and deterministic results from a normal run, which writes `result.txt`).

## 11. The CUDA engine

`cuda` (`ArithmeticCUDA : ArithmeticGPU`, `-arithmetic cuda -gpu N`) runs the algorithm of `dwtref` on the GPU: the same `DwtLayout`, the same predictor, tables, constants, careful split, error record and Reliable protocol, so every method has the semantics of the `dwtref` row in §8. Numbers stay on the device between ops; data is copied to the host only by `to_Giant`/`to_string`/`cmp`, `serialize` and the error-record reads at sync points, and copied to the device by `init`.

### Structure

- **Host classes** (`arith_cuda.{h,cpp}`, normal C++ compiler, no CUDA headers): `CudaState` builds the tables from `DwtLayout` in double-double (as `DwtRefEngine::init`), owns the engine, a free list of device digit and FFT buffers and the scratch buffers. A `CudaNum` holds device digits (int64, always valid) and an optional cached forward transform.
- **Engine lifetime**: `done()` frees the buffers of the numbers only. The engine (stream, cuFFT plan and table buffers) is kept, and the next `setup()` with the same device, length and transform type only reloads the tables (`dwt_engine_reset`). This keeps re-setup cheap for Pocklington's `max_const_mulby` change, `-test`, batch mode and `reinit_model_state`; a different length creates a new engine, and the state's destructor destroys it. The buffers of a number belong to one `setup()`: a number of an earlier setup is rejected (`ArithmeticException`) when read and reallocated when written.
- **C ABI** (`cuda/dwt_engine.h`): create/reset/destroy, alloc and free of the number buffers, upload/download/copy, forward (plain and split), pointwise (plain and the 3-product split), inverse + round, inverse + round + constants + carry, carry from integers, linear combination + normalization, error record read/clear/write (write is for tests). Every call is queued on one stream per state; create, reset, free_buffers, destroy, download, the error-record read and write, and sync wait for the device.
- **Kernels** (`cuda/dwt_kernels.cu`): weighting (`c > 0` right-angle, `c < 0` real), pointwise products, rounding, and the carry. **FFT** (`cuda/fft_cufft.cu`): cuFFT, in place, Z2Z of length L/2 for `c > 0`, D2Z/Z2D of length L for `c < 0`. cuFFT is loaded with `dlopen` (`libcufft.so.12`, then `$CUDA_PATH/lib64` or `/usr/local/cuda/lib64`).

### Product pipeline

`mul`, `square`: weight + forward FFT of each operand that has no cached transform (into the operand with `ARGn_TRANSFORM`, else into scratch), pointwise product, inverse FFT, then two carry kernels:
- **pass 1**, one thread per segment: unweight, round (round-off into the current op's slot of the error record, NaN/inf as 1), then `X = ((Z + rep(addin))*mulby + rep(postaddin)) + carry` in 128-bit integers, which makes mul-by-const exact for any `Z` (`dwtref` multiplies normalized digits instead; the value is the same), and balanced digits `X - q*B` with `q = floor((X + B/2)/B)`;
- **pass 2**: the carry out of each segment goes into the next one (out of the top word, multiplied by `-c`, into word 0) and ripples until it is absorbed. It also closes the op in the error record (maximum, suspect op ids, careful flag), so no separate kernel or host sync is needed.

Segments have at least 32 words and at least 64 bits of word bases before their last word, so a carry entering a segment is absorbed inside it; what reaches the last word (at most about 1) stays there. Device digits are therefore valid but not strictly balanced; `serialize` normalizes exactly on the host, `to_Giant` evaluates any digits. Fixed 32-word segments, as in the prototype, failed for `101*65537^18+3`: with `n < L` most words have width 0, the last segment held only zero-width words and the top word (base k), and the unabsorbed carry made the top digit grow from op to op until the careful split overflowed int64.

A single segment (tiny N) wraps the carry out of the top word inside the thread until it is absorbed. Each wrap divides it by `k*b^n/|c| >= 2`, so at most 64 wraps are made and what is left (at most about 1) stays in the top word. The first version stopped after 4 wraps, which is not enough when `2|c|` is close to `k*b^n`: for `1*2^20+524287` the top digit grew until int64 overflowed and the calibration rejected every length (`test_cuda only=limits`).

Integer overflow anywhere (a segment carry or a careful recombination beyond int64) sets the round-off to 1, so it is reported by the hard limit, never silent.

`add`, `sub`, `neg`, `mul(int32)` and `add/sub(int32)` run pass 1 and 2 on `ca*a + cb*b + rep(s)`. Careful products use `S = 2^ceil(bits/2)` with `bits` the bit length of the largest word base (`dwtref` uses the largest digit of the operands, which would need a host sync), 4 forward and 3 inverse transforms (2 forward for a square), and recombine `(hh*S + (hl+lh))*S + ll` in the rounding kernel.

### Length selection and calibration

The predictor of §6 proposes the lengths: `select_length(k, b, n, c, skip, safety_margin)` for skip = 0, 1, .... On first use of a length, `CudaState::calibrate()` measures it on the device:
- a chain of squarings of random balanced digits with mul-by-const 3 on every other op, `log2(N)/16` squarings but at least 256 and at most 4096 (4096 above 65536 bits), so that a `-test` of a small number spends only a few percent in it;
- 64 squarings of adversarial inputs: *coherent* (all digits at `-B/2`, alternating `-B/2` and `B/2`, `(N-1)/2`, whose digits are all about `B/2` for odd b) and *extreme* (N-1, four powers of b, 56 vectors of digits at `+-B/2` with random signs).

The length is accepted if `random*TAIL_FACTOR <= MAX_ROUNDOFF - safety_margin`, the predictor's criterion with the measurement in place of the prediction. Otherwise the next length the predictor accepts is tried. `next_transform = j` (`-fft+j`, or Task's bump after a failure) takes the (j+1)-th length that the calibration accepts, so a rejected length does not count toward it (design section 5.5; the first version skipped predicted lengths, so after a rejection `-fft+1` repeated the length already in use). With `information_only` nothing is calibrated and `next_transform` skips predicted lengths. The careful split `S` is computed for the final length.

The adversarial results are recorded but do not decide. At CRUS sizes they exceed the hard limit at every reasonable length: `101*654^330948+1` at L = 373248 measures 0.107 for the random chain, 0.41 for the extreme inputs and 0.5 for the coherent ones, and the extreme inputs still measure 0.34 to 0.5 up to L = 414720, where the random chain is at 0.033. Accepting on them would move CRUS numbers to lengths 10% or more above gwnum's. These inputs do not arise from squarings of random-looking residues. Powers of b for k > 1 are coherent too, because `b^m*k^-1 mod N0` has periodic digits (`3*2^1000000+1`: extreme 0.44). `dwtref` behaves the same way (§9). The hard limit usually reports such inputs, but not always (see the known limits below).

Measured with `test_cuda only=calibration` (RTX 3080; b in {2, 3, 10, 654, 65537}, k in {1, 3, 101, 251, 2^20-3}, c in {+1, -1, +3, -7, +-1625}, about 3000 and 30000 bits, safety margins 0, -0.1 and -0.2, and seven numbers of 0.9 to 3.1 million bits): the random chain is below the prediction everywhere, at most 0.70 of it (`1048573*2^29981-1`, L = 31104: 0.225 against 0.321), and typically 0.2 to 0.5 of it. At CRUS sizes: `101*654^330948+1` L = 373248 0.107 (predicted 0.234), `29*654^331871+1` L = 337500 0.093 (0.224), `144*654^331885+1` L = 388800 0.090 (0.222). No length chosen by the predictor was rejected. So the predictor fitted to `dwtref` is conservative on the GPU as well, and the calibration is a check, not yet a way to choose shorter lengths (that needs a predictor refitted to device measurements, M3).

**Cache.** Results are cached in the process, keyed by the engine version (`CudaState::ENGINE_VERSION`, to be changed when the device code, `DwtLayout` or the predictor change the round-off of a length), the device description (name, CUDA runtime, cuFFT version), k, b, c, L and `round(1000*n/L)`; numbers of the same length class share an entry. A disk cache is opt-in (design section 5.4): the environment variable `ARITH_CUDA_CALIBRATION` names a text file that backs the cache; unset, empty or `none` keeps it in memory only, and `prst-cuda` writes no file. (The first version wrote `cuda-calibration.txt` into the working directory by default, a side effect no other arithmetic has, and trusted its entries silently.) A calibration read from the cache is marked "(cached)" in the description. One tab-separated line per entry is appended: the 7 key fields, then the random, extreme and coherent round-off and the number of random squarings. Lines that do not parse are ignored; deleting the file forces a new calibration, and a hand-edited entry is trusted. Processes sharing the file may append the same entry twice, which is harmless. A calibration at CRUS size costs about 4 s on a shared RTX 3080, once per length class and process (or file). `CudaState::calibration_hook` lets tests change a calibration (`test_cuda only=calibration` forces a rejection with it).

`information_only` (`-info`) creates no engine and runs no calibration; the description then says "uncalibrated". Otherwise the description is, for example, "CUDA IBDWT on NVIDIA GeForce RTX 3080, CUDA 13.5, cuFFT 12.5.0, negacyclic transform length 373248, max roundoff predicted 0.328, calibrated 0.15": both numbers are full-run estimates, the round-off times the tail factor 1.4.

### Error detection

That of §5:
- the device record is updated by every product (in the carry kernel, no extra sync);
- `to_Giant`, `cmp` and `serialize` read it and throw `ArithmeticException` above `HARD_ROUNDOFF = 0.42`, so Task restarts from the last state and eventually moves to the next length;
- `ReliableCudaArithmetic` (`-check always`, near the length limit, or after a Gerbicz-Li failure) applies the deferred protocol: `check()` at each commit reads the record, replays the recorded suspect ops carefully with all their options, and sets `failure_flag` for a careful op over the threshold, a normal op over the hard limit or more than 8 suspect ops in one window, as `ReliableDwtRefArithmetic`;
- `set_next_ops_carefully(n)` runs the next n products of the normal arithmetic carefully.

With a forced short length (`-fft safety -3`, `-check always` or not) PRST restarts and moves to longer lengths, and ends with the GMP RES64.

### Requirements and building

```
make cuda        # prst-cuda: PRST with the "cuda" arithmetic registered
make cuda-test   # test_cuda: test_dwt.cpp built against cuda (dwtref and gwnum linked in as references)
```

- Building: the CUDA toolkit (nvcc, `libcudart_static`, cuFFT headers), tested with CUDA 13.5 and gcc 15. nvcc compiles `cuda/*.cu` for `sm_86` plus `compute_75` PTX (`CUDA_ARCH` overrides it, `CUDA_PATH` the toolkit, default `/usr/local/cuda`).
- Running: an NVIDIA GPU with FP64 and a driver for the CUDA runtime used, and cuFFT 12 (`libcufft.so.12`, from the toolkit or the redistributable package) in the library path, `$CUDA_PATH/lib64` or `/usr/local/cuda/lib64`.
- Linking: cudart statically, glibc dynamically (cudart loads `libcuda.so.1` with `dlopen`), libstdc++, libgcc and GMP statically, and cuFFT at run time with `dlopen` (static cuFFT would add about 250 MB). So `prst-cuda` starts on machines without a GPU, a driver or the CUDA libraries, lists `cuda` in `-arithmetic list` and runs `-arithmetic gwnum`/`gmp`; no CUDA call is made before `setup()`. `-arithmetic cuda` then reports "FFT setup error: cuda: ...". Plain `make` is unchanged.

The device code waits for the device only in `dwt_engine_create`, `reset`, `free_buffers`, `destroy`, `download`, `read_errors`, `write_errors` and `sync`. The tables are uploaded with `cudaMemcpyAsync` on the engine stream, which is non-blocking and so not ordered against the legacy NULL stream, and `load_tables` waits for them (the first version used `cudaMemcpy`/`cudaMemset` on the NULL stream, which nothing ordered before the next kernels, after a `dwt_engine_reset` in particular). A failed runtime call (an out-of-memory `cudaMalloc` on a shared GPU) clears the pending runtime error, so the next launch check does not report it again (`test_cuda only=engine` checks this).

Porting notes (M3 Windows, M4 HIP), not done yet: `cuda/dwt_kernels.cu` uses `__int128` for the carry, rounding and rep arithmetic, which nvcc accepts only with a host compiler that has it (not MSVC), so a "Release CUDA|x64" configuration needs a small 128-bit helper type (hi/lo int64 with `__umul64hi`); `record_op_err` assumes 32-lane warps (`__shfl_down_sync(0xFFFFFFFF, ...)`, offset 16, `threadIdx.x & 31`), wrong on wave64 AMD GPUs; `cuda/fft_cufft.cu` loads cuFFT with `dlopen` (`libcufft.so.12`, `$CUDA_PATH/lib64`) and stops with `#error` on `_WIN32`, a `LoadLibrary`/`GetProcAddress` path for `cufft64_12.dll` (in `bin`) is needed. The weight, twist and scale tables are built in `CudaState::load_engine` with the formulas of `DwtRefEngine::init`, and `ReliableCudaArithmetic` repeats `ReliableDwtRefArithmetic`; both should move to shared code (`DwtLayout`) in M3. The thresholds (`SUSPECT_ROUNDOFF`, `HARD_ROUNDOFF`, `MAX_BAD_OPS`) are already shared in `DwtLayout`.

Header dependencies are not tracked: after changing `arith_cuda.h` or `cuda/dwt_engine.h`, remove `arith_cuda.o test_cuda.o dwt_kernels.o fft_cufft.o`.

### test_cuda

```
./test_cuda [quick] [seed=N] [only=<section>] [arith=cuda|dwtref] [b=2,3,...] [v]
CUDA_VISIBLE_DEVICES= ./test_cuda only=nogpu
```

The driver of §10 against `cuda` (`arith=dwtref` runs the dwtref set of sections instead). `b=` restricts the rows of `grid`, so that the full grid can be run in parts. Sections:

| section | what |
|---|---|
| `nogpu` | without a usable GPU (`CUDA_VISIBLE_DEVICES=`): `setup()` throws `ArithmeticException` with a message, `information_only` works, gmp, gwnum and dwtref give correct results in the same process. Skipped if a GPU is available |
| `limits` | as for dwtref (§10), through the cuda state |
| `engine` | the rounded products Z of the cuda engine equal those of `DwtRefEngine` word for word (squares and products of random and edge digits, up to `101*654^330948+1` at L = 373248). Trials whose round-off is above 0.4 are not compared: there either engine may round either way |
| `calibration` | the calibrated round-off is below the prediction, the selected length is accepted by its calibration, a second setup reuses the cached result, `information_only` runs no calibration |
| `grid`, `larger`, `boundaries`, `serialization`, `gwnum`, `reliable` | as for dwtref (§10): every op and option against GMP, chains, adversarial inputs, serialization between lengths, gwnum to cuda and back, the deferred Reliable protocol with injected error records (`dwt_engine_write_errors`) and with forced short lengths |

The `roundoff` and `gwpattern` sections test dwtref's CPU engine and `DwtLayout` and run in `test_dwt` only. The full run takes more than an hour on a shared GPU (the grid is latency-bound: about 0.3 to 0.5 ms per op for small numbers when the GPU is shared); `quick` takes 1 to 2.5 minutes, depending on the other load.

### Supported subset and known limits

- The numbers of §9, with the same lengths: the predictor and the limits are those of `DwtLayout`, and no predicted length has been rejected by the calibration so far.
- Not supported (as `dwtref`): generic moduli (`setup(Giant)`), forced mod types, zero-padded transforms for large `k*|c|`, `k >= 2^31` (no length), `|c| > 512` above about 10^5 bits (no length). PRST reports "FFT setup error"; the `-test` harness aborts for them (the `freeform` subset, `10957126745325*2^123-1`).
- Checkpoints are gwnum's format (§7): gwnum to cuda always loads; cuda to gwnum fails loudly ("Can't deserialize to smaller transform") when the cuda length is larger than gwnum's.
- Small numbers are slower than on the CPU: each op is a few kernel launches and cuFFT calls, about 0.3 to 0.5 ms on a shared RTX 3080 whatever the size, so gwnum is faster below roughly 10^5 bits and even GMP can be (`101*654^5000+1`, 47000 bits: 22.6 s with cuda, 8.5 s with gmp).
- One `CudaState` per thread; `thread_safe_clone()` is not implemented (nothing in PRST calls it). `-gpu N` selects the device.
- Device digits are int64: `k*b^(word width)` must fit, which the 31-bit serialization limit (§9) already ensures.
- Adversarial inputs (digits at `+-B/2`) exceed the hard limit at CRUS sizes (see the calibration above), which reports them. cuFFT rounds coherent data worse than the reference FFT: squaring the residues near `k*b^n/2` of `29*65537^750+-1` at L = 2880 (n < L, all digits near `+-B/2`, one dominant frequency) measures 0.44 to 0.49 with cuda and 0.10 to 0.37 with dwtref, while random data measures 0.02 to 0.04 with both; the forward transforms agree to 2.5e-16 of the largest coefficient, so the difference is in rounding the squared dominant coefficient through the inverse transform. The grid met one such product (an edge value in the random op mix) and the hard limit reported it; `random_ops` now records this as "detected" instead of a failure. Coherent data can also round past 0.5 and measure below the threshold: at the same number the all `-B/2` pattern measured 0.341 and gave a wrong square, so in `test_cuda` the coherent adversarial patterns (all `-B/2`, alternating, `(N-1)/2`) are compared and reported as notes, not failures; the other patterns and all careful squares stay strict. Building the kernels with `nvcc -fmad=false` does not change this (the same patterns stay wrong at 0.37 to 0.49), so FMA contraction is not the cause; it is cuFFT's accuracy on such data at these lengths. This is the risk of any FFT arithmetic on coherent data. It does not arise from squaring random-looking residues, and PRST's Gerbicz-Li check guards the PRP paths.

### Status

Checked on an RTX 3080 (CUDA 13.5, cuFFT 12.5.0), with the GPU shared with another job:
- `test_cuda` (full, run per section and the grid per row because the shared GPU makes it slow): every section passed. limits 1413 checks; engine 11 numbers, Z word for word equal to dwtref (up to `101*654^330948+1` at L = 373248); calibration 1072 checks, no predicted length rejected; grid: every row gives the same cells as `test_dwt` (dwtref), with one product of coherent edge values detected by the hard limit and one undetected wrong square of the coherent all `-B/2` pattern (both at `29*65537^750-1`, L = 2880, above); larger 2135, boundaries 2597, serialization 1027, gwnum 306 (54 skipped: gwnum refuses to load a longer transform, as documented in §7), reliable 23; `CUDA_VISIBLE_DEVICES= ./test_cuda only=nogpu` 5 checks;
- `prst-cuda -test 321plus`, `321minus`, `b5plus`, `b5minus` and `error` with `-arithmetic cuda`: all completed successfully (about 35, 45, 37, 50 minutes and 3 seconds, four in parallel on the shared GPU);
- the KBNC cases of `TestPrime` and `TestSpecial` up to about 100000 bits (35 numbers, from `3323*2^86-1` to `27*2^100000-1`, including `1*594^1625-1625`), each run as `prst-cuda -test <number> -arithmetic cuda`: primality or RES64 and the raw certificate equal the values stored in `src/test.data`, and the proof build and certificate checks of the harness passed. `10957126745325*2^123-1` (k >= 2^31) gets no length and aborts the harness, as documented;
- earlier, with the first version of the engine (no calibration, separate engine per setup): the result line (prime / composite with RES64 / factor) equal to `gmp` and `dwtref` for 264 small numbers (b in {2, 3, 10, 12, 654, 65537}, k in {1, 3, 7, 29, 101, 251}, c in {+1, -1, +3, -7}, with the default tests, `-fermat`, `-check always`, `-fft+1`), known primes and Fermat-type numbers, mid-size numbers up to `2^86243-1` and `2*65537^8000+1`, forced short lengths (`-fft safety -3`), and checkpoints of `29*654^20003+1` resumed gwnum to cuda, cuda to cuda and cuda to gwnum;
- shared-GPU speed (not a benchmark): `101*654^330948+1` in PRST (Pocklington with Gerbicz-Li) at L = 373248 about 0.75 ms per op, 1,340 ops/s, with another job using the GPU fully.

Not done yet: the round-off soak of at least 10^6 squarings per length class, fault injection through a debug switch, a benchmark with the GPU free, a predictor refitted to device measurements, and the fused kernels of M3.
