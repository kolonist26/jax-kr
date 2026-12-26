(numerical-accuracy)=
# 수치 정확도

<!--* freshness: { reviewed: '2026-09-18' } *-->

이 문서는 JAX 수학 함수의 정확도를 정리합니다.

## 측정 방법과 용어

- **마지막 자리 단위(Units in the Last Place, ULP)**: 오차는 더 높은 정밀도의 기준값과 비교해 ULP 단위로 측정합니다. 64비트 미만 타입(`bfloat16`, `float16`, `float32`)의 기준값은 배정밀도(`float64`)로 계산하고, `float64`의 기준값은 {mod}`mpmath`를 사용해 100비트 정밀도로 계산합니다. 유효숫자(significand)가 $p$비트이고 정규(normal) 지수 범위가 $[e_{\min}, e_{\max}]$인 대상 형식에서 $\operatorname{ulp}(r) = 2^{\min(\max(\lfloor \log_2 |r| \rfloor, e_{\min}), e_{\max}) - (p - 1)}$입니다. 오차 상한이 $0.5$ ULP이면 올바르게 반올림된(correctly rounded) 결과입니다.
  - **오버플로와 무한대**: 기준값이 최근접 짝수 반올림(round-to-nearest-even)의 오버플로 임계값 $2^{e_{\max} + 1} - \frac{1}{2}\operatorname{ulp}(\text{max\_float})$ 이상이면 $\pm\infty$로 오버플로하는 것으로 간주하므로, 계산 결과가 $\pm\infty$이면 오차는 $0$ ULP입니다. 기준값이 유한하면서 최상위 정규 이진 구간(binade) 이상이고($|r| \ge 2^{e_{\max}}$) 계산 결과의 부호가 기준값과 같을 때, 오버플로 임계값을 넘나드는 반올림(임계값 바로 아래에서 $\pm\infty$가 계산되거나, 임계값 이상에서 $\pm\text{max\_float}$ 같은 유한한 결과가 계산되는 경우)은 $\pm\infty$를 $\pm 2^{e_{\max} + 1} = \pm(\text{max\_float} + 1\text{ ULP})$ 위치에 두고 연속적으로 측정합니다.
- **전수 테스트와 표본 테스트**:
  - 16비트 타입(`bfloat16`, `float16`)과 32비트 타입(`float32`)의 단항 연산은 모든 비트 패턴(최대 $2^{32}$개 입력)에 대한 전수 테스트로 상한을 검증합니다.
  - `float32`의 이항 연산과 `float64`의 모든 연산은 입력 표본을 테스트해 상한을 추정합니다. 표본은 특수한 지점(0, $\pm 1$, $\pm\infty$, 비정규/정규 경계, 극점, 근사 임계값 등)과 그 근처의 값, 그리고 모든 지수에 걸쳐 뽑은 무작위 부동소수점 값으로 이루어집니다. 표본 추출로는 최악의 입력을 반드시 찾아낸다고 보장할 수 없으므로, 이 값들은 최대 오차에 대한 경험적 상한입니다.
- **0으로 플러시(Flush-To-Zero, FTZ)와 비정규(subnormal) 값**: GPU에서, 그리고 모든 플랫폼의 `float16`에서는 기본적으로 점진적 언더플로(gradual underflow)가 유지됩니다(`ftz=False`). CPU와 TPU에서는 `bfloat16`, `float32`, `float64`의 비정규 부동소수점 입력과 출력($|v| < 2^{e_{\min}}$)이 보통 기본적으로 0으로 플러시됩니다(`ftz=True`).
  - 점진적 언더플로가 유지될 때(`ftz=False`) 비정규 값은 표준 수직선 위에서 비정규 양자 $\operatorname{ulp}_{\text{tiny}} = 2^{e_{\min} - (p - 1)}$을 기준으로 측정합니다.
  - 출력이 0으로 플러시될 때(`ftz=True`) $|c| < 2^{e_{\min}}$이고 $|r| < 2^{e_{\min}}$인 값의 쌍은 모두 오차가 $0$ ULP입니다. 또한 비정규 영역을 가로지르는 거리는 표현할 수 없는 구간 $[-(2^{e_{\min}} - \operatorname{ulp}_{\text{tiny}}), +(2^{e_{\min}} - \operatorname{ulp}_{\text{tiny}})]$을 $0$으로 축소합니다. 그래서 FTZ에서 표현할 수 있는 인접한 값 $(-2^{e_{\min}}, 0.0, +2^{e_{\min}})$은 인위적인 $(2^{p-1} - 1)$ ULP 간극이 생기는 대신 서로 $1$ ULP 간격으로 놓입니다.
- **하드웨어 플랫폼**:
  - **CPU**: x86_64.
  - **NVIDIA GPU**: H100 및 B200.
  - **TPU**: TPU v2–v5e, TPU v5p, TPU v6e, TPU 7x.

---

## `bfloat16` 정확도

`bfloat16`의 최대 오차(마지막 자리 단위, ULP):

| 함수 | CPU | NVIDIA GPU | TPU v2–v5e | TPU v5p | TPU v6e | TPU 7x |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| {func}`~jax.lax.acos` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.acosh` | 2.0 | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.acospi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.asin` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.asinh` | 1.5 | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.asinpi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.atan` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.atan2` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.atan2pi` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.atanh` | 1.5 | 0.5 | 1.0 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.atanpi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.bessel_i0e` | 1.0 | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.bessel_i1e` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.cbrt` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.cos` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.cosh` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.cospi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.digamma` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.erf` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.erf_inv` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.erfc` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.erfc` (`highest`) | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.exp` | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.exp` (`highest`) | 0.5 | 1.0 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.exp2` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.exp2` (`highest`) | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.exp2m1` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.expm1` | 0.5 | 0.5 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.expm1` (`highest`) | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.lgamma` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.log` | 0.5 | 0.5 | 1.0 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.log1p` | 0.5 | 0.5 | 1.0 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.log2` | 0.5 | 0.5 | 1.0 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.log2` (`highest`) | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.log2p1` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.logistic` | 2.5 | 2.0 | 1.0 | 1.0 | 0.5 | 63.0 |
| {func}`~jax.lax.logistic` (`highest`, `jax_accurate_logistic`) | 2.0 | 2.0 | 1.0 | 1.0 | 1.0 | 0.5 |
| {func}`~jax.lax.pow` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.reciprocal` | 0.5 | 0.5 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.rsqrt` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.sin` | 0.5 | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.sinh` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.sinpi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.sqrt` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.square` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.tan` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.tanh` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.tanpi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.numpy.deg2rad` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.numpy.hypot` | 1.5 | 1.5 | 1.0 | 1.0 | 0.5 | 1.0 |
| {func}`~jax.numpy.log10` | 2.0 | 2.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.numpy.rad2deg` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.numpy.sinc` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.scipy.special.cosm1` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.scipy.special.erfcinv` | 1.0 | 1.0 | 1.0 | 0.5 | 1.0 | 0.5 |
| {func}`~jax.scipy.special.erfcx` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.scipy.special.gamma` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.scipy.special.ndtri_exp` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |

---

## `float16` 정확도

`float16`의 최대 오차(마지막 자리 단위, ULP):

| 함수 | CPU | NVIDIA GPU | TPU v2–v5e | TPU v5p | TPU v6e | TPU 7x |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| {func}`~jax.lax.acos` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.acosh` | 2.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.acospi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.asin` | 0.5 | 1.0 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.asinh` | 1.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.asinpi` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.atan` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.atan2` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.atan2pi` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.atanh` | 1.5 | 0.5 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.atanpi` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.bessel_i0e` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.bessel_i1e` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.cbrt` | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.cos` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.cosh` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.cospi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.digamma` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.erf` | 1.0 | 1.0 | 0.5 | 0.5 | 1.0 | 1.0 |
| {func}`~jax.lax.erf_inv` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.erfc` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.exp` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.exp` (`highest`) | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.exp2` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.exp2` (`highest`) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.exp2m1` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.expm1` | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.expm1` (`highest`) | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.lgamma` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.log` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.log1p` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.log2` | 0.5 | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.log2` (`highest`) | 0.5 | 0.5 | 0.5 | 0.5 | 1.0 | 1.0 |
| {func}`~jax.lax.log2p1` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.logistic` | 2.0 | 2.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.logistic` (`highest`, `jax_accurate_logistic`) | 2.0 | 2.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.pow` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.reciprocal` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.rsqrt` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.sin` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.sinh` | 1.0 | 0.5 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.sinpi` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.sqrt` | 0.5 | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.square` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.lax.tan` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.lax.tanh` | 0.5 | 0.5 | 1.0 | 1.0 | 0.5 | 0.5 |
| {func}`~jax.lax.tanpi` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.numpy.deg2rad` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.numpy.hypot` | 1.5 | 1.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.numpy.log10` | 1.5 | 1.5 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.numpy.rad2deg` | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 |
| {func}`~jax.numpy.sinc` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| {func}`~jax.scipy.special.cosm1` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.scipy.special.erfcinv` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.scipy.special.erfcx` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.scipy.special.gamma` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| {func}`~jax.scipy.special.ndtri_exp` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

---

## `float32` 정확도

`float32`의 최대 오차(마지막 자리 단위, ULP):

| 함수 | CPU | NVIDIA GPU | TPU v2–v5e | TPU v5p | TPU v6e | TPU 7x | 비고 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| {func}`~jax.lax.acos` | 1.0 | 1.5 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.acosh` | 3.5 | 2.5 | 4031.0 | 61.0 | 4.5 | 5.0 | |
| {func}`~jax.lax.acospi` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.asin` | 1.0 | 1.5 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.asinh` | 2.0 | 2.0 | 4034.5 | 62.5 | 3.5 | 3.5 | |
| {func}`~jax.lax.asinpi` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.atan` | 4.0–5.5 | 1.5 | 2.5 | 2.5 | 2.5 | 2.5 | CPU 상한은 AMD와 Intel에 따라 다름 |
| {func}`~jax.lax.atan2` | 0.5 | 3.0 | 3.5 | 3.5 | 3.5 | 3.5 | |
| {func}`~jax.lax.atan2pi` | 2.0 | 3.0 | 3.5 | 3.0 | 3.0 | 3.0 | |
| {func}`~jax.lax.atanh` | 2.0 | 3.5 | 2183.5 | 43.0 | 3.5 | 3.5 | |
| {func}`~jax.lax.atanpi` | 2.0 | 2.0 | 2.5 | 2.5 | 2.5 | 2.0 | |
| {func}`~jax.lax.bessel_i0e` | 2.0 | 2.5 | 3.0 | 3.0 | 2.0 | 2.0 | |
| {func}`~jax.lax.bessel_i1e` | 2.0 | 2.5 | 3.0 | 3.0 | 2.0 | 2.0 | |
| {func}`~jax.lax.cbrt` | 0.5 | 1.5 | 4.5 | 4.5 | 1.5 | 1.5 | |
| {func}`~jax.lax.cos` | 0.5 | 2.0 | 3.5 | 3.5 | 3.5 | 3.0 | |
| {func}`~jax.lax.cosh` | 1.0 | 2.5 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.cospi` | 1.0 | 2.0 | 1.5 | 1.5 | 1.5 | 1.5 | |
| {func}`~jax.lax.digamma` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.erf` | 7.0 | 6.5 | 7.5 | 8.5 | 1.5 | 1.5 | |
| {func}`~jax.lax.erf_inv` | 65.0 | 65.0 | 427.0 | 65.5 | 65.0 | 65.5 | |
| {func}`~jax.lax.erf_inv` (`jax_accurate_erf_inv`) | 2.0 | 2.5 | 427.0 | 5.5 | 2.5 | 2.5 | `jax.config.update('jax_accurate_erf_inv', True)` |
| {func}`~jax.lax.erfc` | 7.0 | 7.5 | 69.0 | 62.5 | 9.5 | 9.0 | |
| {func}`~jax.lax.erfc` (`highest`) | 1.5 | 2.0 | 2.0 | 2.0 | 2.0 | 2.0 | `accuracy=lax.AccuracyMode.HIGHEST` |
| {func}`~jax.lax.exp` | 1.5 | 2.0 | 116.0 | 109.5 | 64.5 | 65.0 | |
| {func}`~jax.lax.exp` (`highest`) | 1.5 | 2.0 | 1.5 | 1.5 | 1.5 | 1.5 | `accuracy=lax.AccuracyMode.HIGHEST` |
| {func}`~jax.lax.exp2` | 1.0 | 2.5 | 61.0 | 65.5 | 1.5 | 1.5 | |
| {func}`~jax.lax.exp2` (`highest`) | 1.0 | 2.5 | 1.5 | 1.5 | 1.5 | 1.5 | `accuracy=lax.AccuracyMode.HIGHEST` |
| {func}`~jax.lax.exp2m1` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.expm1` | 1.0 | 1.5 | 1772.0 | 1357.5 | 3.5 | 3.5 | |
| {func}`~jax.lax.expm1` (`highest`) | 1.0 | 1.5 | 1.0 | 1.0 | 1.0 | 1.0 | `accuracy=lax.AccuracyMode.HIGHEST` |
| {func}`~jax.lax.lgamma` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.log` | 1.5 | 1.0 | 4030.5 | 62.0 | 2.5 | 2.5 | |
| {func}`~jax.lax.log1p` | 2.0 | 1.0 | 4034.0 | 63.0 | 3.0 | 3.0 | |
| {func}`~jax.lax.log2` | 0.5 | 1.0 | 5159.0 | 56.5 | 1.5 | 1.5 | |
| {func}`~jax.lax.log2` (`highest`) | 0.5 | 1.0 | 3.0 | 3.0 | 1.5 | 1.5 | `accuracy=lax.AccuracyMode.HIGHEST` |
| {func}`~jax.lax.log2p1` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.logistic` | 2.5 | 4.0 | 243.0 | 124.0 | 65.5 | 64.0 | |
| {func}`~jax.lax.logistic` (`highest`, `jax_accurate_logistic`) | 2.5 | 4.0 | 4.0 | 3.5 | 4.0 | 4.0 | `accuracy=lax.AccuracyMode.HIGHEST`, `jax.config.update('jax_accurate_logistic', True)` |
| {func}`~jax.lax.pow` | 1.0 | 2.0 | 218.5 | 204.0 | 210.0 | 209.0 | |
| {func}`~jax.lax.reciprocal` | 0.5 | 1.0 | 198.0 | 40.0 | 1.5 | 1.5 | |
| {func}`~jax.lax.rsqrt` | 1.0 | 2.0 | 2.5 | 2.5 | 1.5 | 1.0 | |
| {func}`~jax.lax.sin` | 0.5 | 1.5 | 3.5 | 3.5 | 3.5 | 3.5 | |
| {func}`~jax.lax.sinh` | 1.0 | 3.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.lax.sinpi` | 1.0 | 2.0 | 1.5 | 1.5 | 1.5 | 1.5 | |
| {func}`~jax.lax.sqrt` | 0.5 | 1.0 | 3.0 | 3.0 | 2.0 | 2.0 | |
| {func}`~jax.lax.square` | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | |
| {func}`~jax.lax.tan` | 0.5 | 3.5 | 6.5 | 7.0 | 5.5 | 5.5 | |
| {func}`~jax.lax.tanh` | 5.0 | 5.5 | 1365.5 | 92.0 | 1.5 | 1.5 | |
| {func}`~jax.lax.tanpi` | 2.0 | 3.0 | 3.0 | 3.0 | 3.0 | 3.0 | |
| {func}`~jax.numpy.deg2rad` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.numpy.hypot` | 1.5 | 2.0 | 3.5 | 3.5 | 2.5 | 2.5 | |
| {func}`~jax.numpy.log10` | 2.5 | 2.5 | 6213.0 | 57.0 | 3.0 | 3.0 | |
| {func}`~jax.numpy.rad2deg` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.numpy.sinc` | 2.5 | 3.5 | 4.0 | 4.0 | 4.0 | 3.5 | |
| {func}`~jax.scipy.special.cosm1` | 2.0 | 4.5 | 7.0 | 7.0 | 7.0 | 6.5 | |
| {func}`~jax.scipy.special.erfcinv` | 2.5 | 3.0 | 427.0 | 6.0 | 3.0 | 3.0 | |
| {func}`~jax.scipy.special.erfcx` | 3.5 | 4.0 | 4.0 | 4.0 | 4.5 | 4.5 | |
| {func}`~jax.scipy.special.gamma` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | |
| {func}`~jax.scipy.special.ndtri` | 2.5 | 3.0 | 302.0 | 5.0 | 3.0 | 3.0 | |
| {func}`~jax.scipy.special.ndtri_exp` | 3.0 | 3.5 | 3.5 | 3.5 | 3.5 | 3.5 | |

---

## `float64` 정확도

`float64`의 최대 오차(마지막 자리 단위, ULP)입니다.

```{note}
16비트 타입과 float32 단항 연산의 상한은 전수 테스트로 구한 값이지만, float32 이항 연산과 float64의 상한은 경험적 상한입니다.
아래 표에는 TPU 열이 없습니다. TPU에서는 XLA가 double-float 표현으로 float64 값을 에뮬레이션합니다. {ref}`tpu-float64`를 참고하세요.
```

| 함수 | CPU | NVIDIA GPU |
|:---|:---:|:---:|
| {func}`~jax.lax.acos` | 1.5 | 2.0 |
| {func}`~jax.lax.acosh` | 3.5 | 3.0 |
| {func}`~jax.lax.acospi` | 1.0 | 1.0 |
| {func}`~jax.lax.asin` | 1.5 | 2.5 |
| {func}`~jax.lax.asinh` | 2.5 | 2.5 |
| {func}`~jax.lax.asinpi` | 1.0 | 1.0 |
| {func}`~jax.lax.atan` | 3.5 | 2.5 |
| {func}`~jax.lax.atan2` | 0.5 | 2.0 |
| {func}`~jax.lax.atan2pi` | 2.0 | 2.0 |
| {func}`~jax.lax.atanh` | 2.5 | 3.5 |
| {func}`~jax.lax.atanpi` | 2.0 | 2.0 |
| {func}`~jax.lax.bessel_i0e` | 2.0 | 2.0 |
| {func}`~jax.lax.bessel_i1e` | 2.0 | 2.0 |
| {func}`~jax.lax.cbrt` | 0.5 | 1.5 |
| {func}`~jax.lax.cos` | 0.5 | 2.0 |
| {func}`~jax.lax.cosh` | 2.0 | 2.5 |
| {func}`~jax.lax.cospi` | 1.0 | 1.5 |
| {func}`~jax.lax.digamma` | 1.0 | 1.0 |
| {func}`~jax.lax.erf` | 2.5 | 2.5 |
| {func}`~jax.lax.erf_inv` | 500000.0 | 500000.0 |
| {func}`~jax.lax.erf_inv` (`jax_accurate_erf_inv`) | 2.5 | 2.5 |
| {func}`~jax.lax.erfc` | 10.0 | 10.0 |
| {func}`~jax.lax.erfc` (`highest`) | 2.0 | 2.0 |
| {func}`~jax.lax.exp` | 1.5 | 1.5 |
| {func}`~jax.lax.exp2` | 1.0 | 1.0 |
| {func}`~jax.lax.exp2m1` | 1.0 | 1.0 |
| {func}`~jax.lax.expm1` | 1.0 | 1.5 |
| {func}`~jax.lax.lgamma` | 1.0 | 1.0 |
| {func}`~jax.lax.log` | 1.5 | 1.5 |
| {func}`~jax.lax.log1p` | 2.0 | 1.5 |
| {func}`~jax.lax.log2` | 0.5 | 1.5 |
| {func}`~jax.lax.log2p1` | 1.0 | 1.0 |
| {func}`~jax.lax.logistic` | 3.5 | 2.5 |
| {func}`~jax.lax.logistic` (`highest`, `jax_accurate_logistic`) | 2.5 | 2.5 |
| {func}`~jax.lax.pow` | 1.0 | 1.5 |
| {func}`~jax.lax.reciprocal` | 0.5 | 0.5 |
| {func}`~jax.lax.rsqrt` | 1.5 | 1.5 |
| {func}`~jax.lax.sin` | 0.5 | 2.5 |
| {func}`~jax.lax.sinh` | 2.0 | 2.5 |
| {func}`~jax.lax.sinpi` | 1.0 | 1.5 |
| {func}`~jax.lax.sqrt` | 0.5 | 0.5 |
| {func}`~jax.lax.square` | 0.5 | 0.5 |
| {func}`~jax.lax.tan` | 0.5 | 2.5 |
| {func}`~jax.lax.tanh` | 7.0 | 3.5 |
| {func}`~jax.lax.tanpi` | 1.5 | 2.0 |
| {func}`~jax.numpy.deg2rad` | 1.0 | 1.0 |
| {func}`~jax.numpy.hypot` | 1.5 | 1.5 |
| {func}`~jax.numpy.log10` | 2.0 | 2.5 |
| {func}`~jax.numpy.rad2deg` | 1.0 | 1.0 |
| {func}`~jax.numpy.sinc` | 2.0 | 2.0 |
| {func}`~jax.scipy.special.cosm1` | 2.0 | 4.0 |
| {func}`~jax.scipy.special.erfcinv` | 2.5 | 2.5 |
| {func}`~jax.scipy.special.erfcx` | 3.0 | 3.0 |
| {func}`~jax.scipy.special.gamma` | 1.0 | 1.0 |
| {func}`~jax.scipy.special.ndtri` | 2.0 | 2.0 |
| {func}`~jax.scipy.special.ndtri_exp` | 2.5 | 2.5 |

(tpu-float64)=
### TPU의 `float64`

TPU에는 IEEE binary64를 네이티브로 지원하는 하드웨어가 없습니다. `jax_enable_x64`를 활성화하면 XLA는 TPU에서 `float32` 값 한 쌍을 사용해 `float64`를 에뮬레이션합니다. 이 쌍은 계산하지 않은 합 `hi + lo`를 나타냅니다(double-float 표현이며, XLA에서는 `ef57`이라고 합니다). 여기서 `hi = float32(x)`는 최근접 짝수로 반올림한 값이고 `lo = float32(x - float64(hi))`입니다. `complex128`의 실수부와 허수부에도 같은 표현을 사용합니다(반면 `int64`와 `uint64`는 정확한 64비트 정수 에뮬레이션을 사용합니다).

이 표현은 IEEE binary64와 수치적으로 몇 가지 차이가 있습니다:

- **정밀도**: `float32` 지수 범위 안쪽에 충분히 들어오는 정규 값에서는 `hi`가 유효숫자 24비트를 제공하고 `lo`가 (부호 비트를 포함해) 최소 25비트를 추가로 제공합니다. 따라서 저장된 값은 유효숫자를 최소 49비트 유지합니다(IEEE binary64는 53비트입니다). 에뮬레이션된 산술 연산(덧셈, 뺄셈, 곱셈, 나눗셈, 행렬 곱셈 등)의 정확도는 연산에 따라 다르지만 일반적으로 대략 48비트 이하입니다.
- **지수 범위와 0으로 플러시**: `hi`와 `lo`는 모두 11비트 binary64 지수가 아니라 8비트 `float32` 지수를 사용하므로, 유한한 값의 범위가 대략 $3.4 \times 10^{38}$으로 제한됩니다. `float32` 최댓값보다 큰 값은 전송할 때 `inf`로 오버플로하고(예: `1e300`은 `inf`가 됩니다), `float32` 정규 최솟값($2^{-126} \approx 1.18 \times 10^{-38}$)보다 작은 값은 TPU 산술 연산 중에 `0.0`으로 플러시됩니다(예: `1e-300`은 `0.0`이 됩니다). TPU의 `float32` 산술은 비정규 값을 0으로 플러시하고 $|\text{lo}| \le 2^{-24}|\text{hi}|$이므로, 크기가 $2^{-102} \approx 2 \times 10^{-31}$보다 작으면 `lo`가 0으로 플러시되어 작은 값의 실질적인 정밀도는 `float32` 수준(24비트)으로 떨어집니다.
- **오버플로 동작**: 에뮬레이션된 `float64` 산술의 오버플로는 결과가 무한대가 되는 IEEE 의미론을 따른다고 보장되지 않으며, 연산에 따라 다릅니다. 특히 덧셈, 뺄셈, 곱셈에서 오버플로가 발생하면(그리고 `float32` 최댓값에 아주 가까운 일부 곱셈에서는) `inf`가 아니라 `nan`이 나올 수 있습니다.
- **`finfo`**: {func}`jax.numpy.finfo`는 장치가 아니라 명목상의 dtype을 설명합니다. `jnp.finfo(jnp.float64)`는 TPU를 포함한 모든 백엔드에서 IEEE binary64의 한계값을 보고합니다.
