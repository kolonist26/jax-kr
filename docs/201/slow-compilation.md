(jax-201-slow-compilation)=
# 느린 JAX 트레이싱과 XLA 컴파일 디버깅

<!--* freshness: { reviewed: '2026-06-11' } *-->

이 가이드에서는 JAX와 XLA 플래그로 느린 트레이싱(tracing)과 컴파일을 진단하는 방법과, 성능에서 흔히 빠지는 함정을 피하는 방법을 다룹니다.

---

## 1. 진단용 플래그 설정하기

JAX에는 트레이싱과 컴파일 시간을 로그로 남기는 설정 옵션이 여러 개 내장되어 있습니다. 환경 변수, Python API 호출(`jax.config.update`), ABSL 명령줄 플래그(`jax.config.config_with_absl()`을 호출한 경우)로 켤 수 있습니다.

### 컴파일과 캐시 미스 로깅

* **`jax_log_compiles`**: 트레이싱, 로우어링(lowering), 컴파일에 걸린 시간을 경고로 기록합니다. 플래그를 설정하지 않아도(기본값) 걸린 시간은 디버그 메시지로 기록됩니다.

* **`jax_explain_cache_misses`**: JAX가 인메모리 트레이싱 캐시나 영구 컴파일 캐시에서 미스를 낼 때마다 그 이유를 기록합니다. JAX가 함수를 *왜* 다시 트레이싱하거나 다시 컴파일했는지 알아낼 때 사용하세요.

* **`jax_dump_ir_to`**: JAX가 IR 텍스트 파일을 덤프할 디렉터리를 지정합니다.

* **`jax_dump_ir_modes`**: 덤프할 IR 형식을 쉼표로 구분한 목록입니다. 유용한 모드로 `eqn_count_pprof`가 있습니다.

```python
import jax
jax.config.update("jax_log_compiles", True)
jax.config.update("jax_explain_cache_misses", True)
jax.config.update("jax_dump_ir_to", "/tmp/jax_ir")  # 또는 "sponge"
jax.config.update("jax_dump_ir_modes", "eqn_count_pprof")
```

```bash
# 또는 환경 변수로 설정
JAX_LOG_COMPILES=1 JAX_EXPLAIN_CACHE_MISSES=1 JAX_DUMP_IR_TO=/tmp/jax_ir JAX_DUMP_IR_MODES=eqn_count_pprof python my_script.py
```

생성된 로그는 길 수 있습니다. LLM을 활용하면 로그를 요약해 느린 단계를 찾고 문제를 진단하는 데 도움이 됩니다.

환경에 따라서는 다음과 같이 설정해 JAX와 XLA의 `INFO` 로그도 켜야 할 수 있습니다.

```bash
export TF_CPP_MIN_LOG_LEVEL=0
```

---

## 2. 로그에서 살펴볼 내용

`JAX_LOG_COMPILES`와 `JAX_EXPLAIN_CACHE_MISSES`를 켰다면 로그에서 다음 표시를 찾아보세요.

### 트레이싱, 로우어링, 컴파일 소요 시간

`JAX_LOG_COMPILES`를 켜면 JAX는 최상위 함수마다 주요 단계(트레이싱, MLIR로의 로우어링, XLA 컴파일)에 걸린 시간을 기록합니다.

```text
W0610 23:50:26.227175 dispatch.py:205] Finished tracing flax_forward for jit in 0.057370424 sec
W0610 23:50:26.240696 pxla.py:703] Compiling jit(flax_forward) with global shapes and types (ShapedArray(bfloat16[16,16,2048]),). Argument mapping: (UnspecifiedValue,).
W0610 23:50:26.521261 dispatch.py:205] Finished jaxpr to MLIR module conversion jit(flax_forward) in 0.280440092 sec
W0610 23:50:44.162414 pxla.py:1234] Finished XLA compilation of jit(flax_forward) in 10.1791505315 sec
```

이런 로그가 지나치게 많이 보이거나, 몇 개가 매우 느릴 수 있습니다. 아래 절에서 무엇을 살펴봐야 하는지 설명합니다.

### 연산별 즉시 컴파일이 많은 경우

주요 계산이 시작되기 전에 작은 프리미티브 연산의 컴파일이 로그에 쏟아진다면:

```text
I0610 23:32:22.510689 isa_program_util_common.cc:346] (HLO module jit_convert_element_type): Executable fingerprint...
I0610 23:32:22.561443 isa_program_util_common.cc:346] (HLO module jit_iota): Executable fingerprint...
I0610 23:32:22.665594 isa_program_util_common.cc:346] (HLO module jit_add): Executable fingerprint...
```
* **의미:** `jnp.abs`, `jnp.round`, `jnp.where`, `jnp.clip` 같은 연산이 `@jax.jit` 컨텍스트 밖에서(예: 파라미터를 초기화하는 동안) TPU/GPU에서 즉시(eager) 실행되고 있습니다. JAX는 즉시 실행 연산을 하나씩 디스패치하므로, XLA는 고유한 배열 형태(shape)마다 별도로 컴파일해야 합니다.
* **조치:** 이 로직을 `@jax.jit`으로 감싸세요.


### 트레이싱 캐시 미스

`JAX_EXPLAIN_CACHE_MISSES`를 지정한 상태에서 JAX가 함수를 다시 트레이싱하면 그 이유를 설명하는 경고를 기록합니다:

```text
W0610 23:49:11.800984 partial_eval.py:2179] TRACING CACHE MISS at my_script.py:65:8 (MyLayer.__call__):
  never seen function:
    einsum id=55399261860256 defined at aqt_dot_general.py:229
```
* **의미:** JAX가 인메모리 캐시를 검색했지만 함수 핸들, 인자 형태, dtype이 일치하는 항목을 찾지 못했습니다.
* **조치:** 함수 객체가 동적으로 다시 생성되고 있는지(`id`가 바뀌는지), 또는 호출마다 인자의 형태나 dtype이 달라지는지 확인하세요. (캐시 미스를 일으키는 몇 가지 Python 패턴은 [흔한 함정](#jax-201-slow-compilation-caching-gotchas)을 참고하세요.)


### XLA 컴파일 단계별 소요 시간

XLA는 컴파일러 단계별로 걸린 시간을 출력합니다:

```text
I0610 23:33:55.090166 deepsea_compiler_hlo_passes.cc:6157] HLO_PASSES stage duration: 5.4901s
I0610 23:33:57.655107 deepsea_compiler_base.cc:3735] BACKEND_PASSES stage duration: 2.5636s
I0610 23:33:58.089845 deepsea_compiler_backend.cc:1491] CODE_GENERATION stage duration: 434.59ms
I0610 23:33:59.678832 deepsea_compiler_base.cc:984] END_TO_END stage duration: 10.0876s
```
* **의미:** `HLO_PASSES`는 XLA가 대상에 독립적인 HLO 그래프를 최적화하고 단순화하는 단계입니다. `BACKEND_PASSES`와 `CODE_GENERATION`은 장치별 스케줄링과 어셈블리를 담당합니다.
* **조치:** `HLO_PASSES`가 유난히 느리다면 그래프에 크게 언롤링된 루프가 들어 있을 가능성이 높습니다. `eqn_count_pprof` 덤프를 살펴보세요.

---

(jax-201-slow-compilation-caching-gotchas)=
## 3. 캐시 미스를 일으키는 흔한 함정

JAX는 중복 작업을 피하기 위해 여러 단계의 캐시를 사용합니다. JAX 프로세스 안에는 트레이싱, 로우어링, 컴파일을 위한 캐시가 있습니다. 컴파일 병목의 상당수는 의도치 않게 JAX의 캐시를 무력화하는 Python 패턴에서 비롯됩니다.

JAX는 여러 JAX 프로세스가 공유하는 영구 컴파일 캐시도 사용할 수 있습니다. {ref}`jax-501-compilation-cache`를 참고하세요.

### 함정: 함수 객체를 동적으로 다시 생성하기

```python
# ❌ 나쁜 예: 호출할 때마다 함수 객체를 다시 생성합니다
def top_function(...):
  # `top_function`을 호출할 때마다 새로운 메모리 id를 가진
  # 완전히 새로운 함수 객체가 만들어집니다.
  def custom_einsum(a, b):
    return jnp.einsum("...i,...i->...", a, b)

  return jax.jit(custom_einsum)(x, y)
```
* **실패하는 이유:** JAX는 함수 객체의 Python `id()`를 인메모리 트레이싱 캐시의 인덱스로 사용합니다. `custom_einsum`은 `top_function`을 호출할 때마다 새로 할당되므로 매번 `id`가 바뀝니다. JAX는 이를 완전히 새로운 함수로 취급하고 호출할 때마다 다시 트레이싱합니다.

`JAX_EXPLAIN_CACHE_MISSES`를 켜면 JAX가 이 패턴을 구체적으로 감지하고, 함수가 반복해서 다시 정의되는 것으로 보인다는 경고를 기록합니다:

```text
W0610 23:49:19.396763 partial_eval.py:2179] TRACING CACHE MISS at aqt_flax.py:651:8 (top_function):
  never seen function:
    custom_einsum id=55399361734560 defined at aqt_dot_general.py:229
  but seen another function defined on the same line; maybe the function is
  being re-defined repeatedly, preventing caching?
```

* **해결책:** 함수를 `top_function` 밖(예: 모듈 수준)에서 한 번만 정의하세요. 클래스 안이라면 `__init__`에서 한 번 생성해 재사용하세요.

```python
# ✔️ 좋은 예: 같은 함수 핸들을 재사용합니다
def custom_einsum(a, b):
  return jnp.einsum("...i,...i->...", a, b)

def top_function(...):
  return jax.jit(custom_einsum)(x, y)
```

### 함정: 새로 만든 `lambda`나 `functools.partial`을 JIT 컴파일하기

함수의 인자 일부를 고정하려고 `jax.jit` 안에서 `lambda`(또는 `functools.partial`)를 사용할 때도 이와 매우 비슷한 캐싱 실패가 발생합니다.

```python
# ❌ 나쁜 예: 호출할 때마다 새로 만든 람다를 JIT 컴파일합니다
def add_multiply(a, b, scale):
  return (a + b) * scale

def top_function(x, y, scale_factor):
  # 호출할 때마다 새로운 메모리 id를 가진 완전히 새로운 람다 객체가 만들어집니다!
  return jax.jit(lambda a, b: add_multiply(a, b, scale=scale_factor))(x, y)
```
* **실패하는 이유:** 동적으로 생성한 내부 함수와 마찬가지로, Python은 `top_function`이 실행될 때마다 `lambda a, b: ...`에 대해 새 함수 객체를 할당합니다. 호출할 때마다 `id(lambda)`가 바뀌므로 JAX는 인메모리 트레이싱 캐시에서 미스를 내고 계산을 거듭 다시 트레이싱합니다. 호출할 때마다 함수를 새 `functools.partial`로 감싸도 같은 문제가 생깁니다. 캐시 입장에서는 새 `partial` 객체가 매번 새로운 함수이기 때문입니다.

* **해결책:** 오래 유지되는 함수 자체에 `jit`을 적용하고, 값을 새 호출 가능 객체에 박아 넣는 대신 인자로 전달하세요. 트레이싱 시점에 값이 반드시 Python 상수여야 한다면 정적으로 지정하세요. 그러면 JAX는 호출마다가 아니라 서로 다른 값마다 한 번씩만 다시 트레이싱합니다({ref}`jax-201-jit-static-arguments` 참고).

```python
# ✔️ 좋은 예: 같은 함수 객체에 jit을 적용하고 `scale`을 인자로 전달합니다
@jax.jit(static_argnames=['scale'])
def add_multiply(a, b, scale):
  return (a + b) * scale

def top_function(x, y, scale_factor):
  return add_multiply(x, y, scale=scale_factor)
```

### 함정: 즉시 실행되는 Python 루프

배열이 담긴 큰 Python 컨테이너 전체에 JAX 연산을 즉시(`jit` 밖에서) 적용하면, 예를 들어 배열을 정규화하거나 양자화하면, XLA는 그 배열들의 고유한 형태마다 별도의 바이너리를 컴파일해야 합니다.

```python
# ❌ 나쁜 예: 연산을 하나씩 즉시 실행하는 pytree 매핑
def quantize(x):
  scale = jnp.max(jnp.abs(x))
  return jnp.round(x * scale)

# 모든 가중치 텐서마다 jnp.max, jnp.abs, jnp.round를 즉시 디스패치합니다!
params = jax.tree.map(quantize, params)
```
* **해결책:** pytree 변환 전체를 `@jax.jit`으로 감싸세요.

```python
# ✔️ 좋은 예: pytree 전체에 대해 융합된 XLA 그래프 하나를 컴파일합니다
params = jax.jit(lambda p: jax.tree.map(quantize, p))(params)
```

### 함정: Python 제어 흐름(JIT에서의 루프 언롤링)

`@jax.jit`으로 데코레이트한 함수를 처음 호출할 때는 트레이싱이나 컴파일에 수십 초(또는 그 이상)가 걸리는데 다시 호출하면 빠르게 실행된다면, 트레이싱 과정에서 JAX의 내부 표현인 jaxpr이 크게 생성되고 있을 가능성이 높습니다.

이런 일은 보통 함수가 `for` 루프 같은 Python 제어 흐름을 많이 사용할 때 발생합니다. 반복 횟수가 몇 번뿐이라면 Python이 루프를 언롤링(unrolling)해도 괜찮지만, *많은* 반복이 필요하다면 XLA는 언롤링된 HLO 명령 수천 개를 최적화해야 합니다.

* **확인 방법(`eqn_count_pprof` 사용):** `JAX_DUMP_IR_TO=/tmp/jax_ir`과 `JAX_DUMP_IR_MODES=eqn_count_pprof`를 설정하면 JAX는 [pprof](https://github.com/google/pprof)와 호환되는 프로파일을 덤프합니다. 이 프로파일의 각 샘플은 jaxpr의 프리미티브 방정식 하나에 해당합니다. 각 방정식의 스택 트레이스는 그 방정식이 생성된 Python 코드의 정확한 줄을 가리킵니다.

예를 들어 길게 언롤링되는 Python `for` 루프가 있는 함수를 살펴봅시다:

```python
import jax
import jax.numpy as jnp

@jax.jit
def unrolled_loop(x):
  # ❌ 나쁜 예: 똑같은 add 방정식 5,000개를 jaxpr에 펼쳐 놓습니다!
  for _ in range(5000):
    x = x + 1.0
  return x

# JAX_DUMP_IR_TO=/tmp/jax_ir JAX_DUMP_IR_MODES=eqn_count_pprof로 실행하세요
unrolled_loop(jnp.zeros(10))
```

생성된 프로파일을 `pprof -top /tmp/jax_ir/jax_000001_unrolled_loop.eqn_count_pprof`로 살펴보면, `pprof`가 방정식을 줄 번호별로 집계해 언롤링을 일으킨 Python 코드의 줄을 보여 줍니다:

```text
showing top 5 nodes out of 5
      flat  flat%   sum%        cum   cum%
      5000 99.98% 99.98%       5000 99.98%  my_script.py:8 (unrolled_loop)
         1  0.02% 100.0%          1  0.02%  my_script.py:12 (<module>)
```

로컬 `pprof` 웹 서버를 시작해 브라우저에서 대화형 플레임 그래프로 프로파일을 볼 수도 있습니다:

```bash
pprof -http=localhost:8080 /tmp/jax_ir/jax_000001_unrolled_loop.eqn_count_pprof
```

웹 UI의 **View** 메뉴에서 **Flame Graph**를 선택하세요. 언롤링된 루프는 프로파일 폭의 99.98%를 차지하며 8번째 줄을 가리키는 가로 막대 하나로 나타납니다:

![pprof 웹 UI의 플레임 그래프](../_static/pprof_unrolled_loop.svg)

* **해결책:** `jax.lax.scan` 같은 JAX의 [구조적 제어 흐름 프리미티브](control-flow.md)를 사용하도록 코드를 다시 작성하세요.

루프 안의 배열이 반복할 때마다 형태가 바뀐다면, 고정된 형태로 패딩하고 `jax.numpy.where` 같은 함수로 패딩 부분을 마스킹하세요.

### 함정: 달라지는 형태와 dtype

XLA는 컴파일된 바이너리를 정확한 배열 형태와 dtype에 맞춰 특수화합니다.
* **증상:** 배치 크기가 동적으로 바뀌거나(예: 데이터셋 끝에 남는 덜 채워진 마지막 배치) 시퀀스 길이가 달라질 때마다 다시 트레이싱하고 다시 컴파일합니다.
* **해결책:** 동적 배치를 고정된 버킷 크기(예: `batch_size=32`)로 패딩하거나, `jax.export`의 다형적 형태(polymorphic shape) 지원({ref}`jax-501-shape-poly`)을 사용하세요. 후자는 코드를 트레이싱하고 로우어링하는 횟수는 줄일 수 있지만 컴파일 횟수는 줄이지 못합니다.
