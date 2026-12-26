---
jupytext:
  formats: md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

(jax-201-debugging)=
# 런타임 값 디버깅

<!--* freshness: { reviewed: '2026-07-09' } *-->

기울기가 폭발하나요? NaN 때문에 이를 갈고 있나요? 아니면 그저 계산의 중간값을 들여다보고 싶은가요? 이 문서에서는 여러 JAX 변환과 함께 사용할 수 있는 JAX의 내장 디버깅 도구를 소개합니다.

**요약:**

- `jax.jit`, `jax.vmap` 등의 변환으로 데코레이트된 함수에서 값을 stdout으로 출력하려면 {func}`jax.debug.print`를 사용하세요.
- JAX는 오류를 더 쉽게 잡을 수 있는 설정 플래그와 컨텍스트 매니저를 제공합니다. 예를 들어 `jax_debug_nans` 플래그를 켜면 `jax.jit`으로 컴파일된 코드에서 NaN이 생성될 때 자동으로 감지하고, `jax_disable_jit` 플래그를 켜면 JIT 컴파일을 끕니다.

## 간단히 살펴볼 때는 `jax.debug.print`

경험칙은 다음과 같습니다:

- {func}`jax.jit`, {func}`jax.vmap` 등에서 트레이싱되는 (동적) 배열 값에는 {func}`jax.debug.print`를 사용하세요.
- dtype이나 배열 형태(shape) 같은 정적 값에는 Python {func}`print`를 사용하세요.

{doc}`jit`(및 {ref}`jax-101-tracing`)에서 보았듯이, {func}`jax.jit`으로 함수를 변환하면 Python 코드는 배열 대신 추상적인 트레이서(tracer)로 실행됩니다. 따라서 Python의 {func}`print` 함수는 트레이서만 출력합니다:

```{code-cell}
import jax
import jax.numpy as jnp

@jax.jit
def f(x):
  print("print(x) ->", x)
  y = jnp.sin(x)
  print("print(y) ->", y)
  return y

result = f(2.)
```

Python의 `print`는 런타임 값이 존재하기 전인 트레이싱 시점에 실행됩니다. 실제 런타임 값을 출력하려면 {func}`jax.debug.print`를 사용하세요:

```{code-cell}
@jax.jit
def f(x):
  jax.debug.print("jax.debug.print(x) -> {x}", x=x)
  y = jnp.sin(x)
  jax.debug.print("jax.debug.print(y) -> {y}", y=y)
  return y

result = f(2.)
```

마찬가지로 {func}`jax.vmap` 안에서 Python의 `print`를 사용하면 트레이서만 출력됩니다. 매핑되는 값을 출력하려면 {func}`jax.debug.print`를 사용하세요:

```{code-cell}
def f(x):
  jax.debug.print("jax.debug.print(x) -> {}", x)
  y = jnp.sin(x)
  jax.debug.print("jax.debug.print(y) -> {}", y)
  return y

xs = jnp.arange(3.)

result = jax.vmap(f)(xs)
```

다음은 벡터화가 아니라 순차적으로 매핑하는 {func}`jax.lax.map`을 사용한 결과입니다:

```{code-cell}
result = jax.lax.map(f, xs)
```

{func}`jax.vmap`과 {func}`jax.lax.map`은 같은 결과를 서로 다른 방식으로 계산하므로 출력 순서가 다릅니다. 디버깅할 때는 바로 이런 평가 순서의 세부 사항을 확인해야 할 수도 있습니다.

아래는 {func}`jax.grad`를 사용한 예로, {func}`jax.debug.print`는 순방향 패스만 출력합니다. 이 경우 동작은 Python의 {func}`print`와 비슷하지만, `print`와 달리 {func}`jax.jit`을 함께 적용해도 동작이 바뀌지 않습니다.

```{code-cell}
def f(x):
  jax.debug.print("jax.debug.print(x) -> {}", x)
  return x ** 2

result = jax.grad(f)(1.)
```

출력하는 값들이 서로 의존하지 않으면, JAX 변환으로 스테이징된 뒤 {func}`jax.debug.print` 호출이 다른 순서로 실행될 수 있습니다. `x: ...`가 먼저 나오고 `y: ...`가 나중에 나오는 식으로 원래 순서를 지켜야 한다면 `ordered=True` 매개변수를 추가하세요.

예를 들면 다음과 같습니다:

```{code-cell}
@jax.jit
def f(x, y):
  jax.debug.print("jax.debug.print(x) -> {}", x, ordered=True)
  jax.debug.print("jax.debug.print(y) -> {}", y, ordered=True)
  return x + y

f(1, 2)
```

(순서가 바뀌는 이유는 컴파일러가 스테이징된 계산을 *함수형* 표현으로 받기 때문입니다. 이 표현에는 Python 문의 명령형 순서가 사라지고 데이터 의존성만 남습니다. 순수한 코드에서는 아무 차이가 없지만, 출력을 하면 그 차이가 눈에 보이게 됩니다.)

### `jax.debug.print` 사용 시 주의할 점

몇 가지 주의할 점이 있습니다:

**포맷 문자열은 나중에 처리됩니다.** 포맷 문자열로 f-string을 사용할 수 없습니다. f-string은 즉시 포매팅되지만, `jax.debug.print`는 런타임 값이 생길 때까지 포매팅을 미뤄야 하기 때문입니다. 위 예제처럼 값을 인자로 전달하세요.

**역방향 패스에서 출력하려면 한 단계가 더 필요합니다.** 위에서 보았듯이 `jax.debug.print`는 순방향 패스에서만 실행됩니다. 기울기를 보려면 출력문을 {func}`jax.custom_vjp`로 감싸세요:

```{code-cell}
@jax.custom_vjp
def print_grad(x):
  return x

def print_grad_fwd(x):
  return x, None

def print_grad_bwd(_, x_grad):
  jax.debug.print("x_grad: {}", x_grad)
  return (x_grad,)

print_grad.defvjp(print_grad_fwd, print_grad_bwd)

def f(x):
  x = print_grad(x)
  return x * 2.

jax.grad(f)(1.)
```

**디버그 출력은 계산에 영향을 줍니다.** `jax.debug.print`를 추가하면 XLA가 컴파일하는 프로그램이 달라집니다. 융합된 커널 안에만 존재했을 값도 출력하려면 메모리에 실체화해야 하므로 성능, 메모리 사용량, 심지어 수치 특성까지 달라질 수 있습니다(퓨전 방식이 다르면 반올림도 달라질 수 있습니다). 수치 문제를 디버깅할 때는 이 점을 염두에 두세요. 출력문을 추가하는 것만으로 살펴보려던 값이 바뀔 수 있습니다. 샤딩된 값을 출력할 때도 값을 모으기 위한 동기화가 강제됩니다.

**출력은 비동기로 이루어집니다.** 디버그 출력은 그것이 포함된 계산과 마찬가지로({ref}`jax-201-async-dispatch`) 바깥 함수가 반환된 뒤에 나타날 수 있습니다. `block_until_ready()`는 값은 기다리지만 부수 효과는 기다리지 않으므로, 이를 호출한 뒤에도 출력이 나타날 수 있습니다. 아직 끝나지 않은 출력을 기다리려면 {func}`jax.effects_barrier`를 사용하세요:

```{code-cell}
@jax.jit
def f(x):
  jax.debug.print("x: {}", x)
  return x

f(2.).block_until_ready()
jax.effects_barrier()
```

## 디버깅을 더 세밀하게 제어하려면 `jax.debug.callback`

{func}`jax.debug.print`는 더 유연한 {func}`jax.debug.callback`을 바탕으로 구현되어 있으며, 후자를 사용하면 Python 콜백으로 호스트에서 실행하는 로직을 더 세밀하게 제어할 수 있습니다. 이 콜백은 {func}`jax.jit`, {func}`jax.vmap`, {func}`jax.grad` 등의 변환과 호환됩니다(자세한 내용은 {doc}`callbacks`의 {ref}`jax-201-callbacks-flavors` 표를 참고하세요).

예를 들면 다음과 같습니다:

```{code-cell}
import logging

def log_value(x):
  logging.warning(f'Logged value: {x}')

@jax.jit
def f(x):
  jax.debug.callback(log_value, x)
  return x

f(1.0);
```

{func}`jax.vmap`과 {func}`jax.grad`에서도 동작합니다:

```{code-cell}
x = jnp.arange(5.0)
jax.vmap(f)(x);
```

```{code-cell}
jax.grad(f)(1.0);
```

따라서 {func}`jax.debug.callback`은 범용 디버깅에 유용합니다.

{func}`jax.debug.callback`과 다른 종류의 JAX 콜백에 관한 자세한 내용은 {doc}`callbacks`에서 다룹니다.


## JAX의 디버그 플래그로 Python 오류 발생시키기

JAX는 오류를 더 쉽게 잡을 수 있는 플래그와 컨텍스트 매니저를 제공합니다. `jax_debug_nans`는 `jax.jit`으로 컴파일된 코드에서 NaN이 생성될 때 자동으로 감지하고, `jax_disable_jit`은 JIT 컴파일을 꺼서 `print`와 `pdb` 같은 전통적인 Python 디버깅 도구를 사용할 수 있게 합니다.

### `jax_debug_nans`

`jax_debug_nans`는 켜 두면 NaN이 생성되는 즉시 계산에서 오류를 발생시키는 JAX 플래그입니다. 이 옵션을 켜면 XLA가 생성하는 모든 부동소수점 타입 값에 NaN 검사가 추가됩니다. 즉 `@jax.jit` 안에 있지 않은 모든 프리미티브 연산에 대해 값을 호스트로 가져와 ndarray로 검사합니다.

`@jax.jit` 안의 코드에 대해서는 모든 `@jax.jit` 함수의 출력을 검사합니다. NaN이 있으면 JAX는 최적화를 해제하고 연산을 하나씩 실행하는(op-by-op) 모드로 함수를 다시 실행하는데, 사실상 `@jax.jit`을 한 번에 한 겹씩 벗겨 내는 셈입니다.

`@jax.jit`에서만 NaN이 발생하고 최적화를 해제한 모드에서는 생성되지 않는 것처럼 까다로운 상황도 있습니다. 이 경우 경고 메시지가 표시되지만 코드는 계속 실행됩니다.

기울기를 평가하는 역방향 패스에서 NaN이 생성되어 예외가 발생하면, 스택 트레이스를 몇 프레임 거슬러 올라간 곳에서 JAX의 역방향 패스(`backward_pass`와 비슷한 이름의 함수)를 찾을 수 있습니다. 이 함수는 본질적으로 프리미티브 연산의 나열을 역순으로 따라가는 단순한 jaxpr 인터프리터입니다.

NaN 검사기를 켜려면 다음 중 하나를 수행하세요:

* `with jax.debug_nans(True):`를 사용해 `jax.debug_nans` 컨텍스트 매니저 안에서 코드를 실행합니다.
* 환경 변수 `JAX_DEBUG_NANS=True`를 설정합니다.
* 메인 파일의 앞부분에 `jax.config.update("jax_debug_nans", True)`를 추가합니다.
* 메인 파일에 `jax.config.parse_flags_with_absl()`을 추가한 다음, `--jax_debug_nans=True` 같은 명령줄 플래그로 옵션을 설정합니다.

예를 들면 다음과 같습니다:

```{code-cell}
import traceback
jax.config.update("jax_debug_nans", True)

def f(x):
  w = 3 * jnp.square(x)
  return jnp.log(-w)

# 스택 트레이스가 매우 길기 때문에 몇 줄만 출력합니다.
try:
  f(5.)
except FloatingPointError as e:
  print(traceback.format_exc(limit=2))
```

NaN이 일반적인 Python 예외로 잡혔으므로, IPython에서 `%debug`를 실행하면 오류가 발생한 지점에서 사후 분석(post-mortem) 디버거가 열립니다. `@jax.jit`을 적용한 함수에서도 동작합니다:

```{code-cell}
:tags: [raises-exception]

jax.jit(f)(5.)
```

`@jax.jit` 함수의 출력에 NaN이 나타나면 JAX가 최적화를 해제한 코드를 다시 실행하므로, NaN을 생성한 연산을 가리키는 명확한 스택 트레이스를 그대로 얻을 수 있습니다. `jax.debug_nans` 컨텍스트 매니저를 사용하면 검사 범위를 한정할 수 있습니다. 위에서 전역으로 켜 두었으므로 이번에는 꺼 보겠습니다:

```{code-cell}
with jax.debug_nans(False):
  print(jax.jit(f)(5.))
```

```{code-cell}
jax.config.update("jax_debug_nans", False)  # 이 문서의 나머지 부분을 위해 다시 끕니다
```

**장점:** 적용하기 쉽습니다. NaN이 생성된 위치를 정확히 감지합니다. 표준 Python 예외를 발생시키며 PDB 사후 분석과 호환됩니다.

**한계:** 함수를 즉시(eager) 실행 방식으로 다시 실행하면 느릴 수 있고 장치에서 호스트로 끊임없이 가져와 검사하는 비용도 크므로, 디버깅하지 않을 때는 NaN 검사기를 켜 두지 마세요. 또한 의도적으로 만든 NaN 같은 거짓 양성에도 오류를 냅니다.

### `jax_debug_infs`

`jax_debug_infs`는 `jax_debug_nans`와 비슷하게 동작합니다. Inf는 NaN처럼 출력까지 번지지 않을 수 있으므로 `jax_disable_jit`과 함께 사용해야 하는 경우가 많습니다.

### `jax_disable_jit`

`jax_disable_jit`은 켜 두면 JAX 전체에서(`jax.lax.cond`와 `jax.lax.scan` 같은 제어 흐름 함수 포함) JIT 컴파일을 끄는 JAX 플래그입니다. 컴파일이 빠지면 함수는 즉시 실행되는 평범한 Python이므로 `print`, `pdb`, Python 내장 함수 `breakpoint()` 등 일반적인 도구가 모두 동작합니다.

JIT 컴파일을 끄는 방법은 다음과 같습니다:

* `with jax.disable_jit():`을 사용해 `jax.disable_jit` 컨텍스트 매니저 안에서 코드를 실행합니다.
* 환경 변수 `JAX_DISABLE_JIT=True`를 설정합니다.
* 메인 파일의 앞부분에 `jax.config.update("jax_disable_jit", True)`를 추가합니다.
* 메인 파일에 `jax.config.parse_flags_with_absl()`을 추가한 다음, `--jax_disable_jit=True` 같은 명령줄 플래그로 옵션을 설정합니다.

예를 들면 다음과 같습니다:

```python
import jax
import jax.numpy as jnp
jax.config.update("jax_disable_jit", True)

def f(x):
  y = jnp.log(x)
  if jnp.isnan(y):
    breakpoint()
  return y

jax.jit(f)(-2.)  # ==> PDB 중단점에 진입합니다!
```

**장점:** 적용하기 쉽습니다. Python 내장 `breakpoint`와 `print`를 사용할 수 있습니다. 표준 Python 예외를 발생시키며 PDB 사후 분석과 호환됩니다.

**한계:** JIT 컴파일 없이 함수를 실행하면 느릴 수 있습니다.

```{warning}
이 플래그들은 단일 프로세스 개발에 가장 적합하며, 멀티 컨트롤러(멀티 프로세스) JAX({ref}`jax-501-multiprocess`)에서는 제대로 동작하지 않습니다. 한 프로세스에서만 Python 오류가 발생하고 다른 프로세스에서는 발생하지 않으면(예를 들어 `jax_debug_nans`를 켠 상태에서 한 프로세스의 샤드에서만 NaN이 생성되면) 모든 프로세스가 같은 프로그램을 보조를 맞춰 실행한다는 가정이 깨집니다. 이때 나타나는 전형적인 증상은 나머지 프로세스가 집합 연산(collective)에서 멈춰 버리는 것입니다.
```

## 다음 단계

트레이싱이나 컴파일 시간 자체를 디버깅해야 한다면 {doc}`slow-compilation`을 확인하세요. `jax.debug.print`와 `jax.debug.callback`의 바탕이 되는 메커니즘은 {doc}`callbacks`을 참고하세요.
