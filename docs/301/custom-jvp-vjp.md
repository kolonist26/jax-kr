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

(jax-301-custom-jvp-vjp)=
# `custom_jvp`와 `custom_vjp`로 커스텀 JVP 또는 VJP 정의하기

<!--* freshness: { reviewed: '2026-09-22' } *-->

JAX에서 미분 규칙을 정의하는 방법은 두 가지입니다:

1. {func}`jax.custom_jvp`와 {func}`jax.custom_vjp`를 사용해, 이미 JAX로 변환할 수 있는 Python 함수에 커스텀 미분 규칙을 정의합니다.
2. 새로운 프리미티브를 모든 변환 규칙과 함께 정의합니다. 예를 들어 솔버, 시뮬레이터, 범용 수치 계산 시스템 같은 다른 시스템의 함수를 호출할 때 사용합니다.

이 페이지에서는 1번을 다룹니다.

hijax 프리미티브({doc}`custom-derivatives` 참고, 새로운 타입은 {doc}`hijax-types` 참고)는 이 두 방식을 통합한 것으로, 현재 권장되는 방식입니다. hijax 프리미티브는 1번처럼 JAX가 트레이싱할 수 있는 Python 구현을 담는 동시에, 2번처럼 미분을 비롯한 여러 변환에 대한 커스텀 규칙도 담습니다. 이 페이지의 API도 여전히 완전히 지원되며, 간단한 경우에는 가장 편리할 때가 많습니다.

JAX의 자동 미분 API에 대한 소개는 {doc}`cookbook`을 참고하세요. 이 페이지는 {func}`jax.jvp`와 {func}`jax.grad`, 그리고 JVP와 VJP의 수학적 의미에 어느 정도 익숙하다고 가정합니다.

+++

### 요약: `jax.custom_jvp`를 사용한 커스텀 JVP

```{code-cell}
import jax.numpy as jnp
from jax import custom_jvp

@custom_jvp
def f(x, y):
  return jnp.sin(x) * y

@f.defjvp
def f_jvp(primals, tangents):
  x, y = primals
  x_dot, y_dot = tangents
  primal_out = f(x, y)
  tangent_out = jnp.cos(x) * x_dot * y + jnp.sin(x) * y_dot
  return primal_out, tangent_out
```

```{code-cell}
from jax import jvp, grad

print(f(2., 3.))
y, y_dot = jvp(f, (2., 3.), (1., 0.))
print(y)
print(y_dot)
print(grad(f)(2., 3.))
```

```{code-cell}
# 편의용 래퍼인 defjvps를 사용한 동등한 대안

@custom_jvp
def f(x, y):
  return jnp.sin(x) * y

f.defjvps(lambda x_dot, primal_out, x, y: jnp.cos(x) * x_dot * y,
          lambda y_dot, primal_out, x, y: jnp.sin(x) * y_dot)
```

```{code-cell}
print(f(2., 3.))
y, y_dot = jvp(f, (2., 3.), (1., 0.))
print(y)
print(y_dot)
print(grad(f)(2., 3.))
```

### 요약: `jax.custom_vjp`를 사용한 커스텀 VJP

```{code-cell}
from jax import custom_vjp

@custom_vjp
def f(x, y):
  return jnp.sin(x) * y

def f_fwd(x, y):
  # 프라이멀 출력과, 역방향 패스에서 f_bwd가 사용할 잔차를 반환합니다.
  return f(x, y), (jnp.cos(x), jnp.sin(x), y)

def f_bwd(res, g):
  cos_x, sin_x, y = res # f_fwd에서 계산한 잔차를 가져옵니다
  return (cos_x * g * y, sin_x * g)

f.defvjp(f_fwd, f_bwd)
```

```{code-cell}
print(grad(f)(2., 3.))
```

## 예제 문제

`jax.custom_jvp`와 `jax.custom_vjp`가 어떤 문제를 해결하기 위한 것인지 감을 잡을 수 있도록 각각 예제를 하나씩 살펴보겠습니다. `custom_jvp`는 수치 안정성에, `custom_vjp`는 기울기 클리핑에 사용합니다. (경계에서 미분 규약을 강제하는 예제와 고정점을 효율적으로 음함수 미분하는 예제 등 더 많은 예제는 {doc}`custom-derivatives`에서 다루며, 모두 이 페이지의 API로 그대로 옮길 수 있습니다.) `jax.custom_jvp`와 `jax.custom_vjp` API는 다음 섹션에서 더 자세히 소개합니다.

+++

### 예제: 수치 안정성

`jax.custom_jvp`의 용도 중 하나는 미분의 수치 안정성을 개선하는 것입니다.

+++

$x \mapsto \log ( 1 + e^x )$를 계산하는 `log1pexp`라는 함수를 작성한다고 해 봅시다. `jax.numpy`로 다음과 같이 작성할 수 있습니다:

```{code-cell}
def log1pexp(x):
  return jnp.log(1. + jnp.exp(x))

log1pexp(3.)
```

`jax.numpy`로 작성했으므로 JAX로 변환할 수 있습니다:

```{code-cell}
from jax import jit, grad, vmap

print(jit(log1pexp)(3.))
print(jit(grad(log1pexp))(3.))
print(vmap(jit(grad(log1pexp)))(jnp.arange(3.)))
```

하지만 여기에는 수치 안정성 문제가 숨어 있습니다:

```{code-cell}
print(grad(log1pexp)(100.))
```

뭔가 잘못된 것 같습니다. $x \mapsto \log (1 + e^x)$의 도함수는 $x \mapsto \frac{e^x}{1 + e^x}$이므로, $x$가 큰 값이면 결과는 약 1이어야 합니다.

기울기 계산의 jaxpr을 보면 무슨 일이 일어나고 있는지 조금 더 이해할 수 있습니다:

```{code-cell}
jit(grad(log1pexp)).trace(100.).jaxpr
```

jaxpr이 어떻게 계산될지 단계별로 따라가 보면, 마지막 줄에서 부동소수점 연산이 각각 0과 $\infty$로 반올림할 값끼리 곱하게 된다는 것을 알 수 있습니다. 결코 좋은 생각이 아닙니다. 즉 `x`가 크면 `lambda x: (1 / (1 + jnp.exp(x))) * jnp.exp(x)`를 계산하게 되고, 이는 사실상 `0. * jnp.inf`가 됩니다.

이렇게 매우 크고 작은 값을 만들어 놓고 부동소수점이 항상 보장하지는 못하는 상쇄를 기대하는 대신, 도함수를 수치적으로 더 안정된 프로그램으로 표현하는 편이 낫습니다. 구체적으로는, 수학적으로 같은 식인 $1 - \frac{1}{1 + e^x}$에 더 가깝게 계산하는 프로그램을 작성할 수 있습니다. 여기에는 상쇄가 전혀 없습니다.

이 문제가 흥미로운 이유는, `log1pexp`의 정의를 이미 JAX로 미분할 수 있고 ({func}`~jax.jit`, {func}`~jax.vmap` 등으로) 변환할 수도 있지만, `log1pexp`를 구성하는 프리미티브에 표준 자동 미분 규칙을 적용하고 그 결과를 합성한 것이 만족스럽지 않다는 데 있습니다. 대신 함수 `log1pexp` 전체를 하나의 단위로 어떻게 미분할지 지정하여 지수 함수를 더 잘 배치하고 싶습니다.

이것이 이미 JAX로 변환할 수 있는 Python 함수에 커스텀 미분 규칙을 적용하는 용도 중 하나입니다. 합성 함수를 어떻게 미분할지 지정하면서도, 다른 변환(`jit`, `vmap` 등)에는 원래의 Python 정의를 그대로 사용합니다.

`jax.custom_jvp`를 사용한 해법은 다음과 같습니다:

```{code-cell}
from jax import custom_jvp

@custom_jvp
def log1pexp(x):
  return jnp.log(1. + jnp.exp(x))

@log1pexp.defjvp
def log1pexp_jvp(primals, tangents):
  x, = primals
  x_dot, = tangents
  ans = log1pexp(x)
  ans_dot = (1 - 1/(1 + jnp.exp(x))) * x_dot
  return ans, ans_dot
```

```{code-cell}
print(grad(log1pexp)(100.))
```

```{code-cell}
print(jit(log1pexp)(3.))
print(jit(grad(log1pexp))(3.))
print(vmap(jit(grad(log1pexp)))(jnp.arange(3.)))
```

편의용 래퍼인 {func}`~jax.custom_jvp.defjvps`로 같은 내용을 표현하면 다음과 같습니다:

```{code-cell}
@custom_jvp
def log1pexp(x):
  return jnp.log(1. + jnp.exp(x))

log1pexp.defjvps(lambda t, ans, x: (1 - 1/(1 + jnp.exp(x))) * t)
```

```{code-cell}
print(grad(log1pexp)(100.))
print(jit(log1pexp)(3.))
print(jit(grad(log1pexp))(3.))
print(vmap(jit(grad(log1pexp)))(jnp.arange(3.)))
```

### 예제: 기울기 클리핑

수학적인 미분 계산을 표현하고 싶을 때도 있지만, 수학에서 한 걸음 벗어나 자동 미분이 수행하는 계산 자체를 조정하고 싶을 때도 있습니다. 대표적인 예가 역방향 모드 기울기 클리핑입니다.

기울기 클리핑에는 {func}`jnp.clip <jax.numpy.clip>`과 역방향 모드 전용 규칙인 {func}`jax.custom_vjp`를 함께 사용할 수 있습니다:

```{code-cell}
from functools import partial
from jax import custom_vjp

@custom_vjp
def clip_gradient(lo, hi, x):
  return x  # 항등 함수

def clip_gradient_fwd(lo, hi, x):
  return x, (lo, hi)  # 경계를 잔차로 저장합니다

def clip_gradient_bwd(res, g):
  lo, hi = res
  return (None, None, jnp.clip(g, lo, hi))  # None은 lo와 hi의 코탄젠트가 0임을 나타냅니다

clip_gradient.defvjp(clip_gradient_fwd, clip_gradient_bwd)
```

```{code-cell}
import matplotlib.pyplot as plt
from jax import vmap

t = jnp.linspace(0, 10, 1000)

plt.plot(jnp.sin(t))
plt.plot(vmap(grad(jnp.sin))(t))
```

```{code-cell}
def clip_sin(x):
  x = clip_gradient(-0.75, 0.75, x)
  return jnp.sin(x)

plt.plot(clip_sin(t))
plt.plot(vmap(grad(clip_sin))(t))
```

## `jax.custom_jvp`와 `jax.custom_vjp` API의 기본 사용법

+++

### `jax.custom_jvp`로 순방향 모드(그리고 간접적으로 역방향 모드) 규칙 정의하기

다음은 {func}`jax.custom_jvp`를 사용하는 대표적인 기본 예제입니다. 주석에는 [Haskell 스타일의 타입 시그니처](https://wiki.haskell.org/Type_signature)를 사용했습니다:

```{code-cell}
from jax import custom_jvp
import jax.numpy as jnp

# f :: a -> b
@custom_jvp
def f(x):
  return jnp.sin(x)

# f_jvp :: (a, T a) -> (b, T b)
def f_jvp(primals, tangents):
  x, = primals
  t, = tangents
  return f(x), jnp.cos(x) * t

f.defjvp(f_jvp)
```

```{code-cell}
from jax import jvp

print(f(3.))

y, y_dot = jvp(f, (3.,), (1.,))
print(y)
print(y_dot)
```

말로 풀면, 먼저 `a` 타입의 입력을 받아 `b` 타입의 출력을 만드는 프라이멀 함수 `f`에서 시작합니다. 여기에 JVP 규칙 함수 `f_jvp`를 연결합니다. 이 함수는 `a` 타입의 프라이멀 입력과 그에 대응하는 `T a` 타입의 탄젠트 입력의 쌍을 받아, `b` 타입의 프라이멀 출력과 `T b` 타입의 탄젠트 출력의 쌍을 만듭니다. 탄젠트 출력은 탄젠트 입력에 대한 선형 함수여야 합니다.

+++

다음과 같이 `f.defjvp`를 데코레이터로 사용할 수도 있습니다.

```python
@custom_jvp
def f(x):
  ...

@f.defjvp
def f_jvp(primals, tangents):
  ...
```

+++

JVP 규칙만 정의하고 VJP 규칙은 정의하지 않았지만, `f`에는 순방향 모드 미분과 역방향 모드 미분을 모두 사용할 수 있습니다. JAX는 커스텀 JVP 규칙에서 탄젠트 값에 대한 선형 계산을 자동으로 전치하여, 규칙을 손으로 작성한 것만큼 효율적으로 VJP를 계산합니다:

```{code-cell}
from jax import grad

print(grad(f)(3.))
print(grad(grad(f))(3.))
```

자동 전치가 동작하려면 JVP 규칙의 출력 탄젠트가 입력 탄젠트에 대해 선형이어야 합니다. 그렇지 않으면 전치 오류가 발생합니다.

+++

인자가 여러 개일 때는 다음과 같이 합니다:

```{code-cell}
@custom_jvp
def f(x, y):
  return x ** 2 * y

@f.defjvp
def f_jvp(primals, tangents):
  x, y = primals
  x_dot, y_dot = tangents
  primal_out = f(x, y)
  tangent_out = 2 * x * y * x_dot + x ** 2 * y_dot
  return primal_out, tangent_out
```

```{code-cell}
print(grad(f)(2., 3.))
```

편의용 래퍼인 {func}`~jax.custom_jvp.defjvps`를 사용하면 인자마다 JVP를 따로 정의할 수 있으며, 각 결과를 따로 계산한 뒤 합산합니다:

```{code-cell}
@custom_jvp
def f(x):
  return jnp.sin(x)

f.defjvps(lambda t, ans, x: jnp.cos(x) * t)
```

```{code-cell}
print(grad(f)(3.))
```

다음은 인자가 여러 개인 `defjvps` 예제입니다:

```{code-cell}
@custom_jvp
def f(x, y):
  return x ** 2 * y

f.defjvps(lambda x_dot, primal_out, x, y: 2 * x * y * x_dot,
          lambda y_dot, primal_out, x, y: x ** 2 * y_dot)
```

```{code-cell}
print(grad(f)(2., 3.))
print(grad(f, 0)(2., 3.))  # 위와 같음
print(grad(f, 1)(2., 3.))
```

`defjvps`에서는 특정 인자에 대한 JVP가 0임을 나타내는 축약 표기로 `None` 값을 전달할 수 있습니다:

```{code-cell}
@custom_jvp
def f(x, y):
  return x ** 2 * y

f.defjvps(lambda x_dot, primal_out, x, y: 2 * x * y * x_dot,
          None)
```

```{code-cell}
print(grad(f)(2., 3.))
print(grad(f, 0)(2., 3.))  # 위와 같음
print(grad(f, 1)(2., 3.))
```

표준 라이브러리의 `inspect.signature` 메커니즘으로 얻은 함수 시그니처를 기준으로 위치 인자에 모호함 없이 대응시킬 수 있다면, `jax.custom_jvp` 함수를 키워드 인자로 호출하는 것과 `jax.custom_jvp` 함수를 기본값이 있는 인자로 정의하는 것이 모두 허용됩니다.

+++

미분을 수행하지 않을 때는 함수 `f`가 `jax.custom_jvp`로 데코레이트되지 않은 것처럼 호출됩니다:

```{code-cell}
@custom_jvp
def f(x):
  print('called f!')  # 무해한 부수 효과
  return jnp.sin(x)

@f.defjvp
def f_jvp(primals, tangents):
  print('called f_jvp!')  # 무해한 부수 효과
  x, = primals
  t, = tangents
  return f(x), jnp.cos(x) * t
```

```{code-cell}
from jax import vmap, jit

print(f(3.))
```

```{code-cell}
print(vmap(f)(jnp.arange(3.)))
print(jit(f)(3.))
```

커스텀 JVP 규칙은 순방향이든 역방향이든 미분할 때 호출됩니다:

```{code-cell}
y, y_dot = jvp(f, (3.,), (1.,))
print(y_dot)
```

```{code-cell}
print(grad(f)(3.))
```

`f_jvp`가 프라이멀 출력을 계산하기 위해 `f`를 호출한다는 점에 주목하세요. 고차 미분에서는 규칙이 원래의 `f`를 호출해 프라이멀 출력을 계산할 때, 그리고 그때에만, 각각의 미분 변환이 커스텀 JVP 규칙을 사용합니다. (이는 일종의 근본적인 트레이드오프를 나타냅니다. 규칙 안에서 `f`를 계산할 때 나온 중간값을 활용하면서 *그와 동시에* 고차 미분의 모든 차수에 규칙을 적용할 수는 없습니다.)

```{code-cell}
grad(grad(f))(3.)
```

`jax.custom_jvp`에는 Python 제어 흐름을 사용할 수 있습니다:

```{code-cell}
@custom_jvp
def f(x):
  if x > 0:
    return jnp.sin(x)
  else:
    return jnp.cos(x)

@f.defjvp
def f_jvp(primals, tangents):
  x, = primals
  x_dot, = tangents
  ans = f(x)
  if x > 0:
    return ans, 2 * x_dot
  else:
    return ans, 3 * x_dot
```

```{code-cell}
print(grad(f)(1.))
print(grad(f)(-1.))
```

### `jax.custom_vjp`로 역방향 모드 전용 커스텀 규칙 정의하기

순방향 모드 미분은 물론 JAX의 자동 전치를 통해 역방향 모드 미분의 동작까지 제어하는 데는 `jax.custom_jvp`로 충분하지만, 위의 기울기 클리핑 예제처럼 VJP 규칙을 직접 제어하고 싶을 때도 있습니다. 이때는 {func}`jax.custom_vjp`를 사용합니다:

```{code-cell}
from jax import custom_vjp
import jax.numpy as jnp

# f :: a -> b
@custom_vjp
def f(x):
  return jnp.sin(x)

# f_fwd :: a -> (b, c)
def f_fwd(x):
  return f(x), jnp.cos(x)

# f_bwd :: (c, CT b) -> CT a
def f_bwd(cos_x, y_bar):
  return (cos_x * y_bar,)

f.defvjp(f_fwd, f_bwd)
```

```{code-cell}
from jax import grad

print(f(3.))
print(grad(f)(3.))
```

말로 풀면, 이번에도 `a` 타입의 입력을 받아 `b` 타입의 출력을 만드는 프라이멀 함수 `f`에서 시작합니다. 여기에 두 함수 `f_fwd`와 `f_bwd`를 연결하며, 이들은 각각 역방향 모드 자동 미분의 순방향 패스와 역방향 패스를 어떻게 수행할지 기술합니다.

함수 `f_fwd`는 순방향 패스를 기술합니다. 프라이멀 계산뿐 아니라 역방향 패스에서 사용하기 위해 어떤 값을 저장할지도 기술합니다. 입력 시그니처는 프라이멀 함수 `f`와 같아서 `a` 타입의 프라이멀 입력을 받습니다. 하지만 출력은 쌍이며, 첫 번째 요소는 프라이멀 출력 `b`이고 두 번째 요소는 역방향 패스에서 사용하기 위해 저장할 `c` 타입의 "잔차" 데이터입니다. (이 두 번째 출력은 [PyTorch의 save_for_backward 메커니즘](https://docs.pytorch.org/tutorials/beginner/examples_autograd/polynomial_custom_function.html)과 비슷합니다.)

함수 `f_bwd`는 역방향 패스를 기술합니다. 입력은 두 개로, 첫 번째는 `f_fwd`가 만든 `c` 타입의 잔차 데이터이고 두 번째는 프라이멀 함수의 출력에 대응하는 `CT b` 타입의 출력 코탄젠트입니다. 출력은 `CT a` 타입이며, 프라이멀 함수의 입력에 대응하는 코탄젠트를 나타냅니다. 특히 `f_bwd`의 출력은 프라이멀 함수의 인자 수와 길이가 같은 시퀀스(예: 튜플)여야 합니다.

+++

따라서 인자가 여러 개일 때는 다음과 같이 합니다:

```{code-cell}
from jax import custom_vjp

@custom_vjp
def f(x, y):
  return jnp.sin(x) * y

def f_fwd(x, y):
  return f(x, y), (jnp.cos(x), jnp.sin(x), y)

def f_bwd(res, g):
  cos_x, sin_x, y = res
  return (cos_x * g * y, sin_x * g)

f.defvjp(f_fwd, f_bwd)
```

```{code-cell}
print(grad(f)(2., 3.))
```

표준 라이브러리의 `inspect.signature` 메커니즘으로 얻은 함수 시그니처를 기준으로 위치 인자에 모호함 없이 대응시킬 수 있다면, `jax.custom_vjp` 함수를 키워드 인자로 호출하는 것과 `jax.custom_vjp` 함수를 기본값이 있는 인자로 정의하는 것이 모두 허용됩니다.

+++

`jax.custom_jvp`와 마찬가지로, `f_fwd`와 `f_bwd`로 이루어진 커스텀 VJP 규칙은 미분할 때만 호출됩니다. 함수를 그냥 계산하거나 `jit`, `vmap` 등 미분이 아닌 변환을 적용하면 `f`만 호출됩니다.

```{code-cell}
@custom_vjp
def f(x):
  print("called f!")
  return jnp.sin(x)

def f_fwd(x):
  print("called f_fwd!")
  return f(x), jnp.cos(x)

def f_bwd(cos_x, y_bar):
  print("called f_bwd!")
  return (cos_x * y_bar,)

f.defvjp(f_fwd, f_bwd)
```

```{code-cell}
print(f(3.))
```

```{code-cell}
print(grad(f)(3.))
```

```{code-cell}
from jax import vjp

y, f_vjp = vjp(f, 3.)
print(y)
```

```{code-cell}
print(f_vjp(1.))
```

`jax.custom_vjp`를 `pdb`와 함께 사용하면 역방향 패스에 디버거 중단점을 삽입할 수 있습니다:

```{code-cell}
import pdb

@custom_vjp
def debug(x):
  return x  # 항등 함수처럼 동작합니다

def debug_fwd(x):
  return x, x

def debug_bwd(x, g):
  pdb.set_trace()
  return g

debug.defvjp(debug_fwd, debug_bwd)
```

```{code-cell}
def foo(x):
  y = x ** 2
  y = debug(y)  # 역방향 패스의 해당 단계에 pdb를 삽입합니다
  return jnp.sin(y)
```

```python
jax.grad(foo)(3.)

> <ipython-input-113-b19a2dc1abf7>(12)debug_bwd()
-> return g
(Pdb) p x
Array(9., dtype=float32)
(Pdb) p g
Array(-0.91113025, dtype=float32)
(Pdb) q
```

+++

### `custom_vjp` 함수는 순방향 모드로 미분할 수 없습니다

한 가지 중요한 제한이 있습니다. `custom_vjp` 규칙을 정의하면 함수는 역방향 모드 전용이 됩니다. JAX는 VJP 규칙에서 JVP 규칙을 유도할 방법이 없으므로, `custom_vjp` 함수가 포함된 함수에 순방향 모드 자동 미분(`jax.jvp` 또는 `jax.jacfwd`)을 적용하면 오류가 발생합니다:

```{code-cell}
:tags: [raises-exception]

from jax import jvp

jvp(lambda x: clip_gradient(-1., 1., x), (3.,), (1.,))
```

역방향 모드의 *합성*은 문제없습니다. `grad`에 다시 적용한 `jax.grad`, `jax.hessian`, 순방향-오버-역방향 헤시안-벡터 곱은 모두 `custom_vjp`가 포함된 함수에서 동작합니다. 역방향 모드 패스를 한 번 거치고 나면 남은 계산은 직접 작성한 `fwd`와 `bwd` 규칙으로 이루어지고, 이 규칙들 자체는 미분할 수 있기 때문입니다. 실패하는 것은 모델에 `jax.jacfwd`를 적용하거나 `jax.jvp` 기반 민감도 분석을 할 때처럼 `custom_vjp` 함수에 순방향 모드를 직접 적용하는 경우뿐입니다. 두 모드가 모두 필요하다면 대신 `custom_jvp`를 정의하거나(JAX가 이로부터 역방향 모드를 자동으로 유도합니다), 두 모드의 규칙을 한꺼번에 담을 수 있는 hijax 프리미티브({doc}`custom-derivatives`)를 사용하세요.

+++

## 추가 기능과 세부 사항

+++

### `list` / `tuple` / `dict` 컨테이너(및 다른 pytree) 다루기

리스트, 튜플, 네임드튜플, 딕셔너리 같은 표준 Python 컨테이너와 이들을 중첩한 것은 별다른 조치 없이 그대로 동작합니다. 일반적으로 타입 제약에 따라 구조가 일관되기만 하면 어떤 {ref}`pytree <jax-101-pytrees>`든 사용할 수 있습니다.

다음은 `jax.custom_jvp`를 사용한 인위적인 예제입니다:

```{code-cell}
from collections import namedtuple
Point = namedtuple("Point", ["x", "y"])

@custom_jvp
def f(pt):
  x, y = pt.x, pt.y
  return {'a': x ** 2,
          'b': (jnp.sin(x), jnp.cos(y))}

@f.defjvp
def f_jvp(primals, tangents):
  pt, = primals
  pt_dot, =  tangents
  ans = f(pt)
  ans_dot = {'a': 2 * pt.x * pt_dot.x,
             'b': (jnp.cos(pt.x) * pt_dot.x, -jnp.sin(pt.y) * pt_dot.y)}
  return ans, ans_dot

def fun(pt):
  dct = f(pt)
  return dct['a'] + dct['b'][0]
```

```{code-cell}
pt = Point(1., 2.)

print(f(pt))
```

```{code-cell}
print(grad(fun)(pt))
```

`jax.custom_vjp`를 사용한 비슷한 인위적인 예제입니다:

```{code-cell}
@custom_vjp
def f(pt):
  x, y = pt.x, pt.y
  return {'a': x ** 2,
          'b': (jnp.sin(x), jnp.cos(y))}

def f_fwd(pt):
  return f(pt), pt

def f_bwd(pt, g):
  a_bar, (b0_bar, b1_bar) = g['a'], g['b']
  x_bar = 2 * pt.x * a_bar + jnp.cos(pt.x) * b0_bar
  y_bar = -jnp.sin(pt.y) * b1_bar
  return (Point(x_bar, y_bar),)

f.defvjp(f_fwd, f_bwd)

def fun(pt):
  dct = f(pt)
  return dct['a'] + dct['b'][0]
```

```{code-cell}
pt = Point(1., 2.)

print(f(pt))
```

```{code-cell}
print(grad(fun)(pt))
```

### 미분할 수 없는 인자 다루기

+++

{doc}`custom-derivatives`의 `fixed_point` 예제처럼, 함수 값 인자와 같이 미분할 수 없는 인자를 커스텀 미분 규칙이 있는 함수에 전달하고 규칙 자체에도 전달해야 하는 경우가 있습니다. `fixed_point`에서는 함수 인자 `f`가 그런 미분할 수 없는 인자입니다. `jax.experimental.ode.odeint`에서도 비슷한 상황이 생깁니다.

+++

#### `nondiff_argnums`를 사용한 `jax.custom_jvp`

이런 인자를 나타내려면 `jax.custom_jvp`의 선택적 매개변수인 `nondiff_argnums`를 사용하세요. 다음은 `jax.custom_jvp`를 사용한 예제입니다:

```{code-cell}
from functools import partial

@partial(custom_jvp, nondiff_argnums=(0,))
def app(f, x):
  return f(x)

@app.defjvp
def app_jvp(f, primals, tangents):
  x, = primals
  x_dot, = tangents
  return f(x), 2. * x_dot
```

```{code-cell}
print(app(lambda x: x ** 3, 3.))
```

```{code-cell}
print(grad(app, 1)(lambda x: x ** 3, 3.))
```

한 가지 주의할 점이 있습니다. 이런 매개변수는 인자 목록의 어디에 나타나든, 대응하는 JVP 규칙의 시그니처에서는 *맨 앞에* 놓입니다. 다른 예를 보겠습니다:

```{code-cell}
@partial(custom_jvp, nondiff_argnums=(0, 2))
def app2(f, x, g):
  return f(g((x)))

@app2.defjvp
def app2_jvp(f, g, primals, tangents):
  x, = primals
  x_dot, = tangents
  return f(g(x)), 3. * x_dot
```

```{code-cell}
print(app2(lambda x: x ** 3, 3., lambda y: 5 * y))
```

```{code-cell}
print(grad(app2, 1)(lambda x: x ** 3, 3., lambda y: 5 * y))
```

#### `nondiff_argnums`를 사용한 `jax.custom_vjp`

+++

`jax.custom_vjp`에도 비슷한 옵션이 있으며, 마찬가지로 미분할 수 없는 인자는 원래 함수 시그니처의 어디에 나타나든 `_bwd` 규칙의 첫 번째 인자들로 전달하는 것이 규약입니다. `_fwd` 규칙의 시그니처는 바뀌지 않으며 프라이멀 함수의 시그니처와 같습니다. 예를 들면 다음과 같습니다:

```{code-cell}
@partial(custom_vjp, nondiff_argnums=(0,))
def app(f, x):
  return f(x)

def app_fwd(f, x):
  return f(x), x

def app_bwd(f, x, g):
  return (5 * g,)

app.defvjp(app_fwd, app_bwd)
```

```{code-cell}
print(app(lambda x: x ** 2, 4.))
```

```{code-cell}
print(grad(app, 1)(lambda x: x ** 2, 4.))
```

(hijax 프리미티브에서는 {doc}`custom-derivatives`의 `fixed_point` 예제처럼 이런 인자를 `params`에 넣으면 됩니다.)

정수 dtype 인자 같은 배열 값 인자에는 `nondiff_argnums`를 **사용할 필요가 없습니다**. `nondiff_argnums`는 Python 호출 가능 객체나 문자열처럼 JAX 타입에 대응하지 않는(본질적으로 배열 타입에 대응하지 않는) 인자 값에만 사용해야 합니다. `custom_vjp` 함수의 `nondiff_argnums`가 가리키는 인자에 트레이서가 들어 있음을 JAX가 감지하면 오류를 발생시킵니다. 위의 `clip_gradient` 함수는 배열 인자에 `nondiff_argnums`를 사용하지 않는 좋은 예입니다. 경계인 `lo`와 `hi`는 일반 입력이고 코탄젠트는 `None`입니다.
