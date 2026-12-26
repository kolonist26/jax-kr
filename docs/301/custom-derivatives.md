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

(jax-301-custom-derivatives)=
# hijax 프리미티브를 사용한 커스텀 미분 규칙

<!--* freshness: { reviewed: '2026-07-19' } *-->

어떤 연산을 미분하는 방법을 JAX에 직접 알려 주고 싶을 때가 있습니다. 자동 미분이 규칙을 하나씩 적용해 계산한 도함수가 수치적으로 불안정한데, 전체에 대한 더 나은 공식을 알고 있을 수 있습니다. 외부 솔버나 시뮬레이터처럼 JAX가 안쪽을 트레이싱할 수 없는 코드를 호출할 수도 있습니다. 또는 수학적으로 옳은 도함수가 기계적으로 구한 도함수와 다를 수도 있습니다. 반복적으로 고정점을 구하는 솔버가 그런 경우로, 반복 과정을 따라 미분하기보다 해를 음함수 미분(implicit differentiation)하는 편이 낫습니다. 이 페이지에서는 각 경우의 예제를 살펴봅니다.

커스텀 도함수를 정의할 때 권장하는 방법은 *hijax 프리미티브*(primitive)입니다. hijax 프리미티브는 JAX의 고수준 변환, 즉 자동 미분과 배치 처리가 더 이상 쪼개지 않고 하나로 다루는 계산 단위입니다. 쪼개지지 않으므로 각 변환에서 어떻게 동작할지 정의하는 규칙이 프리미티브마다 필요합니다. 하지만 평가나 HLO 또는 Mosaic으로의 번역 같은 저수준 변환에 대해서는 규칙을 두지 않고, 그 대신 일반 JAX 타입에 일반 JAX 연산을 적용해 작성한 Python 구현을 가집니다. 고수준 변환이 모두 끝나면 hijax 프리미티브는 이 Python 구현으로 전개됩니다.

이 페이지에서는 직접 만든 연산에 JAX의 자동 미분과 배치 처리 변환이 적용되는 방식을 제어하는 방법을 설명합니다. `jax.jvp`와 `jax.grad`에 익숙하고 JVP와 VJP의 수학적 의미를 안다고 가정합니다({doc}`cookbook` 문서를 참고하세요).

hijax 프리미티브는 아직 실험적입니다. `jax.experimental.hijax`에서 임포트해야 하고, API도 앞으로 바뀔 수 있습니다. 같은 용도로 써 온 기존 도구인 `jax.custom_jvp`와 `jax.custom_vjp` 데코레이터는 계속 완전히 지원되며, 간단한 경우에는 이쪽이 더 편할 수도 있습니다. 이 데코레이터들은 {doc}`custom-jvp-vjp` 문서에서 다룹니다. 하지만 hijax 프리미티브를 사용하면 두 모드를 한 번에 커스터마이즈할 수 있고, 커스텀 타입을 비롯한 고급 자동 미분 기능과의 상호작용도 제어할 수 있습니다.

## 요약(TL;DR)

`HiPrim`을 상속하고, 입력과 출력의 타입을 선언하고, 구현을 담은 `expand` 메서드를 정의합니다. 그런 다음 필요한 미분 규칙을 붙입니다. 역방향 모드에는 `vjp_fwd`/`vjp_bwd_retval`, 순방향 모드에는 `jvp`를 사용합니다:

```{code-cell}
import jax
import jax.numpy as jnp
from jax.experimental.hijax import HiPrim

class SinTimesY(HiPrim):
  def __init__(self, x_aval, y_aval):
    self.in_avals = (x_aval, y_aval)  # 입력 타입
    self.out_aval = x_aval            # 출력 타입
    self.params = {}                  # 정적 매개변수(여기서는 없음)
    super().__init__()

  # 평가와 로우어링(예: jit 적용 시)에 사용하는 구현입니다.
  def expand(self, x, y):
    return jnp.sin(x) * y

  # 역방향 모드: 순방향 패스는 (primal_out, residuals)를 반환합니다.
  def vjp_fwd(self, nzs_in, x, y):
    return self(x, y), (jnp.cos(x), jnp.sin(x), y)

  # 역방향 모드: 역방향 패스는 (잔차, 출력 코탄젠트)를 입력 코탄젠트의
  # 튜플로 매핑합니다.
  def vjp_bwd_retval(self, res, g):
    cos_x, sin_x, y = res
    return (cos_x * g * y, sin_x * g)

  # 순방향 모드 규칙(선택 사항이며, jax.jvp 등을 쓸 때만 필요합니다).
  def jvp(self, primals, tangents):
    (x, y), (x_dot, y_dot) = primals, tangents
    return self(x, y), jnp.cos(x) * x_dot * y + jnp.sin(x) * y_dot

def f(x, y):
  return SinTimesY(jax.typeof(x), jax.typeof(y))(x, y)
```

```{code-cell}
from jax import jvp, grad

print(f(2., 3.))
y, y_dot = jvp(f, (2., 3.), (1., 0.))
print(y)
print(y_dot)
print(grad(f)(2., 3.))
```

hijax 프리미티브 하나에 순방향 모드 규칙과 역방향 모드 규칙을 모두 담을 수 있습니다. ({doc}`custom-jvp-vjp` 문서에서 다루는 기존의 `jax.custom_jvp`와 `jax.custom_vjp` 데코레이터를 쓸 때는 함수마다 한 가지 모드를 골라야 합니다.)

## 예제 문제

hijax 커스텀 도함수가 어떤 문제를 풀기 위한 것인지 감을 잡을 수 있도록 몇 가지 예제를 살펴보겠습니다. `HiPrim` API는 다음 절에서 더 자세히 소개합니다.

### 예제: 수치적 안정성

커스텀 미분 규칙의 용도 중 하나는 미분의 수치적 안정성을 높이는 것입니다.

$x \mapsto \log ( 1 + e^x )$를 계산하는 `log1pexp`라는 함수를 작성한다고 해 봅시다. `jax.numpy`로는 다음과 같이 쓸 수 있습니다:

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

하지만 여기에는 수치적 안정성 문제가 숨어 있습니다:

```{code-cell}
print(grad(log1pexp)(100.))
```

뭔가 이상합니다. $x \mapsto \log (1 + e^x)$의 도함수는 $x \mapsto \frac{e^x}{1 + e^x}$이므로, $x$가 크면 값이 1에 가까워야 합니다.

기울기 계산의 jaxpr을 보면 무슨 일이 일어나는지 좀 더 알 수 있습니다:

```{code-cell}
jit(grad(log1pexp)).trace(100.).jaxpr
```

이 jaxpr이 평가되는 과정을 차례로 따라가 보면, 마지막 줄에서 부동소수점 연산이 각각 0과 $\infty$로 반올림해 버리는 두 값을 곱하게 됩니다. 결코 좋은 일이 아닙니다. 즉, `x`가 클 때 평가하는 식은 `lambda x: (1 / (1 + jnp.exp(x))) * jnp.exp(x)`인데, 이는 사실상 `0. * jnp.inf`가 됩니다.

이렇게 크고 작은 값을 만들어 놓고 부동소수점이 항상 보장해 주지는 못하는 상쇄를 기대하기보다는, 도함수 자체를 수치적으로 더 안정적인 프로그램으로 표현하는 편이 낫습니다. 구체적으로는 수학적으로 동등한 식 $1 - \frac{1}{1 + e^x}$에 더 가깝게 평가하는 프로그램을 작성하면 됩니다. 이 식에는 상쇄가 전혀 없습니다.

이 문제가 흥미로운 이유는, 앞에서 정의한 `log1pexp`를 이미 JAX로 미분할 수 있는데도(그리고 `jit`, `vmap` 등으로 변환할 수 있는데도) `log1pexp`를 이루는 프리미티브에 표준 자동 미분 규칙을 적용하고 합성한 결과가 만족스럽지 않다는 데 있습니다. 그 대신 `log1pexp` 함수 전체를 하나의 단위로 미분하는 방법을 지정해서, 지수 함수들을 더 나은 형태로 배치하려는 것입니다.

hijax 프리미티브를 사용한 해결책은 다음과 같습니다:

```{code-cell}
class Log1pExp(HiPrim):
  def __init__(self, x_aval):
    self.in_avals = (x_aval,)
    self.out_aval = x_aval
    self.params = {}
    super().__init__()

  def expand(self, x):
    return jnp.log(1. + jnp.exp(x))

  def vjp_fwd(self, nzs_in, x):
    return self(x), x

  def vjp_bwd_retval(self, x, g):
    return ((1 - 1/(1 + jnp.exp(x))) * g,)

  def jvp(self, primals, tangents):
    (x,), (x_dot,) = primals, tangents
    return self(x), (1 - 1/(1 + jnp.exp(x))) * x_dot

  def batch(self, axis_data, args, dims):
    (x,), (x_dim,) = args, dims
    return log1pexp(x), x_dim

def log1pexp(x):
  return Log1pExp(jax.typeof(x))(x)
```

```{code-cell}
print(grad(log1pexp)(100.))
```

```{code-cell}
print(jit(log1pexp)(3.))
print(jit(grad(log1pexp))(3.))
print(vmap(jit(grad(log1pexp)))(jnp.arange(3.)))
```

`expand` 메서드는 원래 Python 함수의 역할을 합니다. `log1pexp`를 즉시 실행(eager)으로 평가할 때 실행되고, `jit`을 적용할 때 트레이싱되는 것이 바로 이 메서드입니다. `vjp_fwd`/`vjp_bwd_retval` 쌍은 역방향 모드 미분을 정의하고, `jvp`는 순방향 모드 미분을 정의합니다. (`batch` 메서드는 프리미티브를 배치 처리하는 방법을 `vmap`에 알려 줍니다. 여기서는 배치 처리된 인자에 프리미티브를 적용하며, 인자의 배치 차원이 출력에도 그대로 이어집니다. 자세한 내용은 아래에서 다룹니다.)

기울기 계산의 jaxpr을 살펴보면 안정적인 공식이 실행되는지 확인할 수 있습니다:

```{code-cell}
jit(grad(log1pexp)).trace(100.).jaxpr
```

### 예제: 미분 규약 강제하기

비슷한 용도로, 이를테면 경계에서 특정한 미분 규약을 따르도록 강제할 수 있습니다.

$f(x) = \frac{x}{1 + \sqrt{x}}$인 함수 $f : \mathbb{R}_+ \to \mathbb{R}_+$를 생각해 봅시다. 여기서 $\mathbb{R}_+ = [0, \infty)$입니다. $f$는 다음과 같은 프로그램으로 구현할 수 있습니다:

```{code-cell}
def f(x):
  return x / (1 + jnp.sqrt(x))
```

$\mathbb{R}$(실수 직선 전체) 위의 수학적 함수로 보면 $f$는 0에서 미분할 수 없습니다(도함수를 정의하는 극한이 왼쪽에서 존재하지 않기 때문입니다). 이에 따라 자동 미분은 `nan` 값을 냅니다:

```{code-cell}
print(grad(f)(0.))
```

하지만 수학적으로 $f$를 $\mathbb{R}_+$ 위의 함수로 생각하면 0에서 미분할 수 있습니다[Rudin의 Principles of Mathematical Analysis 정의 5.1, 또는 Tao의 Analysis I 3판 정의 10.1.1과 예제 10.1.6]. 또는 오른쪽에서의 방향 도함수를 쓰기로 규약을 정했다고 할 수도 있습니다. 따라서 Python 함수 `grad(f)`가 `0.0`에서 반환하기에 합당한 값이 있으며, 그 값은 `1.0`입니다. JAX의 미분 장치는 기본적으로 모든 함수가 $\mathbb{R}$ 위에서 정의된다고 가정하므로 여기서 `1.0`을 내지 않습니다.

이럴 때 커스텀 미분 규칙을 쓰면 됩니다! 구체적으로는 $\mathbb{R}_+$ 위의 도함수 $x \mapsto \frac{\sqrt{x} + 2}{2(\sqrt{x} + 1)^2}$을 이용해 규칙을 정의할 수 있습니다:

```{code-cell}
class FOnRPlus(HiPrim):
  def __init__(self, x_aval):
    self.in_avals = (x_aval,)
    self.out_aval = x_aval
    self.params = {}
    super().__init__()

  def expand(self, x):
    return x / (1 + jnp.sqrt(x))

  def vjp_fwd(self, nzs_in, x):
    return self(x), x

  def vjp_bwd_retval(self, x, g):
    return (((jnp.sqrt(x) + 2) / (2 * (jnp.sqrt(x) + 1)**2)) * g,)

def f(x):
  return FOnRPlus(jax.typeof(x))(x)
```

```{code-cell}
print(grad(f)(0.))
```

### 예제: 기울기 클리핑

수학적인 미분 계산을 표현하려는 경우도 있지만, 수학에서 한 걸음 벗어나 자동 미분이 수행하는 계산 자체를 조정하고 싶을 때도 있습니다. 대표적인 예가 역방향 모드 기울기 클리핑입니다.

기울기 클리핑은 `jnp.clip`과 역방향 모드 전용 규칙을 함께 사용해 구현할 수 있습니다. 경곗값 `lo`와 `hi`는 트레이싱되는 일반 입력입니다. 미분에는 관여하지 않지만 런타임 데이터이므로(심지어 `jit` 트레이서일 수도 있습니다), 순방향 규칙은 이 값을 잔차(residual)로 저장하고 역방향 규칙은 두 값의 코탄젠트로 `None`을 반환합니다:

```{code-cell}
def batch_dims_at_front(axis_data, args, dims):
  return [jnp.moveaxis(a, d, 0) if d is not None
          else jnp.broadcast_to(a, (axis_data.size, *jnp.shape(a)))
          for a, d in zip(args, dims)]

class ClipGradient(HiPrim):
  def __init__(self, lo_aval, hi_aval, x_aval):
    self.in_avals = (lo_aval, hi_aval, x_aval)
    self.out_aval = x_aval
    self.params = {}
    super().__init__()

  def expand(self, lo, hi, x):
    return x  # 항등 함수

  def vjp_fwd(self, nzs_in, lo, hi, x):
    return self(lo, hi, x), (lo, hi)  # 경곗값을 잔차로 저장

  def vjp_bwd_retval(self, res, g):
    lo, hi = res
    return (None, None, jnp.clip(g, lo, hi))  # None: lo와 hi의 코탄젠트는 0

  def batch(self, axis_data, args, dims):
    lo, hi, x = batch_dims_at_front(axis_data, args, dims)
    lo, hi = (b.reshape(b.shape[:1] + (1,) * (x.ndim - b.ndim) + b.shape[1:])
              for b in (lo, hi))
    return clip_gradient(lo, hi, x), 0

def clip_gradient(lo, hi, x):
  return ClipGradient(jax.typeof(lo), jax.typeof(hi), jax.typeof(x))(lo, hi, x)
```

(경곗값을 `self.params`의 정적 매개변수로 둘 수는 없습니다. params는 프리미티브 인스턴스를 생성할 때 그 안에 고정되므로 트레이싱되는 값일 수 없습니다. JIT 컴파일된 함수에 인자로 전달되는 경곗값처럼 동적 데이터일 수 있는 것은 일반 입력으로 두어야 합니다. `self.params`는 아래 `fixed_point` 예제의 Python 함수처럼 정말로 정적인 데이터에만 쓰세요.)

`vmap`을 위한 `batch` 메서드는 배치 처리된 인자에 프리미티브를 적용합니다. 이 메서드는 모든 배치 차원을 맨 앞으로 옮기고, 배치 처리되지 않은 인자는 브로드캐스팅합니다. 그런 다음 경곗값의 배치 축 뒤에 크기가 1인 축을 추가해서, `jnp.clip`에서 각 예제의 경곗값이 그 예제의 `x`와 계속 맞물리게 합니다. 배치 처리되지 않은 `x`를 브로드캐스팅하면 출력이 배치 처리된 상태로 유지되므로, 각 예제의 코탄젠트가 그 예제의 경곗값으로 클리핑됩니다. (`batch`는 아래에서 더 설명합니다.)

비교를 위해 `jnp.sin`과 그 도함수를 그려 보면 다음과 같습니다:

```{code-cell}
import matplotlib.pyplot as plt

t = jnp.linspace(0, 10, 1000)

plt.plot(jnp.sin(t))
plt.plot(vmap(grad(jnp.sin))(t))
```

다음은 기울기를 클리핑한 버전입니다. 도함수가 $\pm 0.75$에서 포화합니다:

```{code-cell}
def clip_sin(x):
  x = clip_gradient(-0.75, 0.75, x)
  return jnp.sin(x)

plt.plot(clip_sin(t))
plt.plot(vmap(grad(clip_sin))(t))
```

### 예제: Python 디버깅

수치 계산보다는 개발 과정에서 필요한 용도로, 역방향 모드 자동 미분의 역방향 패스에 `pdb` 디버거 중단점을 넣을 수 있습니다.

런타임에 발생한 `nan` 오류의 원인을 추적하거나 전파되는 코탄젠트(기울기) 값을 꼼꼼히 살펴볼 때는, 프라이멀 계산의 특정 지점에 대응하는 역방향 패스의 지점에 디버거를 넣으면 유용합니다:

```{code-cell}
import pdb

class Debug(HiPrim):
  def __init__(self, x_aval):
    self.in_avals = (x_aval,)
    self.out_aval = x_aval
    self.params = {}
    super().__init__()

  def expand(self, x):
    return x  # 항등 함수처럼 동작

  def vjp_fwd(self, nzs_in, x):
    return self(x), x

  def vjp_bwd_retval(self, x, g):
    pdb.set_trace()
    return (g,)

def debug(x):
  return Debug(jax.typeof(x))(x)

def foo(x):
  y = x ** 2
  y = debug(y)  # 대응하는 역방향 패스 단계에 pdb를 삽입
  return jnp.sin(y)
```

```python
jax.grad(foo)(3.)

> <ipython-input-113-b19a2dc1abf7>(12)vjp_bwd_retval()
-> return (g,)
(Pdb) p x
Array(9., dtype=float32)
(Pdb) p g
Array(-0.91113025, dtype=float32)
(Pdb) q
```

(`jit`을 적용한 상태를 포함해, 대화형이 아닌 방식으로 역방향 패스의 값을 관찰하는 방법은 아래 {ref}`jax-301-bwd-logging` 절을 참고하세요.)

### 예제: 반복적 구현의 음함수 미분

이 예제는 수학적으로 꽤 깊이 들어갑니다!

커스텀 VJP 규칙의 또 다른 용도는 (`jit`, `vmap` 등으로) JAX 변환은 할 수 있지만 `lax.while_loop`를 포함하는 등의 이유로 JAX로 효율적으로 미분할 수는 없는 함수를 역방향 모드로 미분하는 것입니다. (XLA HLO While 루프의 역방향 모드 도함수를 효율적으로 계산하는 XLA HLO 프로그램은 만들 수 없습니다. 그러려면 메모리를 무한정 사용하는 프로그램이 필요한데, 적어도 infeed/outfeed를 통한 부수 효과 없이는 XLA HLO로 이런 프로그램을 표현할 수 없기 때문입니다.)

예를 들어, `while_loop` 안에서 함수를 반복 적용해 고정점을 계산하는 다음 `fixed_point` 루틴을 생각해 봅시다:

```{code-cell}
from jax.lax import while_loop

def fixed_point(f, a, x_guess):
  def cond_fun(carry):
    x_prev, x = carry
    return jnp.abs(x_prev - x) > 1e-6

  def body_fun(carry):
    _, x = carry
    return x, f(a, x)

  _, x_star = while_loop(cond_fun, body_fun, (x_guess, f(a, x_guess)))
  return x_star
```

이 루틴은 방정식 $x = f(a, x)$를 $x$에 대해 수치적으로 푸는 반복 절차로, $x_{t+1}$이 $x_t$에 충분히 가까워질 때까지 $x_{t+1} = f(a, x_t)$를 반복합니다. 결과 $x^*$는 매개변수 $a$에 따라 달라지므로, 방정식 $x = f(a, x)$로 암묵적으로 정의되는 함수 $a \mapsto x^*(a)$가 있다고 볼 수 있습니다.

`fixed_point`를 사용하면 반복 절차를 수렴할 때까지 실행할 수 있습니다. 예를 들어 덧셈, 곱셈, 나눗셈만으로 제곱근을 계산하는 뉴턴 방법을 실행할 수 있습니다:

```{code-cell}
def newton_sqrt(a):
  update = lambda a, x: 0.5 * (x + a / x)
  return fixed_point(update, a, a)
```

```{code-cell}
print(newton_sqrt(2.))
```

이 함수에는 `vmap`이나 `jit`도 적용할 수 있습니다:

```{code-cell}
print(jit(vmap(newton_sqrt))(jnp.array([1., 2., 3., 4.])))
```

`while_loop` 때문에 역방향 모드 자동 미분은 적용할 수 없지만, 알고 보면 어차피 그러고 싶지도 않습니다. `fixed_point`의 구현과 그 모든 반복을 따라 미분하는 대신, 수학적 구조를 활용하면 메모리를 훨씬 적게 쓸 수 있기 때문입니다(이 경우에는 FLOP도 더 적습니다). 여기에 쓰는 도구는 음함수 정리(implicit function theorem)[Bertsekas의 Nonlinear Programming 2판 명제 A.25]이며, 이 정리는 (몇 가지 조건하에서) 이제부터 사용할 수학적 대상의 존재를 보장합니다. 요점은 해에서 선형화한 다음, 그 선형 방정식을 반복적으로 풀어 원하는 도함수를 계산하는 것입니다.

방정식 $x = f(a, x)$와 함수 $x^*$를 다시 생각해 봅시다. 목표는 $v^\mathsf{T} \mapsto v^\mathsf{T} \partial x^*(a_0)$와 같은 벡터-야코비안 곱을 평가하는 것입니다.

적어도 미분하려는 점 $a_0$ 주위의 열린 근방에서는 모든 $a$에 대해 방정식 $x^*(a) = f(a, x^*(a))$가 성립한다고 가정합시다. 양변이 $a$의 함수로서 같으므로 도함수도 같아야 합니다. 그러니 양변을 미분합니다:

$\qquad \partial x^*(a) = \partial_0 f(a, x^*(a)) + \partial_1 f(a, x^*(a)) \partial x^*(a)$.

$A = \partial_1 f(a_0, x^*(a_0))$, $B = \partial_0 f(a_0, x^*(a_0))$로 두면 구하려는 양을 다음과 같이 더 간단하게 쓸 수 있습니다.

$\qquad \partial x^*(a_0) = B + A \partial x^*(a_0)$,

이를 정리하면 다음과 같습니다.

$\qquad \partial x^*(a_0) = (I - A)^{-1} B$.

따라서 벡터-야코비안 곱을 다음과 같이 평가할 수 있습니다.

$\qquad v^\mathsf{T} \partial x^*(a_0) = v^\mathsf{T} (I - A)^{-1} B = w^\mathsf{T} B$,

여기서 $w^\mathsf{T} = v^\mathsf{T} (I - A)^{-1}$입니다. 이는 $w^\mathsf{T} = v^\mathsf{T} + w^\mathsf{T} A$와 동치이고, $w^\mathsf{T}$가 사상 $u^\mathsf{T} \mapsto v^\mathsf{T} + u^\mathsf{T} A$의 고정점이라는 것과도 동치입니다. 이 마지막 표현 덕분에 `fixed_point`의 VJP를 `fixed_point` 호출로 작성할 수 있습니다! 게다가 $A$와 $B$를 다시 풀어 쓰면, $(a_0, x^*(a_0))$에서 $f$의 VJP만 평가하면 된다는 것을 알 수 있습니다.

구현은 다음과 같습니다. 함수 인자 `f`는 미분 대상이 아니므로 `params`에 넣고(함수는 해시할 수 있습니다), `a`와 `x_guess`는 트레이싱되는 일반 입력으로 둡니다:

```{code-cell}
from functools import partial
from jax import vjp

class FixedPoint(HiPrim):
  def __init__(self, a_aval, x_aval, *, f):
    self.in_avals = (a_aval, x_aval)
    self.out_aval = x_aval
    self.params = dict(f=f)
    super().__init__()

  def expand(self, a, x_guess):
    def cond_fun(carry):
      x_prev, x = carry
      return jnp.abs(x_prev - x) > 1e-6

    def body_fun(carry):
      _, x = carry
      return x, self.f(a, x)

    _, x_star = while_loop(cond_fun, body_fun, (x_guess, self.f(a, x_guess)))
    return x_star

  def vjp_fwd(self, nzs_in, a, x_guess):
    x_star = self(a, x_guess)
    return x_star, (a, x_star)

  def vjp_bwd_retval(self, res, x_star_bar):
    a, x_star = res
    _, vjp_a = vjp(lambda a: self.f(a, x_star), a)
    a_bar, = vjp_a(fixed_point(partial(rev_iter, self.f),
                               (a, x_star, x_star_bar),
                               x_star_bar))
    return a_bar, jnp.zeros_like(x_star)

def rev_iter(f, packed, u):
  a, x_star, x_star_bar = packed
  _, vjp_x = vjp(lambda x: f(a, x), x_star)
  return x_star_bar + vjp_x(u)[0]

def fixed_point(f, a, x_guess):
  a_aval = jax.tree.map(jax.typeof, a)
  x_aval = jax.tree.map(jax.typeof, x_guess)
  return FixedPoint(a_aval, x_aval, f=f)(a, x_guess)
```

```{code-cell}
print(newton_sqrt(2.))
```

```{code-cell}
print(grad(newton_sqrt)(2.))
print(grad(grad(newton_sqrt))(2.))
```

완전히 다른 구현을 사용하는 `jnp.sqrt`를 미분해서 답을 확인할 수 있습니다:

```{code-cell}
print(grad(jnp.sqrt)(2.))
print(grad(grad(jnp.sqrt))(2.))
```

역방향 규칙이 선형 문제를 풀기 위해 `fixed_point`를 다시 호출하며, 이때 전달하는 매개변수 `a`가 배열의 pytree라는 점에 주목하세요. 아래에서 설명하듯이 `in_avals`의 각 항목 자체가 타입의 pytree일 수도 있습니다.

이 방식의 한계는 인자 `f`가 프리미티브의 정적 매개변수이므로, 미분에 관여하는 값을 클로저로 캡처할 수 없다는 점입니다. 매개변수 `a`를 `fixed_point`의 인자 목록에 명시적으로 둔 것도 이 때문입니다. 클로저로 캡처한 변수에 대한 도함수가 필요하다면, 커스텀 근 찾기 함수에서 이를 지원하는 저수준 함수 `lax.custom_root`를 고려하세요.

## `HiPrim` 기본 사용법

### hijax 프리미티브의 구조

hijax 프리미티브는 `HiPrim`의 서브클래스입니다. `__init__`에서는 다음 세 속성을 설정한 다음 `super().__init__()`을 호출해야 합니다:

* `in_avals`: 위치 인자마다 항목을 하나씩 두어 각 인자의 타입을 지정하는 튜플입니다(각 항목은 타입의 pytree일 수도 있습니다).
* `out_aval`: 출력 타입입니다(마찬가지로 타입의 pytree일 수도 있습니다).
* `params`: 해시할 수 있는 정적 매개변수를 담은 dict로, 인스턴스의 속성으로 접근할 수 있습니다(예: `params = dict(f=f)`이면 `self.f`). params는 정적입니다. 프리미티브 인스턴스 안에 고정되므로 트레이싱되는 값일 수 없으며, 동적 데이터는 입력으로 전달해야 합니다.

타입은 생성 시점에 고정되므로, 보통은 래퍼 함수를 만들어 `jax.typeof`로 인자의 타입을 구하고, 이 타입으로 프리미티브 인스턴스를 만든 다음 바로 적용합니다:

```{code-cell}
class Square(HiPrim):
  def __init__(self, x_aval):
    self.in_avals = (x_aval,)
    self.out_aval = x_aval
    self.params = {}
    super().__init__()

  def expand(self, x):
    return x * x

def square(x):
  return Square(jax.typeof(x))(x)

print(square(3.))
```

인스턴스는 호출할 수 있으며, 호출하면 프리미티브가 바인딩됩니다. 즉시 실행 문맥에서는 바로 평가되고, `jit` 트레이싱 중에는 jaxpr에 방정식(equation) 하나로 기록됩니다. 실제 인자의 타입은 `in_avals`와 대조해 검사합니다.

반드시 필요한 메서드는 `expand`뿐입니다. 이 메서드는 (정적이지 않은) 인자를 받는, JAX로 트레이싱할 수 있는 Python 함수로 구현을 제공합니다. 나머지는 모두 선택 사항이며 해당 변환을 사용할 때만 필요합니다:

| 메서드 | 변환 |
|---|---|
| `expand` | 평가와 로우어링(`jit`) |
| `vjp_fwd`와 `vjp_bwd_retval`(또는 `vjp_bwd`) | 역방향 모드 자동 미분(`grad`, `vjp`) |
| `jvp` | 순방향 모드 자동 미분(`jvp`) |
| `lin`과 `linearized` | `jax.linearize` |
| `batch` | `vmap` |
| `transpose` | 전치(일부 입력에 대해 선형인 프리미티브용) |

해당 메서드를 정의하지 않은 채 변환을 적용하면, 무엇을 구현해야 하는지 알려 주는 `NotImplementedError`가 발생합니다. 일부 규칙은 다른 규칙을 이용해 일반적인 방식으로 정의할 수 있습니다. 아래 {ref}`jax-301-derived-rules` 절을 참고하세요.

### `vjp_fwd`와 `vjp_bwd_retval`을 사용한 커스텀 VJP

`vjp_fwd`/`vjp_bwd_retval` 쌍은 `jax.custom_vjp`의 `f_fwd`/`f_bwd` 쌍과 똑같이 동작합니다({doc}`custom-jvp-vjp` 문서를 참고하세요). Haskell과 비슷한 타입 시그니처로 나타내면 다음과 같습니다:

```haskell
vjp_fwd :: (NonZeros, a) -> (b, c)
vjp_bwd_retval :: (c, CT b) -> CT a
```

`vjp_fwd` 함수는 순방향 패스를 기술합니다. 프라이멀 입력을 받아, 프라이멀 출력과 역방향 패스에서 쓰기 위해 저장할 "잔차" 데이터의 쌍을 반환합니다. (추가로 받는 첫 번째 인자 `nzs_in`은 어떤 입력이 미분 대상인지 나타내는 불리언 튜플입니다. 무시해도 되고, 필요 없는 잔차를 저장하지 않는 데 활용해도 됩니다.) 프라이멀 출력은 보통 `self(...)`를 호출해서, 즉 프리미티브 자신을 바인딩해서 계산해야 합니다. 그래야 고차 미분에서도 커스텀 규칙이 적용됩니다.

`vjp_bwd_retval` 함수는 역방향 패스를 기술합니다. 잔차와 출력의 코탄젠트를 받아, 프라이멀 입력마다 항목이 하나씩 있는 코탄젠트 튜플을 반환합니다.

```{code-cell}
class Mul(HiPrim):
  def __init__(self, x_aval, y_aval):
    self.in_avals = (x_aval, y_aval)
    self.out_aval = x_aval
    self.params = {}
    super().__init__()

  def expand(self, x, y):
    return x * y

  def vjp_fwd(self, nzs_in, x, y):
    return self(x, y), (x, y)

  def vjp_bwd_retval(self, res, g):
    x, y = res
    return (g * y, x * g)

def mul(x, y):
  return Mul(jax.typeof(x), jax.typeof(y))(x, y)

print(grad(mul)(2., 3.))
print(grad(mul, 1)(2., 3.))
```

(jax-301-vjp-bwd-accums)=

### 일반적인 역방향 API: `vjp_bwd`와 기울기 누적기

사실 `vjp_bwd_retval`은 편의를 위한 API입니다. 더 일반적인 API는 `vjp_bwd`로, 시그니처는 `vjp_bwd(self, res, outgrad, *arg_accums)`입니다. 이 메서드는 코탄젠트 값을 반환하는 대신, 프라이멀 입력마다 *기울기 누적기*(gradient accumulator)를 하나씩 받아(`in_avals` 각 항목의 pytree 구조를 따릅니다) 각각의 코탄젠트 기여분을 해당 누적기에 밀어 넣습니다. 반환값은 `None`입니다(또는 {ref}`jax-301-bwd-logging` 절에서 다루는 역방향 패스 로그의 dict입니다). 서브클래스는 `vjp_bwd`와 `vjp_bwd_retval` 중 하나만 오버라이드해야 합니다. (순방향 규칙이 구조화된 잔차를 저장하면 `vjp_bwd`는 이것도 추가 인자로 받습니다. {ref}`jax-301-structured-residuals` 절을 참고하세요.)

누적기는 `GradAccum`의 인스턴스입니다. 기대하는 코탄젠트 타입을 `acc.aval`에 담고 있으며(코탄젠트 타입은 항상 프라이멀 타입의 함수이므로 해당 프라이멀 입력의 타입으로 결정됩니다), `acc.accum(ct)`로 기여분을 받습니다. 서브클래스는 세 가지이고 모두 `jax.experimental.hijax`에서 임포트할 수 있습니다. 규칙이 이 중 어느 것을 받을지는 자동 미분을 호출하는 쪽에서 결정합니다:

* `ValAccum`은 값을 보관하고 기여분을 함수형 방식으로 더합니다. 호출하는 쪽이 기울기를 값으로 돌려받으려는, 일반적인 `jax.grad`나 `jax.vjp` 사용에서 받게 되는 누적기입니다.
* `RefAccum`은 가변 배열 `Ref`({doc}`refs` 문서를 참고하세요)를 `acc.ref`로 감싸며, `accum`은 제자리에서 더합니다. 호출하는 쪽이 `.with_refs(...)`로 기울기 ref를 바인딩하면 이 누적기를 받습니다. 규칙에서 `acc.ref`를 직접 업데이트할 수도 있으며, 기울기 버퍼의 일부만 건드리는 *인덱스* 업데이트도 가능합니다.
* `NullAccum`은 모든 것을 버립니다. 이 입력에 대한 기울기가 필요 없는 경우입니다(입력이 미분 대상이 아니거나, 호출하는 쪽이 `jax.ad.DontWant()`를 전달한 경우입니다). 이 누적기의 `accum`은 아무 일도 하지 않으므로 조건 없이 누적해도 안전합니다. 규칙에서 이 누적기인지 확인하고 작업을 건너뛸 수도 있습니다.

기본 클래스의 기본 `vjp_bwd`는 `vjp_bwd_retval`을 이용한 몇 줄짜리 코드입니다:

```python
def vjp_bwd(self, res, outgrad, /, *arg_accums):
  args_grad = self.vjp_bwd_retval(res, outgrad)
  maybe_accum = lambda acc, v: isinstance(acc, GradAccum) and acc.accum(v)
  jax.tree.map(maybe_accum, arg_accums, args_grad)
```

`vjp_bwd`를 직접 오버라이드하는 주된 이유는 희소 기울기를 제자리에서 누적하기 위해서입니다. 연산이 큰 입력에서 작은 부분만 읽는다면 코탄젠트는 대부분 0인데, `vjp_bwd_retval`을 쓰면 매번 0으로 가득한 밀집 배열을 실제로 만들 수밖에 없습니다. `vjp_bwd`를 쓰면 `RefAccum`을 받았을 때 실제로 건드린 원소에만 값을 더해 업데이트할 수 있습니다:

```{code-cell}
from jax.experimental.hijax import ShapedArray, ValAccum, RefAccum, NullAccum

class TakeElt(HiPrim):
  def __init__(self, x_aval, i):
    self.in_avals = (x_aval,)
    self.out_aval = ShapedArray((), x_aval.dtype)
    self.params = dict(i=i)
    super().__init__()

  def expand(self, x):
    return x[self.i]

  def vjp_fwd(self, nzs_in, x):
    return self(x), None

  def vjp_bwd(self, res, g, x_acc):
    if isinstance(x_acc, NullAccum):
      return                              # 기울기가 필요 없음: 작업을 건너뜀
    elif isinstance(x_acc, RefAccum):
      x_acc.ref[self.i] += g              # 제자리 희소 업데이트
    else:
      one_hot = jnp.zeros(x_acc.aval.shape, x_acc.aval.dtype).at[self.i].add(g)
      x_acc.accum(one_hot)                # 함수형 밀집 방식으로 폴백

def take_elt(x, i):
  return TakeElt(jax.typeof(x), i)(x)
```

일반적인 `jax.grad`에서는 규칙이 `ValAccum`을 받아 밀집 경로를 탑니다:

```{code-cell}
x = jnp.arange(10.)
print(grad(lambda x: take_elt(x, 3))(x))
```

하지만 호출하는 쪽이 기울기 ref를 바인딩하면 규칙은 `RefAccum`을 받고, 역방향 패스마다 원소 하나만 제자리에서 씁니다. 다음 코드에서는 밀집 원-핫 배열을 만들지 않고 여러 호출에 걸쳐 기울기를 누적합니다:

```{code-cell}
grad_ref = jax.new_ref(jnp.zeros(10))

for i in [3, 5, 3]:
  _, f_vjp = jax.vjp(lambda x: take_elt(x, i), x)
  f_vjp.with_refs(grad_ref)(1.0)

print(grad_ref)
```

```{code-cell}
def bwd_jaxpr():
  _, f_vjp = jax.vjp(lambda x: take_elt(x, 3), x)
  f_vjp.with_refs(grad_ref)(1.0)

print(jax.jit(bwd_jaxpr).trace().jaxpr)
```

이 역방향 패스는 기울기 ref에서 원소 하나를 읽고, 더하고, 쓰는 연산입니다. JAX의 자체 프리미티브도 똑같이 동작합니다. 예를 들어 `dynamic_slice`의 전치는 ref를 사용하는 누적기인지 확인한 다음 슬라이스한 윈도에만 더해서 업데이트하며, {doc}`refs` 문서의 희소 기울기 예제가 동작하는 것도 이 덕분입니다.

`jax.custom_vjp`의 역방향 규칙도 hijax로 다시 작성할 필요 없이 누적기를 받을 수 있습니다. `defvjp` 대신 `defvjp_with_accums`로 규칙을 등록하면 됩니다. 그러면 역방향 규칙은 `bwd(res, g, *arg_accums)`처럼 기존의 두 인자 뒤에 프라이멀 인자마다 누적기를 하나씩 받고, `None`(또는 로그 dict)을 반환합니다. 편의 래퍼인 `jax.custom_gradient`도 `@custom_gradient(with_accums=...)`로 같은 기능을 지원합니다. 이 래퍼의 VJP 함수는 순방향 패스에서 트레이싱되므로, 각 인자가 어떤 종류의 누적기를 받을지 `with_accums`로 선언합니다. hijax 프리미티브의 `vjp_bwd`와 달리, 이런 규칙은 미분보다 `vmap`을 먼저 적용하면 호출하는 쪽의 기울기 ref를 받을 수 없습니다. {ref}`jax-301-vmap-ref-accums` 절을 참고하세요.

### `jvp`를 사용한 커스텀 JVP

`jvp` 메서드는 순방향 모드 미분을 정의합니다. 프라이멀 입력의 튜플과 탄젠트 입력의 튜플을 받아, 프라이멀 출력과 탄젠트 출력의 쌍을 반환합니다. (경우에 따라 입력 탄젠트가 심볼릭 영(symbolic zero)일 수 있습니다. 아래 심볼릭 영 절을 참고하세요.)

```{code-cell}
class Sin(HiPrim):
  def __init__(self, x_aval):
    self.in_avals = (x_aval,)
    self.out_aval = x_aval
    self.params = {}
    super().__init__()

  def expand(self, x):
    return jnp.sin(x)

  def jvp(self, primals, tangents):
    (x,), (x_dot,) = primals, tangents
    return self(x), jnp.cos(x) * x_dot

def sin(x):
  return Sin(jax.typeof(x))(x)

y, y_dot = jvp(sin, (3.,), (1.,))
print(y)
print(y_dot)
```

`jax.custom_jvp`와 다른 점이 하나 있습니다. JAX는 기본적으로 hijax 프리미티브의 `jvp` 규칙에서 역방향 모드 미분을 자동으로 유도하지 않습니다. 따라서 위에서 정의한 `sin`에 `grad`를 적용하면 `vjp_fwd`를 구현하라는 `NotImplementedError`가 발생합니다. 두 가지 규칙을 같은 프리미티브에 모두 정의할 수 있으며(위의 요약 예제처럼), `jax.custom_jvp`와 `jax.custom_vjp`를 쓸 때와 달리 둘 중 하나를 골라야 하는 일은 없습니다. (또는 `jvp` 규칙에서 역방향 모드 규칙을 유도할 수도 있습니다. 아래 {ref}`jax-301-derived-rules` 절을 참고하세요.)

고차 미분이 가능한 것도 이 두 종류의 규칙 덕분입니다. `grad`의 `grad`는 VJP 규칙끼리 합성하지만, 예를 들어 역방향 위에 순방향을 적용하는(forward-over-reverse) `jax.hessian`에는 `jvp` 규칙도 필요합니다.

### `lin`과 `linearized`를 사용한 커스텀 선형화

`jax.linearize`는 `jvp` 규칙이나 VJP 규칙을 사용하지 않고, 전용 메서드 한 쌍을 사용합니다. `lin` 메서드는 `vjp_fwd`와 비슷하게 `nzs_in`과 프라이멀 입력을 받아 프라이멀 출력과 잔차의 쌍을 반환합니다. `linearized` 메서드는 선형 사상 자체로, 잔차와 입력 탄젠트를 받아 출력 탄젠트를 반환합니다:

```{code-cell}
class Sin(HiPrim):
  def __init__(self, x_aval):
    self.in_avals = (x_aval,)
    self.out_aval = x_aval
    self.params = {}
    super().__init__()

  def expand(self, x):
    return jnp.sin(x)

  def lin(self, nzs_in, x):
    return self(x), jnp.cos(x)

  def linearized(self, cos_x, x_dot):
    return cos_x * x_dot

def sin(x):
  return Sin(jax.typeof(x))(x)

y, f_lin = jax.linearize(sin, 3.)
print(y)
print(f_lin(1.))
```

(선형화 자체를 제어할 필요가 없다면, `jvp` 규칙이 있는 프리미티브에서는 이 두 메서드를 유도할 수 있습니다. 다음 절을 참고하세요.)

(jax-301-derived-rules)=

### 다른 규칙에서 규칙 유도하기

모든 규칙을 직접 작성할 필요는 없습니다. `jax.experimental.hijax`의 헬퍼를 사용하면 일부 규칙을 다른 규칙에서 유도할 수 있어, 직접 작성한 규칙 하나에서 나머지가 모두 따라 나오는 `jax.custom_jvp` 방식의 동작을 얻을 수 있습니다. 각 헬퍼의 이름은 한 쌍의 값을 가리키며, 클래스 본문에서 바로 언패킹하면 헬퍼가 정의하는 두 메서드가 됩니다:

* `lin, linearized = linearize_from_jvp`는 `jvp` 규칙을 부분 평가해서 선형화 지원을 유도합니다.
* `vjp_fwd, vjp_bwd_retval = vjp_from_lin`은 `lin`/`linearized` 규칙에서 역방향 모드를 유도합니다(이 규칙은 직접 작성한 것이든 `jvp`에서 유도한 것이든 상관없습니다). 선형화의 잔차를 저장하고, 역방향 패스에서 `linearized`를 전치합니다.
* `vjp_fwd, vjp_bwd_retval = vjp_from_jvp`는 `jvp` 규칙에서 역방향 모드를 직접 유도합니다. 프라이멀 입력을 잔차로 저장하고, 역방향 패스에서 `jvp` 규칙을 선형화하고 전치합니다. 이때 규칙에서 프라이멀에 의존하는 중간값은 remat처럼 다시 계산합니다.
* `jvp = jvp_from_lin`은 반대 방향으로, 직접 작성한 `lin`/`linearized` 규칙에서 순방향 모드를 유도합니다. (메서드를 하나만 정의하므로 쌍이 아니라 단일 함수입니다.)

다음은 `jvp` 규칙만 직접 작성하고 나머지를 모두 유도한 프리미티브입니다:

```{code-cell}
from jax.experimental.hijax import linearize_from_jvp, vjp_from_lin

class Sin(HiPrim):
  def __init__(self, x_aval):
    self.in_avals = (x_aval,)
    self.out_aval = x_aval
    self.params = {}
    super().__init__()

  def expand(self, x):
    return jnp.sin(x)

  def jvp(self, primals, tangents):
    (x,), (x_dot,) = primals, tangents
    return self(x), jnp.cos(x) * x_dot

  lin, linearized = linearize_from_jvp
  vjp_fwd, vjp_bwd_retval = vjp_from_lin

def sin(x):
  return Sin(jax.typeof(x))(x)

print(grad(sin)(3.))
y, sin_lin = jax.linearize(sin, 3.)
print(sin_lin(1.))
print(grad(grad(sin))(3.))
```

이 조합(순방향 패스에서 `jvp` 규칙을 한 번 부분 평가해 선형화의 잔차를 저장하고, 역방향 패스에서 남은 선형 부분을 전치하는 방식)이 바로 `jax.custom_jvp`가 역방향 모드를 구현하는 방법입니다. (`vjp_from_jvp`는 같은 값을 계산하지만 메모리와 계산량의 절충점이 다릅니다. 프라이멀 입력만 저장하고 역방향 패스에서 선형화 작업을 다시 합니다.)

`jax.custom_jvp`와 마찬가지로, 유도된 전치가 동작하려면 JVP 규칙의 출력 탄젠트가 입력 탄젠트에 대해 선형이어야 합니다. 또한 같은 프리미티브에 `jvp = jvp_from_lin`과 `lin, linearized = linearize_from_jvp`를 함께 써서 순환적으로 유도하면 오류가 발생합니다.

### jaxpr 속의 hijax 프리미티브

hijax 프리미티브는 진짜 프리미티브이므로 jaxpr에 방정식 하나로 나타납니다:

```{code-cell}
jit(mul).trace(2., 3.).jaxpr
```

`expand`는 로우어링 시점에야 트레이싱되어 인라인됩니다. 즉시 실행 문맥에서는 프리미티브를 호출할 때마다 `expand`가 다시 호출됩니다(따라서 다른 JAX 함수와 마찬가지로 `expand`에는 부수 효과를 두지 않는 것이 가장 좋습니다. 다만 `print`처럼 해롭지 않은 부수 효과는 동작을 이해하는 데 도움이 되기도 합니다):

```{code-cell}
class Noisy(HiPrim):
  def __init__(self, x_aval):
    self.in_avals = (x_aval,)
    self.out_aval = x_aval
    self.params = {}
    super().__init__()

  def expand(self, x):
    print('called expand!')
    return jnp.sin(x)

def noisy(x):
  return Noisy(jax.typeof(x))(x)

print(noisy(3.))
```

```{code-cell}
print(jit(noisy)(3.))
print(jit(noisy)(3.))  # 트레이싱이 캐시됨: 'called expand!'가 더 이상 출력되지 않음
```

프리미티브를 (`jit` 밖에서) 즉시 실행으로 사용한다면 `expand`와 미분 규칙 안에서 Python 제어 흐름도 사용할 수 있습니다. 이때는 규칙이 구체적인 값을 받기 때문입니다:

```{code-cell}
class G(HiPrim):
  def __init__(self, x_aval):
    self.in_avals = (x_aval,)
    self.out_aval = x_aval
    self.params = {}
    super().__init__()

  def expand(self, x):
    if x > 0:
      return jnp.sin(x)
    else:
      return jnp.cos(x)

  def vjp_fwd(self, nzs_in, x):
    return self(x), x

  def vjp_bwd_retval(self, x, g):
    if x > 0:
      return (2 * g,)
    else:
      return (3 * g,)

def g(x):
  return G(jax.typeof(x))(x)

print(grad(g)(1.))
print(grad(g)(-1.))
```

### `batch`를 사용한 `vmap`

`vmap`을 지원하려면 `batch` 메서드를 정의합니다. 이 메서드는 축 메타데이터, 배치 처리된 인자 값, 인자들의 배치 차원(배치 처리되지 않은 인자는 `None`)을 받아, 배치 처리된 출력과 그 배치 차원의 쌍을 반환합니다. 출력은 일반 JAX 연산으로 원하는 대로 계산하면 됩니다. 대개는 기울기 클리핑 예제의 `batch_dims_at_front` 같은 헬퍼로 배치 차원을 맨 앞으로 옮긴 다음, 배치 처리된 인자에 프리미티브 자신을 적용하는 방법이 가장 간단합니다. 원소별 규칙처럼 프리미티브의 규칙이 선행 축이 하나 더 있는 배열도 처리할 수 있으면 이 방법이 통합니다. 그러면 배치 처리된 계산도 프리미티브를 한 번 적용한 것으로 유지되고, 자동 미분에도 프리미티브 자신의 규칙이 쓰입니다:

```{code-cell}
class MulV(Mul):
  def batch(self, axis_data, args, dims):
    x, y = batch_dims_at_front(axis_data, args, dims)
    return mul(x, y), 0

def mul(x, y):
  return MulV(jax.typeof(x), jax.typeof(y))(x, y)

x = jnp.arange(3.)
y = jnp.arange(3.) + 1.
print(vmap(mul)(x, y))
print(vmap(mul, in_axes=(0, None))(x, 2.))
print(vmap(grad(mul))(x, y))
```

`batch`는 배치 처리된 결과를 다른 방법으로 계산할 수도 있습니다. 대표적인 이유는 배치 처리 전용 변형이 따로 있는 커널입니다. `expand`가 (Pallas, `jax.ffi` 등으로) 직접 작성한 커널을 호출한다면, 이 커널을 배치 처리된 인자에 적용하는 것이 불가능하거나 비효율적일 수 있습니다. 이때 `batch` 규칙에서 배치용 커널로 디스패치하면 됩니다. 더 일반적으로 말하면, `batch`를 사용해 배치 처리된 프로그램을 세밀하게 제어할 수 있습니다. 전치된 브로드캐스팅 때문에 자동 미분이 도입하는 `reduce_sum`이 어디에 위치하는지 같은 세부 사항까지도 제어할 수 있습니다.

다음은 배치 전용 커널이 있는 경우의 구조를 보여 주는 코드로, "커널"은 대역 코드입니다(그리고 이 예제에서는 벡터 인자에 대한 배치 처리만 다룹니다):

```{code-cell}
def matvec_kernel(A, x):          # Pallas나 ffi 호출 등을 대신하는 코드
  return A @ x

def batched_matvec_kernel(A, X):  # 이 커널의 배치 전용 변형
  return X @ A.T

class MatVec(HiPrim):
  def __init__(self, A_aval, x_aval):
    self.in_avals = (A_aval, x_aval)
    self.out_aval = ShapedArray((A_aval.shape[0],), A_aval.dtype)
    self.params = {}
    super().__init__()

  def expand(self, A, x):
    return matvec_kernel(A, x)

  def batch(self, axis_data, args, dims):
    A, X = args
    A_dim, x_dim = dims
    assert A_dim is None
    X = jnp.moveaxis(X, x_dim, 0)  # 벡터의 배치를 축 0을 따라 쌓음
    return batched_matvec_kernel(A, X), 0

def matvec(A, x):
  return MatVec(jax.typeof(A), jax.typeof(x))(A, x)

A = jnp.arange(6.).reshape(2, 3)
xs = jnp.arange(12.).reshape(4, 3)  # 벡터 4개의 배치
print(vmap(matvec, in_axes=(None, 0))(A, xs))
```

(jax-301-vmap-shared-outputs)=

### `vmap`과 공유 출력

`vmap`에서, 배치 처리된 입력에 전혀 의존하지 않는 프라이멀 출력은 배치 처리되지 않은 채로 남습니다. 즉, 값 하나를 모든 예제가 공유합니다. {func}`jax.custom_vjp` 함수에서는 이 때문에 역방향 모드에서 한 가지 문제가 생깁니다. 다음 예제에서 출력 0은 `y`이며, `x`에 대해서만 배치 처리하면 이 출력이 공유됩니다:

```{code-cell}
@jax.custom_vjp
def f(x, y):
  return y, x * y

def f_fwd(x, y):
  return (y, x * y), (x, y)

def f_bwd(res, cts):
  x, y = res
  ct0, ct1 = cts
  return ct1 * y, ct0 + ct1 * x

f.defvjp(f_fwd, f_bwd)

xs = jnp.arange(3.)

def loss(f, y):
  out0, out1 = vmap(f, in_axes=(0, None))(xs, y)
  return out0.sum() + out1.sum()  # 3 * y + sum(xs) * y이므로 기울기는 6
```

공유 출력의 오른쪽 코탄젠트(right cotangent)는 값 하나입니다. 여기서는 예제마다 하나씩 있는 `y`의 사본에서 1씩 나와 3이 됩니다. `f_bwd`는 이 값을 예제마다 다른 `ct1 * x`와 함께 `y`의 왼쪽 코탄젠트(left cotangent)에 더하므로, `vmap`에서는 이 왼쪽 코탄젠트가 배치 처리된 값으로 나옵니다. `y`는 배치 처리되지 않은 프라이멀 입력이므로 왼쪽 코탄젠트를 배치에 대해 합산해야 합니다. 하지만 그렇게 합산하면 공유 출력의 오른쪽 코탄젠트가 예제마다 한 번씩 더해져 6이 아니라 12가 됩니다. `vmap`은 `f_bwd` 바깥에서 왼쪽 코탄젠트의 어느 부분이 공유 출력에서 왔는지 알 수 없으므로 오류를 발생시킵니다:

```{code-cell}
try:
  grad(partial(loss, f))(2.)
except ValueError as e:
  print(e)
```

이 문제를 해결하는 한 가지 방법은 `defvjp`에 `generic_batching=True`를 전달하는 것입니다. 그러면 `vmap`은 공유 출력의 오른쪽 코탄젠트 전체를 첫 번째 예제에만 주고 나머지 예제에는 0을 주어 `f_bwd`를 실행한 다음, 왼쪽 코탄젠트를 배치에 대해 합산합니다:

```{code-cell}
f.defvjp(f_fwd, f_bwd, generic_batching=True)
print(grad(partial(loss, f))(2.))
```

이 방법은 올바른 `bwd` 규칙이라면 무엇에든 올바르게 동작하지만 낭비가 생길 수 있습니다. 공유된 오른쪽 코탄젠트로 `f_bwd`가 계산하는 내용을 이제 모든 예제에 대해 계산하는데, 하나를 제외하면 모두 0에 대한 계산입니다. 또한 0으로 채운 코탄젠트는 예제마다 사본을 하나씩 둔 것만큼 메모리를 차지합니다.

`generic_batching=True`는 `f_fwd`에도 적용됩니다. 이 함수가 공유 프라이멀 출력을 `vmap`이 보기에 배치 처리된 방식으로 계산하면, `vmap`은 첫 번째 예제의 값을 사용합니다.

다른 방법은 이 연산을 hijax 프리미티브로 정의하고, 배치 처리된 계산이 정확히 무엇인지 `batch` 규칙에 명시하는 것입니다. 다음 코드에서 배치 처리된 프리미티브는 출력 0을 공유된 상태로 유지합니다. 전체 배치를 대상으로 작성한 역방향 규칙은 이 출력의 코탄젠트를 한 번만 세고 나머지는 배치에 대해 합산합니다:

```{code-cell}
class F(HiPrim):
  def __init__(self, x_aval, y_aval):
    self.in_avals = (x_aval, y_aval)
    self.out_aval = (y_aval, x_aval)
    self.params = {}
    super().__init__()

  def expand(self, x, y):
    return y, x * y

  def vjp_fwd(self, nzs_in, x, y):
    return self(x, y), (x, y)

  def vjp_bwd_retval(self, res, cts):
    x, y = res
    ct0, ct1 = cts
    return ct1 * y, ct0 + ct1 * x

  def batch(self, axis_data, args, dims):
    (x, y), (x_dim, y_dim) = args, dims
    assert y_dim is None  # 이 예제는 x만 배치 처리함
    x = jnp.moveaxis(x, x_dim, 0)
    return FBatched(jax.typeof(x), jax.typeof(y))(x, y), (None, 0)

class FBatched(F):  # x에는 맨 앞에 배치 축이 있고, y와 출력 0은 공유됨
  def vjp_bwd_retval(self, res, cts):
    x, y = res
    ct0, ct1 = cts
    return ct1 * y, ct0 + (ct1 * x).sum(0)

def f_prim(x, y):
  return F(jax.typeof(x), jax.typeof(y))(x, y)

print(grad(partial(loss, f_prim))(2.))
```

프리미티브를 작성하면 이 문제를 코드로 해결할 수 있습니다. 공유 출력의 코탄젠트를 어떻게 처리할지는 배치용 역방향 규칙이 결정하며, 불필요한 작업 없이 처리할 수 있습니다.

순방향 모드에도 이에 대응하는 문제가 있습니다. {func}`jax.custom_jvp` 규칙은 프라이멀 출력이 배치 처리되지 않았는데도 배치 처리된 탄젠트를 만들 수 있습니다. `0. * t`로 계산한 탄젠트가 그런 예입니다. 이때 기존 구현은 프라이멀 출력도 배치 처리된 것으로 만들지만, 새 구현(`jax_custom_jvp3`)은 오류를 발생시킵니다. 탄젠트가 모든 예제에서 같다면 `jnp.zeros_like(out)`처럼 배치 처리된 입력을 쓰지 않고 계산하세요. 배치 처리된 입력을 무시하는 함수의 스트레이트 스루 추정기(straight-through estimator)처럼 탄젠트가 정말로 예제마다 다르다면, `batch` 규칙에서 출력이 배치 처리되었다고 선언하는 hijax 프리미티브를 정의해 예제마다 자신의 탄젠트를 유지하게 하세요:

```{code-cell}
class ZerosStraightThrough(HiPrim):
  def __init__(self, x_aval):
    self.in_avals = (x_aval,)
    self.out_aval = x_aval
    self.params = {}
    super().__init__()

  def expand(self, x):
    return jnp.zeros_like(x)

  def jvp(self, primals, tangents):
    (x,), (t,) = primals, tangents
    return self(x), t

  lin, linearized = linearize_from_jvp
  vjp_fwd, vjp_bwd_retval = vjp_from_lin

  def batch(self, axis_data, args, dims):
    (x,), (x_dim,) = args, dims
    return zeros_straight_through(x), x_dim  # 출력은 x와 함께 배치 처리됨

def zeros_straight_through(x):
  return ZerosStraightThrough(jax.typeof(x))(x)

xs = jnp.arange(3.)
print(jvp(vmap(zeros_straight_through), (xs,), (jnp.array([1., 2., 3.]),))[1])
print(grad(lambda x: vmap(zeros_straight_through)(x).sum())(xs))
```

(jax-301-vmap-ref-accums)=

### `vmap`과 기울기 ref

`jax.vjp(vmap(f), xs)`처럼 미분보다 `vmap`을 먼저 적용하면, `.with_refs(...)`로 바인딩한 기울기 ref는 배치 처리된 입력의 형태(shape)를 가지며 모든 예제의 기울기를 담습니다. `batch` 규칙이 있는 hijax 프리미티브는 이 ref를 제자리에서 업데이트할 수 있지만, `defvjp_with_accums`로 등록한 {func}`jax.custom_vjp` 규칙(또는 `with_accums`를 사용한 `jax.custom_gradient` VJP 함수)은 그럴 수 없습니다. 이런 규칙은 `vmap` 안에서 실행하는 방식으로 배치 처리되는데, 이때 새로운 `ValAccum`은 넘겨줄 수 있어도 호출하는 쪽의 ref는 넘겨줄 수 없습니다. 배치 처리된 입력이라면 예제마다 ref의 뷰가 필요하고, 배치 전체가 공유하는 입력이라면 모든 예제가 같은 ref를 업데이트하게 되기 때문입니다. 따라서 이런 경우에 ref를 전달하면 오류가 발생합니다:

```{code-cell}
@jax.custom_vjp
def take3(x):
  return x[3]

def take3_bwd(_, g, x_acc):
  if isinstance(x_acc, RefAccum):
    x_acc.ref[3] += g
  else:
    x_acc.accum(jnp.zeros(x_acc.aval.shape, x_acc.aval.dtype).at[3].add(g))

take3.defvjp_with_accums(lambda x: (take3(x), None), take3_bwd)

xs = jnp.arange(20.).reshape(2, 10)
_, f_vjp = jax.vjp(vmap(take3), xs)
try:
  f_vjp.with_refs(jax.new_ref(jnp.zeros((2, 10))))(jnp.ones(2))
except ValueError as e:
  print(e)
```

반면 hijax 프리미티브를 쓰면 `vmap`은 `batch` 규칙이 만드는 배치 처리된 프리미티브를 적용하고, 역방향 패스는 전체 배치에 대한 호출하는 쪽의 누적기를 넘겨 그 프리미티브의 `vjp_bwd`를 호출합니다. 여기서는 배치 처리된 ref에 대한 `RefAccum`이 전달됩니다. `...`로 인덱싱하면 한 클래스가 자신의 배치 버전 역할까지 할 수 있습니다:

```{code-cell}
class Take(HiPrim):  # x[..., i], x의 선행 배치 축은 몇 개든 가능
  def __init__(self, x_aval, i):
    self.in_avals = (x_aval,)
    self.out_aval = ShapedArray(x_aval.shape[:-1], x_aval.dtype)
    self.params = dict(i=i)
    super().__init__()

  def expand(self, x):
    return x[..., self.i]

  def vjp_fwd(self, nzs_in, x):
    return self(x), None

  def vjp_bwd(self, res, g, x_acc):
    if isinstance(x_acc, RefAccum):
      x_acc.ref[..., self.i] += g  # 전체 배치에 대해 열 하나를 제자리에서 업데이트
    else:
      zeros = jnp.zeros(x_acc.aval.shape, x_acc.aval.dtype)
      x_acc.accum(zeros.at[..., self.i].add(g))

  def batch(self, axis_data, args, dims):
    (x,), (x_dim,) = args, dims
    if x_dim is None:
      return take(x, self.i), None
    x = jnp.moveaxis(x, x_dim, 0)  # x_dim이 이미 0이면 x 자체를 반환
    return take(x, self.i), 0

def take(x, i):
  return Take(jax.typeof(x), i)(x)

grad_ref = jax.new_ref(jnp.zeros((2, 10)))
_, f_vjp = jax.vjp(vmap(lambda x: take(x, 3)), xs)
f_vjp.with_refs(grad_ref)(jnp.ones(2))
print(grad_ref)
```

```{code-cell}
def bwd_jaxpr():
  _, f_vjp = jax.vjp(vmap(lambda x: take(x, 3)), xs)
  f_vjp.with_refs(grad_ref)(jnp.ones(2))

print(jax.jit(bwd_jaxpr).trace().jaxpr)
```

배치 처리된 역방향 패스는 전체 배치에 대해 열 3을 한꺼번에 읽고, 더하고, 씁니다. 업데이트를 제자리에서 수행하려면 `batch`는 배치 처리된 입력을 배치 처리된 프리미티브에 그대로 전달해야 합니다. 호출하는 쪽의 누적기는 미분되는 함수의 입력에만 전달되고, 입력에서 계산한 값에는 새로운 `ValAccum`이 전달되기 때문입니다. 여기서는 기본값인 `in_axes=0`처럼 배치 축이 이미 맨 앞에 있으면 `jnp.moveaxis`가 `x` 자체를 반환합니다. `in_axes`가 다르면 `moveaxis`가 새 값을 만들고 업데이트는 밀집 경로를 타는데, 이 결과도 여전히 올바릅니다. 배치 축이 어디에 있든 제자리에서 업데이트하려면, `batch`가 `x`를 바꾸지 않고 전달할 수 있도록 배치 처리된 프리미티브가 배치 축을 매개변수로 받게 하세요.

배치 처리된 다른 입력도 있는 프리미티브에서 배치 전체가 공유하는 입력(`in_axes=None`)의 경우, 배치 처리된 프리미티브의 `vjp_bwd`는 공유 값에 대한 호출하는 쪽의 누적기를 받아 전체 배치의 기여분을 더합니다. 이때 `x_acc.ref[self.i] += g.sum(0)`처럼 코탄젠트의 배치 축에 대해 합산하며, 이는 위의 `FBatched`가 공유 입력 `y`를 처리하는 방식과 거의 같습니다.

## 그 밖의 기능과 세부 사항

### `list` / `tuple` / `dict` 컨테이너(와 그 밖의 pytree) 다루기

`in_avals`의 각 항목과 `out_aval` 자체는 타입의 pytree({ref}`jax-101-pytrees`)일 수 있으므로, 인자와 출력으로 배열의 pytree를 사용할 수 있습니다. 다음은 억지로 만든 예제입니다:

```{code-cell}
from collections import namedtuple
Point = namedtuple("Point", ["x", "y"])

from jax.experimental.hijax import Zero, instantiate_zeros

class FPt(HiPrim):
  def __init__(self, pt_aval):
    self.in_avals = (pt_aval,)
    self.out_aval = {'a': pt_aval.x, 'b': (pt_aval.x, pt_aval.y)}
    self.params = {}
    super().__init__()

  def expand(self, pt):
    return {'a': pt.x ** 2, 'b': (jnp.sin(pt.x), jnp.cos(pt.y))}

  def vjp_fwd(self, nzs_in, pt):
    return self(pt), pt

  def vjp_bwd_retval(self, pt, g):
    g = jax.tree.map(instantiate_zeros, g,
                     is_leaf=lambda x: isinstance(x, Zero))
    a_bar, (b0_bar, b1_bar) = g['a'], g['b']
    x_bar = 2 * pt.x * a_bar + jnp.cos(pt.x) * b0_bar
    y_bar = -jnp.sin(pt.y) * b1_bar
    return (Point(x_bar, y_bar),)

def f(pt):
  return FPt(jax.tree.map(jax.typeof, pt))(pt)

def fun(pt):
  dct = f(pt)
  return dct['a'] + dct['b'][0]

pt = Point(1., 2.)
print(f(pt))
print(grad(fun)(pt))
```

### 심볼릭 영

위 예제에는 새로운 세부 사항이 슬쩍 들어 있습니다. 역방향 규칙에 전달되는 코탄젠트에 *심볼릭 영*이 포함될 수 있다는 점입니다. 프리미티브 출력의 일부가 미분 대상 값에 영향을 주지 않으면(여기서 `fun`은 `dct['b'][1]`을 사용하지 않습니다), 이에 대응하는 코탄젠트는 0으로 채운 배열이 아니라 타입만 기록하는 특별한 클래스 `Zero`의 인스턴스입니다. 이는 `symbolic_zeros=True`를 지정해야만 심볼릭 영을 쓰는 `jax.custom_vjp`와 다른 점입니다.

심볼릭 영을 사용하면 규칙에서 불필요한 작업을 피할 수 있습니다(또는 정숫값처럼 미분할 수 없는 출력에서 생기는 오류를 피할 수 있습니다). 심볼릭 영을 직접 처리하고 싶지 않다면 위에서처럼 `instantiate_zeros`를 사용해 실제 0 배열로 만드세요.

입력 쪽에서는 `vjp_fwd`의 `nzs_in` 인자가 어떤 입력이 미분 대상인지 심볼릭하게 알려 줍니다. 이 인자는 입력마다 값이 하나씩 있는 불리언 튜플이며, `False`는 해당 입력의 탄젠트가 심볼릭 영이어서 그 입력에 대한 코탄젠트가 쓰이지 않는다는 뜻입니다. 규칙에서 이 정보를 활용하면 필요 없는 잔차를 저장하지 않을 수 있습니다:

```{code-cell}
class Mul2(HiPrim):
  def __init__(self, x_aval, y_aval):
    self.in_avals = (x_aval, y_aval)
    self.out_aval = x_aval
    self.params = {}
    super().__init__()

  def expand(self, x, y):
    return x * y

  def vjp_fwd(self, nzs_in, x, y):
    x_nz, y_nz = nzs_in
    return self(x, y), (x if y_nz else None, y if x_nz else None)

  def vjp_bwd_retval(self, res, g):
    x, y = res
    return (g * y if y is not None else None,
            x * g if x is not None else None)

def mul2(x, y):
  return Mul2(jax.typeof(x), jax.typeof(y))(x, y)

print(grad(mul2, 0)(2., 3.))  # nzs_in == (True, False), y만 저장
print(grad(mul2, 1)(2., 3.))  # nzs_in == (False, True), x만 저장
```

코탄젠트가 필요 없는 입력에 대해서는 역방향 규칙이 `None`을 반환해도 된다는 점에 주목하세요.

입력 쪽의 이 정보에 대응하는 것이 출력 쪽에도 있습니다. `vjp_fwd`는(마찬가지로 `lin`도) 선택적으로 *세 번째* 요소인 `nzs_out`을 반환해, 어떤 출력의 탄젠트가 0이 아닌지 심볼릭하게 선언할 수 있습니다. 이 값은 출력 구조와 일치하는 불리언 pytree이거나 그 구조의 접두사(prefix)입니다. 기본값인 `True`가 접두사의 예로, 브로드캐스팅되어 "전부"를 뜻합니다. 컨테이너는 자식의 수만으로 출력의 컨테이너와 대조하므로 타입까지 일치할 필요는 없습니다. 중첩된 불리언 튜플도 쓸 수 있고, `jax.vjp`가 만드는 `out_nzs`도 쓸 수 있습니다({ref}`jax-301-vjp-in-hiprim` 절을 참고하세요). 출력을 `False`로 선언하면 그 탄젠트가 심볼릭 영으로 표시됩니다. 미분할 수 없는 출력(예: 정숫값 출력)이나 미분 대상 입력에 의존하지 않는 출력이 이에 해당합니다. 그러면 역방향 규칙은 그 출력에 대해 항상 심볼릭 영 코탄젠트를 받습니다.

심볼릭 영은 순방향 모드에도 나타납니다. 예를 들어 미분 대상 입력과 상수가 섞인 인자에 프리미티브를 적용하면, `jvp` 규칙에 전달되는 탄젠트가 `Zero`일 수 있습니다. 규칙이 `jax.jvp`에서 직접 호출되든 `linearize_from_jvp`에서 부분 평가되든 마찬가지입니다. 코탄젠트와 마찬가지로, 규칙에서 심볼릭 영을 명시적으로 처리해 희소성을 활용할 수도 있고 `instantiate_zeros`로 정리할 수도 있습니다.

(jax-301-bwd-logging)=

### 역방향 패스에서 데이터 로깅하기

역방향 규칙에는 전용 출력 채널이 있습니다. `vjp_bwd` 규칙은 역방향 패스 밖으로 로깅할, 이름이 붙은 pytree들의 dict를 반환할 수 있습니다. 로그를 받으려면 `jax.grad`나 `jax.value_and_grad`에 `with_logs=True`를 전달하거나, VJP 함수를 `with_logs` 메서드로 적용하세요. `f_vjp.with_logs(out_ct)`는 `(arg_cts, logs)` 쌍을 반환합니다. 어느 쪽이든 `logs`는 실행된 모든 규칙이 반환한 dict를 병합한 것입니다. 로그는 기본적으로 버려집니다. 일반적인 `jax.grad`나 `f_vjp(out_ct)` 호출은 로그를 무시하고, `jit`에서는 로깅 계산이 죽은 코드 제거로 사라지므로, 요청하지 않는 한 비용이 들지 않습니다. 그래서 함수 시그니처를 전혀 바꾸지 않고 역방향 패스를 관찰하는(코탄젠트 값과 그 노름, `nan`이 처음 나타나는 위치 등) 가벼운 방법으로 쓸 수 있습니다:

```{code-cell}
class Square(HiPrim):
  def __init__(self, x_aval, tag):
    self.in_avals = (x_aval,)
    self.out_aval = x_aval
    self.params = dict(tag=tag)
    super().__init__()

  def expand(self, x):
    return x ** 2

  def vjp_fwd(self, nzs_in, x):
    return self(x), x

  def vjp_bwd(self, x, g, x_acc):
    x_acc.accum(2. * x * g)
    return {self.tag: {'x': x, 'ct_in': g}}  # 역방향 패스 밖으로 로깅됨

def square(x, tag='sq'):
  return Square(jax.typeof(x), tag)(x)

g, logs = jax.grad(square, with_logs=True)(3.)
print(g, logs)

y, f_vjp = jax.vjp(square, 3.)
arg_cts, logs = f_vjp.with_logs(1.)
print(arg_cts)
print(logs)
```

규칙들이 반환한 dict는 병합되며, 각 키는 역방향 패스 안에서 고유해야 합니다. 이미 로깅된 키를 규칙이 다시 반환하면 JAX는 `ValueError`를 발생시킵니다. 값이 같거나, 일반적인 VJP 호출 또는 `jax.grad`에서 로그가 버려지는 경우에도 마찬가지입니다. 오류 메시지에는 중복된 키와 그 키를 반환한 역방향 규칙의 프리미티브가 표시되고, 함께 첨부된 트레이스백은 원래의 순방향 연산을 가리킵니다.

로깅 지점이 다르면 같은 프리미티브를 반복 호출하는 경우를 포함해 서로 다른 키를 사용하세요. 여기서는 태그가 정적 매개변수이므로, 프리미티브 클래스 하나로 여러 이름에 로깅할 수 있습니다:

```{code-cell}
f = lambda x: square(square(x, 'inner'), 'outer')
_, f_vjp = jax.vjp(f, 2.)
_, logs = f_vjp.with_logs(1.)
print(logs)
```

로그는 전치된 제어 흐름을 거쳐 밖으로 나오며, 그 형태는 순방향 계산을 반영합니다:

* 전치된 `jit`에서는 그대로 나옵니다(그리고 `with_logs` 자체도 `jit` 안에서 호출하는 등 트레이싱할 수 있습니다).
* 전치된 `scan`에서는 리프별로 선행 축을 따라 쌓여 나오며, 인덱스는 순방향 반복과 일치합니다.
* 전치된 `cond`에서는 *합*(sum) 타입으로 나오며, 태그가 붙은 곱(tagged product)으로 표현됩니다. 로깅된 각 키는 어느 분기가 실행되었는지 기록하는 `CondSum`에 매핑되고, 여기에는 분기마다 슬롯이 하나씩 있습니다(아래 예제를 참고하세요).
* 전치된 `shard_map`에서는 맨 앞의 메시 축을 따라 쌓여 나옵니다(샤드별 스칼라는 형태가 `(num_shards,)`인 벡터가 됩니다).
* 재계산되는(`jax.remat`, 즉 `jax.checkpoint`) 역방향 패스에서는 그대로 나옵니다. 재계산은 무엇을 저장하고 무엇을 다시 계산할지에 영향을 줄 뿐, 무엇을 로깅할지에는 영향을 주지 않습니다.

키는 `scan` 본문 또는 `cond` 분기 안에서 고유해야 합니다. `scan`의 여러 반복에서 같은 키를 다시 쓰는 것은 값을 쌓는 방식으로 지원되며, `cond`의 서로 다른 분기는 같은 키를 해당 `CondSum`의 각기 다른 슬롯에 로깅할 수 있습니다. 이렇게 만들어진 항목의 키는 이를 둘러싼 역방향 패스의 다른 로그와 달라야 하며, 여기에는 다른 제어 흐름 호출에서 나온 로그도 포함됩니다.

```{note}
역방향 패스 로깅은 `JAX_REMAT3=1`(또는 `jax.config.update('jax_remat3', True)`)을 설정하지 않으면 `jax.remat`과 잘 맞지 않습니다. 현재 기본값인 기존 remat 구현은 remat이 적용된 코드를 `jvp` 규칙으로 미분하므로, (로그가 만들어지는) `vjp_bwd` 규칙이 remat 영역 안에서 전혀 실행되지 않습니다. `vjp_fwd`/`vjp_bwd` 규칙만 있는 hijax 프리미티브는 이 구현에서 아예 미분할 수 없습니다. 새 구현(`jax_remat3`)에서는 remat이 적용된 코드도 다른 곳과 똑같은 `vjp` 규칙으로 미분되며, 로그도 위에서 설명한 대로 나옵니다. (`defvjp_with_logs`로 등록한 `jax.custom_vjp` 규칙의 로그는 예외입니다. 이 로그는 어느 구현에서든 remat이 적용된 코드 밖으로 나옵니다.) 이 제약은 `jax_remat3`이 기본값이 되면 사라집니다.
```

예를 들어 `scan`에서는 다음과 같습니다:

```{code-cell}
def f(xs):
  c, _ = jax.lax.scan(lambda c, x: (c + square(x), None), 0., xs)
  return c

xs = jnp.arange(1., 4.)
_, f_vjp = jax.vjp(f, xs)
_, logs = f_vjp.with_logs(1.)
print(logs)
```

`cond`에서는 분기 하나만 실행되므로 로그가 합 타입을 이룹니다. 이쪽 분기의 로그 *또는* 저쪽 분기의 로그가 되는 것입니다:

```{code-cell}
def g(x):
  return jax.lax.cond(x > 0,
                      lambda x: square(x, 'pos'),
                      lambda x: 2. * square(x, 'neg'),
                      x)

_, g_vjp = jax.vjp(g, 3.)
_, logs = g_vjp.with_logs(1.)
print(logs['pos'])
print(logs['neg'])
```

로깅된 각 키는 자신만의 `CondSum`을 가집니다. `index`는 어느 분기가 실행되었는지 기록하고(`cond`의 거짓 분기는 0, 참 분기는 1입니다), `branches`에는 분기마다 슬롯이 하나씩 있습니다. 실행된 분기의 슬롯에는 실제 값이, 키를 로깅하지만 선택되지 않은 분기(여기서는 `'neg'`)의 슬롯에는 0이, 키를 아예 로깅하지 않는 분기의 슬롯에는 `None`이 들어갑니다. 분기들의 키나 타입이 서로 일치할 필요는 없으며, `cond`를 중첩하면 `CondSum`도 중첩됩니다. 모든 분기가 같은 키를 같은 pytree 구조와 타입으로 로깅하면, `CondSum` 래퍼 없이 로깅된 값이 바로 반환됩니다.

`jax.custom_vjp`의 역방향 규칙도 hijax로 다시 작성할 필요 없이 로깅할 수 있습니다. `defvjp` 대신 `defvjp_with_logs`로 규칙을 등록하면 됩니다. 차이는 역방향 규칙의 반환 규약뿐입니다. 이 규칙은 `(in_cts, logs)` 쌍을 반환하며, `in_cts`는 평소와 같은 코탄젠트 튜플이고 `logs`는 이름이 붙은 pytree들의 dict입니다. 로깅할 것이 없으면 `None`입니다. (등록 함수가 따로 필요한 이유는, 일반 `defvjp`의 역방향 규칙이 이미 임의의 코탄젠트 pytree를 반환할 수 있어 끝에 로그 dict를 붙이면 의미가 모호해지기 때문입니다.)

```{code-cell}
@jax.custom_vjp
def f(x, y):
  return jnp.sin(x) * y

def f_fwd(x, y):
  return f(x, y), (jnp.cos(x), jnp.sin(x), y)

def f_bwd(res, g):
  cos_x, sin_x, y = res
  return (cos_x * g * y, sin_x * g), {'f': {'ct_out': g}}

f.defvjp_with_logs(f_fwd, f_bwd)

_, f_vjp = jax.vjp(f, 1., 2.)
_, logs = f_vjp.with_logs(1.)
print(logs)
```

편의 래퍼인 `jax.custom_gradient`도 `@custom_gradient(with_logs=True)`로 같은 기능을 지원하며, 이때 반환된 VJP 함수는 `(in_cts, logs)` 쌍을 만듭니다.

코탄젠트를 반환하는(retval) 방식의 hijax 규칙도 로깅할 수 있습니다. `vjp_bwd_retval` 대신 `vjp_bwd_retval_logs`를 오버라이드하고, `args_grad`만 반환하는 대신 `(args_grad, logs)` 쌍을 반환하세요.

규칙이 반환하는 로그는 dict여야 합니다(또는 로그가 없다는 뜻의 `None`이어야 합니다). 그 대신 가변 ref를 사용해 역방향 패스에서 데이터를 꺼내는 방법은 {doc}`refs` 문서를 참고하세요.

(jax-301-structured-residuals)=

### 구조화된 잔차

규칙이 저장하는 잔차는 보통 평탄화되어 VJP 객체의 불투명한 리스트에 들어갑니다(`f_vjp.opaque_residuals`. {doc}`vjp-objects` 문서를 참고하세요). 규칙은 그 대신 잔차를 *구조화된* 채널로 보낼 수 있으며, 여기서는 잔차가 원하는 형태의 pytree로 유지됩니다. 구조화된 잔차(structured residuals)는 VJP 객체에서 `f_vjp.structured_residuals`로 볼 수 있고, 구조를 유지한 채 변환을 통과합니다. `scan`은 반복에 걸쳐 항목을 쌓고, `cond`는 분기의 항목을 어느 분기가 실행되었는지 기록하는 태그가 붙은 `CondSum`으로 감싸며(위에서 본 역방향 패스 로그와 같은 형태입니다), `shard_map`은 샤드별 항목을 맨 앞의 메시 축을 따라 쌓습니다.

이 기능을 사용하려면 `vjp_fwd`에서 값을 *네 개* 반환하세요. 프라이멀 출력, 일반 잔차, `nzs_out`(보통은 그냥 `True`입니다. 위의 심볼릭 영 절을 참고하세요), 구조화된 잔차입니다. 이때 역방향 규칙은 반드시 `vjp_bwd`여야 하며, 일반 잔차 다음에 구조화된 잔차를 추가 인자로 받습니다. `vjp_bwd_retval`은 구조화된 잔차와 함께 사용할 수 없습니다:

```{code-cell}
class Square(HiPrim):
  def __init__(self, x_aval):
    self.in_avals = (x_aval,)
    self.out_aval = x_aval
    self.params = {}
    super().__init__()

  def expand(self, x):
    return x ** 2

  def vjp_fwd(self, nzs_in, x):
    return self(x), (), True, {'x': x}  # 네 번째 슬롯에 sres

  def vjp_bwd(self, res, sres, g, x_acc):
    x_acc.accum(2. * sres['x'] * g)

class Cube(HiPrim):
  def __init__(self, x_aval):
    self.in_avals = (x_aval,)
    self.out_aval = x_aval
    self.params = {}
    super().__init__()

  def expand(self, x):
    return x ** 3

  def vjp_fwd(self, nzs_in, x):
    return self(x), (), True, {'x': x}

  def vjp_bwd(self, res, sres, g, x_acc):
    x_acc.accum(3. * sres['x'] ** 2 * g)

def square(x):
  return Square(jax.typeof(x))(x)

def cube(x):
  return Cube(jax.typeof(x))(x)

def f(x):
  return square(x) + cube(x)

print(grad(f)(3.))

_, f_vjp = jax.vjp(f, 3.)
print(f_vjp.structured_residuals)
```

순방향 계산의 방정식마다 항목이 하나씩 생깁니다. 두 규칙의 dict와 `add`에 대한 빈 항목입니다.

두 규칙은 같은 값, 즉 둘 다에 적용된 인자를 저장했습니다. JAX는 저장된 값의 중복을 제거하므로 이 값은 한 번만 저장됩니다. (이는 JAX가 적용할 수 있는 최적화이지 보장되는 동작은 아닙니다.)

```{code-cell}
x1, x2 = jax.tree.leaves(f_vjp.structured_residuals)
print(x1 is x2)
```

`jit`에서는 같은 최적화가 더 나아갈 수 있습니다. (여기의 `x`처럼) 전달받은 입력을 그대로 넘긴 구조화된 잔차는 컴파일된 순방향 패스의 추가 출력으로 만들 필요조차 없습니다.

네 번째 슬롯은 선형화에서도 똑같이 쓸 수 있습니다. `lin`은 `(ans, res, nzs_out, sres)`를 반환할 수 있으며, 이 경우 `linearized`는 `linearized(res, sres, *tangents)`처럼 일반 잔차 다음에 구조화된 잔차를 받습니다.

(jax-301-vjp-in-hiprim)=

### `jax.vjp`로 규칙 만들기

hijax 프리미티브의 역방향 모드 규칙과 `jax.vjp`는 표현력이 같습니다. 규칙 인터페이스의 각 부분에는 `jax.vjp`가 반환하는 VJP 객체({doc}`vjp-objects` 문서를 참고하세요)에 대응하는 것이 있습니다:

| `vjp_fwd` / `vjp_bwd` 규칙 | `jax.vjp` |
|---|---|
| `nzs_in` 인자 | `in_nzs` 인자 |
| 반환한 잔차 | VJP 객체 `f_vjp`(pytree) |
| 반환한 `nzs_out` | `f_vjp.out_nzs` |
| 반환한 구조화된 잔차 | `f_vjp.structured_residuals` |
| 기울기 누적기 | `f_vjp.with_refs(...)` |
| 반환한 로그 | `f_vjp.with_logs(...)` |

따라서 프리미티브의 규칙에서 함수에 `jax.vjp`를 호출하고 VJP 객체를 잔차로 저장하기만 하면 됩니다. VJP 객체는 자체적으로 구조화된 잔차를 담고 있으므로, 이를 분리해 전용 슬롯으로 반환하고 역방향 패스에서 다시 붙입니다:

```{code-cell}
class VJPOf(HiPrim):
  def __init__(self, f, *in_avals):
    self.in_avals = in_avals
    self.out_aval = jax.jit(f).trace(*in_avals).out_avals
    self.params = dict(f=f)
    super().__init__()

  def expand(self, *args):
    return self.f(*args)

  def vjp_fwd(self, nzs_in, *args):
    out, f_vjp = jax.vjp(self.f, *args, in_nzs=nzs_in)
    sres = f_vjp.structured_residuals
    return out, f_vjp.replace(structured_residuals=[]), f_vjp.out_nzs, sres

  def vjp_bwd(self, f_vjp, sres, outgrad, *arg_accums):
    f_vjp = f_vjp.replace(structured_residuals=sres)
    _, logs = f_vjp.with_logs.with_refs(*arg_accums)(outgrad)
    return logs

def vjp_of(f):
  return lambda *args: VJPOf(f, *map(jax.typeof, args))(*args)
```

이렇게 만든 프리미티브는 심볼릭 영과 로그까지 포함해, 감싼 함수와 똑같이 미분됩니다:

```{code-cell}
@jax.custom_vjp
def log_ct(x):
  return x
log_ct.defvjp_with_logs(lambda x: (x, None), lambda _, g: ((g,), {'ct': g}))

def f(x, y):
  return {'a': log_ct(jnp.sin(x)) * y, 'b': 2. * y}

for fn in [f, vjp_of(f)]:
  out, f_vjp = jax.vjp(fn, 1., 3., in_nzs=(True, False))
  arg_cts, logs = f_vjp.with_logs({'a': 1., 'b': 1.})
  print(f_vjp.out_nzs, arg_cts, logs)
```

기울기 ref도 감싼 함수의 역방향 패스까지 전달됩니다:

```{code-cell}
x_grad = jax.new_ref(0.)
_, f_vjp = jax.vjp(vjp_of(f), 1., 3.)
f_vjp.with_refs(x_grad, jax.ad.DontWant())({'a': 1., 'b': 1.})
print(x_grad)
```

따라서 `VJPOf` 같은 프리미티브를 출발점으로 삼으면, `vjp_bwd`에서 코탄젠트를 후처리하는 것처럼 함수의 미분에서 일부만 커스터마이즈하고 나머지는 그대로 유지할 수 있습니다.

감싼 함수의 구조화된 잔차도 `jit`에서 나올 때와 마찬가지로 리스트로 한 겹 더 중첩되어 나옵니다. {ref}`jax-301-structured-residuals` 절의 `square`와 `cube`를 사용하면 다음과 같습니다:

```{code-cell}
g = lambda x: square(x) + cube(x)
print(jax.vjp(g, 3.)[1].structured_residuals)
print(jax.vjp(vjp_of(g), 3.)[1].structured_residuals)
```

구조화된 잔차를 반드시 분리해야 하는 것은 아닙니다. 더 간단한 버전에서는 `vjp_fwd`가 `out, f_vjp, f_vjp.out_nzs`만 반환하고 `vjp_bwd`의 `sres` 인자를 없앱니다. 도함수는 똑같이 나오지만, 감싼 함수의 구조화된 잔차가 `f_vjp` 안에 일반 잔차로 저장되므로 호출하는 쪽에서는 그 내용을 볼 수 없습니다.

### 다루지 않은 내용

커스텀 도함수는 hijax의 일부일 뿐입니다. hijax 프리미티브로는 다음과 같은 일도 할 수 있습니다:

* `HiType`을 상속하고 `register_hitype`으로 등록해서 배열 이외의 새로운 타입을 도입하고, 프리미티브의 `in_avals`/`out_aval`에서 이 타입을 사용할 수 있습니다. {ref}`jax-301-hijax-types` 문서를 참고하세요.
* 일부 입력에 대해 선형인 프리미티브에 `transpose` 규칙을 정의할 수 있습니다.
* `remat` 메서드로 재계산을, `dce` 메서드로 죽은 코드 제거를 커스터마이즈할 수 있습니다.

마지막 두 가지는 별도의 문서에서 다룰 만한 주제입니다. 그때까지는 `tests/hijax_test.py`에서 좋은 예제를 찾아볼 수 있습니다.
