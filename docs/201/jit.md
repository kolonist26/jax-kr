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

```{code-cell}
:tags: [remove-cell]

# 아래에 나오는 코드 셀 트레이스백을 간결하게 표시합니다.
%xmode minimal
```

(jax-201-jit)=
# JIT 컴파일

<!--* freshness: { reviewed: '2026-07-09' } *-->

{func}`jax.jit`은 JAX 코드를 빠르게 만드는 변환입니다. Python 함수를 하나의 최적화된 계산으로 컴파일하고, 연산을 융합하며 사용 중인 하드웨어에 맞게 특수화합니다. 이 문서에서는 컴파일의 이점, 컴파일(및 재컴파일)이 일어나는 시점, 그리고 정적 인자, 캐싱, ref와 버퍼 기부(donation)를 이용한 제자리(in-place) 업데이트, 비동기 디스패치처럼 직접 조절할 수 있는 수단을 설명합니다.

## 컴파일의 이점

`jit`이 없으면 JAX는 연산(`jnp` 함수 호출을 떠올리면 됩니다)을 만날 때마다 하나씩 장치로 디스패치해 실행합니다. 임의의 Python 제어 흐름을 쓸 수 있다는 점에서는 유연하지만, 두 가지 면에서 성능이 제한됩니다. 디스패치마다 Python과 런타임 오버헤드가 따르고, 컴파일러가 계산 전체를 한꺼번에 볼 기회가 없어 여러 연산에 걸친 최적화를 할 수 없습니다.

`jax.jit`은 두 가지 한계를 모두 해결합니다. 함수를 jaxpr로 트레이싱하고({ref}`jax-101-tracing` 참고) 그 jaxpr 전체를 [XLA](https://www.openxla.org/xla/)에 넘깁니다. XLA는 이를 하나의 최적화된 실행 파일로 컴파일하면서 연산을 융합하고, 임시 배열을 제거하고, CPU, GPU, TPU에 맞게 특수화합니다. 딥러닝에서 흔히 쓰는 연산인 *scaled exponential linear unit*([SELU](https://proceedings.neurips.cc/paper/6698-self-normalizing-neural-networks.pdf))을 예로 들어 보겠습니다:

```{code-cell}
import jax
import jax.numpy as jnp

def selu(x, alpha=1.67, lambda_=1.05):
  return lambda_ * jnp.where(x > 0, x, alpha * jnp.exp(x) - alpha)

x = jnp.arange(1000000)
%timeit selu(x).block_until_ready()
```

```{code-cell}
selu_jit = jax.jit(selu)

# 워밍업: 첫 호출에서 트레이싱과 컴파일이 일어납니다.
selu_jit(x).block_until_ready()

%timeit selu_jit(x).block_until_ready()
```

방금 일어난 일은 다음과 같습니다:

1. `selu`의 컴파일된 버전으로 `selu_jit`을 정의했습니다.
2. `x`에 대해 `selu_jit`을 한 번 호출했습니다. 트레이싱과 XLA 컴파일은 이때 일어납니다. (컴파일이 아니라 실행 시간을 재기 위해 이 워밍업 호출은 측정 루프 밖에서 합니다.)
3. 컴파일된 버전의 시간을 측정했습니다. 같은 입력 타입으로 다시 호출하면 Python 함수 `selu`는 전혀 실행되지 않고, 컴파일된 실행 파일이 바로 실행됩니다.

({func}`~jax.block_until_ready`를 사용한 점에 주목하세요. [아래](#비동기-디스패치)에서 다룰 JAX의 비동기 디스패치 때문에, 이 호출 없이 시간을 재면 작업을 *시작*하는 데 걸리는 시간만 측정됩니다.)

## 컴파일된 함수가 담는 내용

jaxpr에는 함수가 *트레이싱에 사용된 JAX 타입에 대해 실행된 그대로* 기록됩니다. Python 수준의 제어 흐름과 부수 효과는 트레이싱 도중에 처리됩니다. 함수가 랭크 같은 정적 속성에 따라 분기하면 jaxpr에는 실제로 선택된 분기만 남습니다:

```{code-cell}
def log2_if_rank_2(x):
  if x.ndim == 2:
    return jnp.log(x) / jnp.log(2.0)
  else:
    return x

jax.jit(log2_if_rank_2).trace(jnp.array([1, 2, 3])).jaxpr
```

랭크 1 입력에 대해 컴파일된 함수는 단순한 항등 함수입니다. 캐시된 실행 파일은 JAX 타입이 같은 입력에만 재사용되므로 이래도 문제가 없습니다. 랭크 2 입력이 들어오면 트레이싱을 새로 하고, 이때는 다른 분기를 따라갑니다.

순수하지 않은 함수를 `jit`과 함께 쓰면 위험한 이유가 바로 여기에 있습니다. 부수 효과는 트레이싱 시점에 한 번만 발생하고 캐시된 실행 파일에는 남지 않으므로, 첫 호출에서는 잘 동작하는 듯하다가 이후에는 소리 없이 사라질 수 있습니다. JAX가 이런 비순수성을 감지하지 못하는 경우도 많습니다. 컴파일 후에도 유지되는 디버그 출력에는 {func}`jax.debug.print`를 사용하고, 성능 비용을 감수하고 일반적인 부수 효과를 일으켜야 한다면 {doc}`callbacks`을 참고하세요. 부수 효과로 트레이서가 누출되는지 확인하려면 {func}`jax.check_tracer_leaks`를 사용하세요.

## 모든 것에 `jit`을 적용할 수 없는 이유

{ref}`jax-101-transformations`에서 보았듯이 트레이싱되는 코드가 데이터 값에 따라 항상 특수화될 수 있는 것은 아니며, `jit`은 그중에서도 극단적인 경우입니다. `jit`의 트레이서는 값을 전혀 갖지 않고 JAX 타입만 갖습니다. 따라서 값에 의존하는 Python 제어 흐름은 실패합니다:

```{code-cell}
:tags: [raises-exception]

# x의 값에 따라 조건을 나눕니다.

def f(x):
  if x > 0:
    return x
  else:
    return 2 * x

jax.jit(f)(10)  # 오류가 발생합니다
```

```{code-cell}
:tags: [raises-exception]

# x와 n을 조건으로 하는 while 루프입니다.

def g(x, n):
  i = 0
  while i < n:
    i += 1
  return x + i

jax.jit(g)(10, 20)  # 오류가 발생합니다
```

두 경우 모두 트레이싱 시점의 프로그램 흐름을 런타임 값으로 결정하려 한 것이 문제입니다. 여기의 `x`와 `n`처럼 `jit` 안에서 트레이싱되는 값은 값 자체가 아니라 JAX 타입을 통해서만 제어 흐름에 영향을 줄 수 있습니다. 컴파일된 코드 *안에서* 데이터 의존적 제어 흐름을 표현하는 구조적 제어 흐름 연산인 `jax.lax.cond`와 `jax.lax.scan`을 비롯한 자세한 내용은 {doc}`control-flow`를 참고하세요.

실용적인 방법 하나는 함수의 일부에만 `jit`을 적용하는 것입니다. 비용이 큰 작업이 루프 본문에 있다면, 본문만 컴파일하고 루프는 Python이 돌리게 하면 됩니다:

```{code-cell}
@jax.jit
def loop_body(prev_i):
  return prev_i + 1

def g_inner_jitted(x, n):
  i = 0
  while i < n:
    i = loop_body(i)
  return x + i

g_inner_jitted(10, 20)
```

이렇게 하면 루프 자체에 대해서는 여러 연산에 걸친 최적화를 포기하게 되지만, 각 반복은 컴파일된 상태로 실행됩니다. (이 방법을 쓴다면 반복마다 실수로 다시 컴파일하는 일이 없도록 아래의 [JIT와 캐싱](#jit와-캐싱)을 읽어 보세요.)

(jax-201-jit-static-arguments)=
## 인자를 정적으로 지정하기

인자의 값에 따라 분기하는 방법 중 하나는 그 인자를 *정적*으로, 즉 트레이싱되는 배열이 아니라 트레이싱 시점에 고정되는 일반 Python 값으로 취급하는 것입니다. `jax.jit`의 매개변수 `static_argnums`와 `static_argnames`가 이 역할을 합니다:

```{code-cell}
f_jit_correct = jax.jit(f, static_argnums=0)
print(f_jit_correct(10))
```

```{code-cell}
g_jit_correct = jax.jit(g, static_argnames=['n'])
print(g_jit_correct(10, 20))
```

`jit`을 데코레이터로 쓰면서 정적 인자를 지정하려면 데코레이터 팩토리 패턴을 사용하세요:

```{code-cell}
@jax.jit(static_argnames=['n'])
def g_jit_decorated(x, n):
  i = 0
  while i < n:
    i += 1
  return x + i

print(g_jit_decorated(10, 20))
```

컴파일된 실행 파일은 각 정적 인자의 *값*에 맞게 특수화되므로, 정적 인자에 처음 보는 값이 들어올 때마다 JAX는 다시 컴파일합니다. 따라서 인자를 정적으로 지정하는 방법은 함수가 받을 값의 종류가 제한적일 때만 좋은 전략입니다. 정적 인자의 값은 캐시 키의 일부가 되므로 반드시 해시 가능해야 합니다.

## JIT와 캐싱

`jit`이 적용된 함수를 처음 호출하면 트레이싱과 컴파일이 수행됩니다. 이후 같은 입력 타입으로 호출하면 캐시된 컴파일 결과를 사용합니다. 흔히 쓰는 패턴 몇 가지가 이 캐시를 소리 없이 무력화하므로, 컴파일 캐시의 동작 방식을 이해하는 것이 중요합니다.

`f = jax.jit(g)`라고 정의했다고 합시다. `f`를 처음 호출하면 컴파일이 일어나고 그 결과로 나온 실행 파일이 캐시됩니다. 캐시 키에는 다음이 포함됩니다:

- 인자의 JAX 타입. 새로운 형태(shape)나 dtype이 들어오면 새로 트레이싱하고 컴파일합니다.
- 모든 정적 인자의 값.
- 함수 `g` 자체의 객체 동일성(object identity).

마지막 항목에서 실용적인 교훈을 얻을 수 있습니다. 루프나 다른 내부 스코프에서 정의한 임시 함수에는 `jax.jit`을 호출하지 마세요. 캐시는 함수의 객체 동일성에 의존하기 때문에, 새로 만든 람다나 `partial` 객체는 같은 코드를 감싸고 있더라도 매번 새로운 함수로 보이고, 매번 다시 컴파일됩니다:

```{code-cell}
from functools import partial

def unjitted_loop_body(prev_i):
  return prev_i + 1

def g_inner_jitted_partial(x, n):
  i = 0
  while i < n:
    # 이렇게 하지 마세요! 새로 만든 `partial`은 매번 해시가 다르므로
    # 반복할 때마다 다시 컴파일됩니다.
    i = jax.jit(partial(unjitted_loop_body))(i)
  return x + i

def g_inner_jitted_lambda(x, n):
  i = 0
  while i < n:
    # 이것도 하지 마세요! 같은 문제입니다. 반복마다 새 람다가 만들어집니다.
    i = jax.jit(lambda x: unjitted_loop_body(x))(i)
  return x + i

def g_inner_jitted_normal(x, n):
  i = 0
  while i < n:
    # 이 방법은 괜찮습니다. `jax.jit`이 매번 같은 함수 객체를 보고
    # 캐시된 실행 파일을 찾아냅니다.
    i = jax.jit(unjitted_loop_body)(i)
  return x + i

print("jit called in a loop with partials:")
%timeit g_inner_jitted_partial(10, 20).block_until_ready()

print("jit called in a loop with lambdas:")
%timeit g_inner_jitted_lambda(10, 20).block_until_ready()

print("jit called in a loop with caching:")
%timeit g_inner_jitted_normal(10, 20).block_until_ready()
```

프로그램이 예상보다 자주 다시 컴파일된다면 `jax_explain_cache_misses` 설정 옵션을 켜 보세요. 트레이싱 캐시 미스가 날 때마다 JAX가 그 이유를 출력합니다:

```{code-cell}
jax.config.update("jax_explain_cache_misses", True)

@jax.jit
def double(x):
  return 2 * x

_ = double(jnp.arange(3))    # 캐시 미스: 처음 보는 함수
_ = double(jnp.arange(3))    # 캐시 적중: 출력 없음
_ = double(jnp.arange(3.0))  # 캐시 미스: x의 JAX 타입이 바뀜
```

```{code-cell}
jax.config.update("jax_explain_cache_misses", False)
```

더 가벼운 신호만 필요하다면 `jax_log_compiles`를 사용하세요. 원인 진단 없이 컴파일마다 로그를 한 줄씩 남깁니다. 트레이싱이나 컴파일 시간 자체가 문제가 될 때는 진단 실전 가이드인 {doc}`slow-compilation`을 참고하세요.

끝없는 재컴파일을 일으키는 또 다른 전형적인 원인은 호출할 때마다 형태가 실제로 달라지는 데이터입니다. 길이가 제각각인 시퀀스나 에포크 끝에 남는 덜 채워진 마지막 배치가 그런 예입니다. 캐시 키가 JAX 타입을 기준으로 하므로 형태가 새로울 때마다 새로 컴파일합니다. 표준적인 해결책은 형태가 가변적인 데이터를 소수의 고정된 *버킷* 형태에 맞춰 패딩하는 것입니다. 약간의 낭비되는 계산(그리고 마스킹용 `jnp.where` 한두 개)을 감수하는 대신 컴파일 횟수를 일정 한도로 묶을 수 있습니다.

영구 컴파일 캐시({ref}`jax-501-compilation-cache`)는 프로세스를 재시작해도 컴파일된 실행 파일을 유지합니다. 반대로 {func}`jax.clear_caches`는 캐시된 트레이스와 실행 파일을 모두 버립니다.

## 메서드에 `jit` 사용하기

대부분의 `jax.jit` 예제는 독립적인 함수를 데코레이트하지만, 언젠가는 *메서드*에 `jit`을 적용하고 싶어질 것입니다:

```{code-cell}
:tags: [raises-exception]

class CustomClass:
  def __init__(self, x: jax.Array, mul: bool):
    self.x = x
    self.mul = mul

  @jax.jit  # <---- 어떻게 해야 올바를까요?
  def calc(self, y):
    if self.mul:
      return self.x * y
    return y

c = CustomClass(2, True)
c.calc(3)
```

문제는 `calc`의 첫 번째 인자가 `CustomClass` 타입의 `self`인데, JAX가 이 타입을 어떻게 다뤄야 할지 모른다는 점입니다. 기본 전략은 세 가지이며, 뒤로 갈수록 유연합니다.

### 전략 1: `jit`을 적용한 헬퍼 함수

가장 간단한 방법은 JAX와 호환되는 인자만 받는 독립적인 헬퍼 함수에 `jit`을 적용하고, 메서드에서 이 함수를 호출하는 것입니다:

```{code-cell}
class CustomClass:
  def __init__(self, x: jax.Array, mul: bool):
    self.x = x
    self.mul = mul

  def calc(self, y):
    return _calc(self.mul, self.x, y)

@jax.jit(static_argnums=0)
def _calc(mul, x, y):
  if mul:
    return x * y
  return y

c = CustomClass(2, True)
print(c.calc(3))
```

이 방법은 단순하고 명시적이며, JAX가 `CustomClass`를 전혀 알 필요가 없습니다. 대신 메서드의 로직이 클래스 밖에 놓이게 됩니다.

### 전략 2: `self`를 정적으로 지정하기

`self` 인자를 정적으로 지정하는 패턴도 흔히 쓰입니다. 하지만 단순하게 적용하면 잘못 동작합니다:

```{code-cell}
class CustomClass:
  def __init__(self, x: jax.Array, mul: bool):
    self.x = x
    self.mul = mul

  # 주의: 아래에서 보겠지만 잘못된 코드입니다. 복사해서 쓰지 마세요!
  @jax.jit(static_argnums=0)
  def calc(self, y):
    if self.mul:
      return self.x * y
    return y

c = CustomClass(2, True)
print(c.calc(3))
```

실행은 되지만 결함이 있습니다. 정적 인자는 캐시 키가 되므로 JAX는 정적 인자의 해시와 동등성 비교에 의존합니다. 사용자 정의 객체의 기본 `__hash__`는 객체 ID이고 객체를 변경해도 바뀌지 않습니다. 그래서 객체를 변경하면 아무런 경고 없이 오래된 컴파일 코드가 사용됩니다:

```{code-cell}
c.mul = False
print(c.calc(3))  # 3이 출력되어야 하지만... 캐시는 mul이 바뀐 것을 모릅니다
```

객체의 내용을 기준으로 `__hash__`와 `__eq__`를 정의해 서로 다른 객체가 실제로 캐시 미스를 일으키게 하면 문제를 부분적으로 해결할 수 있습니다:

```{code-cell}
class CustomClass:
  def __init__(self, x: jax.Array, mul: bool):
    self.x = x
    self.mul = mul

  @jax.jit(static_argnums=0)
  def calc(self, y):
    if self.mul:
      return self.x * y
    return y

  def __hash__(self):
    return hash((self.x, self.mul))

  def __eq__(self, other):
    return (isinstance(other, CustomClass) and
            (self.x, self.mul) == (other.x, other.mul))
```

이 방법은 **객체를 절대 변경하지 않는 한** `jit`을 비롯한 여러 변환과 함께 잘 동작합니다. 해시 키로 쓰이는 값을 변경하면 미묘한 문제가 생기며, Python의 가변 컨테이너(`dict`, `list`)가 `__hash__`를 정의하지 않는 이유도 여기에 있습니다. 클래스가 자신의 속성을 변경한다면 사실상 정적인 것이 아니므로, 더 나은 방법을 써야 합니다.

### 전략 3: 클래스를 pytree로 등록하기

가장 유연한 방법은 타입을 커스텀 pytree 노드로 등록하고({ref}`jax-101-custom-pytrees` 참고), 어느 부분이 동적 데이터이고 어느 부분이 정적 메타데이터인지 명시하는 것입니다:

```{code-cell}
from jax import tree_util

class CustomClass:
  def __init__(self, x: jax.Array, mul: bool):
    self.x = x
    self.mul = mul

  @jax.jit
  def calc(self, y):
    if self.mul:
      return self.x * y
    return y

  def _tree_flatten(self):
    children = (self.x,)          # 배열 / 동적 값
    aux_data = {'mul': self.mul}  # 정적 값
    return (children, aux_data)

  @classmethod
  def _tree_unflatten(cls, aux_data, children):
    return cls(*children, **aux_data)

tree_util.register_pytree_node(CustomClass,
                               CustomClass._tree_flatten,
                               CustomClass._tree_unflatten)
```

이제 `self`는 다른 pytree 인자와 똑같이 `jit`을 거칩니다. `children`의 배열은 트레이싱되고 `aux_data`는 정적으로 취급되며, `static_argnums` 없이 `@jax.jit`만 써도 동작하고, 앞에서 본 문제들도 저절로 해결됩니다:

```{code-cell}
c = CustomClass(2, True)
print(c.calc(3))

c.mul = False                        # 변경이 감지됩니다
print(c.calc(3))

c = CustomClass(jnp.array(2), True)  # 해시할 수 없는 x도 지원됩니다
print(c.calc(3))
```

클래스가 데이터클래스라면 {func}`jax.tree_util.register_dataclass`로 훨씬 간단하게 같은 결과를 얻을 수 있습니다. {ref}`jax-101-custom-pytrees`를 참고하세요.

(jax-201-jit-refs)=
## ref를 이용한 제자리 업데이트

컴파일된 함수의 입력과 출력은 불변 배열이므로 `jit` 경계에서는 모든 출력에 새 버퍼가 할당됩니다. 파라미터를 받아 새 파라미터를 반환하는 학습 스텝처럼 개념적으로는 입력을 *업데이트*할 뿐인 경우에도 마찬가지입니다. 컴파일된 계산 안에서는 XLA가 메모리를 적극적으로 재사용하지만, 추가 정보를 주지 않으면 입력 버퍼를 출력에 재사용하지는 못합니다. JAX에서 이를 알리는 방법은 두 가지입니다. 데이터를 **ref**로 전달하거나, 입력 버퍼를 **기부**하는 것입니다. ref는 의도를 직접 표현하므로 먼저 다룹니다. 이어서 다룰 기부는 더 오래된 메커니즘으로, 기존 JAX 코드 곳곳에서 만나게 됩니다.

`jit`이 적용된 함수에 전달된 ref({ref}`jax-101-refs`)는 가변 메모리를 나타냅니다. ref를 통한 쓰기는 제자리에서 일어나며 새 버퍼를 할당하지 않습니다. 호출 전후로 버퍼 주소가 그대로인 것을 확인할 수 있습니다:

```{code-cell}
@jax.jit
def sin_inplace(x_ref):
  x_ref[...] = jnp.sin(x_ref[...])

x_ref = jax.new_ref(jnp.arange(3.0))
print(x_ref.unsafe_buffer_pointer(), x_ref)
sin_inplace(x_ref)
print(x_ref.unsafe_buffer_pointer(), x_ref)
```

`sin_inplace`는 `x_ref`가 가리키는 버퍼를 업데이트하므로 주소가 바뀌지 않습니다. 일반적으로 `jit`에서는 ref가 고정된 버퍼 주소를 가리키고, 인덱스를 이용한 업데이트가 제자리에서 수행된다고 보면 됩니다.

```{note}
**일시적인 제약:** 현재 ref를 입력으로 받는 순수하지 않은 `jit` 컴파일 함수는 순수한 `jit` 컴파일 함수보다 Python에서의 디스패치가 느립니다. 덜 최적화된 경로를 거치기 때문입니다.
```

ref를 사용하려면 함수를 다르게 작성해야 합니다. 함수형 업데이트가 아니라 인덱스를 이용한 쓰기로 값을 변경해야 하기 때문입니다. 이미 함수형으로 작성된 코드(기존 JAX 코드 대부분이 그렇고, 생태계 전반의 관례이기도 합니다)라면 버퍼 기부로 함수를 바꾸지 않고도 제자리 업데이트 효과를 얻을 수 있습니다.

(jax-201-buffer-donation)=
## 버퍼 기부

JAX는 계산을 실행할 때 모든 입력과 출력에 장치 버퍼를 사용합니다. 어떤 입력이 계산 후에 필요하지 않고 형태와 원소 타입이 출력 중 하나와 일치한다면, 그 입력 버퍼를 출력을 담는 데 쓰도록 *기부*할 수 있습니다. 그러면 최대 메모리 사용량이 기부한 버퍼의 크기만큼 줄어듭니다. 대표적인 예는 새 상태가 이전 상태를 대체하는 함수형 업데이트입니다:

```python
params, state = jax.jit(update_fn, donate_argnums=(0, 1))(params, state)
```

기부는 결국 불변 배열에 대한 메모리 효율적인 함수형 업데이트입니다. 컴파일된 계산 *안에서는* XLA가 버퍼를 자동으로 재사용합니다. 하지만 `jit` 경계에서는 `donate_argnums`(또는 `donate_argnames`)로 별도로 약속하지 않는 한, JAX는 입력에 대한 참조가 아직 남아 있을 수 있다고 가정해야 합니다:

```python
def add(x, y):
  return x + y

x = jax.device_put(np.ones((2, 3)))
y = jax.device_put(np.ones((2, 3)))
# `y`의 버퍼를 기부하면서 `add`를 실행합니다. 결과는
# `y`와 형태와 타입이 같으므로 `y`의 버퍼를 공유합니다.
z = jax.jit(add, donate_argnums=(1,))(x, y)
```

기부에는 지켜야 할 규칙과 주의할 점이 있습니다:

- **기부한 버퍼는 이후 무효가 됩니다.** 호출 후에 기부한 입력을 사용하면 오류가 발생합니다:

  ```python
  z = jax.jit(add, donate_argnums=(1,))(x, y)
  w = y + 1  # 위에서 버퍼를 기부한 `y`를 다시 사용합니다
  # >> RuntimeError: Array has been deleted with shape=float32[2,3].
  ```

- **`donate_argnums`와 `donate_argnames`를 함께 쓰면 이름 매칭이 꺼집니다.** `donate_argnums`만 지정하면 해당 매개변수를 키워드로 전달했을 때도 기부가 이루어지며(JAX가 `inspect.signature`로 위치와 이름을 맞춥니다), `donate_argnames`도 마찬가지입니다. 하지만 둘 다 지정하면 JAX는 `donate_argnums`에 있는 위치 인자와 `donate_argnames`에 있는 키워드 인자만 기부합니다. 다음 코드는 `state`는 기부하지만 `params`는 기부하지 않습니다:

  ```python
  jax.jit(update_fn, donate_argnums=0, donate_argnames='state')(params=params, state=state)
  ```

- **pytree 인자는 모든 버퍼를 기부합니다.** pytree 인자를 기부하면 그 안의 모든 배열이 기부됩니다:

  ```python
  def add_ones(xs: list[jax.Array]):
    return [x + 1 for x in xs]

  xs = [jax.device_put(np.ones((2, 3))), jax.device_put(np.ones((3, 4)))]
  # `xs`에 있는 두 배열의 버퍼를 모두 기부합니다.
  z = jax.jit(add_ones, donate_argnums=0)(xs)
  ```

- **사용할 수 없는 기부는 경고와 함께 무시됩니다.** 기부된 버퍼가 이를 담을 출력보다 많거나, 기부된 버퍼와 형태 및 원소 타입이 일치하는 출력이 없으면 `UserWarning: Some donated buffers were not usable`이 표시됩니다.

위의 주의점에서 알 수 있듯이, 기부는 불변 의미론 위에 얹은 약속이며 미묘하게 잘못 쓸 여지가 있습니다. 이 약속은 일부만, 그것도 런타임에만 검사됩니다. 코드 구조를 자유롭게 바꿀 수 있다면 ref(위의 {ref}`jax-201-jit-refs`)를 사용하세요. 같은 의도를 표현하면서도 잘못 쓸 여지가 더 적습니다. 함수형으로 작성된 코드, 즉 오늘날 대부분의 JAX 코드에서는 여전히 기부가 표준 메커니즘입니다.

(jax-201-async-dispatch)=
## 비동기 디스패치

성능 모델에서 알아야 할 요소가 하나 더 있습니다. `jit`을 쓰든 쓰지 않든 해당하는 내용으로, JAX는 계산이 끝나기를 기다리지 않고 Python에 제어를 돌려줍니다. 다음 코드를 보세요:

```{code-cell}
import numpy as np
from jax import random

x = random.uniform(random.key(0), (1000, 1000))
jnp.dot(x, x) + 3.0
```

`jnp.dot(x, x)`를 실행하면 JAX는 {class}`jax.Array`를 곧바로 반환합니다. 이 배열은 사실 *퓨처(future)*, 즉 장치에서 생성될 예정이지만 아직 준비되지 않았을 수도 있는 값입니다. 기다리지 않고도 JAX 타입을 확인하거나 이후의 JAX 계산에 전달할 수 있습니다. 호스트에서 값을 실제로 *들여다볼* 때(출력하거나 NumPy 배열로 변환할 때)만 Python은 계산이 끝날 때까지 기다립니다. (위 셀에 값이 표시된 이유는 결과를 렌더링하면서 대기가 강제되었기 때문입니다.)

덕분에 Python은 장치보다 "앞서 달리면서" 이전 작업이 실행되는 동안 다음 작업을 큐에 넣을 수 있고, Python 오버헤드는 임계 경로에서 벗어납니다.

비동기 연산에서는 시간 측정이 조금 까다롭습니다. 단순하게 시간을 재면 디스패치 시간만 측정됩니다:

```{code-cell}
%time jnp.dot(x, x)
```

1000×1000 행렬 곱셈에 1밀리초도 걸리지 않는다면 의심스러울 만큼 빠른 것입니다. 실제 계산 시간을 재려면 {func}`~jax.block_until_ready`로 완료될 때까지 기다리세요:

```{code-cell}
%time jnp.dot(x, x).block_until_ready()
```

`block_until_ready`처럼 결과를 호스트로 전송하지 않고 대기만 하는 방식은 `np.asarray(...)`로 전송을 강제하는 것보다 대체로 빠르며, 마이크로벤치마크에 적합합니다. JAX 코드를 벤치마크할 때는 이와 비슷한 함정이 몇 가지 더 있습니다. {doc}`profiling`은 그 이야기로 시작합니다.

## 다음 단계

- {doc}`aot`: `jit`의 단계(트레이싱, 로우어링(lowering), 컴파일)를 미리 실행해 내용을 살펴보거나 제어합니다.
- {doc}`profiling`: 최적화하기 전에 측정하세요. 벤치마크의 함정과 JAX 프로파일러를 다룹니다.
- {doc}`control-flow`: 컴파일된 코드 *안에서* 동작하는 조건문과 반복문을 표현합니다.
- {doc}`debugging`: `jit` 안의 값을 출력하고 살펴봅니다.
- {doc}`slow-compilation`: 트레이싱이나 컴파일 자체가 병목일 때 참고하세요.
- {doc}`precision`: 행렬 곱셈의 속도와 정확도 사이의 균형을 조절합니다.
- {doc}`controlling-xla`: XLA 컴파일러 플래그와 연산별 메타데이터를 다룹니다.
