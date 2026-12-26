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

(jax-201-control-flow)=
# `jit`에서의 제어 흐름과 논리 연산자

<!--* freshness: { reviewed: '2026-07-09' } *-->

`jit` 밖에서 즉시(eager) 실행할 때 JAX 코드는 NumPy 코드와 똑같이 Python 제어 흐름이나 `and`, `or` 같은 논리 연산자와 함께 동작합니다. `jit`과 함께 제어 흐름과 논리 연산자를 사용할 때는 조금 더 복잡합니다.

Python 제어 흐름과 논리 연산자는 `jax.jit`의 트레이싱 시점에 평가되므로, 컴파일된 함수는 하나의 제어 경로만 나타냅니다. 논리 연산자는 단락 평가(short-circuiting)를 통해 경로에 영향을 줍니다. 경로가 입력의 값에 의존한다면 (기본적으로) `jax.jit`으로 함수를 트레이싱할 수 없습니다.

```{code-cell}
from jax import jit
import jax.numpy as jnp
```

따라서 다음 코드는 동작하지 않습니다:

```{code-cell}
:tags: [raises-exception]

@jit
def f(x):
  if x < 3:
    return 3. * x ** 2
  else:
    return -4 * x

# 실패합니다!
f(2)
```

다음 코드도 마찬가지입니다:

```{code-cell}
:tags: [raises-exception]

@jit
def g(x):
  return (x < 3) and (x > 0)

# 실패합니다!
g(2)
```

**도대체 왜 이럴까요!?**

{ref}`jax-101-tracing`과 {doc}`jit`에서 설명한 트레이싱을 떠올려 보세요. 컴파일된 코드를 캐시해 두고 여러 인자 값에 재사용할 수 있도록, `jit`은 구체적인 값 없이 JAX 타입만 갖는 트레이서로 함수를 트레이싱합니다. 위 코드가 실패하는 이유가 바로 이 일반성 때문입니다. `if x < 3`(또는 단락 평가를 하는 `and`) 같은 줄에서 Python은 경로를 고르기 위해 구체적인 값을 요구하지만, `x < 3`에는 구체적인 값이 없습니다.

여기에는 조절할 수 있는 다이얼이 있습니다. 더 추상적으로 트레이싱하면 컴파일 결과의 재사용성은 높아지지만 Python 코드에 제약이 늘고, 더 구체적으로 트레이싱하면 Python 코드는 자유로워지지만 더 자주 다시 컴파일하게 됩니다. `jit`의 `static_argnames`(또는 `static_argnums`) 인자({ref}`jax-201-jit-static-arguments`)는 이 다이얼을 인자별로 돌리는 수단으로, 지정한 인자를 구체적인 값으로 트레이싱하게 합니다. 앞의 예제 함수를 다시 보겠습니다:

```{code-cell}
def f(x):
  if x < 3:
    return 3. * x ** 2
  else:
    return -4 * x

f = jit(f, static_argnames='x')

print(f(2.))
```

이번에는 반복문이 들어 있는 예제입니다:

```{code-cell}
def f(x, n):
  y = 0.
  for i in range(n):
    y = y + x[i]
  return y

f = jit(f, static_argnames='n')

f(jnp.array([2., 3., 4.]), 2)
```

사실상 루프가 정적으로 언롤링(unrolling)됩니다.

## 인자 값에 의존하는 형태

제어 흐름 문제는 더 미묘한 방식으로도 나타납니다. `jit`을 적용할 함수에서는 내부 배열의 형태(shape)를 인자의 *값*에 따라 특수화할 수 없습니다(인자의 *형태*에 따라 특수화하는 것은 괜찮습니다). 간단한 예로, 다음은 출력 형태가 입력 값 `length`에 의존하는 함수입니다:

```{code-cell}
def example_fun(length, val):
  return jnp.ones((length,)) * val
# jit 없이는 잘 동작합니다
print(example_fun(5, 4))
```

```{code-cell}
:tags: [raises-exception]

bad_example_jit = jit(example_fun)
# 다음 호출은 실패합니다:
bad_example_jit(10, 4)
```

```{code-cell}
# static_argnames는 이 인자들이 바뀌면 다시 컴파일하라고 JAX에 알립니다:
good_example_jit = jit(example_fun, static_argnames='length')
# 첫 번째 컴파일
print(good_example_jit(10, 4))
# 다시 컴파일합니다
print(good_example_jit(5, 4))
```

예제의 `length`가 거의 바뀌지 않는다면 `static_argnames`로 충분하지만, 자주 바뀐다면 계속 다시 컴파일하게 됩니다. (호출할 때마다 형태가 실제로 달라진다면 {doc}`jit`에서 설명한, 버킷에 맞춰 패딩하는 방법을 참고하세요.)

## 구조적 제어 흐름 프리미티브

트레이싱할 수 있는 제어 흐름을 사용하면서 재컴파일도 피하고 큰 루프의 언롤링도 피하려면, JAX의 네 가지 구조적 제어 흐름 프리미티브를 사용하세요:

 - `lax.cond`: *미분 가능*
 - `lax.while_loop`: *순방향 모드로 미분 가능*
 - `lax.fori_loop`: 일반적으로 *순방향 모드로 미분 가능*, 시작과 끝 값이 정적이면 *순방향 및 역방향 모드로 미분 가능*
 - `lax.scan`: *미분 가능*

### `cond`

이에 해당하는 Python 코드는 다음과 같습니다:

```python
def cond(pred, true_fun, false_fun, operand):
  if pred:
    return true_fun(operand)
  else:
    return false_fun(operand)
```

```{code-cell}
from jax import lax

operand = jnp.array([0.])
print(lax.cond(True, lambda x: x+1, lambda x: x-1, operand))
print(lax.cond(False, lambda x: x+1, lambda x: x-1, operand))
```

Python의 `if`와 달리 여기서는 조건(predicate)이 트레이싱되는 값이어도 됩니다. 분기 선택은 컴파일된 프로그램 안에서, 런타임에 장치에서 이루어집니다.

`jax.lax`에는 동적인 조건에 따라 분기할 수 있는 함수가 두 개 더 있습니다:

- {func}`lax.select <jax.lax.select>`는 `lax.cond`의 배치 버전과 비슷하며, 선택지를 함수가 아니라 미리 계산된 배열로 표현합니다.
- {func}`lax.switch <jax.lax.switch>`는 `lax.cond`와 비슷하지만, 호출 가능한 선택지를 개수에 제한 없이 두고 그중에서 고를 수 있습니다.

또한 `jax.numpy`는 이 함수들에 대한 NumPy 스타일 인터페이스를 여러 개 제공합니다:

- 인자를 세 개 받는 {func}`jnp.where <jax.numpy.where>`는 `lax.select`의 NumPy 스타일 래퍼입니다.
- {func}`jnp.piecewise <jax.numpy.piecewise>`는 `lax.switch`의 NumPy 스타일 래퍼이지만, 스칼라 인덱스 하나가 아니라 불리언 조건 목록에 따라 분기합니다.
- {func}`jnp.select <jax.numpy.select>`의 API는 `jnp.piecewise`와 비슷하지만, 선택지를 함수가 아니라 미리 계산된 배열로 받습니다. 내부적으로는 `lax.select`를 여러 번 호출하도록 구현되어 있습니다.

### `while_loop`

이에 해당하는 Python 코드는 다음과 같습니다:

```python
def while_loop(cond_fun, body_fun, init_val):
  val = init_val
  while cond_fun(val):
    val = body_fun(val)
  return val
```

```{code-cell}
init_val = 0
cond_fun = lambda x: x < 10
body_fun = lambda x: x + 1
lax.while_loop(cond_fun, body_fun, init_val)
```

위에 적힌 미분 가능 여부에 주의하세요. `while_loop`는 순방향 모드로만 미분할 수 있습니다. 역방향 모드 자동 미분은 순방향으로 진행하면서 각 반복의 중간값을 저장했다가 루프를 거꾸로 실행해야 하므로 반복 횟수에 상한이 있어야 하는데, `while_loop`의 반복 횟수는 동적이고 상한이 없습니다. 루프를 역방향 모드로 미분하려면 길이가 고정된 `scan`이나, 경계가 정적인 `fori_loop`(이 경우 `scan`으로 로우어링(lowering)됩니다)를 사용하세요.

### `fori_loop`

이에 해당하는 Python 코드는 다음과 같습니다:

```python
def fori_loop(start, stop, body_fun, init_val):
  val = init_val
  for i in range(start, stop):
    val = body_fun(i, val)
  return val
```

```{code-cell}
init_val = 0
start = 0
stop = 10
body_fun = lambda i, x: x + i
lax.fori_loop(start, stop, body_fun, init_val)
```

### `scan`

네 가지 중 가장 널리 쓰이는 것은 {func}`jax.lax.scan`입니다. 반복 횟수가 고정된 루프로, 스텝에서 스텝으로 상태를 넘기며 필요에 따라 스텝마다 입력 배열의 슬라이스를 소비하고 스텝별 출력을 쌓습니다.

이에 해당하는 Python 코드는 다음과 같습니다:

```python
def scan(f, init, xs):
  carry = init
  ys = []
  for x in xs:
    carry, y = f(carry, x)
    ys.append(y)
  return carry, np.stack(ys)
```

```{code-cell}
def cumsum_step(carry, x):
  new_carry = carry + x
  return new_carry, new_carry   # (다음 상태, 이번 스텝의 출력)

final, cumulative = lax.scan(cumsum_step, 0.0, jnp.arange(1., 5.))
print(final)
print(cumulative)
```

Python 루프를 언롤링하는 것과 달리 `scan`은 반복이 몇 번이든 본문을 한 번만 컴파일합니다. 따라서 긴 학습 루프나 시퀀스 모델도 루프 길이에 비례하는 시간이 아니라 일정한 시간 안에 컴파일됩니다. 또한 `while_loop`와 달리 `scan`은 순방향 모드와 역방향 모드 미분을 모두 지원합니다. 이런 이유로 `jit` 안에서 학습 루프의 스텝이나 RNN의 시간 축을 표현하는 표준적인 방법으로 자리 잡았습니다.

컴파일 시간과 실행 시간 사이의 균형을 세밀하게 조정할 수 있도록 `scan`에는 `unroll` 매개변수가 있습니다. `unroll=k`로 지정하면 컴파일된 루프의 각 반복이 scan의 스텝을 `k`개씩 수행하고, `unroll=True`로 지정하면 루프를 완전히 언롤링합니다. 언롤링을 많이 할수록 XLA가 여러 스텝에 걸쳐 융합하고 병렬화할 기회가 늘어나지만, 그만큼 컴파일 시간과 프로그램 크기도 늘어납니다. 반복당 오버헤드에 비해 본문이 작을 때는 대체로 감수할 만합니다. (`lax.fori_loop`도 같은 매개변수를 받습니다.)

## 논리 연산자

`jax.numpy`는 `logical_and`, `logical_or`, `logical_not`을 제공합니다. 이 함수들은 배열에 원소별로 동작하며 `jit`에서 재컴파일 없이 평가할 수 있습니다. NumPy의 대응 함수와 마찬가지로 이항 연산자는 단락 평가를 하지 않습니다. 비트 연산자(`&`, `|`, `~`)도 `jit`과 함께 사용할 수 있습니다.

예를 들어 입력이 양의 짝수인지 확인하는 함수를 생각해 봅시다. 입력이 스칼라이면 순수 Python 버전과 JAX 버전의 결과가 같습니다.

```{code-cell}
def python_check_positive_even(x):
  is_even = x % 2 == 0
  # `and`는 단락 평가를 하므로, `is_even`이 `False`이면 `x > 0`은 평가되지 않습니다.
  return is_even and (x > 0)

@jit
def jax_check_positive_even(x):
  is_even = x % 2 == 0
  # `logical_and`는 단락 평가를 하지 않으므로, `x > 0`은 항상 평가됩니다.
  return jnp.logical_and(is_even, x > 0)

print(python_check_positive_even(24))
print(jax_check_positive_even(24))
```

`logical_and`를 사용한 JAX 버전을 배열에 적용하면 원소별 값을 반환합니다.

```{code-cell}
x = jnp.array([-1, 2, 5])
print(jax_check_positive_even(x))
```

원소가 두 개 이상인 JAX 배열에 Python 논리 연산자를 적용하면 `jit` 없이도 오류가 발생합니다. NumPy의 동작을 그대로 따른 것입니다.

```{code-cell}
:tags: [raises-exception]

print(python_check_positive_even(x))
```

## `jit` 없이 사용하는 Python 제어 흐름

이 문서에서 설명한 제약은 `jit`(그리고 `vmap`처럼 추상적인 값으로 트레이싱하는 다른 변환)에 해당합니다. `jax.grad`만 사용할 때는 `grad`가 구체적인 값으로 트레이싱하므로 `lax.cond` 없이 평범한 Python 제어 흐름을 그대로 쓸 수 있습니다. 101 문서의 {ref}`jax-101-grad-control-flow` 절을 참고하세요.

## 다음 단계

이것으로 컴파일을 다루는 문서가 마무리됩니다. 지금까지 `jit`의 이점({doc}`jit`), `jit`의 단계({doc}`aot`), 컴파일된 함수 안의 제어 흐름을 살펴보았습니다. 다음 문서인 {doc}`placement`에서는 JAX의 배치(placement) 단위인 *메시*(mesh)를 중심으로 배열이 어디에 놓이는지 다룹니다.
