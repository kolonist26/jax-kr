---
jupytext:
  formats: ipynb,md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: jax-dev
  language: python
  name: python3
---

+++ {"id": "hjM_sV_AepYf"}

# 🔪 JAX의 날카로운 모서리(The Sharp Bits) 🔪

<!--* freshness: { reviewed: '2024-06-03' } *-->

[![Colab에서 열기](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jax-ml/jax/blob/main/docs/notebooks/Common_Gotchas_in_JAX.ipynb) [![Kaggle에서 열기](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jax-ml/jax/blob/main/docs/notebooks/Common_Gotchas_in_JAX.ipynb)

+++ {"id": "4k5PVzEo2uJO"}

이탈리아의 시골길을 거닐다 보면, 사람들은 **JAX**에 [*"una anima di pura programmazione funzionale"*](https://www.sscardapane.it/iaml-backup/jax-intro/)가 있다고 주저 없이 말해 줄 것입니다.

**JAX**는 수치 프로그램의 **변환**을 **표현**하고 **조합**하기 위한 언어입니다. **JAX**는 수치 프로그램을 CPU나 가속기(GPU/TPU)용으로 **컴파일**할 수도 있습니다. JAX는 많은 수치 및 과학 프로그램에서 훌륭하게 동작하지만, **아래에서 설명하는 특정 제약을 지켜 작성한 경우에만** 그렇습니다.

```{code-cell} ipython3
:id: GoK_PCxPeYcy

import numpy as np
from jax import jit
from jax import lax
from jax import random
import jax
import jax.numpy as jnp
```

+++ {"id": "gX8CZU1g2agP"}

## 🔪 순수 함수

+++ {"id": "2oHigBkW2dPT"}

JAX의 변환과 컴파일은 함수적으로 순수한 Python 함수에서만 동작하도록 설계되었습니다. 모든 입력 데이터는 함수의 매개변수로 전달되고, 모든 결과는 함수의 결과로 출력되어야 합니다. 순수 함수는 같은 입력으로 호출하면 항상 같은 결과를 반환합니다.

다음은 함수적으로 순수하지 않아서 JAX가 Python 인터프리터와 다르게 동작하는 함수의 예입니다. JAX 시스템은 이러한 동작을 보장하지 않는다는 점에 유의하세요. JAX를 올바르게 사용하는 방법은 함수적으로 순수한 Python 함수에만 사용하는 것입니다.

```{code-cell} ipython3
:id: A6R-pdcm4u3v
:outputId: 25dcb191-14d4-4620-bcb2-00492d2f24e1

def impure_print_side_effect(x):
  print("Executing function")  # 부수 효과입니다
  return x

# 부수 효과는 첫 번째 실행에서 나타납니다
print ("First call: ", jit(impure_print_side_effect)(4.))

# 같은 타입과 형태의 매개변수로 다시 실행하면 부수 효과가 나타나지 않을 수 있습니다
# 이제 JAX가 캐싱된 컴파일 결과를 호출하기 때문입니다
print ("Second call: ", jit(impure_print_side_effect)(5.))

# 인자의 타입이나 형태가 바뀌면 JAX는 Python 함수를 다시 실행합니다
print ("Third call, different type: ", jit(impure_print_side_effect)(jnp.array([5.])))
```

```{code-cell} ipython3
:id: -N8GhitI2bhD
:outputId: fd3624c9-197d-42cb-d97f-c5e0ef885467

g = 0.
def impure_uses_globals(x):
  return x + g

# JAX는 첫 번째 실행에서 전역 변수의 값을 캡처합니다
print ("First call: ", jit(impure_uses_globals)(4.))
g = 10.  # 전역 변수를 업데이트합니다

# 이후의 실행은 아무 경고 없이 캐싱된 전역 변수 값을 사용할 수 있습니다
print ("Second call: ", jit(impure_uses_globals)(5.))

# 인자의 타입이나 형태가 바뀌면 JAX는 Python 함수를 다시 실행합니다
# 이때는 전역 변수의 최신 값을 읽게 됩니다
print ("Third call, different type: ", jit(impure_uses_globals)(jnp.array([4.])))
```

```{code-cell} ipython3
:id: RTB6iFgu4DL6
:outputId: 16697bcd-3623-49b1-aabb-c54614aeadea

g = 0.
def impure_saves_global(x):
  global g
  g = x
  return x

# JAX는 인자에 특별한 트레이싱 값을 넣어 변환된 함수를 한 번 실행합니다
print ("First call: ", jit(impure_saves_global)(4.))
print ("Saved global: ", g)  # 저장된 전역 변수에는 JAX 내부 값이 들어 있습니다
```

+++ {"id": "Mlc2pQlp6v-9"}

Python 함수가 내부에서 실제로 상태를 가진 객체를 사용하더라도, 외부 상태를 읽거나 쓰지 않는다면 함수적으로 순수할 수 있습니다:

```{code-cell} ipython3
:id: TP-Mqf_862C0
:outputId: 78d55886-54de-483c-e7c4-bafd1d2c7219

def pure_uses_internal_state(x):
  state = dict(even=0, odd=0)
  for i in range(10):
    state['even' if i % 2 == 0 else 'odd'] += x
  return state['even'] + state['odd']

print(jit(pure_uses_internal_state)(5.))
```

+++ {"id": "cDpQ5u63Ba_H"}

`jit`을 적용하려는 JAX 함수나 제어 흐름 프리미티브에서는 이터레이터를 사용하지 않는 것이 좋습니다. 이터레이터는 다음 원소를 가져오기 위해 상태를 도입하는 Python 객체이므로 JAX의 함수형 프로그래밍 모델과 호환되지 않기 때문입니다. 다음 코드에는 JAX에서 이터레이터를 잘못 사용하는 예가 몇 가지 있습니다. 대부분은 오류를 반환하지만 일부는 예상치 못한 결과를 냅니다.

```{code-cell} ipython3
:id: w99WXa6bBa_H
:outputId: 52d885fd-0239-4a08-f5ce-0c38cc008903

import jax.numpy as jnp
from jax import make_jaxpr

# lax.fori_loop
array = jnp.arange(10)
print(lax.fori_loop(0, 10, lambda i,x: x+array[i], 0)) # 예상한 결과 45
iterator = iter(range(10))
print(lax.fori_loop(0, 10, lambda i,x: x+next(iterator), 0)) # 예상치 못한 결과 0

# lax.scan
def func11(arr, extra):
    ones = jnp.ones(arr.shape)
    def body(carry, aelems):
        ae1, ae2 = aelems
        return (carry + ae1 * ae2 + extra, carry)
    return lax.scan(body, 0., (arr, ones))
make_jaxpr(func11)(jnp.arange(16), 5.)
# make_jaxpr(func11)(iter(range(16)), 5.) # 오류 발생

# lax.cond
array_operand = jnp.array([0.])
lax.cond(True, lambda x: x+1, lambda x: x-1, array_operand)
iter_operand = iter(range(10))
# lax.cond(True, lambda x: next(x)+1, lambda x: next(x)-1, iter_operand) # 오류 발생
```

+++ {"id": "oBdKtkVW8Lha"}

## 🔪 제자리 업데이트

+++ {"id": "JffAqnEW4JEb"}

NumPy에서는 다음과 같이 하는 데 익숙할 것입니다:

```{code-cell} ipython3
:id: om4xV7_84N9j
:outputId: 88b0074a-4440-41f6-caa7-031ac2d1a96f

numpy_array = np.zeros((3,3), dtype=np.float32)
print("original array:")
print(numpy_array)

# 값을 변경하는 제자리 업데이트
numpy_array[1, :] = 1.0
print("updated array:")
print(numpy_array)
```

+++ {"id": "go3L4x3w4-9p"}

하지만 `jax.Array`에 인덱스를 사용한 제자리(in-place) 업데이트를 시도하면 **오류**가 발생합니다!  (☉_☉)

```{code-cell} ipython3
:id: iOscaa_GecEK
:outputId: 26fdb703-a476-4b7f-97ba-d28997ef750c

%xmode Minimal
```

```{code-cell} ipython3
:id: 2AxeCufq4wAp
:outputId: fa4a87ad-1a84-471a-a3c5-a1396c432c85
:tags: [raises-exception]

jax_array = jnp.zeros((3,3), dtype=jnp.float32)

# JAX 배열을 제자리에서 업데이트하면 오류가 발생합니다!
jax_array[1, :] = 1.0
```

그리고 `__iadd__` 방식의 제자리 업데이트를 시도하면 **NumPy와 다르게 동작합니다**!  (☉_☉)  (☉_☉)

```{code-cell} ipython3
jax_array = jnp.array([10, 20])
jax_array_new = jax_array
jax_array_new += 10
print(jax_array_new)  # `jax_array_new`는 새 값 [20, 30]에 다시 바인딩되지만...
print(jax_array)      # 원래 값은 [10, 20]으로 바뀌지 않습니다!

numpy_array = np.array([10, 20])
numpy_array_new = numpy_array
numpy_array_new += 10
print(numpy_array_new)  # `numpy_array_new is numpy_array`이고, 제자리에서
print(numpy_array)      # 업데이트되었으므로 둘 다 [20, 30]입니다!
```

NumPy는 제자리 변경을 수행하도록 `__iadd__`를 정의하기 때문입니다. 반면 `jax.Array`는 `__iadd__`를 정의하지 않으므로, Python은 `jax_array_new += 10`을 `jax_array_new = jax_array_new + 10`의 문법적 설탕(syntactic sugar)으로 취급합니다. 즉 어떤 배열도 변경하지 않고 변수만 다시 바인딩합니다.

+++ {"id": "7mo76sS25Wco"}

변수의 제자리 변경을 허용하면 프로그램을 분석하고 변환하기 어려워집니다. JAX는 프로그램이 순수 함수이기를 요구합니다.

그 대신 JAX는 [JAX 배열의 `.at` 속성](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.ndarray.at.html#jax.numpy.ndarray.at)을 사용한 *함수형* 배열 업데이트를 제공합니다.

+++ {"id": "hfloZ1QXCS_J"}

️⚠️ `jit`이 적용된 코드와 `lax.while_loop` 또는 `lax.fori_loop` 안에서 슬라이스의 **크기**는 인자의 *값*에 대한 함수일 수 없고, 인자의 *형태*(shape)에 대한 함수여야만 합니다. 슬라이스의 시작 인덱스에는 이런 제약이 없습니다. 이 제한에 대한 자세한 내용은 아래의 **제어 흐름** 절을 참고하세요.

+++ {"id": "X2Xjjvd-l8NL"}

### 배열 업데이트: `x.at[idx].set(y)`

+++ {"id": "SHLY52KQEiuX"}

예를 들어 위의 업데이트는 다음과 같이 작성할 수 있습니다:

```{code-cell} ipython3
:id: PBGI-HIeCP_s
:outputId: de13f19a-2066-4df1-d503-764c34585529

jax_array = jnp.zeros((3,3), dtype=jnp.float32)
updated_array = jax_array.at[1, :].set(1.0)
print("updated array:\n", updated_array)
```

+++ {"id": "zUANAw9sCmgu"}

NumPy의 업데이트와 달리 JAX의 배열 업데이트 함수는 제자리에서 동작하지 않습니다. 즉 업데이트된 배열은 새 배열로 반환되고, 원래 배열은 업데이트로 변경되지 않습니다.

```{code-cell} ipython3
:id: dbB0UmMhCe8f
:outputId: 55d46fa1-d0de-4c43-996c-f3bbc87b7175

print("original array unchanged:\n", jax_array)
```

+++ {"id": "eM6MyndXL2NY"}

하지만 **jit**으로 컴파일된 코드 안에서 `x.at[idx].set(y)`의 **입력 값** `x`를 재사용하지 않는다면, 컴파일러는 배열 업데이트가 *제자리에서* 일어나도록 최적화합니다.

+++ {"id": "7to-sF8EmC_y"}

### 다른 연산을 사용한 배열 업데이트

+++ {"id": "ZY5l3tAdDmsJ"}

인덱스를 사용한 배열 업데이트로 값을 덮어쓰기만 할 수 있는 것은 아닙니다. 예를 들어 다음과 같이 인덱스를 사용한 덧셈을 할 수 있습니다:

```{code-cell} ipython3
:id: tsw2svao8FUp
:outputId: 3c62a3b1-c12d-46f0-da74-791ec4b61e0b

print("original array:")
jax_array = jnp.ones((5, 6))
print(jax_array)

new_jax_array = jax_array.at[::2, 3:].add(7.)
print("new array post-addition:")
print(new_jax_array)
```

+++ {"id": "sTjJ3WuaDyqU"}

인덱스를 사용한 배열 업데이트에 대한 자세한 내용은 [`.at` 속성 문서](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.ndarray.at.html#jax.numpy.ndarray.at)를 참고하세요.

+++

(jax-jit-class-methods)=
## 🔪 클래스 메서드에 `jax.jit` 사용하기

[`jax.jit`](https://docs.jax.dev/en/latest/_autosummary/jax.jit.html) 예제의 대부분은 독립적인 Python 함수를 데코레이트하지만, 클래스 안의 메서드를 데코레이트하면 문제가 조금 복잡해집니다. 예를 들어 메서드에 표준적인 `jax.jit` 표기를 사용한 다음의 간단한 클래스를 생각해 봅시다:

```{code-cell} ipython3
import jax.numpy as jnp
from jax import jit

class CustomClass:
  def __init__(self, x: jnp.ndarray, mul: bool):
    self.x = x
    self.mul = mul

  @jit  # <---- 어떻게 해야 올바를까요?
  def calc(self, y):
    if self.mul:
      return self.x * y
    return y
```

하지만 이 방식으로 만든 메서드를 호출하려고 하면 오류가 발생합니다:

```{code-cell} ipython3
:tags: [raises-exception]

c = CustomClass(2, True)
c.calc(3)
```

문제는 함수의 첫 번째 인자가 `CustomClass` 타입의 `self`이고, JAX가 이 타입을 다루는 방법을 모른다는 것입니다. 이 경우 사용할 수 있는 기본 전략은 세 가지이며, 아래에서 하나씩 살펴보겠습니다.

+++

### 전략 1: JIT 컴파일된 헬퍼 함수

가장 간단한 방법은 클래스 외부에 헬퍼 함수를 만들어 일반적인 방식으로 JIT 데코레이터를 적용하는 것입니다. 예를 들면 다음과 같습니다:

```{code-cell} ipython3
class CustomClass:
  def __init__(self, x: jnp.ndarray, mul: bool):
    self.x = x
    self.mul = mul

  def calc(self, y):
    return _calc(self.mul, self.x, y)

@jit(static_argnums=0)
def _calc(mul, x, y):
  if mul:
    return x * y
  return y
```

결과는 예상대로 동작합니다:

```{code-cell} ipython3
c = CustomClass(2, True)
print(c.calc(3))
```

이 방식의 장점은 간단하고 명시적이며, `CustomClass` 타입의 객체를 다루는 방법을 JAX에 알려 줄 필요가 없다는 것입니다. 하지만 메서드의 로직을 모두 한곳에 두고 싶을 수도 있습니다.

+++

### 전략 2: `self`를 정적으로 표시하기

또 다른 일반적인 패턴은 `static_argnums`를 사용해 `self` 인자를 정적으로 표시하는 것입니다. 하지만 예상치 못한 결과를 피하려면 주의해야 합니다. 단순히 다음과 같이 하고 싶을 수 있습니다:

```{code-cell} ipython3
class CustomClass:
  def __init__(self, x: jnp.ndarray, mul: bool):
    self.x = x
    self.mul = mul

  # 주의: 아래에서 보듯이 이 예제는 잘못되었습니다. 복사해서 붙여 넣지 마세요!
  @jit(static_argnums=0)
  def calc(self, y):
    if self.mul:
      return self.x * y
    return y
```

이 메서드를 호출하면 더 이상 오류가 발생하지 않습니다:

```{code-cell} ipython3
c = CustomClass(2, True)
print(c.calc(3))
```

하지만 함정이 있습니다. 첫 번째 메서드 호출 뒤에 객체를 변경하면, 이후의 메서드 호출이 잘못된 결과를 반환할 수 있습니다:

```{code-cell} ipython3
c.mul = False
print(c.calc(3))  # 3을 출력해야 함
```

왜 그럴까요? 객체를 정적으로 표시하면 사실상 JIT 내부 컴파일 캐시의 딕셔너리 키로 사용됩니다. 즉 해시(`hash(obj)`), 동등성(`obj1 == obj2`), 객체 동일성(`obj1 is obj2`)이 일관되게 동작한다고 가정합니다. 커스텀 객체의 기본 `__hash__`는 객체 ID이므로, JAX는 변경된 객체 때문에 다시 컴파일해야 한다는 사실을 알 방법이 없습니다.

객체에 적절한 `__hash__`와 `__eq__` 메서드를 정의하면 이 문제를 부분적으로 해결할 수 있습니다. 예를 들면 다음과 같습니다:

```{code-cell} ipython3
class CustomClass:
  def __init__(self, x: jnp.ndarray, mul: bool):
    self.x = x
    self.mul = mul

  @jit(static_argnums=0)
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

(`__hash__`를 재정의할 때의 요구 사항에 대한 자세한 논의는 [`object.__hash__`](https://docs.python.org/3/reference/datamodel.html#object.__hash__) 문서를 참고하세요).

이 방법은 **객체를 절대 변경하지 않는 한** JIT을 비롯한 변환과 함께 올바르게 동작합니다. 해시 키로 사용되는 객체를 변경하면 여러 미묘한 문제가 생깁니다. 예를 들어 가변 Python 컨테이너(예: [`dict`](https://docs.python.org/3/library/stdtypes.html#dict), [`list`](https://docs.python.org/3/library/stdtypes.html#list))가 `__hash__`를 정의하지 않고, 대응하는 불변 컨테이너(예: [`tuple`](https://docs.python.org/3/library/stdtypes.html#tuple))는 정의하는 이유가 여기에 있습니다.

클래스가 (메서드 안에서 `self.attr = ...`를 설정하는 것처럼) 제자리 변경에 의존한다면, 그 객체는 진정으로 "정적"이지 않으며 정적으로 표시하면 문제가 생길 수 있습니다. 다행히 이런 경우를 위한 다른 방법이 있습니다.

+++

### 전략 3: `CustomClass`를 PyTree로 만들기

클래스 메서드를 올바르게 JIT 컴파일하는 가장 유연한 방법은 해당 타입을 커스텀 PyTree 객체로 등록하는 것입니다. [커스텀 pytree 노드](https://docs.jax.dev/en/latest/custom_pytrees.html#pytrees-custom-pytree-nodes)를 참고하세요. 이렇게 하면 클래스의 어떤 구성 요소를 정적으로 다루고 어떤 구성 요소를 동적으로 다룰지 정확히 지정할 수 있습니다. 코드는 다음과 같습니다:

```{code-cell} ipython3
class CustomClass:
  def __init__(self, x: jnp.ndarray, mul: bool):
    self.x = x
    self.mul = mul

  @jit
  def calc(self, y):
    if self.mul:
      return self.x * y
    return y

  def _tree_flatten(self):
    children = (self.x,)  # 배열 / 동적 값
    aux_data = {'mul': self.mul}  # 정적 값
    return (children, aux_data)

  @classmethod
  def _tree_unflatten(cls, aux_data, children):
    return cls(*children, **aux_data)

from jax import tree_util
tree_util.register_pytree_node(CustomClass,
                               CustomClass._tree_flatten,
                               CustomClass._tree_unflatten)
```

확실히 손이 더 많이 가지만, 앞에서 사용한 더 간단한 방식들의 문제를 모두 해결합니다:

```{code-cell} ipython3
c = CustomClass(2, True)
print(c.calc(3))
```

```{code-cell} ipython3
c.mul = False  # 변경이 감지됨
print(c.calc(3))
```

```{code-cell} ipython3
c = CustomClass(jnp.array(2), True)  # 해시할 수 없는 x도 지원됨
print(c.calc(3))
```

`tree_flatten`과 `tree_unflatten` 함수가 클래스의 관련 속성을 모두 올바르게 처리하기만 하면, 특별한 표기 없이도 이 타입의 객체를 JIT 컴파일된 함수의 인자로 직접 사용할 수 있습니다.

+++ {"id": "oZ_jE2WAypdL"}

## 🔪 범위를 벗어난 인덱싱

+++ {"id": "btRFwEVzypdN"}

NumPy에서는 다음과 같이 배열의 경계를 벗어난 인덱스를 사용하면 오류가 발생하는 데 익숙할 것입니다:

```{code-cell} ipython3
:id: 5_ZM-BJUypdO
:outputId: c9c41ae8-2653-4219-e6dc-09b03faa3b95
:tags: [raises-exception]

np.arange(10)[11]
```

+++ {"id": "eoXrGARWypdR"}

하지만 가속기에서 실행되는 코드에서 오류를 일으키기는 어렵거나 불가능할 수 있습니다. 따라서 JAX는 범위를 벗어난 인덱싱에 대해 오류가 아닌 다른 동작을 선택해야 합니다(유효하지 않은 부동소수점 연산의 결과가 `NaN`이 되는 것과 비슷합니다). 인덱싱 연산이 배열 인덱스 업데이트(예: `index_add` 또는 `scatter` 계열 프리미티브)이면 범위를 벗어난 인덱스의 업데이트는 건너뜁니다. 연산이 배열 인덱스로 값을 가져오는 것(예: NumPy 인덱싱 또는 `gather` 계열 프리미티브)이면 **무언가**는 반환해야 하므로 인덱스를 배열의 경계로 제한합니다. 예를 들어 다음 인덱싱 연산은 배열의 마지막 값을 반환합니다:

```{code-cell} ipython3
:id: cusaAD0NypdR
:outputId: af1708aa-b50b-4da8-f022-7f2fa67030a8

jnp.arange(10)[11]
```

+++ {"id": "NAcXJNAcDi_v"}

범위를 벗어난 인덱스에 대한 동작을 더 세밀하게 제어하고 싶다면 [`ndarray.at`](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.ndarray.at.html)의 선택적 매개변수를 사용할 수 있습니다. 예를 들면 다음과 같습니다:

```{code-cell} ipython3
:id: -0-MaFddO-xy
:outputId: 746c4b2b-a90e-4ec9-de56-ed6682d451e5

jnp.arange(10.0).at[11].get()
```

```{code-cell} ipython3
:id: g5JEJtIUPBXi
:outputId: 4a0f6854-1165-47f2-e1ac-5a21fa2b8516

jnp.arange(10.0).at[11].get(mode='fill', fill_value=jnp.nan)
```

+++ {"id": "J8uO8yevBa_M"}

값을 가져올 때의 이러한 동작 때문에, NaN으로만 이루어진 슬라이스에 대해 NumPy라면 오류를 일으키는 `jnp.nanargmin`이나 `jnp.nanargmax` 같은 함수가 JAX에서는 -1을 반환한다는 점에 유의하세요.

또한 위에서 설명한 두 동작은 서로 역의 관계가 아니므로, 인덱스 업데이트를 인덱스 조회로 바꾸고 그 반대로도 바꾸는 역방향 모드 자동 미분은 [범위를 벗어난 인덱싱의 의미론을 보존하지 않습니다](https://github.com/jax-ml/jax/issues/5760). 따라서 JAX에서 범위를 벗어난 인덱싱은 [정의되지 않은 동작(undefined behavior)](https://en.wikipedia.org/wiki/Undefined_behavior)의 한 사례로 생각하는 편이 좋을 수 있습니다.

+++ {"id": "LwB07Kx5sgHu"}

## 🔪 배열이 아닌 입력: NumPy와 JAX 비교

NumPy는 일반적으로 API 함수의 입력으로 Python 리스트나 튜플을 기꺼이 받아들입니다:

```{code-cell} ipython3
:id: sErQES14sjCG
:outputId: 601485ff-4cda-48c5-f76c-2789073c4591

np.sum([1, 2, 3])
```

+++ {"id": "ZJ1Wt1bTtrSA"}

JAX는 이와 달리 일반적으로 도움이 되는 오류를 반환합니다:

```{code-cell} ipython3
:id: DFEGcENSsmEc
:outputId: 08535679-6c1f-4dd9-a414-d8b59310d1ee
:tags: [raises-exception]

jnp.sum([1, 2, 3])
```

+++ {"id": "QPliLUZztxJt"}

이는 의도적인 설계 선택입니다. 트레이싱되는 함수에 리스트나 튜플을 전달하면 성능이 조용히 저하될 수 있고, 그렇지 않으면 이를 알아채기 어려울 수 있기 때문입니다.

예를 들어 리스트 입력을 허용하는 다음과 같은 관대한 버전의 `jnp.sum`을 생각해 봅시다:

```{code-cell} ipython3
:id: jhe-L_TwsvKd
:outputId: ab2ee183-d9ec-45cc-d6be-5009347e1bc5

def permissive_sum(x):
  return jnp.sum(jnp.array(x))

x = list(range(10))
permissive_sum(x)
```

+++ {"id": "m0XZLP7nuYdE"}

출력은 예상한 그대로이지만 내부에는 잠재적인 성능 문제가 숨어 있습니다. JAX의 트레이싱(tracing) 및 JIT 컴파일 모델에서 Python 리스트나 튜플의 각 원소는 별개의 JAX 변수로 취급되어, 하나씩 처리되고 장치로 전송됩니다. 위의 ``permissive_sum`` 함수의 jaxpr에서 이를 확인할 수 있습니다:

```{code-cell} ipython3
:id: k81u6DQ7vAjQ
:outputId: 869fc3b9-feda-4aa9-d2e5-5b5107de102d

make_jaxpr(permissive_sum)(x)
```

+++ {"id": "C0_dpCfpvCts"}

리스트의 각 항목이 별개의 입력으로 처리되므로, 트레이싱과 컴파일 오버헤드가 리스트의 크기에 비례해 늘어납니다. 이런 뜻밖의 상황을 막기 위해 JAX는 리스트와 튜플을 배열로 암묵적으로 변환하지 않습니다.

JAX 함수에 튜플이나 리스트를 전달하고 싶다면 먼저 명시적으로 배열로 변환하세요:

```{code-cell} ipython3
:id: nFf_DydixG8v
:outputId: e31b43b3-05f7-4300-fdd2-40e3896f6f8f

jnp.sum(jnp.array(x))
```

+++ {"id": "MUycRNh6e50W"}

## 🔪 난수

JAX의 의사 난수 생성은 NumPy와 중요한 차이가 있습니다. 간단한 사용법은 {ref}`jax-101-random`을 참고하세요. 더 자세한 내용은 {ref}`의사 난수 튜토리얼 <jax-101-random>`에서 다룹니다.

+++ {"id": "rg4CpMZ8c3ri"}

## 🔪 제어 흐름

이 내용은 {ref}`jax-201-control-flow` 절로 옮겼습니다.

+++ {"id": "OxLsZUyRt_kF"}

## 🔪 동적 형태

+++ {"id": "1tKXcAMduDR1"}

`jax.jit`, `jax.vmap`, `jax.grad` 등의 변환 안에서 사용되는 JAX 코드에서는 모든 출력 배열과 중간 배열의 형태(shape)가 정적이어야 합니다. 즉 형태가 다른 배열에 들어 있는 값에 의존할 수 없습니다.

예를 들어 `jnp.nansum`을 직접 구현한다면 다음과 같이 시작할 수 있습니다:

```{code-cell} ipython3
:id: 9GIwgvfLujiD

def nansum(x):
  mask = ~jnp.isnan(x)  # NaN이 아닌 값을 선택하는 불리언 마스크
  x_without_nans = x[mask]
  return x_without_nans.sum()
```

+++ {"id": "43S7wYAiupGe"}

JIT이나 그 밖의 변환 밖에서는 예상대로 동작합니다:

```{code-cell} ipython3
:id: ITYoNQEZur4s
:outputId: a9a03d25-9c54-43b6-d35e-aea6c448d680

x = jnp.array([1, 2, jnp.nan, 3, 4])
print(nansum(x))
```

+++ {"id": "guup5n8xvGI-"}

이 함수에 `jax.jit`이나 다른 변환을 적용하려고 하면 오류가 발생합니다:

```{code-cell} ipython3
:id: nms9KjQEvNTz
:outputId: d8ae982f-111d-45b6-99f8-37715e2eaab3
:tags: [raises-exception]

jax.jit(nansum)(x)
```

+++ {"id": "r2aGyHDkvauu"}

문제는 `x_without_nans`의 크기가 `x`에 들어 있는 값에 의존한다는 것입니다. 다시 말해 크기가 *동적*입니다. JAX에서는 다른 방법을 사용해 동적 크기의 배열이 필요한 상황을 피해 갈 수 있는 경우가 많습니다. 예를 들어 여기서는 인자가 세 개인 형태의 `jnp.where`를 사용해 NaN 값을 0으로 바꾸면, 동적 형태를 피하면서 같은 결과를 계산할 수 있습니다:

```{code-cell} ipython3
:id: Zbuj7Dg1wnSg
:outputId: 81a5e356-cd28-4709-b307-07c6254c82de

@jax.jit
def nansum_2(x):
  mask = ~jnp.isnan(x)  # NaN이 아닌 값을 선택하는 불리언 마스크
  return jnp.where(mask, x, 0).sum()

print(nansum_2(x))
```

+++ {"id": "uGH-jqK7wxTl"}

동적 형태의 배열이 나타나는 다른 상황에서도 비슷한 요령을 쓸 수 있습니다.

+++ {"id": "DKTMw6tRZyK2"}

## 🔪 NaN과 Inf 디버깅

함수와 기울기에 나타나는 NaN/Inf 값의 원인을 찾으려면 `jax_debug_nans`와 `jax_debug_infs` 플래그를 사용하세요. {ref}`jax-201-debugging`을 참고하세요.

+++ {"id": "YTktlwTTMgFl"}

## 🔪 배정밀도(64비트)

현재 JAX는 피연산자를 `double`로 공격적으로 승격하는 NumPy API의 경향을 완화하기 위해 기본적으로 단정밀도 숫자를 강제합니다. 많은 머신러닝 응용에서는 바람직한 동작이지만, 뜻밖의 결과로 당황할 수도 있습니다!

```{code-cell} ipython3
:id: CNNGtzM3NDkO
:outputId: b422bb23-a784-44dc-f8c9-57f3b6c861b8

x = random.uniform(random.key(0), (1000,), dtype=jnp.float64)
x.dtype
```

+++ {"id": "VcvqzobxNPbd"}

배정밀도 숫자를 사용하려면 **시작 시점에** `jax_enable_x64` 설정 변수를 설정해야 합니다.

방법은 몇 가지가 있습니다:

1. 환경 변수 `JAX_ENABLE_X64=True`를 설정해 64비트 모드를 활성화할 수 있습니다.

2. 시작 시점에 `jax_enable_x64` 설정 플래그를 직접 설정할 수 있습니다:

   ```python
   # 다시 말하지만, 시작 시점에만 동작합니다!
   import jax
   jax.config.update("jax_enable_x64", True)
   ```

3. `absl.app.run(main)`으로 명령줄 플래그를 파싱할 수 있습니다

   ```python
   import jax
   jax.config.config_with_absl()
   ```

4. JAX가 absl 파싱을 대신 실행하게 하고 싶다면, 즉 `absl.app.run(main)`을 직접 호출하고 싶지 않다면 대신 다음을 사용할 수 있습니다

   ```python
   import jax
   if __name__ == '__main__':
     # jax.config.config_with_absl()을 호출하고 absl 파싱*도* 실행합니다
     jax.config.parse_flags_with_absl()
   ```

2~4번은 JAX의 *모든* 설정 옵션에 사용할 수 있습니다.

이제 `x64` 모드가 활성화되었는지 확인할 수 있습니다. 예를 들면 다음과 같습니다:

```python
import jax
import jax.numpy as jnp
from jax import random

jax.config.update("jax_enable_x64", True)
x = random.uniform(random.key(0), (1000,), dtype=jnp.float64)
x.dtype # --> dtype('float64')
```

+++ {"id": "6Cks2_gKsXaW"}

### 주의 사항
⚠️ XLA는 모든 백엔드에서 64비트 합성곱을 지원하지는 않습니다!

⚠️ TPU에서 XLA는 float32 값의 쌍으로 float64를 에뮬레이션하므로, 반올림과 오버플로 의미론이 다른 플랫폼과 다릅니다. 자세한 내용은 {ref}`tpu-float64`를 참고하세요.

+++ {"id": "WAHjmL0E2XwO"}

## 🔪 NumPy와의 기타 차이점

`jax.numpy`는 numpy API의 동작을 재현하려고 최선을 다하지만, 동작이 다른 예외적인 경우도 있습니다. 이런 경우의 상당수는 위의 절에서 자세히 다루었으며, 여기서는 API가 다르다고 알려진 다른 몇 가지를 나열합니다.

- 이항 연산에서 JAX의 타입 승격 규칙은 NumPy의 규칙과 다소 다릅니다. 자세한 내용은 [타입 승격 의미론](https://docs.jax.dev/en/latest/type_promotion.html)을 참고하세요.
- 안전하지 않은 타입 캐스팅(즉 대상 dtype이 입력 값을 표현할 수 없는 캐스팅)을 수행할 때 JAX의 동작은 백엔드에 따라 다를 수 있고, 일반적으로 NumPy의 동작과 다를 수 있습니다. NumPy에서는 `casting` 인자로 이런 상황의 결과를 제어할 수 있습니다([`np.ndarray.astype`](https://numpy.org/devdocs/reference/generated/numpy.ndarray.astype.html) 참고). JAX는 그런 설정을 제공하지 않으며, 대신 [XLA:ConvertElementType](https://www.openxla.org/xla/operation_semantics#convertelementtype)의 동작을 그대로 물려받습니다.

  다음은 NumPy와 JAX의 결과가 다른 안전하지 않은 캐스팅의 예입니다:
  ```python
  >>> np.arange(254.0, 258.0).astype('uint8')
  array([254, 255,   0,   1], dtype=uint8)

  >>> jnp.arange(254.0, 258.0).astype('uint8')
  Array([254, 255, 255, 255], dtype=uint8)

  ```
  이런 불일치는 보통 극단적인 값을 부동소수점 타입에서 정수 타입으로, 또는 그 반대로 캐스팅할 때 발생합니다.
- [비정규(subnormal)](https://en.wikipedia.org/wiki/Subnormal_number) 부동소수점 숫자를 다룰 때, JAX 연산은 일부 백엔드에서 0으로 플러시하는(flush-to-zero) 의미론을 사용합니다. 예를 들면 다음과 같습니다:
  ```python
  >>> import jax.numpy as jnp
  >>> subnormal = jnp.float32(1E-45)
  >>> subnormal  # 비정규 숫자를 표현할 수 있음
  Array(1.e-45, dtype=float32)
  >>> subnormal + 0  # 하지만 연산 안에서 0으로 플러시됨
  Array(0., dtype=float32)

  ```
  비정규 값에 대한 자세한 연산 의미론은 일반적으로 백엔드에 따라 다릅니다.

## 🔪 튜토리얼에서 다루는 날카로운 모서리
- {ref}`jax-201-control-flow`에서는 `jit`이 Python 제어 흐름과 논리 연산자의 사용에 부과하는 제약을 다루는 방법을 설명합니다.
- {ref}`jax-101-state`에서는 JAX 변환을 순수 함수에만 적용할 수 있다는 점을 고려해, JAX 프로그램에서 상태를 올바르게 다루는 방법에 대한 조언을 제공합니다.

## 끝.

여기서 다루지 않은 문제 때문에 눈물을 흘리며 이를 갈았다면 알려 주세요. 이 입문용 *조언*(advisos)을 보강하겠습니다!
