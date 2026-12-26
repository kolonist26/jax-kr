---
jupytext:
  formats: ipynb,md:myst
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

+++ {"id": "M-hPMKlwXjMr"}

# JAX에서 커스텀 jaxpr 인터프리터 작성하기

<!--* freshness: { reviewed: '2024-04-08' } *-->

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jax-ml/jax/blob/main/docs/notebooks/Writing_custom_interpreters_in_Jax.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jax-ml/jax/blob/main/docs/notebooks/Writing_custom_interpreters_in_Jax.ipynb)

+++ {"id": "r-3vMiKRYXPJ"}

JAX는 간결하면서도 가속된 코드를 작성할 수 있게 해 주는, 조합 가능한 함수 변환을 여러 가지 제공합니다(`jit`, `grad`, `vmap` 등).

여기서는 커스텀 jaxpr 인터프리터를 작성해 자신만의 함수 변환을 시스템에 추가하는 방법을 보여 줍니다. 다른 모든 변환과의 조합성은 덤으로 얻습니다.

**이 예제는 언제든 동작하지 않게 될 수 있는 JAX 내부 API를 사용합니다. [API 문서](https://docs.jax.dev/en/latest/jax.html)에 없는 것은 모두 내부용이라고 생각해야 합니다.**

```{code-cell} ipython3
:id: s27RDKvKXFL8

import jax
import jax.numpy as jnp
from jax import jit, grad, vmap
from jax import random
```

+++ {"id": "jb_8mEsJboVM"}

## JAX는 무슨 일을 할까요?

+++ {"id": "KxR2WK0Ubs0R"}

JAX는 수치 계산을 위한 NumPy와 비슷한 API를 제공하며 이를 그대로 사용해도 되지만, JAX의 진정한 힘은 조합 가능한 함수 변환에서 나옵니다. 예를 들어 함수 변환 `jit`은 함수를 받아 의미상 똑같은 함수를 반환하는데, 이 함수는 XLA가 가속기에 맞춰 지연(lazy) 컴파일합니다.

```{code-cell} ipython3
:id: HmlMcICOcSXR

x = random.normal(random.key(0), (5000, 5000))
def f(w, b, x):
  return jnp.tanh(jnp.dot(x, w) + b)
fast_f = jit(f)
```

+++ {"id": "gA8V51wZdsjh"}

`fast_f`를 호출하면 무슨 일이 일어날까요? JAX는 함수를 트레이싱(tracing)해 XLA 계산 그래프를 구성합니다. 그런 다음 이 그래프를 JIT 컴파일하고 실행합니다. 다른 변환도 먼저 함수를 트레이싱하고 그 결과로 나온 트레이스를 어떤 방식으로든 처리한다는 점에서 비슷하게 동작합니다. JAX의 트레이싱 장치에 대해 더 알아보려면 README의 ["How it works"](https://github.com/jax-ml/jax#how-it-works) 절을 참고하세요.

+++ {"id": "2Th1vYLVaFBz"}

## jaxpr 트레이서

JAX에서 특히 중요한 트레이서(tracer)는 연산을 jaxpr(JAX 표현식)에 기록하는 jaxpr 트레이서입니다. jaxpr은 작은 함수형 프로그래밍 언어처럼 평가할 수 있는 데이터 구조이므로, 함수 변환에 유용한 중간 표현입니다.

+++ {"id": "pH7s63lpaHJO"}

jaxpr을 처음 살펴보기 위해 `make_jaxpr` 변환을 보겠습니다. `make_jaxpr`은 본질적으로 "보기 좋게 출력하는" 변환입니다. 함수를 받아, 예시 인자가 주어지면 그 계산의 jaxpr 표현을 만들어 내는 함수로 변환합니다. `make_jaxpr`은 디버깅과 내부 조사에 유용합니다. 이를 사용해 몇 가지 예시 jaxpr이 어떤 구조로 되어 있는지 살펴보겠습니다.

```{code-cell} ipython3
:id: RSxEiWi-EeYW

def examine_jaxpr(closed_jaxpr):
  jaxpr = closed_jaxpr.jaxpr
  print("invars:", jaxpr.invars)
  print("outvars:", jaxpr.outvars)
  print("constvars:", jaxpr.constvars)
  for eqn in jaxpr.eqns:
    print("equation:", eqn.invars, eqn.primitive, eqn.outvars, eqn.params)
  print()
  print("jaxpr:", jaxpr)

def foo(x):
  return x + 1
print("foo")
print("=====")
examine_jaxpr(jax.make_jaxpr(foo)(5))

print()

def bar(w, b, x):
  return jnp.dot(w, x) + b + jnp.ones(5), x
print("bar")
print("=====")
examine_jaxpr(jax.make_jaxpr(bar)(jnp.ones((5, 10)), jnp.ones(5), jnp.ones(10)))
```

+++ {"id": "k-HxK9iagnH6"}

* `jaxpr.invars` - jaxpr의 `invars`는 jaxpr의 입력 변수 목록으로, Python 함수의 인자에 해당합니다.
* `jaxpr.outvars` - jaxpr의 `outvars`는 jaxpr이 반환하는 변수들입니다. 모든 jaxpr에는 여러 개의 출력이 있습니다.
* `jaxpr.constvars` - `constvars`는 마찬가지로 jaxpr의 입력이지만 트레이스에서 나온 상수에 대응하는 변수들의 목록입니다(나중에 더 자세히 다룹니다).
* `jaxpr.eqns` - 방정식(equation)의 목록으로, 각 방정식은 본질적으로 let 바인딩입니다. 각 방정식은 입력 변수 목록과 출력 변수 목록, 그리고 입력을 평가해 출력을 만드는 데 쓰이는 *프리미티브(primitive)* 하나로 이루어집니다. 또한 각 방정식에는 매개변수 딕셔너리인 `params`가 있습니다.

종합하면, jaxpr은 입력을 주고 평가하면 출력을 만들어 내는 단순한 프로그램을 담고 있습니다. 정확히 어떻게 평가하는지는 나중에 살펴보겠습니다. 지금 중요한 점은 jaxpr이 우리가 원하는 어떤 방식으로든 조작하고 평가할 수 있는 데이터 구조라는 것입니다.

+++ {"id": "NwY7TurYn6sr"}

### jaxpr은 왜 유용할까요?

+++ {"id": "UEy6RorCgdYt"}

jaxpr은 변환하기 쉬운 단순한 프로그램 표현입니다. 그리고 JAX에서는 Python 함수에서 jaxpr을 스테이징해 꺼낼 수 있으므로, Python으로 작성한 수치 프로그램을 변환할 방법이 생깁니다.

+++ {"id": "qizTKpbno_ua"}

## 첫 번째 인터프리터: `invert`

+++ {"id": "OIto-KX4pD7j"}

간단한 함수 "역변환기"를 구현해 보겠습니다. 이 역변환기는 원래 함수의 출력을 받아 그 출력을 만들어 낸 입력을 반환합니다. 지금은 역함수가 있는 다른 단항 함수들로 이루어진 단순한 단항 함수에 집중하겠습니다.

목표:
```python
def f(x):
  return jnp.exp(jnp.tanh(x))
f_inv = inverse(f)
assert jnp.allclose(f_inv(f(1.0)), 1.0)
```

구현 방법은 이렇습니다. (1) `f`를 jaxpr로 트레이싱한 다음, (2) 그 jaxpr을 *거꾸로* 해석합니다. jaxpr을 거꾸로 해석하면서 방정식마다 프리미티브의 역함수를 표에서 찾아 적용합니다.

### 1. 함수 트레이싱하기

`make_jaxpr`을 사용해 함수를 jaxpr로 트레이싱해 보겠습니다.

```{code-cell} ipython3
:id: BHkg_3P1pXJj

# 트레이싱과 해석에 유용한 JAX 함수를 임포트합니다.
from functools import wraps

from jax import lax
from jax.extend import core
from jax._src.util import safe_map
```

+++ {"id": "CpTml2PTrzZ4"}

`jax.make_jaxpr`은 *닫힌(closed)* jaxpr을 반환합니다. 닫힌 jaxpr이란 트레이스에서 나온 상수(`literals`)와 함께 묶인 jaxpr입니다.

```{code-cell} ipython3
:id: Tc1REN5aq_fH

def f(x):
  return jnp.exp(jnp.tanh(x))

closed_jaxpr = jax.make_jaxpr(f)(jnp.ones(5))
print(closed_jaxpr.jaxpr)
print(closed_jaxpr.literals)
```

+++ {"id": "WmZ3BcmZsbfR"}

### 2. jaxpr 평가하기


커스텀 jaxpr 인터프리터를 작성하기 전에, 먼저 "기본" 인터프리터인 `eval_jaxpr`을 구현해 보겠습니다. 이 인터프리터는 jaxpr을 있는 그대로 평가해, 변환하지 않은 원래 Python 함수와 같은 값을 계산합니다.

이를 위해 먼저 각 변수의 값을 저장할 환경을 만들고, jaxpr의 방정식을 평가할 때마다 이 환경을 업데이트합니다.

```{code-cell} ipython3
:id: ACMxjIHStHwD

def eval_jaxpr(jaxpr, consts, *args):
  # 변수 -> 값 매핑
  env = {}

  def read(var):
    # 리터럴은 jaxpr에 박혀 있는 값입니다
    if type(var) is core.Literal:
      return var.val
    return env[var]

  def write(var, val):
    env[var] = val

  # 인자와 상수를 환경에 바인딩합니다
  safe_map(write, jaxpr.invars, args)
  safe_map(write, jaxpr.constvars, consts)

  # 방정식을 순회하며 `bind`로 프리미티브를 평가합니다
  for eqn in jaxpr.eqns:
    # 방정식의 입력을 환경에서 읽습니다
    invals = safe_map(read, eqn.invars)
    # 프리미티브는 `bind`로 호출합니다
    outvals = eqn.primitive.bind(*invals, **eqn.params)
    # 프리미티브의 출력은 여러 개일 수도, 아닐 수도 있습니다
    if not eqn.primitive.multiple_results:
      outvals = [outvals]
    # 프리미티브의 결과를 환경에 씁니다
    safe_map(write, eqn.outvars, outvals)
  # jaxpr의 최종 결과를 환경에서 읽습니다
  return safe_map(read, jaxpr.outvars)
```

```{code-cell} ipython3
:id: mGHPc3NruCFV

closed_jaxpr = jax.make_jaxpr(f)(jnp.ones(5))
eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.literals, jnp.ones(5))
```

+++ {"id": "XhZhzbVBvAiT"}

원래 함수가 평탄한 리스트를 반환하지 않더라도 `eval_jaxpr`은 항상 평탄한 리스트를 반환한다는 점에 주목하세요.

또한 이 인터프리터는 (`jit`과 `pmap` 같은) 고차 프리미티브를 처리하지 않으며, 이 가이드에서도 다루지 않습니다. 이 인터프리터가 다루지 않는 예외적인 경우는 `core.eval_jaxpr`([링크](https://github.com/jax-ml/jax/blob/main/jax/core.py))에서 확인할 수 있습니다.

+++ {"id": "0vb2ZoGrCMM4"}

### 커스텀 `inverse` jaxpr 인터프리터

`inverse` 인터프리터는 `eval_jaxpr`과 크게 다르지 않습니다. 먼저 프리미티브를 그 역함수에 매핑하는 레지스트리를 준비합니다. 그런 다음 이 레지스트리에서 프리미티브를 찾는 커스텀 인터프리터를 작성합니다.

알고 보면 이 인터프리터는 역방향 모드 자동 미분에 쓰이는 "전치(transpose)" 인터프리터([여기](https://github.com/jax-ml/jax/blob/main/jax/interpreters/ad.py#L164-L234)에서 볼 수 있습니다)와도 비슷합니다.

```{code-cell} ipython3
:id: gSMIT2z1vUpO

inverse_registry = {}
```

+++ {"id": "JgrpMgDyCrC7"}

이제 프리미티브 몇 개의 역함수를 등록하겠습니다. 관례상 JAX의 프리미티브 이름은 `_p`로 끝나며, 널리 쓰이는 프리미티브의 상당수는 `lax`에 있습니다.

```{code-cell} ipython3
:id: fUerorGkCqhw

inverse_registry[lax.exp_p] = jnp.log
inverse_registry[lax.tanh_p] = jnp.arctanh
```

+++ {"id": "mDtH_lYDC5WK"}

`inverse`는 먼저 함수를 트레이싱한 다음 jaxpr을 커스텀 방식으로 해석합니다. 간단한 뼈대를 만들어 보겠습니다.

```{code-cell} ipython3
:id: jGNfV6JJC1B3

def inverse(fun):
  @wraps(fun)
  def wrapped(*args, **kwargs):
    # 단항 함수라고 가정하므로 인자를 평탄화하고
    # 되돌리는 일은 신경 쓰지 않습니다.
    closed_jaxpr = jax.make_jaxpr(fun)(*args, **kwargs)
    out = inverse_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.literals, *args)
    return out[0]
  return wrapped
```

+++ {"id": "g6v6wV7SDM7g"}

이제 `inverse_jaxpr`만 정의하면 됩니다. 이 함수는 jaxpr을 거꾸로 훑으면서 가능한 경우 프리미티브의 역함수를 적용합니다.

```{code-cell} ipython3
:id: uUAd-L-BDKT5

def inverse_jaxpr(jaxpr, consts, *args):
  env = {}

  def read(var):
    if type(var) is core.Literal:
      return var.val
    return env[var]

  def write(var, val):
    env[var] = val
  # 이제 인자는 jaxpr의 outvars에 대응합니다
  safe_map(write, jaxpr.outvars, args)
  safe_map(write, jaxpr.constvars, consts)

  # 거꾸로 순회합니다
  for eqn in jaxpr.eqns[::-1]:
    #  이제 outvars가 invars가 됩니다
    invals = safe_map(read, eqn.outvars)
    if eqn.primitive not in inverse_registry:
      raise NotImplementedError(
          f"{eqn.primitive} does not have registered inverse.")
    # 단항 함수라고 가정합니다
    outval = inverse_registry[eqn.primitive](*invals)
    safe_map(write, eqn.invars, [outval])
  return safe_map(read, jaxpr.invars)
```

+++ {"id": "M8i3wGbVERhA"}

이게 전부입니다!

```{code-cell} ipython3
:id: cjEKWso-D5Bu

def f(x):
  return jnp.exp(jnp.tanh(x))

f_inv = inverse(f)
assert jnp.allclose(f_inv(f(1.0)), 1.0)
```

+++ {"id": "Ny7Oo4WLHdXt"}

중요한 점은 jaxpr 인터프리터 자체도 트레이싱할 수 있다는 것입니다.

```{code-cell} ipython3
:id: j6ov_rveHmTb

jax.make_jaxpr(inverse(f))(f(1.))
```

+++ {"id": "yfWVBsKwH0j6"}

시스템에 새 변환을 추가하는 데 필요한 것은 이게 전부이고, 다른 모든 변환과의 조합은 덤으로 얻습니다! 예를 들어 `inverse`에 `jit`, `vmap`, `grad`를 함께 사용할 수 있습니다!

```{code-cell} ipython3
:id: 3tjNk21CH4yZ

jit(vmap(grad(inverse(f))))((jnp.arange(5) + 1.) / 5.)
```

+++ {"id": "APtG-u_6E4tK"}

## 독자를 위한 연습 문제

* 입력의 일부만 알려진, 인자가 여러 개인 프리미티브를 처리해 보세요. 예: `lax.add_p`, `lax.mul_p`.
* `xla_call`과 `xla_pmap` 프리미티브를 처리해 보세요. 이들은 지금 작성된 `eval_jaxpr`과 `inverse_jaxpr` 모두에서 동작하지 않습니다.
