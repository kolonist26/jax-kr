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

+++ {"id": "e2h9qOh2KgZy"}

# JAX의 타입 승격 의미론 설계

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jax-ml/jax/blob/main/docs/jep/9407-type-promotion.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jax-ml/jax/blob/main/docs/jep/9407-type-promotion.ipynb)

*Jake VanderPlas, 2021년 12월*

수치 계산 라이브러리를 설계할 때 마주치는 어려움 중 하나는 타입이 서로 다른 값 사이의 연산을 어떻게 처리할지 정하는 일입니다. 이 문서에서는 [JAX 타입 승격 의미론](https://docs.jax.dev/en/latest/type_promotion.html)에 요약된, JAX가 사용하는 승격 의미론에 담긴 사고 과정을 설명합니다.

+++ {"id": "Rod6OOyUVbQ8"}

## JAX 타입 승격의 목표

JAX의 수치 계산 API는 NumPy의 API를 본떠 만들었으며, GPU와 TPU 같은 가속기를 대상으로 실행하는 기능을 비롯해 몇 가지를 개선했습니다. 이 때문에 NumPy의 타입 승격 체계를 그대로 채택하면 JAX 사용자에게 불리합니다. NumPy의 타입 승격 규칙은 64비트 출력을 강하게 선호하는데, 이는 가속기에서 계산할 때 문제가 됩니다. GPU나 TPU 같은 장치는 64비트 부동소수점 타입을 사용할 때 상당한 성능 손실을 겪는 경우가 많고, 네이티브 64비트 부동소수점 타입을 아예 지원하지 않는 경우도 있습니다.

이렇게 문제가 되는 타입 승격 의미론의 간단한 예는 32비트 정수와 부동소수점 사이의 이항 연산에서 볼 수 있습니다:

```{code-cell}
:id: PTu3TMUxX8Xq

import numpy as np
np.dtype(np.int32(1) + np.float32(1))
```

+++ {"id": "0RkJcO-OY_pN"}

64비트 값을 만들어 내는 NumPy의 경향은 NumPy API를 가속기 계산에 사용할 때 [오래전부터 있던 문제](https://github.com/numpy/numpy/issues/6860)이며, 아직 좋은 해결책이 없습니다. 그래서 JAX는 가속기를 염두에 두고 NumPy 방식의 타입 승격을 다시 생각해 보고자 했습니다.

+++ {"id": "rh_dYVHALFQO"}

## 한 걸음 물러서서: 표와 격자

자세한 내용으로 들어가기 전에, 잠시 한 걸음 물러서서 타입 승격 문제를 *어떻게* 생각할지 생각해 보겠습니다. Python에 내장된 수치 타입, 즉 `int`, `float`, `complex` 사이의 산술 연산을 살펴봅시다. 코드 몇 줄이면 이런 타입의 값을 더할 때 Python이 사용하는 타입 승격 표를 만들 수 있습니다:

```{code-cell}
:id: J-bym22gLpfe

import pandas as pd
types = [int, float, complex]
name = lambda t: t.__name__
pd.DataFrame([[name(type(t1(1) + t2(1))) for t1 in types] for t2 in types],
             index=[name(t) for t in types], columns=[name(t) for t in types])
```

+++ {"id": "Z9-VjJKHQ45U"}

이 표는 Python의 수치 타입 승격 동작을 모두 나열합니다. 그런데 이를 보완하면서도 훨씬 간결한 표현이 있습니다. 바로 [격자(lattice)](https://en.wikipedia.org/wiki/Lattice_(order)) 표현으로, 두 노드의 [상한(supremum)](https://en.wikipedia.org/wiki/Infimum_and_supremum)이 두 타입이 승격되는 타입입니다. Python의 승격 표를 격자로 표현하면 훨씬 단순해집니다:

```{code-cell}
:cellView: form
:id: SY8leGvMRnV5
:tags: [hide-input]

#@title
import networkx as nx
import matplotlib.pyplot as plt
lattice = {'int': ['float'], 'float': ['complex']}
graph = nx.from_dict_of_lists(lattice, create_using=nx.DiGraph)
pos = {'int': [0, 0], 'float': [1, 0], 'complex': [2, 0]}
fig, ax = plt.subplots(figsize=(8, 2))
nx.draw(graph, with_labels=True, node_size=4000, node_color='lightgray', pos=pos, ax=ax, arrowsize=20)
```

+++ {"id": "80qo0-xqSbYH"}

이 격자는 위 승격 표에 담긴 정보를 간결하게 인코딩한 것입니다. 두 입력의 타입 승격 결과를 찾으려면 그래프를 따라가 두 노드의 첫 번째 공통 자식(노드 자신도 포함)을 찾으면 됩니다. 수학적으로 이 공통 자식은 격자에서 두 원소의 *상한(supremum)*, *최소 상계(least upper bound)*, *결합(join)* 등으로 불립니다. 여기서는 이 연산을 **결합**이라고 부르겠습니다.

개념적으로 화살표는 출발지와 도착지 사이에 *암묵적 타입 승격이 허용됨*을 뜻합니다. 예를 들어 정수에서 부동소수점으로의 암묵적 승격은 허용되지만, 부동소수점에서 정수로의 암묵적 승격은 허용되지 않습니다.

일반적으로 모든 방향성 비순환 그래프(DAG)가 격자의 성질을 만족하지는 않는다는 점을 기억하세요. 격자이려면 모든 노드 쌍에 대해 유일한 최소 상계가 존재해야 합니다. 따라서 예를 들어 다음 두 DAG는 격자가 아닙니다:

```{code-cell}
:cellView: form
:id: qfKmOZG3xRzl
:tags: [hide-input]

#@title
import networkx as nx
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(10, 2))

lattice = {'A': ['B', 'C']}
graph = nx.from_dict_of_lists(lattice, create_using=nx.DiGraph)
pos = {'A': [0, 0], 'B': [1, 0.5], 'C': [1, -0.5]}
nx.draw(graph, with_labels=True, node_size=2000, node_color='lightgray', pos=pos, ax=ax[0], arrowsize=20)
ax[0].set(xlim=[-0.5, 1.5], ylim=[-1, 1])

lattice = {'A': ['C', 'D'], 'B': ['C', 'D']}
graph = nx.from_dict_of_lists(lattice, create_using=nx.DiGraph)
pos = {'A': [0, 0.5], 'B': [0, -0.5], 'C': [1, 0.5], 'D': [1, -0.5]}
nx.draw(graph, with_labels=True, node_size=2000, node_color='lightgray', pos=pos, ax=ax[1], arrowsize=20)
ax[1].set(xlim=[-0.5, 1.5], ylim=[-1, 1]);
```

+++ {"id": "aDBWlvmezJju"}

왼쪽 DAG는 노드 `B`와 `C`의 상계가 존재하지 않으므로 격자가 아닙니다. 오른쪽 DAG는 두 가지 점에서 조건을 충족하지 못합니다. 첫째, 노드 `C`와 `D`의 상계가 존재하지 않습니다. 둘째, 노드 `A`와 `B`의 최소 상계를 *유일하게* 정할 수 없습니다. `C`와 `D`가 모두 후보이지만 둘 사이에는 순서를 매길 수 없기 때문입니다.

+++ {"id": "o50FMh8_VGHx"}

### 타입 승격 격자의 성질

타입 승격을 격자로 지정하면 여러 유용한 성질이 보장됩니다. 격자에서의 결합을 $\vee$ 연산자로 나타내면 다음과 같습니다:

**존재성:** 격자의 정의에 따라 모든 원소 쌍에 대해 유일한 격자 결합이 존재해야 합니다: $\forall (a, b): \exists !(a \vee b)$

**교환 법칙:** 격자 결합은 교환 법칙을 만족합니다: $\forall (a, b): a\vee b = b \vee a$.

**결합 법칙:** 격자 결합은 결합 법칙을 만족합니다: $\forall (a, b, c): a \vee (b \vee c) = (a \vee b) \vee c$.

반면 이런 성질은 표현할 수 있는 타입 승격 체계에 제약을 줍니다. 특히 **모든 타입 승격 표를 격자로 표현할 수 있는 것은 아닙니다**. 대표적인 예가 NumPy의 전체 타입 승격 표이며, 이는 반례로 간단히 보일 수 있습니다. 다음은 NumPy에서 승격 동작이 결합 법칙을 만족하지 않는 세 가지 스칼라 타입입니다:

```{code-cell}
:id: AbApKMiPXls8

import numpy as np
a, b, c = np.int8(1), np.uint8(1), np.float16(1)
print(np.dtype((a + b) + c))
print(np.dtype(a + (b + c)))
```

+++ {"id": "_VGHxo50FMh8"}

이런 결과는 사용자에게 뜻밖일 수 있습니다. 우리는 보통 수식 표현이 수학 개념에 대응하리라 기대합니다. 예를 들어 `a + b + c`는 `c + b + a`와 동등해야 하고, `x * (y + z)`는 `x * y + x * z`와 동등해야 합니다. 타입 승격이 결합 법칙이나 교환 법칙을 만족하지 않으면 이런 성질은 더 이상 성립하지 않습니다.

게다가 격자 기반 타입 승격 체계는 표 기반 체계보다 개념을 잡고 이해하기가 더 쉽습니다. 예를 들어 JAX는 18개의 서로 다른 타입을 인식합니다. 18개의 노드와 그 사이의 드문드문하고 타당한 이유가 있는 연결로 이루어진 승격 격자는, 항목이 324개인 표보다 머릿속에 담아 두기가 훨씬 쉽습니다.

이런 이유로 JAX에는 격자 기반 타입 승격 체계를 사용하기로 했습니다.

+++ {"id": "cdkJV3qqUrO_"}

## 범주 내 타입 승격

수치 계산 라이브러리는 보통 `int`, `float`, `complex`만 제공하는 데 그치지 않습니다. 각 범주 안에는 수치 표현에 사용되는 비트 수로 나타내는 다양한 정밀도가 있습니다. 여기서 살펴볼 범주는 다음과 같습니다:

- *부호 없는 정수*: `uint8`, `uint16`, `uint32`, `uint64`가 포함됩니다(줄여서 `u8`, `u16`, `u32`, `u64`로 표기합니다).
- *부호 있는 정수*: `int8`, `int16`, `int32`, `int64`가 포함됩니다(줄여서 `i8`, `i16`, `i32`, `i64`로 표기합니다).
- *부동소수점*: `float16`, `float32`, `float64`가 포함됩니다(줄여서 `f16`, `f32`, `f64`로 표기합니다).
- *복소수 부동소수점*: `complex64`, `complex128`이 포함됩니다(줄여서 `c64`, `c128`로 표기합니다).

이 네 범주 각각의 **내부에서** NumPy의 타입 승격 의미론은 비교적 간단합니다. 순서가 있는 타입 계층이 그대로 범주 내 타입 승격 규칙을 나타내는 네 개의 개별 격자로 옮겨집니다:

```{code-cell}
:cellView: form
:id: hi6YuTfyW03b
:tags: [hide-input]

#@title
import networkx as nx
import matplotlib.pyplot as plt
lattice = {
  'u8': ['u16'], 'u16': ['u32'], 'u32': ['u64'],
  'i8': ['i16'], 'i16': ['i32'], 'i32': ['i64'],
  'f16': ['f32'], 'f32': ['f64'],
  'c64': ['c128']
}
graph = nx.from_dict_of_lists(lattice, create_using=nx.DiGraph)
pos = {
  'u8': [0, 0], 'u16': [1, 0], 'u32': [2, 0], 'u64': [3, 0],
  'i8': [0, 1], 'i16': [1, 1], 'i32': [2, 1], 'i64': [3, 1],
  'f16': [1, 2], 'f32': [2, 2], 'f64': [3, 2],
  'c64': [2, 3], 'c128': [3, 3],
}
fig, ax = plt.subplots(figsize=(6, 4))
nx.draw(graph, with_labels=True, node_size=1500, node_color='lightgray', pos=pos, ax=ax)
```

+++ {"id": "3m8_BFDqdxvQ"}

JAX가 피하고자 하는 64비트로의 승격이라는 측면에서 보면, 각 타입 범주 안에서 이루어지는 이런 같은 종류 간의 승격 의미론은 문제가 되지 않습니다. 64비트 출력이 나오려면 64비트 입력이 있어야만 하기 때문입니다.

+++ {"id": "pspgwrv2gNJw"}

## Python 스칼라의 등장

이제 Python 스칼라가 여기에 어떻게 들어맞는지 생각해 봅시다.

NumPy의 승격 동작은 입력이 배열인지 스칼라인지에 따라 다릅니다. 예를 들어 두 스칼라를 연산할 때는 일반적인 승격 규칙이 적용됩니다:

```{code-cell}
:id: -5boZVhbhG-k

x = np.int8(0)  # int8 스칼라
y = 1  # Python int = int64 스칼라
(x + y).dtype
```

+++ {"id": "9TXL8PYfPptN"}

여기서 Python 값 `1`은 `int64`로 취급되며, 간단한 범주 내 규칙에 따라 결과는 `int64`가 됩니다.

그러나 Python 스칼라와 NumPy 배열 사이의 연산에서는 스칼라가 배열의 dtype을 따릅니다. 예를 들면 다음과 같습니다:

```{code-cell}
:id: U2P8nbEskxC_

x = np.zeros(1, dtype='int8')  # int8 배열
y = 1  # Python int = int64 스칼라
(x + y).dtype
```

+++ {"id": "sRiTUEOWP_7O"}

여기서는 `int64` 스칼라의 비트 폭이 무시되고 배열의 비트 폭을 따릅니다.

여기에는 또 다른 세부 사항이 있습니다. NumPy 타입 승격에 스칼라가 관여하면 출력 dtype이 값에 따라 달라집니다. Python 스칼라가 주어진 dtype에 비해 너무 크면 호환되는 타입으로 승격됩니다:

```{code-cell}
:id: JNpNwSwjihCb

x = np.zeros(1, dtype='int8')  # int8 배열
y = 1000  # int64 스칼라
(x + y).dtype
```

+++ {"id": "LajRXAuvRLbW"}

JAX에서 **값에 의존하는 승격은 애초에 고려 대상이 될 수 없습니다**. JIT 컴파일을 비롯한 변환은 본질적으로 데이터의 값을 참조하지 않고 추상적인 표현에 대해 동작하기 때문입니다.

+++ {"id": "Ep3RJciFk_aX"}

값에 의존하는 효과를 무시하면, NumPy 타입 승격에서 부호 있는 정수 갈래는 다음 격자로 나타낼 수 있습니다. 여기서 `*`는 스칼라 dtype을 표시합니다:

```{code-cell}
:cellView: form
:id: wf0FonWhlWwU
:tags: [hide-input]

#@title
import networkx as nx
import matplotlib.pyplot as plt
lattice = {
  'i8*': ['i16*'], 'i16*': ['i32*'], 'i32*': ['i64*'], 'i64*': ['i8'],
  'i8': ['i16'], 'i16': ['i32'], 'i32': ['i64']
}
graph = nx.from_dict_of_lists(lattice, create_using=nx.DiGraph)
pos = {
  'i8*': [0, 1], 'i16*': [2, 1], 'i32*': [4, 1], 'i64*': [6, 1],
  'i8': [9, 1], 'i16': [11, 1], 'i32': [13, 1], 'i64': [15, 1],
}
fig, ax = plt.subplots(figsize=(12, 4))
nx.draw(graph, with_labels=True, node_size=1500, node_color='lightgray', pos=pos, ax=ax)
ax.text(3, 1.6, "Scalar Types", ha='center', fontsize=14)
ax.text(12, 1.6, "Array Types", ha='center', fontsize=14)
ax.set_ylim(-1, 3);
```

+++ {"id": "SyVphPnfSwbt"}

`uint`, `float`, `complex` 격자 안에서도 비슷한 패턴이 성립합니다.

단순하게 나타내기 위해 스칼라 타입의 각 범주를 노드 하나로 합치고 각각 `u*`, `i*`, `f*`, `c*`로 표기하겠습니다. 이제 범주 내 격자들을 다음과 같이 나타낼 수 있습니다:

```{code-cell}
:cellView: form
:id: y6eib8KQT1ge
:tags: [hide-input]

#@title
import networkx as nx
import matplotlib.pyplot as plt
lattice = {
  'u*': ['u8'], 'u8': ['u16'], 'u16': ['u32'], 'u32': ['u64'],
  'i*': ['i8'], 'i8': ['i16'], 'i16': ['i32'], 'i32': ['i64'],
  'f*': ['f16'], 'f16': ['f32'], 'f32': ['f64'],
  'c*': ['c64'], 'c64': ['c128']
}
graph = nx.from_dict_of_lists(lattice, create_using=nx.DiGraph)
pos = {
  'u*': [0, 0], 'u8': [3, 0], 'u16': [5, 0], 'u32': [7, 0], 'u64': [9, 0],
  'i*': [0, 1], 'i8': [3, 1], 'i16': [5, 1], 'i32': [7, 1], 'i64': [9, 1],
  'f*': [0, 2], 'f16': [5, 2], 'f32': [7, 2], 'f64': [9, 2],
  'c*': [0, 3], 'c64': [7, 3], 'c128': [9, 3],
}
fig, ax = plt.subplots(figsize=(6, 4))
nx.draw(graph, with_labels=True, node_size=1500, node_color='lightgray', pos=pos, ax=ax)
```

+++ {"id": "yft3cGgtUyYx"}

어떤 의미에서 스칼라를 왼쪽에 두는 것은 이상한 선택입니다. 스칼라 타입에는 어떤 폭의 값이든 들어갈 수 있지만, 주어진 타입의 배열과 상호작용할 때 승격 결과는 배열 타입을 따르기 때문입니다. 이 방식의 장점은 배열 `x`에 대해 `x + 2` 같은 연산을 수행할 때, 폭에 상관없이 `x`의 타입이 결과로 이어진다는 것입니다:

```{code-cell}
:id: _MzOX_HCVfOT

for dtype in [np.int8, np.int16, np.int32, np.int64]:
  x = np.arange(10, dtype=dtype)
  assert (x + 2).dtype == dtype
```

+++ {"id": "wmbZEheuVuDH"}

이 동작이 스칼라 값에 `*` 표기를 쓰는 이유입니다. `*`는 원하는 값은 무엇이든 될 수 있는 와일드카드를 연상시킵니다.

이런 의미론의 장점은 스칼라를 적절한 타입으로 명시적으로 캐스팅하지 않고도 일련의 연산을 깔끔한 Python 코드로 쉽게 표현할 수 있다는 것입니다. 다음과 같이 쓰는 대신:
```python
3 * (x + 1) ** 2
```
이렇게 써야 한다고 상상해 보세요:
```python
np.int32(3) * (x + np.int32(1)) ** np.int32(2)
```
명시적이기는 하지만, 수치 코드를 읽고 쓰는 일이 번거로워질 것입니다. 위에서 설명한 스칼라 승격 의미론이 있으면, `int32` 타입의 배열 `x`가 주어졌을 때 두 번째 코드의 타입이 첫 번째 코드에 암묵적으로 들어 있습니다.

+++ {"id": "HX7yeIf6jbjz"}

## 격자 결합하기

이 논의는 Python 내부의 타입 승격을 나타내는 격자 `int -> float -> complex`를 소개하면서 시작했습니다. 이를 `i* -> f* -> c*`로 고쳐 쓰고, `i*`가 `u*`를 포괄하도록 하겠습니다(어차피 Python에는 부호 없는 정수 스칼라 타입이 없습니다).

이를 모두 합치면 Python 스칼라와 NumPy 배열 사이의 타입 승격을 나타내는 다음과 같은 부분 격자를 얻습니다:

```{code-cell}
:cellView: form
:id: koA5VFHp7tjo
:tags: [hide-input]

#@title
import networkx as nx
import matplotlib.pyplot as plt
lattice = {
  'i*': ['f*', 'u8', 'i8'], 'f*': ['c*', 'f16'], 'c*': ['c64'],
  'u8': ['u16'], 'u16': ['u32'], 'u32': ['u64'],
  'i8': ['i16'], 'i16': ['i32'], 'i32': ['i64'],
  'f16': ['f32'], 'f32': ['f64'],
  'c64': ['c128']
}
graph = nx.from_dict_of_lists(lattice, create_using=nx.DiGraph)
pos = {
  'i*': [-1.25, 0.5], 'f*': [-0.5, 2], 'c*': [0, 3],
  'u8': [0.5, 0], 'u16': [1.5, 0], 'u32': [2.5, 0], 'u64': [3.5, 0],
  'i8': [0, 1], 'i16': [1, 1], 'i32': [2, 1], 'i64': [3, 1],
  'f16': [0.5, 2], 'f32': [1.5, 2], 'f64': [2.5, 2],
  'c64': [2, 3], 'c128': [3, 3],
}
fig, ax = plt.subplots(figsize=(6, 5))
nx.draw(graph, with_labels=True, node_size=1500, node_color='lightgray', pos=pos, ax=ax)
```

+++ {"id": "WVjEMlmm9RS5"}

이것이 (아직은) 진정한 격자가 아니라는 점에 주목하세요. 결합이 존재하지 않는 노드 쌍이 많습니다. 하지만 이를 일부 노드 쌍의 승격 동작이 정의되지 않은 *부분* 격자로 생각할 수 있으며, 이 부분 격자에서 정의된 부분은 (앞에서 언급한 값에 의존하는 의미론을 제외하면) NumPy의 배열 승격 동작을 정확하게 나타냅니다.

이렇게 하면 이 그래프에 연결을 추가해 정의되지 않은 승격 규칙을 채워 나가는 방식으로 생각할 수 있는 좋은 틀이 마련됩니다. 그렇다면 어떤 연결을 추가해야 할까요? 대체로 추가하는 연결은 다음과 같은 성질을 만족하는 편이 좋습니다:

1. 승격은 교환 법칙과 결합 법칙을 만족해야 합니다. 다시 말해 그래프는 계속 (부분) 격자여야 합니다.

2. 승격으로 데이터의 구성 요소 전체가 버려져서는 절대 안 됩니다. 예를 들어 `complex`를 `float`으로 승격하면 허수부가 사라지므로 절대 그렇게 해서는 안 됩니다.

3. 승격이 처리되지 않는 오버플로로 이어져서는 절대 안 됩니다. 예를 들어 `uint32`의 최댓값은 `int32`의 최댓값보다 두 배 크므로, `uint32`를 `int32`로 암묵적으로 승격해서는 안 됩니다.

4. 가능한 한 승격에서 정밀도 손실을 피해야 합니다. 예를 들어 `int64` 값의 가수(mantissa)는 64비트일 수 있으므로, `int64`를 `float64`로 승격하면 정밀도가 손실될 수 있습니다. 하지만 float64로 표현할 수 있는 최댓값은 int64로 표현할 수 있는 최댓값보다 크므로, 이 경우에도 기준 #3은 만족합니다.

5. 가능한 한 이항 승격에서 입력보다 폭이 넓은 타입이 나오지 않아야 합니다. 이는 JAX의 암묵적 승격이 가속기 기반 워크플로에 적합하도록 유지하기 위한 것입니다. 이런 워크플로에서는 타입을 32비트(경우에 따라 16비트) 값으로 제한하려는 사용자가 많습니다.

격자에 새로운 연결을 추가할 때마다 사용자는 어느 정도 편리해지지만(명시적 캐스팅 없이 상호작용할 수 있는 타입 조합이 새로 생깁니다), 위 기준 중 하나라도 어긴다면 그 편리함의 대가가 너무 클 수 있습니다. 완전한 승격 격자를 개발하려면 이 편리함과 비용 사이에서 균형을 잡아야 합니다.

+++ {"id": "GSqwTTS8nYdn"}

## 혼합 승격: 부동소수점과 복소수

아마도 가장 쉬운 경우인 부동소수점 값과 복소수 값 사이의 승격부터 시작하겠습니다.

복소수는 부동소수점 수의 쌍으로 이루어지므로 둘 사이에는 자연스러운 승격 경로가 있습니다. 실수부의 폭을 유지하면서 부동소수점을 복소수로 캐스팅하는 것입니다. 부분 격자로 나타내면 다음과 같습니다:

```{code-cell}
:cellView: form
:id: 5DJ59qZSoY6J
:tags: [hide-input]

#@title
import networkx as nx
import matplotlib.pyplot as plt
lattice = {
  'i*': ['f*', 'u8', 'i8'], 'f*': ['c*', 'f16'], 'c*': ['c64'],
  'u8': ['u16'], 'u16': ['u32'], 'u32': ['u64'],
  'i8': ['i16'], 'i16': ['i32'], 'i32': ['i64'],
  'f16': ['f32'], 'f32': ['f64', 'c64'], 'f64': ['c128'],
  'c64': ['c128']
}
graph = nx.from_dict_of_lists(lattice, create_using=nx.DiGraph)
pos = {
  'i*': [-1.25, 0.5], 'f*': [-0.5, 2], 'c*': [0, 3],
  'u8': [0.5, 0], 'u16': [1.5, 0], 'u32': [2.5, 0], 'u64': [3.5, 0],
  'i8': [0, 1], 'i16': [1, 1], 'i32': [2, 1], 'i64': [3, 1],
  'f16': [0.5, 2], 'f32': [1.5, 2], 'f64': [2.5, 2],
  'c64': [2, 3], 'c128': [3, 3],
}
fig, ax = plt.subplots(figsize=(6, 5))
nx.draw(graph, with_labels=True, node_size=1500, node_color='lightgray', pos=pos, ax=ax)
```

+++ {"id": "nfIoOEXizLPQ"}

이는 NumPy가 부동소수점/복소수 혼합 타입 승격에 사용하는 의미론과 정확히 일치합니다.

+++ {"id": "obx6SlFAhTFA"}

## 혼합 승격: 부호 있는 정수와 부호 없는 정수

다음으로 조금 더 어려운 경우인 부호 있는 정수와 부호 없는 정수 사이의 승격을 살펴보겠습니다. 예를 들어 `uint8`을 부호 있는 정수로 승격할 때는 몇 비트가 필요할까요?

언뜻 보기에는 `uint8`을 `int8`로 승격하는 것이 자연스러워 보일 수 있지만, 가장 큰 `uint8` 수들은 `int8`로 표현할 수 없습니다. 그래서 부호 없는 정수는 비트 수가 두 배인 정수로 승격하는 편이 더 합리적입니다. 이 승격 동작은 승격 격자에 다음 연결을 추가해 나타낼 수 있습니다:

```{code-cell}
:cellView: form
:id: Irp8qFnC_EB8
:tags: [hide-input]

#@title
import networkx as nx
import matplotlib.pyplot as plt
lattice = {
  'i*': ['f*', 'u8', 'i8'], 'f*': ['c*', 'f16'], 'c*': ['c64'],
  'u8': ['u16', 'i16'], 'u16': ['u32', 'i32'], 'u32': ['u64', 'i64'],
  'i8': ['i16'], 'i16': ['i32'], 'i32': ['i64'],
  'f16': ['f32'], 'f32': ['f64', 'c64'], 'f64': ['c128'],
  'c64': ['c128']
}
graph = nx.from_dict_of_lists(lattice, create_using=nx.DiGraph)
pos = {
  'i*': [-1.25, 0.5], 'f*': [-0.5, 2], 'c*': [0, 3],
  'u8': [0.5, 0], 'u16': [1.5, 0], 'u32': [2.5, 0], 'u64': [3.5, 0],
  'i8': [0, 1], 'i16': [1, 1], 'i32': [2, 1], 'i64': [3, 1],
  'f16': [0.5, 2], 'f32': [1.5, 2], 'f64': [2.5, 2],
  'c64': [2, 3], 'c128': [3, 3],
}
fig, ax = plt.subplots(figsize=(6, 5))
nx.draw(graph, with_labels=True, node_size=1500, node_color='lightgray', pos=pos, ax=ax)
```

+++ {"id": "Ng3SCvpnA2-p"}

이번에도 여기서 추가한 연결은 NumPy가 혼합 정수 승격에 구현한 승격 의미론과 정확히 일치합니다.

+++ {"id": "EuzHht0CjbWf"}

### `uint64`는 어떻게 처리할까요?

부호 있는 정수와 부호 없는 정수를 섞어 승격하는 이 방식에는 빠진 타입이 하나 있습니다. 바로 `uint64`입니다. 위의 패턴을 따르면 `uint64`가 관여하는 혼합 정수 연산의 출력은 `int128`이 되어야 하지만, 이는 표준으로 제공되는 dtype이 아닙니다.

NumPy는 이 경우 `float64`로 승격하기로 했습니다:

```{code-cell}
:id: ZKUCX9ryjzhN

(np.uint64(1) + np.int64(1)).dtype
```

+++ {"id": "yV-9Uka-j98S"}

하지만 이는 뜻밖의 규약일 수 있습니다. 정수 타입의 승격 결과가 정수가 아닌 유일한 경우이기 때문입니다. 지금은 `uint64` 승격을 정의하지 않은 채로 두고 나중에 다시 다루겠습니다.

+++ {"id": "BBNC59v_pTSY"}

## 혼합 승격: 정수와 부동소수점

정수를 부동소수점으로 승격할 때도 부호 있는 정수와 부호 없는 정수 사이의 혼합 승격과 같은 사고 과정으로 시작할 수 있습니다. 부호가 있든 없든 16비트 정수는 가수가 10비트뿐인 16비트 부동소수점으로 완전한 정밀도로 표현할 수 없습니다. 따라서 정수를 비트 수가 두 배인 부동소수점으로 승격하는 것이 합리적일 수 있습니다:

```{code-cell}
:cellView: form
:id: GT5uPYlMs3sw
:tags: [hide-input]

#@title
import networkx as nx
import matplotlib.pyplot as plt
lattice = {
  'i*': ['f*', 'u8', 'i8'], 'f*': ['c*', 'f16'], 'c*': ['c64'],
  'u8': ['u16', 'i16', 'f16'], 'u16': ['u32', 'i32', 'f32'], 'u32': ['u64', 'i64', 'f64'],
  'i8': ['i16', 'f16'], 'i16': ['i32', 'f32'], 'i32': ['i64', 'f64'],
  'f16': ['f32'], 'f32': ['f64', 'c64'], 'f64': ['c128'],
  'c64': ['c128']
}
graph = nx.from_dict_of_lists(lattice, create_using=nx.DiGraph)
pos = {
  'i*': [-1.25, 0.5], 'f*': [-0.5, 2], 'c*': [0, 3],
  'u8': [0.5, 0], 'u16': [1.5, 0], 'u32': [2.5, 0], 'u64': [3.5, 0],
  'i8': [0, 1], 'i16': [1, 1], 'i32': [2, 1], 'i64': [3, 1],
  'f16': [0.5, 2], 'f32': [1.5, 2], 'f64': [2.5, 2],
  'c64': [2, 3], 'c128': [3, 3],
}
fig, ax = plt.subplots(figsize=(6, 5))
nx.draw(graph, with_labels=True, node_size=1500, node_color='lightgray', pos=pos, ax=ax)
```

+++ {"id": "gYIJaqkCuh35"}

이는 사실상 NumPy의 타입 승격이 하는 일이지만, 그 과정에서 그래프의 격자 성질이 깨집니다. 예를 들어 *{i8, u8}* 쌍에는 더 이상 유일한 최소 상계가 없습니다. 후보는 *i16*과 *f16*인데, 그래프에서 이 둘 사이에는 순서를 매길 수 없습니다. 이것이 바로 앞에서 살펴본, 결합 법칙을 만족하지 않는 NumPy 타입 승격의 원인입니다.

격자 성질을 만족하면서 혼합 타입 승격에서도 합리적인 결과를 내도록 NumPy의 승격 규칙을 수정할 수 있을까요? 몇 가지 방법을 생각해 볼 수 있습니다.

+++ {"id": "nLXKOk48lfY2"}

### 옵션 0: 정수/부동소수점 혼합 정밀도를 정의하지 않은 채로 두기

(사용자의 편의를 어느 정도 희생하더라도) 동작을 완전히 예측 가능하게 만들려면, Python 스칼라를 넘어서는 정수/부동소수점 혼합 승격은 모두 정의하지 않은 채로 두고 앞 절의 부분 격자에서 멈추는 것도 타당한 선택입니다. 단점은 정수와 부동소수점 값 사이에서 연산할 때 사용자가 타입을 명시적으로 캐스팅해야 한다는 점입니다.

+++ {"id": "TETvnofnEiG0"}

### 옵션 1: 모든 정밀도 손실 피하기

어떤 대가를 치르더라도 정밀도 손실을 피하는 데 초점을 둔다면, 기존의 부호 있는 정수 경로를 거쳐 부호 없는 정수를 부동소수점으로 승격해 격자 성질을 복원할 수 있습니다:

```{code-cell}
:cellView: form
:id: zEfVDpewv6z3
:tags: [hide-input]

#@title
import networkx as nx
import matplotlib.pyplot as plt
lattice = {
  'i*': ['f*', 'u8', 'i8'], 'f*': ['c*', 'f16'], 'c*': ['c64'],
  'u8': ['u16', 'i16'], 'u16': ['u32', 'i32'], 'u32': ['u64', 'i64'],
  'i8': ['i16', 'f16'], 'i16': ['i32', 'f32'], 'i32': ['i64', 'f64'],
  'f16': ['f32'], 'f32': ['f64', 'c64'], 'f64': ['c128'],
  'c64': ['c128']
}
graph = nx.from_dict_of_lists(lattice, create_using=nx.DiGraph)
pos = {
  'i*': [-1.25, 0.5], 'f*': [-0.5, 2], 'c*': [0, 3],
  'u8': [0.5, 0], 'u16': [1.5, 0], 'u32': [2.5, 0], 'u64': [3.5, 0],
  'i8': [0, 1], 'i16': [1, 1], 'i32': [2, 1], 'i64': [3, 1],
  'f16': [0.5, 2], 'f32': [1.5, 2], 'f64': [2.5, 2],
  'c64': [2, 3], 'c128': [3, 3],
}
fig, ax = plt.subplots(figsize=(6, 5))
nx.draw(graph, with_labels=True, node_size=1500, node_color='lightgray', pos=pos, ax=ax)
```

+++ {"id": "zRfInAL21i_m"}

이 방식의 단점은 `int64`와 `uint64`의 승격이 여전히 정의되지 않는다는 것입니다. 이들의 전체 값 범위를 표현할 만큼 가수 비트가 충분한 표준 부동소수점 타입이 없기 때문입니다. 정밀도 제약을 완화하고 `i64->f64`와 `u64->f64` 연결을 그려 격자를 완성할 수도 있지만, 이런 연결은 이 승격 방식의 취지에 어긋납니다.

두 번째 단점은 이 격자에서는 격자 성질을 유지하면서 `bfloat16`(아래 참고)을 넣을 합리적인 위치를 찾기 어렵다는 것입니다.

세 번째 단점은 JAX의 가속기 백엔드에 더 중요한 문제로, 일부 연산의 결과가 필요 이상으로 훨씬 폭이 넓은 타입이 된다는 것입니다. 예를 들어 `uint16`과 `float16` 사이의 혼합 연산은 `float64`까지 승격되는데, 이는 이상적이지 않습니다.

+++ {"id": "Ksu9PCrTFyJo"}

### 옵션 2: 필요 이상으로 넓은 승격을 대부분 피하기

더 넓은 타입으로의 불필요한 승격을 해결하려면, 정수/부동소수점 승격에서 약간의 정밀도 손실 가능성을 받아들이고 부호 있는 정수를 같은 폭의 부동소수점으로 승격하면 됩니다:

```{code-cell}
:cellView: form
:id: 8tLGLvGM2h6O
:tags: [hide-input]

#@title
import networkx as nx
import matplotlib.pyplot as plt
lattice = {
  'i*': ['f*', 'u8', 'i8'], 'f*': ['c*', 'f16'], 'c*': ['c64'],
  'u8': ['u16', 'i16'], 'u16': ['u32', 'i32'], 'u32': ['u64', 'i64'],
  'i8': ['i16'], 'i16': ['f16', 'i32'], 'i32': ['f32', 'i64'], 'i64': ['f64'],
  'f16': ['f32'], 'f32': ['f64', 'c64'], 'f64': ['c128'],
  'c64': ['c128']
}
graph = nx.from_dict_of_lists(lattice, create_using=nx.DiGraph)
pos = {
  'i*': [-1.25, 0.5], 'f*': [-0.5, 2], 'c*': [0, 3],
  'u8': [0.5, 0], 'u16': [1.5, 0], 'u32': [2.5, 0], 'u64': [3.5, 0],
  'i8': [0, 1], 'i16': [1, 1], 'i32': [2, 1], 'i64': [3, 1],
  'f16': [1.5, 2], 'f32': [2.5, 2], 'f64': [3.5, 2],
  'c64': [3, 3], 'c128': [4, 3],
}
fig, ax = plt.subplots(figsize=(6, 5))
nx.draw(graph, with_labels=True, node_size=1500, node_color='lightgray', pos=pos, ax=ax)
```

+++ {"id": "BfHlmmF_GOo_"}

이 방식에서는 정수와 부동소수점 사이에서 정밀도가 손실되는 승격이 허용되지만, 이런 승격이 결과의 *크기*를 잘못 나타내지는 않습니다. 부동소수점의 가수는 모든 값을 표현할 만큼 넓지 않지만, 지수는 이를 근사할 만큼 충분히 넓기 때문입니다.

이 방식에서는 `int64`에서 `float64`로의 자연스러운 승격 경로도 생기지만, `uint64`는 여전히 승격할 수 없습니다. 그렇기는 해도 `u64`에서 `f64`로의 연결은 앞의 방식보다 여기서 더 쉽게 정당화할 수 있습니다.

이 승격 방식에도 필요 이상으로 넓어지는 승격 경로가 여전히 있습니다. 예를 들어 `float32`와 `uint32` 사이의 연산 결과는 `float64`입니다. 또한 이 격자에서도 격자 성질을 유지하면서 `bfloat16`(아래 참고)을 넣을 합리적인 위치를 찾기 어렵습니다.

+++ {"id": "7M6EiBDqHNm-"}

### 옵션 3: 필요 이상으로 넓은 승격을 모두 피하기

정수와 부동소수점 승격에 대한 생각을 근본적으로 바꿀 의향이 있다면, 이상적이지 않은 64비트 승격을 *모두* 피할 수 있습니다. 스칼라가 항상 배열 타입의 폭을 따르는 것처럼, 정수가 항상 부동소수점 타입의 폭을 따르게 하면 됩니다:

```{code-cell}
:cellView: form
:id: JJ__tn0VJJRD
:tags: [hide-input]

#@title
import networkx as nx
import matplotlib.pyplot as plt
lattice = {
  'i*': ['u8', 'i8'], 'f*': ['c*', 'f16'], 'c*': ['c64'],
  'u8': ['u16', 'i16'], 'u16': ['u32', 'i32'], 'u32': ['u64', 'i64'],
  'i8': ['i16'], 'i16': ['i32'], 'i32': ['i64'], 'i64': ['f*'],
  'f16': ['f32'], 'f32': ['f64', 'c64'], 'f64': ['c128'],
  'c64': ['c128']
}
graph = nx.from_dict_of_lists(lattice, create_using=nx.DiGraph)
pos = {
  'i*': [-1.25, 0.5], 'f*': [-0.5, 2], 'c*': [0, 3],
  'u8': [0.5, 0], 'u16': [1.5, 0], 'u32': [2.5, 0], 'u64': [3.5, 0],
  'i8': [0, 1], 'i16': [1, 1], 'i32': [2, 1], 'i64': [3, 1],
  'f16': [1.5, 2], 'f32': [2.5, 2], 'f64': [3.5, 2],
  'c64': [3, 3], 'c128': [4, 3],
}
fig, ax = plt.subplots(figsize=(6, 5))
nx.draw(graph, with_labels=True, node_size=1500, node_color='lightgray', pos=pos, ax=ax)
```

+++ {"id": "xBDCy0AnGsbJ"}

여기에는 작은 속임수가 있습니다. 앞에서는 `f*`를 스칼라 타입을 가리키는 데 사용했습니다. 이 격자에서는 `f*`가 혼합 계산의 배열 출력에도 적용될 수 있습니다. `f*`를 스칼라로 생각하는 대신, 별도의 승격 규칙을 가진 특별한 종류의 `float` 값으로 생각할 수 있습니다. JAX에서는 이를 *약한 float*(weak float)이라고 부릅니다. 아래를 참고하세요.

이 방식의 장점은 부호 없는 정수를 제외하면 필요 이상으로 넓은 승격을 *모두* 피한다는 것입니다. 64비트 입력 없이는 절대 f64 출력이 나올 수 없고, 32비트 입력 없이는 절대 f32 출력이 나올 수 없습니다. 그 결과 의도치 않은 64비트 값을 피하면서 가속기에서 작업하기에 편리한 의미론이 됩니다.

부동소수점 타입을 우선하는 이런 특징은 PyTorch의 타입 승격 동작과 비슷합니다. 또한 이 격자에서 만들어지는 승격 표는 JAX가 원래 사용하던 *임시방편적인(ad hoc)* 타입 승격 방식과 매우 비슷합니다. 원래 방식은 격자에 기반하지 않았지만 부동소수점 타입을 우선하는 성질이 있었습니다.

이 격자에는 `bf16`과 `f16` 사이에 순서를 강제하지 않고도 `bfloat16`을 넣을 수 있는 자연스러운 위치까지 있습니다:

```{code-cell}
:cellView: form
:id: inqdnEmioq7W
:tags: [hide-input]

#@title
import networkx as nx
import matplotlib.pyplot as plt
lattice = {
  'i*': ['u8', 'i8'], 'f*': ['c*', 'f16', 'bf16'], 'c*': ['c64'],
  'u8': ['u16', 'i16'], 'u16': ['u32', 'i32'], 'u32': ['u64', 'i64'],
  'i8': ['i16'], 'i16': ['i32'], 'i32': ['i64'], 'i64': ['f*'],
  'f16': ['f32'], 'bf16': ['f32'], 'f32': ['f64', 'c64'], 'f64': ['c128'],
  'c64': ['c128']
}
graph = nx.from_dict_of_lists(lattice, create_using=nx.DiGraph)
pos = {
  'i*': [-1.25, 0.5], 'f*': [-0.5, 2], 'c*': [0, 3],
  'u8': [0.5, 0], 'u16': [1.5, 0], 'u32': [2.5, 0], 'u64': [3.5, 0],
  'i8': [0, 1], 'i16': [1, 1], 'i32': [2, 1], 'i64': [3, 1],
  'f16': [1.8, 1.7], 'bf16': [1.8, 2.3], 'f32': [3.0, 2], 'f64': [4.0, 2],
  'c64': [3.5, 3], 'c128': [4.5, 3],
}
fig, ax = plt.subplots(figsize=(6, 5))
nx.draw(graph, with_labels=True, node_size=1500, node_color='lightgray', pos=pos, ax=ax)
```

+++ {"id": "6oNhanFa2UoQ"}

이 점이 중요한 이유는 `f16`과 `bf16`이 비트를 다르게 활용하므로 서로 비교할 수 없기 때문입니다. `bf16`은 더 넓은 범위를 더 낮은 정밀도로 표현하고, `f16`은 더 좁은 범위를 더 높은 정밀도로 표현합니다.

+++ {"id": "FZ6ana2UooNh"}

그러나 이런 장점에는 몇 가지 절충점이 따릅니다:

- 부동소수점/정수 혼합 승격에서는 정밀도 손실이 매우 일어나기 쉽습니다. 예를 들어 `int64`(최댓값 $9.2 \times 10^{18}$)는 `float16`(최댓값 $6.5 \times 10^4$)으로 승격될 수 있으며, 이 경우 표현할 수 있는 대부분의 값이 `inf`가 됩니다.
- 앞에서 언급했듯이 `f*`는 더 이상 "스칼라 타입"이 아니라 float64의 또 다른 변종으로 생각해야 합니다. JAX 용어로는 이를 [*약한 타입*](https://docs.jax.dev/en/latest/type_promotion.html#weakly-typed-values-in-jax)이라고 합니다. 64비트로 표현되지만, 다른 값과 함께 승격될 때는 이 비트 폭을 약하게만 유지하기 때문입니다.

또한 이 방식에서도 `uint64` 승격 문제가 여전히 해결되지 않는다는 점에 유의하세요. 다만 `u64`를 `f*`에 연결해 격자를 완성하는 것은 합리적일 수 있습니다.

+++ {"id": "hLAcEHg7Vm-B"}

## JAX의 타입 승격

JAX의 타입 승격 의미론을 설계할 때 이런 아이디어를 두루 염두에 두었으며, 특히 다음 몇 가지에 크게 의존했습니다:

1. JAX의 타입 승격 의미론을 격자 성질을 만족하는 그래프로 제한하기로 했습니다. 이는 결합 법칙과 교환 법칙을 보장하기 위한 것이기도 하지만, 큰 표 없이 의미론을 DAG로 간결하게 나타낼 수 있게 하기 위한 것이기도 합니다.

2. 가속기에서의 계산에 도움이 되도록, 특히 부동소수점 값에서 더 넓은 타입으로의 의도치 않은 승격을 피하는 의미론을 선호했습니다.

3. (1)과 (2)를 유지하는 데 필요하다면 혼합 타입 승격에서 정밀도가 손실될 가능성(크기의 손실은 제외)은 받아들여도 괜찮다고 보았습니다.

이를 염두에 두고 JAX는 옵션 3을 채택했습니다. 더 정확히 말하면, 진정한 격자를 만들기 위해 `u64`와 `f*` 사이에 연결을 그은, 옵션 3을 약간 수정한 버전입니다. 보기 쉽게 노드를 다시 배치하면 JAX의 타입 승격 격자는 다음과 같습니다:

```{code-cell}
:cellView: form
:id: I5_GcCGwXMDV
:tags: [hide-input]

#@title
import networkx as nx
import matplotlib.pyplot as plt
lattice = {
  'i*': ['u8', 'i8'], 'f*': ['c*', 'f16', 'bf16'], 'c*': ['c64'],
  'u8': ['u16', 'i16'], 'u16': ['u32', 'i32'], 'u32': ['u64', 'i64'], 'u64': ['f*'],
  'i8': ['i16'], 'i16': ['i32'], 'i32': ['i64'], 'i64': ['f*'],
  'f16': ['f32'], 'bf16': ['f32'], 'f32': ['f64', 'c64'], 'f64': ['c128'],
  'c64': ['c128']
}
graph = nx.from_dict_of_lists(lattice, create_using=nx.DiGraph)
pos = {
  'i*': [-1.25, 0.5], 'f*': [4.5, 0.5], 'c*': [5, 1.5],
  'u8': [0.5, 0], 'u16': [1.5, 0], 'u32': [2.5, 0], 'u64': [3.5, 0],
  'i8': [0, 1], 'i16': [1, 1], 'i32': [2, 1], 'i64': [3, 1],
  'f16': [5.75, 0.8], 'bf16': [5.75, 0.2], 'f32': [7, 0.5], 'f64': [8, 0.5],
  'c64': [7.5, 1.5], 'c128': [8.5, 1.5],
}
fig, ax = plt.subplots(figsize=(10, 4))
ax.set_ylim(-0.5, 2)
nx.draw(graph, with_labels=True, node_size=1500, node_color='lightgray', pos=pos, ax=ax)
# ax.patches[12].set_linestyle((0, (2, 4)))
```

+++ {"id": "o0-E2KWjYEXO"}

이 선택에서 비롯된 동작은 [JAX 타입 승격 의미론](https://docs.jax.dev/en/latest/type_promotion.html)에 요약되어 있습니다. 특히 더 큰 부호 없는 타입(`u16`, `u32`, `u64`)이 포함된다는 점과 스칼라/약한 타입(`i*`, `f*`, `c*`)의 동작에 관한 몇 가지 세부 사항을 제외하면, 이 타입 승격 방식은 PyTorch가 선택한 방식과 매우 비슷합니다.

관심 있는 독자를 위해 아래 부록에서 NumPy, TensorFlow, PyTorch, JAX가 사용하는 전체 승격 표를 출력합니다.

+++ {"id": "gkbaKRmOtXJ4"}

## 부록: 타입 승격 표 예시

다음은 여러 Python 배열 계산 라이브러리에 구현된 암묵적 타입 승격 표의 예입니다.

+++ {"id": "KFgIKR70s1gw"}

### NumPy 타입 승격

NumPy에는 `bfloat16` dtype이 없으며, 아래 표에서는 값에 의존하는 효과를 무시한다는 점에 유의하세요.

```{code-cell}
:cellView: form
:id: aJELZ70OheaC
:tags: [hide-input]

# @title

import numpy as np
import pandas as pd
from IPython import display

np_dtypes = {
  'b': np.bool_,
  'u8': np.uint8, 'u16': np.uint16, 'u32': np.uint32, 'u64': np.uint64,
  'i8': np.int8, 'i16': np.int16, 'i32': np.int32, 'i64': np.int64,
  'bf16': 'invalid', 'f16': np.float16, 'f32': np.float32, 'f64': np.float64,
  'c64': np.complex64, 'c128': np.complex128,
  'i*': int, 'f*': float, 'c*': complex}

np_dtype_to_code = {val: key for key, val in np_dtypes.items()}

def make_np_zero(dtype):
  if dtype in {int, float, complex}:
    return dtype(0)
  else:
    return np.zeros(1, dtype=dtype)

def np_result_code(dtype1, dtype2):
  try:
    out = np.add(make_np_zero(dtype1), make_np_zero(dtype2))
  except TypeError:
    return '-'
  else:
    if type(out) in {int, float, complex}:
      return np_dtype_to_code[type(out)]
    else:
      return np_dtype_to_code[out.dtype.type]


grid = [[np_result_code(dtype1, dtype2)
         for dtype2 in np_dtypes.values()]
        for dtype1 in np_dtypes.values()]
table = pd.DataFrame(grid, index=np_dtypes.keys(), columns=np_dtypes.keys())
display.HTML(table.to_html())
```

+++ {"id": "JTMHTqQBs8Jv"}

### TensorFlow 타입 승격

TensorFlow는 제한된 경우의 Python 스칼라를 제외하면 암묵적 타입 승격을 정의하지 않습니다. 표가 비대칭인 이유는 `tf.add(x, y)`에서 `y`의 타입을 `x`의 타입으로 강제 변환할 수 있어야 하기 때문입니다.

```{code-cell}
:cellView: form
:id: RvfJd7X-YBvY
:tags: [hide-input]

# @title

import tensorflow as tf
import pandas as pd
from IPython import display

tf_dtypes = {
  'b': tf.bool,
  'u8': tf.uint8, 'u16': tf.uint16, 'u32': tf.uint32, 'u64': tf.uint64,
  'i8': tf.int8, 'i16': tf.int16, 'i32': tf.int32, 'i64': tf.int64,
  'bf16': tf.bfloat16, 'f16': tf.float16, 'f32': tf.float32, 'f64': tf.float64,
  'c64': tf.complex64, 'c128': tf.complex128,
  'i*': int, 'f*': float, 'c*': complex}

tf_dtype_to_code = {val: key for key, val in tf_dtypes.items()}

def make_tf_zero(dtype):
  if dtype in {int, float, complex}:
    return dtype(0)
  else:
    return tf.zeros(1, dtype=dtype)

def result_code(dtype1, dtype2):
  try:
    out = tf.add(make_tf_zero(dtype1), make_tf_zero(dtype2))
  except (TypeError, tf.errors.InvalidArgumentError):
    return '-'
  else:
    if type(out) in {int, float, complex}:
      return tf_dtype_to_code[type(out)]
    else:
      return tf_dtype_to_code[out.dtype]


grid = [[result_code(dtype1, dtype2)
         for dtype2 in tf_dtypes.values()]
        for dtype1 in tf_dtypes.values()]
table = pd.DataFrame(grid, index=tf_dtypes.keys(), columns=tf_dtypes.keys())
display.HTML(table.to_html())
```

+++ {"id": "Mff8P-dptB1P"}

### PyTorch 타입 승격

torch에는 `uint8`보다 큰 부호 없는 정수 타입이 없다는 점에 주목하세요. 이 점과 스칼라/약한 타입의 승격에 관한 몇 가지 세부 사항을 제외하면, 이 표는 `jax.numpy`가 사용하는 표와 비슷합니다.

```{code-cell}
:cellView: form
:id: U2demrM6da9Y
:tags: [hide-input]

# @title
import torch
import pandas as pd
from IPython import display

torch_dtypes = {
  'b': torch.bool,
  'u8': torch.uint8, 'u16': 'invalid', 'u32': 'invalid', 'u64': 'invalid',
  'i8': torch.int8, 'i16': torch.int16, 'i32': torch.int32, 'i64': torch.int64,
  'bf16': torch.bfloat16, 'f16': torch.float16, 'f32': torch.float32, 'f64': torch.float64,
  'c64': torch.complex64, 'c128': torch.complex128,
  'i*': int, 'f*': float, 'c*': complex}

torch_dtype_to_code = {val: key for key, val in torch_dtypes.items()}

def make_torch_zero(dtype):
  if dtype in {int, float, complex}:
    return dtype(0)
  else:
    return torch.zeros(1, dtype=dtype)

def torch_result_code(dtype1, dtype2):
  try:
    out = torch.add(make_torch_zero(dtype1), make_torch_zero(dtype2))
  except TypeError:
    return '-'
  else:
    if type(out) in {int, float, complex}:
      return torch_dtype_to_code[type(out)]
    else:
      return torch_dtype_to_code[out.dtype]


grid = [[torch_result_code(dtype1, dtype2)
         for dtype2 in torch_dtypes.values()]
        for dtype1 in torch_dtypes.values()]
table = pd.DataFrame(grid, index=torch_dtypes.keys(), columns=torch_dtypes.keys())
display.HTML(table.to_html())
```

+++ {"id": "-7FLQxLqtIwp"}

### JAX 타입 승격: `jax.numpy`

`jax.numpy`는 https://docs.jax.dev/en/latest/type_promotion.html 에 제시된 타입 승격 규칙을 따릅니다. 여기서 `i*`, `f*`, `c*`는 Python 스칼라와 약한 타입의 배열을 모두 나타냅니다.

```{code-cell}
:cellView: form
:id: -AGKe0f9iQ4Z
:tags: [hide-input]

# @title
import jax
import jax.numpy as jnp
import pandas as pd
from IPython import display
jax.config.update('jax_enable_x64', True)

jnp_dtypes = {
  'b': jnp.bool_.dtype,
  'u8': jnp.uint8.dtype, 'u16': jnp.uint16.dtype, 'u32': jnp.uint32.dtype, 'u64': jnp.uint64.dtype,
  'i8': jnp.int8.dtype, 'i16': jnp.int16.dtype, 'i32': jnp.int32.dtype, 'i64': jnp.int64.dtype,
  'bf16': jnp.bfloat16.dtype, 'f16': jnp.float16.dtype, 'f32': jnp.float32.dtype, 'f64': jnp.float64.dtype,
  'c64': jnp.complex64.dtype, 'c128': jnp.complex128.dtype,
  'i*': int, 'f*': float, 'c*': complex}


jnp_dtype_to_code = {val: key for key, val in jnp_dtypes.items()}

def make_jnp_zero(dtype):
  if dtype in {int, float, complex}:
    return dtype(0)
  else:
    return jnp.zeros((), dtype=dtype)

def jnp_result_code(dtype1, dtype2):
  try:
    out = jnp.add(make_jnp_zero(dtype1), make_jnp_zero(dtype2))
  except TypeError:
    return '-'
  else:
    if hasattr(out, 'aval') and out.aval.weak_type:
      return out.dtype.kind + '*'
    elif type(out) in {int, float, complex}:
      return jnp_dtype_to_code[type(out)]
    else:
      return jnp_dtype_to_code[out.dtype]

grid = [[jnp_result_code(dtype1, dtype2)
         for dtype2 in jnp_dtypes.values()]
        for dtype1 in jnp_dtypes.values()]
table = pd.DataFrame(grid, index=jnp_dtypes.keys(), columns=jnp_dtypes.keys())
display.HTML(table.to_html())
```

+++ {"id": "cCVohsfUtP0m"}

### JAX 타입 승격: `jax.lax`
`jax.lax`는 더 저수준이며 암묵적 승격을 전혀 하지 않습니다. 여기서 `i*`, `f*`, `c*`는 Python 스칼라와 약한 타입의 배열을 모두 나타냅니다.

```{code-cell}
:cellView: form
:id: ES97obW6iRjf
:tags: [hide-input]

# @title
import jax
import jax.numpy as jnp
import pandas as pd
from IPython import display
jax.config.update('jax_enable_x64', True)

jnp_dtypes = {
  'b': jnp.bool_.dtype,
  'u8': jnp.uint8.dtype, 'u16': jnp.uint16.dtype, 'u32': jnp.uint32.dtype, 'u64': jnp.uint64.dtype,
  'i8': jnp.int8.dtype, 'i16': jnp.int16.dtype, 'i32': jnp.int32.dtype, 'i64': jnp.int64.dtype,
  'bf16': jnp.bfloat16.dtype, 'f16': jnp.float16.dtype, 'f32': jnp.float32.dtype, 'f64': jnp.float64.dtype,
  'c64': jnp.complex64.dtype, 'c128': jnp.complex128.dtype,
  'i*': int, 'f*': float, 'c*': complex}


jnp_dtype_to_code = {val: key for key, val in jnp_dtypes.items()}

def make_jnp_zero(dtype):
  if dtype in {int, float, complex}:
    return dtype(0)
  else:
    return jnp.zeros((), dtype=dtype)

def jnp_result_code(dtype1, dtype2):
  try:
    out = jax.lax.add(make_jnp_zero(dtype1), make_jnp_zero(dtype2))
  except TypeError:
    return '-'
  else:
    if hasattr(out, 'aval') and out.aval.weak_type:
      return out.dtype.kind + '*'
    elif type(out) in {int, float, complex}:
      return jnp_dtype_to_code[type(out)]
    else:
      return jnp_dtype_to_code[out.dtype]

grid = [[jnp_result_code(dtype1, dtype2)
         for dtype2 in jnp_dtypes.values()]
        for dtype1 in jnp_dtypes.values()]
table = pd.DataFrame(grid, index=jnp_dtypes.keys(), columns=jnp_dtypes.keys())
display.HTML(table.to_html())
```
