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

(jax-101-random)=
# 의사 난수

<!--* freshness: { reviewed: '2026-07-09' } *-->

대부분의 수치 계산 라이브러리에서 난수를 뽑는다는 것은, 호출할 때마다 스스로 업데이트되는 숨겨진 생성기에서 값을 얻는다는 뜻입니다. JAX에는 그런 생성기도, 숨겨진 업데이트도 없습니다. JAX의 무작위성은 **키**가 결정합니다. 키는 명시적으로 주고받는 평범한 불변 배열 값입니다. {mod}`jax.random`의 모든 함수는 키 인자에 대한 결정론적 순수 함수입니다. 같은 키로 두 번 호출하면 같은 수가 두 번 나오며, 이는 의도된 설계입니다.

## 왜 전역 생성기를 쓰지 않을까요?

NumPy의 `numpy.random`은 익숙한, 상태를 가진 설계입니다. 전역 생성기가 한 번 시딩된 뒤 샘플링 함수를 호출할 때마다 조용히 다음 상태로 넘어갑니다:

```{code-cell}
import numpy as np

np.random.seed(0)
print(np.random.uniform())
print(np.random.uniform())  # 다른 값: 숨겨진 상태가 다음으로 넘어감
```

문제는 "숨겨진 상태가 다음으로 넘어감"으로 인해, 결과가 프로그램 전체에서 샘플링 함수를 호출한 정확한 순서와 횟수에 의존하게 된다는 점입니다:

```{code-cell}
np.random.seed(0)

def bar(): return np.random.uniform()
def baz(): return np.random.uniform()

def foo(): return bar() + 2 * baz()

print(foo())
```

이 값을 재현할 수 있는 것은 오로지 NumPy가 `bar()`를 `baz()`보다 먼저 실행한다고 보장하기 때문입니다. JAX가 피해야 하는 것이 바로 이런 순서 보장입니다. 최적화 컴파일러는 작업의 순서를 바꾸고 여러 장치에 걸쳐 병렬화할 자유가 있어야 합니다. JAX에는 **재현 가능**하고, **병렬화 가능**하며, **벡터화 가능**한 난수 생성이 필요하므로, 공유 상태를 몰래 읽고 쓰는 샘플링 함수는 쓸 수 없습니다.

JAX의 해법은 단순히 생성기 상태를 명시적인 인자로 만들어 함수에 넣었다 뺐다 하는 것이 아닙니다. 샘플링은 키에 대한 순수 함수이며, 업데이트된 상태가 되돌아 나오지 않습니다.

## 키는 값입니다

{func}`jax.random.key`를 사용해 정수 시드로 키를 만듭니다:

```{code-cell}
import jax
from jax import random

key = random.key(42)
key
```

키는 특별한 원소 타입을 가진 랭크 0 배열(형태 `()`)입니다. 키의 JAX 타입은 `key<fry>[]`이며, 여기서 `key<fry>`는 기본 PRNG 구현인 Threefry를 가리킵니다.

```{code-cell}
print(jax.typeof(key))
```

키를 샘플링 함수에 전달한다고 해서 키가 변경되거나 물리적인 의미로 "소모"되지는 않습니다. 샘플은 키에 대한 결정론적 함수입니다:

```{code-cell}
print(random.normal(key))
print(random.normal(key))  # 같은 키, 같은 값: 필연적인 결과
```

따라서 재현성은 저절로 보장됩니다. 결과는 프로그램이 만든 키 값에만 의존하며, 실행 순서나 호출 횟수, 어떤 장치가 무엇을 실행했는지에는 전혀 의존하지 않습니다.

그 대신 *서로 다른* 난수를 얻으려면 *서로 다른* 키가 필요합니다. 여기서 JAX 무작위성의 단 하나의 규칙이 나옵니다:

**키를 절대 재사용하지 마세요(똑같은 출력을 원하는 경우는 예외입니다).** 같은 키를 서로 다른 두 샘플러에 넣으면 상관관계가 있는 결과가 나와, 프로그램에 생명을 불어넣는 혼돈이 사라집니다.

## 새 키 파생하기

새 키가 필요하면 이미 가지고 있는 키에서 파생시키세요. {func}`jax.random.split`은 결정론적으로 새 키들을 파생시키며, 각 키로 통계적으로 독립인 샘플을 생성할 수 있습니다:

```{code-cell}
key = random.key(42)
key, subkey = random.split(key)
print(random.normal(subkey))
```

`split`은 한 번에 원하는 개수만큼 키를 만듭니다:

```{code-cell}
key = random.key(42)
subkeys = random.split(key, num=4)
[float(random.normal(k)) for k in subkeys]
```

{func}`jax.random.fold_in`은 키와 정수로부터 새 키를 파생시킵니다. 반복문 사이로 키를 전달하지 않고도 스텝별 또는 예제별 키를 만들 수 있어 이런 용도에 이상적입니다:

```{code-cell}
key = random.key(42)
for step in range(3):
  step_key = random.fold_in(key, step)
  print(f"step {step}: {random.normal(step_key)}")
```

이 패턴의 모양에 주목하세요. 모든 `step_key`는 이전 키가 아니라 하나의 부모 키에서 직접 파생됩니다. 그 이유는 다음 절에서 설명합니다.

### 키 트리는 깊게 말고 넓게 유지하세요

프로그램의 키는 시드를 루트로 하는 트리를 이루며, `split`이나 `fold_in` 연산으로 자라납니다. 나쁜 패턴은 이전 스텝의 키에서 다음 스텝의 키를 분할해 가며 트리를 긴 사슬로 키우는 것입니다:

```python
for step in range(num_steps):
  key, subkey = random.split(key)   # 각 키가 직전 키에서 파생됨: 피하세요!
  ...
```

그 대신 넓은 트리를 사용하세요. 모든 스텝 키가 하나의 부모에 달려 있도록, `split(key, num_steps)` 한 번으로 만들거나 앞에서처럼 `fold_in(key, step)`을 사용합니다. 사슬 방식에는 두 가지 문제가 있는데, 하나는 계산과 관련된 것이고 다른 하나는 통계와 관련된 것입니다:

- **직렬화됩니다.** 각 키가 이전 키에 의존하므로, 백만 스텝의 사슬은 해시를 백만 번 순차적으로 적용한다는 뜻입니다. 넓은 키 파생은 하나의 배치 연산이므로 자유롭게 벡터화하고 병렬화할 수 있습니다.

- **충돌을 부릅니다.** *고정된* 키에 대해 PRNG의 바탕이 되는 해시는 입력의 의사 난수 *순열*이므로, 한 번의 `split`(또는 서로 다른 정수에 대한 `fold_in`)으로 만든 키들은 서로 다르다는 것이 보장됩니다. 하지만 *키에 대한* 함수로 보면 이 해시는 순열이 아니라 무작위 함수처럼 동작합니다. 따라서 파생을 한 단계 거칠 때마다 트리 안의 두 키가 일치할 독립적인 가능성이 생기고, 기본값인 64비트 키 공간에서 긴 사슬을 따라가면 충돌 확률이 생일 한계(birthday bound)를 향해 누적됩니다. 충돌이 일어나면 그 지점부터 난수 스트림이 똑같아집니다.

연쇄 분할을 몇 번 하는 정도는 무해합니다. 충돌 확률은 규모가 커져야 문제가 되고, 키를 몇 번 연달아 분할하는 올바른 코드도 많습니다. 하지만 학습 길이나 데이터셋 크기에 비례하는 작업이라면 공통 부모에서 키를 넓게 파생시키세요.

## 순차적 동등성은 없습니다

NumPy는 숫자 N개를 하나씩 샘플링하든 한 번에 N개를 샘플링하든 같은 시퀀스가 나온다고 보장합니다. JAX는 의도적으로 그런 보장을 하지 않습니다:

```{code-cell}
key = random.key(42)
subkeys = random.split(key, 3)
print("individually:", np.stack([random.normal(k) for k in subkeys]))

key = random.key(42)
print("all at once: ", random.normal(key, shape=(3,)))
```

순차적 동등성은 JAX의 설계가 피하고자 하는 바로 그런 순서 제약을 부과합니다. 이 보장이 없으면 서로 다른 키에서 뽑은 샘플 사이에는 순서 관계가 전혀 없으므로, 난수 생성을 자유롭게 벡터화하고 샤딩할 수 있습니다.

키는 배열일 뿐이므로 JAX의 다른 모든 기능과 조합할 수 있습니다. 키의 배치에 대해 샘플러를 `vmap`할 수도 있습니다:

```{code-cell}
jax.vmap(random.normal)(subkeys)
```

기본 PRNG 구현에서 이는 각 키로 `random.normal`을 따로 호출하는 것과 *정확히* 동등합니다. 키에 대해 벡터화해도 값은 바뀌지 않습니다.

```{note}
이 문서는 {func}`jax.random.key`로 만드는 타입 있는 키(typed key)를 사용합니다. 원시 `uint32` 배열을 만드는 {func}`jax.random.PRNGKey`를 사용하는 오래된 코드를 만날 수도 있습니다. 이 방식도 여전히 동작하지만 잘못 쓰기 쉽고(키로 산술 연산을 해도 막지 않습니다), 어떤 PRNG 구현에 속하는지도 기록하지 않습니다. 새 코드에서는 `jax.random.key`를 사용하고, 원시 배열이 필요한 시스템과 연동할 때는 경계에서 {func}`jax.random.key_data`와 {func}`jax.random.wrap_key_data`로 변환하세요. 전체 내용은 [타입 있는 PRNG 키 JEP](https://docs.jax.dev/en/latest/jep/9263-typed-keys.html)를 참고하세요.
```

## 설계와 구현

JAX의 PRNG는 카운터 기반 Threefry 해시와 함수형 분할 모델을 결합한 것으로, 난수 생성에 순서 제약이 전혀 없도록 선택되었습니다. 설계 근거는 [PRNG 설계 JEP](https://docs.jax.dev/en/latest/jep/263-prng.html)를 참고하세요.

Threefry는 사용 가능한 여러 구현 중 기본값입니다. 다른 구현은 {func}`jax.random.key`의 `impl` 인자로 키마다 선택하거나 `jax_default_prng_impl` 설정으로 전역에서 선택할 수 있습니다. 구현에 따라 TPU에서의 생성 속도, 샤딩 가능성과 샤딩 불변성, 플랫폼 간 비트 단위로 동일한 결과, 키에 대한 `vmap`의 정확한 의미론 사이에 절충이 있습니다. 전체 비교표는 {mod}`jax.random` 모듈 문서에 있습니다. 프로파일에서 PRNG 생성이 눈에 띄지 않는 한 기본값이 올바른 선택입니다.

{mod}`jax.random` 자체는 균등 분포, 정규 분포, 범주형 분포, 순열 등 다양한 분포의 샘플러를 제공하며, 모두 첫 번째 인자로 키를 받습니다.

## 다음 단계

키는 모든 함수를 순수하게 유지하면서 무작위성을 다룹니다. 남은 주제는 상태, 즉 프로그램이 실행되면서 변해 가는 값과 진정한 제자리(in-place) 변경입니다. 이 내용은 {ref}`jax-101-state`에서 다룹니다.
