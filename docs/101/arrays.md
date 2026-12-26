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

# 아래 코드 셀에 나타나는 트레이스백을 간결하게 만듭니다.
%xmode minimal
```

(jax-101-arrays)=
# 배열과 `jax.numpy`

<!--* freshness: { reviewed: '2026-07-09' } *-->

JAX의 기본 데이터 타입은 배열인 {class}`jax.Array`이고, 배열을 다루는 기본 API는 NumPy를 거의 그대로 본뜬 {mod}`jax.numpy`입니다. 이 페이지에서는 NumPy와 똑같이 쓸 수 있는 부분과, 처음부터 알아 두어야 할 몇 가지 차이점인 불변성, 기본 dtype, 일부 인덱싱 동작을 다룹니다.

## NumPy에서 JAX로

`jax.numpy`는 관례적으로 `jnp`라는 별칭으로 임포트하고, 일반 NumPy는 `np`로 임포트합니다:

```{code-cell}
import jax
import jax.numpy as jnp
import numpy as np
```

이렇게 임포트하면 배열 생성, 산술 연산, 인덱싱, 리덕션(reduction) 등이 모두 NumPy와 똑같아 보입니다:

```{code-cell}
x = jnp.arange(9.0).reshape(3, 3)
y = jnp.ones(3)

print(x @ y)
print(x.sum(axis=0))
print(x[1, :2])
```

배열 자체는 {class}`jax.Array`의 인스턴스입니다:

```{code-cell}
isinstance(x, jax.Array)
```

코드에 타입 애너테이션을 쓴다면 JAX 배열 값에는 `jax.Array`가 알맞은 애너테이션입니다(자세한 내용은 {mod}`jax.typing`을 참고하세요).

모든 JAX 값에는 *JAX 타입*도 있으며, {func}`jax.typeof`로 확인할 수 있습니다. 배열의 JAX 타입은 대략 배열의 형태(shape)와 dtype입니다:

```{code-cell}
print(jax.typeof(x))
```

이 간결한 표기법은 JAX 곳곳에 등장하며, JAX가 프로그램 전체를 기록하는 방식을 살펴볼 때 다시 만나게 됩니다. JAX 타입은 형태와 dtype 외의 정보도 담을 수 있습니다(대표적으로 배열이 여러 장치에 어떻게 배치되는지를 나타내는 *샤딩*(sharding)이 있습니다). 하지만 "JAX 타입"이라고 하면 대개 "형태와 dtype"으로 생각해도 됩니다.

JAX 배열과 NumPy 배열은 서로 바꿔 쓸 수 있는 경우가 많습니다. `jax.numpy` 함수는 NumPy 배열을 받고, 대부분의 NumPy 함수도 (Python의 덕 타이핑 덕분에) JAX 배열을 받습니다. 데이터 로딩과 호스트에서의 가벼운 조작에는 `np`를, 가속기에서의 대규모 수치 계산에는 `jnp`를 쓰는 것이 일반적입니다.

하지만 몇 가지 중요한 차이가 있습니다.

## JAX 배열은 불변입니다

NumPy와 가장 크게 다른 점은 JAX 배열은 한번 만들어지면 내용을 바꿀 수 없다는 것입니다. NumPy에서는 제자리(in-place) 변경이 가능합니다:

```{code-cell}
x_np = np.arange(10)
x_np[0] = 10
print(x_np)
```

JAX에서 같은 코드를 실행하면 오류가 발생합니다:

```{code-cell}
:tags: [raises-exception]

x = jnp.arange(10)
x[0] = 10
```

대신 JAX는 {attr}`~jax.Array.at` 속성을 통해 *함수형 업데이트*를 제공합니다. 업데이트가 적용된 새 배열을 반환하는 방식입니다:

```{code-cell}
y = x.at[0].set(10)
print(x)  # 바뀌지 않음
print(y)
```

`set` 외에도 `add`, `multiply`, `min`, `max` 등 여러 업데이트 연산이 있습니다:

```{code-cell}
print(x.at[3].add(100))
print(x.at[:3].max(5))
```

업데이트를 함수형으로 작성하면 매번 배열 전체를 복사하는 것 같아 낭비처럼 보일 수 있습니다. 컴파일된 코드 밖에서는 실제로 그렇습니다. 하지만 {func}`jax.jit`으로 컴파일된 함수({ref}`jax-201-jit`에서 다룹니다) 안에서는 컴파일러가 이러한 업데이트를 보통 제자리에서 수행할 수 있고, 일부 중간값은 아예 메모리에 만들지 않을 수도 있습니다. 더 일반적으로 말하면, 변경이 없는 코드가 변환하고 최적화하고 병렬화하기 더 쉽습니다.

가변 배열이 정말로 필요할 때를 위해 JAX는 별도의 배열 참조 타입을 제공합니다. 이는 {ref}`jax-101-refs`에서 다룹니다.

## 기본 dtype과 정밀도

NumPy는 기본적으로 64비트 부동소수점을 사용합니다. JAX의 기본값은 32비트이며, GPU나 TPU 같은 가속기에서는 대개 이쪽이 알맞습니다:

```{code-cell}
print(np.array([1.0, 2.0]).dtype)
print(jnp.array([1.0, 2.0]).dtype)
```

사실 JAX는 기본적으로 64비트 dtype을 아예 비활성화합니다. `float64`를 요청하면 (경고와 함께) `float32` 배열이 만들어집니다. 64비트 정밀도가 필요하다면 설정 옵션으로 활성화할 수 있습니다:

```python
import jax
jax.config.update("jax_enable_x64", True)
```

기본 dtype을 더 세밀하게 제어하는 방법을 포함한 전체 내용은 {doc}`default_dtypes`를 참고하세요.

연산에 여러 dtype이 섞이면 JAX는 NumPy와 비슷하지만 똑같지는 않은 타입 승격 규칙을 적용합니다. 특히 요청한 것보다 넓은 타입으로 승격되지 않도록 설계되어 있습니다. 예를 들어 NumPy는 `int32`와 `float16`을 `float64`로 승격하지만, JAX는 `float16`을 유지합니다:

```{code-cell}
i = np.arange(3, dtype=np.int32)
h = np.ones(3, dtype=np.float16)
print((i + h).dtype)                             # NumPy
print((jnp.asarray(i) + jnp.asarray(h)).dtype)   # JAX
```

정확한 승격 의미론은 {doc}`type_promotion`을 참고하세요.

## 인덱싱의 차이점

JAX는 슬라이스와 고급 정수 배열 인덱싱을 포함해 NumPy 방식의 인덱싱을 지원합니다. 하지만 일부 예외적인 상황에서는 동작이 다릅니다. JAX는 모든 연산을 가속기용으로 컴파일할 수 있도록 설계되었는데, 가속기에서는 계산 도중에 예외를 발생시킬 수 없기 때문입니다.

가장 눈에 띄는 차이는 범위를 벗어난 인덱싱이 오류를 내지 않는다는 점입니다. *읽을* 때는 인덱스가 배열의 경계 안으로 제한됩니다(clamp):

```{code-cell}
x = jnp.arange(10)
x[11]  # x[9]로 제한됨
```

`.at`으로 *쓸* 때는 범위를 벗어난 업데이트가 버려집니다:

```{code-cell}
x.at[11].set(99)  # 업데이트가 버려짐
```

두 동작 모두 인덱싱 연산의 `mode` 인자로 조정할 수 있습니다. 선택할 수 있는 옵션은 {attr}`jax.Array.at`을 참고하세요.

컴파일된 함수({ref}`jax-201-jit`) 안에서는 슬라이스 크기를 정적으로 알 수 있어야 합니다. 따라서 `i`가 트레이싱되는 런타임 인덱스라면 `x[i : i + 4]`는 `IndexError`를 일으킵니다. 동적인 시작 인덱스에서 고정된 크기의 슬라이스를 읽거나 업데이트하려면 {func}`jax.ds(start, size) <jax.ds>`를 사용하세요:

```{code-cell}
@jax.jit
def shift_window(x, i):
  return x.at[jax.ds(i, 4)].add(10)

shift_window(jnp.arange(8), 2)
```

또 다른 작은 차이는 `jax.numpy` 함수가 Python 리스트를 조용히 변환하지 않고, 입력으로 배열(또는 Python 스칼라)을 요구한다는 점입니다:

```{code-cell}
:tags: [raises-exception]

jnp.sum([1, 2, 3])
```

이는 의도적인 설계입니다. 리스트를 조용히 배열로 변환하는 동작은 숨은 성능 문제의 흔한 원인이므로, JAX는 명시적으로 변환하도록 요구합니다:

```{code-cell}
jnp.sum(jnp.array([1, 2, 3]))
```

## 배열은 장치에 있습니다

JAX 배열의 데이터는 CPU, GPU, TPU 같은 하나 이상의 *장치*에 놓입니다. 같은 JAX 코드가 모든 장치에서 실행됩니다. JAX는 배열을 기본 장치(가속기가 있다면 보통 가속기)에 배치하고, 계산은 데이터가 있는 곳에서 이루어집니다. 배열 하나를 여러 장치에 걸쳐 *샤딩*할 수도 있으므로, JAX 프로그램은 한 번만 작성하면 칩 하나에서도, 수천 개에서도 실행할 수 있습니다. 모든 배열에는 데이터가 정확히 어떻게 배치되어 있는지를 나타내는 `sharding` 속성이 있습니다:

```{code-cell}
x.sharding
```

장치가 하나뿐인 머신에서는 별로 흥미로울 것이 없지만, JAX가 병렬 처리와 확장에 접근하는 방식은 바로 이것을 토대로 합니다. 그 이야기는 성능과 확장을 다루는 문서에서 이어집니다. {ref}`jax-201-sharding`을 참고하세요.

## 내부 구조: `jax.numpy`, `jax.lax`, XLA

`jax.numpy`는 편의를 위한 계층입니다. 이 모듈의 함수는 더 엄격하고 저수준인 API인 {mod}`jax.lax`로 구현되어 있습니다. 대부분의 `jax.numpy` 함수는 NumPy 방식의 편의 기능을 처리한 다음 대응하는 `jax.lax` 함수에 일을 넘기는 얇은 래퍼입니다. 다음은 실제 구현을 단순화한 `jnp.sin`입니다:

```python
def sin(x):
  x = jnp.asarray(x)                            # Python 내장 숫자를 받음
  if not jnp.issubdtype(x.dtype, jnp.inexact):
    x = x.astype(float)                         # 정수를 부동소수점으로 승격
  return lax.sin(x)
```

`jax.lax` 연산은 다시 [XLA HLO 연산](https://openxla.org/xla/operation_semantics)과 밀접하게 대응합니다. XLA HLO 연산은 JAX 계산을 최종적으로 실행하는 컴파일러인 [XLA](https://www.openxla.org/xla/)의 어휘입니다. 예컨대 `lax.sin`은 사실상 XLA의 `Sin`에 일대일로 대응합니다.

`jax.lax`는 컴파일러에 더 가까운 만큼 편의 기능을 제공하지 않습니다. 예를 들어 `jax.numpy`는 섞여 있는 타입을 암묵적으로 승격하지만:

```{code-cell}
jnp.add(1, 1.0)
```

`jax.lax`는 명시적인 승격을 요구합니다:

```{code-cell}
:tags: [raises-exception]

from jax import lax
lax.add(1, 1.0)
```

그 엄격함의 대가로 `jax.lax`는 임의의 스트라이드와 팽창(dilation)을 적용한 합성곱이나 구조적 제어 흐름처럼 NumPy보다 더 일반적인 연산을 제공합니다. `jax.lax`를 건드리지 않고도 많은 JAX 코드를 작성할 수 있지만, 이런 것이 있다는 사실을 알아 두면 유용합니다. 필요한 `jax.numpy` 함수를 찾을 수 없다면 {mod}`jax.lax`를 확인해 보세요.

## 다음 단계

배열과 `jax.numpy`는 수치 계산을 표현하는 수단입니다. 하지만 JAX는 계산을 *변환하는* 시스템이기도 합니다. 이 내용은 다음 페이지인 {ref}`jax-101-transformations`에서 다룹니다.
