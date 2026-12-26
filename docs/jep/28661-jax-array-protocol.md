# JEP 28661: `__jax_array__` 프로토콜 지원

[@jakevdp](http://github.com/jakevdp), *2025년 5월*

jax API와 함께 동작하는 사용자 정의 배열 유사 객체를 정의할 수 있게 해 달라는 요청이 이따금 있습니다. JAX에는 현재 사용자 정의 객체에 정의된 `__jax_array__` 메서드를 통해 이를 수행하는 메커니즘이 부분적으로 구현되어 있습니다. 이는 원래 다른 코드가 크게 의존하는 공개 API로 의도한 것이 아니지만({jax-issue}`#4725`의 논의 참고), 사용자 정의 배열 객체를 jax 함수와 함께 사용할 수 있다고 명시적으로 문서화한 Keras와 flax 같은 패키지에는 필수적인 기능이 되었습니다. 이 JEP에서는 `__jax_array__` 프로토콜을 문서화하고 완전하게 지원하기 위한 설계를 제안합니다.

## 배열 확장성의 레벨
JAX 배열의 확장성에 대한 요청은 몇 가지 유형으로 나뉩니다:

### 레벨 1 확장성: 다형적 입력
여기서 "레벨 1" 확장성이라고 부르는 것은 JAX API가 다형적 입력을 받기를 바라는 것입니다. 즉 사용자는 다음과 같은 동작을 원합니다:

```python
class CustomArray:
  data: numpy.ndarray
  ...

x = CustomArray(np.arange(5))
result = jnp.sin(x)  # `x`를 JAX 배열로 변환하고 JAX 배열을 반환합니다
```

이 확장성 모델에서 JAX 함수는 CustomArray 객체를 입력으로 받아, 계산을 위해 암묵적으로 `jax.Array` 객체로 변환합니다. 이는 NumPy가 `__array__` 메서드로 제공하는 기능, 그리고 JAX가 (전부는 아니지만 많은 경우에) `__jax_array__` 메서드로 제공하는 기능과 비슷합니다.

이는 `flax.nnx` 등의 유지보수 담당자들이 요청한 확장 방식입니다. 현재 구현은 JAX 내부에서도 심볼릭 차원에 사용됩니다.

### 레벨 2 확장성: 다형적 출력
여기서 "레벨 2" 확장성이라고 부르는 것은 JAX API가 다형적 입력을 받을 뿐 아니라, 입력의 클래스에 맞게 출력을 감싸 주기를 바라는 것입니다. 즉 사용자는 다음과 같은 동작을 원합니다:

```python
class CustomArray:
  data: numpy.ndarray
  ...

x = CustomArray(np.arange(5))
result = jnp.sin(x)  # 새로운 CustomArray를 반환합니다
```

이 확장성 모델에서 JAX 함수는 사용자 정의 객체를 입력으로 받을 뿐 아니라, 같은 클래스로 출력을 올바르게 다시 감싸는 방법을 결정하는 프로토콜도 갖추게 됩니다. NumPy에서는 특별한 `__array_ufunc__`, `__array_wrap__`, `__array_function__` 프로토콜이 이런 기능을 다양한 수준으로 제공합니다. 이 프로토콜들을 사용하면 NumPy API 함수가 임의의 입력에 대해 동작하고 입력 타입을 출력에 매핑하는 방식을 사용자 정의 객체가 직접 지정할 수 있습니다. JAX에는 현재 NumPy의 이러한 인터페이스에 상응하는 것이 없습니다.

이는 `keras` 등의 유지보수 담당자들이 요청한 확장 방식입니다.

### 레벨 3 확장성: `Array`의 하위 클래스 만들기

여기서 "레벨 3" 확장성이라고 부르는 것은 JAX 배열 객체 자체의 하위 클래스를 만들 수 있기를 바라는 것입니다. NumPy는 이를 가능하게 하는 API를 몇 가지 제공합니다([ndarray 하위 클래스 만들기](https://numpy.org/devdocs/user/basics.subclassing.html) 참고). 하지만 JAX에서는 트레이싱(tracing)을 통해 배열 객체를 추상적으로 표현해야 하므로, 이런 접근 방식에는 좀 더 고민이 필요합니다.

이 확장 방식은 측정 단위 같은 특별한 메타데이터를 JAX 배열에 추가하고 싶어 하는 사용자들이 이따금 요청해 왔습니다.

## 개요

이 제안에서는 가장 단순한 레벨 1 확장성 모델만 다룹니다. 제안하는 인터페이스는 현재 여러 JAX API가 일관되지 않게 지원하고 있는 `__jax_array__` 메서드입니다. 사용법은 다음과 같습니다:

```python
import jax
import jax.numpy as jnp
import numpy as np

class CustomArray:
  data: np.ndarray

  def __init__(self, data: np.ndarray):
    self.data = data

  def __jax_array__(self) -> jax.Array:
    return jnp.asarray(self.data)

arr = CustomArray(np.arange(5))
result = jnp.multiply(arr, 2)
print(repr(result))
# Array([0, 2, 4, 6, 8], dtype=int32)
```

다른 레벨의 확장성은 나중에 다시 검토할 수 있습니다.

## 설계상의 과제

이런 종류의 확장성과 관련해 JAX에는 아직 충분히 탐구되지 않은 흥미로운 설계 과제가 몇 가지 있습니다. 여기서 차례로 논의하겠습니다:

### `__jax_array__`와 PyTree 평탄화의 우선순위
JAX에는 이미 사용자 정의 객체를 등록하는 지원 메커니즘인 pytree 등록이 있습니다([사용자 정의 pytree 노드](https://docs.jax.dev/en/latest/custom_pytrees.html#pytrees-custom-pytree-nodes) 참고). __jax_array__도 지원한다면 어느 쪽이 우선해야 할까요?

좀 더 구체적으로, 다음 코드의 결과는 무엇이어야 할까요?

```python
@jax.jit
def f(x):
  print("is JAX array:", isinstance(x, jax.Array))

f(CustomArray(...))
```

JIT 경계에서 `__jax_array__`를 우선하기로 하면 이 함수의 출력은 다음과 같습니다:
```
is JAX array: True
```
즉 JIT 경계에서 `CustomArray` 객체가 `__jax_array__`로 변환되고, 그 형태(shape)와 dtype을 사용해 함수에 대한 표준 JAX 트레이서(tracer)가 만들어집니다.

JIT 경계에서 pytree 평탄화를 우선하기로 하면 이 함수의 출력은 다음과 같습니다:
```
type(x)=CustomArray
```
즉 JIT 경계에서 `CustomArray` 객체는 평탄화되었다가, 트레이싱을 위해 JIT 컴파일되는 함수에 전달되기 전에 다시 원래 구조로 복원됩니다. `CustomArray`가 pytree로 등록되어 있다면 일반적으로 트레이싱된 배열을 속성으로 갖게 됩니다. 그리고 `__jax_array__`를 지원하는 JAX API에 x를 전달하면, 이 트레이싱된 속성들은 메서드에 지정된 로직에 따라 트레이싱된 배열 하나로 변환됩니다.

이는 vmap과 grad 같은 다른 변환이 사용자 정의 객체를 만났을 때 동작하는 방식에도 더 깊은 영향을 미칩니다. 예를 들어 pytree 평탄화를 우선하면 vmap은 사용자 정의 객체를 평탄화한 내용물의 차원에 대해 동작하고, `__jax_array__`를 우선하면 vmap은 변환된 배열의 차원에 대해 동작합니다.

JIT 불변성에도 영향을 미칩니다. 다음과 같은 함수를 생각해 봅시다:
```python
def f(x):
  if isinstance(x, CustomArray):
    return x.custom_method()
  else:
    # 다른 작업을 합니다
    ...

result1 = f(x)
result2 = jax.jit(f)(x)
```
`jit`이 pytree 평탄화를 통해 `x`를 받아들인다면, 평탄화 규칙이 잘 정의되어 있을 때 결과는 일치해야 합니다. `jit`이 `__jax_array__`를 통해 `x`를 받아들인다면, JIT 컴파일된 버전의 함수 안에서는 `x`가 더 이상 CustomArray가 아니므로 결과가 달라집니다.

#### 요약
JAX v0.6.0 기준으로 변환은 `__jax_array__`를 사용할 수 있으면 이를 우선합니다. 이러한 현 상태는 JIT 불변성이 성립하지 않아 혼란을 일으킬 수 있습니다. 또한 현재 구현은 실제로 자동 미분에서 순방향 패스와 역방향 패스가 입력을 일관되게 취급하지 않아 미묘한 버그로 이어집니다.

변환을 사용자 정의하기 위한 pytree 확장 메커니즘이 이미 있으므로, 변환이 이 메커니즘을 통해서만 동작하게 하는 것이 가장 간단해 보입니다. 즉 **추상화(abstractification) 과정에서 `__jax_array__`를 해석하는 동작을 제거할 것을 제안합니다.** 이 접근 방식은 변환을 거쳐도 객체의 정체성을 보존하며 사용자에게 최대한의 유연성을 제공합니다. 배열 변환 의미론을 선택하고 싶다면 언제든 jnp.asarray로 입력을 명시적으로 변환하면 되고, 그러면 `__jax_array__` 프로토콜이 호출됩니다.

### 어떤 API가 `__jax_array__`를 지원해야 할까요?
JAX에는 명시적인 프리미티브 바인딩(예: `jax.lax.add_p.bind(x, y)`)에서 `jax.lax` API(예: `jax.lax.add(x, y)`), `jax.numpy` API(예: `jax.numpy.add(x, y)`)에 이르기까지 여러 계층의 API가 있습니다. 이 가운데 어떤 범주의 API가 `__jax_array__`를 통한 암묵적 변환을 처리해야 할까요?

변경의 범위와 필요한 테스트를 제한하기 위해, `jax.numpy` API에서만 `__jax_array__`를 명시적으로 지원할 것을 제안합니다. 애초에 이 프로토콜은 NumPy 패키지가 지원하는 `__array__` 프로토콜에서 영감을 받은 것이기도 합니다. 필요하다면 나중에 언제든 `jax.lax` API로 확장할 수 있습니다.

이는 `__jax_array__` 처리가 주로 `jax.numpy` API에서 사용하는 입력 검증 유틸리티 안에 있는 패키지의 현재 상태와도 일치합니다.

## 구현
이러한 설계 선택을 염두에 두고 다음과 같이 구현할 계획입니다:

- **`jax.numpy`에 런타임 지원 추가**: 아마 가장 쉬운 부분일 것입니다. 대부분의 `jax.numpy` 함수는 공통 내부 유틸리티(`ensure_arraylike`)를 사용해 입력을 검증하고 배열로 변환하기 때문입니다. 이 유틸리티는 이미 `__jax_array__`를 지원하므로 대부분의 jax.numpy API가 이미 요건을 충족합니다.
- **테스트 커버리지 추가**: API 전반에서 요건을 충족하도록 보장하려면, 모든 `jax.numpy` API를 사용자 정의 입력으로 호출하고 올바르게 동작하는지 검증하는 새로운 테스트 스캐폴드를 추가해야 합니다.
- **추상화 과정의 `__jax_array__` 지원 중단**: 현재 `jit`을 비롯한 변환에서 사용하는 JAX의 추상화 패스는 `__jax_array__` 프로토콜을 해석하는데, 이는 장기적으로 원하는 동작이 아닙니다. 이 동작을 지원 중단하고, 여기에 의존하는 다운스트림 패키지가 필요에 따라 pytree 등록이나 명시적인 배열 변환으로 옮겨 갈 수 있도록 해야 합니다.
- **타입 어노테이션 추가**: jax.numpy 함수의 타입 인터페이스는 `jax/numpy/__init__.pyi`에 있으며, 각 입력 타입을 `ArrayLike`에서 `ArrayLike | SupportsJAXArray`로 바꿔야 합니다. 여기서 후자는 `__jax_array__` 메서드가 있는 프로토콜입니다. `ArrayLike`는 `__jax_array__`를 지원하지 말아야 하는 곳에서도 사용되므로, `ArrayLike` 정의에 이를 직접 추가할 수는 없습니다.
- **문서화**: 위의 지원을 추가한 뒤에는 배열 확장성에 관한 문서 섹션을 추가해야 합니다. 이 섹션에서는 `__jax_array__` 프로토콜에 대해 무엇을 기대할 수 있는지 정확히 설명하고, 사용자 정의 타입을 효과적으로 다루기 위해 이를 pytree 등록과 함께 사용하는 예제를 제공해야 합니다.
