---
jupytext:
  formats: md:myst
  main_language: python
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

(jax-201-sharding)=
# 분산 배열과 자동 병렬화

<!--* freshness: { reviewed: '2026-08-20' } *-->

JAX에는 여러 장치를 사용하는 분산 병렬화 방식이 세 가지 있으며, 서로 섞거나 조합할 수 있습니다. 이들의 차이는 컴파일러가 자동으로 결정하는 부분과 프로그램에서 명시적으로 제어하는 부분의 비중에 있습니다:

 * **컴파일러 기반 자동 샤딩**에서는 "전역 관점(global view)"의 기계 하나를 쓰는 것처럼 프로그래밍합니다. 데이터를 어떻게 샤딩하고(사용자가 `with_sharding_constraint`로 제약을 일부 줄 수 있습니다) 계산을 집합 연산(collective)이 포함된 장치별 프로그램으로 어떻게 분할할지는 컴파일러가 선택합니다.
 * **명시적 샤딩과 자동 분할**에서는 여전히 전역 관점을 취하지만, 데이터 샤딩이 JAX 타입에 명시되고 `jax.typeof`로 확인할 수 있습니다. 계산의 분할은 여전히 컴파일러가 맡습니다.
 * **수동 장치별 프로그래밍**에서는 데이터와 계산을 장치별 관점(per-device view)으로 보고, `jax.lax.psum` 같은 통신 집합 연산을 명시적으로 작성합니다.

+++

| 모드 | 관점 | 샤딩을 명시하는가? | 집합 연산을 명시하는가? |
|---|---|---|---|
| 자동(Auto) | 전역 | ❌ | ❌ |
| 명시적(Explicit) | 전역 | ✅ | ❌ |
| 수동(Manual) | 장치별 | ✅ | ✅ |

+++

자세히 들어가기 전에 명시적 모드를 사용하는 간단한 예제를 보겠습니다. 먼저 여러 장치에 걸쳐 샤딩된 `jax.Array`를 만듭니다:

```{code-cell}
import jax
import jax.numpy as jnp
jax.config.update('jax_num_cpu_devices', 8)
```

```{code-cell}
jax.set_mesh(jax.make_mesh((4, 2), ('X', 'Y')))  # 기본값은 명시적 모드입니다

x = jnp.arange(8 * 4.).reshape(8, 4)
x = jax.device_put(x, jax.P('X', 'Y'))
print(jax.typeof(x))  # f32[8@X, 4@Y]
```

```{code-cell}
jax.debug.visualize_array_sharding(x)
```

다음으로 이 배열에 계산을 적용하고, 결과 값도 여러 장치에 나뉘어 저장되는지 확인해 보겠습니다:

```{code-cell}
y = jnp.sin(x).T
print(jax.typeof(y))  # f32[4@Y, 8@X]
```

`jnp.sin`과 전치 계산이 입력 값(과 출력 값)이 저장된 장치들에 걸쳐 자동으로 병렬화되었습니다.

이 모드들과 모드 전환 방법을 이해하려면 먼저 메시를 이해해야 합니다.

## `Mesh`는 이름 붙은 축을 가진 장치 격자입니다

메시는 {doc}`placement`에서 데이터 배치(placement)의 단위로 처음 등장했습니다. 메시란 이름 붙은 축을 가진 다차원 장치 격자입니다. 여기서부터는 메시의 구조가 더 중요해집니다. 통신이 메시 축을 따라 일어나므로 메시의 형태와 장치 순서가 통신 성능을 좌우할 수 있습니다. 메시는 장치 사이의 물리적 연결 토폴로지를 반영해야 합니다.

메시는 *구체적(concrete)* 메시와 *추상(abstract)* 메시로 구분합니다. 추상 메시는 형태, 축 이름, 그리고 각 축의 **모드**를 나타내는 축 타입으로만 이루어집니다:

```{code-cell}
from __future__ import annotations
import enum

class AbstractMesh:
  axis_sizes: tuple[int, ...]
  axis_names: tuple[str, ...]
  axis_types: tuple[AxisType, ...]

class AxisType(enum.Enum):
  Auto = enum.auto()
  Explicit = enum.auto()
  Manual = enum.auto()
```

구체적 메시에는 여기에 더해 정확한 좌표 등을 가진 물리적 장치 객체가 포함됩니다:

```{code-cell}
import numpy as np

class Mesh:
  devices: np.ndarray[jax.Device]
  axis_names: tuple[str, ...]
  axis_types: tuple[AxisType, ...]

  @property
  def axis_sizes(self) -> tuple[int, ...]:
    return self.devices.shape
```

프로그램의 최상위 수준(즉 `jit` 안이 아닌 곳)에서는 두 가지 방법으로 구체적 `Mesh`를 만들 수 있습니다. {class}`~jax.sharding.Mesh` 클래스 생성자를 직접 사용하면 장치 순서를 정확히 지정할 수 있고, 헬퍼 함수 `jax.make_mesh`를 사용하면 하드웨어 토폴로지를 고려해 장치 순서를 자동으로 선택합니다:

```{code-cell}
mesh = jax.make_mesh((4, 2), ('X', 'Y'))
print(mesh)
```

`jax.make_mesh`를 사용하면 모든 메시 축 타입의 기본값은 `AxisType.Explicit`입니다. 반면 `Mesh` 생성자의 기본값은 `AxisType.Auto`이므로 주의하세요. `Explicit`이 기본값이어야 마땅하지만, 역사적인 이유로 그렇게 되어 있고 바꾸기도 어렵습니다. `Mesh` 생성자를 직접 사용할 때는 `axis_types`를 명시적으로 전달하는 것이 좋습니다.

프로그램 곳곳에 `mesh`를 일일이 전달하지 않으려면 `jax.set_mesh`로 구체적 메시를 전역으로 설정하세요:

```{code-cell}
jax.set_mesh(mesh)
```

`with jax.set_mesh(mesh): ...`처럼 컨텍스트 매니저로 사용할 수도 있습니다. 최상위 수준에서만 `jax.get_mesh() -> jax.sharding.Mesh`로 구체적 메시를 조회할 수 있습니다.

`jit` 안에서는 추상 메시만 조회하고 바꿀 수 있습니다. 현재 추상 메시를 조회하려면 `jax.sharding.get_abstract_mesh() -> jax.sharding.AbstractMesh`를 사용하고, 컨텍스트 안에서 추상 메시를 바꾸려면 `with jax.sharding.use_abstract_mesh(m: AbstractMesh): ...`를 사용하세요. 축 크기, 축 이름, 축 타입은 바꿀 수 있지만 메시의 전체 크기(즉 축 크기의 곱)는 바뀌면 안 됩니다.

아직 샤딩을 설명하지 않았지만, `jax.jit` 안에서 추상 메시를 바꾸는 간단한 예제를 보겠습니다:

```{code-cell}
@jax.jit
def f(x):
  abstract_mesh = jax.sharding.AbstractMesh((8,), ('A',), (jax.sharding.AxisType.Explicit,))
  with jax.sharding.use_abstract_mesh(abstract_mesh):
    y = jax.reshard(x, jax.P('A', None))
    return y * 2

z = f(x)
print(jax.typeof(z))  # f32[8@A, 4]
```

## `Sharding`은 배열 값이 `Mesh`에 어떻게 배치되는지 나타냅니다

`jax.sharding.Sharding`은 분산 메모리 레이아웃, 즉 배열의 원소가 여러 장치의 물리적 메모리에 어떻게 저장되는지를 나타냅니다. 다시 말해 배열이 장치들에 어떻게 *샤딩*되었는지를 나타냅니다.

최상위 수준에서 모든 `jax.Array`에는 `Sharding`이 연결되어 있습니다. 위에서 메시를 설정했으므로 여기의 배열에는 `jax.NamedSharding`이 있습니다. 이는 구체적 `Mesh`와, 그 위에서의 레이아웃을 나타내는 `jax.sharding.PartitionSpec`(별칭은 `jax.P`)을 묶은 것입니다. ({doc}`placement`에서 보았듯이, 메시를 설정하지 않으면 배열의 샤딩은 `SingleDeviceSharding`이 됩니다.)

```{code-cell}
print(x.sharding)
jax.debug.visualize_array_sharding(x)
```

여기서 `PartitionSpec('X', 'Y')`는 배열 `x`의 첫 번째 축과 두 번째 축이 각각 메시 축 'X'와 'Y'에 걸쳐 샤딩되었음을 나타냅니다. 이것이 실제 물리적 저장 방식으로 어떻게 이어지는지는 `addressable_shards`로 확인할 수 있습니다:

```{code-cell}
for s in x.addressable_shards:
  print(s.device, s.data, sep='\n', end='\n\n')
```

`jax.device_put`(또는 `jax.reshard`)을 사용하면 같은 장치 메시에 샤딩되어 있지만 `jax.P`로 지정한 다른 레이아웃을 갖는 새 배열을 만들 수 있습니다. (`jax.device_put`은 런타임 수준의 API로 `jax.reshard`보다 기능이 많습니다.) 위에서 `jax.set_mesh`로 컨텍스트에 메시를 설정해 두었으므로 `jax.P` 인스턴스를 `jax.device_put`에 바로 전달할 수 있습니다:

```{code-cell}
y = jax.device_put(x, jax.P('Y', 'X'))
print(y.sharding)
jax.debug.visualize_array_sharding(y)
```

`jax.reshard`로도 같은 레이아웃 변경을 표현할 수 있으며, 최상위 수준에서든 `jax.jit` 안에서든 똑같이 동작합니다:

```{code-cell}
y = jax.reshard(x, jax.P('Y', 'X'))
print(y.sharding)
```

```{code-cell}
y = jax.device_put(x, jax.P('X', None))
print(y.sharding)
jax.debug.visualize_array_sharding(y)
```

여기서는 `jax.P('X', None)`에 메시 축 이름 'Y'가 없으므로 배열이 메시 축 'Y'에 걸쳐 복제됩니다. (뒤쪽에 오는 `None` 자리표시자는 줄여서 생략할 수 있으므로, 여기서 `P('X', None)`은 `P('X')`와 뜻이 같습니다. 하지만 명시해서 나쁠 것은 없습니다!)

```{code-cell}
for s in y.addressable_shards:
  print(s.device, s.data, sep='\n', end='\n\n')
```

`PartitionSpec` 안에 축 이름의 튜플을 쓰면 배열 축 하나를 여러 메시 축에 걸쳐 샤딩할 수 있습니다:

```{code-cell}
y = jax.device_put(x, jax.P(('X', 'Y')))
print(y.sharding)
jax.debug.visualize_array_sharding(y)
```

이처럼 배열의 데이터는 메시 축에 걸쳐 복제될 수도 있고, 배열 축 하나가 그 메시 축에 걸쳐 샤딩될 수도 있습니다. 그런데 한 가지 가능성이 더 있습니다. 배열이 메시 축에 대해 *리듀스되지 않은(unreduced)* 상태일 수도 있습니다:

```{code-cell}
y = jax.device_put(x, jax.P('X', None, unreduced={'Y'}))
print(y.sharding)
```

리듀스되지 않았다는 것은 논리적인 값이 그 축을 따라 물리적 샤드들의 값을 분산 합산한 결과와 같다는 뜻입니다:

```{code-cell}
for s in y.addressable_shards:
  print(s.device, s.data, sep='\n', end='\n\n')
```

리듀스되지 않은 상태는 분산 리덕션(reduction)을 뒤로 미룰 때 유용하며, 특히 자동 미분에서 그렇습니다. 자세한 내용은 {ref}`jax-301-sharding-ad`을 참고하세요.

배열마다 자신의 `Sharding` 인스턴스가 있고 `Sharding` 인스턴스마다 자신의 `Mesh` 인스턴스가 있으므로, 같은 스코프의 배열들이 서로 다른 메시에 연결될 수 있습니다. 예를 들어 컨텍스트의 메시를 쓰는 대신 완전한 `jax.NamedSharding` 인스턴스를 `jax.device_put`의 인자로 전달해 보겠습니다:

```{code-cell}
mesh2 = jax.make_mesh((8,), ('A',))
z = jax.device_put(x, jax.NamedSharding(mesh2, jax.P('A', None)))
print(z.sharding)
print(y.sharding)
```

지금까지 최상위 수준에서의 메시 형태, 축 이름, 샤딩을 살펴보았습니다. 이제 메시 축 타입을 알아보고 명시적 모드와 자동 모드가 어떻게 다른지 살펴보겠습니다.

## 명시적 샤딩 모드에서는 트레이싱 시점에 샤딩을 조회할 수 있습니다

명시적 샤딩 모드에서는 `jax.jit` 안에서도 언제나 `jax.typeof`로 샤딩을 조회할 수 있습니다:

```{code-cell}
print(jax.typeof(x).sharding)
```

```{code-cell}
jax.jit(lambda x: print(jax.typeof(x).sharding))(x)
```

이 모드를 "타입 속 샤딩(sharding in types)"이라고도 부릅니다.

출력되는 표현을 기준으로 하면 타입 언어는 대략 다음과 같습니다:

```
 <array_type> ::= <dtype>[<size_and_sharding>, ...]
 <size_and_sharding> ::= <size> | <size>@<MeshAxisName>
```

여기서 다음 규칙이 적용됩니다.
 * 스코프에 있는 MeshAxisName은 `jax.typeof(x).sharding.mesh`에 있는 이름들입니다
 * 각 MeshAxisName의 축 타입은 반드시 Explicit이어야 합니다
 * 각 MeshAxisName은 하나의 배열 타입에 최대 한 번만 나올 수 있습니다

JAX 타입에 연결된 이 샤딩은 연산을 거치며 전파됩니다. 예를 들면 다음과 같습니다:

```{code-cell}
x = jax.device_put(np.arange(4).reshape(4, 1), jax.P("X", None))
y = jax.device_put(np.arange(8).reshape(1, 8), jax.P(None, "Y"))

z = x + y

print(f"{jax.typeof(x)=!s}")
print(f"{jax.typeof(y)=!s}")
print(f"{jax.typeof(z)=!s}")
```

`jit` 안에서도 똑같이 타입을 조회할 수 있습니다:

```{code-cell}
@jax.jit
def add_arrays(x, y):
  z = x + y
  print(f"{jax.typeof(x)=!s}")
  print(f"{jax.typeof(y)=!s}")
  print(f"{jax.typeof(z)=!s}")
  return z

add_arrays(x, y)
```

입력과 출력의 샤딩이 주어지면 계산 자체는 장치들에 자동으로 분할됩니다. 필요한 통신 연산은 컴파일러가 삽입합니다. 예를 들면 다음과 같습니다:

```{code-cell}
x = jax.random.normal(jax.random.key(0), (8, 4),
                      out_sharding=jax.P('X', 'Y'))
print(jax.typeof(x))
```

```{code-cell}
y = x.sum(0)
print(jax.typeof(y))
```

여기서 컴파일러는 계산을 분할하면서 리덕션을 수행하는 통신 집합 연산을 자동으로 삽입합니다:

```{code-cell}
compile_txt = jax.jit(lambda x: x.sum(0)).lower(x).compile().as_text()
print('all-reduce(' in compile_txt)
```

### 결과 샤딩은 단순한 규칙을 따르며, 그렇지 못하면 오류를 내고 명시를 요구합니다

각 프리미티브 연산에는 입력 샤딩으로부터 결과의 샤딩을 정하는 샤딩 전파 규칙이 있습니다. 출력 샤딩이 명확하게 정해지지 않으면 오류가 발생합니다. 병렬화에 관한 중요한 결정을 숨겨서 무심코 놓치게 하는 대신 눈앞에 드러내려는 것입니다. 다시 말해 샤딩 전파 규칙은 임의로 고른 기본값으로 대체하기보다 오류를 내고 명시를 요구하는 쪽을 택합니다.

연산마다 자체 샤딩 전파 규칙을 구현할 수 있지만, 일반적인 패턴은 다음과 같습니다:
 1. 출력 배열의 각 축을 그에 대응하는 0개 이상의 입력 배열 축과 연결합니다.
 2. 그 입력 축들의 샤딩이 모두 같으면 출력 축도 똑같이 샤딩하고, 그렇지 않으면 오류를 냅니다(그리고 `out_sharding` 인자를 명시하도록 요구합니다).
 3. 이렇게 모든 출력 배열 축이 결정된 뒤, 출력 배열의 샤딩에 같은 메시 축이 두 번 이상 나오면 오류를 냅니다(그리고 `out_sharding`을 명시하도록 요구합니다).

규칙의 예를 몇 가지 들면 다음과 같습니다:
* `jnp.zeros`, `jnp.arange` 같은 입력이 없는(nullary) 연산: 이 연산들은 배열을 처음부터 새로 만들므로 전파할 입력 샤딩이 없습니다. `out_sharding` 키워드 인자로 재정의하지 않는 한 출력은 기본적으로 샤딩되지 않습니다.
* `sin`, `exp` 같은 원소별 단항 연산: 출력은 입력과 똑같이 샤딩됩니다.
* 이항 연산(`+`, `-`, `*` 등): "짝지어지는(zipped)" 차원의 축 샤딩은 서로 일치하거나 None이어야 합니다. "외적(outer product)" 차원(인자 하나에만 나타나는 차원)은 입력에서와 똑같이 샤딩됩니다. 결과에 어떤 메시 축이 두 번 이상 나오게 되면 오류입니다.

`jnp.dot`과 `jnp.einsum` 같은 축약(contraction) 연산에도 흥미로운 경우가 있습니다. 예를 들어 공유하는 축약 축의 샤딩이 서로 같은 `jnp.dot(x: f32[8,4@X], y:f32[4@X,16])`의 결과로는 다음이 모두 타당합니다:
* `f32[8,16]` (all-reduce 수행)
* `f32[8@X,16]` (첫 번째 축에 대한 reduce-scatter)
* `f32[8,16@X]` (두 번째 축에 대한 reduce-scatter)
* `f32[8,16]{U:X}` (통신 없음)

이런 경우 JAX는 하나를 자동으로 고르지 않고 오류를 내며, `jnp.dot(x, y, out_sharding=jax.P('X', None))`처럼 `out_sharding`을 제공하도록 요구합니다:

```{code-cell}
x = jax.device_put(jnp.arange(8 * 4.).reshape(8, 4), jax.P(None, 'X'))
y = jax.device_put(jnp.arange(4 * 16.).reshape(4, 16), jax.P('X', None))

try:
  jnp.dot(x, y)
except Exception as e:
  print("ERROR!")
  print(e)
```

```{code-cell}
z = jnp.dot(x, y, out_sharding=jax.P('X', None))

print(jax.typeof(z))
```

하지만 다른 `jnp.dot`의 경우에는 JAX가 통신을 자동으로 삽입하기도 합니다. 예를 들어 `jnp.dot(x:f32[8,4], y:f32[4@X,16])`의 결과는 `f32[8,16]`이며, 아마도 FSDP에서처럼 `y`에 all-gather를 수행해 얻을 것입니다.

### `@auto_axes`를 쓰면 데코레이트된 함수 안의 샤딩을 컴파일러가 선택합니다

일부 중간값의 샤딩을 직접 지정하지 않고 컴파일러가 자동으로 선택하게 하려면 `@auto_axes` 데코레이터를 사용하세요. 이 데코레이터 안에서는 `jax.typeof`로 샤딩을 조회할 수 없습니다. 더 정확히 말하면 `auto_axes`는 메시 축 타입의 일부 또는 전부를 `Auto`로 전환하며, `Auto` 메시 축은 배열 타입에 나타날 수 없습니다.

함수를 `@auto_axes`로 데코레이트하면 함수 시그니처에 `out_sharding` 인자가 추가되어, 호출하는 쪽에서 최종 출력 샤딩을 설정할 수 있습니다. 아니면 `@auto_axes(out_sharding=...)`로 데코레이트해 함수를 정의하는 곳에서 최종 출력 샤딩을 지정할 수도 있습니다.

예를 들어 메시 축이 `Explicit`일 때는 샤딩 전파 규칙에 따른 결과 샤딩이 모순되면 연산에서 오류가 발생합니다. (위에서 보았듯이 샤딩이 *서로 다른* 배열을 더하는 것 자체는 일반적으로 문제가 없습니다.) 다음 예제에서는 전파 결과 배열의 두 축에 모두 메시 축 `X`가 나오게 됩니다:

```{code-cell}
from jax.sharding import auto_axes, explicit_axes

x = jax.device_put(np.arange(16).reshape(4, 4), jax.P("X", None))
y = jax.device_put(np.arange(16).reshape(4, 4), jax.P(None, "X"))

try:
  x + y
except Exception as e:
  print("ERROR!")
  print(e)
```

결과의 샤딩만 지정하고 나머지는 컴파일러에 맡기려면 `auto_axes`를 사용하세요:

```{code-cell}
@auto_axes
def add2(x, y):
  print("We're in auto-sharding mode here. This is the current mesh:\n"
        f"{jax.sharding.get_abstract_mesh()}")
  return x + y

result = add2(x, y, out_sharding=jax.P("X", None))
print(f"Result type: {jax.typeof(result)}")
```

이처럼 `auto_axes`를 사용하면 어떤 연산의 조합에든 `out_sharding` 인자를 추가할 수 있습니다.

`auto_axes`로 데코레이트한 함수는 컨텍스트 메시의 축 타입이 `Explicit`이나 `Auto`일 때 호출할 수 있지만, 하나라도 `Manual`이면 호출할 수 없습니다. 기본적으로 모든 메시 축 타입을 `Auto`로 전환하며, 일부만 전환하려면 `axes=...`를 사용하세요.

## 자동 샤딩 모드에서는 컴파일 중에 샤딩이 자동으로 결정됩니다

`auto_axes` 데코레이터는 메시 축 타입을 `Explicit`에서 `Auto`로 일시적으로 전환할 때 유용합니다. 이와 달리 최상위 수준 등에서 처음부터 축 타입이 `Auto`인 `Mesh`를 만들 수도 있습니다:

```{code-cell}
Auto = jax.sharding.AxisType.Auto
auto_mesh = jax.make_mesh((4, 2), ('X', 'Y'), (Auto, Auto))
jax.set_mesh(auto_mesh)

x = jax.device_put(jnp.arange(8 * 4. ).reshape(8, 4 ), jax.P(None, 'X'))
y = jax.device_put(jnp.arange(4 * 16.).reshape(4, 16), jax.P('X', None))

z = jnp.dot(x, y)  # 오류가 아닙니다!
```

오류가 나는 대신 컴파일러가 결과의 샤딩을 결정했습니다!

```{code-cell}
print(z.sharding)  # 최상위 수준에서만(즉 `jit` 밖에서만) 동작합니다
```

최상위 수준에서 `Auto` 메시 축을 사용하든 `auto_axes` 데코레이터를 사용하든, `jax.lax.with_sharding_constraint`로 중간값을 어떻게 샤딩할지 컴파일러에 힌트를 줄 수 있습니다:

```{code-cell}
@jax.jit
def f(x, y):
  z = jnp.dot(x, y)
  z = jax.lax.with_sharding_constraint(z, jax.P('X', None))
  return z

z = f(x, y)
print(z.sharding)
```

`Explicit` 모드의 축에 `jax.lax.with_sharding_constraint`를 호출해도 됩니다. `Explicit` 메시 축에 대해서는 인자의 샤딩이 지정한 샤딩과 일치하는지 확인하는 단언(assertion)처럼 동작합니다.

`@explicit_axes` 데코레이터를 사용하면 메시 축 타입을 국소적으로 `Explicit`으로 전환할 수 있습니다:

```{code-cell}
@explicit_axes
def explicit_g(y):
  print(f'mesh inside g: {jax.sharding.get_abstract_mesh()}')
  print(f'y.sharding inside g: {jax.typeof(y) = }')
  z = y * 2
  print(f'z.sharding inside g: {jax.typeof(z) = }', end='\n\n')
  return z

@jax.jit
def f(arr1):
  print(f'mesh inside f: {jax.sharding.get_abstract_mesh()}', end='\n\n')
  x = jnp.sin(arr1)
  z = explicit_g(x, in_sharding=jax.P("X", "Y"))
  return z + 1

x = jax.device_put(np.arange(16).reshape(4, 4), jax.P("X", "Y"))
f(x)
```

이 데코레이터는 `auto_axes`와 일종의 쌍대 관계로, `out_sharding`이 아니라 `in_sharding`을 지정합니다.

### 구체적 배열의 샤딩에는 `Auto` 메시 축이 나올 수 있습니다

구체적인 `jax.Array`의 샤딩은 `x.sharding`으로 조회할 수 있습니다. 이는 최상위 수준에서만 가능합니다. 그 결과가 값의 타입에 연결된 샤딩인 `jax.typeof(x).sharding`과 같으리라 기대할 수도 있지만, 그렇지 않을 수 있습니다! 구체적 배열의 샤딩 `x.sharding`은 `Explicit` 메시 축과 `Auto` 메시 축 모두에 대한 샤딩, 즉 컴파일러가 최종적으로 선택한 샤딩을 나타냅니다. 타입으로 지정된 샤딩 `jax.typeof(x).sharding`은 `Explicit` 메시 축에 대한 샤딩만 나타냅니다. `Auto` 축은 컴파일러의 소관이므로 의도적으로 타입에서 숨겨져 있습니다. 구체적 배열의 샤딩은 타입으로 지정된 샤딩과 모순되지 않으면서 더 구체적인 것이라고 생각하면 됩니다. 예를 들면 다음과 같습니다:

```{code-cell}
jax.set_mesh(jax.make_mesh((4, 2), ('X', 'Y')))  # 명시적 모드

def compare_shardings(x):
  print(f"=== with mesh: {jax.sharding.get_abstract_mesh()} ===")
  print(f"Concrete value sharding: {x.sharding.spec}")
  print(f"Type-specified sharding: {jax.typeof(x).sharding.spec}\n")

my_array = jnp.sin(jax.device_put(np.arange(8), jax.P("X")))
compare_shardings(my_array)

@auto_axes
def check_in_auto_context(x):
  compare_shardings(x)
  return x

check_in_auto_context(my_array, out_sharding=jax.P("X"))
```

현재 메시 컨텍스트가 전부 `Explicit`인 최상위 수준에서는 구체적 배열의 샤딩과 타입으로 지정된 샤딩이 일치합니다.

하지만 `auto_axes` 데코레이터 안에서는 메시 컨텍스트가 전부 `Auto`이므로 두 샤딩이 서로 다릅니다. 타입으로 지정된 샤딩은 `P(None)`이고 구체적 배열의 샤딩은 `P("X")`입니다(무엇이든 될 수 있습니다! 컴파일러가 정하기 나름입니다).

## 수동 모드에서는 데이터를 장치별 관점으로 보며 집합 연산을 명시적으로 작성합니다

`jax.shard_map`을 사용하면 메시 축 타입이 `Manual`로 설정됩니다:

```{code-cell}
mesh = jax.make_mesh((4, 2), ('X', 'Y'))
jax.set_mesh(mesh)

x = jax.device_put(jnp.arange(8 * 4. ).reshape(8, 4 ), jax.P(None, 'X'))
y = jax.device_put(jnp.arange(4 * 16.).reshape(4, 16), jax.P('X', None))

@jax.shard_map(out_specs=jax.P('X', None))
def matmul(x_shard, y_shard):
  z_summand = jnp.dot(x_shard, y_shard)
  return jax.lax.psum_scatter(z_summand, 'X', tiled=True)

z = matmul(x, y)
print(jax.typeof(z))

z_ref = jnp.dot(x, y, out_sharding=jax.P('X', None))
print(jnp.allclose(z_ref, z))
```

자세한 내용은 {doc}`shard-map` 튜토리얼을 참고하세요.

## 장치 로컬 레이아웃

샤딩은 "배열의 값은 어디에 있는가?"라는 질문에 장치 규모에서 답합니다. 즉 값이 여러 메모리에 *걸쳐* 어떻게 분산되는지를 나타냅니다. 그 메모리 중 하나를 확대해 보면 한 단계 아래에서 같은 질문이 다시 나옵니다. 해당 샤드의 값은 그 메모리 *안에서* 어떻게 배열되어 있을까요? 예를 들어 행 우선(row-major)일까요, 열 우선(column-major)일까요? 이것이 배열의 장치 로컬 **레이아웃**입니다. 샤딩은 분산된 레이아웃이며 JAX의 API에도 이 점이 반영되어 있습니다. 샤딩을 받는 인자 자리에는 레이아웃과 샤딩의 쌍도 전달할 수 있습니다. 관련 타입은 `jax.experimental.layout` 패키지가 제공합니다.

* **레이아웃(Layout)**: 배열의 값이 저장된 각 메모리(예: 장치 하나의 메모리) 안에서 어떻게 배치되는지를 나타냅니다. 레이아웃은 보통 배열 차원을 minor에서 major 순서로 나열해 지정합니다.
* **샤딩(Sharding)**: 배열의 값이 여러 장치의 메모리 같은 서로 다른 메모리 공간에 *걸쳐* 어떻게 분산되는지를 나타냅니다.
* **포맷(Format)**: **레이아웃**과 **샤딩**의 쌍으로, 배열이 메모리에 배치된 모습을 온전히 나타냅니다.

배열 레이아웃을 제어할 때는 두 가지 Python 타입을 사용합니다:

* `Layout` 클래스는 배열의 메모리 내 레이아웃을 정의하며, 주요 속성은 다음과 같습니다:

  * `major_to_minor`: 메모리에서의 차원 순서를 지정하는 정수 튜플입니다. 예를 들어 2차원 배열에서 `(0, 1)`은 행 우선 레이아웃을, `(1, 0)`은 열 우선 레이아웃을 나타냅니다.

  * `AUTO`: 특별한 정적 센티널 객체입니다. `jax.jit`과 함께 사용하면 컴파일된 함수의 입력 또는 출력 배열에 알맞은 레이아웃을 컴파일러가 자동으로 결정하도록 요청합니다.

* `Format` 클래스는 `Layout`과 `Sharding`을 함께 담으며, 지정하지 않은 쪽은 기본값을 갖습니다. (레이아웃을 명시적으로 지정하면 샤딩도 반드시 지정해야 합니다.)

`jax.jit`과 `jax.device_put` 같은 JAX API 함수는 샤딩을 제어하는 `Sharding`을 받으며, 레이아웃까지 제어하려면 `Format`을 받습니다. `Layout` 인스턴스를 직접 받는 경우는 거의 없습니다.

```{note}
이 절의 예제는 가속기 플랫폼에서 얻은 출력과 함께 제시합니다. 컴파일러의 레이아웃 선택은 플랫폼에 따라 다르므로(예를 들어 CPU에서는 현재 XLA가 일괄적으로 행 우선 레이아웃을 선택합니다), 이 코드들은 이 문서에서 직접 실행한 것이 아니라 설명을 위한 것입니다. `jax.experimental.layout` API 역시 아직 실험적이며 바뀔 수 있습니다.
```

### 레이아웃 지정하고 읽기

`jax.jit`의 `in_shardings`와 `out_shardings` 인자에 샤딩 대신 `Format` 객체를 전달하면 컴파일러의 레이아웃 결정을 유도할 수 있습니다. 마찬가지로 `jax.device_put`에 `Sharding` 대신 `Format`을 전달하면 결과 배열의 레이아웃을 제어할 수 있습니다.

명시적 레이아웃과 자동 레이아웃(`Layout.AUTO`)을 모두 사용하는 예제를 살펴보겠습니다. 컴파일된 함수 `init_fn`과 `apply_fn`이 있다고 합시다. `init_fn`은 한 번 정도만 호출되지만 `apply_fn`은 `init_fn`의 출력에 대해 여러 번 호출될 것으로 예상되어, `apply_fn`의 성능이 훨씬 중요하다고 하겠습니다. 이때는 컴파일러가 `apply_fn`에 알맞은 레이아웃을 선택하게 하고, `init_fn`은 그 레이아웃의 배열을 만들도록 제약하면 좋습니다. 방법은 다음과 같습니다:

```python
import jax, jax.numpy as jnp
from jax.experimental.layout import Layout, Format
from jax.sharding import SingleDeviceSharding
import numpy as np

def init_fn(x, y):
  return x * 2, y * 3

def apply_fn(x, y):
  return x[0, :], y[:, 0]
```

`apply_fn`은 두 번째 인자 `y`에서 열 하나를 연속으로 읽으므로, 이 인자를 (열이 연속으로 저장되는) 열 우선 순서로 배치하는 것이 합리적입니다. `Layout.AUTO`를 사용하면 컴파일러에 알맞은 입력 레이아웃을 추론하도록 요청할 수 있으며, 실제로 두 번째 인자를 열 우선 레이아웃으로 요청하는 것을 확인할 수 있습니다:

```python
shape = (4 * 128, 8 * 128)
duck = jax.ShapeDtypeStruct(shape, jnp.float32)

# 레이아웃을 자동으로 추론하면서 `apply` 함수를 컴파일합니다
apply_exe = jax.jit(
    apply_fn,
    in_shardings=Format(Layout.AUTO),
    out_shardings=Format(Layout.AUTO),
).trace(duck, duck).lower().compile()

# 추론된 입력 레이아웃을 읽어 옵니다
arg_formats, kwarg_formats = apply_exe.input_formats
assert len(kwarg_formats) == 0
assert arg_formats[0].layout.major_to_minor == (0, 1)
assert arg_formats[1].layout.major_to_minor == (1, 0)
```

그런 다음 출력이 이 레이아웃과 명시적으로 일치하도록 `init_fn`을 컴파일합니다:

```python
init_exe = jax.jit(init_fn, out_shardings=arg_formats).trace(
    duck, duck).lower().compile()

assert init_exe.output_formats == arg_formats
```

마지막으로, 컴파일된 `apply_fn`을 레이아웃이 서로 다른 입력 배열로 호출하면 어떻게 동작하는지 살펴보겠습니다. 동작은 입력이 커밋되었는지({doc}`placement` 참고)에 따라 달라집니다. 아래 테스트에서 볼 수 있듯이, 인자 배열이 커밋되어 있으면 미리 컴파일된 `apply_fn`은 위에서 컴파일러가 결정한 레이아웃과 일치하기를 요구합니다. 반면 커밋되지 않은 배열은 (물론 추론된 레이아웃을 포함해) 어떤 레이아웃이든 받아들입니다. 이 경우 컴파일된 계산을 호출하기 전에 배열의 레이아웃이 다시 조정될 수 있습니다.

```python
def test(x, y, msg):
  print(f'-- {msg}:')
  print('x major_to_minor =', x.format.layout.major_to_minor)
  print('y major_to_minor =', y.format.layout.major_to_minor)
  try:
    apply_exe(x, y)
    print('-> `apply` called successfully')
  except ValueError as e:
    assert 'does not match' in str(e)
    print('-> error: mismatched input layouts')
  print()

dev = jax.devices()[0]

x1 = y1 = jnp.ones(shape)
test(x1, y1, 'uncommitted with mismatched layout')

x2, y2 = init_exe(x1, y1)
test(x2, y2, 'uncommitted with matching layout')

x3 = jnp.ones(shape)
y3 = jax.device_put(np.ones(shape), Format(Layout(major_to_minor=(1, 0)),
                                           SingleDeviceSharding(dev)))
test(x3, y3, 'committed with matching layout')

x4 = jnp.ones(shape)
y4 = jax.device_put(np.ones(shape), Format(Layout(major_to_minor=(0, 1)),
                                           SingleDeviceSharding(dev)))
test(x4, y4, 'committed with mismatched layout')
```

```text
-- uncommitted with mismatched layout:
x major_to_minor = (0, 1)
y major_to_minor = (0, 1)
-> `apply` called successfully

-- uncommitted with matching layout:
x major_to_minor = (0, 1)
y major_to_minor = (1, 0)
-> `apply` called successfully

-- committed with matching layout:
x major_to_minor = (0, 1)
y major_to_minor = (1, 0)
-> `apply` called successfully

-- committed with mismatched layout:
x major_to_minor = (0, 1)
y major_to_minor = (0, 1)
-> error: mismatched input layouts
```

### 중간값의 레이아웃 제약하기

`with_layout_constraint`를 사용하면 `jit`이 적용된 함수 안의 중간값에도 특정 레이아웃을 강제할 수 있습니다:

```python
from jax.experimental.layout import with_layout_constraint

@jax.jit
def f(x):
  y = x.T
  # `y`에 특정 레이아웃을 강제합니다
  y = with_layout_constraint(y, Layout(major_to_minor=(0, 1)))
  return y * 2
```

이는 `jax.lax.with_sharding_constraint`와 비슷하지만, 샤딩이 아니라 레이아웃을 제약합니다.

## 다음 단계

다음 문서인 {doc}`shard-map`는 수동 모드의 전체 튜토리얼입니다. 계산과 통신의 분할 방식을 완전히 제어할 수 있도록, 명시적 집합 연산을 사용해 장치별로 프로그래밍하는 방법을 다룹니다. 위에서 소개한 *리듀스되지 않은* 샤딩을 비롯해 샤딩이 자동 미분과 어떻게 상호작용하는지는 고급 자동 미분 문서의 {ref}`jax-301-sharding-ad`을 참고하세요.
