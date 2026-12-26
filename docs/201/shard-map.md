---
jupytext:
  cell_metadata_filter: -all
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

(jax-201-shard-map)=
# `shard_map`을 사용한 수동 병렬화

<!--* freshness: { reviewed: '2026-07-10' } *-->

## 개요

`shard_map`은 데이터의 샤드에 함수를 매핑하는 단일 프로그램 다중 데이터(SPMD) 방식의 다중 장치 병렬화 API입니다. 매핑된 각각의 함수 적용, 즉 *인스턴스*는 명시적인 집합 통신 연산을 통해 서로 통신합니다.

`shard_map`은 `jit`에 내장된 컴파일러 기반 자동 병렬화를 보완하며, 둘을 조합해 사용할 수도 있습니다. `jit`을 사용하면 단일 장치용인 것처럼 코드를 작성하고, [컴파일러가 계산을 여러 장치에 자동으로 분할](sharding.md)하면서 장치별 코드와 집합 통신을 내부에서 생성합니다. `shard_map`을 사용하면 직접 제어권을 쥐고, 분할된 코드와 명시적인 집합 연산(collective)을 직접 작성합니다. 두 방식을 조금씩 섞을 수도 있습니다. 장치 그룹 사이는 수동으로 제어하고, 그룹 안의 장치 분할은 컴파일러에 맡기는 식입니다. 두 접근 방식은 필요에 따라 자유롭게 섞고, 맞추고, 합성할 수 있습니다.

이 튜토리얼을 읽으면 `shard_map`으로 다중 장치 코드를 완전히 제어하는 방법을 배우게 됩니다. `jax.jit`의 자동 병렬화, `jax.grad`의 자동 미분과 어떻게 조합되는지 자세히 살펴보고, 신경망 병렬화 전략의 기본적인 예제도 몇 가지 소개합니다.

이 튜토리얼에서는 장치 8개를 사용하며, 여기서는 CPU로 시뮬레이션합니다:

```{code-cell}
import jax

jax.config.update('jax_num_cpu_devices', 8)  # CPU 장치 8개를 사용합니다
```

### 그럼 `shard_map`을 만나 봅시다!

다음은 간단한 예제입니다:

```{code-cell}
from functools import partial

import jax
import jax.numpy as jnp

Explicit = jax.sharding.AxisType.Explicit
Auto = jax.sharding.AxisType.Auto
```

```{code-cell}
mesh = jax.make_mesh((4, 2), ('x', 'y'))
jax.set_mesh(mesh)

a = jax.device_put(jnp.arange( 8 * 16.).reshape(8, 16), jax.P('x', 'y'))
b = jax.device_put(jnp.arange(16 *  4.).reshape(16, 4), jax.P('y', None))

@jax.shard_map(in_specs=(jax.P('x', 'y'), jax.P('y', None)), out_specs=jax.P('x', None))
def matmul_basic(a_block, b_block):
  # a_block: f32[2, 8]
  # b_block: f32[8, 4]
  c_partialsum = jnp.dot(a_block, b_block)
  c_block = jax.lax.psum(c_partialsum, 'y')
  # c_block: f32[2, 4]
  return c_block

c = matmul_basic(a, b)   # c: f32[8, 4]
```

이 함수는 로컬 블록 행렬 곱셈을 수행한 뒤 집합 합산 연산을 수행하여 행렬 곱셈을 병렬로 계산합니다. 결과가 올바른지 확인할 수 있습니다:

```{code-cell}
from jax.tree_util import tree_map, tree_all

def allclose(a, b):
  return tree_all(tree_map(partial(jnp.allclose, atol=1e-2, rtol=1e-2), a, b))

allclose(c, jnp.dot(a, b, out_sharding=jax.P('x', None)))
```

결과는 행을 따라 샤딩되어 있습니다:

```{code-cell}
jax.debug.visualize_array_sharding(c)
```

크게 보면 `shard_map`은 배열 데이터의 조각에 함수를 매핑한다는 점에서 `vmap`과 비슷하지만, 다음 사항에 주목하세요.
* `shard_map`은 입력을 블록으로 자르고(출력은 결과 블록을 이어 붙여 만듭니다) 랭크를 그대로 유지하는 반면, `vmap`은 축 하나를 매핑해 없애므로 랭크를 줄입니다.
* 메시(여기서는 `jax.set_mesh`로 설정)를 사용하면 계산과 결과를 어느 장치에 배치할지 정밀하게 제어할 수 있습니다.
* 여러 데이터 축에 걸쳐 한꺼번에 매핑하고, 집합 연산에 사용할 여러 축 이름을 설정합니다(여기서는 `'x'`와 `'y'` 둘 다).
* 아직 `jax.jit`을 사용하지 않으므로 모든 것이 즉시 계산되며, 디버깅을 위해 중간값을 `print`할 수도 있습니다.

위 코드는 다음의 `jax.jit` 자동 병렬화 코드와 같은 계산을 수행합니다:

```{code-cell}
a = jax.device_put(a, jax.P('x', 'y'))
b = jax.device_put(b, jax.P('y', None))

@jax.jit
def matmul_reference(a, b):
  return jnp.dot(a, b, out_sharding=jax.P('x', None))

c_ref = matmul_reference(a, b)
allclose(c_ref, jnp.dot(a, b, out_sharding=jax.P('x', None)))
```

`shard_map`은 메시와 `in_specs`에 따라 입력에 `device_put`이나 `with_sharding_constraint`를 수행한다고 볼 수 있으므로, `matmul_basic`이 다루는 블록은 `matmul_reference`의 블록과 같습니다:

```{code-cell}
print('a blocks:'); jax.debug.visualize_array_sharding(a)
print('b blocks:'); jax.debug.visualize_array_sharding(b)
print('c blocks:'); jax.debug.visualize_array_sharding(c)
```

### 천천히, 기초부터 시작합시다!

#### 랭크를 줄이는 맵과 랭크를 유지하는 맵

`vmap`은 각 배열 입력을 한 축을 따라 풀어내고(예: 2차원 행렬을 1차원 행들로 풀기), 각 조각에 본문 함수를 적용한 뒤, 결과를 다시 쌓는 것으로 생각할 수 있습니다. 적어도 집합 연산이 관여하지 않을 때는 그렇습니다:

```{code-cell}
def check_vmap(f, xs):
  ans = jax.vmap(f, in_axes=(0,), out_axes=0)(xs)
  expected = jnp.stack([f(x) for x in xs])  # vmap의 기준 의미론
  print(allclose(ans, expected))

check_vmap(lambda x: x @ x, jnp.arange(12).reshape(4, 3))
```

예를 들어 `xs`의 형태가 `f32[8,5]`라면 각 `x`의 형태는 `f32[5]`이고, 각 `f(x)`의 형태가 `f32[3,7]`이라면 최종적으로 쌓은 결과 `vmap(f)(xs)`의 형태는 `f32[8,3,7]`이 됩니다. 즉 본문 함수 `f`를 적용할 때마다 `vmap(f)`의 대응하는 인자보다 축이 하나 적은 입력을 인자로 받습니다. 이를 입력을 풀고 출력을 쌓는 *랭크를 줄이는 맵*이라고 할 수 있습니다.

`f`의 논리적 적용 횟수, 즉 `f`의 *인스턴스* 수는 매핑하는 입력 축의 크기로 결정됩니다. 예를 들어 크기가 8인 입력 축에 걸쳐 매핑하면, 의미론적으로 함수가 논리적으로 8번 적용됩니다.

반면 `shard_map`은 이렇게 랭크를 줄이지 않습니다. 대신 입력 축을 따라 블록으로 자르고(즉 "이어 붙이기를 되돌리고(unconcatenate)"), 본문 함수를 적용한 뒤, 결과를 다시 이어 붙이는 것으로 생각할 수 있습니다(역시 집합 연산이 관여하지 않을 때의 이야기입니다):

```{code-cell}
import numpy as np
mesh = jax.make_mesh((4,), ('i',), (Auto,))  # mesh.shape['i'] = 4
jax.set_mesh(mesh)

def check_shmap(f, y):
  ans = jax.shard_map(f, in_specs=jax.P('i'), out_specs=jax.P('i'))(y)
  expected = jnp.concatenate([f(y_blk) for y_blk in jnp.split(y, mesh.shape['i'])])
  print(allclose(ans, expected))

check_shmap(lambda x: x.T @ x, jnp.arange(32).reshape(8, 4))
```

`jnp.split`은 입력을 랭크가 같고 크기가 균일한 블록으로 자른다는 점을 떠올려 보세요. 따라서 위 예제에서 `y`의 형태가 `f32[8,5]`라면 각 `y_blk`의 형태는 `f32[2,5]`이고, 각 `f(y_blk)`의 형태가 `f32[3,7]`이라면 최종적으로 이어 붙인 결과 `shard_map(f, ...)(y)`의 형태는 `f32[12,7]`이 됩니다. 즉 `shard_map`은 입력의 *샤드*, 다시 말해 블록에 걸쳐 매핑합니다. 이를 입력을 자르고 출력을 이어 붙이는 *랭크를 유지하는 맵*이라고 할 수 있습니다.

`f`의 논리적 적용 횟수는 입력 축의 크기가 아니라 메시의 크기로 결정됩니다. 예를 들어 전체 크기가 4인(즉 장치 4개에 걸친) 메시가 있으면, 의미론적으로 함수가 논리적으로 4번 적용되며, 각각은 이를 물리적으로 계산하는 장치 4개에 대응합니다.

#### `in_specs`로 각 입력이 분할(unconcatenate)되고 타일링되는 방식 제어하기

각 `in_specs`는 `PartitionSpec`을 사용해 대응하는 입력 배열의 일부 축을 이름으로 메시 축과 연결하며, 그 입력을 본문 함수가 적용될 블록으로 어떻게 분할할지(즉 이어 붙이기를 어떻게 되돌릴지) 나타냅니다. 이 연결이 샤드의 크기를 결정합니다. 입력 축이 메시 축과 연결되면, 입력은 그 논리 축을 따라 해당 메시 축의 크기와 같은 수의 조각으로 분할됩니다. (해당 메시 축의 크기가 입력 배열 축의 크기를 나누어떨어지게 하지 못하면 오류입니다.) 입력의 pspec이 어떤 메시 축 이름을 언급하지 않으면 그 메시 축에 걸쳐서는 분할되지 않습니다. 예를 들면 다음과 같습니다:

```{code-cell}
mesh = jax.make_mesh((4, 2), ('i', 'j'))
jax.set_mesh(mesh)

@jax.shard_map(in_specs=jax.P('i', None), out_specs=jax.P('i', 'j'))
def f1(x_block):
  print(x_block.shape)  # (3, 12)를 출력합니다
  return x_block

x1 = jax.device_put(jnp.arange(12 * 12).reshape(12, 12), jax.P('i', None))
y = f1(x1)
```

여기서 입력 pspec은 메시 축 이름 `'j'`를 언급하지 않았으므로, 어떤 입력 배열 축도 그 메시 축에 걸쳐 분할되지 않습니다. 마찬가지로 입력 배열의 두 번째 축은 어떤 메시 축과도 연결되지 않았으므로(따라서 분할되지 않았으므로), `f1`을 적용할 때는 그 축을 따라 입력 전체를 보게 됩니다.

입력 pspec에서 언급되지 않은 메시 축이 있으면, 모든 메시 축을 언급하는 대신 호출하는 쪽에서 `jnp.tile`을 수행하는 덜 효율적인 프로그램으로 언제든 다시 쓸 수 있습니다. 예를 들면 다음과 같습니다:

```{code-cell}
@jax.shard_map(in_specs=jax.P('i', 'j'), out_specs=jax.P('i', 'j'))
def f2(x_block):
  print(x_block.shape)
  return x_block

x = jnp.arange(12 * 12).reshape(12, 12)
x_ = jnp.tile(x, (1, mesh.shape['j']))  # x_의 형태는 (12, 24)입니다
x_ = jax.device_put(x_, jax.P('i', 'j'))
y = f2(x_)  # (3,12)를 출력하며, f1(x) == f2(x_)입니다
```

다시 말해, 각 입력 pspec은 각 메시 축 이름을 정확히 한 번씩 언급해야 하는 것이 아니라 0번 또는 1번 언급할 수 있으므로, `shard_map`의 입력에는 `jnp.split`뿐 아니라 `jnp.tile`도 내장되어 있다고 할 수 있습니다. 적어도 논리적으로는 그렇습니다(인자의 물리적 샤딩 레이아웃에 따라서는 타일링을 물리적으로 수행할 필요가 없을 수도 있습니다). 사용할 타일링은 유일하지 않습니다. 첫 번째 축을 따라 타일링하고 pspec `jax.P(('j', 'i'), None)`을 사용할 수도 있었습니다.

각 장치에 적절한 데이터의 복사본이 있어야 하므로, 입력에서는 물리적인 데이터 이동이 일어날 수 있습니다.

#### `out_specs`로 이어 붙이기, 블록 전치, 타일링 해제를 통해 각 출력이 조립되는 방식 제어하기

입력 쪽과 마찬가지로, 각 `out_specs`는 대응하는 출력 배열의 일부 축을 이름으로 메시 축과 연결하며, 출력 블록(본문 함수의 적용마다 하나, 다시 말해 물리적 장치마다 하나)을 어떻게 다시 조립해 최종 출력 값을 만들지 나타냅니다. 예를 들어 위의 `f1`과 `f2` 예제에서 `out_specs`는 두 축 모두를 따라 블록 결과를 이어 붙여 최종 출력을 만들라는 뜻이며, 두 경우 모두 형태가 `(12, 24)`인 배열 `y`가 나옵니다. (본문 함수의 출력 형태, 즉 출력 블록의 형태가 대응하는 출력 pspec이 기술하는 이어 붙이기를 하기에 랭크가 너무 작으면 오류입니다.)

출력 pspec에서 메시 축 이름을 언급하지 않으면 타일링 해제(un-tiling)를 나타냅니다. 사용자가 어떤 메시 축 이름을 언급하지 않은 출력 pspec을 작성한다면, 그 메시 축을 따라 출력 블록이 모두 같다고 약속하는 것입니다. 따라서 (그 메시 축을 따라 모든 블록을 이어 붙이는 대신) 그 축에서 블록 하나만 출력에 사용됩니다. 예를 들어 같은 형태의 메시를 사용해 보겠습니다(`shard_map` 본문에서 배열을 클로저로 캡처하는 기능이 `Explicit` 축에는 아직 구현되지 않았으므로 `Auto` 축을 사용합니다):

```{code-cell}
auto_mesh = jax.make_mesh((4, 2), ('i', 'j'), (Auto, Auto))
with jax.set_mesh(auto_mesh):
  x = jnp.array([[3.]])

  z = jax.shard_map(lambda: x, in_specs=(), out_specs=jax.P('i', 'j'))()
  print(z)  # jnp.tile(x, (4, 2))와 같은 결과를 출력합니다

  z = jax.shard_map(lambda: x, in_specs=(), out_specs=jax.P('i', None))()
  print(z)  # jnp.tile(x, (4, 1))과 같은 결과를 출력합니다

  z = jax.shard_map(lambda: x, in_specs=(), out_specs=jax.P(None, None))()
  print(z)  # jnp.tile(x, (1, 1)), 즉 x와 같은 결과를 출력합니다
```

본문 함수가 배열 값을 클로저로 캡처하는 것은, 그 값을 입력 pspec이 `jax.P(None, None)`인 인자로 전달하는 것과 같습니다. 앞의 예제들과 더 비슷한 또 다른 예를 보겠습니다:

```{code-cell}
@jax.shard_map(in_specs=jax.P('i', 'j'), out_specs=jax.P('i', None))
def f3(x_block):
  return jax.lax.psum(x_block, 'j')

x = jax.device_put(jnp.arange(12 * 12).reshape(12, 12), jax.P('i', 'j'))
y3 = f3(x)
print(y3.shape)
```

결과의 두 번째 축 크기는 6으로, 입력의 두 번째 축 크기의 절반입니다. 이 경우 출력 pspec에서 메시 축 이름 `'j'`를 언급하지 않아 표현한 타일링 해제가 안전한 이유는, 집합 연산 `psum`이 해당 메시 축을 따라 각 출력 블록이 같도록 보장하기 때문입니다. 다음은 출력 pspec에서 언급하는 메시 축을 바꿔 본 예제 두 개입니다:

```{code-cell}
@jax.shard_map(in_specs=jax.P('i', 'j'), out_specs=jax.P(None, 'j'))
def f4(x_block):
  return jax.lax.psum(x_block, 'i')

x = jax.device_put(jnp.arange(12 * 12).reshape(12, 12), jax.P('i', 'j'))
y4 = f4(x)
print(y4.shape)  # (3,12)


@jax.shard_map(in_specs=jax.P('i', 'j'), out_specs=jax.P(None, None))
def f5(x_block):
  return jax.lax.psum(x_block, ('i', 'j'))

y5 = f5(x)
print(y5.shape)  # (3,6)
```

물리적인 측면에서 보면, 출력 pspec에서 메시 축 이름을 언급하지 않으면 출력 장치 버퍼로부터 그 메시 축을 따라 복제된 레이아웃을 가진 `Array`가 조립됩니다.

타일링을 해제할 메시 축을 따라 출력 블록이 실제로 같은지, 다시 말해 대응하는 물리적 버퍼의 값이 같아서 하나의 논리 배열에 대한 복제된 레이아웃으로 해석할 수 있는지는 런타임에 검사하지 않습니다. 하지만 `shard_map`은 다음에 설명할 정적 검사를 제공하며, 잘못되었을 가능성이 있는 모든 프로그램에 대해 오류를 발생시킵니다.

`out_specs`는 메시 축 이름을 0번 또는 1번 언급할 수 있고 어떤 순서로든 언급할 수 있으므로, `shard_map`의 출력에는 `jnp.concatenate`뿐 아니라 *타일링 해제*와 *블록 전치*도 내장되어 있다고 할 수 있습니다.

출력에서는 출력 pspec이 무엇이든 물리적인 데이터 이동이 일어날 수 없습니다. `out_specs`는 블록 출력을 `Array`로 어떻게 조립할지, 물리적으로는 여러 장치에 걸친 버퍼를 하나의 논리적 `Array`의 물리적 레이아웃으로 어떻게 해석할지를 나타낼 뿐입니다.

#### 수동 메시 축에 대한 값의 변동 추적과 `check_vma=True`

`shard_map` 안에서 값은 함수 인스턴스마다 다를 수도 있고 같을 수도 있습니다. 예를 들어 `in_specs`로 인자를 메시 축에 걸쳐 분할하면, 그 메시 축을 따라 각 함수 인스턴스는 서로 다른 값을 받습니다:

```{code-cell}
mesh = jax.make_mesh((2,), ('i',))
jax.set_mesh(mesh)

@jax.shard_map(in_specs=jax.P('i'), out_specs=jax.P('i'))
def f(x):
  print(x)
  return 2 * x

x = jax.device_put(jnp.arange(6.), jax.P('i'))
f(x)
```

반면 `in_specs`가 인자를 메시 축에 걸쳐 분할하지 않으면, 그 축을 따라 모든 함수 인스턴스의 값이 같습니다:

```{code-cell}
@jax.shard_map(in_specs=jax.P(), out_specs=jax.P())
def f(x):
  print(x)
  return 2 * x

x = jnp.arange(6.)
f(x)
```

집합 연산의 출력은 입력과 변동 여부가 다를 수 있습니다. 예를 들어 `psum`을 적용하면 한 축을 따라 모든 함수 인스턴스에서 같은 출력이 나옵니다:

```{code-cell}
@jax.shard_map(in_specs=jax.P('i'), out_specs=jax.P())
def f(x):
  y = jax.lax.psum(x, 'i')
  print(y)
  return y

x = jax.device_put(jnp.arange(6.), jax.P('i'))
f(x)
```

일반적으로 `shard_map` 안의 각 중간값은 수동 메시 축마다 변하지 않거나(invarying) 변할 수 있습니다(varying). 이 정보, 즉 값의 *변동 수동 축(varying manual axes, VMA)* 집합은 JAX 타입 시스템에서 추적할 수 있으며, `shard_map`의 `check_vma=True` 인자로 활성화합니다:

```{code-cell}
@jax.shard_map(in_specs=jax.P('i'), out_specs=jax.P())
def f(x):
  print(jax.typeof(x))  # float32[3]{V:i}
  y = jax.lax.psum(x, 'i')
  print(jax.typeof(y))  # float32[3]
  return y

x = jax.device_put(jnp.arange(6.), jax.P('i'))
f(x)
```

여기서 타입 `float32[3]{V:i}`는 `x`의 값이 메시 축 `'i'`에 걸쳐 변동한다는 뜻입니다. `y`의 타입이 `float32[3]`으로 출력되는 것은 모든 메시 축에 걸쳐 변동하지 않음을 나타냅니다. 즉 빈 집합은 출력되지 않습니다. 타입의 이 부분을 *수동 축 타입*이라 부르며, `jax.typeof(x).manual_axis_type.varying`으로 접근할 수 있습니다.

일반적으로 값의 VMA 타입은 `shard_map`이 작용하는 수동 메시 축의 어떤 부분집합이든 포함할 수 있습니다:

```{code-cell}
mesh = jax.make_mesh((4, 2), ('i', 'j'))
jax.set_mesh(mesh)

@jax.shard_map(in_specs=jax.P('i', 'j'), out_specs=jax.P('i'))
def f(x):
  print(jax.typeof(x))  # float32[2,2]{V:(i,j)}
  y = jax.lax.psum(x, 'j')
  assert jax.typeof(y).manual_axis_type.varying == {'i'}
  print(jax.typeof(y))  # float32[2,2]{V:i}
  return y

x = jax.device_put(jnp.arange(8 * 4.).reshape(8, 4), jax.P('i', 'j'))
f(x)
```

변동 수동 축을 추적하면 다음과 같은 점에서 유용합니다.
1. 값이 예상한 메시 축에 걸쳐 변동하는지에 대한 출력문, 단언문, 조건문을 코드에 넣을 수 있습니다.
2. 방어적인 `psum`이 필요 없는 효율적인 역방향 모드 자동 미분이 가능해집니다([JEP](https://docs.jax.dev/en/latest/jep/17111-shmap-transpose.html) 참고).
3. `out_specs`가 올바른지 검사하여, 아래 예제와 같은 잠재적 버그를 방지할 수 있습니다.

예를 들어 다음 `out_specs` 버그는 `check_vma=True`이면 잡아내지만 그렇지 않으면 놓칩니다:

```{code-cell}
mesh = jax.make_mesh((2,), ('i',))
jax.set_mesh(mesh)

x = jax.device_put(jnp.arange(6.), jax.P('i'))
try:
  y = jax.shard_map(lambda x: x, in_specs=jax.P('i'), out_specs=jax.P())(x)
except Exception as e:
  print(e)
```

여기서 `out_specs`는 메시 축 `'i'`를 따라 각 함수 인스턴스가 같은 값을 만들며, 따라서 그중 하나만 골라도 된다고 잘못 약속합니다. `check_vma=True`(기본값)이면 예외가 발생하지만, `check_vma=False`이면 예외 없이 조용히 정의되지 않은 동작을 하게 됩니다.

때로는 메시 축에 걸쳐 변동하지 않는 값을 그 축에 걸쳐 변동하는 값으로 취급하고 싶을 수 있습니다. `jax.lax.pcast`가 바로 그 일을 합니다:

```{code-cell}
@jax.shard_map(in_specs=jax.P(), out_specs=None)
def f(x):
  print(jax.typeof(x))  # float32[6]
  y = jax.lax.pcast(x, 'i', to='varying')
  print(jax.typeof(y))  # float32[6]{V:i}

x = jnp.arange(6.)
f(x)
```

`jax.lax.pcast(..., to='varying')`은 타입 캐스트를 적용하는 것으로 생각하세요. 런타임에는 아무 일도 하지 않지만(no-op), 역방향 모드 자동 미분에서는 `jax.lax.psum`으로 전치됩니다([JEP](https://docs.jax.dev/en/latest/jep/17111-shmap-transpose.html) 참고). 둘은 VMA에 정반대의 일을 하므로 이치에 맞습니다. `y: f32[3]{V:i} = jax.lax.pcast(x: f32[3], 'i', to='varying')`이면, 이에 대응하여 `x_grad: f32[3] = jax.lax.psum(y_grad: f32[3]{V:i}, 'i')`가 됩니다.

JAX는 많은 경우, 특히 이항 연산에서 `jax.lax.pcast(..., to='varying')` 호출을 암묵적으로 삽입합니다:

```{code-cell}
@jax.shard_map(in_specs=(jax.P('i'), jax.P()), out_specs=jax.P('i'))
def f(x, y):
  return x * y

x = jax.device_put(jnp.arange(6.), jax.P('i'))
y = jnp.arange(3.)
print(jax.jit(f).trace(x, y).jaxpr)
```

jaxpr에서 곱셈 연산은 인자들의 VMA 타입이 일치해야 하지만, 편의를 위해 `jax.numpy`와 `jax.lax` API는 `jax.lax.pcast(..., to='varying')`을 자동으로 적용해 인자의 VMA 타입을 맞춥니다. `jax.lax.pcast(..., to='varying')`은 `pvary` 프리미티브로 디스패치되므로, jaxpr에서 이 `jax.lax.pcast` 호출은 `pvary`로 나타납니다.

<a name="scan-vma"></a>

`jax.lax.scan`처럼, 필요한 대로 VMA 타입을 일치시키기 위해 `jax.lax.pcast`를 직접 적용해야 하는 경우도 있습니다. 예를 들어 다음 코드는 오류를 발생시킵니다:

```{code-cell}
mesh = jax.make_mesh((2,), ('i',))
jax.set_mesh(mesh)

@jax.shard_map(in_specs=(jax.P('i'), jax.P()), out_specs=jax.P('i'))
def f(x, y):
  def body(carry, _):
    c1, c2 = carry
    return (c2, c1), ()  # carry를 맞바꿉니다
  (x_, y_), _ = jax.lax.scan(body, (x, y), (), length=2)
  return x_, y_

x = jax.device_put(jnp.arange(6.), jax.P('i'))
y = jnp.arange(3.)

try:
  f(x, y)
except Exception as e:
  print(e)
```

타입을 일치시키려면 `scan`에 전달하는 인자 일부에 `jax.lax.pcast`를 적용해야 합니다:

```{code-cell}
mesh = jax.make_mesh((2,), ('i',))
jax.set_mesh(mesh)

@jax.shard_map(in_specs=(jax.P('i'), jax.P()), out_specs=jax.P('i'))
def f(x, y):
  def body(carry, _):
    c1, c2 = carry
    return (c2, c1), ()  # carry를 맞바꿉니다

  y = jax.lax.pcast(y, 'i', to='varying')  # pcast를 적용해 오류를 해결합니다
  (x_, y_), _ = jax.lax.scan(body, (x, y), (), length=2)
  return x_, y_

x = jax.device_put(jnp.arange(6.), jax.P('i'))
y = jnp.arange(3.)

f(x, y)
```

다음은 집합 연산 프리미티브와, 이들이 변동 수동 축 타입에 미치는 영향을 요약한 표입니다:

| 이름 | 장치 변동 타입 | 예 | 로우어링되는 HLO | 전치 |
| ---  |         ---          |   ---   |     ---       |    ---    |
| `psum_invariant` | `Varying -> Invariant` | `y:f32[3]{V:j} = psum(x:f32[3]{V:(i,j)}, 'i')` | `AllReduceSum` (통신) | `pvary` |
| `pvary` | `Invariant -> Varying` | `y:f32[3]{V:i} = pvary(x:f32[3], 'i')` | no-op (통신 없음) | `psum_invariant` |
| `all_to_all` | `Varying -> Varying` | `y:f32[16]{V:i} = all_to_all(x:f32[16]{V:i}, 'i', 0, 0)` | `AllToAll` (통신) | `all_to_all` |
| `axis_index` | `() -> Varying` | `idx:i32[]{V:i} = axis_index('i')` | `ReplicaId`와 약간의 산술 연산 (통신 없음) | 해당 없음 |
| `psum_scatter` | `Varying -> Varying` | `y:f32[2]{V:i} = psum_scatter(x:f32[16]{V:i}, 'i')` | `ReduceScatterSum` (통신) | `all_gather` |
| `all_gather` | `Varying -> Varying` | `y:f32[16]{V:i} = all_gather(x:f32[2]{V:i}, 'i')` | `AllGather` (통신) | `psum_scatter` |
| `pscatter` | `Invariant -> Varying` | `y:f32[2]{V:i} = pscatter(x:f32[16], 'i')` | `lambda x: x[axis_index('i'), None]` (통신 없음) | `all_gather_invariant` |
| `all_gather_invariant` | `Varying -> Invariant` | `y:f32[16] = all_gather_invariant(x:f32[2]{V:i}, 'i')` | `AllGather` (통신) | `pscatter` |

표에 대한 몇 가지 참고 사항입니다.
* `jax.lax.psum` 함수는 `psum_invariant`를 감싼 편의용 래퍼입니다.
* `all_gather`가 `Varying -> Varying`이라는 점이 의외일 수 있지만, 이 연산이 사실 `Varying -> Varying`인 `psum_scatter`의 전치이기 때문입니다.
* `all_gather_invariant`는 `jax.lax.all_gather(..., to='invarying')`으로 사용할 수 있습니다. `pscatter`는 이 글을 쓰는 시점에 사용자 API가 없지만, 완전성을 위해 여기에 설명했습니다.

#### 두 가지 수동 타입 더: `unreduced`와 `reduced`

위의 VMA 타입은 메시 축마다 변동(varying)과 비변동(invarying)이라는 두 가지 상태를 추적합니다. 여기에 명시적 모드에서 사용할 수 있는 `unreduced`와 `reduced` 샤딩 상태에 대응하는 두 가지가 더 있습니다. 간단히 말해, 메시 축을 따라 *unreduced*인 값은 아직 수행하지 않은 합입니다. 그 축을 따라 각 함수 인스턴스는 전체 형태의 부분합을 갖고 있으며, 값의 진짜 의미는 그 조각들의 합입니다(축약 차원(contracting dimension)이 분할되었을 때, 로컬 행렬 곱셈은 끝났지만 `psum`은 하기 전의 상태입니다). *reduced*인 값은 비변동 값처럼 각 인스턴스가 같은 데이터를 갖고 있으며, 타입의 차이는 자동 미분이 이를 다루는 방식뿐입니다. 둘 다 주로 자동 미분이 생성한 역방향 패스의 통신을 제어하기 위해 존재합니다. {ref}`jax-301-sharding-ad`를 참고하세요. 여기서는 `shard_map` 안에서 어떻게 나타나는지만 요약합니다.

각 수동 타입은 `shard_map` 바깥의 샤딩 타입에 대응하며, `in_specs`와 `out_specs`가 이 대응을 매개합니다:

| 바깥 (명시적 모드) | 안쪽 (수동 모드)    | 메시 축 `'i'`를 따라 인스턴스가 갖는 것      |
|-------------------------|-------------------------|--------------------------------------------|
| 샤딩됨, `f32[8@i]`     | 변동, `f32[4]{V:i}`  | 서로 다른 값                           |
| 복제됨, `f32[4]`    | 비변동, `f32[4]`     | 같은 값                             |
| unreduced, `f32[4]{U:i}`| unreduced, `f32[4]{U:i}`| 실제 값의 부분합             |
| reduced, `f32[4]{R:i}`  | reduced, `f32[4]{R:i}`  | 같은 값 (자동 미분이 특별하게 다룸) |

(변동이 샤딩됨과 완전히 같지는 않다는 점에 유의하세요. 샤딩된 타입은 `8@i`처럼 분할되는 배열 축을 명시하지만, `shard_map` 안에서는 분할이 이미 끝났으므로 변동은 메시 축에 관한 사실일 뿐입니다.)

```{code-cell}
mesh = jax.make_mesh((2,), ('i',))
jax.set_mesh(mesh)

x_sharded = jax.device_put(jnp.arange(8.), jax.P('i'))
x_replicated = jnp.arange(4.)
x_unreduced = jnp.einsum('i,i->', x_sharded, x_sharded,
                         out_sharding=jax.P(unreduced={'i'}))
x_reduced = jax.reshard(x_replicated, jax.P(reduced={'i'}))

@jax.shard_map(in_specs=(jax.P('i'), jax.P(), jax.P(unreduced={'i'}),
                         jax.P(reduced={'i'})),
               out_specs=jax.P('i'))
def f(a, b, c, d):
  print(jax.typeof(a))  # float32[4]{V:i}
  print(jax.typeof(b))  # float32[4]
  print(jax.typeof(c))  # float32[]{U:i}
  print(jax.typeof(d))  # float32[4]{R:i}
  return a

_ = f(x_sharded, x_replicated, x_unreduced, x_reduced)
```

이 타입들 사이의 `jax.lax.pcast` 캐스트는 모두 비용이 없으며 통신을 수행하지 않습니다. `to='varying'`은 비변동 값이나 reduced 값에, `to='unreduced'`는 변동 값에, `to='reduced'`는 비변동 값에 사용할 수 있습니다. 아직 수행하지 않은 리덕션을 실제로 수행하려면 unreduced 입력을 받는 `jax.lax.psum`과 `jax.lax.psum_scatter`를 사용합니다.

## API 명세

```python
from jax.sharding import Mesh, AbstractMesh, Infer
Specs = PyTree[PartitionSpec]

def shard_map(
    f: Callable | None = None, /, *, out_specs: Specs,
    in_specs: Specs | Infer = Infer,
    mesh: Mesh | AbstractMesh | None = None,
    axis_names: collections.abc.Set[AxisName] = frozenset(),
    check_vma: bool = True,
) -> Callable:
  ...
```
여기서 각 항목은 다음과 같습니다.
* `f`는 생략할 수 있으며, 그러면 위의 `@jax.shard_map(in_specs=..., out_specs=...)` 예제처럼 `shard_map`이 데코레이터를 반환합니다.
* `f` 본문의 `psum` 같은 집합 통신 연산은 `mesh`의 축 이름을 언급할 수 있습니다.
* `mesh`는 `sharding.NamedSharding`에서와 마찬가지로 배열로 배치되고 축 이름이 붙은 장치들을 나타냅니다. None이면 `jax.set_mesh`로 설정할 수 있는 컨텍스트에서 메시를 추론합니다.
* `in_specs`는 `PartitionSpec`이며, `mesh`의 축 이름을 0번 또는 1번 언급하여 입력을 자르는(이어 붙이기를 되돌리는) 방식을 표현합니다. 언급하지 않은 이름은 복제(타일링)에 해당합니다. 생략하면(기본값은 `Infer`) 모든 메시 축이 `Explicit` 타입이어야 하며, 이때 `in_specs`는 인자 타입에서 추론됩니다.
* `out_specs`는 `PartitionSpec`이며, `mesh`의 축 이름을 0번 또는 1번 언급하여 출력을 이어 붙이는 방식을 표현합니다. 언급하지 않은 이름은 타일링 해제(복제되었다고 단언하니-복사본-하나만-주세요)에 해당합니다.
* `axis_names`는 `mesh`의 축 이름 중 본문에서 수동으로 다룰 부분집합에 해당하는 선택적 축 이름 집합입니다. 비어 있으면 `f`는 메시의 모든 축을 수동으로 다룹니다.
* `check_vma`는 `out_specs`에 복제 오류가 있는지 정적으로 검사할지, 그리고 이와 관련된 자동 미분 최적화를 활성화할지 나타내는 선택적 불리언입니다([JEP](https://docs.jax.dev/en/latest/jep/17111-shmap-transpose.html) 참고).

`f`에 전달되는 인자의 형태는 `f`에 `shard_map`을 적용한 함수에 전달되는 인자와 랭크가 같습니다. `f`에 전달되는 인자의 형태는 `f`에 `shard_map`을 적용한 함수의 대응하는 인자 형태 `shape`와 대응하는 `PartitionSpec` `spec`으로부터 대략 `tuple(sz // (1 if n is None else mesh.shape[n]) for sz, n in zip(shape, spec))`로 계산됩니다.

(jax-201-shard-map-collectives)=

## 집합 연산 튜토리얼

`shard_map`이 순수한 맵일 필요는 없습니다. 함수 적용들은 메시의 축 이름을 사용하는 *집합 연산*을 통해 서로 통신할 수 있습니다.

`shard_map`은 입력 데이터의 샤드, 즉 블록에 걸쳐 함수를 매핑한다는 점을 떠올려 보세요. 따라서 다음 코드는

```python
mesh = jax.make_mesh((8,), ('i',))
x = jnp.arange(16.)
f_shmapped = jax.shard_map(f, in_specs=jax.P('i'), out_specs=jax.P('i'))
y = f_shmapped(x)
```

아래의 기준 함수와 같은 인자 값에 `f`를 적용하여 같은 값을 계산합니다:

```python
def f_shmapped_ref(x):
  x_blocks = jnp.array_split(x, mesh.shape['i'])
  y_blocks = [f(x_blk) for x_blk in x_blocks]
  return jnp.concatenate(y_blocks)
```

서로 다른 인자 샤드에 `f`를 적용한 각각을 *함수 인스턴스*라고 부릅니다. 각 함수 인스턴스는 서로 다른 장치(또는 장치의 부분집합)에서 실행됩니다.

이 기준 의미론은 `f`에 집합 통신 연산이 없을 때 성립합니다. 하지만 장치 간 통신에 해당하는, 함수 인스턴스 사이의 통신을 원한다면 어떨까요? 즉 `f`에 집합 연산이 있을 때의 기준 의미론은 무엇일까요? `f`에 집합 연산이 하나만 있고 다음과 같은 형태라고 해 봅시다.

```python
def f(x_blk):
  z_blk = f_part1(x_blk)
  u_blk = collective(z_blk, axis_name)
  v_blk = f_part2(x_blk, z_blk, u_blk)
  return v_blk
```

여기서 매핑하는 메시 축은 하나뿐이고 `axis_name`이 그 축의 이름이라고 가정합니다. 그러면 기준 의미론은 다음과 비슷해집니다:

```python
def f_shmapped_ref(x):
  x_blocks = jnp.array_split(x, mesh.shape[axis_name])
  z_blocks = [f_part1(x_blk) for x_blk in x_blocks]
  u_blocks = [collective_ref(i, z_blocks) for i in range(len(z_blocks))]
  v_blocks = [f_part2(x_blk, z_blk, u_blk) for x_blk, z_blk, u_blk
              in zip(x_blocks, z_blocks, u_blocks)]
  return jnp.concatenate(v_blocks)
```

`collective_ref`가 모든 `z_blocks`에 의존할 수 있다는 점에 주목하세요. 즉 `f_part1`과 `f_part2`는 블록에 걸쳐 독립적으로 매핑되지만, 집합 연산은 블록 사이에 어느 정도 의존성을 만듭니다. 물리적으로 이는 장치 간 통신을 의미합니다. 정확히 어떤 통신이 일어나고 어떤 값이 계산되는지는 집합 연산에 따라 다릅니다.

### `psum`

가장 단순한 집합 연산은 아마 `jax.lax.psum`일 것입니다. 이 연산은 장치 메시 축 하나(또는 여러 축)를 따라 all-reduce-sum을 계산합니다. 다음은 간단한 예제입니다:

![psum 계산을 나타낸 그림.](../_static/shard_map_01_illustration_of_a_psum_computation.png)

```{code-cell}
import jax
import jax.numpy as jnp
from jax import lax
```

```{code-cell}
mesh1d = jax.make_mesh((4,), ('i',), (Auto,))
jax.set_mesh(mesh1d)

@jax.shard_map(in_specs=jax.P('i'), out_specs=jax.P(None))
def f1(x_block):
  print('BEFORE:\n', x_block)
  y_block = jax.lax.psum(x_block, 'i')
  print('AFTER:\n', y_block)
  return y_block
```

```{code-cell}
x = jnp.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 1, 2])
y = f1(x)
print('FINAL RESULT:\n', y)
```

출력을 보면 각 함수 적용이 인자 값 중 자신의 조각인 `x_block`에서 시작한다는 것을 알 수 있습니다. `psum` 이후에는 모든 함수 적용이 같은 `y_block` 값을 가지며, 이는 각 적용의 `x_block` 값을 모두 더해 계산한 것입니다.

계산에 축 이름이 하나만 있는 경우, `psum`의 `collective_ref` 기준 구현은 다음과 같다고 할 수 있습니다.

```python
def psum_ref(_, x_blocks):
  tot = sum(x_blocks)
  return [tot] * len(x_blocks)
```

또한 `f1`은 `'i'`에 걸친 `psum`의 결과인 `y_block`을 반환하므로, `out_specs=jax.P()`를 사용해 호출자가 타일링된 결과 대신 결과 값의 논리적 복사본 하나를 받게 할 수 있다는 점에도 주목하세요.

메시 축이 둘 이상이면 각 축에 대해 `psum`을 따로 수행하거나 여러 축에 대해 한꺼번에 수행할 수 있습니다:

```{code-cell}
mesh2d = jax.make_mesh((2, 2), ('i', 'j'), (Auto, Auto))
jax.set_mesh(mesh2d)

@jax.shard_map(in_specs=jax.P('i', 'j'), out_specs=jax.P(None, 'j'))
def f2(x_block):
  print('BEFORE:\n', x_block)
  y_block = jax.lax.psum(x_block, 'i')
  print('AFTER:\n', y_block)
  return y_block

y = f2(jnp.arange(16).reshape(4, 4))
print('FINAL RESULT:\n', y)
```

메시 축 `'i'`에 걸쳐 `psum`을 적용하면, `y_block` 값은 축 `'i'`를 따라서는 같지만 축 `'j'`를 따라서는 같지 않습니다. (따라서 `out_specs=jax.P(None, 'j')`를 사용해 그 축을 따라 논리적 결과 하나를 얻을 수 있습니다.)

두 축 모두에 걸쳐 `psum`을 적용하면 `y_block` 값은 두 축 모두를 따라 같습니다:

```{code-cell}
@jax.shard_map(in_specs=jax.P('i', 'j'), out_specs=jax.P(None, None))
def f3(x_block):
  print('BEFORE:\n', x_block)
  y_block = jax.lax.psum(x_block, ('i', 'j'))
  print('AFTER:\n', y_block)
  return y_block

y = f3(jnp.arange(16).reshape(4, 4))
print('FINAL RESULT:\n', y)
```

머신러닝에서는 전체 손실을 계산하거나, `shard_map`을 적용한 함수 본문 안에 `grad`가 있을 때 전체 기울기를 계산하는 데 `psum`을 자주 사용합니다.

다음으로 다른 프리미티브로 `psum`을 구현하는 방법을 살펴보겠습니다. 이를 통해 통신 비용에 대한 직관을 얻을 수 있습니다.

### `all_gather`

또 다른 기본 연산은 한 축을 따라 배열 샤드를 모아, 각 함수 적용이 그 축을 따라 데이터의 전체 복사본을 갖게 하는 것입니다:

![all_gather 계산을 나타낸 그림.](../_static/shard_map_02_illustration_of_an_all_gather_computation.png)

```{code-cell}
jax.set_mesh(mesh1d)

@jax.shard_map(in_specs=jax.P('i'), out_specs=jax.P('i'))
def f4(x_block):
  print('BEFORE:\n', x_block)
  y_block = jax.lax.all_gather(x_block, 'i', tiled=True)
  print('AFTER:\n', y_block)
  return y_block

x = jnp.array([3, 9, 5, 2])
y = f4(x)
print('FINAL RESULT:\n', y)
```

출력을 보면 이번에도 각 함수 적용이 인자 값 중 자신의 조각인 `x_block`에서 시작합니다. `all_gather` 이후에는 `x_block`의 값을 이어 붙여 계산한 공통 값을 갖습니다.

(여기서는 실제로 `out_specs=jax.P()`로 설정할 수 없다는 점에 유의하세요. 자동 미분과 관련된 기술적인 이유로, `all_gather`의 출력은 장치 간에 변동하지 않는다고 보장되지 않는 것으로 간주합니다. 변동하지 않음을 보장하고 싶다면 `jax.lax.all_gather(..., to='invarying')`을 사용할 수 있습니다. 또는 이 경우라면 함수 본문에서 `all_gather`를 하지 않고, 대신 `out_specs=jax.P('i')`로 이어 붙이기를 수행해도 됩니다.)

`tiled=False`(기본값)이면 결과를 이어 붙이는 대신 새 축을 따라 쌓습니다:

```{code-cell}
@jax.shard_map(in_specs=jax.P('i'), out_specs=jax.P('i'))
def f5(x_block):
  print('BEFORE:\n', x_block)
  y_block = jax.lax.all_gather(x_block, 'i', tiled=False)
  print('AFTER:\n', y_block)
  return y_block

y = f5(x)
print('FINAL RESULT:\n', y)
```

`all_gather`의 `collective_ref` 기준 의미론 함수는 다음과 같이 쓸 수 있습니다.

```python
def all_gather_ref(_, x_blocks, *, tiled=False):
  combine = jnp.concatenate if tiled else jnp.stack
  return [combine(x_blocks)] * len(x_blocks)
```

딥러닝에서는 완전 샤딩 데이터 병렬화(FSDP)에서 파라미터에 `all_gather`를 사용할 수 있습니다.

### `psum_scatter`

`jax.lax.psum_scatter` 집합 연산은 조금 낯설 수 있습니다. `psum`과 비슷하지만 각 함수 인스턴스가 결과의 샤드 하나만 받는다는 점이 다릅니다:

![psum_scatter 계산을 나타낸 그림.](../_static/shard_map_03_illustration_of_a_psum_scatter_computation.png)

```{code-cell}
@jax.shard_map(in_specs=jax.P('i'), out_specs=jax.P('i'))
def f6(x_block):
  print('BEFORE:\n', x_block)
  y_block = jax.lax.psum_scatter(x_block, 'i', tiled=True)
  print('AFTER:\n', y_block)
  return y_block

x = jnp.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 1, 2])
y = f6(x)
print('FINAL RESULT:\n', y)
```

출력에서 볼 수 있듯이, `psum`과 달리 결과인 각 `y_block`은 인자 `x_block`보다 크기가 작습니다. 또한 `psum`과 비교하면, 여기서 각 `y_block`은 함수 인스턴스들에 걸친 `x_block`의 합에서 한 조각만을 나타냅니다. (각 함수 인스턴스는 합의 샤드 하나만 받지만, 여기서는 `out_specs=jax.P('i')`를 사용해 각 함수 인스턴스의 출력을 이어 붙이므로 최종 출력 `y`는 `psum` 예제와 같습니다.)

어떤 값이 계산되는지를 `collective_ref` 기준 구현으로 나타내면 다음과 같습니다:

```python
def psum_scatter_ref(i, x_blocks, *, tiled=False):
  axis_size = len(x_blocks)
  tot = sum(x_blocks)
  if tiled:
    tot = tot.reshape(axis_size, -1, *tot.shape[1:])  # 맨 앞 축을 분할합니다
  return [tot[i] for i in range(tot.shape[0])]
```

이 기준 구현에는 드러나지 않지만, `psum_scatter`는 전체 `psum`보다 적은 통신으로 더 효율적으로 결과를 계산할 수 있어 유용합니다. 사실 `psum_scatter`는 "`all_gather` 이전까지, `psum`의 전반부"라고 생각할 수 있습니다. 즉 `psum`을 구현하는 한 가지 방법은 다음과 같습니다:

```python
def psum(x, axis_name):
  summed_chunk = jax.lax.psum_scatter(x, axis_name)
  return jax.lax.all_gather(summed_chunk, axis_name)
```

실제로 이 구현은 TPU와 GPU 모두에서 자주 사용됩니다!

`psum_scatter`가 전체 `psum`의 절반 정도의 통신만 필요로 할 수 있는 이유는 `ppermute` 섹션에서 그림으로 설명합니다.

또 다른 관점으로, 입력과 출력이 같은 축에 걸쳐 샤딩된 분산 행렬 곱셈을 `psum_scatter`로 구현할 수 있습니다. 머신러닝에서 `psum_scatter`는 뒤에 나올 예제에서처럼 텐서 병렬 행렬 곱셈이나 완전 샤딩 데이터 병렬화의 기울기 누적에 사용할 수 있습니다.

### `ppermute`

`jax.lax.ppermute` 집합 연산은 함수 인스턴스끼리 데이터를 보내는 가장 직접적인 방법입니다. 메시 축과, 그 메시 축을 따라 인덱스를 나타내는 `(source_index, destination_index)` 쌍의 리스트가 주어지면, `ppermute`는 각 소스 함수 인스턴스의 인자 값을 각 목적지로 보냅니다:

```{code-cell}
@jax.shard_map(in_specs=jax.P('i'), out_specs=jax.P('i'))
def f7(x_block):
  sz = jax.lax.axis_size('i')
  print('BEFORE:\n', x_block)
  y_block = jax.lax.ppermute(x_block, 'i', [(i, (i + 1) % sz) for i in range(sz)])
  print('AFTER:\n', y_block)
  return y_block

y = f7(jnp.arange(8))
print('FINAL RESULT:\n', y)
```

이 예제에서는 함수 인스턴스 4개가 순환 이동하므로, 각 인스턴스의 `y_block` 값은 바로 앞 인스턴스의 `x_block` 값입니다.

소스 인덱스와 목적지 인덱스는 중복될 수 없습니다. 어떤 인덱스가 목적지로 나타나지 않으면, 해당 함수 인스턴스의 결과 값은 0으로 채워진 배열이 됩니다.

`collective_ref` 기준 구현은 다음과 같이 쓸 수 있습니다.

```python
def ppermute_ref(i, x_blocks, perm):
  results = [jnp.zeros_like(x_blocks[0])] * len(x_blocks)
  for src, dst in perm:
    results[dst] = x_blocks[src]
  return results
```

다른 집합 연산도 각 함수가 이웃에게만 데이터를 전달하는 `ppermute`를 사용해 전체 통신량 측면에서 효율적으로 구현할 수 있습니다. 예를 들어 `ppermute`와 로컬 덧셈을 반복하여 `psum_scatter`를 다음과 같이 구현할 수 있습니다:

![psum_scatter 구현을 나타낸 그림.](../_static/shard_map_04_illustration_of_a_psum_scatter_implementation.png)

숫자를 사용한 예로 나타내면 다음과 같습니다:

![psum_scatter 구현을 나타낸 그림.](../_static/shard_map_05_illustration_of_a_psum_scatter_implementation.png)


직관적으로 설명하면, 반복마다 각 함수 인스턴스는 이전 반복에서 받은 값을 '위로' 보내고, 이번 반복에서 받은 값을 리듀스합니다(더합니다). 코드로는 다음과 같습니다:

```{code-cell}
def psum_scatter(x, axis_name, *, tiled=False):
  size = jax.lax.axis_size(axis_name)
  idx = jax.lax.axis_index(axis_name)  # axis_name을 따른 함수 인스턴스의 인덱스
  if tiled:
    x = x.reshape(size, -1, *x.shape[1:])  # 맨 앞 축을 분할합니다
  shift = partial(jax.lax.ppermute, axis_name=axis_name,
                  perm=[(i, (i - 1) % size) for i in range(size)])
  for i in range(1, size):
    update = shift(x[(idx + i) % size])
    x = x.at[(idx + i + 1) % size].add(update)
  return x[idx]
```

```{code-cell}
@jax.shard_map(in_specs=jax.P('i'), out_specs=jax.P('i'))
def f8(x_block):
  print('BEFORE:\n', x_block)
  y_block = psum_scatter(x_block, 'i', tiled=True)
  print('AFTER:\n', y_block)
  return y_block

x = jnp.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 1, 2])
y = f8(x)
print('FINAL RESULT:\n', y)
```

TPU에는 여러 양방향 물리 메시 축을 활용하는 이 알고리즘의 고차원 변형이 있습니다.

`psum_scatter`는 `all_gather`의 전치라는 점에 주목하세요. 실제로 `ppermute`로 `all_gather`를 구현하는 방법은 위 과정을 거꾸로 한 것과 같습니다:

![all_gather 구현을 나타낸 그림.](../_static/shard_map_06_illustration_of_an_all_gather_implementation.png)

딥러닝에서는 SPMD 파이프라인 병렬화를 구현할 때 `ppermute`를 사용할 수 있습니다. 파이프라인 병렬화는 네트워크를 깊이 방향으로 여러 단계로 나누고 각 단계의 적용을 병렬로 계산합니다. 합성곱 레이어의 계산을 병렬화할 때도 `ppermute`를 사용할 수 있습니다. 이때는 공간 축에 걸쳐 샤딩하므로 장치끼리 "헤일로(halo)"를 주고받아야 합니다. 텐서 병렬 행렬 곱셈의 내부에서 사용되기도 합니다.

### `all_to_all`

마지막 집합 연산은 `all_to_all`입니다. 이는 본질적으로 위치 축 하나와 장치 간 축 하나를 따라 동작하는 블록 행렬 전치입니다:

![all_to_all 계산을 나타낸 그림.](../_static/shard_map_07_illustration_of_an_all_to_all_computation.png)

```{code-cell}
@jax.shard_map(in_specs=jax.P('i'), out_specs=jax.P('i'))
def f9(x_block):
  print('BEFORE:\n', x_block)
  y_block = jax.lax.all_to_all(x_block, 'i', split_axis=0, concat_axis=0,
                               tiled=True)
  print('AFTER:\n', y_block)
  return y_block

x = jnp.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 1, 2])
y = f9(x)
print('FINAL RESULT:\n', y)
```

`split_axis` 인자는 어떤 위치 축을 샤딩하여 메시 축에 걸쳐 분할할지 나타냅니다. `concat_axis` 인자는 통신한 결과를 어떤 축을 따라 이어 붙이거나 쌓을지 나타냅니다.

`tiled=False`(기본값)이면 `split_axis` 축의 크기는 `axis_name`이라는 이름의 메시 축 크기와 같아야 하고, 쌓은 결과를 위해 그 크기의 새 축이 `concat_axis` 위치에 만들어집니다. `tiled=True`이면 `split_axis` 축의 크기는 메시 축의 크기로 나누어떨어지기만 하면 되고, 결과는 기존 축 `concat_axis`를 따라 이어 붙입니다.

`split_axis=0`이고 `concat_axis=0`일 때 `collective_ref` 기준 의미론은 다음과 비슷합니다:

```python
def all_to_all_ref(_, x_blocks, *, tiled=False):
  axis_size = len(x_blocks)
  if tiled:
    splits = [jnp.array_split(x, axis_size) for x in x_blocks]
    return [jnp.concatenate(s) for s in zip(*splits)]
  else:
    splits = [list(x) for x in x_blocks]
    return [jnp.stack(s) for s in zip(*splits)]
```

딥러닝에서는 전문가 혼합(mixture-of-experts) 라우팅에 `all_to_all`을 사용할 수 있습니다. 먼저 로컬 배치의 예제를 어느 전문가로 가야 하는지에 따라 정렬한 다음, `all_to_all`을 적용해 예제를 전문가들에게 재분배합니다.

## 간단한 예제

실제로는 `shard_map`과 집합 통신을 어떻게 사용할 수 있을까요? 다음 예제들은 단순하지만 어느 정도 감을 잡게 해 줍니다.

### 행렬 곱셈

행렬 곱셈의 병렬화는 학습과 추론 모두에서 딥러닝 모델을 확장하는 데 핵심적입니다. `jax.jit`은 행렬 곱셈을 자동으로 병렬화할 때 행렬 크기, 하드웨어 세부 사항, 기타 요인에 따라 여러 전략 중 하나를 사용할 수 있습니다. 이렇게 병렬화된 루틴 중 일부를 `shard_map`으로 더 명시적으로 작성하려면 어떻게 해야 할까요? 그리고 계산과 통신이 더 잘 겹치도록(overlap) 최적화하여 FLOP 활용률을 높이려면 어떻게 해야 할까요?

```{code-cell}
import jax
import jax.numpy as jnp
```

```{code-cell}
mesh = jax.make_mesh((4,), ('i',), (Auto,))
jax.set_mesh(mesh)

def device_put(x, pspec):
  return jax.device_put(x, pspec)
```

#### 예제 1: 한쪽에 `all_gather` 적용하기

왼쪽 인자(파라미터라고 생각하세요)를 맨 앞의 (축약되지 않는) 차원을 따라 샤딩하는 행렬 곱셈을 생각해 봅시다:

```{code-cell}
lhs_spec = jax.P('i', None)
lhs = device_put(jax.random.normal(jax.random.key(0), (8, 8)), lhs_spec)
```

그리고 오른쪽 인자(활성값이라고 생각하세요)는 축약 차원을 따라 샤딩하고, 출력도 비슷하게 샤딩합니다:

```{code-cell}
rhs_spec = jax.P('i', None)
rhs = device_put(jax.random.normal(jax.random.key(1), (8, 4)), rhs_spec)
```

이 행렬 곱셈을 수행하려면 먼저 오른쪽 인자를 all-gather한 다음, 샤딩된 왼쪽 인자와 로컬 행렬 곱셈을 수행하면 됩니다:

```{code-cell}
@jax.jit
@jax.shard_map(in_specs=(lhs_spec, rhs_spec),
               out_specs=rhs_spec)
def matmul_allgather(lhs_block, rhs_block):
  rhs = jax.lax.all_gather(rhs_block, 'i', tiled=True)
  return lhs_block @ rhs
```

```{code-cell}
out = matmul_allgather(lhs, rhs)
print(jnp.allclose(out, lhs @ rhs, atol=1e-3, rtol=1e-3))
```

하지만 이 버전에서는 계산과 통신이 전혀 겹치지 않습니다. 행렬 곱셈을 시작하려면 `all_gather`가 끝나야 하기 때문입니다. 다음은 같은 코드를 더 큰 예제 형태(`lhs`는 `(8192, 8192)`, `rhs`는 `(8192, 1024)`)로 실행한 프로파일입니다({doc}`profiling`에서 설명하는 도구로 캡처하고 확인했습니다):

![겹침이 없는 all-gather 행렬 곱셈의 프로파일.](../_static/shard_map_08_profile_of_an_all_gather_matmul_without_overlap.png)

`all_gather`를 호출하는 대신, 위에서 `ppermute`로 구현한 `all_gather`를 인라인하고 gather 순열의 각 단계를 로컬 행렬 곱셈과 교차 실행하면 계산과 통신을 겹칠 수 있습니다:

```{code-cell}
@jax.jit
@jax.shard_map(in_specs=(lhs_spec, rhs_spec),
               out_specs=rhs_spec)
def matmul_allgather_overlapped(lhs_block, rhs_block):
  size = jax.lax.axis_size('i')
  idx = jax.lax.axis_index('i')
  shift = partial(jax.lax.ppermute, axis_name='i',
                  perm=[(i, (i + 1) % size) for i in range(size)])

  B = lhs_block.shape[1] // size
  lhs_blocks = lambda i: lax.dynamic_slice_in_dim(lhs_block, i * B, B, 1)

  out_block = lhs_blocks(idx) @ rhs_block
  for i in range(1, size):
    rhs_block = shift(rhs_block)
    out_block += lhs_blocks((idx - i) % size) @ rhs_block
  return out_block
```

```{code-cell}
out = matmul_allgather_overlapped(lhs, rhs)
print(jnp.allclose(out, lhs @ rhs, atol=1e-3, rtol=1e-3))
```

이 구현은 통신과 계산을 겹칠 수 있게 해 주고, 큰 중간값을 각 장치에 모으는 일도 피합니다. 하지만 TPU에서는 링을 따라 한 방향으로만 순열을 수행하므로 인터커넥트 대역폭의 절반만 사용합니다. 양방향으로 순열을 수행하려면 블록을 절반으로 나누어 각 절반을 서로 다른 방향으로 보내면 됩니다. 단계마다 절반 크기의 행렬 곱셈을 두 번 수행하는 대신, 패딩하고 더하는 기법을 쓸 수 있습니다. 각 피연산자의 두 반쪽 블록을 전체 크기 블록의 서로 다른 절반에 오도록 패딩한 뒤, 내적하기 전에 더하는 것입니다. 축약 차원을 따라 이어 붙인 피연산자의 내적은 두 반쪽 곱의 합과 같으므로, 각 단계는 여전히 전체 크기의 행렬 곱셈 하나만 실행하여 하드웨어를 더 잘 활용합니다:

```{code-cell}
@jax.jit
@jax.shard_map(in_specs=(lhs_spec, rhs_spec),
               out_specs=rhs_spec)
def matmul_allgather_overlapped_bidi(lhs_block, rhs_block):
  size = jax.lax.axis_size('i')
  idx = jax.lax.axis_index('i')
  shift_up = partial(jax.lax.ppermute, axis_name='i',
                     perm=[(i, (i + 1) % size) for i in range(size)])
  shift_dn = partial(jax.lax.ppermute, axis_name='i',
                     perm=[(i, (i - 1) % size) for i in range(size)])

  B = lhs_block.shape[1] // size // 2  # 절반 크기 블록
  lhs_blocks = lambda i, hi: lax.dynamic_slice_in_dim(lhs_block, (2*i+hi) * B, B, 1)

  def block_matmul(rhs_lo, rhs_hi, i_lo, i_hi):
    lhs_lo = jnp.pad(lhs_blocks(i_lo, 0), [(0, 0), (0, B)])
    lhs_hi = jnp.pad(lhs_blocks(i_hi, 1), [(0, 0), (B, 0)])
    rhs_lo = jnp.pad(rhs_lo, [(0, B), (0, 0)])
    rhs_hi = jnp.pad(rhs_hi, [(B, 0), (0, 0)])
    return (lhs_lo + lhs_hi) @ (rhs_lo + rhs_hi)

  rhs_block_lo, rhs_block_hi = jnp.split(rhs_block, 2, axis=0)
  out_block = block_matmul(rhs_block_lo, rhs_block_hi, idx, idx)
  for i in range(1, size):
    rhs_block_lo = shift_up(rhs_block_lo)
    rhs_block_hi = shift_dn(rhs_block_hi)
    out_block += block_matmul(rhs_block_lo, rhs_block_hi,
                              (idx - i) % size, (idx + i) % size)
  return out_block
```

```{code-cell}
out = matmul_allgather_overlapped_bidi(lhs, rhs)
print(jnp.allclose(out, lhs @ rhs, atol=1e-3, rtol=1e-3))
```

아래 프로파일은 단계마다 절반 크기의 행렬 곱셈을 두 번 실행하던 이 예제의 이전 버전에서 캡처한 것이지만, 통신 패턴과 겹침이 보여 주는 바는 같습니다:

![겹침이 있는 all-gather 행렬 곱셈의 프로파일.](../_static/shard_map_09_profile_of_an_all_gather_matmul_with_overlap.png)

실제로는 컴파일 시간을 줄이기 위해 이를 `jax.lax.fori_loop`로 묶을 것입니다. 추가적인 병렬화 축이 관여할 수도 있습니다.

#### 예제 2: 결과에 `psum_scatter` 적용하기

시작점으로 삼을 만한 또 다른 샤딩은 `lhs`와 `rhs`를 모두 축약 차원을 따라 샤딩하고, 출력은 다시 `rhs`처럼 샤딩하는 것입니다:

```{code-cell}
lhs_spec = jax.P(None, 'i')
lhs = device_put(lhs, lhs_spec)

rhs_spec = jax.P('i', None)
rhs = device_put(rhs, rhs_spec)
```

이 경우 reduce-scatter(`psum_scatter`)를 사용해 샤드에 걸친 축약 합을 수행할 수 있습니다:

```{code-cell}
@jax.shard_map(in_specs=(lhs_spec, rhs_spec),
               out_specs=rhs_spec)
def matmul_psumscatter(lhs_block, rhs_block):
  out_summand = lhs_block @ rhs_block
  return jax.lax.psum_scatter(out_summand, 'i', tiled=True)

out = matmul_psumscatter(lhs, rhs)
print(jnp.allclose(out, lhs @ rhs, atol=1e-3, rtol=1e-3))
```

하지만 scatter 통신은 로컬 행렬 곱셈 전체가 끝날 때까지 기다려야 시작할 수 있습니다. 통신과 계산을 겹치려면 `ppermute`로 구현한 `psum_scatter`를 인라인하고, 통신 단계를 로컬 행렬 곱셈과 교차 실행하면 됩니다:

```{code-cell}
@jax.shard_map(in_specs=(lhs_spec, rhs_spec),
               out_specs=rhs_spec)
def matmul_psumscatter_overlapped(lhs_block, rhs_block):
  size = jax.lax.axis_size('i')
  idx = jax.lax.axis_index('i')
  shift = partial(jax.lax.ppermute, axis_name='i',
                  perm=[(i, (i - 1) % size) for i in range(size)])
  lhs_block = lhs_block.reshape(size, -1, lhs_block.shape[1])  # 첫 번째 축을 분할합니다

  out_summand = lhs_block[(idx + 1) % size] @ rhs_block
  for i in range(1, size):
    out_summand = shift(out_summand)
    out_summand += lhs_block[(idx + i + 1) % size] @ rhs_block
  return out_summand
```

```{code-cell}
out = matmul_psumscatter_overlapped(lhs, rhs)
print(jnp.allclose(out, lhs @ rhs, atol=1e-3, rtol=1e-3))
```

앞의 예제와 마찬가지로, TPU에서 인터커넥트를 완전히 활용하려면 양방향 버전을 실행하면 됩니다:

```{code-cell}
@jax.shard_map(in_specs=(lhs_spec, rhs_spec),
               out_specs=rhs_spec)
def matmul_psumscatter_overlapped_bidi(lhs_block, rhs_block):
  size = jax.lax.axis_size('i')
  idx = jax.lax.axis_index('i')
  shift_up = partial(jax.lax.ppermute, axis_name='i',
                     perm=[(i, (i + 1) % size) for i in range(size)])
  shift_dn = partial(jax.lax.ppermute, axis_name='i',
                     perm=[(i, (i - 1) % size) for i in range(size)])

  B = lhs_block.shape[0] // size // 2  # 절반 크기 블록
  lhs_blocks = lambda i, hi: lax.dynamic_slice_in_dim(lhs_block, (2*i+hi) * B, B, 0)

  out_summand_lo = lhs_blocks((idx - 1) % size, 0) @ rhs_block
  out_summand_hi = lhs_blocks((idx + 1) % size, 1) @ rhs_block
  for i in range(1, size):
    out_summand_lo = shift_up(out_summand_lo)
    out_summand_hi = shift_dn(out_summand_hi)
    out_summand_lo += lhs_blocks((idx - i - 1) % size, 0) @ rhs_block
    out_summand_hi += lhs_blocks((idx + i + 1) % size, 1) @ rhs_block
  return jnp.concatenate([out_summand_lo, out_summand_hi])
```

```{code-cell}
out = matmul_psumscatter_overlapped_bidi(lhs, rhs)
print(jnp.allclose(out, lhs @ rhs, atol=1e-3, rtol=1e-3))
```

### 신경망

`shard_map`은 단독으로, 또는 `jax.jit`의 자동 분할과 조합하여 신경망 계산을 병렬화하는 데 사용할 수 있습니다. 이 섹션에서는 다음의 간단한 신경망과 무작위 데이터를 바탕으로 한 예제를 몇 가지 살펴봅니다:

```{code-cell}
import jax
import jax.numpy as jnp

def predict(params, inputs):
  for W, b in params:
    outputs = jnp.dot(inputs, W) + b
    inputs = jax.nn.relu(outputs)
  return outputs

def loss(params, batch):
  inputs, targets = batch
  predictions = predict(params, inputs)
  return jnp.mean(jnp.sum((predictions - targets) ** 2, axis=-1))
```

```{code-cell}
def init_layer(key, n_in, n_out):
  k1, k2 = jax.random.split(key)
  W = jax.random.normal(k1, (n_in, n_out)) / jnp.sqrt(n_in)
  b = jax.random.normal(k2, (n_out,))
  return W, b

def init(key, layer_sizes, batch_size):
  key, *keys = jax.random.split(key, len(layer_sizes))
  params = list(map(init_layer, keys, layer_sizes[:-1], layer_sizes[1:]))

  key, *keys = jax.random.split(key, 3)
  inputs = jax.random.normal(keys[0], (batch_size, layer_sizes[0]))
  targets = jax.random.normal(keys[1], (batch_size, layer_sizes[-1]))

  return params, (inputs, targets)
```

```{code-cell}
layer_sizes = [784, 128, 128, 128, 128, 128, 8]
batch_size = 32

params, batch = init(jax.random.key(0), layer_sizes, batch_size)
```

이 예제들을 {doc}`sharding`의 완전 자동 분할 예제와 비교해 보세요. 자동 분할 예제에서는 다른 병렬화 전략을 사용하기 위해 모델 함수를 수정할 필요가 없지만, `shard_map`에서는 수정해야 하는 경우가 많습니다.

#### 8-way 배치 데이터 병렬화

가장 단순한 다중 장치 병렬화 전략은 입력과 타깃의 배치를 여러 장치에 걸쳐 샤딩하고, 파라미터를 그 장치들에 복제한 다음, 각 데이터 샤드에 모델을 병렬로 적용하는 것입니다. 전체 손실을 계산하려면 마지막에 장치들이 스칼라 크기의 all-reduce-sum으로 통신하기만 하면 됩니다. (손실의 기울기를 계산하려면 역방향 패스에서 장치들이 파라미터 기울기의 all-reduce-sum을 수행해야 합니다.)

```{code-cell}
mesh = jax.make_mesh((8,), ('batch',))
jax.set_mesh(mesh)

# 초기 파라미터는 모든 장치에 복제하고, 데이터 배치는 장치에 걸쳐 샤딩합니다
batch = jax.device_put(batch, jax.P('batch'))
params = jax.device_put(params, jax.P())

# 장치에 걸쳐 손실을 합산하도록 손실 함수를 조정합니다
@jax.shard_map(out_specs=jax.P())
def loss_dp(params, local_batch):
  inputs, targets = local_batch
  predictions = predict(params, inputs)  # 기준 `predict`를 사용합니다
  local_loss = jnp.mean(jnp.sum((predictions - targets)**2, axis=-1))
  return jax.lax.pmean(local_loss, 'batch')
```

손실과 기울기가 기준(기본) 모델과 일치하는지 확인할 수 있습니다:

```{code-cell}
print(jax.jit(loss)(params, batch))
print(jax.jit(loss_dp)(params, batch))
```

```{code-cell}
def allclose(a, b):
  return tree_all(tree_map(partial(jnp.allclose, atol=1e-2, rtol=1e-2), a, b))

print(allclose(jax.jit(jax.grad(loss))(params, batch),
               jax.jit(jax.grad(loss_dp))(params, batch)))
```

기울기 계산을 살펴보면 집합 연산인 all-reduce-sum이 예상한 위치에서 일어나는지 확인할 수 있습니다. 손실 값을 계산하는 순방향 패스의 끝과, 전체 파라미터 기울기를 계산하는 역방향 패스입니다. jaxpr에서 합산(위 표의 `psum_invariant`로 나타납니다)만 걸러 보면 정확히 그렇습니다. 손실에 대한 스칼라 합산이 하나 있고, 이어서 마지막 레이어부터 첫 번째 레이어까지 거슬러 올라가며 파라미터마다 합산이 하나씩 있습니다:

```{code-cell}
jaxpr = jax.jit(jax.value_and_grad(loss_dp)).trace(params, batch).jaxpr
for line in str(jaxpr).splitlines():
  if 'psum' in line:
    print(line)
```

#### 8-way 완전 샤딩 데이터 병렬화(FSDP)

또 다른 전략은 파라미터까지 장치에 걸쳐 샤딩하고, `jnp.dot`이나 편향 덧셈에 전체 값이 필요할 때마다 각 파라미터를 all-gather하는 것입니다. 앞의 DP 예제처럼 모든 파라미터를 모든 장치 메모리에 유지하는 대신 한 번에 전체 파라미터 하나만 로컬 장치 메모리에 두므로, 상당한 메모리를 확보하여 더 큰 모델이나 더 큰 배치 크기에 사용할 수 있습니다. 또한 XLA가 계산과 장치 간 통신을 겹쳐 실행하므로 실제 소요 시간도 나빠지지 않습니다.

따라서 이제 두 곳에 집합 연산이 필요합니다. 모델 예측 함수 `predict`는 파라미터를 사용하기 전에 all-gather해야 하고, DP의 경우와 마찬가지로 손실 함수는 로컬 손실을 합산해 전체 손실을 계산해야 합니다.

필요한 요소가 하나 더 있습니다. 순방향 패스에서 완전히 모은 파라미터를 역방향 패스에서 쓰려고 저장해서는 안 됩니다. 그러면 결국 모든 장치가 모든 파라미터를 보유하게 되기 때문입니다. 대신 역방향 패스에서 다시 모으려고 합니다. 이는 각 레이어에 `jax.remat`을 적용하여 표현할 수 있습니다({ref}`jax-301-remat` 참고). 그러면 역방향 패스는 레이어의 입력, 여기서는 파라미터 샤드로부터 필요한 것을 재계산합니다. 즉 전체 파라미터는 다시 모으지만, 역방향 패스에는 레이어의 출력이 필요 없으므로 행렬 곱셈을 다시 하지는 않습니다. (샤드를 저장하고 직접 다시 모으는 더 명시적인 버전은 {ref}`jax-301-fsdp-vjp`를 참고하세요.)

이 일반적인 [FSDP 접근 방식](https://engineering.fb.com/2021/07/15/open-source/fsdp/)은 [가중치 업데이트 샤딩(WUS)](https://arxiv.org/abs/2004.13336)이나 [ZeRO-3](https://arxiv.org/abs/1910.02054)와 비슷합니다.

```{code-cell}
# 데이터 배치와 *파라미터까지* 장치에 걸쳐 샤딩합니다
mesh = jax.make_mesh((8,), ('batch',))
jax.set_mesh(mesh)
batch = jax.device_put(batch, jax.P('batch'))
params = jax.device_put(params, jax.P('batch'))

# 가중치를 사용하기 직전에 모으고, 저장하는 대신 (remat을 통해)
# 역방향 패스에서 다시 모읍니다
@jax.remat
def layer_fsdp(W_frag, b_frag, inputs):
  W = jax.lax.all_gather(W_frag, 'batch', tiled=True)
  b = jax.lax.all_gather(b_frag, 'batch', tiled=True)
  return jnp.dot(inputs, W) + b

def predict_fsdp(params_frag, inputs):
  for W_frag, b_frag in params_frag:
    outputs = layer_fsdp(W_frag, b_frag, inputs)
    inputs = jax.nn.relu(outputs)
  return outputs

@jax.shard_map(out_specs=jax.P())
def loss_fsdp(local_params, local_batch):
  inputs, targets = local_batch
  predictions = predict_fsdp(local_params, inputs)
  local_loss = jnp.mean(jnp.sum((predictions - targets) ** 2, axis=-1))
  return jax.lax.pmean(local_loss, 'batch')
```

이번에도 손실과 기울기가 기준 모델과 일치하는지 확인할 수 있습니다:

```{code-cell}
repl_params = jax.device_put(params, jax.P())
repl_batch = jax.device_put(batch, jax.P())
print(jax.jit(loss)(repl_params, repl_batch))
print(jax.jit(loss_fsdp)(params, batch))

print(allclose(jax.jit(jax.grad(loss))(repl_params, repl_batch),
               jax.jit(jax.grad(loss_fsdp))(params, batch)))
```

그리고 컴파일된 기울기 계산에서 all-gather의 수를 세어 다시 모으기가 일어나는지 확인할 수 있습니다. 순방향 패스에는 6개 레이어마다 가중치와 편향이 하나씩 있으므로 12개가 있고, 역방향 패스에는 가중치를 다시 모으는 5개가 더 있습니다. (편향은 역방향 패스에 필요하지 않고, 첫 번째 레이어의 가중치는 입력 데이터에 대한 기울기를 구할 때만 필요한데 여기서는 계산하지 않습니다.) `jax.remat`이 없으면 12개만 있고, 모은 가중치는 모두 역방향 패스를 위해 저장됩니다.

```{code-cell}
hlo = jax.jit(jax.grad(loss_fsdp)).lower(params, batch).compile().as_text()
print(hlo.count('all-gather('))
```

#### 8-way 텐서 병렬화(TP)

보통은 텐서 모델 병렬화를 단독으로 사용하지 않지만, 따로 떼어 살펴보면 병렬 행렬 곱셈을 익히는 좋은 준비 운동이 됩니다. 라이브러리 함수 안에서 `shard_map`을 사용하고 이를 더 큰 `jit` 기반 계산에서 호출하는 좋은 예이기도 합니다.

병렬화의 아이디어는 데이터/활성값을 (배치 축이 아니라) 특성 축에 걸쳐 샤딩한 채로 유지하고, 가중치 행렬도 비슷하게 입력 특성 축에 걸쳐(편향은 특성 축에 걸쳐) 샤딩하는 것입니다. 그런 다음 병렬 행렬 곱셈을 수행하기 위해 로컬 행렬 곱셈을 하고, 이어서 `psum_scatter`로 로컬 결과를 합산하면서 결과의 샤드를 효율적으로 분산합니다.

```{code-cell}
mesh = jax.make_mesh((8,), ('feats',))
jax.set_mesh(mesh)

batch = jax.device_put(batch, jax.P(None, 'feats'))
params = jax.device_put(params, jax.P('feats'))

def predict_tp(params, inputs):
  for W, b in params:
    outputs = gemm_tp(inputs, W, b)
    inputs = jax.nn.relu(outputs)
  return outputs

@jax.shard_map(in_specs=(jax.P(None, 'feats'), jax.P('feats', None), jax.P('feats')),
               out_specs=jax.P(None, 'feats'))
def gemm_tp(inputs, W, b):
  block_result = jnp.dot(inputs, W)
  return jax.lax.psum_scatter(block_result, 'feats',
                              scatter_dimension=1, tiled=True) + b

def loss_tp(params, batch):
  inputs, targets = batch
  predictions = predict_tp(params, inputs)
  return jnp.mean(jnp.sum((predictions - targets) ** 2, axis=-1))  # 주의: 여기에 psum이 있습니다!
```

이번에도 손실과 기울기는 기준 모델과 일치합니다:

```{code-cell}
repl_params = jax.device_put(params, jax.P())
repl_batch = jax.device_put(batch, jax.P())
print(jax.jit(loss)(repl_params, repl_batch))
print(jax.jit(loss_tp)(params, batch))

print(allclose(jax.jit(jax.grad(loss))(repl_params, repl_batch),
               jax.jit(jax.grad(loss_tp))(params, batch)))
```

#### 최상위에 `shard_map`을 적용한 FSDP + TP

여러 병렬화 축을 사용해 이 전략들을 합성할 수 있습니다.

```{code-cell}
mesh = jax.make_mesh((4, 2), ('batch', 'feats'))
jax.set_mesh(mesh)

batch = jax.device_put(batch, jax.P('batch', 'feats'))
params = jax.device_put(params, jax.P(('feats', 'batch')))

# layer_fsdp와 같지만, gemm_tp처럼 행렬 곱셈에도 텐서 병렬화를 적용합니다
@jax.remat
def layer_fsdp_tp(W_frag, b_frag, inputs):
  W = jax.lax.all_gather(W_frag, 'batch', tiled=True)
  b = jax.lax.all_gather(b_frag, 'batch', tiled=True)
  block_result = jnp.dot(inputs, W)
  return jax.lax.psum_scatter(block_result, 'feats',
                              scatter_dimension=1, tiled=True) + b

def predict_fsdp_tp(params_frag, inputs):
  for W_frag, b_frag in params_frag:
    outputs = layer_fsdp_tp(W_frag, b_frag, inputs)
    inputs = jax.nn.relu(outputs)
  return outputs

@jax.shard_map(in_specs=(jax.P(('feats', 'batch')), jax.P('batch', 'feats')),
               out_specs=jax.P())
def loss_fsdp_tp(local_params, local_batch):
  inputs, targets = local_batch
  predictions = predict_fsdp_tp(local_params, inputs)
  sq_err = jax.lax.psum(jnp.sum((predictions - targets) ** 2, axis=-1), 'feats')
  return jax.lax.pmean(jnp.mean(sq_err), 'batch')
```

집합 리덕션을 *두 번* 해야 한다는 점에 주목하세요. 하나는 `'feats'`에 걸쳐, 다른 하나는 `'batch'`에 걸쳐 수행합니다. 순수 TP 예제에서는 `gemm_tp` 안에서만 `shard_map`을 사용했기 때문에 `'feats'` 리덕션을 명시적으로 작성하지 않았습니다. 호출하는 쪽인 `loss_tp`에서는 `predict_tp`가 반환한 샤딩된 결과를 바탕으로 컴파일러가 `jnp.sum`을 필요에 따라 `psum`을 수행하는 코드로 자동 변환했습니다.

```{code-cell}
repl_params = jax.device_put(params, jax.P())
repl_batch = jax.device_put(batch, jax.P())
print(jax.jit(loss)(repl_params, repl_batch))
print(jax.jit(loss_fsdp_tp)(params, batch))

print(allclose(jax.jit(jax.grad(loss))(repl_params, repl_batch),
               jax.jit(jax.grad(loss_fsdp_tp))(params, batch)))
```

#### SPMD 파이프라인 병렬화(PP)

파이프라인 병렬화는 네트워크에서 서로 다른 깊이에 있는 레이어의 계산을 병렬화하는 것을 목표로 합니다. 예를 들어 한 장치가 첫 번째 레이어의 적용을 계산하는 동안 다른 장치가 두 번째 레이어의 적용을 계산할 수 있습니다. 둘 다 끝나면 첫 번째 장치는 결과를 두 번째 장치에 넘기고, 두 번째 장치는 결과를 세 번째 레이어를 담당하는 장치에 넘기며, 이 과정을 반복합니다. 각 단계가 여러 레이어를 담당할 수 있으므로, 일반적으로 파이프라인 단계의 수는 레이어의 수와 다를 수 있습니다.

SPMD 파이프라이닝에서는 네트워크의 레이어 대부분이 파라미터 값만 다를 뿐 같은 계산을 적용한다는 사실을 활용합니다. 구체적으로는 첫 번째와 마지막 레이어를 제외한 모든 파라미터를 쌓은 다음, `shard_map`을 사용해 그 레이어 파라미터의 블록에 걸쳐 매핑합니다. 각 파라미터 블록은 파이프라인 단계 하나에 대응합니다. 그런 다음 `jax.lax.ppermute` 집합 연산으로 데이터를 병렬 파이프라인을 따라 이동시킵니다.

이 파이프라이닝 전략은 본질적으로 [GPipe 전략](https://arxiv.org/abs/1811.06965)입니다. 여러 변형도 있고 상당히 다른 전략도 있으며, 어떤 것이 적절한지는 단계 간 네트워크 속도와 배치 크기에 따라 달라질 수 있습니다. 하지만 이 튜토리얼에서는 한 가지 전략에만 집중합니다.

먼저 파이프라인 매개변수를 정합니다:

```{code-cell}
L = len(params) - 2        # 첫 번째와 마지막을 제외한 레이어 수
N = batch_size             # 배치 크기
F = params[0][0].shape[1]  # 특성 수

# 파이프라인 매개변수를 정합니다
S = 2      # 단계 수
B = 8      # 각 마이크로배치의 크기
assert L % S == 0, "S (number of stages) must divide L (number of inner layers)"

# 유용한 값을 계산합니다
M, ragged = divmod(N, B)  # M은 마이크로배치 수
assert not ragged, "B (size of each microbatch) must divide total batch size"
K, ragged = divmod(M, S)  # K는 단계당 마이크로배치 수
assert not ragged, "S (number of stages) must divide number of microbatches"
print(f'{S} stages, {L // S} layer(s) per stage, {L} pipelined layers total')
print(f'{B} examples per microbatch, {M} microbatches total')
```

```{code-cell}
mesh = jax.make_mesh((S,), ('stages',), (Auto,))

def predict_pp(params, inputs):
  (W_first, b_first), inner_params, (W_last, b_last) = params
  inputs = jax.nn.relu(jnp.dot(inputs, W_first) + b_first)
  inputs = spmd_pipeline(lambda Wb, x: jax.nn.relu(x @ Wb[0] + Wb[1]),
                        inner_params, inputs)
  outputs = jnp.dot(inputs, W_last) + b_last
  return outputs

@jax.shard_map(in_specs=((jax.P(), jax.P('stages'), jax.P()), jax.P('stages')), out_specs=jax.P())
def loss_pp(params, batch):
  inputs, targets = batch
  predictions = predict_pp(params, inputs.reshape(K, B, -1)).reshape(K * B, -1)
  local_loss = jnp.mean(jnp.sum((predictions - targets)**2, axis=-1))
  return jax.lax.pmean(local_loss, 'stages')
```

```{code-cell}
def spmd_pipeline(fn, stage_params, inputs):
  stage = jax.lax.axis_index('stages')
  outputs = jnp.zeros_like(inputs) * jnp.nan
  state = jnp.zeros((L // S, B, F)) * jnp.nan
  for i in range(M+L-1):
    state = state.at[0].set(jnp.where(stage == 0, inputs[i % K], state[0]))
    state = jax.vmap(fn)(stage_params, state)
    outputs = outputs.at[(i-L+1) % K].set(jnp.where(stage == S-1, state[-1], outputs[(i-L+1) % K]))
    state, inputs, outputs = shift(i, state, inputs, outputs)
  outputs = jax.lax.ppermute(outputs, 'stages', [(i, (i+1) % S) for i in range(S)])
  return outputs

def shift(i, state, inputs, outputs):
  sh = lambda x, d: jax.lax.ppermute(x, 'stages', [(i, (i+d) % S) for i in range(S)])
  state = jnp.roll(state, +1, axis=0).at[0].set(sh(state[-1], +1))
  if (i % K) == (-1 % K):
    inputs = sh(inputs, +1)
  if ((i-L+1) % K) == (-1 % K):
    outputs = sh(outputs, +1)
  return state, inputs, outputs
```

```{code-cell}
first_params, *inner_params, last_params = params
from jax.sharding import NamedSharding

Ws, bs = zip(*inner_params)
params_stacked = jnp.stack(Ws), jnp.stack(bs)
first_params = jax.device_put(first_params, NamedSharding(mesh, jax.P()))
params_stacked = jax.device_put(params_stacked, NamedSharding(mesh, jax.P('stages')))
last_params = jax.device_put(last_params, NamedSharding(mesh, jax.P()))
params_ = first_params, params_stacked, last_params

batch_ = jax.device_put(batch, NamedSharding(mesh, jax.P('stages')))
```

```{code-cell}
jax.set_mesh(mesh)
print(jax.jit(loss_pp)(params_, batch_))
```

```{code-cell}
_ = jax.jit(jax.grad(loss_pp))(params_, batch_)   # 크래시 없이 실행되는지만 확인합니다
```
