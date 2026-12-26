# 간단한 장치별 코드를 위한 `shard_map` (`shmap`)
*sholto@, sharadmv@, jekbradbury@, zhangqiaorjc@, mattjj@*

*2023년 1월*

**이 문서는 `shard_map`을 제안한 설계 문서입니다. 이 문서 대신 [최신 사용자 문서](https://docs.jax.dev/en/latest/notebooks/shard_map.html)를 찾고 계실 수도 있습니다.**

## 동기

JAX는 다중 장치 프로그래밍에 관한 두 가지 유파를 지원합니다:
1. **컴파일러, 운전대를 맡아 줘!** 컴파일러가 대량의 배열 함수를 여러 장치에 자동으로 분할하게 합니다.
2. **그냥 내가 뜻한 대로 쓰게 해 달라고, 젠장!** 장치별 코드와 명시적인 집합 통신 연산(collective)을 직접 작성합니다.

두 유파 모두에 훌륭한 API가 필요하며, 둘은 서로 배타적인 대안이 아니라 함께 조합할 수 있어야 합니다.

첫 번째 유파를 위해서는 `pjit`(지금은 그냥 `jit`)이라는 [차세대 API](https://docs.jax.dev/en/latest/parallel.html)가 있습니다. 하지만 두 번째 유파는 아직 그만큼 수준을 끌어올리지 못했습니다. `pmap`은 두 번째 유파를 따르지만, 시간이 지나면서 [치명적인 결함](#왜-pmap이나-xmap으로는-해결되지-않을까요)이 있다는 사실이 드러났습니다. `xmap`은 그 결함을 해결했지만, 장치별 형태(shape)를 온전히 제공하지는 않으며 다른 큰 아이디어도 여럿 담고 있습니다. 한편 [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)에서처럼, 집합 연산을 명시적으로 사용하는 장치별 프로그래밍에 대한 새로운 요구도 등장했습니다.

`shmap`으로 두 번째 유파의 수준을 끌어올릴 수 있습니다. `shmap`은 다음과 같습니다:
* 명시적인 집합 연산을 사용해 장치별 코드를 작성할 수 있는 간단한 다중 장치 병렬화 API입니다. 논리적 형태는 장치별 물리적 버퍼의 형태와 일치하고, 집합 연산은 장치 간 통신에 정확히 대응합니다.
* `xmap`을 특수화한 것으로, 기능을 줄이고 몇 가지를 조정했습니다.
* XLA SPMD Partitioner의 'manual' 모드를 꽤 직접적으로 드러낸 것입니다.
* 소리 내어 말하는 재미가 있는, 닥터 수스(Dr. Seuss) 풍의 이름입니다. `shard_map`, `shpecialized_xmap`, `sholto_map`, `sharad_map` 중 무엇의 약자라고 해도 됩니다.

**`pjit` 사용자에게** `shmap`은 보완적인 도구입니다. `pjit` 계산 안에서 사용해 일시적으로 "수동 집합 연산" 모드로 내려갈 수 있으며, 이는 컴파일러의 자동 분할에서 벗어나는 탈출구와 같습니다. 이렇게 하면 코드 대부분에서는 `pjit`의 편리함과 익숙한 NumPy 그대로의 프로그래밍 모델을 누리면서, 필요한 곳에서는 `shmap`으로 집합 통신을 직접 최적화할 수 있습니다. 두 방식의 장점을 모두 얻는 셈입니다!

**`pmap` 사용자에게** `shmap`은 모든 면에서 나은 업그레이드입니다. 기본적인 배치 데이터 병렬화를 조금도 어렵게 만들지 않으면서, 표현력과 성능이 더 뛰어나고 다른 JAX API와도 더 잘 조합됩니다.

실제 사용법을 더 알고 싶다면 [언제 `shmap`을 사용하고 언제 `pjit`을 사용해야 할까요?](#언제-shmap을-사용하고-언제-pjit을-사용해야-할까요)로 건너뛰세요.
애초에 왜 새로운 것이 필요한지, 또는 `pmap`의 문제가 무엇인지 궁금하다면 [왜 `pmap`이나 `xmap`으로는 해결되지 않을까요?](#왜-pmap이나-xmap으로는-해결되지-않을까요)로 건너뛰세요.
아니면 다음 섹션을 계속 읽으면서 `shmap` 예제 몇 가지와 API 명세를 살펴보세요.


## 그럼 `shmap`을 만나 봅시다!

### 요약 예제 (자세한 설명은 뒤에 나옵니다)

끝내주죠:

```python
from functools import partial

import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
from jax.experimental.shard_map import shard_map

mesh = jax.make_mesh((4, 2), ('i', 'j'))

a = jnp.arange( 8 * 16.).reshape(8, 16)
b = jnp.arange(16 * 32.).reshape(16, 32)

@partial(shard_map, mesh=mesh, in_specs=(P('i', 'j'), P('j', None)),
         out_specs=P('i', None))
def matmul_basic(a_block, b_block):
  # a_block: f32[2, 8]
  # b_block: f32[8, 32]
  z_partialsum = jnp.dot(a_block, b_block)
  z_block = jax.lax.psum(z_partialsum, 'j')
  return z_block

c = matmul_basic(a, b)  # c: f32[8, 32]
```

다음 사항에 주목하세요:
* `pmap`과 달리, 여러 축에 걸쳐 병렬화할 때 중첩(또는 `axis_index_groups`)이 필요 없습니다.
* `pmap`이나 hard-`xmap`과 달리 호출하는 쪽에서 형태를 바꿀 필요가 없으며, (hard가 아닌) `xmap`과 달리 논리적 형태가 장치별 물리적 형태에 대응합니다.
* `pmap`과 달리, `mesh`를 사용해 장치 배치를 정밀하게 제어합니다.
* `xmap`과 달리, 논리와 물리 모두에 축 이름 집합 하나만 사용합니다.
* `pmap`과 달리, 결과는 `pjit`에 효율적으로 전달할 수 있는 `jax.Array`입니다.
* `pmap`과 달리, 같은 코드가 `pjit`/`jit` 안에서도 효율적으로 동작합니다.
* `xmap`의 현재 구현과 달리, 이 코드는 즉시 실행되므로 중간에 `pdb`로 들어가 값을 출력할 수 있습니다(다만 설계상으로는 순차 스케줄이 없는 `xmap`도 원칙적으로 즉시 실행될 수 있습니다).

다음은 결과가 완전히 샤딩되는 또 다른 행렬 곱셈 변형입니다:

```python
@partial(shard_map, mesh=mesh, in_specs=(P('i', 'j'), P('j', None)),
         out_specs=P('i', 'j'))
def matmul_reduce_scatter(a_block, b_block):
  # c_partialsum: f32[8/X, 32]
  c_partialsum = jnp.matmul(a_block, b_block)
  # c_block: f32[8/X, 32/Y]
  c_block = jax.lax.psum_scatter(c_partialsum, 'j', scatter_dimension=1, tiled=True)
  return c_block

c = matmul_reduce_scatter(a, b)
```

### 천천히, 기초부터 시작합시다!

#### 배열 축에 대해 랭크를 줄이는 맵과 랭크를 유지하는 맵

`pmap`(그리고 `vmap`과 `xmap`)은 각 배열 입력을 한 축을 따라 풀어내고(예: 2차원 행렬을 1차원 행들로 풀기), 각 조각에 본문 함수를 적용한 뒤, 결과를 다시 쌓는 것으로 생각할 수 있습니다. 적어도 집합 연산이 관여하지 않을 때는 그렇습니다:

```python
pmap(f, in_axes=[0], out_axes=0)(xs) == jnp.stack([f(x) for x in xs])
```

예를 들어 `xs`의 형태가 `f32[8,5]`라면 각 `x`의 형태는 `f32[5]`이고, 각 `f(x)`의 형태가 `f32[3,7]`이라면 최종적으로 쌓은 결과 `pmap(f)(xs)`의 형태는 `f32[8,3,7]`이 됩니다. 즉 본문 함수 `f`를 적용할 때마다 `pmap(f)`의 대응하는 인자보다 축이 하나 적은 입력을 인자로 받습니다. 이를 입력을 풀고 출력을 쌓는 *랭크를 줄이는 맵*이라고 할 수 있습니다.

`f`의 논리적 적용 횟수는 매핑하는 입력 축의 크기로 결정됩니다. 예를 들어 크기가 8인 입력 축에 걸쳐 매핑하면, 의미론적으로 함수가 논리적으로 8번 적용되며, pmap에서는 각각이 항상 이를 물리적으로 계산하는 장치 8개에 대응합니다.

반면 `shmap`은 이렇게 랭크를 줄이지 않습니다. 대신 입력 축을 따라 블록으로 자르고(즉 "이어 붙이기를 되돌리고(unconcatenate)"), 본문 함수를 적용한 뒤, 결과를 다시 이어 붙이는 것으로 생각할 수 있습니다(역시 집합 연산이 관여하지 않을 때의 이야기입니다):

```python
devices = np.array(jax.devices()[:4])
m = Mesh(devices, ('i',))  # mesh.shape['i'] = 4

shard_map(f, m, in_specs=P('i'), out_specs=P('i'))(y)
==
jnp.concatenate([f(y_blk) for y_blk in jnp.split(y, 4)])
```

`jnp.split`은 입력을 랭크가 같고 크기가 균일한 블록으로 자른다는 점을 떠올려 보세요. 따라서 위 예제에서 `y`의 형태가 `f32[8,5]`라면 각 `y_blk`의 형태는 `f32[2,5]`이고, 각 `f(y_blk)`의 형태가 `f32[3,7]`이라면 최종적으로 이어 붙인 결과 `shard_map(f, ...)(y)`의 형태는 `f32[12,7]`이 됩니다. 즉 `shmap`(`shard_map`)은 입력의 샤드, 다시 말해 블록에 걸쳐 매핑합니다. 이를 입력을 자르고 출력을 이어 붙이는 *랭크를 유지하는 맵*이라고 할 수 있습니다.

`f`의 논리적 적용 횟수는 입력 축의 크기가 아니라 메시의 크기로 결정됩니다. 예를 들어 전체 크기가 4인(즉 장치 4개에 걸친) 메시가 있으면, 의미론적으로 함수가 논리적으로 4번 적용되며, 각각은 이를 물리적으로 계산하는 장치 4개에 대응합니다.

#### `in_specs`로 각 입력이 분할(unconcatenate)되고 타일링되는 방식 제어하기

각 `in_specs`는 `PartitionSpec`을 사용해 대응하는 입력 배열의 일부 축을 이름으로 메시 축과 연결하며, 그 입력을 본문 함수가 적용될 블록으로 어떻게 분할할지(즉 이어 붙이기를 어떻게 되돌릴지) 나타냅니다. 이 연결이 샤드의 크기를 결정합니다. 입력 축이 메시 축과 연결되면, 입력은 그 논리 축을 따라 해당 메시 축의 크기와 같은 수의 조각으로 분할됩니다. (입력 배열 축의 크기가 해당 메시 축의 크기로 나누어떨어지지 않으면 오류입니다.) 입력의 pspec이 어떤 메시 축 이름을 언급하지 않으면 그 메시 축에 걸쳐서는 분할되지 않습니다. 예를 들면 다음과 같습니다:

```python
devices = np.array(jax.devices())
m = Mesh(devices.reshape(4, 2), ('i', 'j'))

@partial(shard_map, mesh=m, in_specs=P('i', None), out_specs=P('i', 'j'))
def f1(x_block):
  print(x_block.shape)
  return x_block

x1 = np.arange(12 * 12).reshape(12, 12)
y = f1(x1)  # (3,12)를 출력합니다
```

여기서 입력 pspec은 메시 축 이름 `'j'`를 언급하지 않았으므로, 어떤 입력 배열 축도 그 메시 축에 걸쳐 분할되지 않습니다. 마찬가지로 입력 배열의 두 번째 축은 어떤 메시 축과도 연결되지 않았으므로(따라서 분할되지 않았으므로), `f1`을 적용할 때는 그 축을 따라 입력 전체를 보게 됩니다.

입력 pspec에서 언급되지 않은 메시 축이 있으면, 모든 메시 축을 언급하는 대신 호출하는 쪽에서 `jnp.tile`을 수행하는 덜 효율적인 프로그램으로 언제든 다시 쓸 수 있습니다. 예를 들면 다음과 같습니다:

```python
@partial(shard_map, mesh=m, in_specs=P('i', 'j'), out_specs=P('i', 'j'))
def f2(x_block):
  print(x_block.shape)
  return x_block

x = np.arange(12 * 12).reshape(12, 12)
x_ = jnp.tile(x, (1, mesh.axis_size['j']))  # x_의 형태는 (12, 24)입니다
y = f2(x_)  # (3,12)를 출력하며, f1(x) == f2(x_)입니다
```

다시 말해, 각 입력 pspec은 각 메시 축 이름을 정확히 한 번씩 언급해야 하는 것이 아니라 0번 또는 1번 언급할 수 있으므로, `shard_map`의 입력에는 `jnp.split`뿐 아니라 `jnp.tile`도 내장되어 있다고 할 수 있습니다. 적어도 논리적으로는 그렇습니다(인자의 물리적 샤딩 레이아웃에 따라서는 타일링을 물리적으로 수행할 필요가 없을 수도 있습니다). 사용할 타일링은 유일하지 않습니다. 첫 번째 축을 따라 타일링하고 pspec `P(('j', 'i'), None)`을 사용할 수도 있었습니다.

각 장치에 적절한 데이터의 복사본이 있어야 하므로, 입력에서는 물리적인 데이터 이동이 일어날 수 있습니다.

#### `out_specs`로 이어 붙이기, 블록 전치, 타일링 해제를 통해 각 출력이 조립되는 방식 제어하기

입력 쪽과 마찬가지로, 각 `out_specs`는 대응하는 출력 배열의 일부 축을 이름으로 메시 축과 연결하며, 출력 블록(본문 함수의 적용마다 하나, 다시 말해 물리적 장치마다 하나)을 어떻게 다시 조립해 최종 출력 값을 만들지 나타냅니다. 예를 들어 위의 `f1`과 `f2` 예제에서 `out_specs`는 두 축 모두를 따라 블록 결과를 이어 붙여 최종 출력을 만들라는 뜻이며, 두 경우 모두 형태가 `(12,24)`인 배열 `y`가 나옵니다. (본문 함수의 출력 형태, 즉 출력 블록의 형태가 대응하는 출력 pspec이 기술하는 이어 붙이기를 하기에 랭크가 너무 작으면 오류입니다.)

출력 pspec에서 메시 축 이름을 언급하지 않으면 *타일링 해제(un-tiling)를* 나타냅니다. 사용자가 어떤 메시 축 이름을 언급하지 않은 출력 pspec을 작성한다면, 그 메시 축을 따라 출력 블록이 모두 같다고 약속하는 것입니다. 따라서 (그 메시 축을 따라 모든 블록을 이어 붙이는 대신) 그 축에서 블록 하나만 출력에 사용됩니다. 예를 들어 위와 같은 메시를 사용하면 다음과 같습니다:

```python
x = jnp.array([[3.]])

z = shard_map(lambda: x, mesh=m, in_specs=(), out_specs=P('i', 'j'))()
print(z)  # jnp.tile(x, (4, 2))와 같은 결과를 출력합니다

z = shard_map(lambda: x, mesh=m, in_specs=(), out_specs=P('i', None))()
print(z)  # jnp.tile(x, (4, 1)) 또는 그냥 jnp.tile(x, (4,))와 같은 결과를 출력합니다

z = shard_map(lambda: x, mesh=m, in_specs=(), out_specs=P(None, None))()
print(z)  # jnp.tile(x, (1, 1)), 즉 x와 같은 결과를 출력합니다
```

본문 함수가 배열 값을 클로저로 캡처하는 것은, 그 값을 입력 pspec이 `P(None, None)`인 인자로 전달하는 것과 같다는 점에 주목하세요. 앞의 예제들과 더 비슷한 또 다른 예를 보겠습니다:

```python
@partial(shard_map, mesh=m, in_specs=P('i', 'j'), out_specs=P('i', None))
def f3(x_block):
  return jax.lax.psum(x_block, 'j')

x = np.arange(12 * 12).reshape(12, 12)
y3 = f3(x)
print(y3.shape)  # (12,6)
```

결과의 두 번째 축 크기는 6으로, 입력의 두 번째 축 크기의 절반이라는 점에 주목하세요. 이 경우 출력 pspec에서 메시 축 이름 `'j'`를 언급하지 않아 표현한 타일링 해제가 안전한 이유는, 집합 연산 `psum`이 해당 메시 축을 따라 각 출력 블록이 같도록 보장하기 때문입니다. 다음은 출력 pspec에서 언급하는 메시 축을 바꿔 본 예제 두 개입니다:

```python
@partial(shard_map, mesh=m, in_specs=P('i', 'j'), out_specs=P(None, 'j'))
def f4(x_block):
  return jax.lax.psum(x_block, 'i')

x = np.arange(12 * 12).reshape(12, 12)
y4 = f4(x)
print(y4.shape)  # (3,12)


@partial(shard_map, mesh=m, in_specs=P('i', 'j'), out_specs=P(None, None))
def f5(x_block):
  return jax.lax.psum(x_block, ('i', 'j'))

y5 = f5(x)
print(y5.shape)  # (3,6)
```
물리적인 측면에서 보면, 출력 pspec에서 메시 축 이름을 언급하지 않으면 출력 장치 버퍼로부터 그 메시 축을 따라 복제된 레이아웃을 가진 `Array`가 조립됩니다.

타일링을 해제할 메시 축을 따라 출력 블록이 실제로 같은지, 다시 말해 대응하는 물리적 버퍼의 값이 같아서 하나의 논리 배열에 대한 복제된 레이아웃으로 해석할 수 있는지는 런타임에 검사하지 않습니다. 하지만 잘못되었을 가능성이 있는 모든 프로그램에 대해 오류를 발생시키는 정적 검사 메커니즘을 제공할 수는 있습니다.

`out_specs`는 메시 축 이름을 0번 또는 1번 언급할 수 있고 어떤 순서로든 언급할 수 있으므로, `shard_map`의 출력에는 `jnp.concatenate`뿐 아니라 타일링 해제와 블록 전치도 내장되어 있다고 할 수 있습니다.

출력에서는 출력 pspec이 무엇이든 물리적인 데이터 이동이 일어날 수 없습니다. `out_specs`는 블록 출력을 `Array`로 어떻게 조립할지, 물리적으로는 여러 장치에 걸친 버퍼를 하나의 논리적 `Array`의 물리적 레이아웃으로 어떻게 해석할지를 나타낼 뿐입니다.

### API 명세


```python
from jax.sharding import Mesh
Specs = PyTree[PartitionSpec]

def shard_map(f: Callable, mesh: Mesh, in_specs: Specs, out_specs: Specs
          ) -> Callable:
  ...
```
여기서 각 항목은 다음과 같습니다:
* `mesh`는 `xmap`과 `sharding.NamedSharding`에서와 마찬가지로 배열로 배치되고 축 이름이 붙은 장치들을 나타냅니다.
* `in_specs`와 `out_specs`는 `mesh`의 축 이름(`xmap`에서와 같은 별도의 논리적 이름이 아님)을 [아핀(affine)하게](https://en.wikipedia.org/wiki/Substructural_type_system) 언급할 수 있는 `PartitionSpec`입니다. 각각 입력을 자르는(이어 붙이기를 되돌리는) 방식과 출력을 이어 붙이는 방식을 표현합니다(`pmap`과 `xmap`처럼 풀고 쌓는 것이 아닙니다). 언급하지 않은 이름은 각각 복제와 타일링 해제(복제되었다고 단언하니-복사본-하나만-주세요)에 해당합니다.
* `f`에 전달되는 인자의 형태는 `f`에 `shard_map`을 적용한 함수에 전달되는 인자와 랭크가 같습니다(랭크가 줄어드는 `pmap`, `xmap`과는 다릅니다). `f`에 전달되는 인자의 형태는 `f`에 `shard_map`을 적용한 함수의 대응하는 인자 형태 `shape`와 대응하는 `PartitionSpec` spec으로부터 대략 `tuple(sz // (1 if n is None else mesh.shape[n]) for sz, n in zip(shape, spec))`로 계산됩니다.
* `f`의 본문에서는 `mesh`의 이름을 사용해 집합 연산을 적용할 수 있습니다.

`shmap`은 기본적으로 즉시 실행됩니다. 즉 계산을 프리미티브 단위로 디스패치하므로, 완전히 복제된 값에 대해 Python 제어 흐름을 사용할 수 있고 대화형 `pdb` 디버깅으로 어떤 값이든 출력할 수 있습니다. `shmap`을 적용한 함수를 스테이징하여 처음부터 끝까지 컴파일하려면 `jit`으로 감싸기만 하면 됩니다. 그 결과 `shmap`에는 현재의 `xmap`이나 `pmap`과 달리 자체적인 디스패치 및 컴파일 경로가 없으며, 그저 `jit` 경로를 사용합니다.

바깥쪽의 `jit` 등에 의해 스테이징될 때 `shmap`을 StableHLO로 로우어링(lowering)하는 과정은 간단합니다. 입력에서 '수동 SPMD 모드'로 전환하고 출력에서 다시 되돌리기만 하면 됩니다. (부분적으로 수동이고 부분적으로 자동인 모드는 현재 지원할 계획이 없습니다.)

효과(effect)와의 상호작용은 `pmap`과 같습니다.

자동 미분과의 상호작용도 `pmap`과 같습니다(`xmap`이 시도했던 새로운 의미론은 시도하지 않습니다. 그 의미론은 매핑되지 않은 중간값과 그에 따른 `grad`의 `reduce_axes`를 두고, `psum`이 `psum`이 아니라 `pbroadcast`로 전치되게 하는 것에 해당합니다). 하지만 그 때문에 `pmap`의 미해결 문제도 물려받습니다. 어떤 경우에는 `psum`을 `psum`으로 전치하여 순방향 패스의 `psum`에 대응하는 역방향 패스 `psum`을 수행하는 대신, 선형성을 활용해 역방향 패스의 `psum`을 역방향 패스의 다른 곳으로 옮기는 편이 유리할 수 있습니다. 많은 고급 `pmap` 사용자는 `custom_vjp`로 `psum_idrev`와 `id_psumrev` 함수를 구현해 이 문제를 해결했습니다. 하지만 실수로 둘의 짝이 맞지 않는 상태로 두기 쉽기 때문에, 이 기법은 발등을 찍는 도끼 정도가 아니라 대포에 가깝습니다. 이 기능을 더 안전한 방식으로 제공할 방법에 대한 아이디어가 몇 가지 있습니다.

## 언제 `shmap`을 사용하고 언제 `pjit`을 사용해야 할까요?

한 가지 철학은 이렇습니다. 프로그램은 거의 언제나 `jit==pjit`으로 작성하는 편이 더 간단합니다. 하지만 프로그램의 특정 부분이 컴파일러에 의해 충분히 최적화되지 않는다면, `shmap`으로 내려가세요!


### 현실적인 예제

다음은 2차원 가중치 수집(2D weight gathered) 패턴([논문](https://arxiv.org/abs/2211.05102) 5쪽 3.2.3절)을 사용하는 트랜스포머 레이어 패스에서 `shmap`이 어떤 모습일지 보여 줍니다:

```python
def matmul_2D_wg_manual(xnorm, q_wi, layer):
  '''Calls a custom manual implementation of matmul_reducescatter'''
  # [batch, maxlen, embed.X] @ [heads.YZ, embed.X, q_wi_per_head]
  # -> (matmul)
  # -> [batch, maxlen, heads.YZ, q_wi_per_head]{x unreduced}
  # -> (x에 걸쳐 X개의 헤드, B개의 배치로 reducescatter)
  # -> [batch, maxlen, heads.YZX, q_wi_per_head]
  with jax.named_scope('q_wi'):
    xnorm = intermediate_dtype(xnorm)
    q_wi = matmul_reducescatter(
        'bte,hed->bthd',
        xnorm,
        params.q_wi,
        scatter_dimension=(0, 2),
        axis_name='i',
        layer=layer)
   return q_wi


import partitioning.logical_to_physical as l2phys

def pjit_transformer_layer(
    hparams: HParams, layer: int, params: weights.Layer, sin: jnp.ndarray,
    cos: jnp.ndarray, kv_caches: Sequence[attention.KVCache],
    x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Forward pass through a single layer, returning output, K, V."""

  def my_layer(t, axis=0):
    """Gets the parameters corresponding to a given layer."""
    return lax.dynamic_index_in_dim(t, layer, axis=axis, keepdims=False)

  # 2D: [batch.Z, time, embed.XY]
  x = _with_sharding_constraint(
      x, ('residual_batch', 'residual_time', 'residual_embed'))
  xnorm = _layernorm(x)
  # 2D: [batch, time, embed.X]
  xnorm = _with_sharding_constraint(
      xnorm, ('post_norm_batch', 'time', 'post_norm_embed'))
  # 최적화하고 싶은 곳에서 수동 모드로 전환합니다
  if manual:
    q_wi = shard_map(matmul_2D_wg_manual, mesh
                in_specs=(l2phys('post_norm_batch', 'time', 'post_norm_embed'),
                          l2phys('layers', 'heads', 'embed', 'q_wi_per_head')),
                out_specs=l2phys('post_norm_batch', 'time', 'heads', 'q_wi_per_head'))(xnorm, q_wi, layer)
  else:
    q_wi = jnp.einsum('bte,hed->bthd', xnorm, my_layer(params.q_wi))
    # 2D: [batch, time, heads.YZX, None]
    q_wi = _with_sharding_constraint(q_wi,
                                   ('post_norm_batch', 'time', 'heads', 'qkv'))
  q = q_wi[:, :, :, :hparams.qkv]
  q = _rope(sin, cos, q)
  # https://arxiv.org/pdf/2002.05202.pdf 와 달리 PaLM은 swiGLU를
  # 2/3로 줄인 차원이 아니라 전체 d_ff 차원으로 구현합니다
  wi0 = q_wi[:, :, :, hparams.qkv:hparams.qkv + (hparams.ff // hparams.heads)]
  wi1 = q_wi[:, :, :, hparams.qkv + (hparams.ff // hparams.heads):]
  kv = jnp.einsum('bte,ezd->btzd', xnorm, my_layer(params.kv))
  k = kv[:, :, 0, :hparams.qkv]
  v = kv[:, :, 0, hparams.qkv:]
  k = _rope(sin, cos, k)

  y_att = jnp.bfloat16(attention.attend(q, k, v, kv_caches, layer))

  y_mlp = special2.swish2(wi0) * wi1
  # 2D: [batch, time, heads.YZX, None]
  y_mlp = _with_sharding_constraint(y_mlp,
                                    ('post_norm_batch', 'time', 'heads', None))

  y_fused = jnp.concatenate([y_att, y_mlp], axis=-1)
  # mlp의 후반부와 셀프 어텐션 프로젝션을 병렬로 수행합니다
  y_out = jnp.einsum('bthd,hde->bte', y_fused, my_layer(params.o_wo))
  # 2D: [batch.Z, time, embed.XY]
  y_out = _with_sharding_constraint(
      y_out, ('residual_batch', 'residual_time', 'residual_embed'))
  z = y_out + x
  z = _with_sharding_constraint(
      z, ('residual_batch', 'residual_time', 'residual_embed'))
  return z, k, v
```

아래 프로파일에서는 첫 번째와 두 번째 행렬 곱셈이 모두 수동으로 로우어링한 버전으로 교체되었으며, 계산(퓨전)이 통신(ppermute)과 완전히 겹쳐 있습니다! 지연 시간에 최적화된 변형을 사용하고 있음을 알려 주는 재미있는 단서는 ppermute 픽셀이 들쭉날쭉하다는 점입니다. 서로 반대 방향의 ICI 축을 사용하는 두 ppermute가 동시에 겹쳐서 실행되고 있기 때문입니다!

all-to-all은 겹치기가 훨씬 어려워서 이번에는 손대지 않았습니다.

<img width="1085" alt="image" src="https://user-images.githubusercontent.com/1458824/216507137-adc35a1f-a76c-4704-a62d-389b42771090.png">

## 왜 `pmap`이나 `xmap`으로는 해결되지 않을까요?

`pmap`은 JAX의 첫 다중 장치 병렬화 API였습니다. 장치별 코드와 명시적 집합 연산이라는 유파를 따릅니다. 하지만 오늘날의 프로그램에는 적합하지 않은 큰 단점이 있었습니다:
* **여러 축을 매핑하려면 `pmap`을 중첩해야 했습니다.** 중첩된 `pmap`은 작성하기 번거로울 뿐 아니라, 데이터와 계산의 장치 배치를 제어하기도(심지어 예측하기도) 어렵게 만들고, 데이터 샤딩을 보존하기도 어렵게 만듭니다(다음 두 항목 참고). 오늘날의 프로그램에는 여러 축에 걸친 병렬화가 필요합니다.
* **장치 배치를 제어할 수 없었습니다.** 특히 여러 축에 걸쳐 병렬화할 때는, 그 축들이 하드웨어 자원 및 통신 토폴로지와 어떻게 맞물리는지를 프로그래머가 제어해야 합니다. 하지만 (중첩된) `pmap`은 매핑된 프로그램 인스턴스를 하드웨어에 배치하는 방식을 제어할 수단을 제공하지 않습니다. 사용자가 제어할 수 없는 자동 장치 순서가 있을 뿐입니다. ([Gopher](https://arxiv.org/abs/2112.11446)가 `axis_index_groups`와 중첩하지 않은 `pmap` 하나를 사용한 것은, 본질적으로 여러 병렬화 축을 하나로 평탄화하여 이 문제를 우회하려는 꼼수였습니다.)
* **`jit`/`pjit`과의 조합성.** `pmap`에 `jit`을 적용하는 것은 성능을 망치기 쉬운 함정이며, `pmap`을 중첩하는 것이나 `pmap`에 `scan` 등을 적용하는 것도 마찬가지입니다. 안쪽 `pmap`에서 반환될 때 샤딩이 보존되지 않기 때문입니다. 샤딩을 보존하려면 jaxpr에 대한 패턴 매칭을 통해, 완벽하게 중첩된 pmap이나 `jit` 바로 안에 있는 pmap을 다루고 있음을 보장해야 할 것입니다. 게다가 `pmap`은 XLA replica를 대상으로 하고 `pjit`은 XLA SPMD Partitioner를 대상으로 하며 이 둘을 조합하기는 어려우므로, 여기서는 `pjit`도 도움이 되지 않았습니다.
* **`jax.Array` 호환성(그리고 그에 따른 `pjit` 호환성).** `pmap`의 의미론은 이어 붙이기가 아니라 쌓기이므로 `pmap` 출력의 샤딩은 `Shardings` / `OpShardings`로 표현할 수 없습니다. 그래서 현재로서는 호스트를 거치거나 형태를 바꾸는 계산을 디스패치하지 않고는 `pmap` 계산의 출력을 `pjit` 계산에 전달할 수 없습니다.
* **멀티 컨트롤러 의미론(그리고 그에 따른 `pjit` 호환성).** 멀티 컨트롤러 `pmap`은 컨트롤러에 걸쳐 값을 이어 붙입니다. 이는 잘 동작하지만 단일 컨트롤러 `pmap`의 쌓기 의미론과는 다릅니다. 더 현실적인 문제는, 멀티 컨트롤러 `pjit`에서처럼 완전히 주소 지정 가능하지 않은 `jax.Array`를 입력과 출력으로 사용할 수 없다는 점입니다.
* **즉시 실행(eager) 모드.** `pmap`은 즉시 실행을 우선하도록 만들지 않았습니다. 결국 (4년도 더 지나서!) `disable_jit()`을 통한 즉시 실행을 추가하기는 했지만, `pmap`에는 `jit`이 융합되어 있으므로 자체적인 컴파일 및 디스패치 경로가 있습니다(실제로는 디스패치 경로가 두 개입니다. `Tracer`를 처리하는 Python 경로와, 원시 `Array` 입력에서 성능을 내기 위한 C++ 경로입니다!). 이는 구현에 큰 부담이 됩니다.
* **호출하는 쪽에서 형태를 바꿔야 합니다.** 장치 8개에서 `pmap`을 사용하는 전형적인 사례는, 크기가 128인 배치 축에서 시작해 형태를 바꿔 크기가 (8, 16)인 두 축으로 나눈 다음 첫 번째 축에 걸쳐 `pmap`을 적용하는 것입니다. 이런 형태 변경은 번거롭고, 컴파일러가 이를 뷰가 아닌 복사로 해석하는 경우가 많아 메모리와 시간 사용량이 늘어납니다.

배치 데이터 병렬화만 한다면 이런 단점이 그리 심각하지 않습니다. 하지만 더 많은 병렬화가 필요해지면 `pmap`으로는 도저히 감당할 수 없습니다!

`xmap`은 `pmap`의 차세대 진화형으로서 길을 닦았고, 이러한 문제를 (거의) 모두 해결했습니다. `shmap`은 `xmap`의 발자취를 따라 본질적으로 같은 방식으로 이 문제들을 해결합니다. 실제로 `shmap`은 `xmap`의 특수한 부분집합(일부에서 "hard `xmap`" 부분집합이라 부르는 것)에 몇 가지 조정을 더한 것과 같습니다.

초기 프로토타입에서는 `shmap`을 `xmap`과 별개의 프리미티브로 구현하기로 했습니다. 지원하는 기능의 집합을 제한하면 핵심 기능에 집중하기 쉽기 때문입니다. 예를 들어 `shmap`은 매핑되지 않은 중간값을 허용하지 않으므로, 이름 있는 축과 자동 미분 사이의 상호작용을 걱정하지 않아도 됩니다. 나아가 모든 기능 쌍의 상호작용을 따져 볼 필요가 없으므로, 즉시 실행 모드 지원처럼 현재 `xmap`에 구현된 것을 넘어서는 기능을 추가하기도 더 쉽습니다.

`shmap`과 `xmap`은 로우어링 코드의 상당 부분을 공유합니다. 앞으로 사용 양상이 어떻게 변하는지에 따라 둘을 합치거나, 아예 `shmap`에만 집중하는 것도 고려할 수 있습니다.
