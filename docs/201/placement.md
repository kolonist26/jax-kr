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

(jax-201-placement)=
# 데이터 배치

<!--* freshness: { reviewed: '2026-07-10' } *-->

모든 배열은 어딘가에 놓입니다. 장치 하나의 메모리에 있을 수도 있고, 여러 장치의 메모리에 나뉘어 있을 수도 있습니다. JAX에서 배치(placement)의 단위는 **메시(mesh)**, 즉 이름 붙은 축을 가진 격자로 배열된 장치의 집합입니다. 큰 프로그램에서는 배열마다 다른 메시에 배치하고 메시 사이에서 데이터를 옮기기도 합니다. 배열이 장치 하나에 놓이는 일상적인 경우는 장치가 하나뿐인 메시에 배치한 것일 뿐입니다. 이 문서에서는 배치가 기본적으로 어떻게 결정되는지, {func}`jax.device_put`으로 배치를 어떻게 제어하는지, 배열이 메시에 *커밋되었다*(committed)는 말이 무엇을 뜻하는지, 메시 사이에서 데이터를 어떻게 옮기는지 다룹니다.

메시의 여러 장치에 *걸쳐* 데이터를 배치하는 방식(샤딩, 파티션 스펙(partition spec), 병렬성)은 다음 문서인 {doc}`sharding`의 주제입니다. 여기서는 메시라는 개념만 있으면 충분합니다.

CPU에서 장치 여덟 개를 시뮬레이션하겠습니다:

```{code-cell}
import jax

jax.config.update('jax_num_cpu_devices', 8)

import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
```

다음은 장치 여덟 개를 모두 이름 붙은 축 하나를 따라 배열한 메시입니다:

```{code-cell}
full = jax.make_mesh((8,), ('x',))
full
```

{func}`jax.make_mesh`의 `devices` 인자를 사용해 같은 하드웨어의 일부로 더 작은 메시도 몇 개 만들어 보겠습니다. 절반씩 나눈 메시 두 개와 장치가 하나뿐인 메시 두 개입니다:

```{code-cell}
mesh_a = jax.make_mesh((4,), ('x',), devices=full.devices[:4])
mesh_b = jax.make_mesh((4,), ('x',), devices=full.devices[4:])

m0 = jax.make_mesh((1,), ('x',), devices=full.devices[:1])
m1 = jax.make_mesh((1,), ('x',), devices=full.devices[1:2])
```

## 기본 배치와 커밋

어디에 둘지 지정하지 않고 배열을 만들면 JAX는 적당한 곳에 배열을 배치하고 *커밋되지 않은(uncommitted)* 상태로 둡니다:

```{code-cell}
x = jnp.arange(4.0)
print(x.committed)
print(x.sharding)
```

커밋되지 않았다는 것은 배열이 그 위치에 묶여 있지 않다는 뜻입니다. 다른 곳에 커밋된 데이터와 함께 계산에 쓰이면 JAX가 배열을 그쪽으로 암묵적으로 옮깁니다.

배열을 의도한 곳에 배치하려면 {func}`jax.device_put`에 샤딩을 넘기세요. 샤딩은 메시와, 배열이 그 메시에 어떻게 배치되는지에 대한 설명을 합친 것입니다:

```{code-cell}
data = np.arange(8.0)
xa = jax.device_put(data, NamedSharding(mesh_a, jax.P('x')))
print(xa.committed)
print(xa.sharding.mesh == mesh_a)
```

이제 배열은 `mesh_a`에 **커밋되었고** 그 자리에 머무릅니다. 계산은 데이터를 따라가므로 `xa`에 대한 연산은 `mesh_a`의 장치에서 실행됩니다.

커밋은 JAX가 강제하는 약속입니다. *서로 다른* 메시에 커밋된 배열을 한 연산에서 함께 쓰면 오류가 발생합니다:

```{code-cell}
:tags: [raises-exception]

a = jax.device_put(1.0, NamedSharding(m0, jax.P()))
b = jax.device_put(2.0, NamedSharding(m1, jax.P()))

a + b  # 서로 다른 메시에 커밋되어 있습니다!
```

이는 의도된 동작입니다. 전송은 비용이 크므로, JAX는 사용자 모르게 데이터를 이리저리 옮기는 대신 어디로 옮길지 직접 밝히도록 합니다. 반면 커밋되지 않은 값은 자유롭게 따라갑니다:

```{code-cell}
c = jnp.float32(3.0)   # 커밋되지 않음
print((a + c).sharding)  # `a`가 커밋된 m0에서 실행됩니다
```

오래된 코드에서는 배열을 장치 하나에 커밋하는 `jax.device_put(x, some_device)`를 볼 수 있습니다. 이것도 같은 모델로, 장치가 하나뿐인 메시에 커밋하는 것과 같습니다.

## 메시 사이에서 데이터 옮기기

데이터를 배치하는 함수로 데이터를 옮길 수도 있습니다. 이미 배치된 배열에 다른 메시의 샤딩을 지정해 {func}`jax.device_put`을 호출하면 배열이 그 메시로 전송됩니다.

```{code-cell}
xb = jax.device_put(xa, NamedSharding(mesh_b, jax.P('x')))
print(xb.sharding.mesh == mesh_b)
```

서로 관련된 두 가지 작업이 있습니다:

- **메시 안에서 레이아웃 바꾸기**(장치는 같고 분할 방식만 다름)는 *재샤딩*(resharding)이라고 하며 {doc}`sharding`에서 다룹니다(`jax.reshard`, 그리고 같은 메시에서 새 스펙으로 호출하는 `device_put`을 참고하세요).
- **메시 바꾸기**, 즉 데이터를 다른 장치 집합으로 옮기는 작업은 이 문서의 주제이며, `jax.device_put`을 사용합니다.

한 가지 경우가 더 있습니다. 메시는 장치를 특정한 순서로 *배열*한 것이므로, 배열의 데이터를 같은 장치 집합에 두더라도 샤딩에서 장치 *순서*를 바꾸면 이 역시 메시를 바꾸는 것입니다. 따라서 재샤딩이 아니라 `device_put`에 해당합니다. 장치 순서가 다른 메시에 같은 파티션 스펙을 적용하면 각 장치에 할당되는 데이터가 달라지므로 데이터를 실제로 옮겨야 합니다.

```{code-cell}
mesh_rev = jax.make_mesh((8,), ('x',), devices=full.devices[::-1])

x = jax.device_put(np.arange(8.0), NamedSharding(full, jax.P('x')))
y = jax.device_put(x, NamedSharding(mesh_rev, jax.P('x')))  # 장치는 같고 순서만 다릅니다

def data_by_device(arr):
  return [float(s.data[0]) for s in sorted(arr.addressable_shards,
                                           key=lambda s: s.device.id)]

print(data_by_device(x))  # 장치 0, 1, ..., 7이 각각 담고 있는 값
print(data_by_device(y))
```

수학적인 값으로는 `x`와 `y`가 같지만 모든 원소의 위치가 바뀌었습니다. 장치 0은 이전에 `0.0`을 담고 있었지만 이후에는 `7.0`을 담고 있습니다. (`x`와 `y`는 서로 다른 메시에 커밋되어 있으므로, 앞에서 본 것처럼 한 연산에서 함께 쓰면 오류가 발생합니다.)

메시를 바꾸는 작업은 런타임 수준의 연산입니다. 이 절에서 설명한 모든 작업은 프로그램의 최상위 수준에서 일어납니다. 컴파일된 계산은 고정된 메시 하나에 속합니다. `jax.jit` 안에서는(또는 `jax.lax.scan`처럼 스테이징되는 제어 흐름 안에서는) 메시 위에서 배열의 *레이아웃*을 바꿀 수는 있지만, 데이터를 *다른* 메시로 옮길 수는 없습니다. `jit` 안에서 다른 메시로 `device_put`을 시도하면 오류가 발생합니다:

```{code-cell}
:tags: [raises-exception]

@jax.jit
def f(x):
  return jax.device_put(x, NamedSharding(mesh_b, jax.P('x')))

f(xa)  # 오류: jit 안에서는 다른 메시로 옮길 수 없습니다!
```

메시 사이의 이동은 런타임의 몫이며, 컴파일된 계산과 계산 사이에 Python에서 수행합니다. 아래의 파이프라인 예제에서 스테이지 간 전송을 모두 최상위 수준에서 구동하는 이유가 이것입니다.

JAX 런타임의 다른 기능과 마찬가지로 `device_put`은 비동기로 동작합니다({ref}`jax-201-async-dispatch` 참고). 즉시 반환되고, 전송은 Python이 다음에 하는 일과 동시에 진행됩니다. 장치마다 자신의 큐를 독립적으로 처리하므로, *서로 다른* 메시의 계산과 전송은 입력이 준비되기만 하면 병렬로 실행됩니다. 이 성질만으로도 컴파일러의 도움 없이 런타임 수준에서 파이프라인 병렬성을 표현할 수 있습니다. 각 스테이지를 서로 겹치지 않는 메시에 커밋하고, `device_put`으로 마이크로배치(microbatch)를 스테이지에서 스테이지로 옮기면 됩니다:

```{code-cell}
stage_meshes = [jax.make_mesh((2,), ('x',), devices=full.devices[2*i:2*i+2])
                for i in range(4)]

@jax.jit
def stage(x):
  return jnp.sin(x) + 1.0   # 스테이지별 실제 계산을 대신하는 예시입니다

microbatches = [np.full((256, 256), float(i)) for i in range(8)]

results = []
for mb in microbatches:
  for m in stage_meshes:
    mb = jax.device_put(mb, NamedSharding(m, jax.P('x')))
    mb = stage(mb)
  results.append(mb)

print(results[-1].sharding.mesh == stage_meshes[-1])
```

각 마이크로배치는 스테이지를 순서대로 거치도록 큐에 들어가지만, 큐는 서로 독립적입니다. 스테이지 1이 마이크로배치 0을 처리하는 동안 스테이지 0은 이미 마이크로배치 1을 시작한 상태이며, 전송은 계산과 겹쳐서 진행됩니다. (파이프라이닝을 더 깊이 다루는 내용은 {ref}`jax-301-refs`의 마이크로배치 기울기 누적 예제를 참고하세요.)

이 문서의 내용은 모두 멀티 프로세스로 일반화됩니다. 메시는 여러 호스트에 걸칠 수 있고 클러스터 장치의 일부만 포함할 수도 있으며, `jax.device_put`은 고속 인터커넥트를 통해 프로세스 경계를 넘어 메시 사이에서 데이터를 전송할 수 있습니다. 이에 관한 내용은 멀티 프로세스 시스템 문서인 {ref}`jax-501-multiprocess`를 참고하세요.

## 참고 사항

- 대상을 지정하지 않은 `jax.device_put(x)`는 JAX 배열이라면 커밋 여부와 관계없이 원래 자리에 그대로 두고, 그 밖의 값(NumPy 배열 등)은 기본 배치로 전송하되 커밋하지 않습니다.
- `jax.device_put`에 `donate=True`를 지정하면 가능한 경우 입력의 버퍼를 재사용합니다. `jit`의 버퍼 기부({ref}`jax-201-buffer-donation`)와 같은 취지입니다.
- 배치된 데이터는 호스트로 다시 가져올 수도 있습니다. `np.asarray(x)`는 장치 데이터를 호스트 메모리로 복사해 NumPy 배열로 만듭니다.

## 다음 단계

다음 문서인 {doc}`sharding`에서는 메시 *안에서* 일어나는 일을 다룹니다. 배열의 데이터를 메시의 장치들에 어떻게 분할하는지, 그리고 JAX가 프로그램 하나를 어떻게 장치별로 조율된 계산으로 바꾸는지 설명합니다.
