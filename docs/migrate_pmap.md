---
orphan: true
---

(migrate-pmap)=

# 새로운 `jax.pmap`으로 마이그레이션하기

## 무엇이 바뀌나요?

JAX 0.8.0부터 `jax.pmap`의 기본 구현은 `jax.jit`과 [`jax.shard_map`](https://docs.jax.dev/en/latest/notebooks/shard_map.html)을 기반으로 합니다. 새 구현은 원래 구현을 완벽하게 대체하지는 **않습니다**. 이 문서에서는 문제를 겪는 사용자를 위한 지침을 제공합니다.

이 변경으로 `jax.pmap`이 JAX 샤딩과 잘 통합되고 구현이 단순해집니다(자세한 이유는 {doc}`jep/14273-shard-map`을 참고하세요).

## 도와주세요! 당장 고쳐야 해요!

**중요**: 이 옵션은 영구적인 해결책이 아닙니다. 2026년 1월 15일까지는 다음 중 한 가지 방법으로 `jax.pmap`의 이전 버전을 일시적으로 사용할 수 있습니다:

- 셸 환경 변수 `JAX_PMAP_SHMAP_MERGE`를 거짓에 해당하는 값(예: 0)으로 설정합니다.
- 코드에서 `absl-py`로 플래그를 파싱한다면 불리언 플래그 `--jax_pmap_shmap_merge`를 거짓에 해당하는 값으로 설정합니다.
- 메인 파일이나 `jax.pmap`을 호출하기 전 아무 곳에나 다음 구문을 넣습니다:
  ```python
  import jax
  jax.config.update("jax_pmap_shmap_merge", False)
  ```

**참고**: 새로운 `jax.pmap`에서 문제를 최대한 빨리 해결할 수 있도록, 재현 코드와 함께 [버그](https://github.com/jax-ml/jax/issues)를 등록하고 [@danielsuo](https://github.com/danielsuo/)를 태그해 주세요.

## 새로운 `jax.pmap`에 맞게 코드를 고치려면 어떻게 하나요?

아래에는 지금까지 수집한 일반적인 오류와 해결 방법을 정리했습니다. `jax_pmap_shmap_merge=False`를 설정하는 것보다 손이 많이 가지만 더 장기적인 해결책입니다. 그래도 새로운 코드나 중요한 코드는 `jax.shard_map`으로 마이그레이션하는 것을 권장합니다.

### `ValueError: Received incompatible devices ...`

#### 예

```
ValueError: Received incompatible devices for jitted computation. Got argument a
of allclose with shape float32[100] and device ids [0] on platform TPU and
argument b of allclose with shape float32[100] and device ids [0, 1] on platform
TPU
```

#### 발생하는 이유

- `jax.pmap`은 이제 `jax.jit`이나 `jax.shard_map`처럼 입력을 암묵적으로 재샤딩하지 않습니다. 따라서 입력이 `jax.pmap`이 예상하는 것과 다르게 샤딩되어 있으면 오류가 발생합니다.

#### 해결 방법

- 문제가 되는 입력을 명시적으로 재샤딩하도록 `jax.device_put`에 적절한 `jax.NamedSharding`을 전달합니다.
- 또는 `jax.pmap`의 메시와 예상 입력 샤딩이 피연산자와 일치하도록 적절한 `in_axes`, `backend`, `devices` 키워드를 사용해 `jax.pmap`을 다시 정의합니다.

### `ValueError: The context mesh ... should match the mesh passed to shard_map`

#### 예

```
ValueError: The context mesh AbstractMesh('x': 1, axis_types=(Manual,),
device_kind=TPU v3, num_cores=1) should match the mesh passed to shard_map
Mesh('y': 4, axis_types=(Auto,))
```

#### 발생하는 이유

- 이 오류는 여러 `jax.pmap`을 중첩할 때 나타날 수 있습니다. `jax.pmap` API는 안쪽의 `jax.pmap` 호출에 대해 아무것도 알 수 없고 따라서 안쪽 메시 축도 알 수 없으므로, 이 동작은 더 이상 지원되지 않습니다.

#### 해결 방법

- `jax.shard_map`으로 마이그레이션합니다. `jax.shard_map` 하나로 입력의 여러 축을 따라 병렬화할 수 있으며, 각 축은 장치 메시의 해당 축에 배정됩니다.
- 또는 `jax.shard_map` 호출을 중첩하거나 `jax.smap`을 사용할 수 있습니다. `jax.smap`을 사용하면 한 번에 메시 축 하나씩 [수동 병렬화](https://docs.jax.dev/en/latest/notebooks/shard_map.html) 모드로 들어가기가 더 쉽습니다. 이 방식을 쓰면 중첩된 병렬화가 크게 단순해집니다.

### `JaxRuntimeError: INVALID_ARGUMENT: CopyArrays ... same size`

#### 예

```
jax.errors.JaxRuntimeError: INVALID_ARGUMENT: CopyArrays only supports
destination device list of the same size as the array device lists.
```

#### 발생하는 이유

- 이 오류는 멀티 호스트 환경(즉, `jax.process_count() > 1`)에서 의미상 복제본인 것을 가져오려고 샤딩된 배열을 인덱싱할 때(예: `x[0]`) 나타날 수 있습니다. 자세한 내용은 [부록 A](#appendix-a)를 참고하세요.

#### 해결 방법

`x[0]` 대신 다음 방법 중 하나를 사용하세요:

- **로컬 데이터에 직접 접근**: `.addressable_shards[0].data`를 사용하면 전역 재샤딩을 일으키지 않고 로컬 샤드를 가져올 수 있습니다.
- **명시적 재샤딩**: 적절한 `NamedSharding`과 함께 `jax.device_put(x, sharding)`을 사용해 데이터가 분산되는 방식을 명시적으로 제어합니다.
- **정적 인덱스 사용**: 샤드나 장치를 순회하는 반복문에서는 `jnp.arange()` 대신 Python `range()`를 사용합니다. 그러면 JAX가 (특정 샤드를 선택하는) 기본 슬라이싱을 사용하게 됩니다. 기본 슬라이싱은 정적으로 처리되므로 `gather` 재샤딩 문제를 피할 수 있습니다.

### `jax.pmap(f).lower(*args)`가 반환한 `jax.stages.Lowered` 사용하기

`jax.stages.Lowered` 객체의 기본 호출 경로에서는 호스트 로컬 배열을 전역 배열로 변환해 내부의 `jax.shard_map(f)`에 전달하는 과정과, 출력에서 전역 배열을 다시 호스트 로컬 배열로 변환하는 과정이 빠집니다. 이 때문에 멀티 호스트 환경에서 예상치 못한 동작이 나타날 수 있습니다. 이 경우 `jax.experimental.multihost_utils`의 `host_local_array_to_global_array`를 `.compile()(*args)`의 입력에, `global_array_to_host_local_array`를 출력에 호출해 필요한 변환을 직접 수행하는 것을 권장합니다.

### `JaxRuntimeError: INTERNAL: Core halted unexpectedly`

#### 예

```
jax.errors.JaxRuntimeError: INTERNAL: Core halted unexpectedly: Assertion args:
0x00000000 0x00000000 0x00000000 INTERNAL: Accelerator device halted
prematurely, perhaps due to an on-device check-failure. Node 0 halted
unexpectedly at tag:pc
TensorCoreSequencer:1:0x160 (from TensorCoreSequencer:1:0x208): scheckne:
```

#### 발생하는 이유

- 이 오류는 일반적으로 멀티 호스트 환경에서 프로세스 동기화 배리어가 제대로 맞지 않을 때 발생합니다. 새로운 `jax.pmap` 구현은 이전 구현과 동기화 의미론이 다를 수 있습니다.

#### 해결 방법

- 직접 구현한 프로세스 배리어를 모두 `jax.experimental.multihost_utils.sync_global_devices()`로 바꿉니다. 이렇게 하면 모든 프로세스가 같은 동기화 지점에 도달한 뒤에 다음으로 진행합니다.

  ```python
  from jax.experimental import multihost_utils as mhu

  # 직접 구현한 배리어 대신 사용합니다
  mhu.sync_global_devices("barrier_name")
  ```

## 성능에 미치는 영향

### 샤딩된 배열에 대한 `int` 인덱싱

새로운 `jax.pmap` 구현은 기존의 `PmapSharding` 대신 `NamedSharding`을 사용합니다. 이전 `jax.pmap`을 사용할 때는 배열을 복제하기 위해 쌓아 놓은 사본을 샤딩하는 패턴(예: `jax.device_put_replicated` 사용)이 흔했습니다. 이렇게 "샤딩되어 있지만 실제로는 복제된" 배열은 `int` 인덱싱(예: `x[0]`)을 할 때 불필요한 통신 오버헤드를 겪습니다. 배열이 실제로는 복제되어 있다는 사실을 JAX가 모르기 때문입니다. 더 자세한 논의는 [부록 A](#appendix-a)에서 멀티 호스트 환경에 대한 참고 사항을 보세요.

#### 방법 1: 의도하지 않은 샤딩 방지하기(권장)

맨 앞의 샤딩된 차원을 아예 만들지 않습니다.

- 복제된 상태로 유지해야 하는 인자에는 `jax.pmap`의 `out_axes=None`을 사용합니다. 그러면 출력이 완전히 복제되어(예: `P(None, None)`) 접근 비용이 낮아집니다.
- 입력의 경우: `jax.device_put`을 사용할 때 배열을 쌓아 샤딩하는 유틸리티에 의존하지 말고, 파티션 스펙에 `jax.P()`(완전히 복제됨)를 지정합니다. (참고: `jax.device_put_replicated`와 `jax.device_put_sharded`는 혼란스럽게도 복제된 배열이 아니라 샤딩된 배열을 만들기 때문에 지원 중단 예정입니다.)

#### 방법 2: 로컬 데이터에 직접 접근하기

샤딩된 배열을 꼭 사용해야 하거나 코드 변경을 줄이고 싶다면, JAX의 분산 일관성 검사를 일으키지 않고 로컬 데이터 샤드에 직접 접근할 수 있습니다. 이 방법은 데이터를 호스트로 다시 가져올 때(예: 로깅, 체크포인트 저장)만 권장합니다. `x[0]` 대신 `addressable_shards`를 사용하세요:

```python
# 이전의 느린 방법:
# result = x[0]

# 새로운 빠른 방법:
# x.addressable_shards는 현재 프로세스에 있는 샤드의 리스트입니다.
# 첫 번째 샤드를 가져와 데이터를 추출하고 맨 앞 차원을 제거합니다.
result = x.addressable_shards[0].data.squeeze(0)
```

`x`의 형태가 `(8, 3, 4)`인 예에서 `x.addressable_shards[0].data`는 형태가 `(1, 3, 4)`인 로컬 조각을 반환합니다. 여기에 `.squeeze(0)`을 호출하면 장치 간 통신 없이 원하는 `(3, 4)` 형태를 얻습니다. 두 방법 모두 프로파일링에서 보이는 `_gather` 연산을 없애 줍니다.

### 호스트 로컬 배열과 전역 배열 사이의 왕복 변환

멀티 프로세스 JAX 프로그램(즉, `jax.process_count() > 1`)에서는 배열이 [완전히 주소 지정 가능](https://docs.jax.dev/en/latest/_autosummary/jax.Array.is_fully_addressable.html)하지 않을 수 있습니다(즉, "호스트 로컬"일 수 있습니다). 따라서 새로운 `jax.pmap`은 호스트 로컬 배열을 전역 배열로 재샤딩한 다음 `jax.shard_map`의 `jax.jit`에 전달하고, 사용자 코드로 돌아올 때 다시 호스트 로컬 배열로 변환합니다.

이 왕복 변환은 피할 수 없으므로, 성능 저하가 너무 크다면 코드를 `jax.shard_map`으로 마이그레이션하는 것을 권장합니다.

### `jax.jit` 등으로 `jax.pmap` 변환하기

`jax.pmap`은 다른 변환 아래에 둘 때보다 최상위 변환으로 둘 때 성능이 더 좋으므로 최상위에 두는 것을 권장합니다. 하지만 코드에서 반드시 `jax.pmap`을 다른 변환 아래에 두어야 하고 성능 저하를 받아들일 수 없다면, 위에서 설명한 대로 버그를 등록해 주세요.

### `donate_argnums`를 사용한 버퍼 기부

`donate_argnums`를 사용한 버퍼 기부는 새로운 `jax.pmap` 구현에서 완전히 지원되지만, 성능은 입력이 올바르게 샤딩되어 있는지에 따라 달라집니다:

- **올바르게 샤딩된 입력(빠른 경로)**: 예상한 로컬 샤딩을 가진 배열은 제로 카피로 다시 감쌉니다. 기부하면 예상대로 원래 배열이 무효화되고 추가 메모리 오버헤드는 없습니다.

- **잘못 샤딩된 입력(느린 경로)**: 재샤딩이 필요한 배열은 먼저 복사한 뒤 원본을 삭제해야 합니다. 이 때문에 원본이 해제되기 전에 **메모리 사용량이 잠시 2배로 급증**합니다. 이런 일이 발생하면 경고가 기록됩니다.

기부 효율을 최대한 높이려면 `pmap`을 호출하기 전에 입력이 올바르게 샤딩되어 있는지 확인하세요. 재샤딩 경고가 보이고 메모리가 빠듯하다면, 입출력 샤딩을 완전히 제어할 수 있는 `jax.shard_map`으로 마이그레이션하는 것을 고려하세요.

(drop-in-replacements)=

## `device_put_sharded`와 `device_put_replicated`의 드롭인 대체 구현

지원 중단 예정인 API를 사용하지 않고 `jax.device_put_sharded`와 `jax.device_put_replicated`의 동작을 재현해야 한다면, `jax.device_put`과 `NamedSharding`을 기반으로 한 다음 구현을 사용할 수 있습니다.

이 함수들은 맨 앞에 추가된 새 축을 따라 샤딩된 배열을 만든다는 점에 유의하세요. 진짜 복제를 원한다면 맨 앞 축을 추가하지 말고 완전히 복제된 샤딩을 사용해야 합니다.

```python
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

def device_put_sharded(shards, devices):
  """Drop-in replacement for jax.device_put_sharded supporting pytrees."""
  mesh = Mesh(np.array(devices), ('x',))
  sharding = NamedSharding(mesh, P('x'))
  return jax.tree.map(
      lambda *xs: jax.device_put(jnp.stack(xs), sharding), *shards
  )

def device_put_replicated(x, devices):
  """Drop-in replacement for jax.device_put_replicated supporting pytrees."""
  mesh = Mesh(np.array(devices), ('x',))
  sharding = NamedSharding(mesh, P('x'))
  return jax.tree.map(
      lambda y: jax.device_put(jnp.stack([y] * len(devices)), sharding), x
  )
```

> [!NOTE]
> 이 대체 구현은 안정적이지만, 사용자가 코드를 업그레이드하는 동안 임시로 사용하기 위한 것입니다(아래 경고 참고).

> [!WARNING]
> **성능 팁(`jnp`와 `np`)**:
> 위 예제에서는 `jnp.stack`을 사용합니다. 입력이 이미 JAX 배열일 때는 데이터를 호스트로 다시 복사하지 않으므로 이 방식이 안전합니다.
> 하지만 입력이 순수한 NumPy 배열이라면 `jnp.stack` 대신 `np.stack`을 사용하는 편이 더 효율적일 수 있습니다. `jnp.stack`은 `device_put`이 데이터를 재샤딩하기 전에 데이터를 기본 JAX 장치로 즉시 옮깁니다. 반면 `np.stack`은 `device_put`이 대상 장치로 직접 전송할 때까지 데이터를 호스트에 둡니다.
> **효율 저하**:
> 이 드롭인 대체 구현은 공개 API를 사용하므로, 지원 중단 예정인 구현보다 효율이 떨어질 수 있습니다. 특히 데이터가 크거나 장치가 많을 때 그렇습니다:
> - **메모리 오버헤드**: 두 함수 모두 샤딩하기 전에 최종적으로 쌓인 형태의 전체 배열을 메모리에 만듭니다. `device_put_replicated`의 경우 데이터를 메모리에 `len(devices)`번 복제한다는 뜻이며, 원래 구현은 이런 복제를 피했습니다.
> - **데이터 전송**: 쌓을 때 `jnp`를 사용하는지 `np`를 사용하는지에 따라, 데이터가 제대로 분산되기 전에 불필요한 호스트-장치 간 전송이나 단일 장치에서의 즉시 실행이 일어날 수 있습니다.

## `jax.shard_map`으로 마이그레이션하기

가장 좋은 지원을 받으려면 `jax.pmap`에서 `jax.jit(jax.shard_map)`으로 마이그레이션하는 것을 권장합니다. `jax.shard_map`을 사용하면 전체 장치 클러스터를 하나의 계산 패브릭처럼 다룰 수 있습니다.

새로운 `jax.pmap` 자체도 `shard_map`을 기반으로 하지만, 코드를 마이그레이션하면 데이터 분산과 집합 연산을 명시적으로 제어할 수 있습니다. 마이그레이션할 때는 크게 세 영역을 업데이트해야 합니다:

### 1. pmap을 적용한 함수 자체(랭크 보존과 랭크 축소)

#### 매핑된 함수 업데이트하기

"매핑된 함수"란 (보통 데코레이터를 통해) `jax.pmap`이나 `jax.shard_map`에 전달하는 함수입니다. 마이그레이션할 때 함수 본문에서 가장 크게 달라지는 점은 배열의 랭크와 형태를 다루는 방식입니다. 거의 또는 전혀 바꿀 필요가 없을 수도 있지만, 랭크에 민감한 로직은 꼼꼼하게 확인해야 합니다.

`jax.pmap`은 **랭크를 줄이는 맵**입니다. 매핑된 축을 따라 각 배열의 "쌓기를 풉니다". 예를 들어 장치 8개에서 `(8, 128)` 배열을 매핑하면 `jax.pmap` 안의 코드는 형태가 `(128,)`인 배열을 봅니다.

반면 `jax.shard_map`은 **랭크를 보존하는 맵**입니다. 배열을 블록으로 자르거나 "이어 붙이기를 되돌립니다". 같은 예를 크기가 8인 메시에서 사용하면 `jax.shard_map` 안의 코드는 형태가 `(1, 128)`인 배열을 봅니다.

- **랭크 조정**: `shard_map`은 쌓기를 푸는 대신 매핑된 축마다 명시적인 차원을 유지하면서 배열을 자르므로, 이 차원을 다루는 방식을 조정해야 할 수 있습니다.

  ```python
  # pmap 방식(랭크가 줄어듦)
  def mapped_fn(x):
    # x의 형태는 (128,)입니다
    return jnp.dot(x, weights)

  # shard_map 방식(랭크가 보존됨)
  def mapped_fn(x):
    # x의 형태는 (1, 128)입니다
    # 방법 1: pmap에서의 랭크로 되돌립니다
    return jnp.dot(x.squeeze(0), weights)

    # 방법 2: matmul을 사용합니다(맨 앞 차원을 자연스럽게 처리합니다)
    # return jnp.matmul(x, weights)

    # 방법 3: 인덱싱
    # return jnp.dot(x[0], weights)
  ```

많은 JAX 함수는 배열의 랭크에 민감하므로, `pmap`에서 `shard_map`으로 옮기면 다르게 동작하거나 오류가 발생할 수 있습니다. `axis`를 지정하지 않은 리덕션(예: `jnp.sum`, `jnp.mean`, `jnp.max`), 선형대수 연산(`jnp.dot`, `jnp.matmul`, `jnp.einsum`), 형태 조작(`jnp.reshape`, `jnp.transpose`, `jnp.squeeze`, `jnp.expand_dims`), 그리고 배치 차원이나 특징 차원에 대해 특정한 입력 랭크를 기대하는 고수준 신경망 레이어(예: Flax나 Equinox의 레이어)는 특히 주의하세요.

- **브로드캐스팅과 쌓기**: `pmap`에서는 "매핑되지 않은" 입력(`in_axes`에서 `None`으로 표시한 입력)이 암묵적으로 복제되었습니다. `shard_map`에서는 `jax.P()`로 이를 지정합니다. `shard_map`의 매핑된 함수는 `pmap`과 마찬가지로 이런 입력의 복제된 *전체* 형태를 봅니다.

#### `pmap`을 `jit(shard_map)`으로 다시 쓰기

필요한 랭크 조정을 마쳤으면 `jax.pmap` 호출을 `jax.jit(jax.shard_map(...))`으로 다시 쓸 수 있습니다. 이 전환에는 암묵적으로 처리되던 `pmap`과는 다른 몇 가지 핵심 구성 요소가 있습니다:

- **`Mesh`**: 장치가 선형으로 배치되어 있다고 가정하는 `pmap`과 달리, `shard_map`에는 장치 토폴로지와 축 이름을 정의하는 명시적인 `Mesh` 객체가 필요합니다.
- **`in_specs`와 `out_specs`**: `in_axes`와 `out_axes`를 대체합니다. 정수 축만 지정하는 대신 `jax.P`(PartitionSpec)를 사용해 배열 차원을 이름이 있는 메시 축에 명시적으로 매핑합니다. 따라서 입력 데이터를 어떻게 자르고(타일로 나누고) 출력 데이터를 어떻게 조립할지 정밀하게 제어할 수 있습니다.
- **`jax.jit` 래퍼**: `pmap`은 그 자체로 컴파일되는 변환이지만, `shard_map`은 흔히 빌딩 블록으로 사용합니다. 메시 전체에서 효율적으로 병렬 실행할 수 있게 해 주는 SPMD(Single Program Multiple Data) 로우어링과 컴파일을 일으키려면 `jax.jit`으로 감싸야 합니다.

아래는 먼저 `Mesh` 객체를 정의한 다음 `jax.jit(jax.shard_map(...))`을 사용해 `jax.pmap`을 다시 쓰는 여러 예제입니다.

```python
from functools import partial
import jax
from jax.sharding import Mesh

# 장치 토폴로지 정의: 장치 8개를 논리적으로 'i'라는 1차원 벡터로 배치합니다.
# pmap의 'axis_name'과 비슷하게, 축 이름에 대한 전역 컨텍스트 역할을
# 합니다.
mesh = jax.make_mesh(shape=(8,), axis_names=('i',))
```

**기본 매핑**

```python
# pmap 방식: 랭크를 줄임
# x_global: f32[8, 128]
@jax.pmap
def f(x):
  # x: f32[128]
  return x * 2
# 출력: f32[8, 128]

# shard_map 방식: 랭크를 보존
# x_global: f32[8, 128]
@jax.jit
@partial(jax.shard_map, mesh=mesh, in_specs=jax.P('i'), out_specs=jax.P('i'))
def f(x):
  # x: f32[1, 128] (논리적인 x_global이 (8, 128)이고 메시 크기가 8인 경우)
  return x * 2
# 출력: f32[8, 128]
```

**매핑되지 않은 축과 복제된 출력**

```python
# pmap 방식
# x: f32[8, 128], y: f32[128]
@partial(jax.pmap, in_axes=(0, None), out_axes=None)
def f(x, y):
  # x: f32[128], y: f32[128]
  return x + y
# 출력: f32[128] (복제됨)

# shard_map 방식
# x_global: f32[8, 128], y_replicated: f32[128]
@jax.jit
@partial(
    jax.shard_map, mesh=mesh, in_specs=(jax.P('i'), jax.P()), out_specs=jax.P()
)
def f(x, y):
  # x: f32[1, 128], y: f32[128]
  return x + y
# 출력: f32[128] (복제됨)
```

**여러 축에 대한 병렬화**

```python
# pmap(pmap(f, 'i'), 'j')에 대응합니다
# mesh2d: 'i'에 장치 4개, 'j'에 장치 2개
mesh2d = jax.make_mesh(shape=(4, 2), axis_names=('i', 'j'))

# 중첩된 pmap
# x: f32[4, 2, 128]
@partial(jax.pmap, axis_name='i')
@partial(jax.pmap, axis_name='j')
def f(x):
  # x: f32[128]
  return jax.lax.psum(x, ('i', 'j'))
# 출력: f32[4, 2, 128] (out_axes=0인 경우)

# shard_map
# x_global: f32[4, 2, 128]
@jax.jit
@partial(
    jax.shard_map, mesh=mesh2d, in_specs=jax.P('i', 'j'), out_specs=jax.P()
)
def f(x):
  # x: f32[1, 1, 128]
  return jax.lax.psum(x, ('i', 'j'))
# 출력: f32[128] (복제됨)
```

**버퍼 기부**

```python
# pmap 방식
# donate_argnums는 제자리에서 덮어쓸 수 있는 입력을 지정합니다
f = jax.pmap(func, donate_argnums=(0,))

# shard_map 방식: donate_argnums는 jit 래퍼에 지정합니다
# 내부의 shard_map 자체는 샤딩 레이아웃만 처리합니다
f = jax.jit(jax.shard_map(func, mesh=mesh, ...), donate_argnums=(0,))
```

#### 집합 연산

`jax.lax.psum` 같은 집합 연산은 여전히 `axis_name`을 사용하지만, 이제는 `Mesh` 객체에 정의된 이름 있는 메시 축에 대해 동작합니다. `shard_map`에서는 집합 연산과 일관된 `out_specs`를 선택해야 한다는 점에 유의하세요(예를 들어 `'i'`에 대해 `psum`을 한다면, `out_specs`로 `jax.P()`를 지정하는 것은 복제된 결과를 원한다는 뜻입니다).

### 2. 입력 데이터 준비

`jax.jit(jax.shard_map)`에 사용할 데이터를 준비하려면 데이터 분산에 대한 사고방식을 바꿔야 합니다. `jax.pmap`은 배열 형태와 `in_axes`를 바탕으로 샤딩을 암묵적으로 처리하는 경우가 많았지만, `shard_map`에서는 전역 데이터를 어떻게 자르고 장치 메시에 배치할지 명시해야 합니다. 즉, `shard_map` 호출의 `mesh` 및 `in_specs`와 일치하는 `sharding`을 가진 배열을 직접 제공해야 합니다. `pmap`과 달리 `shard_map`은 입력을 암묵적으로 재샤딩하지 않고 **하드 에러**를 발생시킵니다(예: [`ValueError: Received incompatible devices`](#valueerror-received-incompatible-devices-)). 따라서 데이터 지역성, 샤딩 레이아웃, 멀티 호스트 오케스트레이션을 새롭게 고려해야 합니다.

#### 호스트 로컬 뷰와 전역 뷰

마이그레이션은 흔히 현재 데이터를 어떻게 로드하는지 살펴보는 것에서 시작합니다.

- **호스트 로컬 배열**: 현재 프로세스에 연결된 장치에만 저장된 배열입니다. 각 호스트가 데이터셋의 일부를 독립적으로 로드하는(예: `jax.process_index()`로 오프셋 계산) 표준적인 `pmap` 패턴입니다.
- **전역 배열**: `Mesh`의 모든 장치에 걸친 논리적인 데이터셋 전체입니다. `shard_map`은 (`jax.jit`을 통해) 이 전역 뷰를 기대합니다.

#### 주소 지정 가능성과 토폴로지

이 두 뷰의 관계는 하드웨어 구성에 따라 달라집니다.

- **단일 호스트**: 모든 장치가 프로세스 하나에 연결되어 있습니다. 프로세스가 모든 샤드를 "볼" 수 있으므로 "전역" 배열과 "완전히 주소 지정 가능한" 배열은 사실상 같습니다.
- **멀티 호스트**: 장치가 여러 프로세스에 나뉘어 있습니다(예: TPU Pod). 각 프로세스는 자신의 로컬 장치만 "봅니다".
- **완전히 주소 지정 가능**: 현재 프로세스가 전역 배열의 모든 샤드에 접근할 수 있으면 그 배열은 **완전히 주소 지정 가능**합니다. 멀티 호스트 환경에서 전역 배열은 일반적으로 **완전히 주소 지정 가능하지 않으며**, 각 프로세스는 "호스트 로컬" 부분만 봅니다. 이 상태는 `x.is_fully_addressable` 프로퍼티로 조회할 수 있습니다.

#### 샤딩

전역 배열이 장치에 분산되는 방식은 `jax.NamedSharding`으로 정의합니다. `shard_map`을 사용할 때는 **입력 배열의 샤딩이** `shard_map` 호출에 전달하는 `mesh` 및 `in_specs`와 **명시적으로 일치**하는 것이 매우 중요합니다. 데이터의 물리적 분산이 `shard_map`이 기대하는 논리적 분산과 맞지 않으면, 병렬 계산을 시작하기 전에 JAX가 데이터를 재샤딩해야 합니다(비용이 큰 통신이 필요할 수 있습니다).

- **NamedSharding과 PmapSharding**:
  - `PmapSharding`은 `pmap`에서 쓰이던 기존 내부 표현입니다. 본질적으로 **랭크를 줄이는** 방식이며 `pmap`의 암묵적인 장치 축에 묶여 있습니다.
  - `NamedSharding`은 `jit` 및 `shard_map`과 함께 사용하는 현대적이고 유연한 표현입니다. **랭크를 보존하는** 방식이며 `Mesh`와 `PartitionSpec`을 사용해 배열 차원을 장치 축에 논리적으로 매핑합니다.
- **SingleDeviceSharding**: `shard_map`은 분산 데이터를 다루지만, `jax.SingleDeviceSharding`도 여전히 시스템의 핵심 요소입니다. 호스트 로컬 데이터나 공유하지 않는 계산의 결과처럼 전체가 한 장치에 있는 배열에 사용합니다.

#### 마이그레이션 패턴: "이어 붙이기(stitching)"

`pmap`에서는 JAX가 호스트 간 분할을 암묵적으로 처리했습니다. `shard_map`에서는 명시적으로 처리해야 합니다. 표준 패턴은 `pmap`에서 하던 대로 **호스트 로컬** 데이터를 로드한 다음, 샤딩된 계산에 전달하기 전에 `jax.make_array_from_process_local_data`를 사용해 그 로컬 데이터를 하나의 전역 (그러나 부분적으로만 주소 지정 가능한) `jax.Array`로 "이어 붙이는" 것입니다.

```python
import jax
import jax.numpy as jnp
import numpy as np

# 1. 메시와 샤딩을 정의합니다(논리적 뷰)
mesh = jax.make_mesh((jax.process_count(),), ('batch',))
sharding = jax.NamedSharding(mesh, jax.P('batch'))

# 2. 호스트 로컬 데이터를 로드합니다(pmap에서 하던 대로)
# 예: 각 프로세스가 데이터셋의 서로 다른 부분을 로드합니다
local_batch_size = 32
start_idx = jax.process_index() * local_batch_size
local_data = np.arange(start_idx, start_idx + local_batch_size).reshape(
    local_batch_size, 10
)

# 3. 전역 jax.Array로 이어 붙입니다
# 결과 배열의 전역 형태는 (32 * num_processes, 10)입니다
global_batch = jax.make_array_from_process_local_data(sharding, local_data)

print(f"Process {jax.process_index()} local shape: {local_data.shape}")
print(f"Global array shape: {global_batch.shape}")
```

> [!NOTE]
> `jax.make_array_from_process_local_data`를 사용하려면 각 프로세스의 `local_data` 형태가 `sharding`에서 도출되는 예상 샤드 크기와 일치해야 합니다.

### 3. 출력 사용

`pmap`이 반환하는 값은 흔히 장치별 출력을 쌓아 놓은 것으로 취급합니다(하나의 배열로 사용하려면 `concatenate`가 필요할 때도 있습니다). 반면 `shard_map`은 하나의 `jax.Array`를 반환합니다.

#### 전역 뷰

출력은 이미 여러 장치에 샤딩된 하나의 논리적 배열입니다. `jax.jit` 컨텍스트 안에서 바로 전역 연산(예: `jnp.mean(output)`)을 수행할 수 있습니다.

#### `unreplicate` 안티패턴

[부록 A](#appendix-a)에서 설명하듯이, 배열이 **논리적으로는 복제**되어 있는데도(즉, 모든 샤드에 같은 데이터가 들어 있는데도) 여러 장치에 **물리적으로 샤딩**되어 있는 패턴이 흔합니다.

이전 `pmap` 구현에서는 비용이 낮은 로컬 복제본이라고 생각하고 `flax.jax_utils.unreplicate(output)`(`output[0]`과 동등)을 호출해 값을 가져오는 경우가 많았습니다.

- **문제점**: JAX는 샤딩된 배열이 의미상 복제되어 있는지 추적하지 않습니다. 맨 앞 축을 따라 샤딩된 배열에 `x[0]`을 호출하면, JAX는 첫 번째 샤드에 고유한 데이터가 들어 있으며 인덱싱 의미론을 만족하려면 이를 메시 전체에 브로드캐스트해야 한다고 가정할 수밖에 없습니다. 그 결과 **전역 gather**가 일어나 성능이 크게 떨어집니다.
- **권장 사항**: 물리적으로 샤딩된 복제본을 만들지 마세요. 꼭 사용해야 한다면 `x.addressable_shards[0].data`를 사용해 통신을 일으키지 않고 로컬 복제본에 접근하세요. 자세한 기술적 분석은 [부록 A](#appendix-a)를 참고하세요.

#### 호스트에서 접근하기

데이터를 호스트 프로세스로 다시 가져오려면 `device_get`이나 간단한 인덱싱 같은 표준 JAX 패턴을 사용합니다.

#### 샤딩된 배열의 리덕션

`pmap`의 출력에 `jnp.sum`이나 `jnp.mean` 같은 리덕션 연산을 적용할 때는, 새로운 `pmap` 구현이 샤딩된 배열을 반환한다는 점에 유의하세요. `jax.jit` **바깥에서** 리덕션을 수행하면 데이터의 일부에 대해서만 리덕션이 이루어져 잘못된 결과가 나올 수 있습니다.

- **문제점**: `jax_pmap_shmap_merge=True`이면 `pmap`의 출력은 `NamedSharding`을 가진 `jax.Array` 객체입니다. `jit` 바깥에서 `jnp.sum(x)`나 `jnp.mean(x, where=mask)`를 호출하면 JAX가 리덕션을 전역이 아니라 샤드별로 수행할 수 있고, 그러면 아무 경고 없이 잘못된 값(흔히 `0.0`이나 예상한 값의 일부)이 나옵니다.

- **증상**: 내부 계산은 올바른데도 보상이나 손실 같은 지표가 갑자기 0에 가깝게 떨어지거나 장치 수만큼 나눈 값으로 작아집니다.

- **해결 방법**: `jit` 바깥에서 리덕션을 수행하기 전에 pmap 출력을 구체적인 값으로 만듭니다:

  ```python
  import numpy as np

  # pmap을 호출한 뒤
  result = pmapped_fn(...)

  # 리덕션 전에 구체적인 값으로 만듭니다
  if jax.config.jax_pmap_shmap_merge:
    result = jax.tree.map(np.asarray, result)

  # 이제 리덕션이 올바르게 동작합니다
  mean_value = jnp.mean(result.values, where=result.mask)
  ```

  `@jax.jit` 안에서 리덕션을 수행한다면 대신 `jnp.asarray`를 사용합니다:

  ```python
  @jax.jit
  def training_step(...):
    scores = pmapped_fn(...)
    # jit 안에서 샤딩된 배열을 구체적인 값으로 만듭니다
    if jax.config.jax_pmap_shmap_merge:
      scores = jnp.asarray(scores)
    return jnp.reshape(scores, [-1])  # 이제 올바르게 형태가 바뀝니다
  ```

마이그레이션에 도움이 되도록, 필요에 따라 다음 문서를 살펴보는 것을 권장합니다:

- **{doc}`201/sharding`**: JAX 병렬 프로그래밍에 대한 개괄적인 소개로, 여기서 시작하세요. 이 튜토리얼은 세 가지 샤딩 모드(자동, 명시적, 수동)를 비교표와 함께 다루고, 데이터 샤딩과 `NamedSharding` 같은 핵심 개념을 설명하며, 각 모드가 간단한 신경망 레이어를 어떻게 처리하는지 보여 줍니다. JAX 병렬화의 전체 지형을 이해하기에 가장 좋은 출발점입니다.

- **{doc}`201/sharding`**: `jax.Array`와 `jax.jit`을 통한 자동 병렬화를 더 깊이 이해하고 싶을 때 읽어 보세요. 이 노트북은 샤딩된 데이터가 어떻게 동작하는지, 계산이 데이터 배치를 어떻게 따라가는지, `jax.lax.with_sharding_constraint`로 컴파일러를 어떻게 안내하는지 설명합니다. 배치 데이터 병렬화와 모델 텐서 병렬화를 사용하는 실용적인 신경망 예제도 들어 있습니다.

- **{doc}`201/shard-map`**: `jax.shard_map`을 사용한 수동 병렬화의 종합 가이드입니다. 랭크를 줄이는 맵(예: `vmap`)과 랭크를 보존하는 맵(예: `shard_map`)의 차이, `in_specs`와 `out_specs`로 입력 분할과 출력 조립을 제어하는 방법을 설명하고, `psum`, `all_gather`, `psum_scatter` 등을 다루는 자세한 집합 연산 튜토리얼도 제공합니다. 명시적인 집합 연산을 사용하는 복잡한 `pmap` 코드를 마이그레이션한다면 꼭 읽어야 합니다.

- **{doc}`201/sharding`**: 샤딩이 JAX 수준 타입 시스템의 일부가 되는 최신 샤딩 모드를 알고 싶을 때 살펴보세요. 명시적 샤딩에서는 샤딩 전파가 트레이싱 시점에 일어나며 `jax.typeof(x)`로 샤딩을 조회할 수 있습니다. 이 모드는 전역 뷰 프로그래밍 모델을 그대로 사용하면서도 자동 샤딩보다 더 많은 제어권을 제공합니다. 완전한 수동 병렬화까지 가지 않으면서 결정론적인 샤딩 동작을 원할 때 특히 유용합니다.

- **{doc}`jep/14273-shard-map`**: `shard_map`의 원래 설계 문서를 읽어 보세요. 이 JEP(JAX Enhancement Proposal)는 API의 기술적 근거와 `pmap` 및 `xmap`과의 자세한 비교를 제공하고, 배열 축에 대해 랭크를 줄이는 맵과 랭크를 보존하는 맵의 기본 개념을 설명합니다.

(appendix-a)=

## 부록 A: 샤딩된 배열의 `int` 인덱싱에 대한 자세한 설명

### `x[0]`은 무엇을 반환해야 할까요?

**NumPy**에서 `x[0]`은 첫 번째 차원의 첫 번째 슬라이스를 나타내는, 랭크가 줄어든 배열을 반환합니다. 예를 들어 `x = np.ones((8, 3, 4))`이면 `x[0]`은 형태가 `(3, 4)`인 배열을 반환합니다.

**JAX**(`jax.numpy`)에서도 `x[0]`은 의미상 똑같이 동작해, 논리적 배열 `x`에서 랭크가 줄어든 슬라이스를 반환합니다. 하지만 성능은 `x`가 장치에 어떻게 샤딩되거나 복제되어 있는지에 따라 달라집니다. 형태가 `(8, 3, 4)`이고 장치 8개에 (`jax.P`를 사용해) 분산된 배열 `x`를 생각해 봅시다:

1.  **완전히 복제됨:** `jax.P(None, None, None)`
    `x`가 완전히 복제되어 있으면 모든 장치가 `(8, 3, 4)` 배열의 완전한 사본을 보유합니다. `x[0]`의 형태는 `(3, 4)`이고 파티션 스펙은 `jax.P(None, None)`입니다. 모든 장치가 이미 `x`를 가지고 있으므로 이 연산은 각 장치에서 독립적으로 슬라이싱하며 **통신이 필요 없습니다**.

2.  **맨 앞이 아닌 차원에서 샤딩됨:** `jax.P(None, 'x', None)`
    `x`가 두 번째 차원을 따라 샤딩되어 있으면 `x[0]`의 형태는 `(3, 4)`이고 파티션 스펙은 `jax.P('x', None)`입니다. (슬라이싱 대상인) 첫 번째 차원은 샤딩되어 있지 않으므로 이 연산에도 **통신이 필요 없습니다**.

3.  **맨 앞 차원에서 샤딩됨:** `jax.P('x', None, None)`
    `x`가 첫 번째 차원을 따라 샤딩되어 있으면 `x[0]`의 형태는 `(3, 4)`이고 파티션 스펙은 `jax.P(None, None)`입니다.
    - **문제점:** 첫 번째 차원이 샤딩되어 있으므로 `x[0]`의 데이터는 물리적으로 첫 번째 장치에*만* 있습니다. 출력 샤딩 `jax.P(None, None)`(복제를 의미함)을 만족하려면 JAX가 첫 번째 장치의 데이터를 다른 모든 장치로 브로드캐스트해야 합니다. 여기에는 **통신**이 필요합니다. JAX는 형태가 `(8, 3, 4)`인 배열 *전체*를 각 장치로 모은 다음 슬라이스를 취합니다.

### 흔한 성능 함정

`jax.pmap` 사용자들 사이에서 흔한 패턴 중 하나는 **의미상으로는 복제**되었지만(사용자는 모든 곳에서 값이 같기를 의도함) **물리적으로는 샤딩**된(맨 앞 차원을 따라 쌓인) 배열입니다.

이런 배열은 암묵적으로(예: `jax.pmap(..., out_axes=0)`) 만들어지기도 하고 명시적으로(예: `jax.device_put_replicated`) 만들어지기도 합니다. 사용자들은 비용이 낮은 연산이라고 생각하고 `unreplicate`나 `x[0]`을 호출해 지표나 체크포인트를 가져오려고 할 때가 많습니다.

#### 예: "unreplicate" 안티패턴

```python
from flax import jax_utils
import jax.numpy as jnp
import jax

# jax_utils.replicate는 jax.device_put_replicated를 호출합니다.
# 이 함수는 사본을 num_devices개 쌓고, 쌓은 차원을 따라 샤딩합니다.
# 논리적 형태: (8, 3, 4) | 샤딩: P('x', None, None)
train_state = jax_utils.replicate({'params': jnp.zeros((3, 4))})

# 기본값이 out_axes=0이므로 출력은 0번 차원을 따라 샤딩된 상태로 유지됩니다.
train_step_pmapped = jax.pmap(lambda x: x)

# jax_utils.unreplicate는 jax.tree_map(lambda x: x[0], tree)를 수행합니다.
# 지표를 가져오거나, 파라미터 통계를 기록하거나, 체크포인트를 저장할 때 등에 사용합니다.
train_state = jax_utils.unreplicate(train_step_pmapped(train_state))
```

#### 결과

사용자는 모든 장치의 `train_state`에 똑같은 데이터가 들어 있다는(**논리적으로 복제**되어 있다는) 사실을 알지만, JAX가 보는 것은 `shape (8, 3, 4)`와 스펙 `jax.P('x', None, None)`을 가진 배열입니다. 즉, 데이터가 맨 앞 차원을 따라 **물리적으로 샤딩**되어 있습니다.

**JAX는 의미상의 복제를 추적하지 않습니다.** 장치 1의 샤드가 장치 0의 샤드와 같다는 것을 "알지" 못합니다. 따라서 `x[0]`을 호출하면 JAX는 배열 인덱싱의 엄격한 의미론을 만족해야 합니다. 첫 번째 슬라이스를 가져와야 하고, 일반적으로 이후의 JIT 컴파일된 연산에서 출력을 사용할 수 있어야 하므로 결과가 메시 전체에 복제되도록 보장해야 할 때가 많습니다.

이 때문에 **전역 gather(또는 브로드캐스트)가** 일어나, 슬라이싱하기 전에 배열 전체가 모든 장치로 모입니다. 사용자는 "남는 사본을 무시하는" 상수 시간 연산이라고 생각하지만, 실제로는 직렬화된 통신 병목이 됩니다(스택 트레이스에서 `_gather` 연산으로 보입니다).

```
train
  └─ jax_utils.py:48  unreplicate
       └─ tree_util.py:354  tree_map
            └─ jax_utils.py:50  <lambda> (performing x[0])
                 └─ array.py:335  __getitem__
                      └─ indexing.py:734  rewriting_take
                           │
                           ▼
                           └─ indexing.py:784  _gather
                                └─ slicing.py:324  gather
                                     └─ PjitFunction(gather)
```

### "이전 `jax.pmap`"은 왜 빨랐을까요?

과거에 `pmap`은 `PmapSharding`을 사용했습니다. 이 샤딩은 `jax.Array`의 `__getitem__`에 빠른 경로 최적화가 있어 `SingleDeviceSharding`(데이터가 한 장치에만 있음)을 가진 배열을 반환할 수 있었습니다.

하지만 현재의 JAX는 `NamedSharding`을 사용합니다. 배열 인덱싱의 의미론을 깨뜨리기 때문에 이전 동작을 엄밀하게 재현하지는 않습니다. 일반적인 맥락에서(예: 보고를 위해 데이터를 호스트로 가져올 때가 아니라 학습 스텝 도중에) `x[0]`이 `SingleDeviceSharding` 배열을 반환하도록 허용하면, 장치 하나에만 데이터가 있고 나머지 장치에는 아무것도 없게 됩니다. 이는 이후 연산에서 계산상 문제가 됩니다.

지금 사용자가 겪는 속도 저하는 JAX가 올바른 의미론을 강제하기 때문에 생깁니다. 맨 앞 차원을 따라 샤딩된 배열에서 `x[0]`을 요청하면 모든 장치에서 사용할 수 있는 완전히 복제된 결과를 얻으며, 여기에는 통신이 필요합니다.

### 멀티 호스트 환경에 대한 참고 사항

`x[0]`은 여전히 *논리적* 전역 배열의 첫 번째 차원에서 첫 번째 슬라이스를 반환합니다. 멀티 호스트 환경에서는 모든 호스트가 슬라이싱하기 전에 배열 전체를 각 장치로 모으므로, 위에서 설명한 성능 문제가 더 심하게 나타납니다. 경우에 따라 하드 에러(예: `INVALID_ARGUMENT: CopyArrays only support...`)가 발생하기도 합니다.

멀티 호스트 환경(예: 호스트 4개 × 장치 2개 = 총 장치 8개)에서는 다음과 같습니다:

1. 형태가 `(8, ...)`이고 `jax.P('x')`를 가진 전역 배열은 각 슬라이스가 모든 호스트에 걸친 장치 8개에 분산되어 있습니다.

2. `x[0]`을 호출하면 JAX는 첫 번째 원소를 슬라이싱하고 모든 호스트에서 사용할 수 있도록 결과를 재샤딩해야 합니다.

3. XLA의 `CopyArrays` 연산은 원본과 대상의 장치 수가 같아야 합니다. 하지만 각 호스트는 8개 전부가 아니라 자신의 *로컬* 장치(이 예에서는 2개)만 봅니다. JAX가 재샤딩된 배열을 만들려고 할 때 장치 목록이 일치하지 않아 오류가 발생합니다.

<!--* freshness: { reviewed: '2026-01-09' } *-->
