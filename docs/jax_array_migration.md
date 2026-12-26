---
orphan: true
---
(jax-array-migration)=
# jax.Array 마이그레이션

<!--* freshness: { reviewed: '2023-03-17' } *-->

**yashkatariya@**

## 요약

JAX는 버전 0.4.1부터 기본 배열 구현을 새로운 `jax.Array`로 전환했습니다. 이 가이드에서는 전환한 이유, 코드에 미칠 수 있는 영향, (일시적으로) 이전 동작으로 되돌리는 방법을 설명합니다.

### 무엇이 바뀌나요?

`jax.Array`는 JAX의 `DeviceArray`, `ShardedDeviceArray`, `GlobalDeviceArray` 타입을 모두 포괄하는 통합 배열 타입입니다. `jax.Array` 타입은 병렬성을 JAX의 핵심 기능으로 만들고, JAX 내부 구조를 단순하게 통합하며, jit과 pjit을 하나로 합칠 수 있게 해 줍니다. 코드에서 `DeviceArray`, `ShardedDeviceArray`, `GlobalDeviceArray`를 구분해 언급하지 않는다면 바꿀 것이 없습니다. 하지만 이 개별 클래스의 세부 사항에 의존하는 코드는 통합된 jax.Array에서 동작하도록 조금 수정해야 할 수 있습니다.

마이그레이션이 끝나면 `jax.Array`가 JAX의 유일한 배열 타입이 됩니다.

이 문서에서는 기존 코드베이스를 `jax.Array`로 마이그레이션하는 방법을 설명합니다. `jax.Array`와 JAX 병렬화 API의 사용법은 [분산 배열과 자동 병렬화](https://docs.jax.dev/en/latest/notebooks/Distributed_arrays_and_automatic_parallelization.html) 튜토리얼을 참고하세요.


### jax.Array를 활성화하려면 어떻게 하나요?

다음 방법으로 `jax.Array`를 활성화할 수 있습니다:

*   셸 환경 변수 `JAX_ARRAY`를 참에 해당하는 값(예: `1`)으로 설정합니다.
*   코드에서 absl로 플래그를 파싱한다면 불리언 플래그 `jax_array`를 참에 해당하는 값으로 설정합니다.
*   메인 파일 맨 위에 다음 구문을 넣습니다:

    ```
    import jax
    jax.config.update('jax_array', True)
    ```

### jax.Array 때문에 코드가 깨졌는지 어떻게 알 수 있나요?

문제의 원인이 `jax.Array`인지 알아보는 가장 쉬운 방법은 `jax.Array`를 비활성화하고 문제가 사라지는지 확인하는 것입니다.

### 당분간 jax.Array를 비활성화하려면 어떻게 하나요?

**2023년 3월 15일**까지는 다음 방법으로 jax.Array를 비활성화할 수 있습니다:

*   셸 환경 변수 `JAX_ARRAY`를 거짓에 해당하는 값(예: `0`)으로 설정합니다.
*   코드에서 absl로 플래그를 파싱한다면 불리언 플래그 `jax_array`를 거짓에 해당하는 값으로 설정합니다.
*   메인 파일 맨 위에 다음 구문을 넣습니다:

    ```
    import jax
    jax.config.update('jax_array', False)
    ```

## jax.Array를 만든 이유

현재 JAX에는 `DeviceArray`, `ShardedDeviceArray`, `GlobalDeviceArray`라는 세 가지 타입이 있습니다. `jax.Array`는 이 세 타입을 합치고 JAX의 내부 구조를 정리하면서 새로운 병렬화 기능을 추가합니다.

또한 논리적인 Array가 TPU나 GPU 같은 하나 이상의 장치에 물리적으로 어떻게 샤딩되는지 기술하는 새로운 `Sharding` 추상화도 도입합니다. 이 변경은 `pjit`의 병렬화 기능을 개선하고 단순화해 `jit`에 합칩니다. `jit`으로 데코레이트한 함수는 데이터를 단일 장치로 복사하지 않고도 샤딩된 배열에 대해 연산할 수 있습니다.

`jax.Array`로 얻을 수 있는 기능은 다음과 같습니다:

*   C++ `pjit` 디스패치 경로
*   연산 단위(op-by-op) 병렬성(배열이 여러 호스트의 여러 장치에 분산되어 있어도 가능)
*   `pjit`/`jit`을 사용한 더 간단한 배치 데이터 병렬화
*   반드시 메시와 파티션 스펙으로 이루어지지 않아도 되는 `Sharding`을 만드는 방법. 원한다면 OpSharding의 유연성을 온전히 활용할 수도 있고, 그 밖에 원하는 어떤 Sharding이든 사용할 수 있습니다.
*   그 외 다수

예:

```
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np
x = jnp.arange(8)

# jax.devices()에 장치가 8개 있다고 해 봅시다
mesh = jax.sharding.Mesh(np.array(jax.devices()).reshape(4, 2), ('x', 'y'))
sharding = jax.sharding.NamedSharding(mesh, P('x'))

sharded_x = jax.device_put(x, sharding)

# `matmul_sharded_x`와 `sin_sharded_x`는 샤딩되어 있습니다. `jit`은 데이터를
# 단일 장치로 복사하지 않고도 샤딩된 배열에 대해 연산할 수 있습니다.
matmul_sharded_x = sharded_x @ sharded_x.T
sin_sharded_x = jnp.sin(sharded_x)

# jnp.copy도 출력에서 샤딩을 유지합니다.
copy_sharded_x = jnp.copy(sharded_x)

# double_out도 샤딩되어 있습니다
double_out = jax.jit(lambda x: x * 2)(sharded_x)
```

## jax.Array를 켜면 어떤 문제가 생길 수 있나요?

### jax.Array라는 새로운 공개 타입

모든 `isinstance(..., jnp.DeviceArray)`나 `isinstance(.., jax.xla.DeviceArray)`를 비롯한 `DeviceArray`의 여러 변형은 `isinstance(..., jax.Array)`를 사용하도록 바꿔야 합니다.

`jax.Array`는 DA, SDA, GDA를 모두 나타낼 수 있으므로, `jax.Array`에서 이 3가지 타입은 다음과 같이 구분할 수 있습니다:

*   `x.is_fully_addressable and len(x.sharding.device_set) == 1` -- `jax.Array`가 DA와 같다는 뜻입니다
*   `x.is_fully_addressable and (len(x.sharding.device_set) > 1` -- `jax.Array`가 SDA와 같다는 뜻입니다
*   `not x.is_fully_addressable` -- `jax.Array`가 GDA와 같으며 여러 프로세스에 걸쳐 있다는 뜻입니다

`ShardedDeviceArray`의 경우 `isinstance(..., pxla.ShardedDeviceArray)`를 `isinstance(..., jax.Array) and x.is_fully_addressable and len(x.sharding.device_set) > 1`로 바꾸면 됩니다.

일반적으로 장치 1개에 있는 `ShardedDeviceArray`는 다른 종류의 단일 장치 Array와 구분할 수 없습니다.

### GDA의 API 이름 변경

GDA의 `local_shards`와 `local_data`는 지원 중단 예정입니다.

`jax.Array` 및 `GDA`와 호환되는 `addressable_shards`와 `addressable_data`를 사용하세요.

### jax.Array 만들기

`jax_array` 플래그가 True이면 모든 JAX 함수가 `jax.Array`를 출력합니다. `GlobalDeviceArray.from_callback`이나 `make_sharded_device_array`, `make_device_array` 함수를 사용해 각각에 해당하는 JAX 데이터 타입을 명시적으로 만들고 있었다면, {func}`jax.make_array_from_callback`이나 {func}`jax.make_array_from_single_device_arrays`를 사용하도록 바꿔야 합니다.

**GDA의 경우:**

`GlobalDeviceArray.from_callback(shape, mesh, pspec, callback)`은 `jax.make_array_from_callback(shape, jax.sharding.NamedSharding(mesh, pspec), callback)`으로 1:1로 바꿀 수 있습니다.

GDA 생성자를 직접 사용해 GDA를 만들고 있었다면 다음과 같이 하세요:

`GlobalDeviceArray(shape, mesh, pspec, buffers)`는 `jax.make_array_from_single_device_arrays(shape, jax.sharding.NamedSharding(mesh, pspec), buffers)`로 바꿀 수 있습니다.

**SDA의 경우:**

`make_sharded_device_array(aval, sharding_spec, device_buffers, indices)`는 `jax.make_array_from_single_device_arrays(shape, sharding, device_buffers)`로 바꿀 수 있습니다.

어떤 샤딩을 사용해야 하는지는 SDA를 만들던 이유에 따라 다릅니다:

`pmap`의 입력으로 주려고 만들었다면 샤딩은 `jax.sharding.PmapSharding(devices, sharding_spec)`이면 됩니다.

`pjit`의 입력으로 주려고 만들었다면 샤딩은 `jax.sharding.NamedSharding(mesh, pspec)`이면 됩니다.

### 호스트 로컬 입력에 대해 jax.Array로 전환한 뒤 pjit에서 호환되지 않는 변경

**pjit에 GDA 인자만 사용한다면 이 섹션은 건너뛰어도 됩니다! 🎉**

`jax.Array`를 활성화하면 `pjit`의 모든 입력은 전역 형태여야 합니다. 이는 `pjit`이 프로세스 로컬 인자를 이어 붙여 전역 값으로 만들던 이전 동작과 호환되지 않는 변경입니다. 이제는 이렇게 이어 붙이지 않습니다.

왜 호환성을 깨면서까지 이렇게 바꿀까요? 이제 각 배열은 자신의 로컬 샤드가 전역적인 전체에 어떻게 들어맞는지를 암묵적으로 남겨 두지 않고 명시적으로 나타냅니다. 표현이 더 명시적이면 유연성도 더 커집니다. 예를 들어 일부 TPU 모델에서 효율을 높일 수 있는 비연속 메시를 `pjit`과 함께 사용할 수 있습니다.

`jax.Array`가 활성화된 상태에서 **멀티 프로세스 pjit 계산**을 실행하면서 호스트 로컬 입력을 전달하면 다음과 비슷한 오류가 발생할 수 있습니다:

예:

메시 = `{'x': 2, 'y': 2, 'z': 2}`, 호스트 로컬 입력 형태 == `(4,)`, pspec = `P(('x', 'y', 'z'))`인 경우

`jax.Array`를 사용하면 `pjit`이 호스트 로컬 형태를 전역 형태로 끌어올리지 않으므로 다음 오류가 발생합니다:

참고: 이 오류는 호스트 로컬 형태가 메시의 형태보다 작을 때만 나타납니다.

```
ValueError: One of pjit arguments was given the sharding of
NamedSharding(mesh={'x': 2, 'y': 2, 'chips': 2}, partition_spec=PartitionSpec(('x', 'y', 'chips'),)),
which implies that the global size of its dimension 0 should be divisible by 8,
but it is equal to 4
```

차원 `0`의 값이 `4`인데 차원 0을 8개로 샤딩할 수는 없으므로 타당한 오류입니다.

아직 `pjit`에 호스트 로컬 입력을 전달하고 있다면 어떻게 마이그레이션해야 할까요? 마이그레이션을 돕기 위해 과도기용 API를 제공합니다:

참고: pjit을 적용한 계산을 단일 프로세스에서 실행한다면 이 유틸리티는 필요 없습니다.

```
from jax.experimental import multihost_utils

global_inps = multihost_utils.host_local_array_to_global_array(
    local_inputs, mesh, in_pspecs)

global_outputs = pjit(f, in_shardings=in_pspecs,
                      out_shardings=out_pspecs)(global_inps)

local_outs = multihost_utils.global_array_to_host_local_array(
    global_outputs, mesh, out_pspecs)
```

`host_local_array_to_global_array`는 로컬 샤드만 있는 값을 보고, 변경 전에 그 값을 전달했다면 `pjit`이 가정했을 형태로 로컬 형태를 바꿔 주는 타입 캐스트입니다.

완전히 복제된 입력, 즉 각 프로세스에서 형태가 같은 입력을 `in_axis_resources`에 `P(None)`을 지정해 전달하는 방식은 계속 지원됩니다. 이 경우에는 형태가 이미 전역이므로 `host_local_array_to_global_array`를 사용할 필요가 없습니다.

```
key = jax.random.PRNGKey(1)

# 보다시피 in_axis_resources에서 P(None)으로 입력이 완전히 복제되었다고
# 지정하므로 host_local_array_to_global_array를 사용할 필요가 없습니다
pjit(f, in_shardings=None, out_shardings=None)(key)

# 입력을 섞어 쓰는 경우
global_inp = multihost_utils.host_local_array_to_global_array(
    local_inp, mesh, P('data'))
global_out = pjit(f, in_shardings=(P(None), P('data')),
                  out_shardings=...)(key, global_inp)
```

### FROM_GDA와 jax.Array

`pjit`의 `in_axis_resources` 인자에 `FROM_GDA`를 사용하고 있었다면, `jax.Array`에서는 `in_axis_resources`에 아무것도 전달할 필요가 없습니다. `jax.Array`는 **계산이 샤딩을 따라가는(computation follows sharding)** 의미론을 따르기 때문입니다.

예를 들면 다음과 같습니다:

```
pjit(f, in_shardings=FROM_GDA, out_shardings=...) can be replaced by pjit(f, out_shardings=...)
```

NumPy 배열 같은 입력 때문에 PartitionSpec과 `FROM_GDA`를 섞어 쓰고 있다면, `host_local_array_to_global_array`를 사용해 그 입력을 `jax.Array`로 변환하세요.

예를 들면 다음과 같습니다:

다음과 같은 코드가 있었다면:

```
pjitted_f = pjit(
    f, in_shardings=(FROM_GDA, P('x'), FROM_GDA, P(None)),
    out_shardings=...)
pjitted_f(gda1, np_array1, gda2, np_array2)
```

다음과 같이 바꿀 수 있습니다:

```

pjitted_f = pjit(f, out_shardings=...)

array2, array3 = multihost_utils.host_local_array_to_global_array(
    (np_array1, np_array2), mesh, (P('x'), P(None)))

pjitted_f(array1, array2, array3, array4)
```

### live_buffers를 live_arrays로 대체

jax `Device`의 `live_buffers` 속성은 지원 중단 예정입니다. 대신 `jax.Array`와 호환되는 `jax.live_arrays()`를 사용하세요.


### 배치 등 pjit에 전달하는 호스트 로컬 입력 처리하기

**멀티 프로세스 환경**에서 `pjit`에 호스트 로컬 입력을 전달한다면, `multihost_utils.host_local_array_to_global_array`를 사용해 배치를 전역 `jax.Array`로 변환한 다음 `pjit`에 전달하세요.

이런 호스트 로컬 입력의 가장 흔한 예는 **입력 데이터의 배치**입니다.

이 방법은 입력 데이터의 배치뿐만 아니라 모든 호스트 로컬 입력에 사용할 수 있습니다.

```
from jax.experimental import multihost_utils

batch = multihost_utils.host_local_array_to_global_array(
    batch, mesh, batch_partition_spec)
```

이 변경에 대한 자세한 내용과 더 많은 예제는 위의 pjit 섹션을 참고하세요.

### RecursionError: Recursively calling jit

이 오류는 코드의 일부에서는 `jax.Array`를 비활성화하고 다른 일부에서만 활성화할 때 발생합니다. 예를 들어 `jax.Array`를 비활성화한 서드파티 코드를 사용하면서 그 라이브러리에서 `DeviceArray`를 받고, 자신의 라이브러리에서는 `jax.Array`를 활성화한 다음 그 `DeviceArray`를 JAX 함수에 전달하면 RecursionError가 발생합니다.

`jax.Array`가 기본으로 활성화되면 명시적으로 비활성화하지 않는 한 모든 라이브러리가 `jax.Array`를 반환하므로 이 오류는 사라집니다.
