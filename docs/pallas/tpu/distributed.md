---
jupytext:
  formats: ipynb,md:myst
  main_language: python
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

+++ {"id": "zSNjLhGQJMgq"}

# TPU용 Pallas의 분산 컴퓨팅

이 튜토리얼에서는 TPU의 Pallas에서 분산 컴퓨팅을 하는 기초를 다룹니다. TPU 토폴로지, 원격 DMA 프리미티브를 사용한 통신, `jax.shard_map`을 사용해 JAX에서 분산 커널을 호출하는 방법을 배웁니다. 이중 버퍼링, 양방향 대역폭 최적화, 중첩 파이프라이닝 같은 더 고급 커널 작성 기법도 다룹니다. 학습용 예제로 `lax.ppermute`, `lax.all_gather`, `lax.psum`, `lax.psum_scatter` 등 JAX의 여러 집합 연산 프리미티브를 구현하는 방법을 배웁니다.

먼저 읽어 두면 좋은 문서:
 - [TPU에서의 Pallas 파이프라이닝](pallas_tpu_pipelining)
 - [`jax.shard_map`을 사용한 집합 연산](jax-201-shard-map-collectives)

```{code-cell} ipython3
---
executionInfo:
  elapsed: 52
  status: ok
  timestamp: 1744390458993
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: PyAGnWc9yI8T
outputId: c5912653-c34b-4810-c373-4a2787691317
---
import functools
import jax
from jax import lax
from jax import numpy as jnp
from jax import pallas as pl
from jax.pallas import tpu as pltpu

P = jax.sharding.PartitionSpec

num_devices = jax.local_device_count()
assert num_devices > 1, "Please run this notebook with more than one device."
assert "TPU" in jax.devices()[0].device_kind, "Please run this notebook with TPU devices."
print(f"Running with {num_devices} {jax.devices()[0].device_kind} devices.")
```

+++ {"id": "DySMGNByclMi"}

## TPU 토폴로지

TPU는 일반적으로 여러 장치로 이루어진 포드(pod) 단위로 배치됩니다. 포드 안의 장치들은 고대역폭 칩 간 인터커넥트(ICI)로 연결되어, 일반적인 네트워크 연결보다 훨씬 빠르게 통신합니다. 예를 들어 [TPU v5p](https://cloud.google.com/tpu/docs/v5p)의 사양서에는 칩당 ICI 대역폭이 4.8Tb/s로 나와 있습니다(참고로 TPU v5p의 *로컬* HBM 대역폭은 21Tb/s입니다). 고대역폭 통신이 필요한 분산 커널은 ICI를 활용해 포드 안에서 빠르게 동작하도록 구현하고, 배치 차원에 대한 데이터 병렬화처럼 대역폭을 덜 요구하는 연산의 병렬화에는 데이터센터 네트워크를 사용할 수 있습니다.

TPU 포드는 보통 N차원 토러스(torus) 토폴로지로 배열됩니다. 다음 그림은 여러 크기의 구성 예를 보여 줍니다.

![tpu_topologies](https://cloud.google.com/static/tpu/docs/images/v4-topologies.png)

토러스를 그래프로 펼치면 다음과 같이 나타낼 수 있습니다. 각 간선(주황색 또는 검은색)은 두 장치 사이의 양방향 연결입니다. 장치 토폴로지를 논할 때는 링(ring)이라는 말을 자주 듣게 됩니다. 토러스의 핵심 특징은 포드의 한 축을 따라 슬라이스를 취하면, 예를 들어 노드 `[(0,1), (1, 1), (2, 1), (3, 1)]` 또는 `[(0, 1), (1, 1)]`을 취하면, 장치들이 링을 이룬다는 점입니다. 이 특징을 이용하면 포드 안의 통신 패턴을 단순하게 만들 수 있습니다.

![tpu_torus](https://cloud.google.com/static/tpu/docs/images/untwisted-tori.png)

+++ {"id": "1Oc_WD1hChfN"}

## 원격 직접 메모리 접근(RDMA) 모델

TPU는 원격 직접 메모리 접근(remote direct memory access, RDMA)이라는 푸시 전용 모델로 통신합니다. TPU는 로컬 버퍼에서 같은 포드에 있는 다른 장치의 임의 버퍼로 데이터를 밀어 넣는 복사 명령을 내릴 수 있으며, 이 명령은 메인 프로그램 스레드와 비동기적으로 실행됩니다. 하지만 읽기는 로컬에 저장된 데이터에 대해서만 가능합니다. 이는 공유 메모리에서 값을 읽을 수도 있고 쓸 수도 있는 전통적인 멀티코어 프로그래밍과 대조됩니다.

### 비동기 원격 복사 연산
`pltpu.make_async_remote_copy` 함수는 "송신" 연산과 "수신" 연산의 매개변수를 모두 담은 원격 DMA 디스크립터 객체를 만듭니다. 시그니처는 다음과 같습니다:

```python
 def make_async_remote_copy(
     src_ref: Ref,
     dst_ref: Ref,
     send_sem: Ref[SemaphoreType],
     recv_sem: Ref[SemaphoreType],
     device_id: dict[AxisName | tuple[AxisName, ...], int] | int | tuple[int, ...]
 ) -> AsyncCopyDescriptor:
```

- `src_ref`는 다른 장치의 `dst_ref`로 보내려는 데이터가 들어 있는 로컬 `Ref`입니다(메모리 공간은 무엇이든 됩니다).
- `dst_ref`는 대상 장치에서 데이터가 복사될 원격 `Ref`입니다(메모리 공간은 무엇이든 됩니다).
- `send_sem`은 `src_ref`에서 모든 데이터가 송신될 때까지 블로킹하는 데 사용하는 DMA 세마포어입니다.
- `recv_sem`은 `dst_ref`에서 예상한 바이트 수를 모두 수신할 때까지 블로킹하는 데 사용하는 DMA 세마포어입니다. DMA의 송신 측이 수신 측의 `recv_sem`에 값을 씁니다.
- `device_id`는 데이터를 보낼 대상 장치의 ID입니다.

`make_async_remote_copy`는 디스크립터 객체를 반환합니다. 이 객체의 `.start()` 메서드로 DMA를 시작하고, `.wait_send()`로 `send_sem`에서, `.wait_recv()`로 `recv_sem`에서 블로킹합니다(`.wait()`는 둘 다에서 블로킹합니다). 장치가 데이터를 보내기만 한다면 `.start()`와 `.wait_send()`만 호출하면 충분하고, 마찬가지로 받기만 한다면 `.wait_recv()`만 호출하면 충분합니다. 모든 장치가 DMA를 실행하는 SPMD 패턴이라면 일반적으로 각 장치가 `.start()`와 `.wait()`를 모두 호출합니다.
```python
dma_descriptor = make_async_remote_copy(src_ref, dst_ref, send_sem, recv_sem, device_id)
dma_descriptor.start() # DMA를 시작합니다(논블로킹).
# ... 다른 작업을 수행합니다
dma_descriptor.wait_send() # 모든 데이터를 보낼 때까지 블로킹합니다.
dma_descriptor.wait_recv() # 모든 데이터를 받을 때까지 블로킹합니다.
```

예를 들어 장치 4개(인덱스 0, 1, 2, 3)가 있을 때의 DMA를 그림으로 살펴봅시다. 장치 0은 장치 1로 복사하고, 장치 2와 3은 서로에게 복사하는 방식을 생각합니다. 실제로는 `@pl.when`을 사용해 장치 ID에 따라 분기하면 이런 비대칭 통신 패턴을 만들 수 있습니다.

(1) 각 장치가 DMA 디스크립터를 만듭니다. 장치 0, 2, 3은 `.start()`를 호출해 `src_ref`에서 DMA를 시작합니다. 장치 1은 `pl.when`을 사용하는 등의 방법으로 `.start()`를 건너뛰고 아무 일도 하지 않습니다.

![rdma_start](../../_static/pallas/distributed/rdma_start.svg)

(2) `.start()`는 논블로킹이므로 DMA가 진행되는 동안 각 장치는 자유롭게 다른 계산을 할 수 있습니다. 장치 0, 2, 3은 `.wait_send()`를 호출해 `send_sem`에서 대기하며, 모든 데이터가 송신될 때까지 블로킹됩니다.

![rdma_send](../../_static/pallas/distributed/rdma_send.svg)

(3) 마지막으로 장치 1, 2, 3은 `.wait_recv()`를 호출해 모든 데이터가 `dst_ref`에 도착할 때까지 `recv_sem`에서 대기합니다.

![rdma_recv](../../_static/pallas/distributed/rdma_recv.svg)

위의 통신 패턴은 다음과 같이 작성할 수 있습니다:
```python
def example_kernel(input_ref, output_ref, send_sem, recv_sem):
    device_id = lax.axis_index('x')
    copy_0_to_1 = pltpu.make_async_remote_copy(
        src_ref=input_ref,
        dst_ref=output_ref,
        send_sem=send_sem,
        recv_sem=recv_sem,
        device_id={'x': 1},
    )
    copy_2_to_3 = pltpu.make_async_remote_copy(
        src_ref=input_ref,
        dst_ref=output_ref,
        send_sem=send_sem,
        recv_sem=recv_sem,
        device_id={'x': 3},
    )
    copy_3_to_2 = pltpu.make_async_remote_copy(
        src_ref=input_ref,
        dst_ref=output_ref,
        send_sem=send_sem,
        recv_sem=recv_sem,
        device_id={'x': 2},
    )
    @pl.when(device_id == 0)
    def _():
      copy_0_to_1.start()
      copy_0_to_1.wait_send()
    @pl.when(device_id == 1)
    def _():
      copy_0_to_1.wait_recv()
    @pl.when(device_id == 2)
    def _():
      copy_2_to_3.start()
      copy_2_to_3.wait_send()
      copy_3_to_2.wait_recv()
    @pl.when(device_id == 3)
    def _():
      copy_3_to_2.start()
      copy_3_to_2.wait_send()
      copy_2_to_3.wait_recv()
```

### DMA 세마포어

`send_sem`과 `recv_sem`은 DMA 전용으로 마련된 특수한 유형의 세마포어 인스턴스입니다. `pallas_call`에 입력 스펙을 지정할 때 `tpu.SemaphoreType.DMA` 타입으로 할당해야 합니다.

내부적으로 DMA 세마포어는 정수 값을 가진 진행 상황 추적기로 생각할 수 있습니다. DMA가 시작되면 로컬 장치는 `send_sem`의 값과 수신 측 `recv_sem`의 값을 비동기적으로 증가시키기 시작합니다. 세마포어에서 대기하면 세마포어의 값이 송수신한 데이터의 총 바이트 수에 도달할 때까지 블로킹됩니다. 값이 도달하면 대기 중인 스레드가 풀려나고 세마포어의 값은 같은 양만큼 감소합니다. 이는 (`send_sem`의 경우) 모든 데이터를 보냈거나 (`recv_sem`의 경우) 모든 데이터를 받았다는 뜻입니다. 세마포어의 값은 `pl.semaphore_read`로 읽을 수 있지만, 이 값의 의미는 하드웨어 세대에 따라 달라질 수 있다는 점에 유의하세요(예를 들어 값이 송신된 바이트 수를 정확히 나타내지 않을 수도 있습니다. 다만 세마포어의 동작을 추론할 때는 이렇게 생각하는 것이 유용합니다).

### 라우팅

송신 측은 직접 연결되어 있지 않더라도 같은 포드 안의 어떤 수신 측에든 데이터를 보낼 수 있습니다(예외는 TPU v5e로, 이 경우 장치는 자신으로부터 2의 거듭제곱만큼 떨어진 장치로만 라우팅할 수 있습니다). TPU에는 목적지까지의 경로에 있는 다음 장치로 데이터를 전달하는 내부 라우팅 메커니즘이 있습니다. 하지만 커널 작성자가 네트워크 경합을 제어할 수 없으므로 이런 방식의 통신은 권장하지 않습니다. 이 튜토리얼에서 다루는 예제들은 이웃 장치로만 데이터를 전송해 비효율적인 통신을 최소화합니다.

### 실패 양상

원격 DMA를 잘못 사용하면 디버깅하기 어려운 여러 가지 실패를 겪을 수 있습니다. DMA를 잘못 사용했을 때 나타나는 일반적인 증상은 크래시, 멈춤(hang), 조용한 데이터 손상입니다:
- 프로그램이 끝날 때 세마포어에 0이 아닌 잘못된 값이 남아 있으면, Pallas는 크래시를 일으키고 프로그램을 종료합니다.
- 세마포어에서 대기하고 있는데 수신한 바이트 수가 부족하면(즉, 송신 측이 없거나 보낸 데이터가 수신 장치의 `dst_ref` 크기보다 작으면), 프로그램은 결코 오지 않을 바이트를 기다리며 무한정 멈출 수 있습니다. 이 경우 프로그램을 다시 시작해야 합니다.
- 경쟁 상태(race condition)에서 두 쓰기가 동시에 일어나거나 읽기와 쓰기가 동시에 일어나면, 데이터가 조용히 손상될 수 있습니다.

위와 같은 문제의 흔한 원인은 다음과 같습니다:
- 어떤 장치가 `.wait_recv()`를 호출했지만 그 장치로 데이터를 보내는 장치가 없으면 커널이 멈출 수 있습니다.
- 장치가 예상보다 많은 바이트를 받으면 0이 아닌 세마포어 상태 때문에 크래시가 날 수도 있습니다. 예상보다 적게 받으면 무한정 멈출 수 있습니다.
- DMA를 시작했지만 세마포어에서 대기하지 않으면 0이 아닌 세마포어 상태 때문에 프로그램이 크래시할 수 있습니다.
- 두 장치가 같은 목적지로 복사하면 경쟁 상태로 인해 비결정적인 결과가 나오거나, 0이 아닌 세마포어 상태 때문에 크래시가 날 수 있습니다.

+++ {"id": "vpGSN1Sui0Bu"}

### 예제: 오른쪽 순열 (`lax.ppermute`)

아주 기본적인 예제부터 살펴봅시다. 각 장치가 자신이 가진 데이터 슬라이스를 오른쪽 이웃에게 보내는, 오른쪽 순열(right permutation)을 수행하는 커널을 구현합니다.

원소가 512개인 배열을 장치 4개에 걸쳐 크기 128의 슬라이스로 샤딩했다고 합시다. 각 장치는 자신의 슬라이스를 다음 장치로 전달하므로, 출력은 데이터는 같지만 슬라이스가 1만큼 회전한 배열이 됩니다. 이는 순열을 `(n, (n+1) % 4)`로 설정한 `lax.ppermute` 연산과 같습니다.

커널을 분산 모드로 호출하려면 `pallas_call`을 `shard_map` 변환으로 감쌉니다. 그다음에는 일반적인 단일 장치 Pallas 커널을 작성할 때와 똑같이 커널을 작성하면 되며, 이제 원격 DMA 명령을 사용할 수 있다는 점만 다릅니다. `lax.axis_index` 같은 JAX 집합 연산 프리미티브에 `shard_map`에 전달한 것과 같은 축 이름을 넘기면 `device_id`를 얻을 수 있고, 이를 사용해 어느 장치로 복사할지 계산할 수 있습니다.

```{code-cell} ipython3
---
executionInfo:
  elapsed: 152
  status: ok
  timestamp: 1744390459367
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: YkyIKN2thZ-V
outputId: 26719bb9-87ff-46dd-af90-a114ce332417
---
partition = P(None, 'x')
mesh = jax.make_mesh((num_devices,), ('x',), axis_types=(jax.sharding.AxisType.Auto,))
sharding = jax.sharding.NamedSharding(mesh, partition)

# 마지막 차원을 모든 장치에 걸쳐 샤딩한
# 입력 배열을 만듭니다.
input_arr = jax.random.uniform(jax.random.key(0), (8, 128 * num_devices))
input_arr = jax.device_put(input_arr, sharding)


def right_permute_kernel(input_ref, output_ref, send_sem, recv_sem):
  my_id = lax.axis_index('x')
  right_neighbor = lax.rem(my_id + 1, num_devices)
  remote_copy_op = pltpu.make_async_remote_copy(
      src_ref=input_ref,
      dst_ref=output_ref,
      send_sem=send_sem,
      recv_sem=recv_sem,
      device_id={'x': right_neighbor},
  )
  remote_copy_op.start()
  remote_copy_op.wait()


out_shape = jax.ShapeDtypeStruct((8, 128), jnp.float32)
grid_spec = pltpu.PrefetchScalarGridSpec(
    num_scalar_prefetch=0,
    # MemorySpace.ANY는 (보통) 텐서를 HBM에 배치합니다.
    in_specs=[
        pl.BlockSpec(memory_space=pl.ANY),
    ],
    out_specs=pl.BlockSpec(memory_space=pl.ANY),
    scratch_shapes=(
        # DMA 세마포어를 스크래치 메모리에 할당합니다.
        [pltpu.SemaphoreType.DMA] * 2
    ),
)
right_permute = pl.pallas_call(
    right_permute_kernel,
    out_shape=out_shape,
    grid_spec=grid_spec,
)
# 호출하기 위해 커널을 shard_map으로 감쌉니다.
pallas_result = jax.jit(
    jax.shard_map(
        right_permute,
        mesh=mesh,
        in_specs=partition,
        out_specs=partition,
        check_vma=False,
    )
)(input_arr)

# Pallas 결과를 XLA shard_map 결과와 비교합니다.
perm = tuple((src, (src + 1) % num_devices) for src in range(num_devices))

xla_result = jax.jit(
    jax.shard_map(
        lambda x: lax.ppermute(x, 'x', perm),
        mesh=mesh, in_specs=partition, out_specs=partition)
)(input_arr)

print('Input = ', input_arr[0, ::128])
print('Pallas Result = ', pallas_result[0, ::128])
print('lax.ppermute Result = ', xla_result[0, ::128])
print(
    'Difference |Pallas - lax.ppermute| = ',
    jnp.mean(jnp.abs(pallas_result - xla_result)),
)
```

+++ {"id": "iyfhdGXuUnq2"}

### 예제: all-gather (`lax.all_gather`)

다음 예제에서는 all-gather 집합 연산을 구현합니다. JAX에서 이에 해당하는 것은 `lax.all_gather`입니다. 출발지와 목적지 이웃 한 쌍만 관여하는 위의 오른쪽 순열 예제와 달리, all-gather 연산은 모든 장치 사이의 통신이 필요하므로 장치 사이에서 데이터를 어떻게 라우팅할지 생각해야 합니다. 구체적인 구현 방법은 장치 토폴로지에 따라 달라지며, 여기서는 링 토폴로지라고 가정합니다.

#### 링 통신 패턴

링 토폴로지를 가정하고 커널을 작성하겠습니다. 토러스의 어느 차원을 따라 슬라이스해도 링이 나오므로, 링은 TPU에 자연스럽게 들어맞습니다. 토러스의 각 차원은 서로 다른 유형의 병렬성(예: 데이터 병렬성과 모델 병렬성)에 할당되므로, 집합 연산을 작성할 때는 한 번에 토러스의 1차원 슬라이스만 생각하면 되는 경우가 많습니다.

여기서 사용할 전략은 반복문 커널을 작성하는 것입니다. 매 반복에서 장치는 왼쪽 이웃으로부터 샤딩된 배열의 슬라이스 하나를 받고, 이전에 받은 슬라이스를 오른쪽 이웃으로 복사합니다. `num_devices`번 반복하고 나면 각 장치의 로컬 HBM에는 전체 배열의 복사본이 있게 됩니다.

![all_gather](../../_static/pallas/distributed/all_gather.svg)

이 반복문은 Pallas의 `grid` 인자를 다른 용도로 활용해 구현할 수 있습니다. 이전 튜토리얼에서처럼 배열의 타일을 순회하는 대신, 그리드를 `(num_devices,)`로 설정해 장치 수만큼 반복하겠다고 지정하고, Pallas 커널 안에서 `pl.program_id`를 사용해 반복 횟수를 얻습니다. 다음 코드는 이를 구현하는 방법을 보여 줍니다:

```{code-cell} ipython3
---
executionInfo:
  elapsed: 209
  status: ok
  timestamp: 1744390459789
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: ojQEZB5mBRqM
outputId: 3a4373f8-1fb5-4a6b-b88e-3461c2609021
---
partition = P('x', None)
mesh = jax.make_mesh((num_devices,), ('x',), axis_types=(jax.sharding.AxisType.Auto,))
sharding = jax.sharding.NamedSharding(mesh, partition)

# 첫 번째 차원을 모든 장치에 걸쳐 샤딩한
# 입력 배열을 만듭니다.
input_arr = jax.random.uniform(jax.random.key(0), (8 * num_devices, 128))
input_arr = jax.device_put(input_arr, sharding)


def all_gather_kernel(input_ref,
                      output_ref,
                      local_copy_sem,
                      send_sem,
                      recv_sems):
  outer_step = pl.program_id(0)
  my_id = lax.axis_index('x')
  right_neighbor = lax.rem(my_id + 1, num_devices)
  copy_slot = my_id - outer_step
  copy_slot = lax.rem(copy_slot + num_devices, num_devices)

  @pl.when(outer_step == 0)
  def _():
    local_copy_op = pltpu.make_async_copy(
      src_ref=input_ref,
      dst_ref=output_ref.at[my_id],
      sem=local_copy_sem,
    )
    local_copy_op.start()
    local_copy_op.wait()

  # 오른쪽 이웃으로 복사합니다.
  # 왼쪽 이웃으로부터도 데이터를 받지만, 받는 위치는
  # `copy_slot`이 아니라 `copy_slot-1`이라는 점에 유의하세요! 원격 DMA
  # 사이에서 인덱스가 대칭일 필요가 없다는 점을 이용한 것입니다.
  remote_copy_op = pltpu.make_async_remote_copy(
      src_ref=output_ref.at[copy_slot],
      dst_ref=output_ref.at[copy_slot],
      send_sem=send_sem,
      recv_sem=recv_sems.at[outer_step],
      device_id={'x': right_neighbor},
  )
  remote_copy_op.start()
  remote_copy_op.wait()

out_shape = jax.ShapeDtypeStruct((num_devices, 8, 128), jnp.float32)
grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                # MemorySpace.ANY는 (보통) 텐서를 HBM에 배치합니다.
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=(
              # DMA 세마포어는 스크래치 메모리에 할당됩니다.
              # 로컬 HBM-VMEM 복사용 세마포어 하나와
              # 원격 송신 세마포어 하나를 할당합니다.
              [pltpu.SemaphoreType.DMA] * 2
              # 추가로 장치마다 수신 세마포어를 하나씩 할당합니다.
              # 여러 DMA가 동시에 진행 중일 때
              # DMA끼리 수신 세마포어를 공유하는
              # 상황을 피하기 위해서입니다.
              + [pltpu.SemaphoreType.DMA((num_devices-1,))]

            ),
            grid=(num_devices-1,)
        )

all_gather = pl.pallas_call(
      all_gather_kernel,
      out_shape=out_shape,
      grid_spec=grid_spec,
  )

# 호출하기 위해 커널을 shard_map으로 감쌉니다.
pallas_result = jax.jit(
      jax.shard_map(
          all_gather,
          mesh=mesh,
          in_specs=partition,
          out_specs=partition,
          check_vma=False
      )
)(input_arr)

# Pallas 결과를 XLA shard_map 결과와 비교합니다.
xla_result = jax.jit(
    jax.shard_map(
        lambda x: lax.all_gather(x, 'x'),
        mesh=mesh, in_specs=partition, out_specs=partition
    )
)(input_arr)

print('Input: ', input_arr.shape, input_arr[::8, 0])
print('Pallas Result: ', pallas_result.shape, pallas_result[:, 0, 0])
print('lax.all_gather Result: ', xla_result.shape, xla_result[:, 0, 0])
print('Difference |Pallas - lax.all_gather| = ',
      jnp.mean(jnp.abs(pallas_result - xla_result)))
```

+++ {"id": "KgU7HI2pS4om"}

여기서 언급할 만한 세부 사항은 여러 개의 수신 세마포어를 사용한다는 점입니다. 수신 장치에서만 블로킹하므로, 수신 측이 첫 번째 DMA를 다 처리하기 전에 송신 측이 이미 여러 개의 DMA를 보내 둔 상태일 수 있습니다(경쟁 상태를 더 자세히 다루는 다음 절과 reduce-sum 예제를 참고하세요). 이런 상황에서는 동시에 진행되는 여러 DMA에 같은 세마포어가 쓰일 수 있습니다. 이를 피하기 위해 세마포어를 `num_devices-1`개 할당해 재사용될 위험을 없앱니다. 이렇게 작은 커널에서는 이 경쟁 상태가 일어날 가능성이 낮지만, 더 큰 커널에서는 장치들의 동기가 어긋나 조용한 실패로 이어질 가능성이 더 커집니다.

+++ {"id": "EDCmAaHVtY7x"}

## 고급 기법

지금까지 원격 DMA 연산을 사용해 몇 가지 기본적인 커널을 작성하는 방법을 살펴보았습니다. 이제 동기화와 효율적인 커널 작성을 위한 더 고급 기법을 살펴보겠습니다.

+++ {"id": "8M_kdl0FCtrL"}

### 동기화: 일반 세마포어와 배리어 세마포어

기본 튜토리얼에서 구현한 예제들은 필요한 통신이 모두 서로 겹치지 않는 버퍼에 쓰므로 동기화를 특별히 처리할 필요가 없습니다. 하지만 다른 연산에서는 더 복잡한 통신 패턴이 필요할 수 있고, 이때는 경쟁 상태를 피하기 위해 추가적인 동기화 프리미티브가 필요합니다. Pallas는 이를 돕는 두 가지 프리미티브, 즉 일반 세마포어와 배리어 세마포어를 추가로 제공합니다.

#### 일반 세마포어

일반 세마포어(regular semaphore)는 여러 장치 사이의 동기화에 사용하는 표준 도구입니다. 세마포어는 본질적으로 카운터입니다. 어떤 장치든 값을 증가시킬 수 있고, 장치는 세마포어의 값이 특정 값에 도달할 때까지 블로킹할 수 있습니다(그런 다음 값을 감소시킵니다).

일반 세마포어에 사용할 수 있는 세 가지 주요 연산은 시그널(signal), 대기(wait), 읽기(read)입니다:
```python
def semaphore_signal(
    sem: Ref[SemaphoreType],
    inc: int,
    device_id: dict[AxisName | tuple[AxisName, ...], int] | int | tuple[int, ...],
) -> None:
  ... # 대상 장치 `device_id`의 세마포어 `sem`을 `inc`만큼 증가시킵니다.

def semaphore_wait(
    semaphore: Ref[SemaphoreType],
    value: int,
) -> None:
  ... # 로컬에 할당된 `sem`의 복사본이 `value`에 도달할 때까지 블로킹한 다음, `value`만큼 감소시키고 계속 진행합니다.

def semaphore_read(
    sem: Ref[SemaphoreType],
) -> jax.Array:
  ...  # `sem`의 현재 값을 `int32[]`로 반환합니다.
```

일반 세마포어는 DMA 세마포어와 같은 방법으로 할당하되, `pltpu.SemaphoreType.DMA` 대신 `pltpu.SemaphoreType.REGULAR`를 지정합니다.

Pallas 프로그램이 성공적으로 완료되려면 프로그램이 끝날 때 세마포어가 0이어야 합니다. 그렇지 못한 오류 상황은 두 가지가 있습니다:
 - 세마포어에 시그널을 너무 많이 보내면 프로그램이 0이 아닌(>0) 세마포어를 남긴 채 끝납니다. 이 경우 프로그램은 완료 시점에 크래시합니다. 0이 아닌 세마포어는 보통 프로그램 어딘가에 버그가 있다는 뜻이므로 디버깅에 유용합니다.
 - 세마포어에서 너무 많이 대기하면, 프로그램은 세마포어가 증가하기를 기다리며 블로킹되는 `semaphore_wait` 호출에서 멈춥니다. 이 경우 장치나 프로그램을 다시 시작해야 합니다.

#### 배리어 세마포어

배리어 세마포어(barrier semaphore)는 전역으로 할당된 세마포어로, 프로그램 전체에 걸쳐 장치들을 동기화하고 모든 장치가 Pallas 커널에 진입했음을 보장하는 데 사용합니다.

Pallas 커널이 더 큰 XLA 프로그램의 일부로 실행된다면, 통신에 참여하는 모든 장치가 커널에 진입했는지 확인해야 합니다. 하지만 DMA 세마포어와 일반 세마포어는 모두 로컬 범위로 한정됩니다. 즉, 커널에 진입한 다른 장치만 이를 이해할 수 있습니다. 반면 배리어 세마포어는 전역적으로 통용되는 세마포어이므로, 장치가 현재 XLA 프로그램의 어느 지점을 실행하고 있든 동기화에 사용할 수 있습니다.

배리어 세마포어를 지정하지 않으면 기본적으로 Pallas가 프로그램 시작 부분에 배리어 세마포어를 자동으로 삽입합니다. 하지만 직접 작성하는 편이 더 효율적일 수 있습니다. 배리어 세마포어는 `semaphore_signal`로 증가시키고 `semaphore_wait`로 감소시키는 카운터라는 점에서 일반 세마포어와 비슷합니다. 커널 안에서 `get_barrier_semaphore()`를 호출해 만듭니다. 보통은 커널 시작 부분에서 배리어를 한 번 사용해 통신할 모든 장치와 동기화합니다.

```python
from jax.pallas import tpu as pltpu

def example_kernel(...):
  # 커널 시작 부분에서 배리어 세마포어를 사용합니다.
  # is_start_of_kernel = ...
  # right_neighbor = ...
  # ...
  @pl.when(is_start_of_kernel)
  def _():
    barrier_sem = pltpu.get_barrier_semaphore()
    # 오른쪽 이웃의 세마포어를 증가시킵니다.
    pl.semaphore_signal(barrier_sem, device_id=right_neighbor)
    # 왼쪽 이웃이 내 세마포어를 증가시킬 때까지 기다립니다
    pl.semaphore_wait(barrier_sem, 1)
  # ...
```

배리어 세마포어를 사용할 때는 어떤 배리어 세마포어를 쓰는지 지정하기 위해 `pallas_call`에 컴파일러 매개변수 `collective_id`를 전달해야 합니다. TPU에서 사용할 수 있는 배리어 세마포어는 적은 수로 고정되어 있으므로(보통 20~30개 수준) 아껴 써야 합니다. 정확성을 보장하려면 통신 패턴이 같은 커널끼리만 같은 `collective_id`를 사용해야 합니다. 예를 들어 두 커널이 같은 메시 축의 이웃하고만 동기화한다면 같은 `collective_id`를 공유해도 됩니다. 하지만 두 커널이 서로 다른 축을 따라 동기화한다면 `collective_id`가 달라야 합니다. 이를 지키지 않으면 디버깅하기 어려운 경쟁 상태가 생길 수 있습니다.

```python
kernel = pl.pallas_call(
      example_kernel,
      ...,
      compiler_params=pltpu.CompilerParams(collective_id=0),
)
```

+++ {"id": "zy20AxN5TSLA"}

### 이중 버퍼링

다른 장치가 쓰고 있는 로컬 `Ref`를 동시에 읽어 경쟁 상태가 생기는 일을 피하는 데 유용한 기법으로 "이중 버퍼링(double-buffering)" 전략이 있습니다. 목적지 값마다 `Ref`를 두 개씩 할당하는 방식입니다. 매 반복에서 `Ref` 하나는 "작업(working)" 슬롯으로, 다른 하나는 "수신(receiving)" 슬롯으로 지정됩니다. 장치는 작업 슬롯을 자유롭게 계산에 사용할 수 있지만, 이웃 장치에는 수신 슬롯으로만 데이터를 복사합니다. 작업 슬롯과 수신 슬롯은 반복할 때마다 서로 바뀌므로, 복사가 끝나면 기존 수신 슬롯이 새 작업 슬롯이 되고 기존 작업 슬롯은 수신 슬롯이 됩니다. 이 방식을 올바르게 사용하면 같은 버퍼에서 데이터를 읽으면서 동시에 쓰는 일이 절대 일어나지 않습니다.

다음 코드 골격은 이중 버퍼링을 사용하는 방법을 보여 줍니다. 변수 `iteration`에 현재 반복 횟수를 저장하고, `working_slot`과 `receiving_slot`은 반복할 때마다 0과 1을 번갈아 가리킵니다. `dst_ref`는 크기가 `[2, ...]`인 더블 버퍼로 할당됩니다. 매 반복에서 `dst_ref.at[working_slot, ...]`을 사용해 작업 슬롯에서 값을 읽고, 이 값으로 계산을 수행합니다. 이와 동시에 이웃의 `working_slot` 값을 덮어쓰지 않도록 이웃의 `dst_ref.at[receiving_slot]`으로 복사합니다. 통신을 이런 식으로 구성하면 경쟁 상태의 위험을 최소화하면서 원격 DMA의 통신 지연 시간을 로컬 계산과 겹칠 수 있습니다.
```python
def kernel(...):
  # ...
  iteration = pl.program_id(0)
  working_slot = lax.rem(iteration, 2)
  receiving_slot = 1 - working_slot
  # ...

  local_copy_op = pltpu.make_async_copy(
    src_ref=dst_ref.at[working_slot, ...],
    dst_ref=local_scratch_ref,
    sem=local_copy_sem,
  )
  local_copy_op.start()
  remote_copy_op = pltpu.make_async_remote_copy(
    src_ref=src_ref,
    dst_ref=dst_ref.at[receiving_slot, ...],
    send_sem=send_sem,
    recv_sem=recv_sem,
    device_id=target_device,
  )
  remote_copy_op.start()

  local_copy_op.wait()
  # ... async_copy_op이 끝나기를 기다리는 동안 local_scratch로 작업을 수행합니다.
  remote_copy_op.wait()

```

동기화의 측면에서 보면, 이중 버퍼링 구성은 모든 장치가 같은 반복을 실행하고 있을 때 제대로 동작합니다. 송신 측이 수신 측보다 한 반복 앞서가면 송신 측의 `working_slot`과 `receiving_slot` 인덱스가 수신 측과 서로 뒤바뀌게 됩니다. 그러면 수신 측이 `working_slot`에서 읽는 동안 송신 측이 같은 곳에 쓸 수도 있습니다. 이를 피하려면 세마포어를 사용해 송신 측을 수신 측과 동기화하거나, 메모리를 더 쓰는 대신 버퍼링 슬롯을 추가해("삼중", "사중" 또는 N중 버퍼링) 더 앞서갈 수 있게 해야 할 수도 있습니다. 앞의 `all_gather` 예제에서는 커널의 수신 버퍼에 슬롯이 N개 있어 경쟁 상태를 원천적으로 피했습니다. 다음 커널에서는 이와 달리 더블 버퍼와 명시적 동기화를 함께 사용하는 예제를 살펴봅니다.

+++ {"id": "Or0Itv72No5d"}

### 예제: 합 all-reduce (`lax.psum`)

이제 이중 버퍼링과 동기화용 세마포어를 사용해 합 all-reduce 커널을 구현합니다. JAX의 집합 연산에 익숙하다면, 이에 해당하는 연산은 `lax.psum`입니다. all-reduce는 표준적인 집합 연산으로, 배열이 여러 장치에 걸쳐 샤딩되어 있을 때 배열의 한 축을 따라 리듀스하는 것이 목표입니다.

![reduce_sum_1](../../_static/pallas/distributed/reduce_sum_1.svg)

위 예에서는 배열 [5, 2, 1, 3]이 장치 4개에 걸쳐 샤딩되어 있습니다. 합 all-reduce 연산은 모든 값을 더하고 그 결과를 각 장치에 복제하므로, 장치 4개에 걸쳐 샤딩된 [11, 11, 11, 11]이라는 결과가 나옵니다.

all-reduce를 단순하게 구현한다면 필요한 값을 모두 각 장치에 모은 다음 리듀스하면 됩니다. 하지만 통신과 계산을 교차시키면 성능을 높일 수 있습니다. 통신과 계산을 교차시킨 단방향 all-reduce는 다음 그림과 같습니다. 매 반복에서 왼쪽 이웃으로부터 입력 값을 받고, 동시에 이 입력을 로컬 누적기에 더하면서 다음 이웃으로 전달합니다. N-1번 반복하고 나면 각 장치의 메모리에 전체 합의 복사본이 있게 됩니다.

![reduce_sum_2](../../_static/pallas/distributed/reduce_sum_2.svg)

#### 모두 합치기

다음 커널은 이러한 원칙들을 조합해 실제로 동작하는 커널을 만드는 방법을 보여 줍니다.

프롤로그(`outer_step==0`일 때 실행됨)는 먼저 양쪽 이웃과 배리어를 수행해 이웃들도 커널에 진입했음을 보장합니다. 또한 모든 `Ref`를 초기화하고, 오른쪽 이웃의 "작업" 슬롯으로 보내는 첫 번째 원격 복사를 처리합니다.

본문은 이전 반복이나 프롤로그에서 이미 로컬 작업 슬롯에 값이 복사되어 있다고 가정합니다. 한 가지 복잡한 점은 목적지 버퍼가 HBM에 있는데, 산술 연산을 수행하려면 먼저 값을 VMEM으로 로드해야 한다는 것입니다. 따라서 작업 슬롯의 값을 VMEM(`receive_scratch`)으로 복사하는 동시에 그 값을 오른쪽 이웃의 수신 슬롯으로 전달합니다. 값이 VMEM으로 복사되고 나면 이를 결과(`o_ref`에 담겨 있음)에 누적할 수 있습니다.

어떤 장치가 오른쪽 이웃보다 반복을 한 번 앞서가면 미묘한 경쟁 상태가 생길 수 있습니다. 이 경우 수신 측이 `working_slot`에서 읽는 동안 송신 측이 같은 슬롯으로 복사할 수 있습니다. 이를 피하기 위해 각 장치는 오른쪽 이웃의 `dst_ref`로 복사하기 전에, 오른쪽 이웃이 자신의 `working_slot`을 다 읽었다는 시그널을 보낼 때까지 `REGULAR` 세마포어에서 블로킹합니다. 이 예제처럼 작은 커널에서는 이 경쟁 상태가 거의 발생하지 않지만, `pl.delay` 명령을 사용해 장치를 인위적으로 멈추게 하는 등의 방법으로 일부러 발생시킬 수 있습니다.

이 커널은 최적이거나 완전히 일반적인 것은 아닙니다. 블록 전체가 VMEM에 들어가야 하고, 통신과 누적을 더 잘 교차시킬 여지도 있습니다. 이러한 최적화는 뒤에서 다룹니다.

```{code-cell} ipython3
---
executionInfo:
  elapsed: 248
  status: ok
  timestamp: 1744390460289
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: XrY5bMlvBroQ
outputId: 9216e749-48d2-43ff-d64b-bd419acf3e11
---
partition = P(None, 'x')
mesh = jax.make_mesh((num_devices,), ('x',), axis_types=(jax.sharding.AxisType.Auto,))
sharding = jax.sharding.NamedSharding(mesh, partition)

input_arr = jax.random.uniform(jax.random.key(0), shape=(8, 128 * num_devices))
input_arr = jax.device_put(input_arr, sharding)


def local_barrier(left_neighbor, right_neighbor, double_barrier=True):
  """Performs a barrier with neighbors on the global barrier semaphore.

  Optionally performs a second barrier, which prevents a potential race
  when reusing the same collective_id across kernel invocations.
  """
  barrier_sem = pltpu.get_barrier_semaphore()
  for neighbor in [left_neighbor, right_neighbor]:
    pl.semaphore_signal(
      barrier_sem,
      inc=1,
      device_id={'x': neighbor},
    )
  pl.semaphore_wait(barrier_sem, 2)
  if double_barrier:
    # 이중 배리어는 한쪽 이웃이 다음 호출에서 커널에 다시 진입해
    # 배리어 세마포어를 두 번째로 증가시키는 경쟁 상태를 막습니다.
    # 이런 일이 생기면 다른 쪽 이웃이 아직 준비되지 않았는데도
    # 현재 장치의 블로킹이 풀리게 됩니다.
    # 이중 배리어를 구현하기 위해 run_scoped를 사용해 두 번째
    # REGULAR 세마포어를 스택에 할당합니다.
    @functools.partial(pl.run_scoped,
                       second_barrier=pltpu.SemaphoreType.REGULAR)
    def _(second_barrier):
      for neighbor in [left_neighbor, right_neighbor]:
        pl.semaphore_signal(
          second_barrier,
          inc=1,
          device_id={'x': neighbor},
        )
      pl.semaphore_wait(second_barrier, 2)


def all_reduce_kernel(
    x_ref,
    o_ref,
    hbm_scratch,
    copy_sem,
    remote_recv_sem,
    remote_send_sem,
    capacity_sem,
    receive_scratch,
):
  outer_step = pl.program_id(0)
  working_slot = lax.rem(outer_step, 2)
  receiving_slot = 1 - working_slot

  my_id = lax.axis_index('x')
  right_neighbor = lax.rem(my_id + 1, num_devices)
  left_neighbor = lax.rem(my_id - 1 + num_devices, num_devices)

  @pl.when(outer_step == 0)
  def _():
    # 양쪽 이웃 모두와 통신할 것이므로
    # 시작할 때 양쪽 이웃과 배리어를 수행합니다.
    local_barrier(left_neighbor, right_neighbor)

    # o_ref, acc_scratch, hbm_scratch를 초기화합니다.
    o_ref[...] = jnp.zeros_like(o_ref)
    receive_scratch[...] = jnp.zeros_like(receive_scratch)
    initial_copy = pltpu.make_async_remote_copy(
        src_ref=x_ref,
        dst_ref=hbm_scratch.at[working_slot],
        send_sem=remote_send_sem,
        recv_sem=remote_recv_sem,
        device_id={'x': right_neighbor},
    )
    initial_copy.start()
    initial_copy.wait()

  # 받을 준비가 되었다고 왼쪽 이웃에게 시그널을 보냅니다.
  # 이 시그널이 없으면 왼쪽 이웃이 한 반복 이상 앞서가서
  # 우리의 작업 슬롯에 쓸 수 있습니다.
  pl.semaphore_signal(capacity_sem, inc=1, device_id={'x': left_neighbor})

  # 왼쪽 이웃이 보낸 부분 결과를 계산에 쓰기 위해
  # VMEM으로 복사합니다.
  local_copy = pltpu.make_async_copy(
      src_ref=hbm_scratch.at[working_slot],
      dst_ref=receive_scratch,
      sem=copy_sem,
  )
  local_copy.start()

  # 오른쪽 이웃이 받을 준비가 될 때까지 블로킹합니다.
  pl.semaphore_wait(capacity_sem, 1)
  # 값을 오른쪽 이웃으로 전달합니다.
  remote_copy = pltpu.make_async_remote_copy(
      src_ref=hbm_scratch.at[working_slot],
      dst_ref=hbm_scratch.at[receiving_slot],
      send_sem=remote_send_sem,
      recv_sem=remote_recv_sem,
      device_id={'x': right_neighbor},
  )
  remote_copy.start()
  # remote_copy가 진행되는 동안 로컬 복사를 마치고 누적합니다.
  local_copy.wait()
  o_ref[...] += receive_scratch[...]
  # 원격 복사가 끝날 때까지 블로킹합니다.
  remote_copy.wait()


out_shape = (
    jax.ShapeDtypeStruct((8, 128), jnp.float32),
    # 더블 버퍼가 HBM에 상주하도록
    # Pallas 출력으로 할당합니다.
    jax.ShapeDtypeStruct((2, 8, 128), jnp.float32),  # hbm_scratch
)

grid_spec = pltpu.PrefetchScalarGridSpec(
    num_scalar_prefetch=0,
    in_specs=[
        # 입력은 VMEM에 있습니다
        pl.BlockSpec(memory_space=pltpu.VMEM),
    ],
    out_specs=[
        # 출력은 VMEM에 있습니다
        pl.BlockSpec(memory_space=pltpu.VMEM),
        # 더블 버퍼는 HBM에 있습니다
        pl.BlockSpec(memory_space=pl.ANY),
    ],
    grid=(num_devices,),
    scratch_shapes=(
        [pltpu.SemaphoreType.DMA] * 3
        + [pltpu.SemaphoreType.REGULAR]  # capacity_sem
        + [pltpu.VMEM((8, 128), jnp.float32)]  # receive_scratch
    ),
)

kernel = pl.pallas_call(
    all_reduce_kernel,
    out_shape=out_shape,
    grid_spec=grid_spec,
    compiler_params=pltpu.CompilerParams(collective_id=0),
)

pallas_result = jax.jit(
    jax.shard_map(
        kernel,
        mesh=mesh,
        in_specs=partition,
        out_specs=partition,
        check_vma=False,
    )
)(input_arr)
pallas_result = jax.block_until_ready(pallas_result)[0]


def lax_sum(x):
  return lax.psum(x, 'x')


xla_result = jax.jit(
    jax.shard_map(
        lax_sum, mesh=mesh, in_specs=P(None, 'x'), out_specs=P(None, 'x')
    )
)(input_arr)

print('Input = ', input_arr[0, ::128])
print('Pallas result = ', pallas_result[0, ::128])
print('lax.psum result = ', xla_result[0, ::128])
difference = jnp.mean(jnp.abs(pallas_result - xla_result))
print('Difference |Pallas - lax.psum| = ', difference)
```

+++ {"id": "d8bsZAzQreC_"}

### 앞서 실행(run-ahead)과 경쟁 상태

일반적인 원칙으로, 성능을 극대화하려면 프로그램의 정확성을 해치지 않는 범위에서 장치가 동기화 없이 다른 장치보다 가능한 한 앞서 실행되도록 허용하는 것이 좋습니다. 매 반복을 시작할 때마다 모든 장치에 배리어를 강제할 수도 있지만, 그러면 프로그램의 성능이 매 반복에서 가장 느린 장치에 발이 묶입니다. 동기화를 완화해 어느 정도 앞서 실행되도록 허용하면, 한 반복에서 느렸던 장치가 다음 반복에서 따라잡을 수 있으므로 반복 간, 장치 간 지연 시간의 편차를 더 잘 흡수할 수 있습니다.

앞에서 작성한 all-reduce 커널은 장치가 앞서 실행되는 것을 허용하지만, 이웃과의 차이는 한 반복 미만으로 제한합니다(다만 이웃이 아닌 장치끼리는 차이가 한 반복을 넘을 수 있습니다). 세마포어 동기화가 왜 필요한지 이해하기 위해, 한 장치(가령 장치 2)가 멈춰서 다른 장치보다 뒤처지는 경우를 생각해 봅시다. RDMA에는 "핸드셰이크"가 없어서, 데이터가 도착하기를 기다리는 동안 블로킹되는 것은 수신 측뿐입니다. 따라서 각 장치는 다음 RDMA가 도착하기를 기다리며 블로킹되기 전까지 최대 한 반복 앞서갈 수 있습니다. 장치가 N개라면 마지막 장치는 첫 번째 장치보다 최대 N번 반복만큼 앞설 수 있다는 뜻입니다.

![race_condition](../../_static/pallas/distributed/race_condition.svg)

반대 방향의 동기화를 추가하지 않으면(즉, 송신 측을 강제로 블로킹하지 않으면) 장치 1은 장치 2보다 최대 `N`번 반복(`N = num_devices`)만큼 앞서갈 수 있으며, 그 과정에서 여러 번 쓰기를 보내 값을 덮어쓸 수 있습니다. 앞에서 작성한 `all_reduce` 커널에서는 이를 해결하기 위해 "핸드셰이크" 프로토콜을 구현했습니다. 수신 측이 받을 준비가 되었다고 송신 측에 시그널을 보내고, 송신 측은 그 뒤에야 다음 RDMA를 시작하는 방식입니다.

+++ {"id": "UD8lNrqsUeXy"}

### 양방향 통신

앞의 커널들에서는 링을 따라 왼쪽에서 오른쪽으로, 한 방향으로만 통신했습니다. 하지만 ICI 연결은 양방향이므로, 반대 방향인 오른쪽에서 왼쪽으로 값을 보내지 않으면 사실상 전체 대역폭의 절반을 낭비하는 셈입니다. 이번 커널에서는 ICI 대역폭을 최대한 활용하기 위해 양방향으로 통신하는 예를 보여 줍니다.

+++ {"id": "4KjakLhbBk73"}

### 예제: 양방향 reduce-scatter (`lax.psum_scatter`)

reduce-scatter 연산은 all-reduce 뒤에 scatter를 수행하는 것과 같습니다. 거꾸로 말하면 all-reduce는 reduce-scatter 뒤에 all-gather를 수행하는 것과 같습니다.

다음 그림은 이 연산의 의미를 보여 줍니다. 처음에 각 장치는 부분합의 모음(`A0`처럼 글자 + 숫자로 나타냄)을 가지고 있다고 가정합니다. 목표는 한 축(숫자)을 따라 리듀스하면서 다른 축(글자)을 따라 샤딩하는 것입니다.

![reduce_scatter_1](../../_static/pallas/distributed/reduce_scatter_1.svg)

양방향 통신 전략을 구현하기 위해 각 입력 블록을 반으로 나누고 각 절반에 방향을 지정합니다. 각 블록의 위쪽 절반은 오른쪽에서 왼쪽으로, 아래쪽 절반은 왼쪽에서 오른쪽으로 전달합니다. 앞의 all-reduce 및 all-gather 커널의 통신 패턴과 다른 두 번째 점은, 누적기 또는 부분합을 전달하고 입력은 각 장치에 로컬로 둔다는 것입니다. 입력을 전달하고 누적기는 장치에 로컬로 두었던 이전 예제들과는 반대입니다. all-reduce와 달리 입력 데이터의 대부분은 해당 장치에 로컬로 저장될 출력에 포함되지 않으므로, 이 문제에는 누적기를 전달하는 방식이 더 자연스럽습니다. (예를 들어 위 그림에서 `B0`, `C0`, `D0`은 최종적으로 `A`를 가진 장치에 저장되지 않습니다.)

다음 그림은 이 통신 패턴을 보여 주며, 색칠된 상자는 (입력이 아니라!) 누적기를 나타냅니다. 처음에 누적기는 단순히 입력에 들어 있던 값입니다. 알고리즘의 매 반복에서 양쪽 방향의 이웃으로부터 부분합을 받습니다. 그런 다음 입력에서 알맞은 슬라이스를 계산해 부분합 버퍼에 누적하고, 새 부분합을 다음 이웃으로 전달합니다. N번 반복하고 나면 누적기가 모든 장치를 거치게 되므로 최종적으로 전체 합을 담게 됩니다.

![reduce_scatter_2](../../_static/pallas/distributed/reduce_scatter_2.svg)

커널 구성 면에서는 Pallas 그리드에 `phase` 차원을 추가로 도입합니다. 이 차원은 현재 어느 누적기(왼쪽 또는 오른쪽)를 계산하고 있는지 나타냅니다. `phase=0`은 왼쪽으로 이동하는 누적기를, `phase=1`은 오른쪽으로 이동하는 누적기를 나타냅니다. 그런 다음 두 페이즈를 파이프라이닝합니다. 즉, 한 페이즈의 결과를 계산하는 동안 다음 페이즈를 준비하기 위해 이전에 계산한 값을 반대 방향으로 전송합니다. 예를 들어 `phase=0`(왼쪽)일 때는 먼저 이전 반복에서 계산한 결과를 오른쪽 이웃으로 전송하는 DMA(오른쪽 DMA)를 시작합니다. 그런 다음 왼쪽 버퍼에 누적하고 결과를 HBM에 저장합니다. 이어서 오른쪽 DMA가 완료되기를 기다려 `phase=1`(오른쪽)에서 쓸 준비를 마칩니다.

```{code-cell} ipython3
---
executionInfo:
  elapsed: 362
  status: ok
  timestamp: 1744390460871
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: nRauUAxNHg28
---
partition = P(None, 'x')
mesh = jax.make_mesh((num_devices,), ('x',), axis_types=(jax.sharding.AxisType.Auto,))
sharding = jax.sharding.NamedSharding(mesh, partition)

# 절반 슬라이스가 최소한 VREG의 크기인 (8, 128)이 되도록
# 블록 크기는 (16, 128)이어야 합니다. 이렇게 하면
# 컴파일러가 타일링하기 쉬워집니다.
block_size = (16, 128)
input_arr = jax.random.uniform(
    jax.random.key(0),
    shape=(block_size[0] * num_devices, block_size[1] * num_devices),
)
input_arr = jax.device_put(input_arr, sharding)

LEFT = 0
RIGHT = 1


def mod(x, n):
  return lax.rem(x + n, n)


def signal(left_or_right, semaphore):
  my_id = lax.axis_index('x')
  if left_or_right == LEFT:
    neighbor = mod(my_id - 1, num_devices)
  else:
    neighbor = mod(my_id + 1, num_devices)
  pl.semaphore_signal(
      semaphore,
      inc=1,
      device_id={'x': neighbor},
  )


def reduce_scatter_kernel(
    x_ref,
    o_ref,
    hbm_scratch,
    local_copy_sem,
    left_recv_sem,
    left_send_sem,
    right_recv_sem,
    right_send_sem,
    left_capacity_sem,
    right_capacity_sem,
    accum_scratch,
):
  outer_step = pl.program_id(0)
  phase = pl.program_id(1)
  is_start = jnp.logical_and(outer_step == 0, phase == 0)
  last_iteration = outer_step == pl.num_programs(0) - 1

  working_slot = lax.rem(outer_step, 2)
  receiving_slot = 1 - working_slot
  my_id = lax.axis_index('x')
  right_neighbor = mod(my_id + 1, num_devices)
  left_neighbor = mod(my_id - 1, num_devices)

  left_copy_device = mod(my_id + outer_step + 1, num_devices)
  right_copy_device = mod(my_id - outer_step - 1, num_devices)
  # 슬라이스는 pl.ds(start, size)로 지정할 수 있습니다
  left_copy_slice = pl.ds(0, block_size[0] // 2)
  right_copy_slice = pl.ds(block_size[0] // 2, block_size[0] // 2)
  current_phase_slice = pl.ds(phase * (block_size[0] // 2), block_size[0] // 2)

  initial_left_copy = pltpu.make_async_remote_copy(
      src_ref=x_ref.at[my_id, left_copy_slice],
      dst_ref=hbm_scratch.at[working_slot, left_copy_slice],
      send_sem=left_send_sem,
      recv_sem=left_recv_sem,
      device_id={'x': left_neighbor},
  )

  initial_right_copy = pltpu.make_async_remote_copy(
      src_ref=x_ref.at[my_id, right_copy_slice],
      dst_ref=hbm_scratch.at[working_slot, right_copy_slice],
      send_sem=right_send_sem,
      recv_sem=right_recv_sem,
      device_id={'x': right_neighbor},
  )

  left_copy = pltpu.make_async_remote_copy(
      src_ref=hbm_scratch.at[working_slot, left_copy_slice],
      dst_ref=hbm_scratch.at[receiving_slot, left_copy_slice],
      send_sem=left_send_sem,
      recv_sem=left_recv_sem,
      device_id={'x': left_neighbor},
  )
  right_copy = pltpu.make_async_remote_copy(
      # 참고: 다음 outer_step 반복으로 복사하므로
      # 오른쪽 복사는 슬롯이 뒤바뀌어 있습니다.
      src_ref=hbm_scratch.at[receiving_slot, right_copy_slice],
      dst_ref=hbm_scratch.at[working_slot, right_copy_slice],
      send_sem=right_send_sem,
      recv_sem=right_recv_sem,
      device_id={'x': right_neighbor},
  )

  # --- 프롤로그 ---
  @pl.when(is_start)
  def _():
    # 양쪽 이웃 모두와 통신할 것이므로
    # 시작할 때 양쪽 이웃과 배리어를 수행합니다.
    local_barrier(left_neighbor, right_neighbor)

    # 초기 복사로 o_ref, acc_scratch, hbm_scratch를 초기화합니다.
    o_ref[...] = jnp.zeros_like(o_ref[...])
    accum_scratch[...] = jnp.zeros_like(accum_scratch[...])

    initial_left_copy.start()
    initial_left_copy.wait()
    initial_right_copy.start()

    # 왼쪽 이웃에게 오른쪽으로 보내도 된다고 알립니다.
    # (오른쪽 이웃에게는 그 반대)
    signal(LEFT, right_capacity_sem)
    signal(RIGHT, left_capacity_sem)

  # --- 본문 ---
  # 커널 본문을 시작할 때 이전 페이즈에서 계산한 결과를
  # 이웃으로 복사하는 DMA를 시작합니다.
  # 이렇게 하면 이전 페이즈의 결과를 보내는 통신을
  # 현재 페이즈의 계산과 겹칠 수 있습니다.
  @pl.when(~is_start)
  def _():
    @pl.when(phase == LEFT)
    def _():
      # 오른쪽 이웃이 오른쪽으로 보내도 된다고 알려 줄 때까지
      # 여기서 블로킹합니다.
      pl.semaphore_wait(right_capacity_sem, 1)
      right_copy.start()

    @pl.when(phase == RIGHT)
    def _():
      # 왼쪽 이웃이 왼쪽으로 보내도 된다고 알려 줄 때까지
      # 여기서 블로킹합니다.
      pl.semaphore_wait(left_capacity_sem, 1)
      left_copy.start()

  local_copy = pltpu.make_async_copy(
      src_ref=hbm_scratch.at[working_slot, current_phase_slice],
      dst_ref=accum_scratch,
      sem=local_copy_sem,
  )
  local_copy.start()
  local_copy.wait()

  @pl.when(~last_iteration)
  def _():
    @pl.when(phase == LEFT)
    def _():
      accum_scratch[...] += x_ref[left_copy_device, left_copy_slice]

    @pl.when(phase == RIGHT)
    def _():
      accum_scratch[...] += x_ref[right_copy_device, right_copy_slice]

  local_copy = pltpu.make_async_copy(
      src_ref=accum_scratch,
      dst_ref=hbm_scratch.at[working_slot, current_phase_slice],
      sem=local_copy_sem,
  )
  local_copy.start()
  local_copy.wait()

  @pl.when(is_start)
  def _():
    initial_right_copy.wait()

  # 커널 본문의 끝에서 이전 페이즈의 DMA를 기다려
  # 다음 페이즈에서 쓸 결과가 준비되도록 합니다.
  @pl.when(~is_start)
  def _():
    @pl.when(phase == LEFT)
    def _():
      right_copy.wait()
      signal(LEFT, right_capacity_sem)

    @pl.when(phase == RIGHT)
    def _():
      left_copy.wait()
      signal(RIGHT, left_capacity_sem)

  # --- 에필로그 ---
  # 마지막 반복에서 결과를 저장합니다.
  @pl.when(last_iteration)
  def _():
    # 종료할 때 값이 0이 되도록 세마포어를 정리합니다.
    @pl.when(phase == LEFT)
    def _():
      o_ref[left_copy_slice, ...] = accum_scratch[...]
      pl.semaphore_wait(right_capacity_sem, 1)

    @pl.when(phase == RIGHT)
    def _():
      o_ref[right_copy_slice, ...] = accum_scratch[...]
      pl.semaphore_wait(left_capacity_sem, 1)


out_shape = (
    jax.ShapeDtypeStruct((block_size[0], block_size[1]), jnp.float32),  # 출력
    # 형태: [작업/수신, block[0], block[1]]
    jax.ShapeDtypeStruct(
        (2, block_size[0], block_size[1]), jnp.float32
    ),  # hbm_scratch
)

grid_spec = pltpu.PrefetchScalarGridSpec(
    num_scalar_prefetch=0,
    in_specs=[
        pl.BlockSpec(memory_space=pltpu.VMEM),
    ],
    out_specs=[
        pl.BlockSpec(memory_space=pltpu.VMEM),
        pl.BlockSpec(memory_space=pl.ANY),
    ],
    grid=(num_devices, 2),
    scratch_shapes=(
        [pltpu.SemaphoreType.DMA] * 5
        + [pltpu.SemaphoreType.REGULAR] * 2  # 용량(capacity) 세마포어
        + [
            pltpu.VMEM((block_size[0] // 2, block_size[1]), jnp.float32)
        ]  # accum_scratch
    ),
)


def pallas_reduce_scatter(input_arr):
  input_arr = input_arr.reshape(num_devices, block_size[0], block_size[1])
  return pl.pallas_call(
      reduce_scatter_kernel,
      out_shape=out_shape,
      grid_spec=grid_spec,
      compiler_params=pltpu.CompilerParams(collective_id=0),
  )(input_arr)[0]


pallas_result = jax.jit(
    jax.shard_map(
        pallas_reduce_scatter,
        mesh=mesh,
        in_specs=P(None, 'x'),
        out_specs=P('x', None),
        check_vma=False,
    )
)(input_arr)

pallas_result = jax.block_until_ready(pallas_result)
```

```{code-cell} ipython3
---
executionInfo:
  elapsed: 917
  status: ok
  timestamp: 1744390461967
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: E-NMh-_teoi4
outputId: 6c8b82bc-ed64-4cc1-8c5f-65e29cdb333c
---
# 결과를 XLA와 비교합니다.
def lax_reduce_sum_scatter(x):
  x = x.reshape(num_devices, block_size[0], block_size[1])
  return lax.psum_scatter(x, 'x')


xla_result = jax.jit(
    jax.shard_map(
        lax_reduce_sum_scatter,
        mesh=mesh,
        in_specs=P(None, 'x'),
        out_specs=P('x', None),
    )
)(input_arr)

print('Input:', input_arr.shape, input_arr[::4, 0])
print('Pallas Result:', pallas_result.shape, pallas_result[::4, 0])
print('lax.psum_scatter Result:', xla_result.shape, xla_result[::4, 0])
print(
    'Difference |Pallas - lax.psum_scatter|:',
    jnp.max(jnp.abs(pallas_result - xla_result)),
)
```

+++ {"id": "ThKas40r40Ji"}

### 원격 DMA와 로컬 DMA의 중첩 파이프라인

앞에서 작성한 all-reduce와 reduce-scatter 커널에는 한계가 있습니다. 원격 DMA로 복사하는 블록이 누적에 사용하는 작업용 VMEM에 들어갈 만큼 작아야 한다는 점입니다. 커널에 따라서는 블록 크기를 더 크게 잡아야 TPU를 더 잘 활용할 수 있습니다. 예를 들어 행렬 곱셈에는 $O(N^3)$ 정도의 계산 연산이 필요하지만 메모리 전송은 $O(N^2)$이면 됩니다. 따라서 장치 간에 전송되는 작업 블록 각각을 충분히 크게 만들어, 연산이 계산 바운드(compute bound)가 되고 통신 비용은 파이프라이닝으로 감출 수 있게 하는 것이 좋습니다. 참고로 TPU(v4/v5 세대)의 VMEM은 보통 10~100MB 수준인 반면 HBM은 10~100GB입니다.

이 문제를 해결하려면 장치 간의 더 큰 HBM-HBM 전송을 파이프라이닝하는 "외부 커널" 안에, 로컬 HBM-VMEM 파이프라이닝을 처리하는 "내부 커널"을 작성할 수 있어야 합니다. Pallas는 `emit_pipeline` 함수로 중첩 파이프라인을 구성하는 API를 제공합니다. `emit_pipeline`에 대한 일반적인 개요는 [TPU 파이프라이닝](pallas_tpu_emit_pipeline) 가이드를 참고하세요. 외부 커널에는 원격 HBM-HBM 전송만 있으므로, `pallas_call`이 HBM-VMEM 전송을 위해 제공하는 내장 파이프라이닝은 사용하지 않습니다. 다음 코드 골격은 이 패턴을 사용하는 일반적인 프로그램 구조를 보여 줍니다:

```python

def outer_kernel(...):
  # ... 원격 HBM-HBM 전송을 파이프라이닝하는 작업을 수행합니다 (외부 커널)

  def inner_kernel(...):
    # ... 작업을 수행합니다 (내부 커널)
  pltpu.emit_pipeline(
          inner_kernel,
          grid=inner_grid,
          in_specs=...,
          out_specs=...,
  )(inner_kernel_args)
  # ... 추가 작업을 수행합니다 (외부 커널)

pl.pallas_call(
  outer_kernel,
  grid=outer_grid,
  in_specs=...
  out_specs=...
  scratch=inner_kernel_allocs
)
```

+++ {"id": "DzFeQjYaasX5"}

### 예제: 큰 HBM 블록을 사용하는 reduce-scatter

다음 예제에서는 앞의 reduce-scatter 예제를 수정해 중첩된 내부 파이프라인을 활용합니다. `reduce_scatter`의 통신 비용과 계산 비용은 모두 입력 크기에 선형으로 비례하므로, 블록 크기를 키운다고 해서 반드시 연산이 계산 바운드가 되리라고 기대하지는 않습니다. 이 예제는 순전히 파이프라인 이미터(emitter)를 사용하는 방법을 보여 주기 위한 것입니다.

VMEM에 두기에는 부적절할 만큼 외부 커널의 블록 크기를 키우고, 모든 입력과 출력을 HBM에 할당합니다(`memory_space=MemorySpace.ANY`). 이전 커널과 크게 달라지는 부분은 누적을 수행하는 커널 본문뿐입니다. HBM에서 VMEM으로 복사하고, 누적하고, 다시 HBM으로 복사하는 일을 직접 하는 대신 `emit_pipeline`을 사용해 메모리 전송을 맡깁니다. 누적은 VMEM에 적합한 훨씬 작은 블록 크기를 사용하는 내부 커널에서 수행합니다.

이전 커널의 본문에서는 다음과 같이 HBM의 데이터를 VMEM 누적기로 복사하고, 값을 더한 다음, 결과를 다시 HBM으로 복사했습니다:

```python
local_copy = pltpu.make_async_copy(
    src_ref=hbm_scratch.at[working_slot, current_phase_slice],
    dst_ref=accum_scratch,
    sem=local_copy_sem,
)
local_copy.start()
local_copy.wait()
@pl.when(~last_iteration)
def _():
  @pl.when(phase == LEFT)
  def _():
    accum_scratch[...] += x_ref[left_copy_device, left_copy_slice]
  @pl.when(phase == RIGHT)
  def _():
    accum_scratch[...] += x_ref[right_copy_device, right_copy_slice]
local_copy = pltpu.make_async_copy(
    src_ref=accum_scratch,
    dst_ref=hbm_scratch.at[working_slot, current_phase_slice],
    sem=local_copy_sem,
)
local_copy.start()
local_copy.wait()
```

새 커널에서는 이를 다음 `emit_pipeline` 호출로 대체합니다:

```python
def inner_kernel(input_ref, accum_in_ref, accum_out_ref):
  accum_out_ref[...] = accum_in_ref[...] + input_ref[...]
accum_pipeline = pltpu.emit_pipeline(inner_kernel,
                                     in_specs=[inner_block_spec, inner_block_spec],
                                     out_specs=inner_block_spec,
                                     grid=inner_grid)
@pl.when(~last_iteration)
def _():
  @pl.when(phase == LEFT)
  def _():
    accum_pipeline(x_ref.at[left_copy_device, left_copy_slice],
                   hbm_scratch.at[working_slot, left_copy_slice],
                   hbm_scratch.at[working_slot, left_copy_slice],
    )
  @pl.when(phase == RIGHT)
  def _():
    accum_pipeline(x_ref.at[right_copy_device, right_copy_slice],
                   hbm_scratch.at[working_slot, right_copy_slice],
                   hbm_scratch.at[working_slot, right_copy_slice],
    )
```

`hbm_scratch`에 있는 누적기는 입력과 출력으로 두 번 전달됩니다. 따라서 파이프라인은 누적기의 각 블록을 VMEM으로 읽어 들여 `x_ref`의 대응하는 블록을 더하고, 그 합을 같은 블록에 다시 씁니다.

전체 커널은 다음과 같습니다:

```{code-cell} ipython3
---
executionInfo:
  elapsed: 997
  status: ok
  timestamp: 1744390463178
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: 27jni-pSartL
---
partition = P(None, 'x')
mesh = jax.make_mesh((num_devices,), ('x',), axis_types=(jax.sharding.AxisType.Auto,))
sharding = jax.sharding.NamedSharding(mesh, partition)

# VMEM에 두고 싶지 않을 만큼 큰 외부 커널 블록 크기를 고릅니다.
# 학습 목적으로 (4096, 4096)을 사용하지만,
# 원칙적으로는 훨씬 더 커도 됩니다.
outer_block_size = (4096, 4096)
# 내부 커널에는 더 작은 VMEM 블록 크기를 고릅니다.
inner_block_size = (128, 128)
input_arr = jax.random.uniform(
    jax.random.key(0),
    shape=(
        outer_block_size[0] * num_devices,
        outer_block_size[1] * num_devices,
    ),
)
input_arr = jax.device_put(input_arr, sharding)


inner_grid = (
    outer_block_size[0] // inner_block_size[0] // 2,
    outer_block_size[1] // inner_block_size[1],
)
inner_block_spec = pl.BlockSpec(
    index_map=lambda i, j: (i, j),
    block_shape=inner_block_size,
    memory_space=pltpu.VMEM,
)


def reduce_scatter_kernel(
    x_ref,
    o_ref,
    hbm_scratch,
    left_recv_sem,
    left_send_sem,
    copy_sem,
    right_recv_sem,
    right_send_sem,
    left_capacity_sem,
    right_capacity_sem,
):
  outer_step = pl.program_id(0)
  phase = pl.program_id(1)
  is_start = jnp.logical_and(outer_step == 0, phase == 0)
  last_iteration = outer_step == pl.num_programs(0) - 1

  working_slot = lax.rem(outer_step, 2)
  receiving_slot = 1 - working_slot
  my_id = lax.axis_index('x')
  right_neighbor = mod(my_id + 1, num_devices)
  left_neighbor = mod(my_id - 1, num_devices)

  left_copy_device = mod(my_id + outer_step + 1, num_devices)
  right_copy_device = mod(my_id - outer_step - 1, num_devices)
  left_copy_slice = pl.ds(0, outer_block_size[0] // 2)
  right_copy_slice = pl.ds(outer_block_size[0] // 2, outer_block_size[0] // 2)
  current_phase_slice = pl.ds(
      phase * (outer_block_size[0] // 2), outer_block_size[0] // 2
  )

  initial_left_copy = pltpu.make_async_remote_copy(
      src_ref=x_ref.at[my_id, left_copy_slice],
      dst_ref=hbm_scratch.at[working_slot, left_copy_slice],
      send_sem=left_send_sem,
      recv_sem=left_recv_sem,
      device_id={'x': left_neighbor},
  )

  initial_right_copy = pltpu.make_async_remote_copy(
      src_ref=x_ref.at[my_id, right_copy_slice],
      dst_ref=hbm_scratch.at[working_slot, right_copy_slice],
      send_sem=right_send_sem,
      recv_sem=right_recv_sem,
      device_id={'x': right_neighbor},
  )

  left_copy = pltpu.make_async_remote_copy(
      src_ref=hbm_scratch.at[working_slot, left_copy_slice],
      dst_ref=hbm_scratch.at[receiving_slot, left_copy_slice],
      send_sem=left_send_sem,
      recv_sem=left_recv_sem,
      device_id={'x': left_neighbor},
  )
  right_copy = pltpu.make_async_remote_copy(
      src_ref=hbm_scratch.at[receiving_slot, right_copy_slice],
      dst_ref=hbm_scratch.at[working_slot, right_copy_slice],
      send_sem=right_send_sem,
      recv_sem=right_recv_sem,
      device_id={'x': right_neighbor},
  )

  # --- 프롤로그 ---
  @pl.when(is_start)
  def _():
    # 양쪽 이웃 모두와 통신할 것이므로
    # 시작할 때 양쪽 이웃과 배리어를 수행합니다.
    local_barrier(left_neighbor, right_neighbor)

    initial_left_copy.start()
    initial_left_copy.wait()
    initial_right_copy.start()

    # 왼쪽 이웃에게 오른쪽으로 보내도 된다고 알립니다.
    # (오른쪽 이웃에게는 그 반대)
    signal(LEFT, right_capacity_sem)
    signal(RIGHT, left_capacity_sem)

  @pl.when(~is_start)
  def _():
    @pl.when(phase == LEFT)
    def _():
      # 오른쪽 이웃이 오른쪽으로 보내도 된다고 알려 줄 때까지
      # 여기서 블로킹합니다.
      pl.semaphore_wait(right_capacity_sem, 1)
      right_copy.start()

    @pl.when(phase == RIGHT)
    def _():
      # 왼쪽 이웃이 왼쪽으로 보내도 된다고 알려 줄 때까지
      # 여기서 블로킹합니다.
      pl.semaphore_wait(left_capacity_sem, 1)
      left_copy.start()

  # --- 본문 ---
  def inner_kernel(input_ref, accum_in_ref, accum_out_ref):
    accum_out_ref[...] = accum_in_ref[...] + input_ref[...]

  accum_pipeline = pltpu.emit_pipeline(
      inner_kernel,
      in_specs=[inner_block_spec, inner_block_spec],
      out_specs=inner_block_spec,
      grid=inner_grid,
  )

  @pl.when(~last_iteration)
  def _():
    @pl.when(phase == LEFT)
    def _():
      accum_pipeline(
          x_ref.at[left_copy_device, left_copy_slice],
          hbm_scratch.at[working_slot, left_copy_slice],
          hbm_scratch.at[working_slot, left_copy_slice],
      )

    @pl.when(phase == RIGHT)
    def _():
      accum_pipeline(
          x_ref.at[right_copy_device, right_copy_slice],
          hbm_scratch.at[working_slot, right_copy_slice],
          hbm_scratch.at[working_slot, right_copy_slice],
      )

  # --- 에필로그 ---
  @pl.when(is_start)
  def _():
    initial_right_copy.wait()

  @pl.when(~is_start)
  def _():
    @pl.when(phase == LEFT)
    def _():
      right_copy.wait()
      signal(LEFT, right_capacity_sem)

    @pl.when(phase == RIGHT)
    def _():
      left_copy.wait()
      signal(RIGHT, left_capacity_sem)

  # 마지막 반복에서 결과를 저장합니다.
  @pl.when(last_iteration)
  def _():
    output_copy = pltpu.make_async_copy(
        src_ref=hbm_scratch.at[working_slot, current_phase_slice],
        dst_ref=o_ref.at[current_phase_slice],
        sem=copy_sem,
    )
    output_copy.start()
    output_copy.wait()

    # 종료할 때 값이 0이 되도록 세마포어를 정리합니다.
    @pl.when(phase == LEFT)
    def _():
      pl.semaphore_wait(right_capacity_sem, 1)

    @pl.when(phase == RIGHT)
    def _():
      pl.semaphore_wait(left_capacity_sem, 1)


out_shape = (
    jax.ShapeDtypeStruct(
        (outer_block_size[0], outer_block_size[1]), jnp.float32
    ),
    # 형태: [작업/수신, block[0], block[1]]
    jax.ShapeDtypeStruct(
        (2, outer_block_size[0], outer_block_size[1]), jnp.float32
    ),  # hbm_scratch
)

grid_spec = pltpu.PrefetchScalarGridSpec(
    num_scalar_prefetch=0,
    in_specs=[
        pl.BlockSpec(memory_space=pl.ANY),
    ],
    out_specs=[
        pl.BlockSpec(memory_space=pl.ANY),
        pl.BlockSpec(memory_space=pl.ANY),
    ],
    grid=(num_devices, 2),
    scratch_shapes=(
        [pltpu.SemaphoreType.DMA] * 5
        + [pltpu.SemaphoreType.REGULAR] * 2  # 용량(capacity) 세마포어
    ),
)


def pallas_reduce_scatter(input_arr):
  input_arr = input_arr.reshape(
      num_devices, outer_block_size[0], outer_block_size[1]
  )
  return pl.pallas_call(
      reduce_scatter_kernel,
      out_shape=out_shape,
      grid_spec=grid_spec,
      compiler_params=pltpu.CompilerParams(collective_id=0),
  )(input_arr)[0]


pallas_result = jax.jit(
    jax.shard_map(
        pallas_reduce_scatter,
        mesh=mesh,
        in_specs=P(None, 'x'),
        out_specs=P('x', None),
        check_vma=False,
    )
)(input_arr)

pallas_result = jax.block_until_ready(pallas_result)
```

```{code-cell} ipython3
---
executionInfo:
  elapsed: 1132
  status: ok
  timestamp: 1744390464532
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: cTEyiMDyx9Y0
outputId: 70ce154e-dab2-4ae0-e297-c4774d29da85
---
# 이제 결과를 XLA와 비교합니다.
def lax_reduce_sum_scatter(x):
  x = x.reshape(num_devices, outer_block_size[0], outer_block_size[1])
  return lax.psum_scatter(x, 'x')


xla_result = jax.jit(
    jax.shard_map(
        lax_reduce_sum_scatter,
        mesh=mesh,
        in_specs=P(None, 'x'),
        out_specs=P('x', None),
    )
)(input_arr)

print('Input:', input_arr.shape, input_arr[::4, 0])
print('Pallas Result:', pallas_result.shape, pallas_result[::4, 0])
print('lax.psum_scatter Result:', xla_result.shape, xla_result[::4, 0])
print(
    'Difference |Pallas - lax.psum_scatter|:',
    jnp.max(jnp.abs(pallas_result - xla_result)),
)
```

+++ {"id": "zz5AFbriliyv"}

## 마지막 참고 사항

### Megacore

일부 TPU에는 여러 코어가 [Megacore](pallas_tpu_megacore) 구성으로 들어 있습니다. 이 구성에서는 일반적으로 하나의 코어에서만 DMA를 시작하고, HBM-HBM 전송만 수행하기를 권장합니다. 이렇게 하려면 그리드 축 중 하나를 코어 수(`jax.devices()[0].num_cores`로 얻을 수 있습니다)로 설정하고, 해당 축의 dimension_semantics를 `"parallel"`로 설정하세요. 그러면 `core_index = pl.program_id(axis)`로 그 축의 코어 인덱스를 얻고, `@pl.when(core_index==i)`로 해당 코어에서만 실행할 코드를 작성할 수 있습니다.

### XLA와의 상호작용

이 튜토리얼에서는 `lax.all_gather`, `lax.psum`, `lax.psum_scatter` 등 JAX 집합 연산의 기능을 재현하는 여러 커널 예제를 다루었습니다. 한 가지 중요한 주의 사항은 Pallas 커널이 XLA 컴파일러에 어느 정도 불투명해서, XLA가 평소라면 수행했을 최적화를 일부 놓칠 수 있다는 점입니다. 예를 들어 XLA는 커스텀 커널을 작성하지 않아도 집합 연산을 비동기적으로 디스패치해 통신과 계산을 교차시킬 수 있습니다. Pallas 커널이 관여하면 이런 최적화가 보장되지 않으므로, 프로그램을 프로파일링해 문제가 되는지 확인하는 것이 중요합니다. 또 다른 예로, 이 튜토리얼에서 중첩 파이프라인을 생성하는 데 사용한 `emit_pipeline` 함수는 XLA 컴파일러에 보이지 않으므로 인접한 연산과 융합될 수 없습니다.

### 다음 단계

이어서 해 볼 만한 훌륭한 연습 문제로는 분산 행렬 곱셈 구현하기, `lax.all_to_all` 구현하기, 동기화를 완화해 더 많이 앞서 실행되도록 허용하기 등이 있습니다.
