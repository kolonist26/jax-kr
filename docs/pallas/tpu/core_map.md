---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.8
kernelspec:
  name: python3
  display_name: Python 3
---

# Pallas의 코어별 프로그래밍

+++

이 가이드에서는 `pl.core_map`을 사용해 Pallas 커널을 작성하는 방법을 살펴봅니다. `pallas_call`과 비교했을 때 `core_map`에는 몇 가지 핵심적인 특징이 있습니다:

* **코어 수준 프로그래밍**: JAX 장치가 아니라 TPU/GPU 코어 하나를 위한 코드를 작성합니다. 따라서 각 코어에서 무엇을 실행할지, 코어들이 서로 어떻게 통신하고 작업을 분배할지를 완전히 제어할 수 있습니다.

* **집합 연산(collective)**: `core_map`은 물리적 코어를 명시적으로 모델링하므로 코어 간 통신을 안전하게 표현할 수 있습니다.

* **플랫폼 범용성**: `core_map` 프로그래밍 모델은 보일러플레이트를 최소한만 바꾸면 TPU(TensorCore와 SparseCore)와 GPU에서 모두 동작합니다.

+++

이 가이드는 TPU에 초점을 맞춥니다. GPU에서 `core_map`을 사용해 스레드를 더 유연하게 다루는 방법은 [Pallas GPU `core_map` 튜토리얼](https://docs.jax.dev/en/latest/pallas/gpu/reference.html#using-core-map)을 참고하세요.

+++

## 환경 설정

최신 가속기에는 장치 하나에 코어가 여러 개 있는 경우가 많습니다. 최근 TPU 칩(v4, v5p)에서는 JAX 장치마다 TensorCore가 2개 있을 수 있습니다([Megacore](https://cloud.google.com/tpu/docs/system-architecture-tpu-vm#chips)라고도 합니다). 일부 TPU(v5p, v6e, 7x)에는 [SparseCore](https://openxla.org/xla/sparsecore#specifications_at_a_glance)도 있으며, 각 SparseCore는 여러 서브코어로 이루어져 있습니다.

이 가이드는 v5p 칩에서 작성했습니다. 이 칩에는 장치 4개(각각 TensorCore 2개)와 SparseCore 4개(각각 서브코어 16개)가 있습니다.

```{code-cell}
---
executionInfo:
  status: ok
  timestamp: 1764795546418
  user_tz: 480
  elapsed: 2087
  user:
    displayName: Ivy Zheng
    userId: '15297372265856137303'
outputId: 01976bb1-2f2f-40e9-ca23-f0e480a82ab3
---
from functools import partial

import jax
from jax.sharding import NamedSharding
from jax.experimental import pallas as pl
from jax.pallas import tpu as pltpu
from jax.pallas import tpu_sc as plsc
import jax.numpy as jnp
import numpy as np


num_devices = jax.local_device_count()
assert num_devices > 1, "Please run this notebook with more than one device."

tpu_info = pltpu.get_tpu_info()  # 이 노트북은 TPU에서만 실행됩니다.
print(f"Running on {num_devices} TPU {tpu_info.chip_version} devices.")
```

일반적인 TPU 장치 메시 외에 코어 메시도 만들어야 합니다. 지금 다루는 장치 4개짜리 메시에 길이가 2인 `core`라는 차원을 하나 더 추가한다고 생각하면 됩니다. 그러면 코어는 모두 8개입니다.

```{code-cell}
---
executionInfo:
  status: ok
  timestamp: 1764795546665
  user_tz: 480
  elapsed: 57
  user:
    displayName: Ivy Zheng
    userId: '15297372265856137303'
outputId: 1ea63c2f-3aec-4cdd-9674-d0e2df32460c
---
# 장치 메시
mesh = jax.make_mesh((jax.device_count(),), ('device',))
print(mesh)

# JAX 장치 안의 코어 메시
tc_mesh = pltpu.TensorCoreMesh(axis_name='core')
print(tc_mesh)

num_devices = mesh.size
num_cores = len(tc_mesh.devices)
print(f"There are {num_devices} devices, and {num_cores} cores each.")
```

## 간단한 코어별 커널

`jax.shard_map`으로 장치별 코드를 작성할 수 있는 것처럼, `pl.core_map`으로는 코어별 로컬 코드를 작성할 수 있습니다.

아래 예제 커널에서 각 코어는 자신만의 VMEM과 세마포어를 할당받습니다. 일반 커널과 마찬가지로 `pltpu.async_copy`를 사용해 HBM ref와 VMEM ref 사이의 복사를 시작할 수 있습니다.

**코어 간 통신**

코어끼리 통신하기 전에는 (`pl.semaphore_signal`을 사용해) 배리어를 수행하는 것이 좋습니다. 그래야 자원이 할당되었고 두 코어가 프로그램의 같은 지점에 있음을 보장할 수 있습니다.

코어들이 동기화되면 `pltpu.make_async_remote_copy`를 사용해 코어 사이에 데이터를 보냅니다. 키워드 인자 `device_id`를 사용하면 일반적으로 어떤 장치의 어떤 코어로든 보낼 수 있지만, `{'core': other_core_id}`만 전달하면 장치 내부에서 코어 간 복사를 수행합니다(다른 축 이름의 값은 그대로 유지됩니다).

```{code-cell}
---
executionInfo:
  status: ok
  timestamp: 1764795546946
  user_tz: 480
  elapsed: 53
  user:
    displayName: Ivy Zheng
    userId: '15297372265856137303'
---
# 이 함수는 모든 코어에서 실행됩니다
def swap_cores_kernel(in_hbm, out_hbm,
                      in_vmem, scratch_vmem, out_vmem,
                      sem, send_sem, recv_sem):
  core_index = jax.lax.axis_index('core')
  num_cores = jax.lax.axis_size('core')
  slc_size = in_hbm.shape[-1] // num_cores
  slc = pl.ds(core_index * slc_size, slc_size)

  # 입력에서 코어마다 다른 슬라이스를 복사해 들여옵니다
  pltpu.async_copy(in_hbm.at[:, slc], in_vmem, sem).wait()

  # 모든 코어가 run_scoped에 진입했는지 확인하는 배리어입니다.
  # 코어 간 통신을 하지 않는다면 필요 없습니다.
  dst_core = (core_index + 1) % num_cores
  sem0 = pltpu.get_barrier_semaphore()
  pl.semaphore_signal(sem0, 1, device_id={'core': dst_core})
  pl.semaphore_wait(sem0, 1)

  # 코어 0과 코어 1의 데이터를 서로 교환합니다
  the_copy = pltpu.make_async_remote_copy(
      in_vmem, scratch_vmem, send_sem, recv_sem, device_id={'core': dst_core},
  )
  the_copy.start()
  the_copy.wait()

  # 코어 로컬 계산
  out_vmem[...] = scratch_vmem[...] * 2

  # 출력을 복사해 내보냅니다
  pltpu.async_copy(out_vmem, out_hbm.at[:, slc], sem).wait()
```

로컬 커널이 준비되었다면 다음과 같이 진행합니다:

 * 최상위 JAX 코드는 HBM ref로 시작하고, 필요하면 출력 ref를 할당합니다.

 * TensorCore 메시를 받는 `pl.core_map`을 사용해 코어별 프로그래밍을 시작합니다.

    * 배리어 세마포어를 사용하려면 `collective_id`가 필요합니다.

 * `pl.core_map` 안에서 `pl.run_scoped`를 호출해 코어별 스크래치 공간(VMEM과 세마포어)을 할당하고 로컬 커널을 실행합니다.

```{code-cell}
---
executionInfo:
  status: ok
  timestamp: 1764795548996
  user_tz: 480
  elapsed: 1800
  user:
    displayName: Ivy Zheng
    userId: '15297372265856137303'
---
input_shape = (32, 256)
local_vmem_shape = (32 // num_devices, 256 // num_cores)
in_spec = jax.P('device', None)
sharding = NamedSharding(mesh, in_spec)

@jax.jit
@partial(jax.shard_map, mesh=mesh, in_specs=in_spec, out_specs=in_spec,
         check_vma=False)
def swap_cores(x):
  # 입력과 출력에서 버퍼를 얻습니다
  x_hbm_ref = jax.new_ref(x)
  o_hbm_ref = jax.new_ref(jax.lax.empty(x.shape, x.dtype))

  @pl.core_map(tc_mesh, compiler_params=pltpu.CompilerParams(collective_id=0))
  def _():
    pl.run_scoped(
        partial(swap_cores_kernel, x_hbm_ref, o_hbm_ref),
        *([pltpu.VMEM(local_vmem_shape, x.dtype)] * 3),  # VMEM 할당
        *([pltpu.SemaphoreType.DMA] * 3),                # 세마포어
    )
  return o_hbm_ref[...]


x = jax.random.normal(jax.random.key(0), input_shape, jnp.float32)
x = jax.device_put(x, sharding)
y = swap_cores(x)

np.testing.assert_array_equal(y[:, 128:], x[:, :128] * 2)
np.testing.assert_array_equal(y[:, :128], x[:, 128:] * 2)
```

### 보일러플레이트 줄이기

`pl.kernel` 데코레이터를 사용하면 `core_map`, `run_scoped`, 출력 버퍼 할당 같은 보일러플레이트를 감쌀 수 있습니다.

최상위에 `jax.shard_map`이 있다면 이 코드는 그 안에서 실행되어야 합니다.

```{code-cell}
---
executionInfo:
  status: ok
  timestamp: 1764795549347
  user_tz: 480
  elapsed: 106
  user:
    displayName: Ivy Zheng
    userId: '15297372265856137303'
---
@jax.jit
@partial(jax.shard_map, mesh=mesh, in_specs=in_spec, out_specs=in_spec, check_vma=False)
def swap_cores(x):
  scratch_types = [pltpu.VMEM(local_vmem_shape, x.dtype)] * 3 + [pltpu.SemaphoreType.DMA] * 3
  return pl.kernel(swap_cores_kernel, out_type=x, mesh=tc_mesh,
                   scratch_types=scratch_types,
                   compiler_params=pltpu.CompilerParams(collective_id=0))(x)

y = swap_cores(x)
np.testing.assert_array_equal(y[:, 128:], x[:, :128] * 2)
np.testing.assert_array_equal(y[:, :128], x[:, 128:] * 2)
```

## `core_map`을 사용한 파이프라이닝

위 커널은 단순한 복사와 계산만 수행하며, Pallas의 `grid`와 `BlockSpec`을 통한 자동 파이프라이닝은 하지 않습니다. `core_map` 안에서 파이프라이닝하려면 코어 로컬 커널 안에서 `pltpu.emit_pipeline`을 사용하세요.

**여러 코어에 작업을 자동으로 병렬화하기**

간단한 방법은 블록 축을 `pltpu.PARALLEL`로 표시하는 것입니다. 그러면 Pallas가 이 축을 따라 작업을 자동으로 병렬화합니다. `pl.pallas_call`과 `pltpu.emit_pipeline`은 모두 `core_axis`와 `dimension_semantics` 인자를 통해 이를 지원합니다. `pallas_call` 예제는 [다른 가이드](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html#tpus-in-megacore-configuration)에 있으며, `emit_pipeline`의 경우는 아래에서 보여 줍니다.

`PARALLEL` 표시가 있으면 해당 그리드 차원은 논리적으로 나뉘어 서로 다른 코어에서 실행됩니다. (어떤 그리드 차원이 어느 코어에서 실행되는지에 대한 정확한 의미론은 보장됩니다.)

**스크래치 형태 할당**

아래 예제에서 (`kernel`로 감싸인) 최상위 `pl.run_scoped`는 VMEM 스크래치 버퍼를 전혀 할당하지 않는다는 점에 주목하세요. 대신 `pltpu.emit_pipeline`이 VMEM에 자체 스크래치 버퍼를 할당해 다중 버퍼링에 사용합니다.

```{code-cell}
---
executionInfo:
  status: ok
  timestamp: 1764795550106
  user_tz: 480
  elapsed: 518
  user:
    displayName: Ivy Zheng
    userId: '15297372265856137303'
---
def add_one_body(in_vmem, out_vmem):
  out_vmem[...] = in_vmem[...] + 1

input_shape = (1024, 1024)
in_spec = jax.P('device', None)

def add_one_kernel(x_hbm_ref, o_hbm_ref):
  in_shape = x_hbm_ref.shape
  pltpu.emit_pipeline(
      add_one_body,
      grid=(in_shape[0] // 8, in_shape[1] // 128),
      in_specs=[pl.BlockSpec(
          block_shape=(8, 128), index_map=lambda i, j: (i, j),
      )],
      out_specs=[pl.BlockSpec(
          block_shape=(8, 128), index_map=lambda i, j: (i, j),
      )],
      core_axis_name='core',
      dimension_semantics=(pltpu.PARALLEL, pltpu.ARBITRARY),
  )(x_hbm_ref, o_hbm_ref)


@jax.jit
@partial(jax.shard_map, mesh=mesh, in_specs=in_spec, out_specs=in_spec, check_vma=False)
def add_one(x):
  return pl.kernel(add_one_kernel, out_type=x, mesh=tc_mesh, scratch_types=[])(x)


x = jax.random.normal(jax.random.key(0), input_shape, jnp.float32)
x = jax.device_put(x, NamedSharding(mesh, in_spec))
y = add_one(x)

np.testing.assert_array_equal(y, x + 1)
```

## 스칼라 프리페치

아래 코드는 위 커널을 확장하되, [스칼라 프리페치와 동적 블록 인덱싱](https://docs.jax.dev/en/latest/pallas/tpu/sparse.html)을 사용해 입력에서 특정 부분 슬라이스를 선택합니다.

이를 위해 (`kernel` 안의 `pl.run_scoped` 호출을 통해) SMEM 버퍼를 미리 할당하고, 파이프라인이 시작되기 전에 `sync_copy`로 버퍼를 채웁니다. 동적 인덱스 값은 `index_map` 안에서 클로저로 캡처해 사용합니다.

**여러 코어에 작업을 직접 할당하기**

아래 코드 예제는 `core_map`을 사용하면 위에서 본 자동 API에 의존하지 않고도 작업을 코어 사이에 어떻게 나눌지 정확히 지정할 수 있다는 점도 보여 줍니다.

이렇게 하려면 코어 인덱스를 사용해 코어마다 서로 다른 슬라이스를 처리하도록 `index_map`을 직접 작성하세요.

```{code-cell}
---
executionInfo:
  status: ok
  timestamp: 1764795550778
  user_tz: 480
  elapsed: 378
  user:
    displayName: Ivy Zheng
    userId: '15297372265856137303'
---
input_shape = (1024, 1024)
in_spec = jax.P('device', None)
output_shape = (1024, 512)

def indexed_add_one_kernel(in_refs, out_refs, i_smem_ref):
  (x_hbm_ref, i_hbm_ref), o_hbm_ref = in_refs, out_refs
  in_shape = x_hbm_ref.shape
  pltpu.sync_copy(i_hbm_ref, i_smem_ref)

  core_idx = jax.lax.axis_index('core')
  core_slc_size = in_shape[0] // num_cores
  i_map = lambda i: core_idx * core_slc_size // 8 + i  # 작업을 여러 코어에 나눕니다
  j_map = lambda j: i_smem_ref[0] // 128 + j           # 프리페치한 오프셋을 사용합니다

  pltpu.emit_pipeline(
      add_one_body,
      grid=(core_slc_size // 8, output_shape[1] // 128),
      in_specs=[pl.BlockSpec(
          block_shape=(8, 128), index_map=lambda i, j: (i_map(i), j_map(j)),
      )],
      out_specs=[pl.BlockSpec(
          block_shape=(8, 128), index_map=lambda i, j: (i_map(i), j),
      )]
  )(x_hbm_ref, o_hbm_ref)


@jax.jit
@partial(jax.shard_map, mesh=mesh,
         in_specs=(in_spec, jax.P()), out_specs=in_spec, check_vma=False)
def indexed_add_one(x, index):
  out_type = jax.ShapeDtypeStruct((x.shape[0], x.shape[1] // 2), x.dtype)
  return pl.kernel(indexed_add_one_kernel,
                   out_type=out_type, mesh=tc_mesh,
                   scratch_types=[pltpu.SMEM((1,), jnp.int32)])((x, index))


xs = jax.random.normal(jax.random.key(0), input_shape, jnp.float32)
xs = jax.device_put(xs, NamedSharding(mesh, in_spec))
idx = 256
y = indexed_add_one(xs, jnp.array([idx]))

np.testing.assert_array_equal(y, xs[:, idx:(idx+512)] + 1)
```

## SparseCore에 매핑하기

TPU v5p에는 희소 메모리 접근과 연산에 특화된 [SparseCore](https://openxla.org/xla/sparsecore)가 4개 있습니다. 이 가이드에서는 SparseCore의 모든 기능을 깊이 다루지 않고, TensorCore 코드를 최소한만 바꾸어 같은 의미론으로 SparseCore에서 프로그램을 실행하는 방법을 보여 줍니다.

먼저 칩의 기본적인 SparseCore 사양을 확인하고, 벡터 연산을 위한 `VectorSubcoreMesh`를 만듭니다. TPU v5p에서는 SparseCore마다 서브코어가 16개 있으며(다른 칩에서는 개수가 다를 수 있습니다), `core_map`은 각 서브코어에서 코드를 SPMD 방식으로 실행합니다.

```{code-cell}
---
executionInfo:
  status: ok
  timestamp: 1764795551102
  user_tz: 480
  elapsed: 55
  user:
    displayName: Ivy Zheng
    userId: '15297372265856137303'
outputId: aa4a45da-dd9a-4f57-de1a-bc9b5872b2df
---
sc_info = pltpu.get_tpu_info().sparse_core
assert sc_info is not None
print(sc_info)

sc_mesh = plsc.VectorSubcoreMesh(
    core_axis_name="core", subcore_axis_name="subcore",
    num_cores=sc_info.num_cores
)
sc_num_cores = sc_info.num_cores
sc_num_subcores = sc_info.num_subcores
```

아래 코드는 앞에서 작성한 `add_one_kernel`과 매우 비슷하지만 몇 가지 차이가 있습니다:

1. 작업을 모든 서브코어에 나누어야 하므로, 각 서브코어가 담당할 슬라이스를 계산하는 코드가 몇 줄 필요합니다.

1. SparseCore의 레지스터 계산은 더 작은 슬라이스(int32의 경우 최대 `4x16`)만 허용하므로, 계산 단계에서 슬라이스를 순회하는 중첩 반복문이 필요합니다.

```{code-cell}
---
executionInfo:
  status: ok
  timestamp: 1764795552411
  user_tz: 480
  elapsed: 1117
  user:
    displayName: Ivy Zheng
    userId: '15297372265856137303'
---
input_shape = (4096, 128)
SC_REG_OP_SHAPE = (4, 16)

def sc_add_one_body(in_vmem, out_vmem):
  @pl.loop(0, in_vmem.shape[0], step=SC_REG_OP_SHAPE[0])
  def _reg_loop_0(c0):
    @pl.loop(0, in_vmem.shape[1], step=SC_REG_OP_SHAPE[1])
    def _reg_loop_1(c1):
      slc = (pl.ds(c0, SC_REG_OP_SHAPE[0]), pl.ds(c1, SC_REG_OP_SHAPE[1]))
      out_vmem[slc] = in_vmem[slc] + 1


def sc_add_one_kernel(x_hbm_ref, o_hbm_ref):
  in_shape = x_hbm_ref.shape
  core_idx = jax.lax.axis_index('core')
  subcore_idx = jax.lax.axis_index("subcore")
  cm_idx = core_idx * sc_num_subcores + subcore_idx  # core_map에서의 인덱스
  slc_size = in_shape[0] // (sc_num_subcores * sc_num_cores)
  index_map = lambda i, j: (
      pl.ds(pl.multiple_of(cm_idx * slc_size + i * 8, 8), 8), j)

  pltpu.emit_pipeline(
      sc_add_one_body,
      grid=(slc_size // 8, in_shape[1] // 128),
      in_specs=[pl.BlockSpec(
          block_shape=(pl.BoundedSlice(8), 128), index_map=index_map,
      )],
      out_specs=[pl.BlockSpec(
          block_shape=(pl.BoundedSlice(8), 128), index_map=index_map,
      )]
  )(x_hbm_ref, o_hbm_ref)


@jax.jit
@partial(jax.shard_map, mesh=mesh, in_specs=in_spec, out_specs=in_spec, check_vma=False)
def sc_add_one(x):
  return pl.kernel(sc_add_one_kernel, out_type=x, mesh=sc_mesh, scratch_types=[])(x)


x = jax.random.randint(jax.random.key(0), input_shape, 0, 64, jnp.int32)
x = jax.device_put(x, NamedSharding(mesh, in_spec))
y = sc_add_one(x)

np.testing.assert_array_equal(y, x + 1)
```
