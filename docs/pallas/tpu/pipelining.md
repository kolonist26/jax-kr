---
jupytext:
  formats: ipynb,md:myst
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

+++ {"id": "7704d3bb"}

(pallas_tpu_pipelining)=

+++ {"id": "teoJ_fUwlu0l"}

# TPU 파이프라이닝

<!--* freshness: { reviewed: '2026-11-11' } *-->

+++ {"id": "gAJDZh1gBh-h"}

이 가이드는 TPU에 특화된 파이프라이닝 관련 사항을 정리한 레퍼런스입니다.
TPU의 메모리 계층 구조와 연산 유닛, 그리고 `pl.kernel` 안에서 사용하는 `pltpu.emit_pipeline` API의 TPU 전용 기능을 살펴봅니다. 파이프라이닝에 대한 더 일반적인 개요는 {ref}`pallas_software_pipelining`을 참고하세요.

```{code-cell} ipython3
---
executionInfo:
  elapsed: 54
  status: ok
  timestamp: 1744908474512
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: ejAVO6ikUUuF
---
#@title Imports

import jax
from jax import pallas as pl
from jax.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
```

+++ {"id": "0e212a5e"}

(tpu_and_its_memory_spaces)=

## TPU와 메모리 공간

+++ {"id": "NnWW9GV4kW6P"}

TPU와 그 TensorCore는 메모리 공간(배열이 위치하는 곳), 레지스터(스칼라 값과 배열 값을 임시로 저장하는 곳), 연산 유닛(레지스터의 값으로 계산을 수행하는 곳)으로 이루어져 있습니다.
다음은 TPU TensorCore와 메모리 계층 구조를 나타낸 그림입니다:

![TPU TensorCore 아키텍처](../../_static/pallas/tpu_architecture.svg)

이 그림의 구성 요소를 더 자세히 살펴보겠습니다:

* **메모리 공간**: TPU에는 흔히 "장치 메모리"라고 생각하는 고대역폭 메모리(HBM)가 있습니다. 또한 벡터와 배열 값을 저장하기 위한 캐시인 벡터 메모리(VMEM)와, 스칼라 값을 저장하도록 설계된 캐시인 스칼라 메모리(SMEM)가 있습니다.
* **레지스터**: TensorCore에는 두 가지 주요 유형의 레지스터가 있습니다. 벡터 레지스터(VREG)는 배열 값을, 스칼라 레지스터(SREG)는 스칼라 값을 저장합니다. 값은 각각에 해당하는 캐시(VREG는 VMEM, SREG는 SMEM)에서 레지스터로 로드할 수 있습니다.
* **연산 유닛**: TensorCore에는 수치 계산을 수행하는 스칼라 유닛, 벡터 유닛(VPU), 행렬 유닛(MXU)이 있습니다. 각 연산 유닛은 비동기적으로 동작할 수 있지만 이는 TPU 컴파일러가 관리하므로, 프로그래머의 관점에서 TPU 프로그램은 단일 스레드입니다. 연산 유닛은 SREG와 VREG에 있는 값을 가지고 계산하며, 출력 값도 이 레지스터에 씁니다.

+++ {"id": "8Tl3wt5Wk3Ek"}

## TPU 전용 파이프라이닝 기능

Pallas TPU는 다음과 같은 플랫폼 전용 기능을 지원합니다.

+++ {"id": "1jg5WmExk47l"}

### TPU 메모리 공간

Pallas는 TPU 메모리 계층의 모든 수준을 사용자에게 노출합니다. 다음 표는 Pallas TPU 메모리 공간을 표준 메모리 유형(DRAM/SRAM)에 대응시킨 것입니다:

| Pallas 열거형 | TPU 메모리 공간 | 유형 (DRAM/SRAM) |
| --- | --- | --- |
| `pltpu.HBM` | HBM | DRAM |
| `pl.ANY` | 정의되지 않음 (컴파일러가 선택) | — |
| `pltpu.VMEM` | VMEM | SRAM |
| `pltpu.SMEM` | SMEM | SRAM |
| `pltpu.SEMAPHORE` | 세마포어 | SRAM |

- `pltpu.VMEM`은 벡터 SRAM을 나타냅니다.
- `pltpu.SMEM`은 스칼라 SRAM을 나타냅니다. SMEM에는 스칼라 로드와 스토어만 수행할 수 있습니다.
- `pltpu.HBM`은 오프칩 DRAM을 나타냅니다. `pl.kernel`에 전달된 입력과 출력은 기본적으로 HBM `Ref`로 들어오며, 배열 인덱싱 문법(예: `x[...]`)으로 직접 역참조할 수 없습니다. 대신 `pltpu.emit_pipeline`을 통해 자동으로, 또는 `pltpu.sync_copy` / `pltpu.async_copy`를 통해 수동으로 값을 VMEM이나 SMEM 버퍼에 복사합니다.
- `pl.ANY`는 메모리 공간을 정하지 않고 두어 버퍼를 어디에 배치할지 XLA가 선택하게 합니다.
- `pltpu.SEMAPHORE`는 배리어를 구성하거나 비동기 연산을 추적하는 데 쓰는 세마포어를 할당할 때 사용합니다. 비동기 커널의 경우 `jax.new_ref(..., memory_space=pltpu.SEMAPHORE)`로 최상위 세마포어 `Ref`를 할당할 수도 있습니다. 자세한 내용은 {ref}`pallas_async`를 참고하세요.

메모리 공간은 `pl.kernel`의 `scratch_types` 인자를 통해 커널에 스크래치 인자를 할당하는 데도 사용할 수 있습니다. 스크래치 버퍼는 커널이 실행되는 동안 코어마다 할당되며, HBM에서 가져온 데이터를 준비해 두거나 파이프라인 스텝에 걸친 부분 누적값과 리덕션 값 같은 중간 결과를 저장하는 데 유용합니다. 스크래치 버퍼에는 `pl.ANY`나 `pltpu.HBM`을 사용할 수 없으며, 온칩 메모리 공간(`VMEM`, `SMEM`, `SEMAPHORE`, SparseCore의 `VMEM_SHARED` 등)은 무엇이든 사용할 수 있습니다.

다음은 `pl.kernel`에서 메모리 공간 사이의 데이터 이동을 직접 관리하는 예입니다. 이 프로그램은 HBM 입력 `x_hbm_ref`의 슬라이스를 VMEM 스크래치 버퍼로 복사해 산술 연산을 수행한 다음, 결과를 출력 HBM `Ref`로 복사합니다:

```{code-cell} ipython3
---
executionInfo:
  elapsed: 65
  status: ok
  timestamp: 1744908591430
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: zcqz1CA_o50a
---
def hbm_vmem_kernel(x_hbm_ref, out_hbm_ref, in_vmem_ref, out_vmem_ref):
  pltpu.sync_copy(x_hbm_ref.at[0:1], in_vmem_ref)
  out_vmem_ref[...] = in_vmem_ref[...] + 1
  pltpu.sync_copy(out_vmem_ref, out_hbm_ref)

x = jax.random.uniform(jax.random.key(0), (8, 128), jnp.float32)
mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
out = pl.kernel(
    hbm_vmem_kernel,
    out_type=jax.ShapeDtypeStruct((1, 128), jnp.float32),
    mesh=mesh,
    scratch_types=[
        pltpu.VMEM((1, 128), jnp.float32),
        pltpu.VMEM((1, 128), jnp.float32),
    ],
)(x)

np.testing.assert_allclose(out, x[0:1] + 1)
```

(pallas_tpu_copy_semaphores)=
### 복사 세마포어

`pltpu.async_copy`는 복사를 시작하고 나중에 완료를 기다릴 수 있는 디스크립터를 반환합니다. 이때 사용하는 DMA 세마포어는 두 가지 규칙을 따릅니다:

- **세마포어를 전달했다면 반드시 완료를 기다려야 합니다**.
- **`sem=None`을 전달하면 복사가 일괄 추적됩니다(하드웨어가 지원하는 경우)**. 이 경우 복사의 완료를 기다리면 [SparseCore 스트림](https://docs.jax.dev/en/latest/pallas/tpu/sparsecore.html#dma-semaphores-on-sparsecore)에서와 마찬가지로 해당 복사만 기다리는 것이 아니라 일괄 대기(bulk wait)를 수행합니다.

### 다중 버퍼링

다중 버퍼링은 `pl.BlockSpec`의 `pipeline_mode` 옵션을 통해 파이프라인의 인자별로 지정할 수 있습니다. 이를 위해 해당 인자에 할당할 버퍼 수를 지정한 `pl.Buffered` 객체를 `pl.BlockSpec`에 전달하세요:

```python
pl.BlockSpec(
  pipeline_mode=pl.Buffered(buffer_count=buffer_count)
)
```

기본 버퍼 수는 입력과 출력 모두 2입니다.

+++

(pallas_tpu_emit_pipeline)=

### `pltpu.emit_pipeline`

`pltpu.emit_pipeline`은 TPU의 표준 파이프라이닝 API입니다. `pl.kernel` 본문 안에서 호출하면 다중 버퍼링된 스크래치 버퍼를 할당하고(보통 VMEM에, `pl.BlockSpec`으로 지정한 경우 SMEM에), HBM과 이 버퍼 사이의 비동기 DMA를 스케줄링하며, 그리드 스텝마다 준비된 `Ref`를 넘겨 `body`를 호출합니다. 다음 기능도 지원합니다:
- 중첩 파이프라인 구성(예: ICI를 통해 칩 간에 통신하는 바깥쪽 루프와, 로컬 HBM–VMEM 파이프라이닝을 수행하는 안쪽 `pltpu.emit_pipeline`).
- 룩어헤드 프리페치, 동적 블록 형태, 자동 멀티코어 그리드 분할 같은 TPU 전용 스케줄링 기능(아래에서 다룹니다).

이 함수는 스텝마다 실행할 `body` 함수, `grid`, `in_specs` / `out_specs`를 받아, HBM 입력 및 출력 `Ref`를 받는 호출 가능한 파이프라인을 반환합니다. 최신의 전체 시그니처와 옵션은 {func}`pltpu.emit_pipeline <jax.pallas.tpu.emit_pipeline>` API 레퍼런스를 참고하세요. `core_axis_name`(또는 `core_axis`)과 `dimension_semantics` 인자는 `mesh`의 여러 코어에 병렬 그리드 차원을 분할합니다(아래 {ref}`pallas_tpu_megacore` 참고).

+++

### 룩어헤드 프리페치

룩어헤드 프리페치(lookahead prefetch)는 다음 입력 블록을 사용하기 바로 직전 반복이 아니라, 버퍼 슬롯이 비는 즉시 미리 가져오려고 시도하는 파이프라이닝 기능입니다. 예를 들어 커널의 그리드가 `(8,)`이고 각 반복에서 가져올 블록 인덱스가 `0, 0, 0, 0, 1, 1, 1, 1`이라면, 룩어헤드 프리페치는 반복 0에서 블록 `0`과 `1`을 모두 가져오기 시작합니다. 반면 표준 파이프라인 스케줄은 반복 0에서 블록 `0`을 가져오지만, 블록 `1`은 반복 3이 되어서야 가져오기 시작합니다. 룩어헤드를 수행하면 제어 흐름 오버헤드가 약간 있으므로 기본적으로는 비활성화되어 있습니다.

룩어헤드는 주로 블록마다 계산량이 다를 때 유용합니다. 예를 들어 일부 블록에서 작업을 건너뛰거나 작업량이 줄어드는 경우가 그렇습니다. 이런 경우에는 블록이 필요한 스텝의 바로 앞 반복에 메모리 전송과 완전히 겹칠 만큼 충분한 계산이 없을 수 있습니다. 따라서 파이프라인의 더 이른 시점부터 블록을 가져오기 시작하는 편이 좋습니다.

룩어헤드 프리페치는 다중 버퍼링과 함께 사용할 수 있으며, 마찬가지로 `pl.Buffered`를 `pipeline_mode` 인자에 전달해 활성화합니다:
```python
pl.BlockSpec(
  pipeline_mode=pl.Buffered(buffer_count=buffer_count, use_lookahead=True)
)
```

+++

### 동적 블록 형태

`pltpu.emit_pipeline`은 동적이지만 크기에 상한이 있는 형태의 블록에 대한 파이프라이닝을 지원합니다. 이런 블록 형태를 지정하려면 블록에서 크기가 동적인 차원을 정적 정수 크기 대신 `pl.BoundedSlice(max_size)`로 표시해야 합니다. 여기서 `max_size`는 블록의 최대 크기입니다. 또한 `index_map`이 반환하는 해당 인덱스는 `pl.ds(start, size)`로 만든 동적 슬라이스여야 합니다. `start`와 `size`는 모두 (블록 인덱스가 아닌) *원소* 인덱스이며 동적일 수 있습니다. 단, 가장 안쪽 두 차원에서는 `start`가 TPU 타일 경계에 맞춰 정렬되어야 합니다. 즉 끝에서 두 번째 차원에서는 8의 배수, 마지막 차원에서는 128의 배수여야 하며, 그보다 앞쪽의 상위 차원에는 정렬 요구 사항이 없습니다.

다음은 첫 번째 차원이 동적인 블록 스펙의 예입니다:

```python
pl.BlockSpec(
   block_shape=(pl.BoundedSlice(32), 256),
   index_map=lambda *grid_idxs: (pl.ds(start, size), 0),
)
```

```{code-cell} ipython3
# 다음 커널은 `slices`로 전달된 동적 크기의 청크 단위로
# `x`를 출력에 복사합니다.

def dynamic_block_example_kernel(x_hbm, slices_hbm, o_hbm, slices_smem):
  pltpu.sync_copy(slices_hbm, slices_smem)  # slices를 SMEM에 복사합니다.

  def pipeline_body(step, x_vmem, o_vmem):
    del step
    o_vmem[...] = x_vmem[...]

  def index_map(i):
    start = slices_smem[i, 0]
    size = slices_smem[i, 1] - slices_smem[i, 0]
    return (pl.ds(start, size), 0)

  block_spec = pl.BlockSpec(
      block_shape=(pl.BoundedSlice(32), 128),
      index_map=index_map,
  )
  pltpu.emit_pipeline(
      pipeline_body,
      grid=(slices_hbm.shape[0],),
      in_specs=[block_spec],
      out_specs=block_spec,
      _explicit_indices=True,
  )(x_hbm, o_hbm)

x = jax.random.uniform(jax.random.key(0), (64, 128), jnp.float32)
# 끝에서 두 번째 차원의 시작 오프셋은 8의 배수여야 합니다.
slices = jnp.array([[0, 16], [16, 24], [24, 40], [40, 64]], dtype=jnp.int32)

mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
out = pl.kernel(
    dynamic_block_example_kernel,
    out_type=jax.ShapeDtypeStruct((64, 128), jnp.float32),
    mesh=mesh,
    scratch_types=[pltpu.SMEM(slices.shape, jnp.int32)],
)(x, slices)

np.testing.assert_allclose(x, out)
```

+++ {"id": "KvPFez9N8cKJ"}

(pallas_tpu_megacore)=

### Megacore 구성의 TPU

+++ {"id": "0f4HAVzQ8n71"}

일부 TPU 칩(TPU v4, TPU v5p, 논리적 듀얼 코어 칩 등)에는 JAX 사용자에게 하나의 장치로 보이는 TensorCore가 2개 있습니다(역사적으로 "Megacore"라고 불렸습니다. TPU 7x에서는 두 TensorCore가 별개의 JAX 장치로 노출됩니다).
한 칩에 있는 두 TensorCore는 각자 별도의 VMEM, SMEM, 레지스터, 연산 유닛을 갖추고 HBM은 공유합니다:

![TPU 칩 아키텍처](../../_static/pallas/tpu_chip.svg)

개념적으로 듀얼 TensorCore TPU 장치는 스레드가 두 개인 프로세서처럼 동작합니다.
장치의 모든 TensorCore를 동시에 활용하려면 커널을 어떻게 수정해야 할까요?

`pltpu.TensorCoreMesh(axis_name='core')`를 만들어 `pl.kernel(..., mesh=mesh)`에 전달하고, `pltpu.emit_pipeline`에는 `dimension_semantics`와 함께 `core_axis_name='core'`를 전달해 병렬 그리드 차원을 여러 TensorCore에 분할하세요:

```{code-cell} ipython3
---
executionInfo:
  elapsed: 106
  status: ok
  timestamp: 1744910274556
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: nQNa8RaQ-TR1
outputId: 29c0b574-3528-49a5-8a88-b6987efc69ce
---
def add_matrices_body(step, x_vmem_ref, y_vmem_ref, z_vmem_ref):
  del step
  # x와 y를 VMEM에서 VREG로 로드합니다
  x_vregs = x_vmem_ref[:, :]
  y_vregs = y_vmem_ref[:, :]
  # 벡터화된 덧셈을 실행합니다
  z_vregs = x_vregs + y_vregs
  # VREG에 있는 출력 값을 다시 VMEM에 저장합니다
  z_vmem_ref[:, :] = z_vregs

def add_matrices_pipelined_megacore(x: jax.Array, y: jax.Array) -> jax.Array:
  mesh = pltpu.TensorCoreMesh(axis_name='core')
  block_spec = pl.BlockSpec((256, 512), lambda i: (i, 0))

  @pl.kernel(out_type=jax.ShapeDtypeStruct.like(x), mesh=mesh)
  def kernel(x_hbm_ref, y_hbm_ref, z_hbm_ref):
    pltpu.emit_pipeline(
        add_matrices_body,
        grid=(x.shape[0] // 256,),
        in_specs=[block_spec, block_spec],
        out_specs=block_spec,
        core_axis_name='core',
        dimension_semantics=('parallel',),
        _explicit_indices=True,
    )(x_hbm_ref, y_hbm_ref, z_hbm_ref)

  return kernel(x, y)

x, y = jnp.ones((512, 512)), jnp.ones((512, 512))
add_matrices_pipelined_megacore(x, y)
```

+++ {"id": "xG51AiUC-8cl"}

`dimension_semantics`는 `grid`와 길이가 같은 튜플이어야 하며, 각 항목은 `"parallel"`(`pltpu.PARALLEL`) 또는 `"arbitrary"`(`pltpu.ARBITRARY`)입니다. `"parallel"`은 해당 그리드 차원의 반복들을 여러 코어에서 독립적으로 실행해도 정확성에 영향이 없음을 Pallas에 알려 줍니다. `"arbitrary"`는 그 차원(예: 행렬 곱의 축약 축)에 대해 어떤 독립성도 가정할 수 없으므로 여러 코어에 분할할 수 없음을 나타냅니다.

`pl.kernel`에 `mesh=pltpu.TensorCoreMesh(axis_name='core')`를 전달하고, `pltpu.emit_pipeline`에 `core_axis_name='core'`와 `dimension_semantics`를 함께 전달하면, Pallas는 멀티코어 칩(`v4`, `v5p` 등)에서 병렬 그리드 작업을 사용 가능한 TensorCore에 자동으로 나누면서도, 단일 TensorCore 장치(`v5e`, `v6e` 등)에서도 코드를 전혀 바꾸지 않고 안전하게 실행됩니다:

```python
mesh = pltpu.TensorCoreMesh(axis_name='core')

@pl.kernel(out_type=..., mesh=mesh)
def kernel_body(x_hbm_ref, o_hbm_ref):
  def inner_pipeline_body(step, x_vmem_ref, o_vmem_ref):
    ...

  pltpu.emit_pipeline(
      inner_pipeline_body,
      grid=(4, 4),
      in_specs=[...],
      out_specs=...,
      core_axis_name='core',
      dimension_semantics=('parallel', 'arbitrary'),
      _explicit_indices=True,
  )(x_hbm_ref, o_hbm_ref)
```
