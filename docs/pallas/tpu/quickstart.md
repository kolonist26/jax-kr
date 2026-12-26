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

(pallas-tpu-quickstart)=
# 빠른 시작: TPU

이 빠른 시작 문서에서는 TPU용 Pallas 커널 작성의 기초인 메모리 공간(memory space), `pl.kernel`, 파이프라이닝(pipelining)을 다룹니다.

```python
import jax
import jax.numpy as jnp
from jax import pallas as pl
from jax.pallas import tpu as pltpu
```

## TPU 메모리 공간

Pallas 커널은 JAX의 가변 배열 참조인 **Ref**를 통해 메모리에 접근합니다. TPU에서 각 Ref는 특정 **메모리 공간**에 위치합니다:

- **HBM**: 크지만 느립니다. 커널의 입력과 출력이 여기에 있습니다.
- **VMEM**: 작지만 빠릅니다. 계산이 여기에서 이루어집니다.

HBM Ref에서 직접 계산할 수는 없습니다. 먼저 데이터를 VMEM으로 복사하고, 결과를 다시 복사해 돌려놓아야 합니다.

## 첫 번째 커널

다음은 출력 배열을 상수로 채우는 커널입니다. 임시 VMEM 버퍼를 할당해 상수를 쓴 다음, 이를 출력 HBM Ref로 복사합니다.

```python
@pl.kernel(
    out_type=jax.ShapeDtypeStruct((128,), jnp.float32),
    mesh=pltpu.TensorCoreMesh(axis_name='core'),
    scratch_types=dict(o_vmem=pltpu.VMEM((128,), jnp.float32)),
)
def fill_42(o_ref, o_vmem):
  # VMEM에서 계산합니다
  o_vmem[...] = jnp.full_like(o_vmem, 42.0)

  # VMEM → HBM (전송이 끝날 때까지 블로킹됩니다)
  pltpu.sync_copy(o_vmem, o_ref)

result = fill_42()  # [42.0, 42.0, ...]
```

`pl.kernel`은 커널 함수를 감싸서 일반 JAX 배열로 호출할 수 있게 해 줍니다. 필요한 Ref를 할당하고 장치에서 커널을 실행하는 일을 맡습니다:

- `out_type`은 결과를 담을 출력 Ref를 HBM에 할당합니다.
- `scratch_types`는 커널에 추가 인자로 전달되는 VMEM 버퍼(`o_vmem` 등)를 할당합니다.

```{note}
칩에 TensorCore가 여러 개 있으면(예: TPU v5p는 2개) 커널은 모든 TensorCore에서 실행됩니다. 위 코드대로라면 두 코어가 완전히 같은 계산을 중복해서 수행합니다. 실제 커널에서는 직접 또는 파이프라이닝을 사용해 작업을 여러 코어에 분배합니다.
```

### 여러 TensorCore에 작업 분배하기

더 큰 배열을 처리하려면 작업을 여러 TensorCore에 직접 분배할 수 있습니다. 각 코어는 커널을 따로따로 호출해 실행합니다.

```python
def iota() -> jax.Array:
  tpu_info = pltpu.get_tpu_info()

  @pl.kernel(
      out_type=jax.ShapeDtypeStruct((128 * tpu_info.num_cores,), jnp.float32),
      mesh=pltpu.TensorCoreMesh(axis_name='core'),
      scratch_types=dict(o_vmem=pltpu.VMEM((128,), jnp.float32)),
  )
  def kernel(o_ref, o_vmem):
    i = jax.lax.axis_index('core')

    # 담당 청크를 VMEM에서 계산합니다
    o_vmem[...] = jnp.arange(128, dtype=jnp.float32) + i * 128

    # HBM에서 담당하는 슬라이스로 다시 복사합니다
    pltpu.sync_copy(o_vmem, o_ref.at[pl.ds(i * 128, 128)])

  return kernel()

result = iota()  # [0.0, 1.0, 2.0, ...]
```

`jax.lax.axis_index('core')`는 현재 어느 TensorCore에서 실행 중인지 알려 줍니다. 이를 사용해 출력에서 담당할 슬라이스를 정하세요.

## 빠르게 만들기: 파이프라이닝

위 예제들은 동작하지만 비효율적입니다. 데이터를 복사해 들여오고, 계산하고, 다시 복사해 내보내는데, `sync_copy`를 호출할 때마다 전송이 끝날 때까지 블로킹됩니다. 메모리가 이동하는 동안에는 TensorCore가 놀고, 반대로 계산하는 동안에는 메모리 전송이 멈춰 있습니다.

**파이프라이닝**은 작업을 블록으로 나누고 메모리 전송과 계산을 겹쳐서 수행해 이 문제를 해결합니다. TensorCore가 블록 N을 처리하는 동안 DMA 엔진은 이미 블록 N+1을 가져오고 있습니다.

이중 버퍼링에 필요한 복잡한 처리는 `pltpu.emit_pipeline`이 대신해 줍니다. 다음을 인자로 받습니다:

- **그리드(grid)**: 처리할 파이프라인 블록 수입니다.
- **`BlockSpec`들**: 배열을 블록으로 어떻게 슬라이스할지 지정합니다.
- **본문(body)** 함수: 각 블록에서 실행할 계산입니다.

다음은 파이프라이닝을 사용한 원소별 덧셈 커널입니다:

```python
def add_matrices_pipelined(x: jax.Array, y: jax.Array) -> jax.Array:
  @pl.kernel(
      out_type=jax.ShapeDtypeStruct.like(x),
      mesh=pltpu.TensorCoreMesh(axis_name='core'),
  )
  def kernel(x_hbm, y_hbm, o_hbm):
    def add_body(x_vmem, y_vmem, o_vmem):
      o_vmem[...] = x_vmem[...] + y_vmem[...]

    pltpu.emit_pipeline(
        add_body,
        grid=(x_hbm.shape[0] // 128, x_hbm.shape[1] // 128),
        in_specs=[
            pl.BlockSpec((128, 128), lambda i, j: (i, j)),
            pl.BlockSpec((128, 128), lambda i, j: (i, j)),
        ],
        out_specs=pl.BlockSpec((128, 128), lambda i, j: (i, j)),
        core_axis_name='core',
        dimension_semantics=(pltpu.PARALLEL, pltpu.ARBITRARY),
    )(x_hbm, y_hbm, o_hbm)
  return kernel(x, y)

x = 2 * jnp.ones((256, 256))
y = 3 * jnp.ones((256, 256))
add_matrices_pipelined(x, y)
# Array([[5., 5., 5., ..., 5., 5., 5.],
#        [5., 5., 5., ..., 5., 5., 5.],
#        [5., 5., 5., ..., 5., 5., 5.],
#        ...,
#        [5., 5., 5., ..., 5., 5., 5.],
#        [5., 5., 5., ..., 5., 5., 5.],
#        [5., 5., 5., ..., 5., 5., 5.]], dtype=float32)
```

본문에는 계산만 있다는 점에 주목하세요. `sync_copy`도, 스크래치 버퍼 할당도 없습니다. 메모리 이동과 버퍼 관리는 `emit_pipeline`이 처리합니다.

`core_axis_name='core'`와 `dimension_semantics`도 전달했습니다. 이 둘은 그리드를 하드웨어에 어떻게 대응시킬지 파이프라인에 알려 줍니다:
- `pltpu.PARALLEL`은 그리드의 첫 번째 차원을 여러 TensorCore에 분산한다는 뜻으로, 작업이 자동으로 나뉩니다.
- `pltpu.ARBITRARY`는 이 차원 방향으로 데이터가 서로 독립이라고 Pallas가 가정할 수 없음을 나타냅니다. 따라서 여러 코어에 걸쳐 병렬화할 수 없으며, 대신 하나의 코어에서 순차적으로 실행됩니다.

## 다음 단계

- [TPU 튜토리얼](tutorial/index): TPU 하드웨어부터 SparseCore까지 여러 장에 걸쳐 단계별로 살펴봅니다.
- [TPU 세부 사항](details): TPU 메모리 공간과 지원되는 연산을 빠짐없이 설명합니다.
- [TPU 파이프라이닝](pipelining.md): 파이프라이닝, 리덕션(reduction), 누적을 더 깊이 있게 다룹니다.
- [행렬 곱셈](matmul.md): 지금까지의 내용을 모두 모아 완전한 커널을 만듭니다.
