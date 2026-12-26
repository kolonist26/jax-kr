---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.8
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

+++ {"id": "2OvNiCF3de5A"}

# Fuser API: 커널 주변 연산 융합하기

이 가이드에서는 Pallas Fuser API를 살펴봅니다. 이 API를 사용하면 커널 변형을 직접 추가로 작성하지 않고도 임의의 JAX 연산을 기존 Pallas 커널에 융합할 수 있습니다.


+++ {"id": "part1_idea"}

## 커널 퓨전의 개념

기본적으로 Pallas 커널은 HBM ref를 입력으로 받고 HBM ref로 출력합니다. 따라서 커널 바로 앞뒤에 있는 연산은 (원소별 연산처럼) 아주 단순하더라도 HBM을 추가로 왕복해야 할 수 있습니다.

`pallas.fuser` API는 주변의 JAX 연산을 파이프라인 본문 안으로 접어 넣어 VMEM에서 직접 수행함으로써 이를 피합니다. 덕분에 복잡한 핵심 부분만 Pallas 커널로 직접 작성하고, 더 단순한 계산(활성화 함수, 슬라이싱 등)은 빠르게 바꿔 가며 실험할 수 있습니다.

이 API를 사용하는 예는 다음과 같습니다:

```python
@fuser.fuse
def fused_kernel(x):
  x_inner = input_jax_ops(x)
  y_inner = a_pallas_kernel(x_inner)  # 원래의 Pallas 커널
  y = output_jax_ops(y_inner)
  return y
```

실제 계산에서는 입력과 출력에 적용한 연산이 모두 파이프라인의 계산 본문 안, 즉 VMEM 수준에서 수행됩니다. 다시 말해 핵심 Pallas 커널이 확장되어 `fuse`로 감싼 추가 연산을 모두 포함하게 됩니다.

```text
         HBM inputs (`x`)
              |
              |  Pipelined DMA copy-in
              v
        Input fusion ops +
The main Pallas kernel pipeline body +
        Output fusion ops
              |
              |  Pipelined DMA copy-out
              v
          HBM outputs (`y`)
```

+++ {"id": "part1_split"}

### 그런데... 어떻게?

JAX는 융합된 커널 표현식 전체를 세 부분으로 봅니다:
  1) 핵심 Pallas 커널 호출,
  2) 입력 퓨전: 커널 호출 앞에서 일어나는 계산.
  3) 출력 퓨전: 커널 호출 뒤에서 일어나는 계산.

(2)와 (3)을 실제로 실행하는 책임은 (1)에 있습니다. 따라서 커널의 파이프라인 본문에는 몇 가지 추가 정보가 필요합니다:

* 입력/출력 퓨전의 실제 계산 연산.

* 퓨전에 쓰이는 추가 배열.
  * 여기에는 일반 JAX 배열, 클로저로 캡처된 스칼라, 그 밖의 메타데이터가 포함됩니다.

* 융합된 커널에 쓰이는 모든 배열에 대해 예상되는 `BlockSpec`.
  * 여기에는 블록 크기와 블록에 접근하기 위한 인덱스 맵이 포함됩니다.

핵심 Pallas 커널은 몇 가지 추가 API를 호출해 이 정보를 프로그램으로 도출하고 퓨전을 실행해야 합니다. 다음 절에서 이를 단계별로 살펴봅니다.

```{code-cell}
:id: cell_imports

import functools
from typing import Any

import jax
from jax import pallas as pl
from jax.pallas import fuser
from jax.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
```

+++ {"id": "part2_val_text"}

## 커널 쪽 API

퓨전을 실행하는 일은 커널의 몫입니다. 이 과정을 처음부터 끝까지 보여 주기 위해 `f(x) = 2 * x`를 계산하는 간단한 파이프라인 커널을 사용하겠습니다.

### 파이프라인 안의 본문

아래의 `double_body` 함수는 커널 파이프라인 안의 본문 함수입니다. 입력 퓨전과 출력 퓨전이 실제로 일어나는 곳이 바로 여기입니다. 따라서 몇 가지 추가 인자가 필요합니다:

* `x_fusion_refs`, `y_fusion_refs`: 입력 퓨전과 출력 퓨전에 사용하는 추가 ref입니다.

* `x_fn`, `y_fn`: 실제 퓨전 계산으로, 함수 콜백 형태입니다.

정확한 실행 API는 아래 코드를 참고하세요.

퓨전 함수는 ref가 아니라 **값**을 받고 반환한다는 점에 유의하세요. Pallas 커널 함수와 달리 JAX 계산 그래프는 값을 기반으로 하기 때문입니다. 이 두 유형 사이를 변환하려면 보일러플레이트가 조금 더 필요합니다.

```{code-cell}
:id: part2_val_code

def double_body(
    x_fusion_refs,
    y_fusion_refs,
    y_out_ref,
    *,
    x_fn: Any,
    y_fn: Any,
):
  pids = (pl.program_id(0), pl.program_id(1))

  # 입력 퓨전을 실행해 실제 x를 구합니다.
  x_fusion_vals = jax.tree.map(lambda r: r.get(), x_fusion_refs)
  x = x_fn(pids, (), x_fusion_vals)   # () = 스칼라 프리페치 없음

  # 주 계산 본문.
  y = 2 * x

  # 출력 퓨전을 실행합니다.
  y_fusion_vals = jax.tree.map(lambda r: r.get(), y_fusion_refs)
  y = y_fn(pids, (), y_fusion_vals, y)

  # 최종 출력을 파이프라인 본문의 출력 ref에 씁니다.
  jax.tree.map(lambda r, v: r.set(v), y_out_ref, y)
```

+++ {"id": "part2_top_text"}

### `fusible` 커널 본문

먼저 커널을 평소처럼 작성하면서 파이프라인의 `grid`, `BlockSpec`, 출력 타입을 정하세요. 최종적으로는 `pl.kernel`과 `pltpu.emit_pipeline`, 또는 `pl.pallas_call`로 만든 파이프라이닝된 Pallas 커널 함수가 있어야 합니다.

이제 이 함수를 `fuser.fusible`로 감쌉니다. 그리고 모든 입력 퓨전과 출력 퓨전을 나타내는 `fuser.Fusion` 인스턴스를 입력으로 받도록 함수를 수정하세요.

함수 본문에는 핵심 Pallas 커널에 넘길 알맞은 값과 BlockSpec을 프로그램으로 알아내는 API 호출을 추가합니다:

* `fuser.get_fusion_values`: 각 퓨전에서 필요한 모든 입력 JAX 배열(값)과 계산 연산을 추출합니다.

* `fuser.pull_block_spec`: 각 입력 JAX 배열에 대해, 계산 연산과 핵심 커널의 `grid` 및 `block_spec`을 사용해 커널 입력 시점의 실제 `BlockSpec`을 도출합니다.

  * 이를 "풀(pull)"이라고 부르는 이유는 핵심 블록 스펙을 위쪽으로 "끌어올려" 퓨전의 시작 지점에서 대응하는 스펙을 찾기 때문입니다.

  * 입력 퓨전과 출력 퓨전 모두 추가 입력 배열을 포함할 수 있으므로, 이 단계는 둘 다에 필요합니다.

* `fuser.push_block_spec`: 각 커널 출력(출력 퓨전마다 하나)에 대해, 스펙을 아래쪽으로 밀어 내려(push) 커널 출력 시점의 실제 `BlockSpec`을 도출합니다.

  * 아래 예제에서는 출력 퓨전의 푸시와 풀을 `fuser.push_pull_block_spec`으로 한꺼번에 수행합니다.

그런 다음 새 블록 스펙을 사용해 실제 커널 파이프라인을 구성합니다.

```{code-cell}
:id: part2_top_code

@fuser.fusible
def double(
    x: fuser.Fusion[[], jax.Array],
    y: fuser.Fusion[[jax.Array], jax.Array] | None = None,
    *,
    bm: int = 128,
    bn: int = 128,
) -> jax.Array:
  m, n = x.shape
  grid = (m // bm, n // bn)
  spec = pl.BlockSpec((bm, bn), lambda i, j: (i, j))
  y_type = jax.ShapeDtypeStruct((m, n), x.dtype)

  if y is None:
    y = lambda out: out

  # 1. 입력 퓨전과 출력 퓨전에서 클로저로 캡처된 배열을 추출합니다.
  x_fn, x_fusion_values, _ = fuser.get_fusion_values(x)
  y_fn, y_fusion_values, _ = fuser.get_fusion_values(y, y_type)

  # 2. 입력 퓨전을 거슬러 BlockSpec을 풀합니다.
  x_fn, (x_fusion_specs,), _ = fuser.pull_block_spec(
      x_fn, spec, grid_len=len(grid)
  )(x_fusion_values)

  # 3. 출력 퓨전을 거쳐 BlockSpec을 푸시하고 풀합니다.
  y_fn, y_fusion_specs, _, y_out_type, y_out_spec = (
      fuser.push_pull_block_spec(y_fn, spec, grid_len=len(grid))(
          y_fusion_values, y_type
      )
  )

  # 4. pl.kernel + pltpu.emit_pipeline으로 실행합니다.
  def body(x_fusion_refs, y_fusion_refs, y_out_ref):
    pltpu.emit_pipeline(
        functools.partial(double_body, x_fn=x_fn, y_fn=y_fn),
        grid=grid,
        in_specs=(x_fusion_specs, y_fusion_specs),
        out_specs=(y_out_spec,),
        core_axis_name='core',
        dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL),
    )(x_fusion_refs, y_fusion_refs, y_out_ref)

  return pl.kernel(
      body,
      out_type=(y_out_type,),
      mesh=pltpu.TensorCoreMesh(axis_name='core'),
  )(x_fusion_values, y_fusion_values)[0]
```

+++ {"id": "part3_text"}

## 사용자 쪽 API (`@fuser.fuse`)

사용자 쪽에서는 융합된 커널을 일반 JAX 함수처럼 작성하고, 그 안에서 융합 가능한(fusible) 커널을 호출합니다.

```{code-cell}
:id: part3_code

x = jax.random.normal(jax.random.key(0), (256, 256), jnp.float32)
a = jax.random.normal(jax.random.key(1), (256, 256), jnp.float32)

@jax.jit
@fuser.fuse
def fused_double(x):
  y = double(x + a)      # `x + a`는 입력 퓨전입니다
  return jax.nn.relu(y)  # `relu(y)`는 출력 퓨전입니다

out = fused_double(x)
expected = jax.nn.relu(2 * (x + a))
np.testing.assert_allclose(out, expected, atol=1e-5)
```

+++ {"id": "part4_text"}

### 형태를 바꾸는 퓨전

내부적으로 `fuser`는 JAX 프리미티브가 피연산자의 차원을 어떻게 바꾸는지 추적하고, 블록 스펙을 변환하는 규칙을 정의합니다. 따라서 퓨전 안에서 형태를 바꾸는 프리미티브도 사용할 수 있습니다.

아래 예제는 입력/출력 퓨전이 주어졌을 때 올바른 블록 스펙이 어떻게 도출되는지 보여 줍니다.

```{code-cell}
:id: part4_code

a = jax.random.normal(jax.random.key(0), (256, 256), jnp.float32)
b = jax.random.normal(jax.random.key(1), (4, 256, 256), jnp.float32)

def input_fusion(a, b):
  b2 = jax.lax.dynamic_slice(b, (2, 0, 0), (1, 256, 256))[0]  # (256, 256)
  return jnp.concatenate([a, b2], axis=0)                     # (512, 256)

def output_fusion(y):
  return y.T                                                  # (256, 512)

def block_idx(spec, i, j):
  return tuple(int(c) for c in spec.index_map(i, j))


# 퓨전 전: `double`이 (4, 2) 그리드에서 x와 y에 사용하는 BlockSpec.
spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
assert block_idx(spec, 3, 1) == (3, 1)

# 입력 퓨전을 거슬러 풀한 뒤: 캡처된 배열마다 BlockSpec 하나.
x_fn, x_fusion_values, _ = fuser.get_fusion_values(
    lambda: input_fusion(a, b)
)
assert [v.shape for v in x_fusion_values] == [(4, 256, 256), (256, 256)]
_, ((b_spec, a_spec),), _ = fuser.pull_block_spec(x_fn, spec, grid_len=2)(
    x_fusion_values
)
assert b_spec.block_shape == (None, 128, 128)  # dynamic_slice가 0번 차원을 제거합니다
assert block_idx(b_spec, 3, 1) == (2, 1, 1)    # 슬라이스 인덱스 2, 행 3 - 2 = 1
assert a_spec.block_shape == (128, 128)
assert block_idx(a_spec, 1, 1) == (1, 1)       # 위쪽 절반은 `a`를 직접 읽습니다
assert block_idx(a_spec, 3, 1) == (1, 1)       # 아래쪽 절반: 범위 안으로 제한(clamp)되며 사용되지 않습니다

# 출력 퓨전을 거쳐 푸시한 뒤: 전치된 출력과 인덱스 맵.
y_type = jax.ShapeDtypeStruct((512, 256), jnp.float32)
y_fn, y_fusion_values, _ = fuser.get_fusion_values(output_fusion, y_type)
_, _, _, out_type, out_spec = fuser.push_pull_block_spec(
    y_fn, spec, grid_len=2
)(y_fusion_values, y_type)
assert out_type.shape == (256, 512)
assert block_idx(out_spec, 3, 0) == (0, 3)


# 실제로 실행해 검증합니다
@jax.jit
@fuser.fuse
def fused_double(a, b):
  return output_fusion(double(input_fusion(a, b)))

out = fused_double(a, b)
expected = output_fusion(2 * input_fusion(a, b))
np.testing.assert_allclose(out, expected, atol=1e-5)
```

+++ {"id": "4ecf4783"}

K 축약 그리드를 사용하는 파이프라이닝된 matmul, 스칼라 프리페치, 여러 입력/출력 퓨전을 포함하는 더 복잡한 예제는 [tpu_fusible_matmul_test.py](https://github.com/jax-ml/jax/blob/main/tests/pallas/tpu_fusible_matmul_test.py)를 참고하세요.

+++ {"id": "xnczNTCuIF_g"}

## 기타 주제

+++ {"id": "part5_prefetch_text"}

### 인덱스 맵의 스칼라 프리페치

입력 퓨전이 동적 배열을 인덱스로 사용하면, `get_fusion_values`가 이를 식별해 추출하고 반환하는 `scalar_prefetch` 값의 일부로 포함합니다.

커널에서 인덱스 스칼라를 프리페치해 HBM 왕복을 피하려면, 추가 SMEM 스크래치 공간을 명시적으로 할당하고 동기 복사를 수행한 다음, `block_spec_with_prefetch`를 사용해 스칼라 프리페치 버퍼로 도출된 블록 스펙을 업데이트해야 합니다.

```{code-cell}
:id: part5_prefetch_code

def double_body_with_sp(
    x_scalar_prefetch,
    x_fusion_refs,
    o_ref,
    *,
    x_fn: Any,
):
  pids = (pl.program_id(0), pl.program_id(1))
  x_fusion_vals = jax.tree.map(lambda r: r.get(), x_fusion_refs)
  x = x_fn(pids, (x_scalar_prefetch,), x_fusion_vals)
  o_ref[...] = 2 * x


@functools.partial(fuser.fusible, output_fusion_prefix=False)
def double_with_sp(
    x: fuser.Fusion[[], jax.Array],
    _out_fusion: None = None,
    *,
    bm: int = 128,
    bn: int = 128,
) -> jax.Array:
  m, n = x.shape
  grid = (m // bm, n // bn)
  spec = pl.BlockSpec((bm, bn), lambda i, j, *_: (i, j))

  x_fn, x_fusion_values, x_sp = fuser.get_fusion_values(x)
  x_fn, (x_fusion_specs,), _ = fuser.pull_block_spec(
      x_fn,
      spec,
      scalar_prefetch_handler=fuser.make_scalar_prefetch_handler(0),
      grid_len=len(grid),
  )(x_fusion_values)

  # Pallas TPU는 아직 스칼라 SMEM 버퍼를 지원하지 않으므로 (1,)로 형태를 바꿉니다
  scalar_prefetch = jax.tree.map(lambda s: s[None], (x_sp,))

  def body(x_fusion_refs, sp_refs, out_ref, sp_smem_refs):
    pltpu.sync_copy(sp_refs, sp_smem_refs)
    in_specs_ = fuser.block_spec_with_prefetch((x_fusion_specs,), sp_smem_refs)
    pltpu.emit_pipeline(
        functools.partial(double_body_with_sp, *sp_smem_refs, x_fn=x_fn),
        grid=grid,
        in_specs=in_specs_,
        out_specs=spec,
        core_axis_name='core',
        dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL),
    )(x_fusion_refs, out_ref)

  return pl.kernel(
      body,
      out_type=jax.ShapeDtypeStruct((m, n), x.dtype),
      mesh=pltpu.TensorCoreMesh(axis_name='core'),
      scratch_types=[jax.tree.map(pltpu.SMEM.like, scalar_prefetch)],
  )(x_fusion_values, scalar_prefetch)


x_stack = jax.random.normal(jax.random.key(0), (4, 256, 256), jnp.float32)


@jax.jit
@fuser.fuse
def fused_double_with_sp(x_stack, idx):
  return double_with_sp(x_stack[idx])


out_sp = fused_double_with_sp(x_stack, 3)
np.testing.assert_allclose(out_sp, x_stack[3] * 2.0, atol=1e-5)
```

+++ {"id": "part5_custom_text"}

### 커스텀 퓨전

Pallas는 퓨전을 JAX 프리미티브로 이루어진 프로그램으로 트레이싱하고, 그 트레이스에서 블록 스펙을 도출합니다. `@fuser.custom_fusion`은 일반 JAX 함수를 커스텀 퓨전 연산으로 감싸며, 다음과 같은 여러 경우에 Fuser의 동작을 원하는 대로 재정의할 수 있습니다:

1. 퓨전에서 내장 fuser 규칙이 없는 프리미티브를 사용할 때

1. 프리미티브별 기본 규칙이 지나치게 보수적인 `BlockSpec`을 추론하는데, 블록 인덱스 매핑을 어떻게 직접 지정해야 하는지 알고 있을 때

1. Pallas 커널 안에서 연산이 블록별로 로우어링되는 방식을 바꾸고 싶을 때

직접 조정할 수 있는 항목은 다음과 같습니다:

* `def_pull_block_spec` / `def_push_block_spec`(선택 사항, 출력 퓨전용): 블록 변환과 `BlockSpec`이 어떻게 전파되는지 정의합니다.

* `def_eval_rule`: 연산이 커널 안으로 들어올 때 블록별로 `(ctx, *tile_args) -> (tile_out,)` 형태로 어떻게 재작성되는지 정의합니다.

* `def_pallas_impl`(선택 사항): 커스텀 연산 자체가 커널 안에서(예: `def_eval_rule`에서) 호출될 때 Pallas가 로우어링할 대체 구현을 정의합니다.

```{code-cell}
:id: part5_custom_code

@fuser.custom_fusion
def add_row(x, row):
  # 일반 JAX 구현 (형태/dtype 추론에도 사용).
  return x + row

@add_row.def_pull_block_spec
def _(out_transforms):
  (t,) = out_transforms  # 출력마다 변환 하나: 출력 블록 인덱스 -> x 블록 인덱스
  # `row`의 형태는 (1, N)이며 0번 차원을 따라 브로드캐스팅됩니다. 출력 블록 (i, j)는
  # 항상 블록 형태가 (1, bn)인 row 블록 (0, j)를 읽습니다.
  row_t = t.replace(
      block_shape=(1, *t.block_shape[1:]),
      block_index_transform=lambda *idxs: (0, *t.block_index_transform(*idxs)[1:]),
  )
  return (t, row_t)

@add_row.def_push_block_spec
def _(in_specs):
  x_spec, _ = in_specs
  return (x_spec,)

@add_row.def_eval_rule
def _(ctx, x_tile, row_tile):
  del ctx
  return (add_row(x_tile, row_tile),)

@add_row.def_pallas_impl
def _(x_tile, row_tile):
  return x_tile + jnp.broadcast_to(row_tile, x_tile.shape)

@jax.jit
@fuser.fuse
def double_with_row(x, row):
  y = double(add_row(x, row))  # 입력 퓨전
  return add_row(y, row)       # 출력 퓨전

row = jax.random.normal(jax.random.key(3), (1, 256), jnp.float32)
out_row = double_with_row(x, row)
expected_row = add_row(2 * add_row(x, row), row)
np.testing.assert_allclose(out_row, expected_row, atol=1e-5)
```
