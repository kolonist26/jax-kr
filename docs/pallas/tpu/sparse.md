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
  display_name: Python 3
  name: python3
---

+++ {"id": "ZHuzXqQ-9JUQ"}

(pallas_scalar_prefetch_guide)=

# 스칼라 프리페치와 블록 희소 계산

이 튜토리얼에서는 Pallas에서 블록 희소(block-sparse) 계산을 하는 기초를 다룹니다. 희소 계산은 단순히 JAX/XLA를 쓰는 대신 커스텀 Pallas 커널을 작성하는 주된 이유 중 하나입니다. XLA에서는 배열 형태가 정적이어서 계산량이 동적으로 달라지는 프로그램을 표현하기가 대체로 어렵기 때문입니다. 이 튜토리얼에서는 Pallas의 스칼라 프리페치(scalar prefetch) 기능을 사용해, 계산과 메모리 블록을 동적으로 건너뛸 수 있는 블록 희소 커널을 작성하는 방법을 배웁니다.

```{code-cell}
---
executionInfo:
  elapsed: 56
  status: ok
  timestamp: 1726001133029
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: ibeIs_6QFMAM
outputId: d72edb91-4529-4650-c9e9-b96788608635
---
import timeit
import numpy as np
import jax
from jax import numpy as jnp
from jax import lax
from jax.experimental import checkify
from jax import pallas as pl
from jax.pallas import tpu as pltpu

assert "TPU" in jax.devices()[0].device_kind, "Please run this notebook with TPU devices."
print("Running on", jax.devices()[0].device_kind)
```

+++ {"id": "FIDGpPTEIcOa"}

## 스칼라 프리페치를 사용한 동적 블록 인덱싱

희소 커널을 작성하기 위해 Pallas의 "스칼라 프리페치" 기능을 활용합니다. 스칼라 프리페치를 사용하면 적은 양의 데이터를 SMEM("스칼라 메모리")에 전달할 수 있으며, 이 데이터는 파이프라인이 시작되기 전에 미리 로드됩니다("프리페치"). 파이프라인보다 먼저 로드되므로 각 BlockSpec의 `index_map`에서 이 데이터를 사용할 수 있고, 따라서 데이터에 따라 달라지는 인덱싱 계산을 수행할 수 있습니다. 이 튜토리얼의 주된 목표는 이 기능을 활용하는 일반적인 프로그래밍 패턴을 살펴보는 것입니다.

스칼라 프리페치를 사용하려면 표준 `pl.GridSpec` 대신 `pltpu.PrefetchScalarGridSpec`을 사용합니다:

```python
class PrefetchScalarGridSpec:
  def __init__(self,
    num_scalar_prefetch: int,
    grid: tuple[int, ...],
    in_specs: PyTree[BlockSpec],
    out_specs: PyTree[BlockSpec],
    scratch_shapes: tuple[MemorySpace, ...]):
      ...
```

`num_scalar_prefetch` 매개변수는 스칼라 프리페치 값의 개수를 나타냅니다. 이 값을 0이 아닌 값으로 설정하면 커널과 인덱스 맵의 호출 시그니처가 바뀌어 추가 프리페치 값을 받게 됩니다. `index_map`과 커널에 전달되는 프리페치 `Ref`는 모두 SMEM에 할당되며, BlockSpec이 정의되어 있지 않으므로 블록으로 분할되지 않습니다. 또한 `index_map`과 커널의 인자 순서는 항상 다음과 같이 고정되어 있습니다:

- 이제 각 `BlockSpec`의 `index_map`은 그리드 인덱스 뒤에 프리페치 `Ref`가 오기를 기대합니다:
```python
def index_map(*grid_indices, *prefetch_refs):
    ...
```

- 사용자 정의 커널은 입력 `Ref` 앞에 프리페치 `Ref`가 오기를 기대합니다. 또한 스크래치 ref는 출력 `Ref` 뒤에 옵니다.
```python
def kernel(*prefetch_refs, *input_refs, *output_refs, *scratch_refs):
    ...
```

- `pallas_call`로 만든 새 커널을 호출할 때, `pallas_call`이 반환한 함수 역시 입력 앞에 스칼라 프리페치 인자가 오기를 기대합니다. 예를 들면 다음과 같습니다.
```python
kernel = pl.pallas_call(...)
result = kernel(*prefetch_args, *input_args)
```

+++ {"id": "pA8RmHEA2HN3"}

## 예제: 스칼라 프리페치를 사용한 블록 동적 슬라이스

스칼라 프리페치 기능을 사용하는 방법을 보여 주는 기본적인 예제부터 시작합시다. 사용자가 지정한 인덱스를 바탕으로 더 큰 배열에서 블록 하나를 추출하기만 하는, 블록 단위로 정렬된 동적 슬라이스 커널을 구현합니다:

1. 커널 밖에서 추출할 블록 인덱스를 다음과 같이 계산합니다: `block_idx = (start[0] // size[0], start[1] // size[1])`

2. `block_idx`를 스칼라 프리페치 인자로 `pallas_call`에 전달합니다.

3. 인덱스 맵에서 이 블록 인덱스를 사용해 `(block_idx[0], block_idx[1])`을 반환함으로써 해당 블록을 선택합니다.

물론 이 커널에는 한계가 있습니다. 슬라이스 크기가 (VMEM 크기로 제한되는) 커널 블록 하나에 들어가야 하고, 크기에 맞춰 정렬된 인덱스에서만 시작할 수 있습니다. 더 발전된 커널이라면 커널 블록 크기를 슬라이스 크기와 분리하고 정렬되지 않은 시작 인덱스도 허용할 것입니다.

```{code-cell}
---
executionInfo:
  elapsed: 143
  status: ok
  timestamp: 1726003877561
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: FWeTBlEYlCGD
outputId: 4b04a441-c97c-4d0d-d167-c60d4d31fd2e
---
def dynamic_slice_kernel(indices, x_ref, o_ref):
  del indices
  o_ref[...] = x_ref[...]

@checkify.checkify
@jax.jit(static_argnums=(2,))
def block_dynamic_slice(x, starts, sizes):
  grid_spec = pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=1,
      grid=(1, 1),
      in_specs=[pl.BlockSpec(
          sizes,
          lambda i, j, block_idx: (block_idx[0], block_idx[1]))],
      out_specs=pl.BlockSpec(sizes, lambda *_: (0, 0)),
  )

  kernel = pl.pallas_call(
    dynamic_slice_kernel,
    grid_spec=grid_spec,
    out_shape=jax.ShapeDtypeStruct(shape=sizes, dtype=x.dtype),
  )
  # checkify는 시작 인덱스가 블록 크기로 나누어떨어지는지 확인하는 런타임 단언을 삽입합니다.
  checkify.check(starts[0] % sizes[0] == 0, "Starts must be divisible by size.")
  checkify.check(starts[1] % sizes[1] == 0, "Starts must be divisible by size.")
  block_idx = jnp.array([starts[0] // sizes[0], starts[1] // sizes[1]])
  return kernel(block_idx, x)

shape = (512, 512)
x = jnp.reshape(jnp.arange(np.prod(shape), dtype=jnp.int32), shape)
err, result = block_dynamic_slice(x, starts=(128, 256), sizes=(128, 128))
err.throw()
ref = lax.dynamic_slice(x, start_indices=(128, 256), slice_sizes=(128, 128))
diff = jnp.max(jnp.abs(result - ref))
print("Error |result - lax.dynamic_slice| =", diff)
```

+++ {"id": "K2dod4lkoifa"}

## 희소 커널: 희소 데이터 표현하기

희소 커널을 구현하기 전에 희소 행렬을 어떻게 표현하는지부터 살펴봅시다. 희소 행렬을 저장하는 널리 쓰이는 형식은 여러 가지가 있지만, 여기서는 좌표 목록 형식(COO)을 블록 단위로 변형해 행렬을 `(block_index, block_data)` 쌍의 목록으로 저장하는 방식을 따릅니다. 목록에 명시적으로 저장되지 않은 블록은 모두 0으로 간주하므로, 행렬에 0 블록이 많으면 메모리를 상당히 절약할 수 있습니다.

다음 그림은 4x4 밀집 행렬(왼쪽)을 블록 크기 2x2의 블록 COO 형식(오른쪽)으로 변환하는 방법을 보여 줍니다. 희소 형식에서는 모든 원소가 0인 오른쪽 위 블록을 명시적으로 저장하지 않아도 된다는 점에 주목하세요.

![block_coo](../../_static/pallas/sparse/block_coo.svg)

블록 희소 행렬을 샘플링하기 위해 다음 도우미 함수를 사용합니다. 이 함수는 결과를 확인하는 데 쓰는 밀집 행렬과 함께, 블록 데이터의 목록과 각 축의 인덱스 목록을 반환합니다.

```{code-cell}
:id: 1gLiSvgIYUEx

def generate_block_sparse_mat(key, M, N, blk_M, blk_N, p=0.2, dtype=jnp.float32):
  """Returns a sampled matrix and its block-sparse representation.

  Args:
    key: RNG Key.
    M: Major array dimension.
    N: Minor array dimension.
    blk_M: Block size along M dimension.
    blk_N: Block size along N dimension.
    p: Probability that a block will be non-zero.
    dtype: dtype of the sampled matrix.

  Returns:
    dense_mat: A (M, N) dense sampled array.
    block_data: A (num_blocks, blk_M, blk_N) array of data blocks representing
      the non-zero blocks of the matrix.
    indices_i: A (num_blocks,) array of block indices for the first axis.
    indices_j: A (num_blocks,) array of block indices for the second axis.
  """
  mask_key, blocks_key = jax.random.split(key)
  num_blocks = (M // blk_M, N // blk_N)
  # 먼저 어느 블록이 0이 아닌지 나타내는 블록 마스크를 샘플링합니다.
  block_mask = jax.random.bernoulli(mask_key, p=p, shape=num_blocks)
  num_blocks = jnp.sum(block_mask)
  indices = jnp.where(block_mask)
  # 0이 아닌 블록마다 난수 값으로 채운 블록을 샘플링합니다.
  block_data = jax.random.uniform(blocks_key,
                                  shape=(num_blocks, blk_M, blk_N),
                                  dtype=dtype)
  # 확인용으로 희소 행렬의 밀집 버전을 만듭니다.
  dense_mat = jnp.zeros((M, N), dtype=dtype)
  for blk in range(num_blocks):
    idx_i = indices[0][blk]
    idx_j = indices[1][blk]
    slice_i = slice(idx_i * blk_M, (idx_i + 1) * blk_M)
    slice_j = slice(idx_j * blk_N, (idx_j + 1) * blk_N)
    dense_mat = dense_mat.at[slice_i, slice_j].set(block_data[blk])
  return dense_mat, block_data, indices[0], indices[1]
```

+++ {"id": "eFyoZSTOH9Fk"}

## 예제: 희소 @ 밀집 행렬 곱셈

첫 번째 예제에서는 희소 LHS 행렬과 밀집 RHS 행렬을 곱해 밀집 출력을 만듭니다.

커널 그리드는 루프 2개로 구성합니다. 바깥쪽 루프는 RHS/출력의 열을 순회하고, 안쪽 루프는 LHS의 희소 블록을 순회합니다. 안쪽 루프의 각 반복에서는 LHS에서 블록 하나를 로드하고, 축약 차원(K)의 블록 인덱스를 사용해 RHS에서 대응하는 블록을 찾습니다. 두 블록을 곱한 다음 알맞은 출력 블록에 누적합니다. 다음 그림에 나타낸 것처럼 바깥쪽 루프를 한 번 반복하면 열 하나 전체의 결과가 계산됩니다:

![sparse_matmul](../../_static/pallas/sparse/sparse_matmul.svg)

블록 인덱스는 커널에 전달하기 전에 반드시 행별로 묶어야 합니다(예: `[0, 0, 1, 2, 3, 3]`). 이유는 두 가지입니다. 첫째, 커널에서는 출력 ref의 누적기를 언제 0으로 초기화할지 알아야 하는데, 행 인덱스가 묶여 있으면 이를 쉽게 판단할 수 있습니다. 둘째, Pallas의 파이프라이닝 로직은 연속되지 않은 반복에서 출력 `Ref`의 블록을 다시 방문하는 것을 허용하지 않으므로, 한 출력 블록에 대한 누적은 모두 연속된 커널 반복에서 수행해야 합니다. 파이프라인 이미터(emitter)는 연속된 반복에서 같은 출력 블록을 로드한다는 사실을 파악하고 그 블록을 VMEM에 유지합니다. 출력 블록이 바뀌면 Pallas는 비로소 출력을 HBM에 저장하고, 그 블록을 다시는 건드리지 않는다고 가정합니다. 출력 블록에 연속으로 접근하지 않으면 커널이 논리적으로는 올바르더라도 잘못된 값이 나옵니다.

```{code-cell}
---
executionInfo:
  elapsed: 673
  status: ok
  timestamp: 1725919879291
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: WfyV2WWhjsyA
outputId: fa4d4fff-bc6b-4dc9-ac14-63276ca14131
---
M = N = K = 16384
blk_M = blk_N = blk_K = 512


def dsd_kernel(idxs_i_ref, idxs_k_ref, # 스칼라 프리페치 입력.
               x_ref, y_ref, _, o_ref, # 커널 입력.
               accum_scratch,
               ):
  """A DSD (Dense = Sparse @ Dense) matmul kernel."""
  del idxs_k_ref
  blk_idx = pl.program_id(1)
  is_start = blk_idx == 0
  changed_blocks = (idxs_i_ref[blk_idx] != idxs_i_ref[jnp.maximum(blk_idx-1, 0)])
  @pl.when(is_start | changed_blocks)
  def _():
    accum_scratch[...] = jnp.zeros_like(accum_scratch)
  accum_scratch[...] += jnp.dot(x_ref[0, :, :], y_ref[...], preferred_element_type=jnp.float32)

  next_block_change = (idxs_i_ref[blk_idx] != idxs_i_ref[jnp.minimum(blk_idx+1, num_blocks)])
  is_end = blk_idx == (num_blocks - 1)
  @pl.when(is_end | next_block_change)
  def _():
    o_ref[...] = accum_scratch[...].astype(o_ref.dtype)


def x_map(j, blk_idx, blk_idxs_i, blk_idxs_k):
  del j, blk_idxs_i, blk_idxs_k
  return (blk_idx, 0, 0)
def y_map(j, blk_idx, blk_idxs_i, blk_idxs_k):
  del blk_idxs_i
  return (blk_idxs_k[blk_idx], j)
def o_map(j, blk_idx, blk_idxs_i, blk_idxs_k):
  del blk_idxs_k
  return (blk_idxs_i[blk_idx], j)

(X_dense, X_blocks, indices_i, indices_k) = generate_block_sparse_mat(
    jax.random.key(0), M, K, blk_M, blk_K, p=0.1, dtype=jnp.bfloat16)
num_blocks = X_blocks.shape[0]
Y = jax.random.uniform(jax.random.key(1), shape=(K, N), dtype=jnp.bfloat16)
zeros = jnp.zeros((M, N), dtype=jnp.bfloat16)
out_shape = jax.ShapeDtypeStruct((M, N), dtype=jnp.bfloat16)

grid_spec = pltpu.PrefetchScalarGridSpec(
    num_scalar_prefetch=2,
    # 여기서 num_blocks는 정적이지만, Pallas는
    # 동적 그리드 크기도 지원합니다.
    grid=(N // blk_N, num_blocks),
    in_specs=[pl.BlockSpec((1, blk_M, blk_K), x_map),
              pl.BlockSpec((blk_K, blk_N), y_map),
              # input_output_aliases에서 사용하는 0 배열을 위한 자리 표시자입니다.
              pl.BlockSpec((blk_M, blk_N), o_map),
              ],
    out_specs=pl.BlockSpec((blk_M, blk_N), o_map),
    scratch_shapes=[pltpu.VMEM((blk_M, blk_N), dtype=jnp.float32)]
)
kernel = pl.pallas_call(
  dsd_kernel,
  grid_spec=grid_spec,
  out_shape=out_shape,
  # 한 번도 방문하지 않는 블록의 o_ref를 0으로 만들기 위해 입출력 앨리어스를
  # 사용합니다. 0으로 채운 배열을 전달하면 o_ref가 초기화되지 않은 값으로
  # 시작하는 일을 피할 수 있습니다.
  input_output_aliases={4: 0},  # zeros를 o_ref에 대응시킵니다.
)
args = (indices_i, indices_k, X_blocks, Y, zeros)
result = kernel(*args)

ref = X_dense @ Y
diff = jnp.abs(ref - result)
print('mean |result - ref|:', jnp.mean(diff))
```

+++ {"id": "2KDgPKF2tUjq"}

간단한 벤치마크로 희소 커널의 성능을 JAX의 밀집 matmul과 비교할 수 있습니다. TPU v5e 칩에서 이 커널은 약 6배의 속도 향상을 달성합니다. 희소성으로 얻을 수 있는 이론적 향상은 10배입니다.

여기서 성능을 높이는 주요 팁은 몇 가지가 있으며, 주로 HBM/VMEM 간 통신 오버헤드를 줄이는 데 초점을 둡니다:
- `dtype=jnp.bfloat16`을 사용하면 메모리 대역폭이 절반으로 줄어들므로 성능에 결정적입니다.
- 행렬 곱셈은 계산이 $O(N^3)$, 메모리 연산이 $O(N^2)$이므로 블록 크기를 키우는 것도 도움이 됩니다. $N$이 커질수록 커널은 계산 바운드(compute-bound)가 됩니다. 하지만 실제로는 블록 크기가 작을수록 데이터를 더 희소하게 만들 수 있다는 반론도 있으므로, 이 값은 신중하게 골라야 합니다.

```{code-cell}
---
executionInfo:
  elapsed: 6576
  status: ok
  timestamp: 1725919886762
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: CkzjqnekpZbx
outputId: 1ae9031e-705a-4d05-f8b9-d09623918300
---
# 희소 Pallas 커널과 기준 JAX 구현을 비교하는 벤치마크

def benchmark(f, ntrials: int = 100):
  def run(*args, **kwargs):
    # 먼저 함수를 컴파일합니다
    jax.block_until_ready(f(*args, **kwargs))
    # 함수의 실행 시간을 측정합니다
    result = timeit.timeit(lambda: jax.block_until_ready(f(*args, **kwargs)),
                           number=ntrials)
    time = result / ntrials
    return time
  return run


n_trials = 100

pallas_impl = lambda *args: kernel(*args)
time = benchmark(pallas_impl, n_trials)(indices_i, indices_k, X_blocks, Y, zeros)
print("Sparse Kernel: %.3f ms (avg over %d trials)" % (time * 1000, n_trials))

ref_impl = jax.jit(lambda x, y: x @ y)
time = benchmark(ref_impl, n_trials)(X_dense, Y)
print("Reference: %.3f ms (avg over %d trials)" % (time * 1000, n_trials))
```

+++ {"id": "Q1KKd5vTCwnB"}

## 밀집 데이터에 대한 희소 접근 패턴

앞의 예제에서는 데이터 자체가 희소한 경우를 다루었습니다. 이 특성은 커널 구조에서 크기가 동적이고 0이 아닌 블록의 개수(`num_blocks`)만큼 순회하는 커널 그리드 차원으로 나타났습니다.

두 번째로 유용한 프로그래밍 패턴은 바탕이 되는 데이터는 밀집되어 있지만 그 위에서 희소 계산을 수행하려는 경우에 나타납니다. 이때 커널 그리드는 밀집되어 있지만, 블록 희소 마스크가 가리키는 대로 그리드의 일부 블록을 건너뛰고자 합니다. 이런 프로그래밍 패턴은 셀프 어텐션의 인과적 마스크나 로컬 마스크처럼, 많은 머신러닝 응용에서 마스크를 사용할 때 흔히 등장합니다. 이런 경우 마스크가 0인 블록의 계산은 통째로 건너뛸 수 있습니다. 이 프로그래밍 패턴의 예는 `jax/experimental/pallas/ops/tpu`에 있는 Splash Attention과 Grouped Matrix Multiplication 커널, 또는 PyTorch의 [FlexAttention](https://pytorch.org/blog/flexattention/)에서 찾아볼 수 있습니다.

밀집 데이터에 대한 희소 접근 패턴을 다룰 때 성능 면에서 가장 중요한 고려 사항은 파이프라이닝과의 상호작용입니다. 어떤 커널 반복에서든 Pallas 파이프라인 이미터는 그리드의 다음 반복에 대해 각 `BlockSpec`의 `index_map`을 호출해 다음 데이터 블록을 프리페치하려고 시도합니다. 하지만 계산이 희소하면 그리드의 다음 블록에 대한 계산을 건너뛸 수도 있으므로, 대신 *건너뛰지 않을 다음 블록*을 가져오기 시작하라고 파이프라인에 알려 줄 방법이 필요합니다. 이를 위해 각 커널 입력에 대해, 건너뛰지 않는 다음 데이터 블록의 인덱스를 담은 *프리페치 맵*을 만들어야 합니다. 다음 그림은 COO와 비슷한 형식으로 저장된 블록 희소 마스크에 대해 프리페치 맵을 만드는 방법을 보여 줍니다.

![prefetch_map](../../_static/pallas/sparse/prefetch_map.svg)

*왼쪽: 희소 접근 패턴입니다. 파란색은 마스크가 0이 아니어서 계산해야 하는 블록을 나타냅니다. 오른쪽: 프리페치 맵입니다. 배열의 각 원소에는 0이 아닌 다음 블록 데이터의 인덱스가 들어 있습니다.*

프리페치 맵을 만들었다면 이 맵을 스칼라 프리페치 인자로 전달하고 BlockSpec의 `index_map` 함수에서 조회할 수 있습니다.

```python
def mask_index_map(prefetch_map, i, j, ...):
  next_nonzero_block = prefetch_map[i, j]
  return (next_nonzero_block, 0, 0)
```

커널의 다른 입력에 대해서도 비슷한 인덱스 맵을 만들 수 있습니다. 밀집 입력의 경우에는 대개 그리드에서 0이 아닌 다음 블록의 인덱스를 가리키는 프리페치 맵을 만들어야 합니다. 다음 예제에서 이러한 프리페치 맵을 사용하는 방법을 보여 줍니다.

+++ {"id": "ii7rzL5YIA8-"}

## 예제: 블록 희소 출력 마스크를 사용한 밀집 @ 밀집 행렬 곱셈

+++ {"id": "ecjiqWfA2RlV"}

다음 예제에서는 희소 출력 마스크를 융합한 밀집 행렬 곱셈을 다루며, 프리페치 맵을 사용해 파이프라이닝 성능을 높입니다. 마스크를 사용해 0이 되는 출력 블록의 계산을 선택적으로 건너뛰어 계산 비용을 절약합니다.

희소 마스크를 다룰 것이므로, 먼저 밀집 형식으로 저장된 `N x M` 마스크를 블록 희소 형식으로 변환하는 함수를 구현합니다. 또한 파이프라인 이미터가 다음에 어느 블록을 가져와야 하는지 알 수 있도록 프리페치 맵도 계산해야 합니다. `sparsify_mask` 함수는 모두 다음을 계산합니다:
- 형태가 `(num_N_blocks, num_M_blocks)`인 `block_mask`: 블록이 모두 0인지(값 `0`), 0이 아닌 원소를 포함하는지(값 `1`)를 나타냅니다. `block_mask`의 값이 0이면 커널에서 그 블록의 계산을 건너뛸 수 있습니다.
- 형태가 `(num_N_blocks, num_M_blocks)`인 `prefetch_mask` 배열: 0이 아닌 다음 블록에 대한 `mask_data` 인덱스로 이루어져 있습니다.
- 형태가 `(num_N_blocks, num_M_blocks)`인 `prefetch_i` 배열: 마스크에서 가려지지 않은 다음 `i` 인덱스로 이루어져 있습니다.
- 형태가 `(num_N_blocks, num_M_blocks)`인 `prefetch_j` 배열: 마스크에서 가려지지 않은 다음 `j` 인덱스로 이루어져 있습니다.
- 형태가 `(num_blocks, blk_N, blk_M)`인 `mask_data` 배열: 마스크에서 0이 아닌 블록의 데이터를 담고 있습니다.

```{code-cell}
:id: 19zGcliL2SJy

def sparsify_mask(mask: jax.Array,
                  block_shape: tuple[int, int]):
  """Preprocesses a mask into a sparse representation.

  Args:
    mask: A boolean array of shape [M, N]
    block_shape: The size of a single block.

  Returns:
    block_mask: A block_shape array of booleans indicating whether a block
      is all-zeros (0) or contains non-zero elements (1).
    prefetch_mask: A block_shape array of integers indicating the index of the
      next non-zero block.
    mask_data: A (num_blocks, block_shape) array containing
      the data for non-zero blocks of the mask.
  """
  M, N = mask.shape
  bm, bn = block_shape

  block_mask = jnp.zeros((M // bm, N // bn), dtype=mask.dtype)
  mask_types_finder = []
  mask_data = []

  next_mask_type_idx = 0
  prefetch_mask = jnp.zeros_like(block_mask)
  next_i = (M // bm) - 1
  next_j = (N // bn) - 1
  prefetch_i = jnp.zeros_like(block_mask)
  prefetch_j = jnp.zeros_like(block_mask)
  for i in range(M // bm, -1, -1):
    for j in range(N // bn, -1, -1):
      mask_block = mask[i * bm :(i + 1) * bm,
                        j * bn :(j + 1) * bn]
      is_nonzero = jnp.any(mask_block)
      if is_nonzero:
        try:
          type_index = mask_types_finder.index(str(mask_block))
        except ValueError:
          type_index = len(mask_types_finder)
          mask_types_finder.append(str(mask_block))
          mask_data.append(mask_block)
        next_mask_type_idx = type_index
        next_i = i
        next_j = j
      else:
        type_index = -1
      block_mask = block_mask.at[i, j].set(is_nonzero)
      prefetch_mask = prefetch_mask.at[i, j].set(next_mask_type_idx)
      prefetch_i = prefetch_i.at[i, j].set(next_i)
      prefetch_j = prefetch_j.at[i, j].set(next_j)
  return block_mask, prefetch_mask, prefetch_i, prefetch_j, jnp.stack(mask_data)
```

+++ {"id": "w4b7ckKq67Xw"}

커널의 구조는 이전 튜토리얼에서 다룬 표준 행렬 곱셈 커널과 같은 그리드 패턴을 따르며, `N`, `M`, `K` 차원에 대한 루프 3개로 이루어집니다. 커널 안에서는 먼저 `block_mask`를 확인해 현재 출력 블록의 마스크가 모두 0인지 알아봅니다. 마스크가 모두 0이면 계산을 건너뛰고 다음 블록으로 넘어갈 수 있습니다. 그렇지 않으면 행렬 곱셈을 계산한 다음 결과에 마스크를 적용해야 합니다.

```{code-cell}
---
executionInfo:
  elapsed: 5374
  status: ok
  timestamp: 1725919713252
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: 4YQ9OmbTCSjT
outputId: 2d752609-34f2-4059-e8ba-4d80afe8cb26
---
M = N = K = 16384
blk_M = blk_N = 512
blk_K = 1024

def sparse_mask_matmul(
    block_mask_ref, prefetch_mask, prefetch_i, prefetch_j, # 스칼라 프리페치 입력.
    x_ref, y_ref, mask_ref, o_ref,  # 커널 입력.
    accum_scratch
    ):
  del prefetch_mask, prefetch_i, prefetch_j
  i, j, k = pl.program_id(0), pl.program_id(1), pl.program_id(2)
  should_compute = block_mask_ref[i, j] != 0
  @pl.when(k == 0)
  def _():
    o_ref[...] = jnp.zeros_like(o_ref)
    accum_scratch[...] = jnp.zeros_like(accum_scratch[...])

  # 마스크가 0이 아닌 블록에 대해서만 출력을 계산합니다.
  # 그렇지 않으면 계산을 통째로 건너뜁니다.
  @pl.when(should_compute)
  def _():
    result = jnp.dot(x_ref[...], y_ref[...], preferred_element_type=jnp.float32)
    accum_scratch[...] += result
    @pl.when(k == pl.num_programs(2) - 1)
    def _():
      o_ref[...] = (mask_ref[0, ...] * accum_scratch[...]).astype(o_ref.dtype)

X = jax.random.normal(jax.random.key(0), shape=(M, K), dtype=jnp.bfloat16)
Y = jax.random.normal(jax.random.key(1), shape=(K, N), dtype=jnp.bfloat16)
mask = jnp.ones((M, N), dtype=jnp.int32)
mask = jnp.tril(mask)
block_mask, prefetch_mask, prefetch_i, prefetch_j, sparse_mask_data = sparsify_mask(mask, (blk_M, blk_N))

def x_map(i, j, k, block_mask, prefetch_mask, prefetch_i, prefetch_j):
  del prefetch_mask, prefetch_j
  # 마스크가 0이면 k 인덱스를 0으로 만들어, 건너뛸 블록에 대해
  # 안쪽 루프에서 새 블록을 계속 가져오는 일을 피합니다.
  k_fetch = (block_mask[i, j] != 0) * k
  return (prefetch_i[i, j], k_fetch)

def y_map(i, j, k, block_mask, prefetch_mask, prefetch_i, prefetch_j):
  del prefetch_mask, prefetch_i
  k_fetch = (block_mask[i, j] != 0) * k
  return (k_fetch, prefetch_j[i, j])

def mask_map(i, j, k, block_mask, prefetch_mask, *_):
  del k, block_mask
  return (prefetch_mask[i, j], 0, 0)

def o_map(i, j, k, *_):
  del k
  return (i, j)

grid_spec = pltpu.PrefetchScalarGridSpec(
    num_scalar_prefetch=4,
    grid=(M // blk_M, N // blk_N, K // blk_K),
    in_specs=[pl.BlockSpec((blk_M, blk_K), x_map),
              pl.BlockSpec((blk_K, blk_N), y_map),
              pl.BlockSpec((1, blk_M, blk_N), mask_map)],
    out_specs=pl.BlockSpec((blk_M, blk_N), o_map),
    scratch_shapes=[pltpu.VMEM((blk_M, blk_N), dtype=jnp.float32)]
)
kernel = pl.pallas_call(
  sparse_mask_matmul,
  grid_spec=grid_spec,
  out_shape=jax.ShapeDtypeStruct((M, N), jnp.bfloat16),
)
args = (block_mask, prefetch_mask, prefetch_i, prefetch_j, X, Y, sparse_mask_data)
result = kernel(*args)

ref = mask * (X @ Y)
diff = jnp.abs(ref - result)
print('mean |result - ref|:', jnp.mean(diff))
```

+++ {"id": "uutNGgjZGGhB"}

이제 단순한 밀집 구현과 성능을 비교해 봅시다. TPU v5e에서 희소 커널은 약 1.8배의 속도 향상을 달성합니다. 하삼각 마스크를 사용해 가능한 출력의 절반만 방문할 때 이론적으로 얻을 수 있는 최선은 2배입니다.

입력이 커질수록 성능은 대체로 이론적 최고치에 가까워질 것으로 예상됩니다. 이론적 성능에 정확히 도달하지 못하는 주된 이유 몇 가지는 다음과 같습니다:
- 대각선에 걸친 블록에는 0과 1이 섞여 있고, 이렇게 섞인 블록은 전체를 계산해야 하므로 건너뛰는 계산은 절반에 조금 못 미칩니다. 입력이 커지면 섞인 블록으로 인한 오버헤드가 전체 계산에서 차지하는 비중이 작아집니다.
- 입력이 커질수록 파이프라인 버블이 전체 실행 시간에서 차지하는 비율도 줄어듭니다.

```{code-cell}
---
executionInfo:
  elapsed: 8877
  status: ok
  timestamp: 1725917397452
  user:
    displayName: Justin Fu
    userId: '17543197034567316452'
  user_tz: 420
id: MAT9JjGNvsx8
outputId: a32d56fb-a71b-4007-c6a5-e5270dcaa6cf
---
n_trials = 100

pallas_impl = lambda *args: kernel(*args)
time = benchmark(pallas_impl, n_trials)(block_mask, prefetch_mask, prefetch_i, prefetch_j, X, Y, sparse_mask_data)
print("Sparse Kernel: %.3f ms (avg over %d trials)" % (time * 1000, n_trials))

ref_impl = jax.jit(lambda mask, x, y: mask * (x @ y))
time = benchmark(ref_impl, n_trials)(mask, X, Y)
print("Reference: %.3f ms (avg over %d trials)" % (time * 1000, n_trials))
```
