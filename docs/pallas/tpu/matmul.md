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

+++ {"id": "-z6pOJwvn-_j"}

# 행렬 곱셈

이 가이드에서는 Pallas(`pl.kernel`과 `pltpu.emit_pipeline`)를 사용해 행렬 곱셈 루틴을 작성합니다. 또한 TPU에서 matmul 성능을 어떻게 생각해야 하는지, 그리고 연산을 융합할 수 있도록 matmul 커널을 템플릿화하는 방법도 살펴봅니다.

```{code-cell} ipython3
:id: ejAVO6ikUUuF

#@title Imports
import functools
from typing import Callable

import jax
from jax import pallas as pl
from jax.pallas import tpu as pltpu
from jax import random
import jax.numpy as jnp
import numpy as np
```

+++ {"id": "58plJlycoPmT"}

## 배경

행렬 곱셈은 현대 딥러닝과 언어 모델링의 중심에 있는 기본적인 선형대수 연산입니다. TPU와 GPU 같은 특화된 가속기에는 모두 빠른 행렬 곱셈을 위한 전용 유닛이 있으므로, 이를 활용해 matmul을 가능한 한 빠르게 만들고자 합니다.

TPU를 행렬 곱셈에 효과적으로 활용하려면 블록 행렬 곱셈, 타일링, 파이프라이닝이라는 몇 가지 배경 개념을 알아야 합니다.

### 블록 행렬 곱셈

`(m, k)` 배열과 `(k, n)` 배열을 일반적으로 곱하는 `matmul(x, y)`를 구현하고 싶은데, 한 가지 조건이 있다고 합시다. 작은 행렬(가령 `m, k, n <= 256`)을 곱하는 프리미티브 `matmul_small`만 사용할 수 있습니다. 어떻게 하면 될까요?

행렬 곱셈에는 좋은 성질이 하나 있습니다. 출력의 각 블록을 입력의 행 블록과 열 블록을 곱한 여러 작은 행렬 곱셈의 합으로 표현할 수 있다는 점입니다.
형식적으로 쓰면, 입력 배열 $x \in \mathbb{R}^{m \times k}$, $y \in \mathbb{R}^{k \times n}$와 출력 $z \in \mathbb{R}^{m \times n}$이 있을 때, 각 차원을 따라 크기가 $b_m, b_k, b_n$인 블록으로 분해합니다.

예를 들어 $x$는 다음과 같이 분해됩니다:

$$
\begin{bmatrix}
x_{0, 0} & \cdots & x_{0, i_k} \\
x_{1, 0} & \cdots & x_{1, i_k} \\
\vdots & \ddots & \vdots \\
x_{i_m, 0} & \cdots & x_{i_m, i_k} \\
\end{bmatrix}
$$

여기서 $x_{ik} \in \mathbb{R}^{b_m \times b_k}$입니다. ($y$와 $z$도 비슷하게 분해할 수 있습니다.)

특정 출력 블록 $z_{ij}$는 다음과 같이 계산할 수 있습니다:

$$
z_{ij} = \sum_k x_{ik} y_{kj}
$$

따라서 각 출력 블록 $z_{ij}$는 여러 작은 블록 행렬 곱셈 $x_{ik} y_{kj}$의 합입니다. 이 알고리즘을 NumPy로 구현하면 다음과 같습니다:

```{code-cell} ipython3
:id: PACqDMtQrMOL

def matmul_small(x: np.ndarray, y: np.ndarray) -> np.ndarray:
  m, k, n = x.shape[0], x.shape[1], y.shape[1]
  assert m <= 256
  assert k <= 256
  assert n <= 256
  return np.matmul(x, y)

def block_matmul(
    x: np.ndarray,
    y: np.ndarray,
    *,
    bm: int = 256,
    bk: int = 256,
    bn: int = 256,
) -> np.ndarray:
  m, k = x.shape
  _, n = y.shape

  z = np.zeros((m, n), dtype=x.dtype)
  for m_i in range(m // bm):
    for n_i in range(n // bn):
      for k_i in range(k // bk):
        m_slice = slice(m_i * bm, (m_i + 1) * bm)
        k_slice = slice(k_i * bk, (k_i + 1) * bk)
        n_slice = slice(n_i * bn, (n_i + 1) * bn)
        x_block = x[m_slice, k_slice]
        y_block = y[k_slice, n_slice]
        z[m_slice, n_slice] += matmul_small(x_block, y_block)
  return z
```

+++ {"id": "TP49TV6q8so9"}

이제 `block_matmul` 함수는 256보다 큰 입력에서도 동작합니다(단, 입력 차원이 256으로 나누어떨어진다고 가정합니다).

```{code-cell} ipython3
:id: 2SZFnWnurzEC

m, k, n = 4096, 4096, 4096
x = np.random.uniform(size=(m, k)).astype(np.float32)
y = np.random.uniform(size=(k, n)).astype(np.float32)
np.testing.assert_allclose(x @ y, block_matmul(x, y), atol=1e-6, rtol=1e-6)
```

+++ {"id": "GXtjEtEhtARN"}

`block_matmul`은 크기가 `(bm, bn)`인 각 출력 청크를 여러 `(bm, bk) x (bk, bn)` 크기의 행렬 곱셈을 누적해 계산할 수 있다는 점을 이용해, 하나의 행렬 곱셈을 여러 작은 행렬 곱셈으로 분해합니다.

TPU와 GPU도 바로 이런 방식으로 matmul을 수행합니다! 둘 다 `matmul_small`과 비슷한 작은 행렬 곱셈을 하드웨어에서 기본으로 지원하므로, 더 큰 행렬 곱셈에서 이 하드웨어를 활용하려면 `block_matmul`식 분해를 적용하면 됩니다.

+++ {"id": "a0ESFoX1ID0z"}

### 타일링과 파이프라이닝

[이전 가이드](pipelining)에서는 Pallas에서 계산을 타일로 나누고 파이프라이닝하는 방식을 다루었습니다. 연산 유닛이 메모리 전송 때문에 멈추지 않고 항상 일하게 하려면, 커널의 다음 반복에 필요한 메모리 전송을 현재 반복과 겹쳐서 수행합니다.

Pallas에서는 이를 `pltpu.emit_pipeline`으로 수행합니다. 블록 행렬 곱셈 알고리즘에는 이미 중첩 for 루프가 있다는 점에 주목하세요. Pallas에서는 이 루프를 `grid`로 지정하고, 블록 행렬 곱셈의 슬라이스는 `BlockSpec`으로 지정합니다.

+++ {"id": "FvYoyqlyIqo6"}

## 첫 번째 행렬 곱셈 커널

+++ {"id": "umKZAlSvIt7x"}

지금까지의 내용을 모두 합치면, 메모리 전송과 계산을 파이프라이닝하는 블록 행렬 곱셈 커널을 다음과 같이 구현할 수 있습니다. NumPy 코드의 3중 루프에 해당하는 3차원 그리드를 만듭니다. MXU는 작은 블록만 곱할 수 있지만, 더 큰 블록은 Pallas가 자동으로 타일로 나누어 MXU에서 처리합니다.

그리드의 마지막 차원은 행렬 곱셈의 축약(contraction) 차원에 해당하며, 값을 누적해 나가는 리덕션(reduction) 차원입니다. 따라서 `k` 차원의 첫 스텝(`step.index[2] == 0`)에서 누적기를 반드시 초기화해야 합니다.

```{code-cell} ipython3
:id: 75FBANKFbmQ5

def matmul_body(step: pltpu.PipelineStep, x_vmem_ref, y_vmem_ref, z_vmem_ref):
  @pl.when(step.index[2] == 0)
  def _():
    z_vmem_ref[...] = jnp.zeros_like(z_vmem_ref)

  z_vmem_ref[...] += x_vmem_ref[...] @ y_vmem_ref[...]

def matmul(
    x: jax.Array,
    y: jax.Array,
    *,
    bm: int = 128,
    bk: int = 128,
    bn: int = 128,
):
  m, k = x.shape
  _, n = y.shape
  mesh = pltpu.TensorCoreMesh(axis_name='core')

  @pl.kernel(out_type=jax.ShapeDtypeStruct((m, n), x.dtype), mesh=mesh)
  def kernel(x_hbm_ref, y_hbm_ref, z_hbm_ref):
    pltpu.emit_pipeline(
        matmul_body,
        grid=(m // bm, n // bn, k // bk),
        in_specs=[
            pl.BlockSpec((bm, bk), lambda i, j, k_idx: (i, k_idx)),
            pl.BlockSpec((bk, bn), lambda i, j, k_idx: (k_idx, j)),
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, k_idx: (i, j)),
        core_axis_name='core',
        dimension_semantics=('parallel', 'parallel', 'arbitrary'),
        _explicit_indices=True,
    )(x_hbm_ref, y_hbm_ref, z_hbm_ref)

  return kernel(x, y)
```

```{code-cell} ipython3
:id: 0e8qTsimccGV

m, k, n = 4096, 4096, 4096
k1, k2 = random.split(random.key(0), 2)
x = random.normal(k1, (m, k), dtype=jnp.float32)
y = random.normal(k2, (k, n), dtype=jnp.float32)
np.testing.assert_allclose(x @ y, matmul(x, y), atol=1e-2, rtol=1e-2)
```

+++ {"id": "DycJX_-PJnnB"}

## 행렬 곱셈의 성능

행렬 곱셈의 성능을 어떻게 분석할지 생각해 봅시다. matmul 성능을 따질 때는 보통 부동소수점 연산의 총 횟수(FLOPs)와 메모리 대역폭 사용량이라는 두 가지에 관심을 둡니다. [TPU와 파이프라이닝 가이드](pipelining)에서 보았듯이, TPU(그리고 일반적인 ML 가속기)의 효율적인 연산 유닛을 사용하려면 입력을 HBM에서 연산 유닛에 더 가까운 VMEM으로 복사해야 합니다. HBM과 주고받는 이 복사에는 시간이 걸리며, 효율적인 커널이라면 이런 전송을 기다리기보다 실제로 계산하는 데 대부분의 시간을 써야 합니다. 메모리 대역폭은 이 데이터 전송의 속도를 나타냅니다.

> 짧은 참고 사항: 이 가이드에서는 부동소수점 연산을 다루는데, FLOPs와 FLOP/s를 구분해 두고자 합니다. "FLOPs"는 "부동소수점 연산", 즉 연산의 횟수를 뜻합니다. "FLOP/s"는 "*초당* 부동소수점 연산", 즉 부동소수점 연산을 수행하는 *속도*를 뜻합니다.

`(m, k) x (k, n)` 행렬 곱셈의 FLOPs는 (대략) `2 * m * k * n`입니다. (엄밀하게는 `n * m * (2k - 1)`이지만, `k`가 충분히 크면 이 근사로 충분합니다.)

행렬 곱셈의 최소 메모리 대역폭 사용량은 (float32를 가정할 때) 입력의 전체 크기(VMEM으로 복사)에 출력의 크기(HBM으로 복사)를 더한 값입니다. 따라서 최소 대역폭 사용량은 `(m * k + k * n + m * n) * 4 bytes/float32`입니다. 입력을 여러 번 다시 읽으면 메모리 사용량이 이보다 커질 수 있으며, 실제로 그런 경우가 많습니다.

한 가지 눈여겨볼 점은 matmul의 FLOPs가 입력 크기의 세제곱에 비례하는 반면, 최소 대역폭 사용량은 입력 크기의 제곱에 비례한다는 것입니다. 직관적으로 말하면 FLOPs가 대역폭 사용량보다 빠르게 증가하므로, matmul이 클수록 복사에 비해 계산의 비중이 커집니다.

```{code-cell} ipython3
:id: HZwmYZ61QZ5L
:outputId: 18505741-9254-4738-ec64-1660f6733d77

def matmul_flops(m: int, k: int, n: int):
  return 2 * m * k * n

def matmul_membw(m: int, k: int, n: int, dtype: jnp.dtype):
  return (m * k + k * n + m * n) * np.dtype(dtype).itemsize

print(matmul_flops(1024, 1024, 1024))
print(matmul_membw(1024, 1024, 1024, jnp.float32))
```

+++ {"id": "agCtb2GMQazl"}

이제 행렬 곱셈의 총 FLOPs와 (최소) 메모리 대역폭 사용량을 계산할 수 있으니, 실제 TPU가 어느 정도까지 감당할 수 있는지 살펴봅시다.

이 노트북은 TPU v5e 칩에서 실행했으므로 v5e의 수치를 사용합니다(직접 이 노트북을 실행한다면 수치가 다를 수 있습니다). TPU v5e는 [197 TFLOP/s의 bf16/f32 계산 성능과 819 GB/s의 메모리 대역폭](https://cloud.google.com/tpu/docs/system-architecture-tpu-vm#tpu_v5e)을 갖추고 있습니다. 두 수치의 비율(연산 집약도, arithmetic intensity라고 합니다)을 보면, IO가 병목이 되기 전까지 "FLOPs / 메모리 대역폭 사용량" 비율이 얼마나 낮아져도 되는지 그 한계를 알 수 있습니다(TPU v5e에서는 약 240 FLOPs/byte).

```{code-cell} ipython3
:id: WUydNX2-K6Oy

v5e_flops = 197e12
v5e_membw = 819e9
v5e_op_intensity = v5e_flops / v5e_membw  # ~240.5
```

+++ {"id": "UjQIWq-9RJue"}

대략 이 수치에 따르면 matmul의 FLOPs를 처리하는 데 `2 * m * k * n / (197 TFLOP/s)`초, VMEM과 주고받는 복사에 `(m*k + k*n + m*n) * 4 bytes / 819GB/s`초가 걸립니다.

```{code-cell} ipython3
:id: PiYobLc-RQSB

def matmul_flops_intensity(m: int, k: int, n: int, dtype: jnp.dtype):
  flops = matmul_flops(m, k, n)
  membw = matmul_membw(m, k, n, dtype)
  return flops / membw
```

+++ {"id": "q1y6dP00Sv9S"}

이 기본적인 계산으로 MXU를 얼마나 효율적으로 사용할 수 있을지 대략 알 수 있습니다. matmul의 연산 집약도가 칩의 성능 비율보다 낮으면 계산은 *메모리 바운드(memory bound)* 상태가 됩니다. 즉, 값이 전송되기를 기다리는 동안 연산 유닛이 놀게 됩니다. matmul의 연산 집약도가 칩의 성능 비율보다 높으면 *계산 바운드(compute bound)* 상태가 됩니다.

matmul의 FLOPs는 입력 크기의 세제곱에, 메모리 대역폭 사용량은 제곱에 비례하므로 크기가 커질수록 계산 바운드가 되리라 예상할 수 있습니다. 하지만 그 전환점이 어디인지가 정말 중요합니다! 가령 `(1024, 1024) x (1024, 1024)` float32 행렬 곱셈을 수행한다고 해 봅시다.

```{code-cell} ipython3
:id: NMcretZoTPjj
:outputId: 1a03e351-abcf-48d4-f81d-b8fcbe056619

print(f"{matmul_flops_intensity(1024, 1024, 1024, jnp.float32)} flops/byte")
```

+++ {"id": "U0CZSKwdTbqE"}

이 matmul의 연산 집약도는 칩이 감당할 수 있는 수준보다 낮습니다. 좋지 않은 상황입니다! 이런 유형의 행렬 곱셈은 메모리 바운드가 될 가능성이 높습니다. 그렇다면 입력과 출력이 더 크면 어떨까요? matmul이 충분히 커지면 어느 시점에 메모리 바운드에서 계산 바운드로 넘어갑니다. 예를 들어 `m = k = n`인 matmul이라면 (TPU v5e에서) `2m**3 / 12m**2 > 240`일 때, 즉 `m = k = n > 1440`일 때 전환됩니다.

+++ {"id": "iw4c_CZIdSeV"}

### `bfloat16` 행렬 곱셈

+++ {"id": "7tACYDKIT3lq"}

TPU에서 행렬 곱셈이 더 쉽게 계산 바운드가 되도록 입력과 출력에 더 작은 dtype을 사용할 수도 있습니다. 앞의 예제에서는 `float32` 입력과 출력을 사용했지만, TPU v5e는 행렬 곱셈에 `bfloat16` 데이터 타입(16비트 부동소수점 형식으로, `bf16`이라고도 합니다)도 지원합니다. TPU v5e에서 FLOP/s는 그대로이면서 *메모리 대역폭 사용량은 절반으로 줄어듭니다*. 덕분에 더 작은 행렬에서도 훨씬 쉽게 계산 바운드가 됩니다. 1024 x 1024 x 1024 `bf16` 행렬 곱셈의 연산 집약도를 확인해 봅시다:

```{code-cell} ipython3
:id: mcuLdyDoTmnO
:outputId: 10c3dcf0-7421-49f5-a38e-e5772d791bc2

print(f"{matmul_flops_intensity(1024, 1024, 1024, jnp.bfloat16)} flops/byte")
```

+++ {"id": "XPPil1YSTn9Z"}

이제 계산 바운드인 matmul이 되었습니다!

행렬 곱셈 커널에 `bf16` 지원을 추가해 봅시다.

MXU의 네이티브 `bf16` matmul 루틴은 두 개의 `bf16` 입력 행렬을 받아 `f32`로 누적합니다. 이 루틴을 사용하려면 `jnp.dot`에 `preferred_element_type=jnp.float32`를 전달합니다. `pl.kernel`에 `scratch_types=[pltpu.VMEM((bm, bn), jnp.float32)]`를 지정해 계속 유지되는 `f32` 누적기 `Ref`를 VMEM에 할당하고, 리덕션 루프의 마지막 스텝(`step.index[2] == nsteps - 1`)에서 최종 결과를 `bf16`으로 다운캐스트한 다음 HBM에 씁니다. 이렇게 하면 `bf16`의 메모리 대역폭 절감 효과를 유지하면서 누적은 `f32` 정밀도로 수행할 수 있습니다.

```{code-cell} ipython3
:id: tyMcZtA6dWDP

@jax.jit(static_argnames=['bm', 'bk', 'bn'])
def matmul(
    x: jax.Array,
    y: jax.Array,
    *,
    bm: int = 128,
    bk: int = 128,
    bn: int = 128,
):
  m, k = x.shape
  _, n = y.shape
  nsteps = k // bk
  mesh = pltpu.TensorCoreMesh(axis_name='core')

  @pl.kernel(
      out_type=jax.ShapeDtypeStruct((m, n), x.dtype),
      mesh=mesh,
      scratch_types=[pltpu.VMEM((bm, bn), jnp.float32)],
  )
  def kernel(x_hbm_ref, y_hbm_ref, z_hbm_ref, acc_ref):
    def body(step: pltpu.PipelineStep, x_ref, y_ref, z_ref):
      k_step = step.index[2]

      @pl.when(k_step == 0)
      def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

      acc_ref[...] += jnp.dot(
          x_ref[...], y_ref[...], preferred_element_type=jnp.float32
      )

      @pl.when(k_step == nsteps - 1)
      def _():
        z_ref[...] = acc_ref[...].astype(z_ref.dtype)

    pltpu.emit_pipeline(
        body,
        grid=(m // bm, n // bn, nsteps),
        in_specs=[
            pl.BlockSpec((bm, bk), lambda i, j, k_idx: (i, k_idx)),
            pl.BlockSpec((bk, bn), lambda i, j, k_idx: (k_idx, j)),
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, k_idx: (i, j)),
        core_axis_name='core',
        dimension_semantics=('parallel', 'parallel', 'arbitrary'),
        _explicit_indices=True,
    )(x_hbm_ref, y_hbm_ref, z_hbm_ref)

  return kernel(x, y)
```

```{code-cell} ipython3
:id: G3uHKEabVXep

m, k, n = 4096, 4096, 4096
k1, k2 = random.split(random.key(0), 2)
x = random.normal(k1, (m, k), dtype=jnp.bfloat16)
y = random.normal(k2, (k, n), dtype=jnp.bfloat16)
np.testing.assert_allclose(
    (x @ y).astype(jnp.float32),
    matmul(x, y).astype(jnp.float32),
    atol=1e-1,
    rtol=1e-2,
)
```

+++ {"id": "fBL1NwXzVlWa"}

## 파이프라이닝된 커널의 성능

앞에서 살펴본 FLOPs와 메모리 사용량에 대한 분석은 큰 단위, 즉 전체 행렬 곱셈의 크기를 볼 때 적용됩니다. 하지만 실제로는 블록 행렬 곱셈의 실행을 파이프라이닝하고 있다는 점을 기억하세요. 즉, 더 작은 블록으로 행렬 곱셈을 수행하는 루프가 있습니다.

이는 전체 FLOPs와 메모리 대역폭 사용량이 아니라, 개별 커널 인스턴스 각각의 FLOPs와 메모리 대역폭 사용량이 실제로 중요하다는 뜻입니다.

게다가 matmul 연산을 타일로 나누면 같은 값을 메모리에서 여러 번 읽을 수도 있습니다.
구체적으로 커널의 첫 번째 피연산자에 필요한 메모리 대역폭은 `(bm * bk)`이고, 여기에 그리드 차원들을 곱해야 하므로 `(bm * bk) * m // bm * n // bn * k // bk = m * k * n // bn`이 됩니다.
두 번째 피연산자도 마찬가지로 계산하면 총 대역폭 사용량은 `(m * k * n // bn + k * n * m // bm + m * n) * element_size`입니다.

따라서 블록 크기 `bm`, `bk`, `bn`은 성능에 매우 중요합니다.
세상에서 가장 큰 행렬을 다루더라도 `bm`, `bk`, `bn`을 아주 작게 잡으면 메모리 바운드가 됩니다. 커널을 호출할 때마다 백그라운드에서 일어나는 메모리 전송을 감출 만큼 FLOPs가 충분하지 않기 때문입니다.

그러므로 직관적인 원칙은 이렇습니다. 계산 바운드로 만들려면 블록을 가능한 한 크게 잡으세요! 여기에는 두 가지 주요 제약이 있습니다:

1. VMEM 사용량: 블록이 클수록 VMEM을 더 많이 사용합니다. 블록이 충분히 커지면 VMEM이 부족해집니다.
2. 파이프라인 버블: 행렬 크기에 비해 블록이 클수록 파이프라인의 루프 반복 횟수가 줄어듭니다. 그러면 전체 파이프라인에서 시작과 끝에 생기는 버블의 비중이 커지는데, 이 오버헤드는 무시하기 어려울 수 있습니다.

Pallas에서 좋은 행렬 곱셈 성능을 얻는 일은 결국 이 최적화 문제의 균형을 맞추는 좋은 블록 크기를 고르는 문제로 귀결됩니다. 실제로는 많은 후보 블록 크기를 훑어 가며 커널을 프로파일링하고 그중 가장 좋은 것을 고르는 경우가 많습니다.

여기서는 아주 간단한 시간 측정 실험을 해 봅시다. `timeit`을 사용해 각 커널을 실행하는 데 걸리는 시간을 측정합니다. `timeit`으로는 Python 디스패치와 기타 오버헤드까지 함께 측정되므로, 이 값은 커널의 실제 실행 시간에 대한 상한이라는 점에 유의하세요. 이렇게 얻은 FLOP/s를 계산하고 칩이 제공하는 성능과 비교해 활용률을 백분율로 구합니다. 직관이 맞는지 확인하기 위해 적당한 블록 크기를 몇 가지 사용하겠습니다.

```{code-cell} ipython3
:id: RjU3sSTUWzIk
:outputId: 02b5793e-1ff3-41f4-ab45-4cf1393885ba

import timeit

def benchmark(f, ntrials: int = 100):
  def run(*args, **kwargs):
    # 먼저 함수를 컴파일합니다
    jax.block_until_ready(f(*args, **kwargs))
    # 함수의 실행 시간을 측정합니다
    result = timeit.timeit(lambda: jax.block_until_ready(f(*args, **kwargs)),
                           number=ntrials)
    time = result / ntrials
    # print(f"Time: {time}")
    return time
  return run

def analyze_matmul(m: int, k: int, n: int, dtype: np.dtype,
                   mm_func):
  x = jnp.ones((m, k), dtype=dtype)
  y = jnp.ones((k, n), dtype=dtype)
  time = benchmark(mm_func)(x, y)
  print(f"----- {m} x {k} x {n} -----")
  print("Matmul time: ", time)
  mm_flops = matmul_flops(m, k, n) / time
  print("Matmul FLOP/s: ", mm_flops)
  print(f"FLOP/s utilization: {mm_flops / v5e_flops * 100:.4f}%")
  print()

print("================bm=128, bk=128, bn=128===================")
mm = functools.partial(matmul, bm=128, bk=128, bn=128)
analyze_matmul(1024, 1024, 1024, jnp.bfloat16, mm)
analyze_matmul(4096, 4096, 4096, jnp.bfloat16, mm)
analyze_matmul(8192, 8192, 8192, jnp.bfloat16, mm)

print("================bm=512, bk=1024, bn=1024===================")
mm = functools.partial(matmul, bm=512, bk=1024, bn=1024)
analyze_matmul(1024, 1024, 1024, jnp.bfloat16, mm)
analyze_matmul(4096, 4096, 4096, jnp.bfloat16, mm)
analyze_matmul(8192, 8192, 8192, jnp.bfloat16, mm)
```

+++ {"id": "mg1GMqcVan70"}

블록 크기를 키우면 큰 도움이 됩니다! 큰 matmul에서는 꽤 좋은 활용률(80~90%)을 얻지만, 가장 작은 matmul에서는 좋은 성능을 내기가 꽤 어려워 보입니다.

이를 XLA의 matmul과 비교해 봅시다. XLA는 matmul 생성에 *매우* 뛰어나므로 Pallas가 XLA보다 나으리라고 기대하지는 않지만, 비슷한 수준에는 이르기를 바랍니다.
블록 크기를 더 세심하게 튜닝하면(향후 과제로 남겨 둡니다) XLA의 성능에도 도달할 수 있습니다.

```{code-cell} ipython3
:id: OpU7I7BNXQYg
:outputId: 28c2c3cf-759e-465c-f969-0e2c9607b8a5

print("================ XLA matmul ===================")
mm = jnp.matmul
analyze_matmul(1024, 1024, 1024, jnp.bfloat16, mm)
analyze_matmul(4096, 4096, 4096, jnp.bfloat16, mm)
analyze_matmul(8192, 8192, 8192, jnp.bfloat16, mm)
```

+++ {"id": "L-KUG3lha-jm"}

아주 기본적인 튜닝만으로도 Pallas는 XLA의 성능 수치에 꽤 가까워집니다! 더 많은 블록 크기를 시도해 보면 격차를 완전히 없앨 수 있을 것으로 기대합니다.

+++ {"id": "nbdHMJRObnZa"}

## 행렬 곱셈 템플릿화하기

+++ {"id": "qSfcMwtDg7Vn"}

이제 기본적인 행렬 곱셈 커널이 있으니, 여기에 다른 연산을 융합해 봅시다.

### 우변 전치 융합

가장 먼저 흔히 하는 일은 전치를 융합하는 것입니다. 무슨 뜻일까요? `x @ y` 대신 `x @ y.T`를 계산하고 싶다고 합시다. 단순하게는 먼저 `y.T`를 계산한 다음 효율적인 행렬 곱셈 커널에 전달하면 됩니다. 하지만 `y.T` 연산 자체도 공짜가 아닙니다. `O(n^2)`의 데이터를 복사해야 하기 때문입니다. 이상적으로는 하나의 커널에서 행렬 곱셈을 수행*하는 동시에* 전치를 계산할 수 있습니다. 즉, 전치를 matmul에 "융합"하는 것입니다.

가속기는 RHS(우변) 전치를 융합한 네이티브 행렬 곱셈 루틴을 지원하는 경우가 많습니다. 예를 들어 TPU v5e의 MXU에서는 작은 배열에 대해 `x @ y.T`를 수행할 수 있습니다. 이 루틴은 `jax.lax.dot_general`로 호출할 수 있으며, 전치와 matmul을 따로 수행하는 것보다 효율적입니다.

```{code-cell} ipython3
:id: 1_6S_QnMbHAQ

@jax.jit(static_argnames=['bm', 'bk', 'bn', 'transpose_rhs'])
def matmul(
    x: jax.Array,
    y: jax.Array,
    *,
    bm: int = 128,
    bk: int = 128,
    bn: int = 128,
    transpose_rhs: bool = False,
):
  m, k = x.shape
  if transpose_rhs:
    y = y.swapaxes(0, 1)
    n, _ = y.shape
    y_block_spec = pl.BlockSpec((bn, bk), lambda i, j, k_idx: (j, k_idx))
    dims = ((1,), (1,)), ((), ())
  else:
    _, n = y.shape
    y_block_spec = pl.BlockSpec((bk, bn), lambda i, j, k_idx: (k_idx, j))
    dims = ((1,), (0,)), ((), ())

  nsteps = k // bk
  mesh = pltpu.TensorCoreMesh(axis_name='core')

  @pl.kernel(
      out_type=jax.ShapeDtypeStruct((m, n), x.dtype),
      mesh=mesh,
      scratch_types=[pltpu.VMEM((bm, bn), jnp.float32)],
  )
  def kernel(x_hbm_ref, y_hbm_ref, z_hbm_ref, acc_ref):
    def body(step: pltpu.PipelineStep, x_ref, y_ref, z_ref):
      k_step = step.index[2]

      @pl.when(k_step == 0)
      def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

      # dot_general은 (contraction_dims, batch_dims) 형태의 데이터 구조를 받습니다.
      # contraction_dims는 matmul에서 축약되는 LHS와 RHS의 차원이고,
      # batch_dims는 루프를 돌며 처리하는 차원입니다.
      acc_ref[...] += jax.lax.dot_general(
          x_ref[...], y_ref[...], dims, preferred_element_type=jnp.float32
      )

      @pl.when(k_step == nsteps - 1)
      def _():
        z_ref[...] = acc_ref[...].astype(z_ref.dtype)

    pltpu.emit_pipeline(
        body,
        grid=(m // bm, n // bn, nsteps),
        in_specs=[
            pl.BlockSpec((bm, bk), lambda i, j, k_idx: (i, k_idx)),
            y_block_spec,
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, k_idx: (i, j)),
        core_axis_name='core',
        dimension_semantics=('parallel', 'parallel', 'arbitrary'),
        _explicit_indices=True,
    )(x_hbm_ref, y_hbm_ref, z_hbm_ref)

  return kernel(x, y)
```

+++ {"id": "eSmPJHSchuGX"}

`matmul` 함수 안에서 전치를 수행합니다(`y = y.swapaxes(0, 1)`). JIT 컴파일된 JAX 계산 안에서 차원 순서는 물리적인 것이 아니라 순전히 *논리적인* 것이므로, 차원을 재배열한다고 해서 물리적 레이아웃이 달라지지는 않기 때문입니다. 하지만 배열을 `pl.kernel`에 전달할 때 Pallas는 major에서 minor로 이어지는 차원 순서 제약을 강제합니다. `matmul` 함수 안에서 `y`를 전치함으로써, `y`가 일반적인 `(k, n)` 대신 전치된 레이아웃 `(n, k)`이기를 요청하는 것입니다. 다만 사용자는 여전히 (논리적으로) `(k, n)` 차원의 배열을 전달합니다.

참고: 전치를 벤치마크하려면 커널에 전달할 때 `y`가 이미 물리적으로 전치된 레이아웃이어야 레이아웃 변경 시간이 측정에 포함되지 않습니다. `matmul`은 논리적으로 `(k, n)` 차원 순서를 기대하므로, 래퍼 함수에서는 이를 `matmul`에 전달하기 전에 (논리적으로) 다시 `(k, n)`으로 전치합니다.

```{code-cell} ipython3
:id: AcBMHhKLhkDp
:outputId: 48f2f70b-c94d-44eb-c781-871c36cf457f

def analyze_matmul(m: int, k: int, n: int, dtype: np.dtype,
                   mm_func, transpose_rhs: bool = False):
  x = jnp.ones((m, k), dtype=dtype)
  if transpose_rhs:
    y = jnp.ones((n, k), dtype=dtype)
    @jax.jit
    def _wrapper(x, y):
      y = y.swapaxes(0, 1)
      return mm_func(x, y, transpose_rhs=True)
  else:
    y = jnp.ones((k, n), dtype=dtype)
    _wrapper = mm_func
  time = benchmark(_wrapper)(x, y)
  print(f"----- {m} x {k} x {n} -----")
  print("Matmul time: ", time)
  mm_flops = matmul_flops(m, k, n) / time
  print("Matmul FLOP/s: ", mm_flops)
  print(f"FLOP/s utilization: {mm_flops / v5e_flops * 100:.4f}%")
  print()

print("================bm=128, bk=128, bn=128===================")
mm = functools.partial(matmul, bm=128, bk=128, bn=128)
analyze_matmul(1024, 1024, 1024, jnp.bfloat16, mm, transpose_rhs=True)
analyze_matmul(4096, 4096, 4096, jnp.bfloat16, mm, transpose_rhs=True)
analyze_matmul(8192, 8192, 8192, jnp.bfloat16, mm, transpose_rhs=True)

print("================bm=512, bk=1024, bn=1024===================")
mm = functools.partial(matmul, bm=512, bk=1024, bn=1024)
analyze_matmul(1024, 1024, 1024, jnp.bfloat16, mm, transpose_rhs=True)
analyze_matmul(4096, 4096, 4096, jnp.bfloat16, mm, transpose_rhs=True)
analyze_matmul(8192, 8192, 8192, jnp.bfloat16, mm, transpose_rhs=True)
```

+++ {"id": "E0P8lWhskn3j"}

전치가 추가되었는데도 활용률이 똑같다는 점을 확인하세요!

+++ {"id": "DUYGnu7zkz8v"}

### 활성화 함수 융합

활성화 함수를 융합하는 일도 매우 흔합니다. 이렇게 하면 효율적인 계산 바운드 matmul 커널 뒤에 느린 메모리 바운드 활성화 커널이 이어지는 일을 막을 수 있습니다.

```{code-cell} ipython3
:id: SANr6fyBiso_

@jax.jit(static_argnames=['bm', 'bk', 'bn', 'transpose_rhs', 'activation'])
def matmul(
    x: jax.Array,
    y: jax.Array,
    *,
    bm: int = 128,
    bk: int = 128,
    bn: int = 128,
    transpose_rhs: bool = False,
    activation: Callable[[jax.Array], jax.Array] = lambda x: x,
):
  m, k = x.shape
  if transpose_rhs:
    y = y.swapaxes(0, 1)
    n, _ = y.shape
    y_block_spec = pl.BlockSpec((bn, bk), lambda i, j, k_idx: (j, k_idx))
    dims = ((1,), (1,)), ((), ())
  else:
    _, n = y.shape
    y_block_spec = pl.BlockSpec((bk, bn), lambda i, j, k_idx: (k_idx, j))
    dims = ((1,), (0,)), ((), ())

  nsteps = k // bk
  mesh = pltpu.TensorCoreMesh(axis_name='core')

  @pl.kernel(
      out_type=jax.ShapeDtypeStruct((m, n), x.dtype),
      mesh=mesh,
      scratch_types=[pltpu.VMEM((bm, bn), jnp.float32)],
  )
  def kernel(x_hbm_ref, y_hbm_ref, z_hbm_ref, acc_ref):
    def body(step: pltpu.PipelineStep, x_ref, y_ref, z_ref):
      k_step = step.index[2]

      @pl.when(k_step == 0)
      def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

      acc_ref[...] += jax.lax.dot_general(
          x_ref[...],
          y_ref[...],
          dims,
          preferred_element_type=jnp.float32,
      )

      @pl.when(k_step == nsteps - 1)
      def _():
        z_ref[...] = activation(acc_ref[...]).astype(z_ref.dtype)

    pltpu.emit_pipeline(
        body,
        grid=(m // bm, n // bn, nsteps),
        in_specs=[
            pl.BlockSpec((bm, bk), lambda i, j, k_idx: (i, k_idx)),
            y_block_spec,
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, k_idx: (i, j)),
        core_axis_name='core',
        dimension_semantics=('parallel', 'parallel', 'arbitrary'),
        _explicit_indices=True,
    )(x_hbm_ref, y_hbm_ref, z_hbm_ref)

  return kernel(x, y)
```

```{code-cell} ipython3
:id: BOu7WBCBlHpN
:outputId: 4b7f72c4-f562-4a49-cc48-17bf0c843434

def analyze_matmul(m: int, k: int, n: int, dtype: np.dtype,
                   mm_func, transpose_rhs: bool = False,
                   activation = lambda x: x):
  x = jnp.ones((m, k), dtype=dtype)
  if transpose_rhs:
    y = jnp.ones((n, k), dtype=dtype)
    @jax.jit
    def _wrapper(x, y):
      y = y.swapaxes(0, 1)
      return mm_func(x, y, transpose_rhs=True, activation=activation)
  else:
    y = jnp.ones((k, n), dtype=dtype)
    _wrapper = functools.partial(mm_func, activation=activation)
  time = benchmark(_wrapper)(x, y)
  print(f"----- {m} x {k} x {n} -----")
  print("Matmul time: ", time)
  mm_flops = matmul_flops(m, k, n) / time
  print("Matmul FLOP/s: ", mm_flops)
  print(f"FLOP/s utilization: {mm_flops / v5e_flops * 100:.4f}%")
  print()


activation = jax.nn.relu
print("================bm=128, bk=128, bn=128===================")
mm = functools.partial(matmul, bm=128, bk=128, bn=128)
analyze_matmul(1024, 1024, 1024, jnp.bfloat16, mm, activation=activation)
analyze_matmul(4096, 4096, 4096, jnp.bfloat16, mm, activation=activation)
analyze_matmul(8192, 8192, 8192, jnp.bfloat16, mm, activation=activation)

print("================bm=512, bk=1024, bn=1024===================")
mm = functools.partial(matmul, bm=512, bk=1024, bn=1024)
analyze_matmul(1024, 1024, 1024, jnp.bfloat16, mm, activation=activation)
analyze_matmul(4096, 4096, 4096, jnp.bfloat16, mm, activation=activation)
analyze_matmul(8192, 8192, 8192, jnp.bfloat16, mm, activation=activation)
```

+++ {"id": "tIekGWFLmgtS"}

활성화 함수를 추가로 융합해도 활용률에는 거의 영향이 없습니다!

+++ {"id": "faNZwx20mpJi"}

## 결론

이 가이드에서는 Pallas를 사용해 TPU에서 효율적인 행렬 곱셈을 작성하는 방법을 다루었습니다. 블록 행렬 곱셈과 파이프라이닝, TPU matmul의 성능을 분석하는 방법, 효율적인 `bf16` 행렬 곱셈을 작성하는 방법을 살펴보았고, 마지막으로 융합된 전치와 활성화 함수를 지원하도록 행렬 곱셈을 템플릿화했습니다.

독자를 위한 연습 문제입니다:
* 입력 퓨전 지원을 추가해 보세요. matmul의 입력에 연산을 융합하고 싶을 때가 있습니다. 이를 지원하도록 행렬 곱셈을 한층 더 템플릿화해 보세요.
* `int8` 행렬 곱셈 지원을 추가해 보세요. TPU v5 이상은 `bf16`의 두 배 FLOPs로 네이티브 `int8` 행렬 곱셈을 지원합니다. 이를 추가하고 활용률을 어디까지 끌어올릴 수 있는지 확인해 보세요.
* `matmul` 함수에 역방향 패스 지원을 추가해 보세요. `jax.custom_vjp`를 사용하면 됩니다.
