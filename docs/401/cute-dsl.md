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

<!--* freshness: { reviewed: "2026-04-28" } *-->

(jax-401-cute-dsl)=
# CuTe DSL과 JAX로 고성능 GPU 커널 작성하기

## 개요

JAX는 XLA를 통해 GPU를 기본으로 지원하지만, 때로는 컴파일러가 생성하는 코드 이상이 필요합니다. 커스텀 GPU 커널을 사용하면 하드웨어 고유 기능을 활용하거나, XLA가 놓치는 연산을 융합하거나, 표준 라이브러리 호출로는 깔끔하게 표현되지 않는 알고리즘을 구현할 수 있습니다. CuTe DSL을 사용하면 CUDA 커널을 Python으로 작성하고 JAX 프로그램에서 호출할 수 있습니다.

**이 튜토리얼에서 할 일:**

- CUTLASS 4.4 이상과 그 Python 프런트엔드인 CuTe DSL 설치하기
- `@cute.kernel`로 **벡터 덧셈** 커널을 작성하고 `@cute.jit`으로 실행하기
- `cutlass.jax.cutlass_call`로 CuTe DSL 커널을 JAX 프로그램에 통합하기
- 스칼라 커널 인자를 사용하는 **SAXPY** (`y = alpha * x + y`) 구현하기
- 딥러닝용 **ReLU** 및 **융합된 Bias+ReLU** 활성화 커널 작성하기
- 간단한 **타일 분할 GEMM** 만들기
- `jax.shard_map`으로 CUTLASS 커널을 여러 GPU에 샤딩하기
- CUTLASS 커널이 포함된 JAX 함수를 **`jax.export`** 로 **내보내고 직렬화하기**

+++

## 소개

[CuTe DSL](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl.html)은 NVIDIA의 오픈 소스 고성능 CUDA 커널 라이브러리인 [CUTLASS](https://docs.nvidia.com/cutlass/latest/) 4.4 이상을 위한 Python 네이티브 인터페이스입니다. CUTLASS의 C++ 템플릿 라이브러리를 뒷받침하는 것과 동일한 CuTe 추상화(레이아웃, 텐서, 스레드와 데이터의 매핑)를 제공하지만, 전부 Python으로 작성합니다.

전통적으로 커스텀 GPU 커널을 작성하려면 C++나 CUDA로 작업해야 했고, 이는 Python 중심의 ML 엔지니어에게 학습 곡선이 가파른 일이었습니다. CuTe DSL에서는 `@cute.kernel`로 스레드별 로직을 정의하고 `@cute.jit`으로 실행 매개변수를 설정하면, CUTLASS JIT 컴파일러가 최적화된 CUDA 코드를 생성합니다. 그다음에는 `cutlass.jax` 통합 모듈을 사용해 이러한 커널을 네이티브 연산처럼 JAX에서 호출할 수 있으며, `@jax.jit`, 자동 미분 연결, 다중 장치 샤딩이 모두 지원됩니다.

이 노트북에서는 점점 더 복잡한 커널을 차례로 살펴보면서, 직접 커스텀 연산을 만들 때 재사용할 수 있는 패턴을 보여 줍니다.

+++

## CuTe의 핵심 개념

CuTe는 인덱스 변환 DSL로, 논리적 좌표를 물리적 메모리 오프셋으로 매핑하는 추상화를 제공합니다. CuTe의 모든 것은 다음 개념을 바탕으로 합니다:

**형태(shape)는** 데이터의 차원을 나타냅니다. 형태는 행렬을 나타내는 `(M, N)`처럼 단순할 수도 있고, 첫 번째 모드(mode)가 다시 나뉘는 `((2, 4), N)`처럼 계층적일 수도 있습니다. 계층적 형태는 작업이 여러 계층으로 구성되는 GPU에서 특히 유용합니다:

- **스레드(thread)는** 가장 작은 실행 단위입니다. 스레드 하나가 명령어 시퀀스 하나를 실행합니다.
- **워프(warp)는** 같은 하드웨어 유닛에서 보조를 맞춰(lockstep) 실행되는 스레드 32개의 그룹입니다.
- **블록(block)은** 빠른 온칩 (공유) 메모리를 공유하고 서로 동기화할 수 있는 스레드 그룹입니다(내부적으로는 워프 단위로 구성됩니다).
- **그리드(grid)는** 커널이 실행하는 모든 블록의 모음입니다.

CuTe의 형태는 이 계층 구조를 반영하도록 중첩할 수 있습니다. 이러한 계층적 형태를 CUDA의 스레드 및 블록 인덱스에 연결하면 GPU 실행 계층(예: 워프당 스레드 32개 × 블록당 워프 8개, 블록 N개)을 모델링할 수 있습니다.

**좌표(coordinate)는** 형태 안에서의 위치입니다. 형태가 `(4, 8)`일 때 좌표 `(2, 5)`는 2행 5열의 원소 하나를 가리킵니다.

**스트라이드(stride)는** 각 차원을 따라 한 칸 이동할 때 메모리에서 얼마나 이동하는지를 CuTe에 알려 줍니다. 행 우선(row-major) `(4, 8)` 행렬에서는 메모리가 행 단위로 배치됩니다. 처음 8개 원소는 0행, 다음 8개는 1행에 속하는 식입니다. 오른쪽으로 한 열 이동하면 메모리의 다음 원소로 넘어갑니다(스트라이드 1). 아래로 한 행 이동하면 원소 8개로 이루어진 행 전체를 건너뜁니다(스트라이드 8). 따라서 스트라이드는 `(8, 1)`입니다.

**레이아웃(layout) = (형태, 스트라이드)**: CuTe의 핵심 추상화입니다. 형태와 스트라이드는 랭크가 같아야 합니다. 즉, 각 논리적 차원마다 대응하는 스트라이드가 있어야 합니다.

텐서를 흔히 다차원으로 생각하지만, GPU 메모리 자체는 그저 원소가 길게 늘어선 1차원 배열입니다. 좌표가 주어지면 레이아웃은 그 원소가 메모리의 어디에 있는지 알려 줍니다. 이는 좌표와 스트라이드를 결합하여 계산합니다:

```
offset = coord[0] * stride[0] + coord[1] * stride[1] + ...
```

CuTe DSL에서는 다음과 같이 레이아웃을 정의합니다:

```python
cute.make_layout((...), stride=(...))
```

*행 우선* 레이아웃에서는 각 행의 원소가 메모리에 연속으로 저장되고(따라서 열 인덱스가 가장 빠르게 변합니다), *열 우선(column-major)* 레이아웃에서는 각 열의 원소가 연속으로 저장됩니다(따라서 행 인덱스가 가장 빠르게 변합니다). 논리적 형태는 두 경우 모두 같고, 스트라이드와 그에 따른 메모리 접근 패턴만 다릅니다.

예를 들어 행 우선 순서의 레이아웃 `((4, 8), (8, 1))`에서 좌표 `(2, 5)`는 오프셋 `2*8 + 5*1 = 21`로 매핑됩니다.

같은 형태의 열 우선 레이아웃은 스트라이드 `(1, 4)`를 사용하므로, 같은 좌표가 `2*1 + 5*4 = 22`로 매핑됩니다.

```python
row_major = cute.make_layout((M, N), stride=(N, cutlass.Int32(1)))
col_major = cute.make_layout((M, N), stride=(cutlass.Int32(1), M))
```

이렇게 논리적 구조를 물리적 저장 방식과 분리하는 것이 CuTe의 핵심 발상입니다. 알고리즘은 좌표를 다루고, 그 좌표가 메모리에 어떻게 매핑되는지는 레이아웃이 결정합니다. 스트라이드를 바꾸면 알고리즘을 다시 작성하지 않고도 저장 패턴이 바뀝니다.

이어지는 예제에는 `make_layout`이 나오지 않습니다. 커널이 `cute.Tensor` 객체를 다루고, 필요한 형태, 스트라이드, 인덱싱 의미론을 이미 담고 있는 CuTe의 텐서/프래그먼트 헬퍼(`cute.size`, `cute.make_rmem_tensor`, `cute.autovec_copy`, `Tensor[...]`)를 사용하기 때문입니다. 덕분에 코드는 더 높은 수준에 머물고, 오프셋을 직접 계산하거나 레이아웃을 명시적으로 구성할 필요가 없습니다. 이는 의도된 것입니다. CuTe의 헬퍼는 커널이 포인터 연산이 아니라 알고리즘처럼 읽히도록 하기 위해 존재합니다.

+++

## 하드웨어 및 소프트웨어 요구 사항

| 요구 사항 | 최소 | 권장 |
|------------|---------|-------------|
| GPU | SM 8.0+ (Ampere) | SM 9.0+ (Hopper) |
| CUDA | 12.9 | 13.1 |
| JAX | 0.8.1+ | 최신 버전 |
| CUTLASS | 4.4+ (CuTe DSL) | 최신 버전 |
| Python | 3.10+ | 3.12 |

+++

먼저 이 환경에서 어떤 GPU를 사용할 수 있는지 확인해 봅시다. `nvidia-smi` 명령은 GPU 모델, 드라이버 버전, CUDA 툴킷 버전, 현재 메모리 사용량을 보여 줍니다.

```{code-cell}
!nvidia-smi
```

`nvidia-smi`를 사용해 GPU의 **연산 능력(compute capability)을** 프로그램으로 조회합니다. 이 두 자리 숫자(예: Hopper는 9.0)는 사용할 수 있는 하드웨어 기능을 알려 줍니다. CuTe DSL에는 SM 8.0(Ampere) 이상이 필요합니다.

```{code-cell}
import subprocess


def get_compute_capability():
  """Query the compute capability of the first visible GPU."""
  out = subprocess.check_output(
      ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
      text=True,
  )
  major, minor = out.strip().split("\n")[0].split(".")
  return int(major), int(minor)


SM_MAJOR, SM_MINOR = get_compute_capability()
print(f"Detected compute capability: SM {SM_MAJOR}.{SM_MINOR}")

if SM_MAJOR < 8:
  print("WARNING: CuTe DSL requires SM 8.0+ (Ampere or newer).")
  print("Some examples may not run on this GPU.")
else:
  print("GPU is compatible with CuTe DSL.")
```

## CuTe DSL 설치 및 의존성 임포트

`nvidia-cutlass-dsl` 패키지에는 CuTe DSL과 JAX 통합 모듈(`cutlass.jax`)이 함께 들어 있습니다. 추가 옵션 `[cu13]`은 CUDA 13.x와 호환되는 런타임 라이브러리를 가져옵니다. JAX 통합에는 버전 4.4 이상이 필요합니다.

더 포괄적인 설치 안내는 [공식 문서](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/quick_start.html)를 참고하세요.

```{code-cell}
%pip install "nvidia-cutlass-dsl[cu13]" --quiet
```

CUTLASS를 설치했으니 노트북 전체에서 사용할 라이브러리를 임포트합니다. 커널 정의에는 `cutlass`, 배열 계산과 JIT 컴파일에는 `jax`와 `jnp`, 결과 검증에는 `numpy`를 사용합니다.

```{code-cell}
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # TF/XLA 정보 및 경고 메시지 숨기기
os.environ["XLA_FLAGS"] = "--xla_gpu_cuda_data_dir=/usr/local/cuda"

import cutlass
from importlib.metadata import version as _pkg_version

print(f"CUTLASS version: {_pkg_version('nvidia-cutlass-dsl')}")

import cutlass.cute as cute
import cutlass.jax as cjax
import cuda.bindings.driver as cuda

import jax
import jax.numpy as jnp
import numpy as np

print(f"JAX version:     {jax.__version__}")
print(f"JAX devices:     {jax.devices()}")
```

## 커널 정의하기

CuTe DSL에서는 커널을 두 계층으로 정의합니다:

1. **`@cute.kernel`은** 스레드별 프로그램, 즉 각 스레드 인스턴스가 실행하는 명령어 시퀀스를 정의합니다.
2. **`@cute.jit`은** 커널을 컴파일하고 GPU에서 어떻게 실행할지 지정합니다. 그리드(블록 수), 블록(블록당 스레드 수), CUDA 스트림(커널을 실행할 실행 큐)이 여기에 해당합니다.

CuTe DSL은 Python 커널을 CUDA/CUTLASS 코드로 로우어링(lowering)하고, CUTLASS JIT 툴체인을 사용해 JIT 컴파일합니다.

**참고:** CuTe DSL은 Python 소스 검사(`inspect.getsourcelines()`)에 의존해 커널 정의를 파싱합니다. (이 노트북을 포함한) 많은 환경에서는 `@cute.kernel` / `@cute.jit` 함수를 노트북 셀에 직접 정의해도 올바르게 동작합니다. 하지만 모든 대화형 환경에서 항상 안정적으로 동작하는 것은 아니며, 일부 환경(예: 일반 Python REPL)에서는 소스 검사가 `OSError: could not get source code` 같은 오류와 함께 실패할 수 있습니다.

이 노트북에서는 실행 가능한 커널 정의를 본문에 바로 보여 줍니다. 재현성을 위해 같은 정의를 별도의 .py 모듈에도 두었습니다([cute_dsl_jax_kernels.py](cute_dsl_jax/cute_dsl_jax_kernels.py)).

커널을 본문에서 정의하고 싶지 않다면 [cute_dsl_jax_kernels.py](cute_dsl_jax/cute_dsl_jax_kernels.py)에서 같은 실행 함수를 임포트해도 됩니다:

```{code-cell}
# 선택 사항: 아래에서 정의하는 대신 실행 함수를 임포트합니다

# from cute_dsl_jax.cute_dsl_jax_kernels import (
#     launch_vector_add, launch_saxpy, launch_gemm,
#     launch_relu, launch_fused_bias_relu,
#     launch_elementwise_add,
# )
# print("Imported: launch_vector_add, launch_saxpy, launch_gemm, launch_relu, launch_fused_bias_relu, launch_elementwise_add")
```

```{code-cell}
def split_keys(seed=0):
  key = jax.random.key(seed)
  while True:
    key, subkey = jax.random.split(key)
    yield subkey

keys = iter(split_keys())
```

## 기본 커널: 벡터 덧셈

가장 단순한 GPU 커널인 벡터 덧셈 `c[i] = a[i] + b[i]`부터 시작하겠습니다.

아래 커널의 각 스레드는 `thread_idx()`와 `block_idx()`로 자신을 식별합니다. 스레드 및 블록 인덱스는 `cute.arch`를 통해 접근하며(예: `thread_idx`, `block_idx`), 각각 `(x, y, z)` 튜플을 반환합니다. CUDA의 실행과 인덱싱은 설계상 3차원이기 때문입니다. 이 커널은 1차원으로 실행되므로 `x` 성분(`tidx`와 `bidx`)만 사용하고, 쓰지 않는 `y`와 `z` 값은 `_`로 무시합니다.

```python
tidx, _, _ = cute.arch.thread_idx()
bidx, _, _ = cute.arch.block_idx()
```

커널 안에서 텐서는 보통 `cute.make_rmem_tensor`를 사용해 레지스터 메모리에 만듭니다.

아래에서 `frgA`와 `frgB`는 입력값을 레지스터에 담고, `frgC`는 계산한 결과를 전역 메모리에 다시 쓰기 전에 저장할 레지스터 프래그먼트(fragment)입니다. `mode=[0]`은 텐서의 첫 번째 차원("스레드당 원소 수" 축)을 선택하므로, 레지스터 프래그먼트의 크기는 스레드 하나가 소유한 데이터를 정확히 담을 만큼이 됩니다.

전역 메모리와 레지스터 메모리 사이의 데이터 이동은 명시적입니다. 프래그먼트는 `load()`로 읽고 `store()`로 다시 쓰며, `cute.autovec_copy`는 메모리 공간 사이에서 효율적인 벡터화된 전송을 수행합니다. 여기서는 `a`와 `b`의 원소 하나씩을 레지스터 프래그먼트로 불러와 레지스터에서 합을 계산하고, 결과를 `c`에 다시 저장합니다. `None`은 첫 번째 차원 전체(이 예제에서는 크기가 1)를 선택합니다. 이렇게 하면 (`elems_per_thread`, `threads_per_block`, `num_blocks`) 구조를 유지하면서 각 스레드가 텐서에서 자기 몫의 슬라이스에 접근할 수 있습니다.

>  **개념: 텐서 = 포인터 + 레이아웃**
>
> CuTe **텐서**는 GPU 메모리를 가리키는 포인터와, 그 메모리를 어떻게 탐색할지 기술하는 **레이아웃**을 짝지은 것입니다. 커널이 `a: cute.Tensor`를 받으면 원시 데이터와 인덱스 매핑을 모두 얻게 됩니다. 이 예제에서 텐서의 형태는 `(1, BLOCK, num_blocks)`입니다. 스레드당 원소 하나, 블록당 스레드 `BLOCK=256`개(아래 예제에서 정의)이며, 여러 블록에 걸쳐 있습니다. 레이아웃은 `(elems_per_thread, threads_per_block, num_blocks)` 좌표를 해당 원소가 있는 1차원 메모리 오프셋으로 매핑합니다. 커널은 오프셋을 직접 계산하지 않습니다. `a[None, tidx, bidx]`로 텐서를 인덱싱하면 나머지는 CuTe의 레이아웃이 처리합니다.

```{code-cell}
@cute.kernel
def vector_add_kernel(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor):
  """Per-thread kernel: each thread adds one element."""
  tidx, _, _ = cute.arch.thread_idx()
  bidx, _, _ = cute.arch.block_idx()

  frgA = cute.make_rmem_tensor(cute.size(a, mode=[0]), a.element_type)
  frgB = cute.make_rmem_tensor(cute.size(b, mode=[0]), b.element_type)
  frgC = cute.make_rmem_tensor(cute.size(c, mode=[0]), c.element_type)

  cute.autovec_copy(a[None, tidx, bidx], frgA)
  cute.autovec_copy(b[None, tidx, bidx], frgB)
  frgC.store(frgA.load() + frgB.load())
  cute.autovec_copy(frgC, c[None, tidx, bidx])
```

`@cute.kernel`은 스레드 하나가 할 일을 정의합니다. `@cute.jit` 실행 함수(launcher)는 스레드를 몇 개 실행하고 어떻게 묶을지 결정합니다. 이 함수는 `(stream, *inputs, *outputs, *, **kwargs)`라는 시그니처 규칙을 따라야 합니다. 여기서 `stream`은 XLA가 관리하는 CUDA 스트림이고, 그 뒤에 입력 텐서, 출력 텐서가 차례로 옵니다.

블록당 `a.shape[-2]`개의 스레드와 `a.shape[-1]`개의 블록을 실행합니다. 이는 텐서의 `(1, threads_per_block, num_blocks)` 레이아웃과 그대로 일치하므로, `threadIdx.x`는 스레드 차원을, `blockIdx.x`는 블록 차원을 인덱싱합니다. -2와 -1은 텐서의 마지막 두 차원(블록당 스레드 수와 블록 수)을 가리키므로, 앞쪽에 차원이 더 추가되더라도 실행 설정은 그대로 동작합니다.

> **개념: 레이아웃 합성**
>
> 벡터 덧셈 커널은 형태가 `(elems_per_thread, threads_per_block, num_blocks)`인 3차원 텐서를 기대하지만, 우리 데이터는 평평한 1차원 배열입니다. JAX 래퍼는 커널을 호출하기 전에 1차원에서 3차원으로 형태를 바꾸고(reshape), 호출이 끝나면 되돌립니다. CuTe의 용어로 이 형태 변경은 **레이아웃 합성(layout composition)입니다**. 원래의 1차원 레이아웃을 하나의 차원을 셋으로 나누는 새 레이아웃과 결합하는 것입니다. CuTe는 이를 대수적으로 수행합니다. 합성된 레이아웃은 데이터를 옮기지 않고 3차원 좌표를 원래의 1차원 오프셋으로 직접 매핑합니다. 형태 변경은 레이아웃만 바꾸므로 비용이 들지 않습니다.

```{code-cell}
@cute.jit
def launch_vector_add(
    stream: cuda.CUstream,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
):
  vector_add_kernel(a, b, c).launch(
      grid=[a.shape[-1], 1, 1],
      block=[a.shape[-2], 1, 1],
      stream=stream,
  )
```

### `cutlass_call`을 통한 JAX 통합

`cutlass.jax.cutlass_call` 함수는 CuTe의 `@cute.jit` 실행 함수를 JAX 커스텀 호출로 감쌉니다. 따라서 CuTe/CUTLASS 커널을 `@jax.jit`으로 컴파일한 코드 안에서 호출하고 XLA 계산 그래프의 일부로 만들 수 있습니다.

전체 흐름은 다음과 같습니다:

1. 데이터 준비(패딩 + 형태 변경)

* 마지막 블록이 일부만 채워지지 않고 모든 블록이 가득 차도록 `N`을 BLOCK의 배수로 패딩한 다음, 1차원 벡터를 커널이 기대하는 3차원 논리 텐서 형태 `(elems_per_thread, threads_per_block, num_blocks)`로 바꿉니다.
* 이 형태 변경에는 비용이 들지 않습니다. 메모리를 해석하는 방식만 바뀌고 복사는 일어나지 않습니다.

```python
N = a.shape[0]
padded = ((N + BLOCK - 1) // BLOCK) * BLOCK
a_pad = jnp.pad(a, (0, padded - N))
a_3d = a_pad.reshape(1, BLOCK, padded // BLOCK)
```

2. 실행 함수 감싸기

* 이렇게 하면 JAX 배열을 받는 호출 가능 객체가 반환됩니다. 이 객체는 `@jax.jit` 안에서 실행될 때 컴파일된 CUTLASS 커널을 실행하는 JAX 커스텀 호출로 로우어링됩니다.
* `output_shape_dtype`은 커널이 무엇을 만들어 낼지 JAX/XLA에 알려 주므로, 컴파일과 그래프 구성에 필요한 형태와 dtype을 미리 알 수 있습니다.
* `use_static_tensors=True`는 커널 텐서의 형태를 가능한 한 정적(컴파일 시점) 형태로 취급하도록 래퍼에 요청합니다. 그러면 CuTe/CUTLASS가 고정된 형태에 특화된 코드를 생성할 수 있습니다.

```python
call = cjax.cutlass_call(
    launch_fn,                    # @cute.jit 함수
    output_shape_dtype=...,       # 출력의 형태/dtype
    use_static_tensors=True,      # 정적 형태에 맞게 특화
)
result = call(*input_arrays)      # 여기에 JAX 배열을 전달
```

3. 감싼 실행 함수 호출하기

* `@jax.jit` 함수 안에서 이는 XLA 그래프의 커스텀 호출 노드가 됩니다. 런타임에 XLA가 CUDA `CUstream`과 장치 포인터를 제공하고, CUTLASS 커널이 그 스트림에서 호출됩니다.
* 이 호출 가능 객체는 JAX 배열을 받아 커널의 출력을 담은 JAX 배열을 반환합니다.

```python
c_3d = call(a_3d, b_3d)
```

4. 1차원으로 되돌리고 패딩 잘라 내기

* 논리적 3차원 결과를 평평한 1차원 배열로 다시 바꾸고, 패딩된 뒷부분을 버립니다.

```python
return c_3d.reshape(-1)[:N]
```

```{code-cell}
BLOCK = 256  # 벡터 덧셈의 블록당 스레드 수. 256은 실용적인 기본값입니다.
# 병렬성을 드러낼 만큼 크고, 다양한 GPU에서 잘
# 확장될 만큼 작으며, 하드웨어의 32스레드
# 워프 실행 모델과도 맞아떨어집니다.


@jax.jit
def jax_vector_add(a, b):
  """JAX-compatible vector add using CUTLASS kernel."""
  N = a.shape[0]
  padded = ((N + BLOCK - 1) // BLOCK) * BLOCK
  a_pad = jnp.pad(a, (0, padded - N))
  b_pad = jnp.pad(b, (0, padded - N))
  # CuTe 커널에 맞게 (1, BLOCK, num_blocks)로 형태 변경
  a_3d = a_pad.reshape(1, BLOCK, padded // BLOCK)
  b_3d = b_pad.reshape(1, BLOCK, padded // BLOCK)
  call = cjax.cutlass_call(
      launch_vector_add,
      output_shape_dtype=jax.ShapeDtypeStruct.like(a_3d),
      use_static_tensors=True,
  )
  c_3d = call(a_3d, b_3d)
  return c_3d.reshape(-1)[:N]
```

CUTLASS 벡터 덧셈의 출력을 JAX에 내장된 `+` 연산자와 비교하여 테스트해 봅시다. 난수 배열 두 개를 생성하고 두 구현을 모두 실행한 다음, 결과가 원소별로 일치하는지 확인합니다.

```{code-cell}
# 벡터 덧셈 테스트
N = 1024
a = jax.random.normal(next(keys), (N,), dtype=jnp.float32)
b = jax.random.normal(next(keys), (N,), dtype=jnp.float32)

c = jax_vector_add(a, b)
c_ref = a + b

np.testing.assert_allclose(np.array(c), np.array(c_ref), rtol=1e-5)
print(f"Vector Add PASSED (N={N})")
print(f"  Max error: {float(jnp.max(jnp.abs(c - c_ref))):.2e}")
```

## SAXPY: 커널의 스칼라 매개변수

**SAXPY**는 `out[i] = alpha * x[i] + y[i]`를 계산합니다. 벡터 덧셈 패턴을 바탕으로, 텐서 인자와 함께 **스칼라 인자**(`alpha`)를 전달하는 방법을 소개합니다.

SAXPY 커널은 벡터 덧셈과 같은 구조(스레드 식별, 레지스터로 데이터 불러오기, 계산, 다시 쓰기)를 따르며, 스칼라 매개변수 `alpha` 하나만 추가됩니다.

```python
def saxpy_kernel(x: cute.Tensor, y: cute.Tensor, out: cute.Tensor, alpha: float):
```

이 시그니처는 텐서 인자 옆에 `alpha: float`를 추가합니다. CuTe DSL은 스칼라 매개변수를 CUDA 커널 인자와 똑같이 컴파일합니다. 값으로 전달되며 모든 스레드에서 사용할 수 있습니다.

본문은 산술 연산을 제외하면 벡터 덧셈과 같습니다:

```python
frgO.store(alpha * frgX.load() + frgY.load())
```

각 스레드는 `x`와 `y`에서 자기 원소를 레지스터 프래그먼트로 불러와 `x`에 `alpha`를 곱하고 `y`를 더한 다음, 결과를 `out`에 씁니다.

```{code-cell}
@cute.kernel
def saxpy_kernel(
    x: cute.Tensor, y: cute.Tensor, out: cute.Tensor, alpha: float
):
  """SAXPY: out[i] = alpha * x[i] + y[i]."""
  tidx, _, _ = cute.arch.thread_idx()
  bidx, _, _ = cute.arch.block_idx()

  frgX = cute.make_rmem_tensor(cute.size(x, mode=[0]), x.element_type)
  frgY = cute.make_rmem_tensor(cute.size(y, mode=[0]), y.element_type)
  frgO = cute.make_rmem_tensor(cute.size(out, mode=[0]), out.element_type)

  cute.autovec_copy(x[None, tidx, bidx], frgX)
  cute.autovec_copy(y[None, tidx, bidx], frgY)
  frgO.store(alpha * frgX.load() + frgY.load())
  cute.autovec_copy(frgO, out[None, tidx, bidx])
```

실행 함수는 `alpha`를 **키워드 전용** 인자로 전달합니다(시그니처의 `*`에 주목하세요):

```{code-cell}
@cute.jit
def launch_saxpy(
    stream: cuda.CUstream,
    x: cute.Tensor,
    y: cute.Tensor,
    out: cute.Tensor,
    *,
    alpha: float,
):
  saxpy_kernel(x, y, out, alpha).launch(
      grid=[x.shape[-1], 1, 1],
      block=[x.shape[-2], 1, 1],
      stream=stream,
  )
```

키워드 전용 규칙은 `cutlass_call`에서 중요합니다. 위치 인자는 (XLA가 관리하는) JAX 텐서에 대응하고, 키워드 인자는 커널에 직접 전달되는 스칼라 값입니다. 아래 JAX 래퍼에서 `alpha=alpha`는 `cutlass_call`을 거쳐 커널의 키워드 인자로 전달됩니다:

```python
call = cjax.cutlass_call(
    launch_saxpy,
    ...,
    alpha=alpha,    # 스칼라 키워드 인자 → 커널에 전달됨
)
out_3d = call(x_3d, y_3d)  # 텐서 인자 → XLA가 관리함
```

> **개념: 정적 정수와 동적 정수**
>
> CUTLASS는 **컴파일 시점**에 알려진 값(정적)과 **런타임**에만 알 수 있는 값(동적)을 구분합니다. `use_static_tensors=True`로 전달된 텐서 형태나 `BLOCK_SIZE` 같은 상수 등의 정적 정수는 생성된 CUDA 코드에 그대로 새겨지므로, 컴파일러가 반복문을 펼치고 메모리 접근 패턴을 최적화하고 분기를 제거할 수 있습니다. `alpha` 같은 동적 값은 일반 커널 인자로 전달되어 런타임에 읽힙니다. 일반적으로 형태와 타일 크기는 정적으로, 데이터에 의존하는 값은 동적으로 두세요.

`jax_saxpy`는 `@jax.jit(static_argnums=(2,))`를 사용해 `alpha`를 JAX의 정적 인자로 지정한다는 점에 유의하세요. 즉, `alpha`가 바뀔 때마다 JAX가 함수를 다시 컴파일합니다. 거의 바뀌지 않는 값이라면 문제없으며, CUTLASS JIT이 정확한 `alpha` 값을 생성된 CUDA 코드에 새겨 넣을 수 있습니다.

```{code-cell}
BLOCK = 256


@jax.jit(static_argnums=(2,))
def jax_saxpy(x, y, alpha=2.0):
  """JAX-compatible SAXPY using CUTLASS kernel."""
  N = x.shape[0]
  padded = ((N + BLOCK - 1) // BLOCK) * BLOCK
  x_pad = jnp.pad(x, (0, padded - N))
  y_pad = jnp.pad(y, (0, padded - N))
  x_3d = x_pad.reshape(1, BLOCK, padded // BLOCK)
  y_3d = y_pad.reshape(1, BLOCK, padded // BLOCK)
  call = cjax.cutlass_call(
      launch_saxpy,
      output_shape_dtype=jax.ShapeDtypeStruct.like(x_3d),
      use_static_tensors=True,
      alpha=alpha,
  )
  out_3d = call(x_3d, y_3d)
  return out_3d.reshape(-1)[:N]
```

SAXPY 커널을 `alpha=2.5`로 테스트하고 참조 계산 `alpha * x + y`와 비교합니다. `assert_allclose` 검사는 결과가 부동소수점 허용 오차 안에서 일치하는지 확인합니다.

```{code-cell}
# SAXPY 테스트
N = 2048
ALPHA = 2.5
x = jax.random.normal(next(keys), (N,), dtype=jnp.float32)
y = jax.random.normal(next(keys), (N,), dtype=jnp.float32)

result = jax_saxpy(x, y, alpha=ALPHA)
ref = ALPHA * x + y

np.testing.assert_allclose(np.array(result), np.array(ref),
                           rtol=1e-5, atol=1e-5)
print(f"SAXPY PASSED (N={N}, alpha={ALPHA})")
print(f"  Max error: {float(jnp.max(jnp.abs(result - ref))):.2e}")
```

## 딥러닝 활성화 함수: ReLU와 융합된 bias+ReLU

### ReLU

**ReLU** (`max(0, x)`)는 딥러닝에서 가장 널리 쓰이는 활성화 함수입니다. 원소별 연산이고 병렬화가 아주 쉬워서 커스텀 커널로 만들기에 잘 맞습니다.

ReLU 커널은 벡터 덧셈이나 SAXPY와는 다른 패턴을 사용합니다. 레지스터 프래그먼트를 쓰는 3차원 텐서 방식 대신 **평평한 1차원 인덱싱**을 사용합니다. 더 단순하면서도 원소별 연산에서는 똑같이 효율적입니다.

```python
tidx, _, _ = cute.arch.thread_idx()
bidx, _, _ = cute.arch.block_idx()
bdx, _, _ = cute.arch.block_dim()
```

여기서 새로운 호출이 하나 등장합니다. `cute.arch.block_dim()`은 (실행 시 설정한) 블록당 스레드 수를 반환합니다. 이를 `thread_idx` 및 `block_idx`와 함께 사용하면 각 스레드가 고유한 **전역 인덱스**를 계산할 수 있습니다:

```python
idx = bidx * bdx + tidx
```

예를 들어 블록당 스레드 256개를 실행한다면, 블록 2의 스레드 3은 `idx = 2 * 256 + 3 = 515`를 얻습니다. 이는 스레드를 1차원 데이터에 매핑하는 표준 CUDA 패턴입니다.

여기서는 레지스터 프래그먼트나 `autovec_copy` 없이 `x[idx]`로 텐서를 직접 인덱싱합니다. 단순한 원소별 연산에는 이 평평한 방식이 더 깔끔합니다. `cutlass.max`는 CuTe DSL의 내장 최댓값 함수이고, `cutlass.Float32(0.0)`은 텐서의 원소 타입과 일치하는 타입이 지정된 0 상수를 만듭니다.

```{code-cell}
@cute.kernel
def relu_kernel(x: cute.Tensor, out: cute.Tensor, N: int):
  """Per-thread kernel: each thread computes ReLU of one element."""
  tidx, _, _ = cute.arch.thread_idx()
  bidx, _, _ = cute.arch.block_idx()
  bdx, _, _ = cute.arch.block_dim()

  idx = bidx * bdx + tidx
  if idx < N:
    val = x[idx]
    out[idx] = cutlass.max(val, cutlass.Float32(0.0))
```

실행 함수는 `N`개의 원소를 모두 처리하는 데 필요한 블록 수를 계산합니다:

```{code-cell}
@cute.jit
def launch_relu(
    stream: cuda.CUstream,
    x: cute.Tensor,
    out: cute.Tensor,
    *,
    N: int,
):
  BLOCK_SIZE = 256
  grid_size = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
  relu_kernel(x, out, N).launch(
      grid=[grid_size, 1, 1],
      block=[BLOCK_SIZE, 1, 1],
      stream=stream,
  )
```

`(N + BLOCK_SIZE - 1) // BLOCK_SIZE`는 올림 나눗셈 공식으로, `N`이 256의 배수가 아니더라도 충분한 수의 블록을 실행하도록 보장합니다. 마지막 블록에서 남는 스레드는 커널 안의 경계 검사가 처리합니다.

### JAX 래퍼: ReLU

이 JAX 래퍼는 3차원 형태 변경을 건너뛰므로 벡터 덧셈보다 단순합니다. 커널은 평평한 1차원 데이터에서 직접 동작합니다:

```python
x_flat = x.reshape(-1)         # 1차원으로 평탄화
call = cjax.cutlass_call(
    launch_relu,
    output_shape_dtype=jax.ShapeDtypeStruct.like(x_flat),
    N=N,                        # 스칼라 키워드 인자 → 커널 안의 경계 검사
)
out_flat = call(x_flat)
return out_flat.reshape(x.shape)  # 원래 형태로 복원
```

`N`은 유효한 원소가 몇 개인지 커널이 알 수 있도록 키워드 인자로 전달합니다. 출력은 입력의 원래 형태와 일치하도록 다시 바꿉니다(차원 수에 관계없이 동작합니다).

```{code-cell}
@jax.jit
def jax_relu(x):
  """JAX-compatible ReLU using CUTLASS kernel."""
  N = x.size
  x_flat = x.reshape(-1)
  call = cjax.cutlass_call(
      launch_relu,
      output_shape_dtype=jax.ShapeDtypeStruct.like(x_flat),
      N=N,
  )
  out_flat = call(x_flat)
  return out_flat.reshape(x.shape)
```

`jax.nn.relu`와 비교하여 ReLU 커널을 검증합니다. 양수 값은 그대로 통과하고 음수 값은 0이 되어야 합니다.

```{code-cell}
# ReLU 테스트
N = 2048
x = jax.random.normal(next(keys), (N,), dtype=jnp.float32)

result = jax_relu(x)
ref = jax.nn.relu(x)

np.testing.assert_allclose(np.array(result), np.array(ref), rtol=1e-5)
print(f"ReLU PASSED (N={N})")
print(f"  Max error: {float(jnp.max(jnp.abs(result - ref))):.2e}")
print(f"  Sample: x[:6]   = {x[:6]}")
print(f"          out[:6] = {result[:6]}")
```

### 융합된 bias+ReLU

**융합된 bias+ReLU**는 하나의 커널에서 `max(0, x + bias)`를 계산합니다. 여러 연산을 한 번의 GPU 패스로 합치는 **커널 퓨전(fusion)을** 보여 주는 예제입니다.

퓨전이 중요한 이유는 다음과 같습니다:
- **퓨전이 없으면:** `x + bias`가 중간 배열을 전역 메모리에 쓰고, `max(0, ...)`가 이를 다시 읽습니다. 커널을 두 번 실행하고 메모리를 두 번 왕복하는 셈입니다.
- **퓨전을 사용하면:** 커널 하나가 `x`와 `bias`를 읽어 합과 최댓값을 계산하고 최종 결과를 씁니다. 메모리 트래픽은 절반으로 줄고, 실행은 두 번이 아니라 한 번입니다.

이 커널은 ReLU 패턴에 편향(bias) 조회를 추가한 것입니다.

입력 `x`는 `(batch, width)` 행렬을 평탄화한 것입니다. `idx`는 전역 1차원 인덱스이고, `col = idx % width`는 이 원소가 어느 열(특성)에 속하는지 복원하므로 올바른 편향을 찾아볼 수 있습니다. 이러한 나머지 연산 인덱싱 패턴은 원소별 연산과 브로드캐스팅 연산을 결합한 융합 커널에서 흔히 쓰입니다.

```{code-cell}
@cute.kernel
def fused_bias_relu_kernel(
    x: cute.Tensor,
    bias: cute.Tensor,
    out: cute.Tensor,
    N: int,
    width: int,
):
  """Per-thread: out[i] = max(0, x[i] + bias[i % width])."""
  tidx, _, _ = cute.arch.thread_idx()
  bidx, _, _ = cute.arch.block_idx()
  bdx, _, _ = cute.arch.block_dim()

  idx = bidx * bdx + tidx
  if idx < N:
    col = idx % width
    val = x[idx] + bias[col]
    out[idx] = cutlass.max(val, cutlass.Float32(0.0))
```

실행 함수와 JAX 래퍼는 ReLU와 같은 1차원 인덱싱 패턴을 따르며, `N`(전체 원소 수)과 `width`(열 수)를 키워드 인자로 전달합니다:

```{code-cell}
@cute.jit
def launch_fused_bias_relu(
    stream: cuda.CUstream,
    x: cute.Tensor,
    bias: cute.Tensor,
    out: cute.Tensor,
    *,
    N: int,
    width: int,
):
  BLOCK_SIZE = 256
  grid_size = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
  fused_bias_relu_kernel(x, bias, out, N, width).launch(
      grid=[grid_size, 1, 1],
      block=[BLOCK_SIZE, 1, 1],
      stream=stream,
  )
```

JAX 래퍼에서 `static_argnums=(2,)`를 통해 `width`를 정적 인자로 지정했다는 점에 유의하세요. 즉, 특성 차원이 바뀌면 JAX가 다시 컴파일하므로 CUTLASS가 각 너비에 특화된 코드를 생성할 수 있습니다.

```python
call = cjax.cutlass_call(
    launch_fused_bias_relu,
    output_shape_dtype=jax.ShapeDtypeStruct.like(x_flat),
    N=N, width=width,
)
out_flat = call(x_flat, bias)   # 입력 텐서 두 개: x와 bias
```

```{code-cell}
@jax.jit(static_argnums=(2,))
def jax_fused_bias_relu(x, bias, width):
  """JAX-compatible fused Bias+ReLU using CUTLASS kernel.

  Args:
      x: Input matrix of shape (batch, width), flattened to 1-D for the kernel.
      bias: Bias vector of shape (width,).
      width: Number of columns (static, passed as constexpr to the kernel).
  """
  N = x.size
  x_flat = x.reshape(-1)
  call = cjax.cutlass_call(
      launch_fused_bias_relu,
      output_shape_dtype=jax.ShapeDtypeStruct.like(x_flat),
      N=N,
      width=width,
  )
  out_flat = call(x_flat, bias)
  return out_flat.reshape(x.shape)
```

융합된 커널을, 편향을 더한 다음 ReLU를 적용하는 동등한 2단계 JAX 계산과 비교하여 테스트합니다. 두 경로가 같은 산술 연산을 수행하므로 결과가 정확히 일치해야 합니다.

```{code-cell}
# 융합된 Bias+ReLU 테스트
BATCH, WIDTH = 64, 512
x = jax.random.normal(next(keys), (BATCH, WIDTH), dtype=jnp.float32)
bias = jax.random.normal(next(keys), (WIDTH,), dtype=jnp.float32)

result = jax_fused_bias_relu(x, bias, WIDTH)
ref = jnp.maximum(0, x + bias[None, :])

np.testing.assert_allclose(np.array(result), np.array(ref), rtol=1e-5)
print(f"Fused Bias+ReLU PASSED (batch={BATCH}, width={WIDTH})")
print(f"  Max error: {float(jnp.max(jnp.abs(result - ref))):.2e}")
```

> **더 나아가기:** 최적화된 TV(스레드-값, thread-value) 레이아웃, 벡터화된 메모리 접근, `leaky_relu` 같은 커스텀 연산을 포함한 임의의 이항 연산자 지원을 갖춘 프로덕션 수준의 일반화된 원소별 커널은 NVIDIA의 [elementwise_apply_example.py](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/dsl_tutorials/jax/elementwise_apply_example.py)를 참고하세요.

+++

## 고급: 타일 분할 GEMM

이 섹션에서는 범용 행렬 곱셈(GEMM) 커널 `D = A @ B`를 만듭니다. 여기서 `A`는 `(M, K)`, `B`는 `(K, N)`, `D`는 `(M, N)`입니다. 앞의 원소별 커널과 달리 GEMM은 여러 데이터 차원에 걸친 협력이 필요합니다. 각 출력 원소가 `K`개 값에 대한 내적이기 때문입니다.

> **개념: 타일링**
>
> 타일링(tiling)은 데이터를 GPU의 실행 계층에 매핑되는 하위 문제로 분할하는 CuTe의 메커니즘입니다. GEMM에서는 출력 행렬을 `BLOCK_M x BLOCK_N` 타일로 나누고, 각 타일을 스레드 블록 하나에 할당합니다. 타일 안에서는 개별 스레드가 작업을 다시 나눕니다. CuTe의 타일링 연산은 레이아웃을 "안쪽" 부분(타일 자체)과 "바깥쪽" 부분(현재 어느 타일에 있는지)으로 분해합니다. 블록 인덱스 `(bm, bn)`은 바깥쪽 좌표를 선택하고, 스레드 인덱스는 안쪽 타일 내에서 동작합니다. 먼저 분할하고 그다음 로컬에서 인덱싱하는 이 2단계 분해가 병렬 GPU 작업을 데이터에 매핑하는 기본 패턴입니다.

이 커널은 **2차원 그리드**를 사용하는 첫 번째 커널입니다. 각 블록은 출력 행렬의 `BLOCK_M x BLOCK_N` 타일 하나를 담당합니다:

```python
    tidx, _, _ = cute.arch.thread_idx()
    bm, bn, _ = cute.arch.block_idx()
    bdx, _, _ = cute.arch.block_dim()
```

`bm, bn, _`에 주목하세요. 블록 인덱스에 이제 의미 있는 성분이 두 개 있습니다. `bm`은 타일 행, `bn`은 타일 열을 나타냅니다.

각 타일에는 `BLOCK_M * BLOCK_N`개의 출력 원소가 있지만, 블록당 스레드는 `bdx`(256)개뿐입니다. **스트라이드 반복문**이 작업을 고르게 분배합니다:

```python
    for i in cutlass.range(tidx, BLOCK_M * BLOCK_N, bdx):
```

이 반복문은 `tidx`에서 시작해 `bdx`(블록 크기)씩 증가합니다. 원소가 `64 x 64 = 4096`개인 타일을 스레드 256개로 처리하면, 각 스레드는 `4096 / 256 = 16`개의 출력 원소를 계산합니다. `cutlass.range`는 Python의 `range()`처럼 동작하지만 CUDA 반복문 코드를 생성합니다.

반복문 안에서 1차원 타일 인덱스 `i`는 먼저 타일 내 2차원 로컬 좌표로, 그다음 행렬의 전역 좌표로 변환됩니다:

```python
        row = i // BLOCK_N          # 타일 내 로컬 행
        col = i % BLOCK_N           # 타일 내 로컬 열
        m_idx = bm * BLOCK_M + row  # D의 전역 행
        n_idx = bn * BLOCK_N + col  # D의 전역 열
```

행렬의 차원이 블록 크기의 배수가 아닌 가장자리 타일은 경계 검사로 처리합니다:

```python
        if m_idx < M and n_idx < N:
```

안쪽 반복문은 K 차원에 대해 내적을 누적합니다:

```python
            acc = cutlass.Float32(0.0)
            for k in cutlass.range(K):
                acc += A[m_idx * K + k] * B[k * N + n_idx]
            D[m_idx * N + n_idx] = acc
```

여기서는 **수동 행 우선 인덱싱**을 사용합니다. `A[m_idx * K + k]`는 열이 K개인 행 우선 행렬의 원소 `(m_idx, k)`에 대해, 평탄화된 1차원 텐서에서의 오프셋을 계산합니다. 마찬가지로 `B[k * N + n_idx]`는 원소 `(k, n_idx)`를 인덱싱합니다. 프로덕션 CUTLASS 커널은 대신 다차원 CuTe 텐서 인덱싱을 사용하지만, 명시적으로 인덱싱하면 메모리 레이아웃이 눈에 보이므로 학습에 도움이 됩니다.

```{code-cell}
@cute.kernel
def gemm_kernel(
    A: cute.Tensor,
    B: cute.Tensor,
    D: cute.Tensor,
    M: int,
    N: int,
    K: int,
    BLOCK_M: int,
    BLOCK_N: int,
):
  """Tiled GEMM: each thread accumulates output elements."""
  tidx, _, _ = cute.arch.thread_idx()
  bm, bn, _ = cute.arch.block_idx()
  bdx, _, _ = cute.arch.block_dim()

  for i in cutlass.range(tidx, BLOCK_M * BLOCK_N, bdx):
    row = i // BLOCK_N
    col = i % BLOCK_N
    m_idx = bm * BLOCK_M + row
    n_idx = bn * BLOCK_N + col
    if m_idx < M and n_idx < N:
      acc = cutlass.Float32(0.0)
      for k in cutlass.range(K):
        acc += A[m_idx * K + k] * B[k * N + n_idx]
      D[m_idx * N + n_idx] = acc
```

실행 함수는 타일 분해와 일치하는 2차원 그리드를 설정합니다:

- `grid=[grid_m, grid_n, 1]`: 출력 타일마다 블록 하나를 2차원 그리드로 배열합니다
- `block=[256, 1, 1]`: 블록당 스레드 256개를 사용하며, 각 스레드가 스트라이드 반복문으로 여러 원소를 처리합니다
- `M, N, K, BLOCK_M, BLOCK_N`은 모두 컴파일 시점 상수로 커널에 전달됩니다

```{code-cell}
@cute.jit
def launch_gemm(
    stream: cuda.CUstream,
    A: cute.Tensor,
    B: cute.Tensor,
    D: cute.Tensor,
    *,
    M: int,
    N: int,
    K: int,
):
  BLOCK_M, BLOCK_N = 64, 64
  grid_m = (M + BLOCK_M - 1) // BLOCK_M
  grid_n = (N + BLOCK_N - 1) // BLOCK_N
  gemm_kernel(A, B, D, M, N, K, BLOCK_M, BLOCK_N).launch(
      grid=[grid_m, grid_n, 1],
      block=[256, 1, 1],
      stream=stream,
  )
```

JAX 래퍼는 (커널의 1차원 인덱싱에 맞춰) 두 입력 행렬을 1차원으로 평탄화하고, 행렬의 차원을 키워드 인자로 전달한 다음, 결과의 형태를 바꿉니다:

```{code-cell}
@jax.jit
def jax_cutlass_gemm(a, b):
  """JAX wrapper for the CUTLASS GEMM kernel."""
  M, K = a.shape
  _, N = b.shape
  a_flat = a.reshape(-1)
  b_flat = b.reshape(-1)
  call = cjax.cutlass_call(
      launch_gemm,
      output_shape_dtype=jax.ShapeDtypeStruct((M * N,), a.dtype),
      M=M,
      N=N,
      K=K,
  )
  d_flat = call(a_flat, b_flat)
  return d_flat.reshape(M, N)
```

CUTLASS GEMM을 JAX의 `jnp.matmul`과 비교하여 테스트합니다. 이 단순한 커널은 cuBLAS와 다른 순서로 K 차원을 누적하므로 작은 부동소수점 차이가 생기는데, 이는 예상된 것이고 해가 없습니다. 그래서 완화된 허용 오차(`rtol=1e-2`)를 사용합니다.

```{code-cell}
# GEMM 테스트
M, N, K = 256, 256, 128
A = jax.random.normal(next(keys), (M, K), dtype=jnp.float32)
B = jax.random.normal(next(keys), (K, N), dtype=jnp.float32)

D = jax_cutlass_gemm(A, B)
D_ref = jnp.matmul(A, B)

np.testing.assert_allclose(np.array(D), np.array(D_ref), rtol=1e-2, atol=2e-2)
print(f"GEMM PASSED (M={M}, N={N}, K={K})")
print(f"  Max error: {float(jnp.max(jnp.abs(D - D_ref))):.2e}")
```

## 성능 비교

CUTLASS GEMM 커널을 JAX에 내장된 `jnp.matmul`(내부적으로 cuBLAS를 호출)과 비교해 봅시다.

이 단순한 타일 분할 커널이 cuBLAS를 이길 것이라고는 기대하지 않습니다. cuBLAS는 GPU 아키텍처마다 손으로 튜닝한 어셈블리를 갖춘, 현존하는 가장 고도로 최적화된 라이브러리 중 하나입니다. 여기서의 목표는 통합 패턴을 보여 주고 커스텀 커널이 올바른 결과를 낸다는 것을 확인하는 데 있습니다.

CuTe DSL은 cuBLAS가 제공하지 않는 커널이 필요할 때 유용합니다. 커스텀 퓨전, 비표준 데이터 레이아웃, 혼합 정밀도 방식, 모델 아키텍처에 특화된 연산 등이 그 예입니다.

아래 벤치마크는 (JIT 컴파일을 유발하는 워밍업 패스 이후) 각 구현을 20번 실행하고 평균 실제 경과 시간을 보고합니다. `block_until_ready()`를 사용하면 비동기 실행 요청 시간만이 아니라 실제 GPU 실행 시간을 측정할 수 있습니다.

```{code-cell}
import time

M, N, K = 512, 512, 512
A = jax.random.normal(next(keys), (M, K), dtype=jnp.float32)
B = jax.random.normal(next(keys), (K, N), dtype=jnp.float32)

# 워밍업
_ = jax_cutlass_gemm(A, B).block_until_ready()
_ = jnp.matmul(A, B).block_until_ready()

NUM_RUNS = 20

# CUTLASS GEMM 시간 측정
start = time.perf_counter()
for _ in range(NUM_RUNS):
  _ = jax_cutlass_gemm(A, B).block_until_ready()
cutlass_time = (time.perf_counter() - start) / NUM_RUNS

# JAX matmul 시간 측정
start = time.perf_counter()
for _ in range(NUM_RUNS):
  _ = jnp.matmul(A, B).block_until_ready()
jax_time = (time.perf_counter() - start) / NUM_RUNS

print(f"Matrix size: {M}x{N}x{K}")
print(f"CUTLASS GEMM:  {cutlass_time*1000:.3f} ms")
print(f"JAX jnp.matmul: {jax_time*1000:.3f} ms")
print(f"Ratio (CUTLASS / JAX): {cutlass_time / jax_time:.2f}x")
print()
print("Note: Our simple tiled kernel is not expected to beat cuBLAS.")
print("CuTe DSL's value is in specialized kernels cuBLAS doesn't provide.")
```

## 멀티 GPU: `jax.shard_map`으로 CUTLASS 커널 샤딩하기

`cutlass_call`로 통합한 CUTLASS 커널은 JAX의 샤딩 API와 함께 동작하므로, 커널 코드를 수정하지 않고도 사용 가능한 모든 GPU에 작업을 분산할 수 있습니다.

### 샤딩의 동작 방식

데이터를 여러 장치에 나누고, 각 장치의 로컬 샤드에서 같은 커널을 독립적으로 실행하며, 조율은 JAX에 맡깁니다.

**1. 장치 메시 만들기.** 메시는 물리적 장치를 이름이 있는 논리적 축에 매핑합니다:

```python
mesh = jax.make_mesh((num_devices,), ("x",))
jax.set_mesh(mesh)
```

이렇게 하면 `"x"`라는 축을 따라 장치가 `num_devices`개 있는 1차원 메시가 만들어집니다. GPU가 8개라면 메시는 장치 0부터 장치 7까지를 `"x"` 축의 위치 0~7에 매핑합니다.

**2. 샤딩 명세 정의하기.**

`PartitionSpec`은 각 텐서 차원을 메시에 걸쳐 어떻게 나눌지 JAX에 알려 줍니다:

```python
sharding = P(None, None, "x")
```

형태가 `(elems_per_thread, threads_per_block, num_blocks)`인 3차원 텐서의 경우는 다음과 같습니다:
- `None`: 첫 번째 차원을 샤딩하지 않습니다(스레드당 원소 수, 로컬로 유지)
- `None`: 두 번째 차원을 샤딩하지 않습니다(블록당 스레드 수, 로컬로 유지)
- `"x"`: 세 번째 차원(블록)을 `"x"` 축의 장치들에 샤딩합니다

따라서 장치가 8개이고 전체 블록이 128개라면, 각 장치는 자신의 로컬 블록 16개에 해당하는 형태 `(1, 256, 16)`의 텐서를 받습니다.

**3. 샤딩된 입력 만들기.**

`shard_map`에 `in_specs`를 전달하지 않으면 입력의 샤딩에서 이를 추론합니다. 그래서 처음부터 원하는 샤딩으로 입력을 만듭니다:

```python
a = jax.random.normal(
    jax.random.key(10),
    shape,
    dtype=jnp.float32,
    out_sharding=sharding,
)
b = jax.random.normal(
    jax.random.key(11),
    shape,
    dtype=jnp.float32,
    out_sharding=sharding,
)
```

이렇게 하면 계산과 일치하는 `P(None, None, "x")` 샤딩을 가진 배열이 만들어집니다.

샤딩되지 않은 배열을 만든 다음 명시적으로 배치해도 결과는 같습니다:

```python
from jax.sharding import NamedSharding

named_sharding = NamedSharding(mesh, sharding)

a = jax.random.normal(jax.random.key(10), shape, dtype=jnp.float32)
b = jax.random.normal(jax.random.key(11), shape, dtype=jnp.float32)

a = jax.device_put(a, named_sharding)
b = jax.device_put(b, named_sharding)
```

**4. `jax.shard_map`으로 장치별 코드 실행하기**

`jax.set_mesh`로 메시를 명시적으로 설정해 두면 `jax.shard_map`을 간결하게 작성할 수 있습니다:

```python
@jax.shard_map(out_specs=sharding)
def sharded_vector_add(a_shard, b_shard):
    call = cjax.cutlass_call(
        launch_vector_add,
        output_shape_dtype=jax.typeof(a_shard),
        use_static_tensors=True,
    )
    return call(a_shard, b_shard)
```

`sharded_vector_add` 안의 코드는 단일 GPU 버전과 똑같습니다. 평범한 텐서를 받아 같은 CUTLASS 커널을 호출합니다. 커널은 자신이 여러 GPU에서 실행되고 있다는 사실을 모릅니다. 커널 실행 전에 입력을 나누고 실행 후에 출력을 다시 합치는 일은 JAX가 처리합니다.

```{code-cell}
from jax.sharding import PartitionSpec as P

num_devices = len(jax.devices())
print(f"Number of devices: {num_devices}")

BLOCK = 256

mesh = jax.make_mesh((num_devices,), ("x",))

# 메시의 범위를 이 샤딩 데모로 한정하고 이후 셀로 새어 나가지
# 않도록 `jax.set_mesh`를 컨텍스트 관리자로 사용합니다.
with jax.set_mesh(mesh):
  # 커널은 3차원 텐서를 기대합니다: (elems_per_thread, threads, blocks)
  # 블록 축(마지막 차원)을 따라 샤딩합니다
  sharding = P(None, None, "x")

  @jax.shard_map(out_specs=sharding)
  def sharded_vector_add(a_shard, b_shard):
    call = cjax.cutlass_call(
        launch_vector_add,
        output_shape_dtype=jax.typeof(a_shard),
        use_static_tensors=True,
    )
    return call(a_shard, b_shard)

  # 3차원 텐서 (1, 256, total_blocks)를 만듭니다. total_blocks는 장치 수로 나누어떨어집니다
  blocks_per_device = 16
  total_blocks = blocks_per_device * num_devices
  shape = (1, BLOCK, total_blocks)

  a_m = jax.random.normal(
      jax.random.key(10),
      shape,
      dtype=jnp.float32,
      out_sharding=sharding,
  )
  b_m = jax.random.normal(
      jax.random.key(11),
      shape,
      dtype=jnp.float32,
      out_sharding=sharding,
  )

  print("a_m sharding:", a_m.sharding)
  print("b_m sharding:", b_m.sharding)

  c_m = sharded_vector_add(a_m, b_m)

  np.testing.assert_allclose(jnp.array(c_m), jnp.array(a_m + b_m), rtol=1e-5)
  n_total = int(np.prod(shape))
  print(f"Sharded Vector Add PASSED across {num_devices} devices (N={n_total})")
```

## `jax.export`로 CUTLASS 커널 내보내기

지금까지 작성한 모든 커널은 `@jax.jit` 함수 안에 있으며, 현재 Python 프로세스에서 컴파일되고 실행됩니다. `jax.export`를 사용하면 CUTLASS 커널이 포함된 JAX 함수를 직렬화하여 다른 머신으로 옮기거나 Python이 아닌 런타임에서 불러올 수 있습니다.

이 API는 JIT 컴파일된 함수를 받아 독립적으로 쓸 수 있는 직렬화된 산출물을 만듭니다. 이 산출물은 디스크에 저장하거나 네트워크로 전송하고, 원래의 Python 프로그램이 종료된 뒤에도 나중에 다시 불러올 수 있습니다. `jax.export`가 없으면 JAX 함수는 `jit`을 통해 같은 Python 프로세스 안에서만 컴파일하고 호출할 수 있습니다.

`jax.export`를 사용하면 다음을 얻을 수 있습니다:

- **직렬화**: 스테이징된 JAX 계산을 저장하고 재사용할 수 있는 바이너리 데이터(blob)로 바꿉니다
- **상호 운용성**: 향후 도구가 Python이 아닌 런타임(TensorFlow, C++, 다른 프레임워크)에서 이를 호출할 수 있습니다
- **StableHLO 출력**: 사전 컴파일(AOT), 배포, 크로스 플랫폼 상호 운용성에 유용합니다

CUTLASS 커널과 관련해서는 다음과 같은 특징이 있습니다:

- 내보낸 함수에는 CUTLASS 커널에 대한 **커스텀 호출**이 포함됩니다. `jax.export`는 보통 타깃이 안정적이라고 알려지지 않은 커스텀 호출의 직렬화를 거부합니다({ref}`jax-501-export` 참고). `get_export_disabled_safety_checks()`는 CUTLASS의 타깃을 허용하는 `disabled_checks` 항목을 반환합니다.
- **심볼릭 형태(symbolic shape)를** 사용하면 한 번 내보낸 산출물이 다시 내보낼 필요 없이 여러 입력 크기에서 동작합니다. (새로운 구체적 형태마다 처음 호출할 때 여전히 XLA가 컴파일합니다.) 내보낸 뒤에는 새로운 입력 형태에 대해 커널을 다시 컴파일할 필요가 없습니다.

### `jax.export`가 제공하는 것

- 함수의 **StableHLO 표현**(로우어링된 중간 표현)
- 함수의 입력과 출력에 대한 **메타데이터**
- 디스크에 저장하거나 네트워크로 전송할 수 있는 **직렬화된 바이너리 데이터**
- 원래 코드와 독립적으로 동작하는 **호출 가능 객체**(`rehydrated.call(...)`)

### 동작 방식

흐름은 다음과 같습니다:

```python
from jax import export
from cutlass.jax import get_export_disabled_safety_checks

# 1. JIT 컴파일된 함수를 내보냅니다
exported = jax.export.export(f, disabled_checks=get_export_disabled_safety_checks())

# 2. 시그니처(구체적 형태 또는 심볼릭 형태)에 맞게 특화하고 직렬화합니다
traced = exported(shape_dtype_spec, shape_dtype_spec)
blob = traced.serialize()

# 3. 나중에: 역직렬화하고 실제 데이터로 호출합니다
rehydrated = export.deserialize(blob)
result = rehydrated.call(a, b)
```

다음 예제는 [NVIDIA의 공식 내보내기 예제](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/dsl_tutorials/jax/cutlass_call_export.py)를 바탕으로 했습니다. CUTLASS 커널로 두 행렬을 더하고 `sigmoid`를 적용하는 함수를 내보낸 다음, 직렬화하고 역직렬화하여 결과를 검증합니다.

```{code-cell}
from cutlass.jax import get_export_disabled_safety_checks
from jax import export


# 원소별 덧셈(2차원, 1차원 인덱싱 사용)
@cute.kernel
def elementwise_add_kernel(gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor):
  """Per-thread kernel: 2-D element-wise add using flat indexing."""
  tidx, _, _ = cute.arch.thread_idx()
  bidx, _, _ = cute.arch.block_idx()
  bdim, _, _ = cute.arch.block_dim()

  thread_idx = bidx * bdim + tidx

  m, n = gA.shape

  if thread_idx < m * n:

    ni = thread_idx % n
    mi = thread_idx // n

    a_val = gA[mi, ni]
    b_val = gB[mi, ni]
    gC[mi, ni] = a_val + b_val


@cute.jit
def launch_elementwise_add(
    stream: cuda.CUstream,
    mA: cute.Tensor,
    mB: cute.Tensor,
    mC: cute.Tensor,
):
  num_threads_per_block = 256
  m, n = mA.shape
  elementwise_add_kernel(mA, mB, mC).launch(
      grid=((m * n + num_threads_per_block - 1) // num_threads_per_block, 1, 1),
      block=(num_threads_per_block, 1, 1),
      stream=stream,
  )


# CUTLASS 커널과 JAX 연산을 함께 사용하는 함수를 정의합니다.
# 2차원 텐서를 직접 받아 1차원으로 인덱싱하는 launch_elementwise_add를
# 사용합니다. 이 방식은 jax.export의 트레이싱과 호환됩니다.
@jax.jit
def f(a, b):
  call = cjax.cutlass_call(launch_elementwise_add, output_shape_dtype=a)
  return jax.nn.sigmoid(call(a, b))


# 참조 구현(순수 JAX)
@jax.jit
def ref_f(a, b):
  return jax.nn.sigmoid(a + b)


# --- 구체적 형태로 내보내기 ---
M, N = 512, 256
export_shape_dtype = jax.ShapeDtypeStruct((M, N), jnp.float32)

print(
    f"Exporting with input signature: ({export_shape_dtype},"
    f" {export_shape_dtype})"
)

# 함수를 내보냅니다. get_export_disabled_safety_checks()는 CUTLASS 커스텀
# 호출 타깃을 포함해도 안전하다고 JAX에 알려 줍니다
exported = jax.export.export(
    f, disabled_checks=get_export_disabled_safety_checks()
)
traced = exported(export_shape_dtype, export_shape_dtype)

# 바이트 데이터로 직렬화합니다
blob = traced.serialize()
print(f"Serialized computation: {len(blob):,} bytes")

# 역직렬화하고 실행합니다. 원래 함수와 독립적으로 동작합니다
rehydrated = export.deserialize(blob)

a = jax.random.normal(next(keys), (M, N), dtype=jnp.float32)
b = jax.random.normal(next(keys), (M, N), dtype=jnp.float32)

c = rehydrated.call(a, b)
c_ref = ref_f(a, b)

np.testing.assert_allclose(np.array(c), np.array(c_ref), rtol=1e-5)
print(f"Export + Deserialize PASSED (M={M}, N={N})")
print(f"  Max error: {float(jnp.max(jnp.abs(c - c_ref))):.2e}")
```

### 심볼릭 형태로 내보내기

구체적 형태를 사용하면 내보낸 산출물은 트레이싱할 때 사용한 정확한 차원에서만 동작합니다. **심볼릭 형태**는 이 제한을 없애 줍니다. 한 번 내보내면 다시 내보내지 않고도 호환되는 모든 차원으로 호출할 수 있습니다.

`export.symbolic_shape("a, b")`는 심볼릭 차원 변수를 만듭니다. 내보낸 함수는 이 변수들로 매개변수화되므로, 직렬화된 같은 바이너리 데이터가 `(512, 256)`, `(1024, 1024)`를 비롯한 어떤 형태에서도 동작합니다.

```{code-cell}
# --- 심볼릭 형태로 내보내기 ---
a_sym, b_sym = export.symbolic_shape("a, b")
symbolic_shape_dtype = jax.ShapeDtypeStruct((a_sym, b_sym), jnp.float32)

print(
    f"Exporting with symbolic signature: ({symbolic_shape_dtype},"
    f" {symbolic_shape_dtype})"
)

exported_sym = jax.export.export(
    f, disabled_checks=get_export_disabled_safety_checks()
)
traced_sym = exported_sym(symbolic_shape_dtype, symbolic_shape_dtype)
blob_sym = traced_sym.serialize()
print(f"Serialized computation: {len(blob_sym):,} bytes")

rehydrated_sym = export.deserialize(blob_sym)

# 직렬화된 같은 바이너리 데이터를 서로 다른 형태로 호출합니다.
# 이 바이너리 데이터는 M*N이 커널의 블록 크기(256)의
# 배수인 모든 (M, N)에서 동작합니다.
for shape in [(512, 256), (1024, 512), (2048, 1024)]:
  a = jax.random.normal(next(keys), shape, dtype=jnp.float32)
  b = jax.random.normal(next(keys), shape, dtype=jnp.float32)
  c = rehydrated_sym.call(a, b)
  c_ref = ref_f(a, b)
  np.testing.assert_allclose(np.array(c), np.array(c_ref), rtol=1e-5)
  print(f"  Symbolic export PASSED for shape {shape}")

print("All symbolic shape tests passed.")
```

## 요약

이 노트북에서는 `@cute.kernel`과 `@cute.jit`으로 Python에서 GPU 커널을 정의하는 방법, 텐서 및 스칼라 인자와 함께 `cutlass.jax.cutlass_call`로 JAX에서 커널을 호출하는 방법, 커널 퓨전, 타일 분할 GEMM, `jax.shard_map`을 사용한 여러 GPU로의 샤딩, `jax.export`를 사용한 직렬화를 다루었습니다.

CuTe DSL은 텐서 코어의 행렬 곱셈-누산(MMA) 명령어, 공유 메모리 레이아웃, 워프 수준 연산을 직접 제어해야 할 때 알맞은 도구입니다.
