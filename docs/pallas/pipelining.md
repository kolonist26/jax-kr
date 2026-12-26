---
jupyter:
  jupytext:
    formats: ipynb,md
    main_language: python
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.16.4
  kernelspec:
    display_name: Python 3
    name: python3
---

<!-- #region id="C93Xlf0DRW9H" -->

(pallas_software_pipelining)=

# 소프트웨어 파이프라이닝

<!--* freshness: { reviewed: '2026-10-27' } *-->

소프트웨어 파이프라이닝(pipelining)은 여러 비동기 작업 사이에 데이터 의존성이 있더라도 이들을 겹쳐서 실행하는 중요한 성능 최적화 기법입니다. 커널을 작성할 때 가장 흔한 형태의 파이프라이닝은 통신과 메모리 전송을 계산과 겹쳐서, 하드웨어 가속기가 데이터가 도착하기를 기다리며 멈추는 일이 없게 하는 것입니다. 따라서 이 튜토리얼에서는 통신과 계산의 파이프라이닝 문제에만 집중합니다. 먼저 문제를 개념적으로 살펴보고, 파이프라인을 작성하기 위한 Pallas API를 개괄한 다음, 이 API를 사용하는 현실적인 예제를 몇 가지 다룹니다.

이 튜토리얼은 파이프라이닝의 개념적 기초만 다룹니다. 플랫폼별 레퍼런스는 {ref}`pallas_tpu_pipelining` 또는 {ref}`pallas_mgpu_pipelining`을 참고하세요.

<!-- #endregion -->

```python id="YkOjspo5BKPD"
import jax
from jax import numpy as jnp
from jax import pallas as pl
import numpy as np
```

<!-- #region id="shnVghWUSvpx" -->
## 메모리 계층 구조

파이프라이닝을 개념적으로 이해하는 첫 단계는 사용할 수 있는 메모리의 종류와 그 사이의 장단점을 이해하는 것입니다. (CPU, GPU, TPU를 포함한) 대부분의 하드웨어 아키텍처는 용량과 지연 시간/대역폭을 서로 맞바꾸는 다양한 메모리 공간을 활용합니다. Pallas에서 주로 관심을 두는 것은 레지스터, SRAM, DRAM, 그리고 경우에 따라 네트워크 통신입니다:
- **레지스터**는 물리적으로 프로세서에 가장 가까운 메모리이며, 일반적으로 값을 레지스터에 직접 로드해야만 그 값으로 계산할 수 있습니다.
- **SRAM**(GPU에서는 공유 메모리/L1 및 L2 캐시, TPU에서는 VMEM이라고도 합니다)도 프로세서와 꽤 가까운 곳에 있지만 레지스터보다 용량이 큽니다. 최신 ML 가속기의 SRAM은 보통 10-100MB 범위입니다(TPU v5p에는 96MB의 VMEM이, H100 GPU에는 약 30MB의 L1 캐시와 50MB의 L2가 있습니다). SRAM에 접근하는 지연 시간은 레지스터에 접근할 때보다 10배 정도 길다고 보면 됩니다.
- **DRAM**(HBM이라고도 합니다)은 SRAM보다 용량이 훨씬 커서, 최신 ML 가속기에서는 보통 10-100GB 범위입니다. 하지만 접근 지연 시간은 SRAM에 비해 대략 10배 정도 깁니다.
- **네트워크** 통신은 워크로드가 커져 단일 장치의 DRAM 용량이 부족해지거나 병렬 계산을 활용하고 싶을 때 중요해집니다. 이 튜토리얼에서는 분산 파이프라이닝을 다루지 않습니다. 여러 장치에 걸친 파이프라인을 작성하는 방법은 [분산 TPU 커널](https://docs.jax.dev/en/latest/pallas/tpu/distributed.html) 가이드를 참고하세요.



<!-- d1eabbb4e925d283 -->
![메모리 계층 구조](../_static/pallas/pipelining_mem_hierarchy.svg)


<!-- #endregion -->

<!-- #region id="WvW6Lo7d2jfb" -->

HBM에 있는 값 X와 Y로 계산을 수행하려면 다음 과정이 필요합니다:

1. 값 x와 y를 SRAM으로 복사합니다.
2. SRAM에서 레지스터로 값을 로드합니다.
3. 계산을 실행하고 결과를 레지스터에 저장합니다.
4. 출력 레지스터의 값을 SRAM에 저장합니다.
5. SRAM의 출력 값을 HBM으로 다시 복사합니다.

바로 이 과정을 수행하는 Pallas 함수를 구현해 봅시다!
<!-- #endregion -->

```python executionInfo={"elapsed": 108, "status": "ok", "timestamp": 1744764235906, "user": {"displayName": "Justin Fu", "userId": "17543197034567316452"}, "user_tz": 420} id="IrPhDFnT3Nvw" outputId="8bc03872-fd9f-4610-9d53-d4b46be560f4"
# Note: This is a TPU example.

def add_matrices_kernel(x_sram_ref, y_sram_ref, z_sram_ref):
  # Load x and y from SRAM into registers
  x_regs = x_sram_ref[:, :]
  y_regs = y_sram_ref[:, :]
  # Execute a vectorized add
  z_regs = x_regs + y_regs
  # Store the output values in registers back into SRAM
  z_sram_ref[:, :] = z_regs


def add_matrices(x: jax.Array, y: jax.Array) -> jax.Array:
  # pallas_call will first allocate scratch buffers for `x` and `y` in SRAM.
  # It will then copy `x` and `y` from HBM into SRAM.
  z = pl.pallas_call(
      add_matrices_kernel, out_shape=jax.ShapeDtypeStruct.like(x)
  )(x, y)
  # pallas_call will also copy the output from SRAM back into HBM.
  return z


x, y = jnp.ones((512, 512)), jnp.ones((512, 512))
add_matrices(x, y)
```

<!-- #region id="gGjtwv9u3UNK" -->
여기서는 `add_matrices_kernel`과 `add_matrices`라는 두 함수를 작성했습니다.

`add_matrices_kernel`은 SRAM에 있는 `Refs`를 사용해 동작합니다. SRAM Ref에서 로드하면 레지스터에 있는 값이 만들어집니다. 레지스터의 값은 jax.Array처럼 동작하므로, `jnp`와 `jax.lax` 연산을 적용해 역시 레지스터에 있는 새 값을 만들 수 있습니다. 반환하려는 값이 만들어지면 출력 SRAM `Ref`에 저장합니다.

`add_matrices` 함수는 `jax.Array`를 받아 `jax.Array`를 반환합니다. 함수 안에서는 `x`와 `y`를 pallas_call에 전달합니다. `pallas_call`은 `x`와 `y`를 SRAM으로 복사하고, 커널이 사용할 SRAM 버퍼를 할당하는(출력 SRAM 버퍼인 `z_vmem_ref`의 할당 포함) 역할을 합니다. 커널 함수의 실행이 끝나면 `pallas_call`은 `z_vmem_ref`의 값을 HBM으로 복사하며, 그 결과가 출력 `jax.Array`가 됩니다.

Pallas는 SRAM 같은 저수준 메모리 공간에 접근할 수 있게 해 주지만, 성능이 좋은 커널을 작성하려면 여러 메모리 공간을 더 신중하게 활용해야 합니다. 예를 들어 다음 두 가지를 모두 고려해야 합니다:

- **메모리 용량**. SRAM은 작습니다! 배열이 너무 크면 입력이 SRAM에 들어가지 않으므로 위 커널은 동작하지 않습니다. 참고로 `f32[2048, 2048]` 배열은 16MiB이므로, 위 커널은 적당한 크기의 배열까지만 감당할 수 있습니다.

- **메모리 대역폭**. HBM과 SRAM 사이의 복사는 적어도 대부분의 계산 명령어에 비하면 오래 걸립니다. 위의 `add_matrices` 함수는 실제로 덧셈을 수행하는 것보다 HBM과 SRAM 사이에서 복사하는 데 더 많은 시간을 쓸 가능성이 높습니다.

이 두 가지 제약을 염두에 두고, 가속기에서 성능을 끌어내는 전략을 다시 생각해야 합니다.


<!-- #endregion -->

<!-- #region id="0Ebs2pCDgsEW" -->
## 파이프라이닝 기초


계층 구조에 있는 각 메모리의 장점을 살려서, HBM에 저장된 큰 배열을 다루면서도 빠른 SRAM을 계산에 활용하려면 어떻게 해야 할까요? 파이프라이닝은 정확히 이를 가능하게 하는 매우 일반적인 프로그래밍 패턴입니다. 다만 문제를 병렬로 겹쳐 실행할 수 있는 더 작은 하위 문제로 변환해야 합니다.

파이프라이닝의 첫 단계는 문제를 SRAM에 들어갈 수 있는 더 작은 하위 문제로 나누는 것입니다. 예를 들어 원소별 연산은 원본 배열을 한 번에 한 슬라이스씩 처리하도록 쉽게 변환할 수 있으며, 그러면 다음 세 단계(스테이지라고도 합니다)가 됩니다:

1. **copy_in**: 슬라이스 `A[i]`를 HBM에서 SRAM `X`로 복사합니다.
2. **compute**: `X`를 레지스터로 로드하고, 결과를 계산해 SRAM `Y`에 저장합니다.
3. **copy_out**: 결과 `Y`를 HBM `A[i]`로 다시 복사합니다.

1-3단계 사이에는 데이터 의존성이 있어서 이들을 단순히 겹칠 수는 없습니다. (2)단계를 시작하기 전에 (1)단계가 끝나야 하고, 나머지도 마찬가지이기 때문입니다. 하지만 하위 문제의 서로 다른 호출 사이에는 데이터 의존성이 없습니다. 즉 블록 `A[i]`에 대해 (2)단계를, 블록 `A[i-1]`에 대해 (3)단계를 실행하는 동안 블록 `A[i+1]`에 대해 (1)단계를 실행할 수 있습니다.



<!-- #endregion -->

<!-- #region id="8vCtShhBjzTd" -->

![파이프라이닝 예](../_static/pallas/pipelining_example.svg)

<!-- #endregion -->

<!-- #region id="Qs3F--kwiOJm" -->
위 그림은 이상적인 파이프라인 프로그램이 시간에 따라 어떻게 스케줄링될 수 있는지 보여 줍니다. 핵심은 커널의 대부분에서 복사 작업이 계산 작업과 병렬로 실행된다는 점입니다. 즉 이상적으로는 HBM/SRAM 간 전송 비용을 계산 뒤에 "숨기고", 프로세서가 최대한 쉬지 않고 일하게 할 수 있습니다.

초기 시작 시간과 마지막 정리 시간은 "버블(bubble)"이라고 하며, 이때는 파이프라인이 "채워지거나" "비워지는" 중이라 일부 스테이지만 실행됩니다. 대부분의 시간은 파이프라인의 "정상 상태(steady state)" 구간에서 쓰이며, 여기서는 각 파이프라인 스테이지가 하위 문제의 서로 다른 반복에 대해 병렬로 실행됩니다. 더 일반적인 파이프라이닝에서는 N중 병렬성(N은 스테이지 수)을 달성하는 것이 목표지만, 커널 파이프라이닝에서는 보통 메모리 대역폭이나 처리 속도 중 하나가 병목이 됩니다. 따라서 커널 파이프라이닝의 목표는 대개 프로세서의 FLOPs/s를 최대한 활용하는 것, 다시 말해 어느 시점에서든 `compute` 블록이 항상 활성 상태이도록 하는 것입니다. 위 그림에서는 8개 시간 슬롯 중 6개에서 compute 블록이 활성 상태이므로, 각 compute 시간 슬롯에서 프로세서를 완전히 활용한다고 가정하면 프로세서 활용률은 75%입니다.
<!-- #endregion -->

<!-- #region id="ZcSzl4N6pPbG" -->
### 이중 버퍼 파이프라인 유도하기

이제 의사 코드로 파이프라인을 어떻게 구현할 수 있는지 살펴봅시다. 다음과 같은 원소별 프로그램을 생각해 보세요. `copy_in` 명령어로 HBM에서 값(`A[i]`)을 로드하고, 결과에 1을 더한 다음, `copy_out`으로 결과를 HBM에 다시 저장합니다:

<pre>
for i in range(N):
  copy_in(A[i], X)
  Y = X + 1
  copy_out(Y, A[i])
</pre>
이 방식의 문제는 `copy_in`과 `copy_out`이 일반적으로 블로킹 연산이라는 점입니다. 그래서 GPU/TPU가 유휴 상태인 채로 복사가 끝나기를 기다려야 하고, 그다음에는 메모리가 유휴 상태인 채로 계산을 수행해야 합니다. 원하는 것은 현재 반복의 계산을 수행하는 동안 다음 반복에 필요한 입력 값을 비동기로 "미리 가져와서(pre-fetch)" 계산과 메모리 통신이 동시에 일어나게 하는 것입니다.

앞으로 할 코드 변환을 이해하기 쉽도록 N=4에 대해 루프를 펼치고, 비동기성을 표현할 수 있게 복사 명령어를 별개의 `copy_start`와 `copy_wait` 연산으로 분해해 봅시다:
<pre>
  # 반복 1
  copy_in_start(A[0], X)
  copy_in_wait(X)
  Y = X + 1
  copy_out_start(Y, A[0])
  copy_out_wait(Y)

  # 반복 2
  copy_in_start(A[1], X)
  copy_in_wait(X)
  Y = X + 1
  copy_out_start(Y, A[1])
  copy_out_wait(Y)

  # 반복 3
  copy_in_start(A[2], X)
  copy_in_wait(X)
  Y = X + 1
  copy_out_start(Y, A[2])
  copy_out_wait(Y)

  # 반복 4
  copy_in_start(A[3], X)
  copy_in_wait(X)
  Y = X + 1
  copy_out_start(Y, A[3])
  copy_out_wait(Y)
</pre>

루프를 펼치고 나면 파이프라이닝 변환은 간단합니다. `copy_start` 명령어를 가능한 한 일찍 실행하고, `copy_wait`은 가능한 한 늦게(값이 필요하기 직전에) 실행하면 됩니다. 하지만 현재 상태의 루프에는 X를 통한 가짜 데이터 의존성이 있습니다. X를 계산에 사용하는 동시에 X로 비동기 복사를 수행하면 경쟁 상태(race condition)가 생길 수 있으므로 그렇게 할 수 없습니다. 따라서 각 입력 X와 각 출력 Y마다 버퍼를 2개씩 두는 **다중 버퍼링(multiple-buffering)** 기법을 사용할 수 있습니다. 버퍼가 2개이면 `copy_in_start`를 한 반복 앞으로 당길 수 있고(버퍼가 3개이면 두 반복을 당길 수 있고, 그 이상도 마찬가지입니다), 루프를 다음과 같이 다시 쓸 수 있습니다:
<pre>
  # 프롤로그
  <b>copy_in_start(A[0], X[0])</b>
  
  # 반복 1
  <b>copy_in_start(A[1], X[1])</b>
  copy_in_wait(X[0])
  Y[0] = X[0] + 1
  copy_out_start(Y[0], A[0])
  copy_out_wait(Y[0])

  # 반복 2 - 정상 상태
  <b>copy_in_start(A[2], X[0])</b>
  copy_in_wait(X[1])
  Y[1] = X[1] + 1
  copy_out_start(Y[1], A[1])
  copy_out_wait(Y[1])

  # 반복 3 - 정상 상태
  <b>copy_in_start(A[3], X[1])</b>
  copy_in_wait(X[0])
  Y[0] = X[0] + 1
  copy_out_start(Y[0], A[2])
  copy_out_wait(Y[0])

  # 반복 4 - copy-in 없음
  copy_in_wait(X[1])
  Y[1] = X[1] + 1
  copy_out_start(Y[1], A[3])
  copy_out_wait(Y[1])
</pre>

다음으로 `copy_out_wait`을 가능한 한 늦게, 즉 이후 루프 반복에서 Y에 써야 하기 직전으로 미룰 수 있습니다.

<pre>
  # 프롤로그
  copy_in_start(A[0], X[0])
  
  # 반복 1
  copy_in_start(A[1], X[1])
  copy_in_wait(X[0])
  Y[0] = X[0] + 1
  copy_out_start(Y[0], A[0])

  # 반복 2 - 정상 상태
  copy_in_start(A[2], X[0])
  copy_in_wait(X[1])
  Y[1] = X[1] + 1
  copy_out_start(Y[1], A[1])
  <b>copy_out_wait(Y[0])</b>

  # 반복 3 - 정상 상태
  copy_in_start(A[3], X[1])
  copy_in_wait(X[0])
  Y[0] = X[0] + 1
  copy_out_start(Y[0], A[2])
  <b>copy_out_wait(Y[1])</b>

  # 반복 4 - copy-in 없음
  copy_in_wait(X[1])
  Y[1] = X[1] + 1
  copy_out_start(Y[1], A[3])
  <b>copy_out_wait(Y[0])</b>

  # 에필로그
  <b>copy_out_wait(Y[1])</b>
</pre>

마지막으로 펼친 루프를 다시 for 루프로 되돌리면 다음과 같은 파이프라인 루프가 됩니다:

```
# 프롤로그
copy_in_start(A[0], X[0])

# 메인 루프
for i in range(N):
  cur_slot = i % 2
  next_slot = (i + 1) % 2

  if i+1 < N:
    copy_in_start(A[i+1], X[next_slot])
  
  copy_in_wait(X[cur_slot])
  Y[cur_slot] = X[cur_slot] + 1
  copy_out_start(Y[cur_slot], A[i])

  if i > 0:
    copy_out_wait(Y[next_slot])

# 에필로그
copy_out_wait(Y[1])
```

이 루프를 더 다양한 계산을 처리하도록 일반화하려고 하면, 본질적으로 파이프라인에 세 가지 정보를 지정해야 한다는 것을 알 수 있습니다:

- **grid**: 계산할 하위 문제의 수를 지정하는 for 루프의 경계입니다. 이 예제에서는 크기가 `(N,)`인 1차원 그리드를 사용했습니다.
- **kernel**: 입력이 SRAM에 로드된 뒤 실제로 이루어지는 계산입니다. 이 예제에서는 원소별 덧셈 `Y = X + 1`을 수행했습니다.
- **data_slices**: 하위 문제를 HBM 버퍼의 해당 슬라이스에 대응시킵니다. 이 예제에서 데이터 슬라이스는 항등 함수 `lambda i: i`였습니다.

사용자가 이런 정보를 지정할 수 있게 하면 이 패턴을 따르는 다양한 프로그램을 작성할 수 있습니다:
```python
def double_buffered_pipeline(
    grid: tuple[int, ...],
    kernel: Callable,
    in_slices: Callable,
    out_slices: Callable):
  # 프롤로그
  copy_in_start(in_hbm[in_slices(0)], in_sram[0])

  # 메인 루프
  grid_size = prod(grid)
  for i in range(grid_size):
    cur_slot = i % 2
    next_slot = (i + 1) % 2
    if (i + 1) < grid_size:
      copy_in_start(in_hbm[in_slices(i+1)], in_sram[next_slot])
    copy_in_wait(in_sram[cur_slot])

    kernel(in_sram[cur_slot], out_sram[cur_slot])

    copy_out_start(out_sram[cur_slot], out_hbm[out_slices(i)])
    if i > 0:
      copy_out_wait(out_sram[next_slot])

  # 에필로그
  last_slot = (grid_size - 1) % 2
  copy_out_wait(out_sram[last_slot])
```
<!-- #endregion -->

<!-- #region id="ziBuvv8jDgxo" -->
파이프라인 루프를 수동으로 구현하는 방법을 살펴보았으니, 이제 Pallas API를 사용하는 방법을 알아봅시다.
<!-- #endregion -->

<!-- #region id="niMr39cPkJ2m" -->
## Pallas 파이프라이닝 API

Pallas는 여러 버퍼를 관리하고 비동기 통신을 계산과 겹치는 상용구 코드를 추상화한 파이프라이닝 API를 제공합니다. 이 API의 기초는 {ref}`pallas_grids_and_blockspecs`에서 다루므로, 여기서는 내용의 완결성을 위해 API를 간단히 훑어보고 파이프라이닝을 사용할 때 마주치는 몇 가지 날카로운 모서리를 설명합니다.


### 그리드

프로그램 **그리드**는 하위 문제의 수를 배열 형태로 지정하는 정수 튜플입니다. 파이프라인의 구조는 그리드의 각 값이 각 루프의 경계가 되는 중첩 for 루프로 이해할 수 있습니다.

```
# 그리드 (N, M, K)의 경우
for n in range (N):
  for m in range(M):
    for k in range(K):
      kernel()
```

커널은 총 `prod(grid)`번 호출됩니다. 자세한 내용은 [그리드와 BlockSpec](https://docs.jax.dev/en/latest/pallas/grid_blockspec.html#grid-a-k-a-kernels-in-a-loop)을 참고하세요.

### BlockSpec

BlockSpec은 각 하위 문제에서 커널로 복사되는 데이터의 크기와 슬라이스를 지정합니다. `pl.BlockSpec`의 기본 생성자에는 데이터 슬라이스의 크기인 `block_shape`와, 현재 하위 문제의 프로그램 ID를 받아 원본 버퍼에 대한 *블록 단위(blocked)* 인덱스를 출력하는 함수인 `index_map`을 지정합니다. 블록 단위 인덱스는 원본 버퍼를 `block_shape` 형태의 블록으로 나누었다고 할 때 각 반복에서 어떤 블록을 복사할지 지정합니다. `memory_space` 인자는 입력을 어떤 메모리 공간으로 복사할지 지정하며, 기본값은 SRAM입니다.

```python
pl.BlockSpec(
  block_shape: tuple[int, ...],
  index_map: Callable,
  memory_space: pl.MemorySpace
)
```
BlockSpec은 커널의 입력마다, 그리고 출력마다 하나씩 있어야 합니다. 자세한 내용은 [그리드와 BlockSpec](https://docs.jax.dev/en/latest/pallas/grid_blockspec.html#grid-a-k-a-kernels-in-a-loop)을 참고하세요.

### 커널

커널 함수는 각 하위 문제에서 어떤 계산을 수행할지 지정합니다. 커널 함수는 출력을 반환하지 않아야 하며, 모든 출력은 커널에 전달된 출력 버퍼에 써야 합니다. 모든 입력 및 출력 버퍼는 기본적으로 SRAM 버퍼입니다(사용자가 해당 `BlockSpec`에 `memory_space`를 지정해 동작을 바꾼 경우는 예외입니다).

```python
def kernel(*input_buffers, *output_buffers):
  # ... 계산을 수행합니다
  # ... 결과를 출력 버퍼에 저장합니다
```

커널 안에서는 `pl.program_id(grid_axis: int)`로 현재 하위 문제의 인덱스를 조회할 수 있습니다.


### pallas_call

`pl.pallas_call` 함수는 Pallas의 주요 진입점이며, 그리드와 BlockSpec이 제공되면 파이프라인 방식으로 실행합니다. 시그니처는 다음과 같습니다:
```python
def pallas_call(
  kernel,
  grid: tuple[int, ...],
  in_specs: Sequence[PyTree[BlockSpec]],
  out_specs: PyTree[BlockSpec],
  out_shape: PyTree[jax.ShapeDtypeStruct],
) -> Callable:
```
`pallas_call`은 호출 가능한 함수를 반환하며, 이 함수를 입력 값으로 호출하면 `out_shape`와 같은 형태의 출력을 반환합니다.

`in_specs`, `out_specs`, `out_shape`는 각각 해당 원소 타입의 pytree입니다. `in_specs`와 커널에 제공되는 입력 버퍼의 pytree는 서로 일치해야 하며, `out_specs`와 `out_shape`의 pytree도 서로 일치해야 합니다.

<!-- #endregion -->

<!-- #region id="0mHZ63eAq_8j" -->
### 예제: 원소별 커널 다시 보기

튜토리얼 처음에 나온 `add_matrices_kernel`을 다시 살펴보되, 이번에는 파이프라이닝을 사용해 봅시다. HBM에 있는 형태가 `f32[4096, 4096]`인 두 입력 배열을 더합니다. 하위 문제로는 입력을 `block_shape=(512, 512)` 블록으로 나누고, 커널에서 한 번에 두 블록만 더합니다. 덧셈은 원소별 연산이므로 각 `index_map`은 모두 같으며, `i, j`번째 반복에서 `i, j`번째 블록을 선택합니다.
<!-- #endregion -->

```python id="iqr_qjONAHN9"
# 참고: TPU 예제입니다.

total_shape = (4096, 4096)
block_shape = (512, 512)

def add_matrices_pipelined_kernel(x_ref, y_ref, o_ref):
  o_ref[...] = x_ref[...] + y_ref[...]

def add_matrices_pipelined(x: jax.Array, y: jax.Array):
  return pl.pallas_call(
    add_matrices_pipelined_kernel,
    grid=tuple(total // block for (total, block) in zip(total_shape, block_shape)),
    in_specs=[
      pl.BlockSpec(block_shape, index_map=lambda i, j: (i, j)),
      pl.BlockSpec(block_shape, index_map=lambda i, j: (i, j))
    ],
    out_specs=pl.BlockSpec(block_shape, index_map=lambda i, j: (i, j)),
    out_shape=jax.ShapeDtypeStruct(total_shape, dtype=jnp.float32),
  )(x, y)

x = jax.random.uniform(jax.random.key(0), total_shape, dtype=jnp.float32)
y = jax.random.uniform(jax.random.key(1), total_shape, dtype=jnp.float32)
result = add_matrices_pipelined(x, y)
np.testing.assert_array_equal(
    result, x + y
)
```

<!-- #region id="UWHD0_qm6DL7" -->
이 API를 사용하면 파이프라인 커널을 작성하는 데 필요한 코드가 처음의 단순한 덧셈 커널보다 몇 줄 더 많지 않습니다!
<!-- #endregion -->

<!-- #region id="BZ-4U6Cv6cvU" -->
### 커널 매개변수화하기

커널의 블록 형태를 매개변수로 만드는 것은 흔한 일입니다. 블록 크기는 Pallas 커널의 성능을 최적화할 때 조정할 가장 중요한 매개변수라고 할 수 있습니다! 블록 크기로 파이프라인을 제어할 수 있기 때문입니다(예를 들어 더 작은 블록을 선택하면 파이프라인 루프의 반복 횟수가 늘고 반복마다 할 일은 줄어듭니다). 이를 위한 함수를 작성해 봅시다:
<!-- #endregion -->

```python id="RZTAiwrZ6srD"
def add_matrices_pipelined_param(
    x: jax.Array, y: jax.Array, *, bm: int = 256, bn: int = 256
) -> jax.Array:
  m, n = x.shape
  block_spec = pl.BlockSpec((bm, bn), lambda i, j: (i, j))
  return pl.pallas_call(
      add_matrices_kernel,
      out_shape=x,
      in_specs=[block_spec, block_spec],
      out_specs=block_spec,
      grid=(m // bm, n // bn),
  )(x, y)

np.testing.assert_array_equal(
    add_matrices_pipelined_param(x, y, bm=256, bn=256), x + y
)
np.testing.assert_array_equal(
    add_matrices_pipelined_param(x, y, bm=128, bn=128), x + y
)
np.testing.assert_array_equal(
    add_matrices_pipelined_param(x, y, bm=512, bn=512), x + y
)
```

<!-- #region id="vO8VkbYj_ral" -->
## 날카로운 모서리

파이프라이닝은 단순히 루프에서 커널 함수를 호출하는 것으로 생각해도 거의 맞지만, 중간 버퍼를 사용하는 데서 비롯되는 날카로운 모서리가 몇 가지 있습니다. 이들은 사용자에게 완전히 가려져 있지 않아 찾기 어려운 버그를 일으킬 수 있습니다.

### 버퍼 다시 방문하기

일반적으로 따르면 좋은 경험칙은 **커널 함수에 전달된 입력 버퍼는 읽기 전용으로, 출력 버퍼는 쓰기 전용으로 취급하는 것**입니다.

입력에 쓰거나 출력에서 읽으면 대부분의 경우 잘못된 결과가 나옵니다. 커널에 전달되는 SRAM 버퍼에는 원본 HBM 버퍼에 있는 데이터의 복사본만 들어 있기 때문입니다. 입력 SRAM 버퍼를 업데이트해도 그 결과는 HBM에 다시 쓰이지 않고, 출력 버퍼를 업데이트해도 업데이트된 값은 SRAM으로 읽어 들여지지 않습니다. 이 문제는 일반적으로 캐시를 사용할 때 겪는 데이터 불일치(staleness) 문제와 비슷합니다.

버퍼에 읽기와 쓰기가 모두 지원되는 경우는 두 가지입니다. 하나는 (다음에 설명할) 누적이고, 다른 하나는 `pallas_call`에 `input_output_aliases` 인자를 전달해 입력 버퍼와 출력 버퍼의 쌍을 입출력 앨리어스로 표시하는 경우입니다.


### 리덕션과 누적

**리덕션/누적은 그리드의 마지막(가장 안쪽) 차원에 대해서만 수행해야 하며, 버퍼는 먼저 수동으로 초기화해야 합니다.**

리덕션은 파이프라인이 출력 버퍼에 대한 읽기와 쓰기를 모두 지원하는 몇 안 되는 경우 중 하나이지만, 이것이 동작하는 이유는 미묘합니다. Pallas 파이프라인 이미터(emitter)는 연속된 두 반복의 데이터 슬라이스가 같으면 해당 버퍼에 `copy_in`/`copy_out`을 실행하지 않는 최적화를 수행합니다. 즉 이전 반복에서 사용한 것과 같은 SRAM 버퍼가 다음 반복에서 다시 커널에 전달되므로, 출력 버퍼에 쓴 내용이 다음 반복에서 보이게 됩니다. 데이터 슬라이스가 바뀌면 최종적으로 누적된 SRAM 버퍼가 HBM에 쓰입니다. 리덕션을 그리드의 마지막 차원에 대해 수행해야 하는 이유도 여기에 있습니다. 출력 버퍼가 SRAM에 있는 동안 가장 안쪽 루프에서 누적을 모두 끝낸 다음, 이를 HBM에 쓰고 그 출력 블록은 다시 건드리지 않아야 하기 때문입니다.

구체적인 예로, `(8, 1024, 1024)` 배열을 첫 번째 축을 따라 `(1024, 1024)` 배열로 리듀스하는 다음 계산을 생각해 봅시다.






<!-- #endregion -->

```python executionInfo={"elapsed": 244, "status": "ok", "timestamp": 1744763773938, "user": {"displayName": "Justin Fu", "userId": "17543197034567316452"}, "user_tz": 420} id="4qz1ET-_f9fJ" outputId="e43067ef-933a-45a5-912a-e224151cfa60"
x = jnp.ones((8, 1024, 1024))
jnp.sum(x, axis=0)
```

<!-- #region id="yX762DRrgCOG" -->
`pallas_call`로 이를 수행하려면 크기가 `(8,)`인 그리드를 사용하고 각 반복 i에서 `x[i]`를 SRAM으로 로드하면 됩니다. 그런 다음 `x[i]`를 출력 SRAM 버퍼에 더합니다. 먼저 단순하게 구현해 봅시다.
<!-- #endregion -->

```python executionInfo={"elapsed": 79, "status": "ok", "timestamp": 1744763774254, "user": {"displayName": "Justin Fu", "userId": "17543197034567316452"}, "user_tz": 420} id="ZEi1_vQVf-81" outputId="581744b7-ddc1-4dc1-98ec-03c852772eda"
# Note: This is a TPU example.

# Warning: this implementation is incorrect!
def incorrect_sum_kernel(x_ref, o_ref):
  o_ref[...] += x_ref[...]

def incorrect_sum(x: jax.Array,
              block_size: tuple[int, ...] = (256, 256)) -> jax.Array:
  reduction_size, *out_shape = x.shape
  grid = (reduction_size, *(out // blk for out, blk in zip(out_shape, block_size)))
  return pl.pallas_call(
      incorrect_sum_kernel,
      grid=grid,
      # None in `block_shape` means we pick a size of 1 and squeeze it away
      in_specs=[pl.BlockSpec((None, *block_size), lambda i, j, k: (i, j, k))],
      out_specs=pl.BlockSpec(block_size, lambda i, j, k: (j, k)),
      out_shape=jax.ShapeDtypeStruct(out_shape, x.dtype),
  )(x)

result = incorrect_sum(x)
print(result)
```

<!-- #region id="MglScPDD9618" -->
완전히 잘못된 결과입니다!

이 커널에는 두 가지 오류가 있습니다. 첫째, 마지막 그리드 차원이 아니라 첫 번째 그리드 차원을 따라 누적하고 있습니다. 둘째, `o_ref`에는 처음에 쓰레기 값이 들어 있으므로 누적을 시작하기 전에 0으로 초기화해야 합니다.

이 두 가지 문제를 고치면 다음과 같이 올바른 커널이 됩니다. 이 새 커널에서는 `@pl.when`을 사용해, 리덕션 축의 프로그램 ID가 `0`인지, 즉 새 출력 블록에 누적을 시작하는 시점인지 확인하는 조건문을 만듭니다. 또한 리덕션 차원을 `grid`의 마지막 축으로 옮겼습니다.
<!-- #endregion -->

```python executionInfo={"elapsed": 104, "status": "ok", "timestamp": 1744763774523, "user": {"displayName": "Justin Fu", "userId": "17543197034567316452"}, "user_tz": 420} id="XtgD4nMa9_Bd" outputId="9ef07cdf-9e22-4dc8-c17f-c96172639801"
# Note: This is a TPU example.

def correct_sum_kernel(x_ref, o_ref):
  @pl.when(pl.program_id(2) == 0)
  def _():
    o_ref[...] = jnp.zeros_like(o_ref)
  o_ref[...] += x_ref[...]

def correct_sum(x: jax.Array,
              block_size: tuple[int, ...] = (256, 256)) -> jax.Array:
  reduction_size, *out_shape = x.shape
  # We moved the reduction to the last axis of the grid.
  grid = (*(out // blk for out, blk in zip(out_shape, block_size)), reduction_size)
  return pl.pallas_call(
      correct_sum_kernel,
      grid=grid,
      # None in `block_shape` means we pick a size of 1 and squeeze it away
      in_specs=[pl.BlockSpec((None, *block_size), lambda i, j, k: (k, i, j))],
      out_specs=pl.BlockSpec(block_size, lambda i, j, k: (i, j)),
      out_shape=jax.ShapeDtypeStruct(out_shape, x.dtype),
  )(x)

result = correct_sum(x)
print(result)
```

<!-- #region id="BckuFg6qcnVw" -->

## 성능 분석하기

파이프라인 커널의 성능은 어느 정도일까요? 답은 하드웨어의 병목이 어디에 있는지에 따라 달라집니다. 주로 관심을 두는 값은 세 가지입니다:
- **메모리 지연 시간** $α$: 메모리 전송의 최소 지연 시간입니다.
- **메모리 대역폭** $β$: HBM에서 SRAM으로 전송할 수 있는 속도이며, 단위는 바이트/초입니다.
- **FLOP/s** $F$: 초당 부동소수점 연산 수, 즉 프로세서가 1초에 수행할 수 있는 계산 횟수입니다.

처리 속도 FLOPs/s가 병목이면 프로그램이 **계산 바운드(compute-bound)** 상태라고 하고, 대역폭이나 지연 시간이 병목이면 **메모리 바운드(memory-bound)** 상태라고 합니다. 일반적으로 목표는 커널을 계산 바운드 상태로 최적화하는 것, 즉 하드웨어가 제공하는 처리 능력을 모두 활용하는 것입니다.

커널 반복마다 $X$바이트의 메모리 전송이 필요하고 $Y$번의 부동소수점 연산을 실행하는 프로그램을 생각해 봅시다. $X$와 $Y$의 비율은 계산의 종류에 따라 다릅니다. 덧셈이나 곱셈 같은 원소별 연산에서는 둘이 똑같이 늘어납니다. 하지만 행렬 곱셈 같은 연산에서는 문제 크기에 대해 계산이 세제곱으로 늘어나는 반면 메모리는 제곱으로 늘어납니다.

**계산 바운드** 영역에서 $N$번 반복하는 파이프라인에는 $(\alpha + X/\beta) + N (Y/F)$초가 걸립니다. 첫 번째 항은 초기 버블의 비용을 나타내고(끝에도 버블이 있으면 2를 곱합니다), 두 번째 항은 파이프라인 정상 상태의 총 시간을 나타냅니다. N이 크고 긴 파이프라인을 만들 만큼 작업이 충분하다고 가정하면, 실행 시간을 지배하는 요인은 가속기의 처리 속도 $F$입니다.


<!-- #endregion -->

<!-- #region id="NDY4mcae_nMO" -->

![계산 바운드 파이프라이닝](../_static/pallas/pipelining_compute_bound.svg)

<!-- #endregion -->

<!-- #region id="HFWcaAudW4z1" -->
**메모리 바운드** 영역에서는 문제가 지연 시간인지 대역폭인지 파악하는 것이 유용합니다. 대역폭이 병목이면 총 실행 시간은 $\alpha + N(X / \beta)$초입니다. 지연 시간 바운드 영역과 달리, 대역폭이 이미 포화 상태이므로 메모리 복사가 순차적으로 일어납니다. 메모리 바운드 상태에서는 프로세서가 유휴 상태가 되는 시간이 생기므로 일반적으로 이상적이지 않으며, 대부분의 하드웨어 구성에서 메모리 대역폭 $\beta$는 처리 속도 $F$보다 몇 자릿수나 느립니다.
<!-- #endregion -->

<!-- #region id="gqcCDsGg_sca" -->

![대역폭 바운드 파이프라이닝](../_static/pallas/pipelining_bandwidth_bound.svg)

<!-- #endregion -->

<!-- #region id="V4YQCZf1W7X5" -->
병목이 대역폭이 아니라 지연 시간인 경우에는 파이프라인 스테이지를 추가해 문제를 해결할 수 있습니다. 대신 더 많은 버퍼를 저장할 SRAM이 추가로 필요합니다. 스테이지가 충분하면 파이프라인의 정상 상태에서 어떤 병목에 먼저 부딪히느냐에 따라 문제는 다시 계산 바운드나 대역폭 바운드가 됩니다. 하지만 다단계 파이프라인의 단점은 버블의 크기가 스테이지 수에 비례한다는 것입니다. 따라서 버블이 전체 실행 시간에서 큰 비중을 차지하지 않도록 파이프라인을 충분히 길게 만드는 것이 중요합니다.

<!-- #endregion -->

<!-- #region id="Sj5PFl0s_yc6" -->

![다단계 파이프라인과 지연 시간](../_static/pallas/pipelining_latency_multistage.svg)

<!-- #endregion -->

<!-- #region id="ar4NVxxFfKEb" -->
TPU용 Pallas는 이중 버퍼링만 지원합니다. TPU 프로그램은 더 큰 블록 크기로 동작할 수 있고, 보통 이중 버퍼링만으로도 지연 시간을 감추기에 충분하기 때문입니다. GPU에서는 Mosaic GPU 백엔드에서 (파이프라인 이미터의 인자를 통해) 파이프라인 스테이지 수를 지정할 수 있습니다. 자세한 내용은 플랫폼별 파이프라이닝 문서를 참고하세요.
<!-- #endregion -->
