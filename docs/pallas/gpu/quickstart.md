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

(pallas-gpu-quickstart)=
# 빠른 시작: GPU

이 빠른 시작 문서에서는 Mosaic GPU를 사용해 NVIDIA GPU용 Pallas 커널을 작성하는 방법을 소개합니다. 예제는 Hopper(H100) GPU를 대상으로 하지만, 핵심 개념인 메모리 공간(memory space), 그리드(grid), 파이프라이닝(pipelining)은 지원되는 모든 GPU 세대에 적용됩니다.

```python
import jax
import jax.numpy as jnp
from jax import pallas as pl
from jax.pallas import mosaic_gpu as plgpu
```

## 프로그래밍 모델

Mosaic GPU에서 각 Pallas "스레드"는 워프그룹(warpgroup) 하나에 해당합니다(워프 4개 = CUDA 스레드 128개). 배열을 다루는 직선형(straight-line) 코드를 작성하면 워프그룹이 이를 락스텝(lockstep)으로 실행하므로, CUDA 스레드를 개별적으로 관리할 필요가 없습니다.

## GPU 메모리 공간

Pallas 커널은 JAX의 가변 배열 참조인 **Ref**를 통해 메모리에 접근합니다. GPU에서 각 Ref는 특정 **메모리 공간**에 위치합니다:

- **GMEM**(전역 메모리 / HBM): 크고 느립니다. 커널의 입력과 출력에 사용합니다.
- **SMEM**(공유 메모리): 작고 빠르며 SM마다 있습니다. 한 블록 안의 스레드들이 공유하며, 텐서 코어(Tensor Core) 연산에 쓸 데이터를 준비해 두는 데 사용합니다.
- **TMEM**(텐서 메모리): 빠르며 SM마다 있습니다. 텐서 코어 연산에 사용합니다(Blackwell GPU에서만 사용할 수 있습니다).

Hopper에서 텐서 코어 작업의 일반적인 데이터 흐름은 다음과 같습니다: GMEM → SMEM → 텐서 코어 → 레지스터 → SMEM → GMEM (Blackwell에서는 텐서 코어의 입력과 출력을 준비해 두는 데 SMEM 대신 TMEM을 사용합니다). 원소별 연산처럼 더 단순한 ALU 작업은 SMEM과 텐서 코어를 아예 거치지 않습니다: GMEM → 레지스터 → GMEM. 공유 메모리는 주로 한 블록 안의 스레드들이 데이터를 교환하거나 재사용해야 할 때 필요합니다.

## 첫 번째 커널

다음은 출력 배열을 상수로 채우는 커널입니다:

```python
@plgpu.kernel(out_type=jax.ShapeDtypeStruct((128,), jnp.float32))
def fill_42(o_ref):
  o_ref[...] = jnp.full_like(o_ref, 42.0)

result = fill_42()  # [42.0, 42.0, ...]
```

`plgpu.kernel`은 출력 버퍼를 할당하고, 장치에서 계산을 실행한 뒤, JAX 배열을 반환합니다.

### 그리드를 사용한 병렬 작업

더 큰 배열을 처리하려면 **그리드**를 추가합니다. 각 그리드 지점은 별도의 CUDA 블록으로 여러 SM에서 병렬로 실행됩니다:

```python
@plgpu.kernel(
    out_type=jax.ShapeDtypeStruct((1024,), jnp.float32),
    grid=(8,),
    grid_names=('i',),
)
def iota(o_ref):
  i = jax.lax.axis_index('i')
  o_ref[pl.ds(i * 128, 128)] = jnp.arange(128, dtype=jnp.float32) + i * 128

result = iota()  # [0.0, 1.0, ..., 1023.0]
```

`jax.lax.axis_index(name)`은 현재 어느 그리드 블록에 있는지 알려 주므로, 이를 사용해 출력에서 담당할 슬라이스를 정하세요. `pl.ds(start, size)`는 지정한 `size` 크기의 동적 슬라이스를 만들며, `start:start+size`와 같습니다.

## 파이프라이닝: matmul 커널

위 예제에는 파이프라이닝이 필요 없지만, matmul이나 어텐션처럼 텐서 코어를 쓰는 작업이라면 GMEM↔SMEM 전송을 계산과 겹쳐서 수행해야 합니다. 그러지 않으면 텐서 코어가 데이터를 기다리며 놀게 됩니다.

이 일을 처리하는 것이 `plgpu.emit_pipeline`입니다. 다음을 인자로 받습니다:

- **순차 그리드**: 실행할 파이프라인 스텝 수입니다(보통 축약(contraction) 차원을 따라 정합니다).
- **`BlockSpec`들**: 스텝마다 입력을 어떻게 슬라이스할지 지정합니다.
- **본문(body)** 함수: 각 스텝에서 실행할 계산입니다.

바깥쪽 `plgpu.kernel` 그리드는 병렬 작업을 담당하고, `emit_pipeline`은 각 블록 안에서 순차적인 리덕션(reduction)를 담당합니다.

다음은 Hopper GPU용 matmul입니다:

```{note}
이 예제는 Hopper GPU 전용인 `wgmma`를 사용합니다. Blackwell의 경우에는 대신 `tcgen05`를 사용하는 [Blackwell 행렬 곱셈](blackwell_matmul.md)을 참고하세요.
```

```python
def matmul(a, b, tile_m=128, tile_n=128, tile_k=64, out_dtype=jnp.float16):
  m, k = a.shape
  _, n = b.shape

  @plgpu.kernel(
      out_type=jax.ShapeDtypeStruct((m, n), out_dtype),
      scratch_types=dict(
          o_smem=plgpu.SMEM((tile_m, tile_n), out_dtype),
          acc=plgpu.ACC((tile_m, tile_n), jnp.float32),
      ),
      grid=(m // tile_m, n // tile_n),
      grid_names=('m', 'n'),
  )
  def kernel(a_gmem, b_gmem, o_gmem, o_smem, acc):
    pid_m = jax.lax.axis_index('m')
    pid_n = jax.lax.axis_index('n')

    def body(_, a_smem, b_smem):
      plgpu.wgmma(acc, a_smem, b_smem)
      plgpu.wgmma_wait(1)  # wgmma 하나를 진행 중인 상태로 유지합니다.

    plgpu.emit_pipeline(
        body,
        grid=(k // tile_k,),
        in_specs=[
            plgpu.BlockSpec(
                (tile_m, tile_k), lambda ki: (pid_m, ki), delay_release=1
            ),
            plgpu.BlockSpec(
                (tile_k, tile_n), lambda ki: (ki, pid_n), delay_release=1
            ),
        ],
        max_concurrent_steps=2,
    )(a_gmem, b_gmem)

    # 드레인: 누적된 결과를 SMEM을 거쳐 GMEM으로 옮깁니다.
    o_smem[...] = acc[...].astype(out_dtype)
    plgpu.commit_smem()  # SMEM에 쓴 내용이 TMA 엔진에 보이게 합니다.
    plgpu.copy_smem_to_gmem(
        o_smem,
        o_gmem.at[pl.ds(pid_m * tile_m, tile_m),
                  pl.ds(pid_n * tile_n, tile_n)],
    )
    plgpu.wait_smem_to_gmem(0)  # 모든 복사가 끝날 때까지 기다립니다.

  return kernel(a, b)
```

몇 가지 눈여겨볼 점은 다음과 같습니다:

- **병렬 그리드**(`plgpu.kernel(..., grid=...)`)는 출력 타일마다 CUDA 블록 하나를 대응시킵니다.
- **순차 그리드**(`emit_pipeline(..., grid=...)`)는 K 차원을 따라 도는 파이프라인 루프입니다.
- **`scratch_types`는** 공유 메모리 버퍼(`SMEM`)나 텐서 코어 누적기(`ACC`)처럼 각 병렬 그리드 지점에 필요한 임시 메모리 할당을 지정합니다. 딕셔너리의 각 키는 커널 함수에 키워드 인자로 전달됩니다.
- **`plgpu.ACC`는** 텐서 코어 누적기(accumulator)입니다. `wgmma`는 여기에 비동기적으로 결과를 누적합니다.
- **`delay_release=1`은** 파이프라인이 버퍼를 하나 더 유지하게 합니다. 이 설정이 없으면 파이프라인이 해당 버퍼를 즉시 해제하므로, `wgmma`가 아직 입력 데이터를 읽는 중인데 다음 반복이 이를 덮어쓸 수 있습니다.

## 다음 단계

- [Mosaic GPU 파이프라이닝](pipelining.md): 워프 특수화(warp specialization)를 포함해 파이프라이닝을 깊이 있게 다룹니다.
- [Mosaic GPU 레퍼런스](reference.md): 전체 API 레퍼런스입니다(메모리 공간, 레이아웃, 텐서 코어 연산).
