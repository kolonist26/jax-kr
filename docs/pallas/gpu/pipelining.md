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

<!-- #region id="9552ee76" -->
(pallas_mgpu_pipelining)=
<!-- #endregion -->
<!-- #region id="bJ5yuIr-M0x0" -->

## Mosaic GPU 파이프라이닝

이 가이드에서는 Pallas의 Mosaic GPU 백엔드를 사용한 소프트웨어 파이프라이닝(pipelining)을 다룹니다.

Pallas 파이프라이닝 API의 전반적인 개요는 {ref}`pallas_software_pipelining`을 먼저 읽어 보기를 권장합니다. Pallas에서는 파이프라이닝을 명시적으로 프로그래밍합니다. Triton에서는 파이프라이닝이 컴파일러가 자동으로 수행하는 최적화이므로, Triton에 익숙한 분에게는 프로그래밍 모델의 큰 차이로 느껴질 것입니다.

<!-- #endregion -->

```python id="dGAa3iO5DoRT"
import jax
from jax import lax
from jax import numpy as jnp
from jax.pallas import mosaic_gpu as plgpu
from jax import pallas as pl
import numpy as np
```

<!-- #region id="Pv9j90hVyswo" -->

### Mosaic GPU로 파이프라이닝하기

Mosaic GPU에서 권장하는 파이프라이닝 방법은 `plgpu.emit_pipeline` 함수로 순차 루프를 파이프라이닝하는 것입니다(그리고 `plgpu.kernel`로 문제를 CUDA 그리드에 걸쳐 병렬로 분할합니다). `emit_pipeline`은 `pl.pallas_call`과 비슷한 API를 따르지만, GPU 전용 옵션을 몇 가지 더 제공합니다.

- `body`와 `grid`의 의미는 `pl.pallas_call`에서와 비슷합니다. `grid`는 `body` 함수를 몇 번 호출할지 나타냅니다. CUDA 그리드와 달리 파이프라인 그리드는 순차 실행이 보장됩니다.
- `in_specs`와 `out_specs`도 `pl.pallas_call`에서와 비슷하게 동작하지만, 스위즐링(swizzling)과 같은 GPU 전용 변환을 지정할 수 있는 `plgpu.BlockSpec` 인스턴스도 받습니다. 사용할 수 있는 변환에 대한 자세한 내용은 [메모리 참조 변환](https://docs.jax.dev/en/latest/pallas/gpu/reference.html#memory-reference-transforms)을 참고하세요.
- `max_concurrent_steps`는 동시에 진행되는 메모리 전송의 최대 개수를 제어합니다. 동시 스텝을 늘리면 임시 버퍼를 담기 위해 SMEM을 더 많이 쓰지만, 메모리 서브시스템의 활용도를 높일 수 있습니다. 이 매개변수는 자동 튜닝(autotuning)하기를 권장합니다. 작은 값(예: 2)은 SMEM 사용량이 적어 점유율(occupancy)이 높아질 때가 있고, 이 경우 ALU 연산 비중이 큰 커널의 처리량을 개선할 수 있습니다. 다만 스케줄링을 하드웨어가 맡게 되므로 노이즈가 커집니다. 점유율을 더 높여도 이득을 볼 수 없는 커널에는 더 큰 값(4~6)이 가장 적합합니다.
- `delay_release`는 파이프라인이 버퍼를 재사용하기 전에 추가로 기다릴 반복 횟수를 지정합니다. 예를 들어 `delay_release=1`, `max_concurrent_steps=2`일 때 반복 0에서 SMEM으로 복사된 버퍼는 반복 3이 되어서야 재사용됩니다. 표준적인 이중 버퍼링 전략이라면 반복 2에서 재사용됩니다. 파이프라인 피연산자에 대한 `plgpu.wgmma` 연산을 기다리지 않는다면 `delay_release=1`이 필요합니다. 그러지 않으면 WGMMA가 아직 버퍼를 읽는 중인데 파이프라인이 덮어쓰기 시작하기 때문입니다. 이 방식은 여러 비동기 matmul을 동시에 진행 상태로 두어 텐서 코어(tensor core) 파이프라인을 채워 두는 등의 최적화에 유용합니다. 하지만 **이 매개변수를 빠뜨리면 데이터 경쟁이 소리 없이 발생하므로** 이런 전략을 쓸 때는 주의해야 하며, 겹쳐서 수행하는 메모리 전송이 줄어들기 때문에 `emit_pipeline`의 효율도 떨어집니다.

#### `pl.pallas_call`을 사용하는 호환성 API

`emit_pipeline`의 대안으로, 그리고 Pallas TPU와의 호환성을 유지하기 위해 Mosaic GPU는 기존 `pl.pallas_call` API도 구현합니다. 기본적으로 Mosaic GPU의 `pl.pallas_call`은 커널을 CUDA 그리드에 걸쳐 병렬로 분할합니다. `compiler_params` 인자로 `plgpu.CompilerParams` 객체를 전달하면 파이프라이닝을 켤 수 있으며, 이 객체에서 파이프라이닝과 관련된 옵션은 다음과 같습니다:
- `dimension_semantics`: 각 그리드 차원의 반복 방식을 지정하는 `Literal['parallel', 'sequential']`의 튜플입니다. `parallel`은 해당 차원을 CUDA 그리드에 걸쳐 분할하고, `sequential` 차원은 순차적으로 파이프라이닝됩니다. **`sequential`로 표시된 차원이 하나도 없으면 파이프라이닝이 전혀 일어나지 않으니 주의하세요!**
- `max_concurrent_steps`: `plgpu.emit_pipeline`의 옵션과 같습니다.
- `delay_release`: `plgpu.emit_pipeline`의 옵션과 같습니다.

파이프라이닝을 사용하면 그리드의 순차 반복 사이에 스크래치 버퍼를 재사용할 수 있습니다(예: 리덕션(reduction) 구현). 또한 Mosaic GPU 백엔드를 사용할 때 `pallas_call`은 `pl.BlockSpec` 객체 대신 `plgpu.BlockSpec` 객체를 받을 수 있으므로, GPU 전용 메모리 변환을 지정할 수 있습니다.

`plgpu.kernel`이 더 많은 기능(예: 워프그룹(warpgroup) 수 지정, 워프 특수화)을 지원하므로 `pl.pallas_call`보다는 `plgpu.kernel`을 사용하기를 권장합니다.

<!-- #endregion -->

<!-- #region id="Qp3X6wylJtoa" -->
### GPU 메모리 공간

Ref는 주로 두 메모리 공간(memory space) 중 하나에 존재하며, `BlockSpec`의 `memory_space` 인자로 이를 명시할 수 있습니다. 예: `BlockSpec(memory_space=plgpu.GPUMemorySpace.GMEM)`.

- `plgpu.GPUMemorySpace.SMEM`은 Ref를 공유 메모리(SMEM)에 할당합니다. SMEM Ref는 배열 인덱싱 문법으로 역참조하여 계산에 쓸 값을 레지스터에 저장할 수 있습니다. 예: `x = y_ref[...]`. `emit_pipeline`을 사용할 때 Ref는 이 메모리 공간에 놓입니다.

- `plgpu.GPUMemorySpace.GMEM`은 Ref를 전역 메모리(GMEM/HBM)에 할당합니다. GMEM에 할당된 Ref는 파이프라이닝되지 않으며, 배열 인덱싱 연산으로 값에 직접 접근할 수 없습니다. 대신 GMEM은 SMEM을 거쳐 접근해야 합니다. 읽을 때는 `plgpu.copy_gmem_to_smem`을, 쓸 때는 `plgpu.copy_smem_to_gmem`을 사용하거나, `plgpu.emit_pipeline`으로 SMEM에 파이프라이닝합니다.

`emit_pipeline`의 주된 목적은 텐서 코어 계산을 GMEM과 SMEM 사이의 데이터 전송과 겹쳐서 수행하는 데 있습니다. GMEM/SMEM 간 비동기 복사는 지연 시간이 긴 반면, 모든 텐서 코어 계산은 레지스터(행렬 곱셈의 경우에는 SMEM Ref)에서 수행해야 하기 때문입니다.
<!-- #endregion -->

<!-- #region id="0uzcrDCtKABQ" -->
### 예제: Hopper GPU의 matmul 커널
<!-- #endregion -->

<!-- #region id="vILVdlqEdoEK" -->
Hopper GPU에서 실행하도록 설계한 행렬 곱셈 예제부터 시작해 보겠습니다. 이 커널은 Hopper 전용 명령어인 `wgmma`(warpgroup matrix multiply accumulate)를 활용합니다. `wgmma`는 Mosaic GPU 스레드 하나가 발행하며, 텐서 코어에서 비동기적으로 실행됩니다.

예제 커널은 형태가 `[M, K] @ [K, N] = [M, N]`인 두 행렬의 블록 단위 행렬 곱셈을 구현하며, 각 출력 블록은 CUDA 그리드에 걸쳐 병렬로 계산됩니다. 이 그리드는 바깥쪽 `plgpu.kernel`의 `grid` 인자로 지정하고, 행렬 곱셈에서 축약되지 않는 차원인 M과 N에 대해 병렬화합니다.
<!-- #endregion -->

<!-- #region id="KSvqVNdy726B" -->

<center><img src="../../_static/pallas/gpu/pipeline_matmul.svg" /></center>

<!-- #endregion -->

<!-- #region id="10ebHCQ571Fn" -->

프로그램 인스턴스 하나 안에서는 `plgpu.emit_pipeline`으로 순차 파이프라인을 실행하여 행렬 곱셈의 축약 차원 K에 대해 리듀스합니다. 파이프라인의 각 반복에서는 두 입력 행렬에서 타일을 하나씩 불러와 곱한 다음 그 결과를 누적기(accumulator) Ref인 `plgpu.ACC`에 저장합니다. `plgpu.ACC`는 레지스터에 위치하며 WGMMA의 중간 결과를 담는 특별한 종류의 Ref입니다. 축약 차원 전체에 대해 누적을 마치면 결과를 출력 Ref에 씁니다.

실제 행렬 곱셈을 수행할 때는 누적기, LHS, RHS Ref를 인자로 `plgpu.wgmma`를 호출하여 텐서 코어 파이프라인에 인자들을 밀어 넣습니다. 모든 WGMMA 연산은 순서대로 실행되므로, 연산을 큐에 넣는 것으로 볼 수 있습니다. `wgmma`는 비동기 명령어이므로, 진행 중인 `wgmma` 연산이 N개 이하로 남을 때까지 기다리려면 `plgpu.wgmma_wait(N)`을 사용합니다. 이 구현에서는 진행 중인 WGMMA가 1개 남을 때까지 기다립니다. 즉, 현재 반복에서 큐에 넣은 WGMMA는 다음 반복에서 기다리게 됩니다.
- `wgmma`의 인자는 [CUDA 문서](https://docs.nvidia.com/cuda/parallel-thread-execution/#register-fragments-and-shared-memory-matrix-layouts)에 정의된 특정 형식이어야 합니다. 이 형식은 입력 BlockSpec에 `TilingTransform`과 `SwizzleTransform` 변환을 적용해 구현합니다. 향후에는 Mosaic GPU가 변환을 자동으로 추론하므로 직접 지정할 필요가 없어질 예정입니다. 이 명령어의 사용법에 대한 전체 내용은 [wgmma 레퍼런스](https://docs.jax.dev/en/latest/pallas/gpu/reference.html#hopper-wgmma)를 참고하세요.
- `delay_release` 매개변수를 `plgpu.wgmma_wait(1)`과 함께 사용하여 `WGMMA` 연산 하나가 항상 진행 중인 상태로 남을 수 있게 하고, 이로써 텐서 코어 활용도를 높게 유지합니다. 이렇게 하지 않으면 커널의 매 반복마다 텐서 코어 파이프라인을 비우게 됩니다.
<!-- #endregion -->

```python id="6Vf5_VA9iCD1"
def matmul(a, b, tile_m=128, tile_n=128, swizzle=128):
  dtype = jnp.float16
  swizzle_elems = swizzle // jnp.dtype(dtype).itemsize
  tile_k = swizzle_elems
  grid_m = m // tile_m
  grid_k = k // tile_k
  grid_n = n // tile_n
  assert tile_m % swizzle_elems == 0

  # 참고: 향후에는 Mosaic GPU가
  # 변환을 자동으로 추론할 예정입니다.
  transforms = (
    plgpu.TilingTransform((8, swizzle_elems)),
    plgpu.SwizzleTransform(swizzle),
  )

  def kernel(a_gmem, b_gmem, o_gmem, o_smem, acc):
    def pipeline_step(_, a_smem, b_smem):
      plgpu.wgmma(acc, a_smem, b_smem)
      plgpu.wgmma_wait(1)

    # pl.program_id는 그리드 내 인덱스를 가져옵니다.
    pid_m = pl.program_id(0)
    pid_n = pl.program_id(1)

    pipeline = plgpu.emit_pipeline(
        pipeline_step,
        in_specs=[
            plgpu.BlockSpec(
                (tile_m, tile_k), lambda k: (pid_m, k), transforms=transforms
            ),
            plgpu.BlockSpec(
                (tile_k, tile_n), lambda k: (k, pid_n), transforms=transforms
            ),
        ],
        grid=(grid_k,),
        max_concurrent_steps=2,
        delay_release=1,
    )

    pipeline(a_gmem, b_gmem)
    # WGMMA 누적기를 SMEM에 저장한 다음 GMEM에 저장합니다.
    o_smem[...] = acc[...].astype(dtype)
    plgpu.commit_smem()
    m_slice = pl.ds(pid_m * tile_m, tile_m)
    n_slice = pl.ds(pid_n * tile_n, tile_n)
    plgpu.copy_smem_to_gmem(o_smem, o_gmem.at[m_slice, n_slice])
    plgpu.wait_smem_to_gmem(0)

  return plgpu.kernel(
      kernel,
      out_shape=jax.ShapeDtypeStruct((m, n), jnp.float16),
      scratch_shapes=dict(
          o_smem=plgpu.SMEM((tile_m, tile_n), jnp.float16),
          acc=plgpu.ACC((tile_m, tile_n), jnp.float32)
      ),
      # grid는 CUDA 그리드를 지정합니다.
      # `kernel`의 인스턴스들은 이 그리드에 걸쳐 병렬로 실행됩니다.
      grid=(grid_m, grid_n),
      grid_names=("m", "n"),
  )(a, b)

m = 132 * 128
n = 4 * 128
k = 10 * 64
key1, key2 = jax.random.split(jax.random.key(42), 2)
a = jax.random.uniform(key1, shape=(m, k), dtype=jnp.float16)
b = jax.random.uniform(key2, shape=(k, n), dtype=jnp.float16)

result = matmul(a, b)

np.testing.assert_allclose(result, a @ b)
```

<!-- #region id="lIYV7PN9J8Px" -->
### 워프 특수화

워프 특수화(warp specialization)는 각 워프/워프그룹이 한 가지 작업만 수행하도록 프로그래밍하여, GPU 하드웨어가 런타임에 이들을 유연하게 스케줄링할 수 있게 하는 기법입니다. GPU의 각 스트리밍 멀티프로세서(SM)에는 워프 간에 실행을 전환할 수 있는 워프 스케줄러가 있다는 점을 떠올려 보세요. 예를 들어 한 워프가 멈춰 있을 때(stall) 다른 워프의 실행을 시작할 수 있습니다. 실제로 이 방식은 단일 명령어 스트림을 프로그래밍하는 것보다 성능이 좋을 수 있습니다. 단일 스트림에서는 컴파일러가 연산을 정적으로 스케줄링하고 최적으로 겹치도록 애써야 하기 때문입니다.

여기서는 특히 Hopper 이상 GPU에서의 워프그룹 특수화에 주목합니다. 인덱싱 계산과 TMA 발행은 상당한 시간을 차지해 텐서 코어를 놀게 만들 수 있으므로, TMA(GMEM/SMEM 복사)를 발행하는 워프그룹을 산술 연산을 수행하는 워프그룹과 분리하면 유용할 수 있습니다. 아래 그림의 왼쪽은 TMA(비동기 복사)와 행렬 곱셈을 단일 명령어 스트림에서 발행하는 표준적인 비특수화 커널이고, 오른쪽은 통신과 산술 연산을 별도의 워프그룹에서 처리하는 워프 특수화 버전입니다. 특수화된 워프그룹 사이의 동기화에는 *소비 완료 배리어*(consumed barrier)를 사용하며, 이 배리어는 다음 TMA를 시작해도 안전한 시점을 메모리 워프그룹에 알립니다.


<!-- #endregion -->

<!-- #region id="n-y90IC7v7vL" -->

<center><img src="../../_static/pallas/gpu/warp_specialization.svg" /></center>


<!-- #endregion -->

<!-- #region id="ZH0Pui5kFSdD" -->
Pallas에서는 `plgpu.emit_pipeline_warp_specialized` 헬퍼로 워프 특수화를 사용할 수 있습니다. 이 파이프라인 헬퍼가 메모리 스레드의 로직을 모두 처리하므로, 사용자는 계산 스레드에서 수행할 작업만 지정하면 됩니다. API는 표준 `emit_pipeline`과 비슷하며, 현재 다음 인자를 지원합니다:

```python
plgpu.emit_pipeline_warp_specialized(
  body: Callable,
  *
  grid: tuple[int, ...],
  in_specs: Sequence[pallas_core.BlockSpec] = (),
  out_specs: Sequence[pallas_core.BlockSpec] = (),
  max_concurrent_steps: int,
  compute_context: Callable
  num_compute_wgs: int,
  memory_registers: int
  wg_axis: str,
  memory_thread_idx: int | None = None,
)
```

이 파이프라인 에미터(emitter)에만 있는 인자는 다음과 같습니다:
- `num_compute_wgs`는 사용할 계산 스레드/워프그룹 수를 지정합니다. 이 파이프라인 에미터는 항상 메모리 스레드를 하나만 사용하므로, `plgpu.kernel`에는 `num_threads=num_compute_wgs+1`을 지정해야 합니다.
- `memory_registers`는 메모리 스레드에 할당할 레지스터 수를 제어합니다. 나머지 레지스터는 계산 스레드들에 고르게 분배됩니다. 기본값은 40이며, 레지스터 스필(spill)이 발생하는지에 따라 늘리거나 줄여야 합니다.
- `wg_axis`는 스레드/워프그룹 축의 이름입니다(`plgpu.kernel`의 `thead_name` 인자로 지정한 이름).
- `memory_thread_idx`는 어떤 Pallas 스레드를 메모리 스레드로 지정할지 정합니다. 기본값은 마지막 스레드입니다.
- `compute_context`는 계산 스레드에서만 실행되는 파이프라인의 프롤로그/에필로그를 지정할 수 있게 합니다. 이 함수에서 파이프라인을 통해 전달되는 루프 캐리(loop carry)의 초기화와 소비를 정의할 수 있습니다. 메모리 스레드가 레지스터에 실체화하지 않도록, 계산 스레드 전용 배열은 모두 여기서 인스턴스화해야 합니다. 그러지 않으면 레지스터 스필 때문에 속도가 느려질 수 있습니다.

워프 특수화 파이프라인의 본문은 모든 계산 스레드가 병렬로 실행하며, 계산 스레드들은 같은 CUDA 블록 안에 스케줄링되므로 SMEM을 공유합니다. 커널 안에서 `lax.axis_index`로 Pallas 스레드 인덱스를 얻어 계산 스레드들 사이에 작업을 나눌 수 있습니다.

<!-- #endregion -->

<!-- #region id="ZGbK5gIvFZKy" -->
### 예제: 워프 특수화를 적용한 행렬 곱셈

다음 예제는 앞의 행렬 곱셈 예제를 확장하여 워프 특수화를 사용합니다. 이 커널은 계산 스레드 2개를 사용하며, 이들은 RHS 행렬의 서로 다른 열을 처리하지만 LHS는 공유합니다. 따라서 파이프라인을 호출할 때마다 출력 행렬에서 인접한 블록 2개를 계산합니다.

<!-- #endregion -->

<!-- #region id="NYWBqa9-bp2p" -->

<center><img src="../../_static/pallas/gpu/pipeline_matmul_ws.svg" /></center>

<!-- #endregion -->

<!-- #region id="OkWmfqn7b53M" -->
`compute_context` 패턴을 사용하여 WGMMA 누적기를 초기화하고, 최종 누적기를 레지스터에서 SMEM으로 복사합니다. 여기서 계산 컨텍스트는 `compute_thread` 함수에 정의되어 있습니다. 누적기는 반드시 `compute_thread` 함수 안에서 생성해야 합니다. 그래야 메모리 스레드에 누적기가 할당되어 레지스터가 낭비되는 일을 피할 수 있습니다. WGMMA를 수행할 때는 `wgmma` 명령어를 `pl.run_state`로 감싸서 캐리 값으로 초기화된 누적기 ref를 만듭니다.

커널을 호출할 때는 `pl.pallas_call` 대신 GPU 전용 진입점인 `plgpu.kernel`을 사용합니다. `plgpu.kernel`에서는 `num_threads` 인자로 CUDA 블록마다 실행할 스레드 수를 지정할 수 있고, 커널 안에서 Pallas 스레드 인덱스를 조회할 때 쓰는 `thread_name`도 지정할 수 있습니다.

<!-- #endregion -->

```python id="EJhWnwJlFGaT"
def matmul_warp_specialized(a, b, tile_m=128, tile_n=128, swizzle=128,
                            compute_wgs=2):
  dtype = jnp.float16
  elems_128b = swizzle // jnp.dtype(dtype).itemsize
  tile_k = elems_128b
  grid_m = m // tile_m
  grid_k = k // tile_k
  grid_n = n // tile_n
  assert tile_m % elems_128b == 0

  transforms = (
          plgpu.TilingTransform((8, elems_128b)),
          plgpu.SwizzleTransform(128),
      )

  def kernel(a_gmem, b_gmem, o_gmem, o_smem):
    wg_idx = lax.axis_index("wg")
    wg_slice = pl.ds(wg_idx * tile_n, tile_n)
    # pl.program_id는 pallas_call 그리드 내 인덱스를 가져옵니다.
    pid_m = pl.program_id(0)
    pid_n = pl.program_id(1)

    def compute_thread(pipeline):
      acc = plgpu.layout_cast(
          jnp.full((tile_m, tile_n), 0, dtype=jnp.float32), plgpu.Layout.WGMMA,
      )
      # yield는 파이프라이닝된 루프가 삽입될 위치를 표시합니다.
      # 인자는 초기 캐리 값이고, 결과는 루프가 끝난 뒤의
      # 캐리 값입니다.
      final_acc = pipeline(acc)
      o_smem[:, wg_slice] = final_acc[...].astype(dtype)

    def kernel_body(_, a_smem, b_smem, carry):
      acc = carry
      b_smem_wg = b_smem.at[:, wg_slice]
      def do_wgmma(acc_ref):
        plgpu.wgmma(acc_ref, a_smem, b_smem_wg)
      acc = pl.run_state(do_wgmma)(
                          plgpu.ACC.init(acc))
      return acc

    pipeline = plgpu.emit_pipeline_warp_specialized(
        kernel_body,
        in_specs=[
            plgpu.BlockSpec(
              (tile_m, tile_k), lambda k: (pid_m, k), transforms=transforms
            ),
            plgpu.BlockSpec(
              (tile_k, tile_n * 2), lambda k: (k, pid_n),transforms=transforms
            ),
        ],
        grid=(grid_k,),
        compute_context=compute_thread,
        max_concurrent_steps=2,
        num_compute_wgs=compute_wgs,
        memory_registers=40,
        memory_thread_idx=2,
        wg_axis="wg",
    )
    # 파이프라인을 호출합니다.
    pipeline(a_gmem, b_gmem)
    # 출력을 SMEM에서 GMEM으로 복사합니다.
    plgpu.commit_smem()
    m_slice = pl.ds(pid_m * tile_m, tile_m)
    n_slice = pl.ds(pid_n * tile_n * 2, tile_n * 2)
    plgpu.copy_smem_to_gmem(o_smem, o_gmem.at[m_slice, n_slice])
    plgpu.wait_smem_to_gmem(0)

  return plgpu.kernel(
      kernel,
      out_shape=jax.ShapeDtypeStruct((m, n), jnp.float16),
      scratch_shapes=dict(
          o_smem=plgpu.SMEM((tile_m, tile_n * 2), jnp.float16)
      ),
      grid=(grid_m, grid_n // 2),
      grid_names=("m", "n"),
      num_threads=3,  # 계산 2개, 메모리 1개.
      thread_name="wg"
  )(a, b)

m = 132 * 128
n = 4 * 128
k = 10 * 64
key1, key2 = jax.random.split(jax.random.key(42), 2)
a = jax.random.uniform(key1, shape=(m, k), dtype=jnp.float16)
b = jax.random.uniform(key2, shape=(k, n), dtype=jnp.float16)

result = matmul_warp_specialized(a, b)

np.testing.assert_allclose(result, a @ b)
```
