# Blackwell용 고성능 행렬 곱셈 커널 작성하기

이 가이드에서는 행렬 곱셈 커널 하나를 단계적으로 개선해 나갑니다. 첫 번째 구현은 매우 단순하지만 꽤 느립니다. 하지만 간단한 단계 몇 개만 거치면 cuBLAS나 CUTLASS처럼 고도로 최적화된 구현과 대등하거나 더 빠른 최고 수준의 커널로 바꿀 수 있습니다.

```{warning}
아래 표의 활용도는 온라인에서 보는 수치와 다를 수 있지만, 그 차이는 입력 데이터 분포가 다르기 때문일 가능성이 큽니다. 여기의 모든 벤치마크는 서로 독립이고 동일한 정규 분포를 따르는(iid normal) float16 원소로 채운 배열을 사용하는데, 이는 선택할 수 있는 분포 중 느린 편에 속합니다. `BENCHMARK` 변수를 `True`로 바꾼 뒤 [테스트 파일](https://github.com/jax-ml/jax/blob/main/tests/pallas/mgpu_examples_test.py)을 실행하면 이 수치를 직접 재현해 볼 수 있습니다.

**요약:** 입력 데이터 분포를 명시하지 않은 matmul 벤치마크는 믿지 마세요.
```

| 구현                  | 텐서 코어 활용도 | cuBLAS 대비 활용도(%) |
|---------------------------------|------------------------|-------------------------|
| 0. 기본 커널                 | 37.62%                 | 59.4%                   |
| 1. 워프 특수화          | 45.47%                 | 71.7%                   |
| 2. 타일링된 에필로그               | 55.82%                 | 88.1%                   |
| 3. 집합(2CTA) MMA        | 59.41%                 | 93.7%                   |
| 4. 지속형 커널            | 61.46%                 | 97.0%                   |
| 5. 에필로그 전용 워프그룹 | 63.38%                 | 100.0%                  |
| 6. 그리드 타일링                  | 69.44%                 | 109.6%                  |
| cuBLAS                          | 63.38%                 | 100.0%                  |
| CUTLASS                         | 69.30%                 | 109.3%                  |

cuBLAS 기준값은 `jax.dot`의 성능을 측정한 것입니다. CUTLASS 성능은 다음과 같이 `cutlass_profiler`를 실행해 나온 최고 결과입니다(희소 matmul 제외):
```
cutlass_profiler --dist=gaussian,mean:0,stddev:1,scale:-1 --output=results.csv --accumulator-type=f32 --m=4096 --k=4096 --n=8192 --kernels='*sm100*' --A=f16 --B=f16 --C=void --D=f16
```

각 단계에서는 커널의 전체 구현을 보여 주거나, 이전 단계와 현재 단계의 코드 차이만 보여 줍니다. 전체 구현은 [테스트 파일](https://github.com/jax-ml/jax/blob/main/tests/pallas/mgpu_examples_test.py)에서 확인할 수 있습니다. 독립적으로 쓸 수 있는 최적화된 전체 커널 구현은 [Pallas ops 패키지](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/gpu/blackwell_matmul_mgpu.py)에도 있습니다.

## 0. 기본 커널

단일 CTA(블록), 단일 워프그룹(warpgroup)을 사용하는 간단한 예제부터 시작합니다. 편의상 커널의 튜닝 매개변수는 별도의 클래스로 분리합니다:

```python
@dataclasses.dataclass(frozen=True)
class TuningConfig:
  tile_m: int
  tile_n: int
  tile_k: int
  max_concurrent_steps: int
```

`tile_m`, `tile_n`, `tile_k`는 파이프라인의 각 스텝에서 수행하는 matmul의 크기를 지정합니다. 일반적으로 `tile_k`는 128을 입력 원소 타입의 바이트 폭으로 나눈 값과 같은 것이 이상적입니다. `max_concurrent_steps`는 계산/메모리 파이프라인에서 메모리를 미리 가져오는(prefetch) 깊이를 지정하며, 다른 구현에서는 흔히 스테이지(stage) 수라고 부릅니다.

커널 구현은 약간의 설정 코드로 시작합니다:

```python
def matmul0(a, b, config: TuningConfig):
  dtype = a.dtype
  m, k = a.shape
  _, n = b.shape
  tile_m, tile_n, tile_k = config.tile_m, config.tile_n, config.tile_k
  swizzle = plgpu.find_swizzle(tile_k * jnp.dtype(dtype).itemsize * 8)
  swizzle_elems = swizzle // jnp.dtype(dtype).itemsize
  transforms = (
      plgpu.TilingTransform((8, swizzle_elems)), plgpu.SwizzleTransform(swizzle)
  )
  if m % tile_m != 0:
    raise ValueError(f"{m=} must be divisible by {tile_m=}")
  if n % tile_n != 0:
    raise ValueError(f"{n=} must be divisible by {tile_n=}")
  if k % tile_k != 0:
    raise ValueError(f"{k=} must be divisible by {tile_k=}")
  m_iters = m // tile_m
  n_iters = n // tile_n
  k_iters = k // tile_k
  max_concurrent_steps = config.max_concurrent_steps
```

설정 변수들을 쓰기 편하게 풀어 놓고, SMEM 데이터 형식이 [MMA 명령어가 요구하는 형식](#memory-space-a-b-mma)과 일치하도록 타일링 및 스위즐링 변환을 설정합니다.

커널 구현 자체는 비교적 짧습니다. 첫 부분에서는 {py:func}`plgpu.emit_pipeline <jax.pallas.mosaic_gpu.emit_pipeline>`을 사용해 [계산/메모리 파이프라인](./pipelining.md)을 구성합니다. 각 스텝에서 계산 함수(`do_mma`)는 LHS의 `(tile_m, tile_k)` 슬라이스와 RHS의 `(tile_k, tile_n)` 슬라이스를 소비합니다. 앞서 언급했듯이 `transforms`를 지정하고, `delay_release=1`도 함께 지정합니다. 이 마지막 매개변수는 `do_mma`에 전달된 입력 윈도(`a_smem`, `b_smem`)가 적어도 `do_mma`의 다음 호출이 끝날 때까지는 덮어써지지 않도록 보장합니다. 한 스텝의 MMA가 완료되기를 그다음 스텝에서야 기다리기 때문에 이 설정이 필요합니다. `arrive_barrier_slot`과 `wait_barrier_slot`이 호출마다 0과 1을 번갈아 오가는 것도 같은 이유입니다.

```python
  def kernel(a_gmem, b_gmem, out_gmem, acc_tmem, acc_smem, consumed_barriers):
    mi = lax.axis_index("m")
    ni = lax.axis_index("n")
    m_slice = pl.ds(mi * tile_m, tile_m)
    n_slice = pl.ds(ni * tile_n, tile_n)

    def do_mma(idxs, a_smem, b_smem):
      (ki,) = idxs
      arrive_barrier_slot = ki % 2
      wait_barrier_slot = 1 - arrive_barrier_slot
      plgpu.tcgen05_mma(
          acc_tmem,
          a_smem,
          b_smem,
          barrier=consumed_barriers.at[arrive_barrier_slot],
          accumulate=(ki > 0),
      )
      plgpu.barrier_wait(consumed_barriers.at[wait_barrier_slot])

    # 첫 번째 반복에서 대기가 성공하도록 합니다.
    plgpu.barrier_arrive(consumed_barriers.at[1])
    block_kwargs = dict(transforms=transforms, delay_release=1)
    plgpu.emit_pipeline(
      do_mma,
      in_specs=[
          plgpu.BlockSpec((tile_m, tile_k), lambda ki: (mi, ki), **block_kwargs),
          plgpu.BlockSpec((tile_k, tile_n), lambda ki: (ki, ni), **block_kwargs),
      ],
      grid=(k_iters,),
      max_concurrent_steps=max_concurrent_steps,
    )(a_gmem, b_gmem)
```

커널은 에필로그(epilogue)로 끝납니다. 다른 작업을 하기 전에 먼저 파이프라인이 발행한 마지막 MMA가 완료되기를 기다립니다. 그런 다음 최종 누적기(accumulator)를 TMEM에서 로드하여 SMEM에 쓰고([`plgpu.commit_smem`을 잊지 말고 호출하세요](#commit-smem)), TMA를 사용해 다시 GMEM으로 복사합니다.

```python
  def kernel(...):
    ...  # 위와 같은 계산 파이프라인
    final_barrier = 1 - (k_iters % 2)
    plgpu.barrier_wait(consumed_barriers.at[final_barrier])
    acc_smem[...] = plgpu.async_load_tmem(acc_tmem).astype(dtype)
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(acc_smem, out_gmem.at[m_slice, n_slice])
    plgpu.wait_smem_to_gmem(0, wait_read_only=True)
```

이제 남은 일은 이 커널을 JAX 배열로 호출할 수 있는 함수로 바꾸는 것입니다. 여기에는 {py:func}`plgpu.kernel <jax.pallas.mosaic_gpu.kernel>`을 사용합니다. 그리드는 지금은 단순한 2D이며 출력 타일을 순회합니다. 커널이 사용하는 다음 중간 버퍼들을 할당합니다:
1. 누적기로 사용하는 TMEM 버퍼
2. 누적기를 GMEM으로 복사하기 전에 준비해 두는 SMEM 버퍼
3. MMA 연산의 완료를 기다리는 데 사용하는 배리어(barrier)

```python
def matmul0(a, b, config):
  ... # 첫 번째 코드 조각의 설정 코드
  def kernel(...):
    ... # 커널 본문 전체

  f = plgpu.kernel(
      kernel,
      out_type=jax.ShapeDtypeStruct((m, n), dtype),
      grid=(m_iters, n_iters),
      grid_names=("m", "n"),
      scratch_types=dict(
        acc_tmem=plgpu.TMEM((tile_m, tile_n), jnp.float32),
        acc_smem=plgpu.SMEM((tile_m, tile_n), dtype, transforms=transforms),
        consumed_barriers=plgpu.Barrier(
          num_arrivals=1, num_barriers=2, orders_tensor_core=True
        ),
      )
  )
  return f(a, b)
```

설정 코드를 빼면 겨우 50줄입니다! 아쉽게도 아직 아주 빠르지는 않지만, 벌써 cuBLAS 활용도의 절반을 달성합니다!

## 1. 워프 특수화

```{note}
Blackwell에서 Pallas:MGPU 실행 스레드 하나는 CUDA 레인/스레드로 이루어진 워프그룹 하나에 해당한다는 점을 기억하세요.
```

위 커널은 데이터를 가져오는 일부터 MMA 연산을 발행하고 결과를 GMEM에 저장하는 일까지 모든 작업을 워프그룹 하나로 처리합니다. 텐서 코어(TensorCore)가 비동기로 실행되니 비동기 복사(TMA)와 제어 흐름의 오버헤드를 겹쳐서 처리할 수 있을 것 같지만, 실제로는 그렇지 않은 것으로 보입니다.

Hopper 세대 GPU에서 이 문제를 해결하는 일반적인 방법은 *워프그룹* 특수화를 활용하는 것이었습니다. Pallas에서는 `plgpu.kernel`을 `num_threads=2`로 호출할 수 있으며, 이 경우 그리드의 각 프로그램마다 본문이 두 번 호출됩니다. 그런 다음 보통 `lax.axis_index`로 스레드 인덱스를 조회하여, 비동기 복사*만* 발행하거나 MMA 연산*만* 실행하는 등의 여러 역할 중 하나를 선택합니다.

이 해결책은 Blackwell 세대에서도 통하지만, 사실 더 간단하게 만들 수 있습니다. 비동기 복사(TMA)와 `tcgen05` MMA 명령어는 모두 [CUDA 레인 하나만으로 발행할 수 있으므로](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-issue-granularity), *워프그룹*을 여러 개 사용할 필요조차 없습니다. 워프그룹 하나를 *워프 네 개*로 나누어 각각을 특수화하면 됩니다!

Mosaic GPU에서는 `plgpu.warp_map`으로 이를 구현할 수 있습니다. `plgpu.warp_map`을 호출하는 Pallas 스레드마다 본문이 정확히 네 번 호출됩니다. `plgpu.warp_map`은 진입할 때와 빠져나올 때 모두 전체 워프를 동기화합니다. 본문에서는 스칼라 연산만 허용된다는 점에 유의하세요.

이번 변경은 이 연속된 과정에서 커널을 가장 크게 고쳐 쓰는 단계이므로, 커널의 전체 소스를 다시 한번 싣습니다.

```python
def matmul1(a, b, config: TuningConfig):
  ... # 설정 코드는 그대로입니다

  def kernel(a_gmem, b_gmem, out_gmem,
             a_smem, b_smem, acc_tmem, acc_smem,
             load_barriers, consumed_barriers, mma_done_barrier):
    m_index = lax.axis_index("m")
    n_index = lax.axis_index("n")
    m_slice = pl.ds(m_index * tile_m, tile_m)
    n_slice = pl.ds(n_index * tile_n, tile_n)

    @plgpu.warp_map
    def _per_warp(warp_id):

      @pl.when(warp_id == 0)
      def _memory():
        def _loop_body(ki, _):
          slot = lax.rem(ki, max_concurrent_steps)
          @pl.when(ki >= max_concurrent_steps)
          def _():  # 덮어쓰기 전에 데이터가 소비되었는지 확인합니다.
            plgpu.barrier_wait(consumed_barriers.at[slot])
          k_slice = pl.ds(ki * tile_k, tile_k)
          plgpu.copy_gmem_to_smem(
              a_gmem.at[m_slice, k_slice], a_smem.at[slot], load_barriers.at[slot]
          )
          plgpu.copy_gmem_to_smem(
              b_gmem.at[k_slice, n_slice], b_smem.at[slot], load_barriers.at[slot]
          )

        lax.fori_loop(0, k_iters, _loop_body, None)

      @pl.when(warp_id == 1)
      def _compute():
        def _loop_body(ki, _):
          slot = lax.rem(ki, max_concurrent_steps)
          plgpu.barrier_wait(load_barriers.at[slot])  # 데이터가 도착할 때까지 기다립니다.
          plgpu.tcgen05_mma(
              acc_tmem,
              a_smem.at[slot],
              b_smem.at[slot],
              consumed_barriers.at[slot],
              accumulate=(ki > 0),
          )
        lax.fori_loop(0, k_iters, _loop_body, None)
        plgpu.tcgen05_commit_arrive(mma_done_barrier)

    plgpu.barrier_wait(mma_done_barrier)
    acc_smem[...] = plgpu.async_load_tmem(acc_tmem).astype(dtype)
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(acc_smem, out_gmem.at[m_slice, n_slice])
    plgpu.wait_smem_to_gmem(0, wait_read_only=True)
```

커널의 구조는 이전과 똑같습니다. 먼저 계산을 수행하고, 이어서 에필로그를 실행합니다. 에필로그는 그대로이므로(완료를 기다리는 배리어만 다릅니다) 더 다루지 않겠습니다.

`plgpu.emit_pipeline` 호출과 `do_mma` 함수는 `plgpu.warp_map` 호출 하나로 대체되었습니다. 본문에 들어가자마자 각 Pallas 스레드(이제는 워프를 나타냅니다!)가 네 스레드 중 자신이 몇 번째인지 확인하는 것을 볼 수 있습니다. 인덱스가 0인 스레드는 루프에서 MMA 피연산자를 가져오는 비동기 복사*만* 발행하고, 인덱스가 1인 스레드는 또 다른 루프에 들어가 `plgpu.tcgen05_mma`를 반복해서 호출합니다.

여기서 흥미로운 점은 동기화입니다. 아직 완료되지 않은 GMEM->SMEM 복사의 진행 상황을 각각 나타내는 `load_barriers` 배열을 유지합니다. 계산 스레드는 해당 피연산자를 MMA 연산에 넣기 전에 이 복사들이 완료되기를 기다려야 합니다. 반대 방향으로는, 비동기 복사를 담당하는 스레드가 또 다른 비동기 복사를 발행해 메모리를 덮어쓰기 전에 그 피연산자를 소비하는 MMA가 완료되기를 기다려야 합니다. 이는 `consumed_barriers`로 추적합니다. 마지막으로 계산 스레드는 모든 MMA 연산의 발행을 마치면 `plgpu.tcgen05_commit_arrive(mma_done_barrier)`를 호출하여, 모든 MMA 연산이 완료되었을 때 `mma_done_barrier`를 완료 처리하도록 텐서 코어에 요청합니다.

이제 `plgpu.kernel` 정의를 살펴보겠습니다. 이전 버전과의 유일한 차이는 MMA 피연산자를 담는 SMEM 버퍼 두 개(이전에는 `plgpu.emit_pipeline`이 암묵적으로 할당했습니다)와 추가 배리어들을 명시적으로 할당한다는 점입니다. 같은 배리어에 대해 비동기 복사를 두 번 발행하므로 `load_barriers`에는 `num_arrivals=2`를 지정합니다. 텐서 코어 연산의 완료를 나타내는 배리어에는 `orders_tensor_core`를 반드시 지정해야 합니다.

```python
def matmul1(a, b, config: TuningConfig):
  ... # 설정 코드는 그대로입니다

  def kernel(...):
    ... # 위의 커널 코드

  f = plgpu.kernel(
      kernel,
      ...,  # 다른 매개변수는 그대로입니다
      scratch_types=dict(
        a_smem=plgpu.SMEM(
            (max_concurrent_steps, tile_m, tile_k), dtype, transforms=transforms
        ),
        b_smem=plgpu.SMEM(
            (max_concurrent_steps, tile_k, tile_n), dtype, transforms=transforms
        ),
        acc_tmem=plgpu.TMEM((tile_m, tile_n), jnp.float32),
        acc_smem=plgpu.SMEM((tile_m, tile_n), dtype, transforms=transforms),
        load_barriers=plgpu.Barrier(
            num_arrivals=2, num_barriers=max_concurrent_steps
        ),
        consumed_barriers=plgpu.Barrier(
            num_arrivals=1,
            num_barriers=max_concurrent_steps,
            orders_tensor_core=True,
        ),
        mma_done_barrier=plgpu.Barrier(
            num_arrivals=1, num_barriers=1, orders_tensor_core=True
        ),
      )
  )
  return f(a, b)
```

비교적 간단한 이 수정만으로도 성능이 눈에 띄게 올라, cuBLAS 성능의 거의 70%에 도달합니다.

## 2. 타일링된 에필로그

이번에는 커널의 계산 부분이 아니라 에필로그에 집중합니다. TMEM에서 SMEM으로의 복사를 SMEM에서 GMEM으로의 전송과 함께 파이프라이닝하면 에필로그의 효율을 높일 수 있습니다. 이를 위해 출력 전체를 담을 수 있는 SMEM 윈도 대신 더 작은 버퍼 두 개를 할당하도록 `scratch_types`를 변경합니다(SMEM 사용량도 줄어듭니다):

```python
def matmul2(a, b, config):
  ... # 설정 및 커널 코드
  f = plgpu.kernel(
      ...
      scratch_types=dict(
        ...
        # 이전: plgpu.SMEM((tile_m, tile_n), dtype, transforms=transforms),
        acc_smem=plgpu.SMEM(
            (2, tile_m, config.epilogue_tile_n), dtype, transforms=transforms
        ),
        ...
      )
  )
```

그런 다음 커널에서 출력 열을 `epilogue_tile_n` 크기의 덩어리로 나누어 순회하면서, 출력을 점진적으로 GMEM으로 내보냅니다:

```python
def matmul2(a, b, config):
  ... # 설정 코드는 그대로입니다

  def kernel(...):
    ... # 계산 부분은 그대로입니다

    plgpu.barrier_wait(mma_done_barrier)
    out_gmem_window = out_gmem.at[m_slice, n_slice]
    for ni in range(tile_n // config.epilogue_tile_n):
      acc_smem_ni = acc_smem.at[ni % 2]
      ni_slice = pl.ds(ni * config.epilogue_tile_n, config.epilogue_tile_n)
      # 덮어쓰기 전에 이전 복사가 끝났는지 확인합니다.
      plgpu.wait_smem_to_gmem(1, wait_read_only=True)
      acc_smem_ni[...] = plgpu.async_load_tmem(acc_tmem.at[:, ni_slice]).astype(dtype)
      plgpu.commit_smem()
      plgpu.copy_smem_to_gmem(acc_smem_ni, out_gmem_window.at[:, ni_slice])
    plgpu.wait_smem_to_gmem(0, wait_read_only=True)
```

## 3. 집합(2CTA) MMA

지금까지 만든 커널을 벤치마크해 보면 계산 유닛을 제대로 활용하지 못한다는 사실을 금방 알 수 있습니다. 계산 유닛이 메모리가 MMA 피연산자를 전달해 주기를 끊임없이 기다리기 때문입니다. 즉, 이 커널은 *산술 집약도*(arithmetic intensity)가 너무 낮아 메모리 바운드(memory bound) 상태입니다. 로드하는 바이트당 수행하는 flop 수가 너무 적다는 뜻입니다.

산술 집약도를 두 배로 높일 수 있는 Blackwell 아키텍처의 매우 효과적인 기법이 [집합 MMA](#collective-mma)입니다. 핵심 아이디어는 아주 간단합니다. (두 SM에 있는) 블록 두 개로 이루어진 클러스터를 사용해 matmul 하나를 계산하는 것입니다. 각 블록은 각 피연산자를 절반만 로드하지만, MMA 연산이 실행되면서 각 블록의 SMEM에 있는 데이터를 교환합니다.

이번에도 커널 설정의 변경부터 시작하겠습니다:

```python
def matmul3(a, b, config):
  ...  # 설정 코드
  cluster_tile_m = 2 * tile_m
  cluster_tile_n = 2 * tile_n
  m_iters = m // cluster_tile_m
  n_iters = n // cluster_tile_n
  ... # 설정 코드와 커널

  f = plgpu.kernel(
      ...
      grid=(m_iters, n_iters),
      ...
      cluster=(2,),
      cluster_names=("cluster",),
      scratch_types=dict(
          ...
          # 이전: plgpu.TMEM((tile_m, tile_n), jnp.float32),
          acc_tmem=plgpu.TMEM(
              (tile_m, cluster_tile_n), jnp.float32, collective=True
          ),
          ...
      )
  )
```

`plgpu.kernel`에 `cluster` 매개변수를 추가하여 프로그램들이 (CUDA 블록 클러스터로서) 둘씩 짝을 지어 협력하게 한다는 것을 나타냅니다. 또한 TMEM 할당에 `collective=True`를 덧붙여 집합 MMA에서 사용할 수 있게 하고, 열 수를 두 배(`cluster_tile_n`)로 늘립니다.

또 하나 눈여겨볼 변경은 블록 쌍이 결과적으로 4배 큰 출력 타일을 계산한다는 점이며, 그에 맞춰 그리드도 줄입니다.

먼저 커널의 진입부를 수정합니다:

```python
  def kernel(...):
    is_lead_block = lax.axis_index("cluster") == 0
    m_index = lax.axis_index("m")
    n_index = lax.axis_index("n")
    m_slice = pl.ds(m_index * cluster_tile_m, cluster_tile_m)
    n_slice = pl.ds(n_index * cluster_tile_n, cluster_tile_n)
```

여기서 달라진 점은 두 블록이 함께 계산할 출력 슬라이스를 구할 때 `cluster_tile_m`과 `cluster_tile_n`을 사용한다는 것과, 현재 호출이 클러스터의 첫 번째(리더) 블록에 해당하는지 확인한다는 것뿐입니다. *MMA 명령어는 리더 블록만 발행해야 하므로* 이 확인이 중요합니다:

```python
    @plgpu.warp_map
    def _per_warp(warp_id):

      @pl.when(warp_id == 0)
      def _memory():
        def _loop_body(ki, _):
          ...  # 이전과 같이 데이터가 소비될 때까지 기다립니다.
          plgpu.copy_gmem_to_smem(
              ..., collective_axes="cluster", leader_tracked=plgpu.CopyPartition.PARTITIONED(0)
          )
          plgpu.copy_gmem_to_smem(
              ..., collective_axes="cluster", leader_tracked=plgpu.CopyPartition.PARTITIONED(1)
          )
        lax.fori_loop(0, k_iters, _loop_body, None)

      @pl.when(jnp.logical_and(warp_id == 1, is_lead_block))
      def _compute():
        def _loop_body(ki, _):
          ...  # 이전과 같이 데이터가 도착할 때까지 기다립니다.
          plgpu.tcgen05_mma(
              ...,
              collective_axis="cluster",
          )
        lax.fori_loop(0, k_iters, _loop_body, None)
        plgpu.tcgen05_commit_arrive(mma_done_barrier, collective_axis="cluster")
```

여기서 몇 가지 수정 사항을 볼 수 있습니다. 첫째, 두 블록 모두 비동기 복사를 발행해야 합니다. 두 블록 모두에서 클러스터 전체에 해당하는 윈도의 복사를 요청하지만, `collective_axes="cluster"`를 추가하면 두 블록이 로드를 공동으로 수행한다는 것을 나타냅니다. `leader_tracked=CopyPartition.PARTITIONED(axis)`는 피연산자의 어느 축을 클러스터에 걸쳐 나눌지 지정합니다. 여기서는 LHS의 행과 RHS의 열을 나눕니다.

```{warning}
분할된 집합 복사는 클러스터의 리더 블록에서만 `copy_gmem_to_smem`에 전달된 배리어를 완료 처리합니다! 커널이 두 번째 블록에서 로드를 전혀 기다리지 않는 이유가 바로 이것입니다.
```

둘째, 앞서 언급했듯이 `_compute` 본문에 조건을 추가하여 리더 블록만 MMA 명령어를 실행하게 합니다. 모든 `tcgen05` 호출에는 `collective_axis=` 인자도 추가하여, MMA가 완료되면 클러스터의 두 블록 모두에서 배리어가 완료 처리되어야 한다는 것을 나타냅니다.

마지막으로 에필로그를 조금 수정합니다. 클러스터의 두 블록은 형태가 `(cluster_tile_m, cluster_tile_n)`인 결과를 함께 계산하지만, 각 블록은 형태가 `(tile_m, cluster_tile_n)`인 결과만 가지고 있습니다. 따라서 올바른 `out_gmem_window`를 잘라내도록 출력 슬라이싱 코드를 변경합니다:

```python
def matmul3(a, b, config):
  ...
  def kernel(...):
    ... # 계산

    plgpu.barrier_wait(mma_done_barrier)
    out_m_index = m_index * 2 + lax.axis_index("cluster")
    out_m_slice = pl.ds(out_m_index * tile_m, tile_m)
    out_gmem_window = out_gmem.at[out_m_slice, n_slice]
    for ni in range(cluster_tile_n // config.epilogue_tile_n):
      ...

  ...
```

## 4. 지속형 커널

다음 단계는 커널을 지속형(persistent)으로 만드는 것입니다. 즉, GPU에서 실제로 동시에 실행할 수 있는 수(SM 수를 2로 나눈 값)만큼만 클러스터를 실행하고, 각 클러스터가 정해진 개수의 출력 타일을 순회하게 합니다. 이 기법을 쓰면 블록 초기화/해제가 SM마다 한 번씩만 수행되므로 그 비용을 더 잘 분산할 수 있고, 에필로그의 SMEM에서 GMEM으로의 복사를 다음 출력 타일의 계산과 조금이나마 겹칠 수 있습니다.

```python
def matmul4(a, b, config):
  ...

  num_sms = jax.extend.backend.get_default_device().core_count
  f = plgpu.kernel(
      ...
      grid=(num_sms // 2,),
      grid_names=("cluster_grid",),
      ...
  )
```

변경은 비교적 간단합니다. {py:func}`plgpu.nd_loop <jax.pallas.mosaic_gpu.nd_loop>` 헬퍼를 사용하여 반복 공간이 `(m_iters, n_iters)`임을 지정하고, `collective_axes=` 인자로 이 공간을 클러스터 그리드에 걸쳐 나누도록 요청합니다.

```python
def matmul4(a, b, config):
  ...

  def kernel(...):
    is_lead_block = lax.axis_index("cluster") == 0

    @plgpu.nd_loop((m_iters, n_iters), collective_axes="cluster_grid")
    def _mn_loop(loop_info: plgpu.NDLoopInfo):
      m_index, n_index = loop_info.index
      m_slice = ...
      n_slice = ...

      ...  # 계산 + 에필로그
```

커널 본문의 계산 부분에서 의미 있는 수정은 하나뿐입니다. 메모리 워프에서 `consumed_barriers`에 대한 처음 몇 번의 대기를 첫 번째 출력 타일을 처리할 때만(`loop_info.local_index == 0`으로 알 수 있습니다) 건너뛰게 하는 것입니다. 두 번째 이후의 타일을 처리할 때는 SMEM 버퍼가 이전 출력 타일을 계산하는 데 사용되었으므로, 버퍼를 덮어쓰기 전에 그 계산이 완료되었는지 확인해야 합니다:

```python
def matmul4(a, b, config):
  ...
  def kernel(...):
    ...
    def _mn_loop(...):
      ...

      @plgpu.warp_map
      def _per_warp(warp_id):

        @pl.when(warp_id == 0)
        def _memory():
          def _loop_body(ki, _):
            slot = lax.rem(ki, max_concurrent_steps)
            @pl.when(jnp.logical_or(ki >= max_concurrent_steps, loop_info.local_index > 0))
            def _():  # 덮어쓰기 전에 데이터가 소비되었는지 확인합니다.
              plgpu.barrier_wait(consumed_barriers.at[slot])
```

마지막으로 커널 에필로그에 한 줄을 덧붙입니다:
```python
def matmul4(a, b, config):
  ...
  def kernel(...):
    ...
    def _mn_loop(...):
      ...  # 계산 + 에필로그
      plgpu.wait_load_tmem()  # MMA가 TMEM을 덮어쓰기 전에 로드가 완료되어야 합니다.
```

주석에 적혀 있듯이 [TMEM 로드는 비동기적](#tmem-loads)이므로, 다음 출력 타일로 넘어가 또 다른 MMA를 발행하여 할당된 TMEM을 덮어쓰기 전에 로드가 완료되기를 기다려야 합니다.

## 5. 에필로그 전용 워프그룹

지속형으로 만든 것은 그 자체로도 유용했지만, 또 다른 최적화도 가능하게 해 줍니다. 이 커널의 유일한 Pallas 스레드는 커널의 계산 부분을 마치면 에필로그 전체를 수행합니다. 하지만 이는 에필로그가 끝날 때까지 텐서 코어에 더 이상 작업을 발행할 수 없다는 뜻입니다!

그래서 간단한 해결책이 나옵니다. Pallas 스레드(워프그룹)를 2개 쓰면 됩니다! 첫 번째 스레드는 MMA 피연산자를 가져오고 MMA 연산을 발행하는 일에만 집중하고, 두 번째 스레드는 에필로그만 수행합니다! 물론 두 스레드가 동시에 실행될 수 있으려면 누적기에 사용하는 TMEM을 이중 버퍼링하고, 동기화를 위한 배리어를 추가로 사용해야 합니다:

```python
def matmul5(a, b, config):
  ...

  f = plgpu.kernel(
      ...,
      num_threads=2,
      thread_name="wg",
      scratch_types=dict(
          ...
          # 이전: plgpu.TMEM((tile_m, cluster_tile_n), jnp.float32, collective=True),
          acc_tmem=plgpu.TMEM(
              (tile_m, 2 * cluster_tile_n), jnp.float32, collective=True
          ),
          ...
          # mma_done_barrier(이제 배리어 2개) + 새로운 store_done_barrier(역시 배리어 2개)
          # 이전: plgpu.Barrier(num_arrivals=1, num_barriers=1, orders_tensor_core=True),
          mma_done_barrier=plgpu.Barrier(
              num_arrivals=1, num_barriers=2, orders_tensor_core=True
          ),
          store_done_barrier=plgpu.ClusterBarrier(
              collective_axes=("cluster",),
              num_arrivals=1,
              num_barriers=2,
              orders_tensor_core=True,
          ),
      ),
  )
```

커널의 시작 부분은 이전과 비슷합니다. `acc_tmem`의 이름을 `acc_tmem_slots`로 바꾸고, 출력 타일에 대한 루프를 진행하면서 그 절반씩을 번갈아 사용합니다:

```python
def matmul(a, b, config):
  ...

  def kernel(a_gmem, b_gmem, out_gmem,
             a_smem, b_smem, acc_tmem_slots, acc_smem,
             load_barriers, consumed_barriers, mma_done_barrier, store_done_barrier):
    wg_idx = lax.axis_index("wg")
    is_lead_block = ...

    @plgpu.nd_loop(...)
    def _mn_loop(...):
      ...
      acc_slot = lax.rem(loop_info.local_index, jnp.int32(2))
      acc_tmem = acc_tmem_slots.at[:, pl.ds(acc_slot * cluster_tile_n, cluster_tile_n)]

      ...
```

계산 부분에는 `wg_idx == 0`이라는 조건이 추가됩니다. 배리어를 사용하는 방식에도 중요한 변경이 두 가지 있습니다. 첫째, TMEM 할당을 MMA에 재사용하려면(`loop_info.local_index >= 2`일 때만 발생합니다) 재사용할 TMEM 절반(`acc_slot`으로 나타냅니다)에 해당하는 `store_done_barrier`를 기다려야 합니다. 둘째, 완료 시 `mma_done_barrier`에 도착(arrive)하도록 텐서 코어에 요청할 때도 두 배리어 중 현재 사용 중인 TMEM 절반에 해당하는 것을 선택해야 합니다.

```{warning}
클러스터에서 MMA를 발행하는 블록은 하나뿐이지만, `store_done_barrier`는 두 블록 모두 기다린다는 점에 유의하세요. 이렇게 해야 하는 이유는 오로지 중간에 `wait` 없이 같은 배리어에 두 번 도착하면 하드웨어 어서션이 발생할 때가 있기 때문입니다.
```

```python
def matmul(a, b, config):
  ...
  def kernel(...):
    ...
    def _mn_loop(...):
      acc_slot = ...
      acc_tmem = ...

      @pl.when(wg_idx == 0)
      def _compute_wg():
        @plgpu.warp_map
        def _per_warp(warp_id):

          @pl.when(warp_id == 0)
          def _memory():
            ... # 메모리 코드는 그대로입니다

          # 저장이 완료될 때까지 기다립니다(처음 두 스텝 제외).
          @pl.when(jnp.logical_and(warp_id == 1, loop_info.local_index >= 2))
          def _wait_store():
            plgpu.barrier_wait(store_done_barrier.at[acc_slot])
          @pl.when(jnp.logical_and(warp_id == 1, is_lead_block))
          def _compute():
            ... # 계산 루프는 그대로입니다
            plgpu.tcgen05_commit_arrive(mma_done_barrier.at[acc_slot], collective_axis="cluster")
```

마지막으로 에필로그를 수정하여 두 번째 워프그룹만 실행하게 하고, 이 워프그룹이 자신이 사용한 TMEM 절반에 해당하는 `store_done_barrier`에 도착하여 저장이 완료되었음을 알리게 합니다.

```python
def matmul(a, b, config):
  ...
  def kernel(...):
    ...
    def _mn_loop(...):
      ... # 계산

      @pl.when(wg_idx == 1)
      def _store_wg():
        ... # 수정하지 않은 에필로그
        plgpu.wait_load_tmem()  # 신호를 보내기 전에 로드가 완료되어야 합니다.
        plgpu.barrier_arrive(store_done_barrier.at[acc_slot])
```

## 6. 그리드 타일링

이 커널의 마지막 변경은 L2를 더 잘 활용하도록 출력 블록을 만들어 내는 순서를 바꾸는 것입니다. 앞서 언급했듯이 계산 유닛은 메모리 시스템에 비해 극도로 빠르므로, 계산 유닛을 계속 바쁘게 만들려면 쓸 수 있는 수단은 모두 써야 합니다.

```{note}
이 기법은 여러 이름으로 불립니다. CUTLASS는 "rasterization order", ThunderKittens는 "supergrouping", Triton 튜토리얼은 "program re-ordering"이라고 부릅니다. 이 문서에서는 "그리드 타일링(grid tiling)"이라는 이름을 사용합니다.
```

여기서 쓰는 전략은 CUTLASS에서 영감을 받았으며 다음과 같이 동작합니다. 먼저 반복 공간의 두 차원 중 더 빠르게 변하는 차원을 선택합니다(이를 `grid_minor_dim`이라고 부릅니다). 그런 다음 그 차원의 타일 크기(`grid_tile_width`)를 선택합니다. 그리드의 보조(minor) 차원 전체를 순회한 뒤에 주(major) 인덱스를 증가시키는 대신, `grid_tile_width`개의 원소를 순회할 때마다 증가시킵니다. 원소를 모두 소진하면 다음 타일로 넘어갑니다. 그런데 여기에 한 가지 묘미가 있습니다! 두 번째 타일의 처음으로 건너뛰지 않고, 끝에서 시작해 거꾸로 거슬러 올라옵니다. 이렇게 하면 타일이 바뀔 때 한쪽 피연산자의 최근 블록 일부를 재사용할 수 있습니다.

이 전략은 매우 흔히 쓰이므로 헬퍼 {py:func}`plgpu.planar_snake <jax.pallas.mosaic_gpu.planar_snake>`를 제공합니다. 이 헬퍼를 사용하면 커널의 변경은 아주 간단합니다:

```python
def matmul(a, b, config):
  ...
  def kernel(...):
    ...
    # 이제 1D 루프만 순회합니다(하지만 여전히 클러스터들에 나눕니다).
    @plgpu.nd_loop((m_iters * n_iters,), collective_axes="cluster_grid")
    def _mn_loop(loop_info: plgpu.NDLoopInfo):
      (lin_idx,) = loop_info.index
      m_index, n_index = plgpu.planar_snake(
          lin_idx,  # 선형 인덱스.
          (m_iters, n_iters),  # 2D 반복 공간.
          config.grid_minor_dim,  # 0 또는 1, 가장 빠르게 변하는 차원을 나타냅니다.
          config.grid_tile_width,  # 가장 빠르게 변하는 차원의 타일 폭.
      )
      ... # 나머지 코드는 그대로입니다
```

이 간단한 기법은 *놀라울 정도로 효과적*이며, 최고 수준의 성능을 달성하는 데 결정적인 역할을 합니다.

## 최종 커널

이 튜토리얼의 끝에 도달했습니다. 축하합니다! 앞의 섹션들에서는 커널 사이의 차이에만 집중했고 전체 소스는 거의 싣지 않았습니다. 구현을 확장해 나갈 때는 관련 없는 세부 사항을 감추는 편이 유용하지만, 전체 소스를 보는 것도 도움이 될 수 있습니다. 그래서 여기에 싣습니다! 전체 구현은 150줄이 채 안 되며, (적어도 벤치마크에 사용한 형태에서는) SOTA 성능에 도달합니다.

```python
def matmul6(a, b, config: TuningConfig):
  dtype = a.dtype
  m, k = a.shape
  _, n = b.shape
  tile_m, tile_n, tile_k = config.tile_m, config.tile_n, config.tile_k
  swizzle = plgpu.find_swizzle(tile_k * jnp.dtype(dtype).itemsize * 8)
  swizzle_elems = swizzle // jnp.dtype(dtype).itemsize
  transforms = (
      plgpu.TilingTransform((8, swizzle_elems)), plgpu.SwizzleTransform(swizzle)
  )
  if m % tile_m != 0:
    raise ValueError(f"{m=} must be divisible by {tile_m=}")
  if n % tile_n != 0:
    raise ValueError(f"{n=} must be divisible by {tile_n=}")
  if k % tile_k != 0:
    raise ValueError(f"{k=} must be divisible by {tile_k=}")
  cluster_tile_m = 2 * tile_m
  cluster_tile_n = 2 * tile_n
  m_iters = m // cluster_tile_m
  n_iters = n // cluster_tile_n
  k_iters = k // tile_k
  max_concurrent_steps = config.max_concurrent_steps

  def kernel(a_gmem, b_gmem, out_gmem,
             a_smem, b_smem, acc_tmem, acc_smem,
             load_barriers, consumed_barriers, mma_done_barrier, store_done_barrier):
    wg_idx = lax.axis_index("wg")
    is_lead_block = lax.axis_index("cluster") == 0

    @plgpu.nd_loop((m_iters * n_iters,), collective_axes="cluster_grid")
    def _mn_loop(loop_info: plgpu.NDLoopInfo):
      (lin_idx,) = loop_info.index
      m_index, n_index = plgpu.planar_snake(
          lin_idx,
          (m_iters, n_iters),
          config.grid_minor_dim,
          config.grid_tile_width,
      )
      m_slice = pl.ds(m_index * cluster_tile_m, cluster_tile_m)
      n_slice = pl.ds(n_index * cluster_tile_n, cluster_tile_n)
      acc_slot = lax.rem(loop_info.local_index, jnp.int32(2))
      mn_acc_tmem = acc_tmem.at[:, pl.ds(acc_slot * cluster_tile_n, cluster_tile_n)]

      @pl.when(wg_idx == 0)
      def _compute_wg():
        @plgpu.warp_map
        def _per_warp(warp_id):

          @pl.when(warp_id == 0)
          def _memory():
            def _loop_body(ki, _):
              slot = lax.rem(ki, max_concurrent_steps)
              @pl.when(jnp.logical_or(ki >= max_concurrent_steps, loop_info.local_index > 0))
              def _():  # 덮어쓰기 전에 데이터가 소비되었는지 확인합니다.
                plgpu.barrier_wait(consumed_barriers.at[slot])
              k_slice = pl.ds(ki * tile_k, tile_k)
              plgpu.copy_gmem_to_smem(
                  a_gmem.at[m_slice, k_slice], a_smem.at[slot], load_barriers.at[slot],
                  collective_axes="cluster", leader_tracked=plgpu.CopyPartition.PARTITIONED(0)
              )
              plgpu.copy_gmem_to_smem(
                  b_gmem.at[k_slice, n_slice], b_smem.at[slot], load_barriers.at[slot],
                  collective_axes="cluster", leader_tracked=plgpu.CopyPartition.PARTITIONED(1)
              )

            lax.fori_loop(0, k_iters, _loop_body, None)

          # 저장이 완료될 때까지 기다립니다(처음 두 스텝 제외).
          @pl.when(jnp.logical_and(warp_id == 1, loop_info.local_index >= 2))
          def _wait_store():
            plgpu.barrier_wait(store_done_barrier.at[acc_slot])
          @pl.when(jnp.logical_and(warp_id == 1, is_lead_block))
          def _compute():
            def _loop_body(ki, _):
              slot = lax.rem(ki, max_concurrent_steps)
              plgpu.barrier_wait(load_barriers.at[slot])  # 데이터가 도착할 때까지 기다립니다.
              plgpu.tcgen05_mma(
                  mn_acc_tmem,
                  a_smem.at[slot],
                  b_smem.at[slot],
                  consumed_barriers.at[slot],
                  accumulate=(ki > 0),
                  collective_axis="cluster",
              )
            lax.fori_loop(0, k_iters, _loop_body, None)
            plgpu.tcgen05_commit_arrive(
                mma_done_barrier.at[acc_slot],
                collective_axis="cluster",
            )

      @pl.when(wg_idx == 1)
      def _store_wg():
        # 이전 mn 스텝의 복사가 완료되었는지 확인합니다.
        plgpu.wait_smem_to_gmem(0, wait_read_only=True)
        plgpu.barrier_wait(mma_done_barrier.at[acc_slot])
        out_m_index = m_index * 2 + lax.axis_index("cluster")
        out_m_slice = pl.ds(out_m_index * tile_m, tile_m)
        out_gmem_window = out_gmem.at[out_m_slice, n_slice]
        for ni in range(cluster_tile_n // config.epilogue_tile_n):
          acc_smem_ni = acc_smem.at[ni % 2]
          ni_slice = pl.ds(ni * config.epilogue_tile_n, config.epilogue_tile_n)
          # 덮어쓰기 전에 이전 복사가 끝났는지 확인합니다.
          plgpu.wait_smem_to_gmem(1, wait_read_only=True)
          acc_smem_ni[...] = plgpu.async_load_tmem(mn_acc_tmem.at[:, ni_slice]).astype(dtype)
          plgpu.commit_smem()
          plgpu.copy_smem_to_gmem(acc_smem_ni, out_gmem_window.at[:, ni_slice])
        plgpu.wait_load_tmem()  # 신호를 보내기 전에 로드가 완료되어야 합니다.
        plgpu.barrier_arrive(store_done_barrier.at[acc_slot])
    plgpu.wait_smem_to_gmem(0, wait_read_only=True)

  num_sms = backend.get_default_device().core_count
  f = plgpu.kernel(
      kernel,
      out_type=jax.ShapeDtypeStruct((m, n), dtype),
      grid=(num_sms // 2,),
      grid_names=("cluster_grid",),
      cluster=(2,),
      cluster_names=("cluster",),
      num_threads=2,
      thread_name="wg",
      scratch_types=dict(
          a_smem=plgpu.SMEM(
              (max_concurrent_steps, tile_m, tile_k), dtype, transforms=transforms
          ),
          b_smem=plgpu.SMEM(
              (max_concurrent_steps, tile_k, tile_n), dtype, transforms=transforms
          ),
          acc_tmem=plgpu.TMEM((tile_m, 2 * cluster_tile_n), jnp.float32, collective=True),
          acc_smem=plgpu.SMEM((2, tile_m, config.epilogue_tile_n), dtype, transforms=transforms),
          load_barriers=plgpu.Barrier(num_arrivals=2, num_barriers=max_concurrent_steps),
          consumed_barriers=plgpu.Barrier(
              num_arrivals=1,
              num_barriers=max_concurrent_steps,
              orders_tensor_core=True,
          ),
          mma_done_barrier=plgpu.Barrier(num_arrivals=1, num_barriers=2, orders_tensor_core=True),
          store_done_barrier=plgpu.ClusterBarrier(
              collective_axes=("cluster",),
              num_arrivals=1,
              num_barriers=2,
              orders_tensor_core=True,
          ),
      )
  )
  return f(a, b)
```
