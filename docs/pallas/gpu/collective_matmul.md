# 집합 행렬 곱셈

텐서 병렬화(TP)와 데이터 병렬화(DP)는 점점 커지는 모델을 여러 가속기에 나눠 담기 위해 가장 많이 쓰는 병렬화 기법입니다. 하지만 두 기법을 함께 쓰다 보면, 추가 통신 없이는 연산을 바로 실행할 수 없는 방식으로 데이터가 샤딩되는 경우가 생깁니다. 트랜스포머(Transformer)의 MLP 블록이 시작되는 부분에서 이런 문제가 자주 발생합니다. 이 지점에서 입력 활성화 값은 배치 축으로 샤딩되어 있고(DP), 가중치는 출력 특징 차원으로 분할되어 있을 수 있습니다(TP).

<center><img src="../../_static/pallas/distributed/collective_all_gather_operands.svg" alt="왼쪽 행렬은 행 기준으로, 오른쪽 행렬은 열 기준으로 절반씩 나뉘어 있습니다"></center>

축약(contraction) 차원은 샤딩되어 있지 않으므로 입력을 그냥 곱하면 될 것 같지만, 문제가 있습니다. 출력의 두 차원을 같은 장치 축으로 샤딩할 수는 없습니다!

이 문제를 푸는 간단한 방법이 있습니다. 활성화 값이나 가중치를 all-gather한 다음(여기서는 활성화 값 쪽에 집중합니다), 샤딩된 상태 그대로인 다른 피연산자와 로컬 행렬 곱셈을 수행하면 됩니다. 이 단순한 전략은 잘 동작하지만 단점이 있습니다. all-gather가 실행되는 동안에는 행렬 곱셈 계산을 시작할 수 없습니다! 하드웨어를 충분히 활용하지 못한다는 뜻입니다!

이 문서에서는 활용도를 높이기 위해 장치 간 통신을 행렬 곱셈과 겹쳐서 수행하는 Pallas:MGPU 커널을 얼마나 간단하게 구현할 수 있는지 보여 줍니다. 이 커널은 문제 크기가 충분히 크면 거의 최적에 가까운 활용도를 달성합니다. 구현에서는 호스트를 거치지 않고 고대역폭 GPU 간 통신을 수행할 수 있는 NVLINK 인터커넥트를 적극적으로 활용합니다.

이 접근 방식만으로도 성능이 상당히 개선됩니다! M=1024, K=4096, N=4096이고 데이터가 정규 분포를 따르는 f16 matmul은 벤치마크 결과 H100 한 대에서 약 43us가 걸립니다. 아래 표에서는 샤드당 형태가 M=1024가 되도록 M 차원을 늘립니다. 이 로컬 실행 시간 추정치에 장치 수를 곱하고 통신 라운드마다 약 6us를 더하면(동기화에 따르는 메모리 펜스의 비용이 큽니다) 분산 커널 실행 시간의 예상 하한을 계산할 수 있습니다. 커널을 벤치마크한 결과는 다음과 같습니다:

| 장치 수 | 커널 시간 | TC 활용도 | 하한 | TC 활용도 | 기준 시간 | TC 활용도 |
|--------------|-------------|----------------|-------------|----------------|----------------|----------------|
| 2            | 102us       | 68%            | 92us        | 75%            | 147us          | 47%            |
| 4            | 212us       | 66%            | 190us       | 73%            | 290us          | 48%            |
| 8            | 436us       | 64%            | 386us       | 72%            | 565us          | 49%            |

보다시피 아직 최적화할 여지가 남아 있지만, 적어도 NCCL all gather와 cuBLAS matmul을 쓰는 기준 구현보다는 활용도가 훨씬 높습니다.

## 알고리즘 개요: 링 All-Gather

`AllGather(A) @ B`를 계산하기 위해, 참여하는 `D`개의 장치로 링을 구성합니다. 각 스텝에서 장치는 마지막으로 받은 샤드(처음에는 자신의 로컬 샤드)를 링의 다음 장치로 전달합니다. 전송이 진행되는 동안에는 마지막으로 받은 `A` 샤드와 로컬 `B` 샤드의 행렬 곱셈을 계산합니다.

![all_gather](../../_static/pallas/distributed/all_gather.svg)

좀 더 형식적으로 설명하면, 이 알고리즘은 `D`개의 스텝으로 진행됩니다. 스텝 `i`(`0 <= i < D`)에서 장치 `d`는 장치 `(d + 1) % D`로부터 샤드 `A_{(d + i) % D}`를 받고(첫 스텝에서는 실제로 받지 않습니다), `A_{(d + i) % D} @ B_d`를 계산한 뒤, 결과를 출력 버퍼의 한 슬라이스에 씁니다. 이 계산과 동시에 장치 `d`는 샤드 `A_{(i + d) % D}`를 장치 `(i - 1) % D`로 보내 스텝 `i + 1`에서 쓸 수 있게 합니다(마지막 스텝에서는 보내지 않습니다). `D`개의 스텝이 끝나면 장치 `d`는 `A`의 모든 샤드를 거쳐 전체 출력을 계산한 상태가 됩니다.

## 장치 간 통신을 위한 Pallas 프리미티브

장치 간 통신에는 다음 세 가지 Pallas 함수를 사용합니다:

*   **`plgpu.remote_ref(ref, device_id)`**: 전역 메모리(GMEM)에 있는 버퍼에 대한 참조를 받아, `device_id`로 지정한 *다른* 장치에 있는 같은 버퍼에 대한 참조를 반환합니다. NVLINK로 통신할 때는 데이터가 원격 메모리에 있더라도 이 참조를 직접 읽거나 쓸 수 있습니다.
*   **`pl.semaphore_signal(sem, device_id=...)`**: 대상 장치의 세마포어(semaphore)를 증가시킵니다. 보통 어떤 작업이 완료되었음을 나타낼 때 사용합니다. 예를 들어 원격 장치가 기다리는 데이터를 전송했다고 알릴 때 씁니다.
*   **`pl.semaphore_wait(sem, value=..., decrement=...)`**: 로컬 세마포어가 특정 값에 도달할 때까지 블록합니다. decrement가 `True`(기본값)이면 세마포어의 값이 기다린 양만큼 감소합니다. `False`이면 연산이 더 효율적이지만, 대기가 끝난 뒤 세마포어의 값을 수정하지 않습니다. 원격 장치의 신호를 기다릴 때 자주 사용합니다.

## Pallas로 구현하기

```{note}
여기서는 가장 흥미로운 세부 사항에 집중할 수 있도록 단순화한 커널만 보여 줍니다. [전체 구현은 예제 디렉터리](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/gpu/collective_matmul_mgpu.py)에서 확인할 수 있습니다.
```

먼저 커널의 설정 부분부터 살펴보겠습니다. 계산 부분에는 `hopper_matmul_mgpu`의 최적화된 matmul 커널 구현을 재사용합니다. 이 계산 커널은 워프 특수화를 활용하므로 Pallas 스레드 3개를 사용합니다. 또한 지속형(persistent) 커널이므로, SM 개수(JAX 장치의 `.core_count`로 조회)만큼 큰 그리드를 실행합니다. 계산 커널은 SMEM 할당에 `pl.run_scoped`를 사용하므로 `scratch_shapes`는 쓰지 않습니다.

```python
def all_gather_lhs_matmul(
    lhs: jax.Array,
    rhs: jax.Array,
    axis_name,
    *,
    config: hopper_matmul_mgpu.TuningConfig,
    dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
  if (num_devices := jax.device_count()) != jax.process_count():
    raise ValueError("The kernel only supports one device per process")
  if (axis_size := lax.axis_size(axis_name)) != num_devices:
    raise ValueError("The kernel can only work over all devices in a Mesh.")
  ...

  m_shard, k = lhs.shape
  _, n_shard = rhs.shape
  tile_m, tile_n, tile_k = config.tile_m, config.tile_n, config.tile_k
  cta_tile_m = tile_m * (1 + (config.wg_dimension == MatmulDimension.M))
  num_sms = jax.extend.backend.get_default_device().core_count

  def kernel_body(lhs_local_ref, rhs_ref, out_ref, scratch_ref):
    ...

  result, _ = plgpu.kernel(
      kernel_body,
      out_shape=[
          # 출력 (M을 모은 형태)
          jax.ShapeDtypeStruct((axis_size * m_shard, n_shard), dtype),
          # LHS all-gather용 스크래치 버퍼
          jax.ShapeDtypeStruct((axis_size - 1, m_shard, k), dtype),
      ],
      grid=(num_sms,),
      num_threads=3, # matmul 커널은 스레드 3개를 사용합니다: 계산 2개, 메모리 1개
      thread_name="wg",
  )(lhs, rhs)
  return result
```

위 커널에는 출력이 두 개 있습니다. 첫 번째는 이 프리미티브의 실제 결과이고, 두 번째는 왼쪽 피연산자를 받기 위한 스크래치 공간으로 사용됩니다. 맨 앞 축을 `axis_size - 1`보다 작게 줄일 수도 있지만, 그러면 보내는 장치에 백프레셔(backpressure)를 도입해야 하고 여기에는 비용이 큰 추가 통신이 필요합니다.

```{note}
이 백프레셔를 다루는 방법은 [TPU 분산 통신 가이드](../tpu/distributed.md#앞서-실행run-ahead과-경쟁-상태)에서 볼 수 있습니다.
```

이제 커널 본문의 윤곽을 살펴보겠습니다:

```python
def all_gather_lhs_matmul(...):
  def kernel_body(lhs_local_ref, rhs_ref, out_ref, scratch_ref, out_smem, received_sem):
    wg_idx = lax.axis_index("wg")
    dev_id = lax.axis_index(axis_name)
    # 이 장치는 dev_id - 1로 전송하여 링을 구성합니다.
    send_dev_id = {axis_name: lax.rem(dev_id + axis_size - 1, axis_size)}
    send_scratch_ref = plgpu.remote_ref(scratch_ref, send_dev_id)

    def device_step(lhs_source_ref, device_offset):
      # 불변 조건: lhs_source_ref에는 A_{(dev_id + device_offset) % D}가 들어 있으며
      # 계산에 사용할 준비가 되어 있습니다.

      ...

    # 첫 스텝을 루프에서 분리해 lhs_local_ref에서 데이터를 직접 읽습니다.
    device_step(lhs_local_ref, 0)
    @pl.loop(1, num_devices)
    def _device_loop(device_offset):
      device_step(scratch_ref.at[device_offset - 1], device_offset)
```

`lax.axis_index(axis_name)`을 조회하여 링에서의 위치를 파악하고, 데이터를 보낼 다음 장치의 인덱스(`send_dev_id`)를 계산합니다. 그런 다음 장치 수만큼 `device_body` 호출을 반복합니다. 루프의 첫 스텝을 분리(peel)하는 이유는 이 스텝에서만 로컬 참조를 전송의 원본으로 사용하기 때문입니다(그 이후에는 앞서 스크래치 버퍼로 받은 데이터를 전송합니다).

이제 메인 루프를 살펴볼 준비가 되었습니다:

```python
def all_gather_lhs_matmul(...):
  ...

  def kernel_body(lhs_local_ref, rhs_ref, out_ref, scratch_ref, out_smem, received_sem):
    ...

    def device_step(lhs_source_ref, device_offset):
      # 출력의 (dev_id + device_offset) % D번째 블록을 계산합니다.
      out_device_idx = lax.rem(device_offset + dev_id, axis_size)
      out_device_m_slice = pl.ds(out_device_idx * m_shard, m_shard)

      # 스텝 `device_offset`에서는 A_{(dev_id + device_offset) % D}를
      # 링의 다음 장치에 있는 스크래치 슬롯 `device_offset`으로 보냅니다.
      # 마지막 스텝에서는 데이터가 원래 출처로 되돌아가게 되므로
      # 전송하지 않습니다.
      next_scratch_slot = device_offset
      is_send_wg = wg_idx == 0 # CTA마다 워프그룹 하나만 전송합니다
      has_send_space = next_scratch_slot < axis_size - 1
      should_send = is_send_wg & has_send_space

      # 이 함수는 hopper_matmul_mgpu.kernel이 파이프라인 본문에서
      # 호출합니다. SMEM에 로드된 LHS 타일을 가져와 링의 다음 장치로
      # TMA 전송을 발행하는 데 사용합니다.
      def send_lhs(m_idx, n_idx, k_idx, a_smem, b_smem, send_ref, should_send):
        del b_smem  # 사용하지 않음.
        # 왼쪽 피연산자를 다시 방문할 때 같은 데이터를 여러 번 보내지
        # 않도록 n_idx == 0일 때만 전송합니다.
        @pl.when(should_send & jnp.bool(n_idx == 0))
        def _():
          k_slice = pl.ds(k_idx * tile_k, tile_k)
          m_slice = pl.ds(m_idx * cta_tile_m, cta_tile_m)
          plgpu.copy_smem_to_gmem(a_smem, send_ref.at[m_slice, k_slice])
          # 이전 복사가 끝날 때까지 기다립니다. matmul 커널의 파이프라인에
          # delay_release=1을 전달하여 적어도 다음 스텝이 끝날 때까지는
          # 입력을 덮어쓰지 않게 하지만, 그보다 더 오래 기다리지는
          # 않습니다.
          plgpu.wait_smem_to_gmem(1, wait_read_only=True)

      hopper_matmul_mgpu.kernel(
          lhs_source_ref,  # 이 스텝의 LHS 샤드
          rhs_ref,  # RHS 샤드는 항상 같습니다
          out_ref.at[out_device_m_slice],  # 업데이트할 출력 슬라이스
          out_smem,
          config=config,
          pipeline_callback=functools.partial(
              send_lhs,
              send_ref=send_scratch_ref.at[next_scratch_slot],
              should_send=should_send,
          ),
          delay_release=1,
      )

      # 다음 스텝의 계산에 쓸 스크래치가 도착할 때까지 기다립니다.
      # 각 장치는 전송을 마치면 이웃 장치에 신호를 보냅니다.
      @pl.when(should_send)
      def _signal():
        # 원격 복사가 끝났는지 확인한 다음 신호를 보냅니다.
        plgpu.wait_smem_to_gmem(0, wait_read_only=False)
        pl.semaphore_signal(received_sem, device_id=send_dev_id)
      @pl.when(has_send_space)
      def _wait():
        # 여기서는 링의 이전 장치에서 데이터가 도착하기를 기다립니다.
        # 각 스텝에서 모든 SM으로부터 신호를 하나씩 받을 것으로 예상합니다.
        # 이 연산을 조금 더 빠르게 하려고 decrement=False를 사용하지만,
        # 그러면 (값이 증가하기만 하므로) 예상 신호 수에 지금까지 진행한
        # 스텝 수를 곱해야 합니다.
        pl.semaphore_wait(received_sem, value=(device_offset + 1) * num_sms, decrement=False)

    ...
```

여기서는 다음 일들이 순서대로 일어납니다:
1. 먼저 루프의 이번 스텝에서 계산할 출력 슬라이스를 구합니다.
2. 그런 다음 최적화된 matmul 커널을 호출하되, `pipeline_callback`을 주입합니다. 계산 커널은 어차피 왼쪽 피연산자를 SMEM으로 가져와야 하므로, 이 콜백으로 그 점을 이용해 TMA 엔진이 로컬 데이터를 다음 장치로 비동기 스트리밍하도록 지시합니다. 이 트래픽은 하드웨어가 투명하게 NVLINK로 라우팅합니다. 전송은 계산 스레드 중 하나에서만, 그리고 왼쪽 피연산자를 처음 방문할 때만 발행한다는 점에 주목하세요(왼쪽 피연산자는 여러 출력 타일을 계산하기 위해 여러 번 다시 로드될 수 있습니다).
3. 마지막으로, 전송을 맡은 스레드는 전송이 완료되었는지 확인하고 받는 장치의 `received_sem`에 신호를 보내 이를 알립니다. 그 후 모든 스레드는 루프의 다음 스텝에 필요한 데이터를 모두 받았다고 확신할 수 있을 때까지 기다립니다(마지막 스텝에서는 대기를 건너뜁니다).

## 커널을 JAX와 통합하기

커널을 호출하려면 `jax.shard_map`으로 감싸야 합니다:
```python
m_shard, n_shard, k = 1024, 1024, 1024
dtype = jnp.float16
mesh = jax.make_mesh((jax.device_count(),), ("x",),
                     axis_types=(jax.sharding.AxisType.Explicit,))
with jax.set_mesh(mesh):
  a = jax.random.normal(jax.random.key(1), (m_shard * jax.device_count(), k), dtype)
  b = jax.random.normal(jax.random.key(2), (k, n_shard * jax.device_count()), dtype)
  a = jax.sharding.reshard(a, P("x", None))
  b = jax.sharding.reshard(b, P(None, "x"))

  # 8xH100용 예시 설정입니다. 사용하는 형태에 맞게 다시 튜닝해야 할 수도 있습니다.
  config = hopper_matmul_mgpu.TuningConfig(
      tile_m=128, tile_n=128, tile_k=64, max_concurrent_steps=4,
      grid_minor_dim=MatmulDimension.N, grid_tile_width=8,
      wg_dimension=MatmulDimension.N,
  )

  kernel = jax.jit(
      jax.shard_map(
          functools.partial(all_gather_lhs_matmul, axis_name="x", config=config),
          out_specs=P(None, "x"),
          check_vma=False,
      )
  )
  c = kernel(a, b)
```
