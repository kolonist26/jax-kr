# GPU 성능 팁

<!--* freshness: { reviewed: '2025-03-20' } *-->

이 문서는 신경망 워크로드의 성능을 높이는 팁을 중점적으로 다룹니다.

## Matmul 정밀도

Nvidia A100 세대 이후의 최신 GPU에서는 대부분의 계산을 `bfloat16` 정밀도로 수행하는 것이 좋을 수 있습니다. 예를 들어 [Flax](https://github.com/google/flax)를 사용한다면 `flax.linen.Dense(..., dtype=jax.numpy.bfloat16)`으로 `Dense` 레이어를 만드세요. 다음은 몇 가지 코드 예시입니다:
* [Flax LM1B 예제](https://github.com/google/flax/tree/main/examples/lm1b)에서는 `Dense` 모듈을 [설정 가능한 dtype으로 생성](https://github.com/google/flax/blob/fd8fd76a4af5307a61f85bac98feab9b26d60db8/examples/lm1b/models.py#L188)하며, [기본값](https://github.com/google/flax/blob/fd8fd76a4af5307a61f85bac98feab9b26d60db8/examples/lm1b/configs/default.py#L112)은 [bfloat16](https://github.com/google/flax/blob/c0087535d7f2e5bfcbf2a7be6825b9f5055a54c6/examples/lm1b/train.py#L431)입니다.
* [MaxText](https://github.com/google/maxtext)에서도 `DenseGeneral` 모듈을 [설정 가능한 dtype으로 생성](https://github.com/google/maxtext/blob/07dc6ce27ced1246407d0de311d4a0d6a9fd46d8/MaxText/layers.py#L592)하며, [기본값은 bfloat16](https://github.com/google/maxtext/blob/07dc6ce27ced1246407d0de311d4a0d6a9fd46d8/MaxText/configs/base.yml#L41)입니다.

## XLA 성능 플래그

```{note}
  JAX-Toolbox에도 [NVIDIA XLA 성능 플래그](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md)를 다루는 페이지가 있습니다.
```

XLA 플래그의 존재 여부와 정확한 동작은 `jaxlib` 버전에 따라 다를 수 있습니다.

`jaxlib==0.4.18`([2023년 10월 6일](https://pypi.org/project/jaxlib/#history) 출시) 기준으로, 다음 XLA 플래그를 설정하면 성능을 높일 수 있습니다. 일부는 GPU 간 통신과 관련되어 있어 여러 장치에서 계산을 실행할 때만 의미가 있고, 나머지는 각 장치의 코드 생성과 관련되어 있습니다.

이 중 일부는 향후 릴리스에서 기본으로 설정될 수 있습니다.

이 플래그들은 셸 환경 변수 `XLA_FLAGS`로 설정할 수 있습니다. 예를 들어 Python 파일 맨 위에 다음과 같이 추가하면 됩니다:
```python
import os
os.environ['XLA_FLAGS'] = (
    '--xla_gpu_triton_gemm_any=True '
    '--xla_gpu_enable_latency_hiding_scheduler=true '
)
```

### 코드 생성 플래그

* **--xla_gpu_triton_gemm_any** 지원되는 모든 GEMM에 Triton 기반 GEMM(matmul) 이미터를 사용합니다. 기본값은 False입니다.

## 통신 팁

### 자동 PGLE와 수동 PGLE

프로파일 기반 지연 시간 추정기(Profile Guided Latency Estimator, PGLE) 워크플로는 계산과 집합 연산(collective)의 실제 실행 시간을 측정하고, 이 프로파일 정보를 XLA 컴파일러에 다시 전달해 스케줄링을 더 잘 결정하게 합니다.

PGLE는 수동으로도 자동으로도 사용할 수 있습니다. 자동 모드에서는 JAX가 한 번의 실행 안에서 프로파일 정보를 수집하고 모듈을 다시 컴파일합니다. 수동 모드에서는 작업을 두 번 실행해야 합니다. 첫 번째 실행에서는 프로파일을 수집해 저장하고, 두 번째 실행에서는 그 데이터를 사용해 컴파일하고 실행합니다.

**중요**: 아래에서 설명하는 두 PGLE 워크플로는 모두 JAX 프로파일러를 사용하는데, JAX 프로파일러는 NVIDIA Nsight Systems 프로파일러와 함께 사용할 수 없습니다. 이 제약은 아래에서 설명하는 것처럼 JAX 컴파일 캐시를 사용해 피할 수 있습니다.

### 자동 PGLE
자동 PGLE는 다음 환경 변수를 설정해 켤 수 있습니다:

필수:
```bash
export JAX_ENABLE_PGLE=true

# JAX 버전 0.5.0 이하에서는 반드시 다음도 포함하세요:
export XLA_FLAGS="--xla_gpu_enable_latency_hiding_scheduler=true"
```

선택:
```bash
export JAX_PGLE_PROFILING_RUNS=3
export JAX_PGLE_AGGREGATION_PERCENTILE=85

# 현재 자동 PGLE 프로파일 수집은 커맨드 버퍼와 함께 동작하지 않습니다.
# 커맨드 버퍼가 켜져 있으면 자동 PGLE가 프로파일을 수집하는 동안 이를 끄고
# 재컴파일이 끝난 뒤 다시 켭니다. PGLE 프로파일 사용 여부와 관계없이
# 커맨드 버퍼 로직을 일관되게 유지해야 한다면 다음과 같이
# 직접 끌 수 있습니다:
export XLA_FLAGS="${XLA_FLAGS} --xla_gpu_enable_command_buffer=''"
```

또는 JAX에서 다음과 같이 설정할 수도 있습니다:

```
import jax
from jax._src import config

with config.enable_pgle(True), config.pgle_profiling_runs(1):
  # 프로파일러가 성능 정보를 수집하는 상태로 실행합니다.
  train_step()
  # PGLE 프로파일 결과를 사용해 자동으로 다시 컴파일합니다.
  train_step()
  ...
```

프로파일 데이터를 수집하기 위한 반복 실행 횟수는 `JAX_PGLE_PROFILING_RUNS`를 바꿔 조절할 수 있습니다. 이 값을 늘리면 프로파일 정보의 품질은 좋아지지만, 최적화되지 않은 학습 스텝의 수도 늘어납니다.

멀티 프로세스 작업에서는 프로파일링하는 각 실행 앞에 계산에 참여하는 모든 장치에 걸친 배리어가 놓이며, 이 배리어는 프로파일러가 시작된 뒤에 대기열에 들어갑니다. 프로파일러를 시작하는 데 걸리는 시간은 프로세스마다 다릅니다. 배리어가 없으면 그 실행의 첫 번째 집합 연산이 이 시간차를 떠안게 되고, 기다린 시간이 그 연산의 비용으로 기록됩니다.

스텝 간 성능 편차가 너무 커서 의미 없는 측정값을 걸러 내기 어렵다면 `JAX_PGLE_AGGREGATION_PERCENTILE` 값을 줄이는 것이 도움이 될 수 있습니다.

**주의:** 자동 PGLE는 미리 컴파일된 모듈에서는 동작하지 않습니다. JAX가 실행 중에 모듈을 다시 컴파일해야 하므로, 자동 PGLE는 사전 컴파일(AoT)에서도 다음과 같은 경우에도 동작하지 않습니다:

```
import jax
from jax._src import config

train_step_compiled = train_step().lower().compile()

with config.enable_pgle(True), config.pgle_profiling_runs(1):
  train_step_compiled()
  # 모듈이 미리 컴파일되었으므로 효과가 없습니다.
  train_step_compiled()
```

#### AutoPGLE를 사용할 때 NVIDIA Nsight Systems 프로파일 수집하기
[jax#24910](https://github.com/jax-ml/jax/pull/24910)(JAX v0.5.1 이상)에서 새로운 JAX 설정 옵션 `JAX_COMPILATION_CACHE_EXPECT_PGLE`이 추가되었습니다. 이 옵션은 JAX가 PGLE로 최적화된 컴파일 함수를 영구 컴파일 캐시에서 불러오도록 시도하게 합니다.

이를 이용하면 두 단계로 진행할 수 있습니다. 첫 번째 단계에서는 PGLE로 최적화된 함수를 캐시에 기록합니다:
```bash
export JAX_ENABLE_COMPILATION_CACHE=yes          # 꼭 필요하지는 않음, 기본으로 켜져 있음
export JAX_COMPILATION_CACHE_DIR=/root/jax_cache
JAX_ENABLE_PGLE=yes python my-model.py
```
두 번째 단계에서는 Nsight Systems를 사용하고, PGLE로 최적화된 함수를 캐시에서 불러옵니다:
```bash
JAX_COMPILATION_CACHE_EXPECT_PGLE=yes nsys profile python my-model.py
```
영구 컴파일 캐시와 주의해야 할 함정에 대한 자세한 내용은 [이 페이지](https://docs.jax.dev/en/latest/persistent_compilation_cache.html#pitfalls)도 참고하세요.

### 수동 PGLE

수동 PGLE를 사용하고 싶다면 XLA/GPU에서의 워크플로는 다음과 같습니다:

- 1. 비동기 집합 연산과 지연 시간 은닉 스케줄러(latency hiding scheduler)를 켠 상태로 워크로드를 한 번 실행합니다.

다음과 같이 설정하면 됩니다:

```bash
export XLA_FLAGS="--xla_gpu_enable_latency_hiding_scheduler=true"
```

- 2. JAX 프로파일러로 프로파일을 수집하고 후처리해, 추출한 명령어 지연 시간을 바이너리 protobuf 파일로 저장합니다.

```python
import os
from etils import epath
import jax
from jax.experimental import profiler as exp_profiler

# 프로파일 디렉터리를 정의합니다
profile_dir = 'gs://my_bucket/profile'
jax.profiler.start_trace(profile_dir)

# 워크플로를 실행합니다
# for i in range(10):
#   train_step()

# 트레이스를 중지합니다
jax.profiler.stop_trace()
profile_dir = epath.Path(profile_dir)
directories = profile_dir.glob('plugins/profile/*/')
directories = [d for d in directories if d.is_dir()]
rundir = directories[-1]
logging.info('rundir: %s', rundir)

# 프로파일을 후처리합니다
fdo_profile = exp_profiler.get_profiled_instructions_proto(os.fspath(rundir))

# 프로파일 proto를 파일에 저장합니다.
dump_dir = rundir / 'profile.pb'
dump_dir.parent.mkdir(parents=True, exist_ok=True)
dump_dir.write_bytes(fdo_profile)

```

이 단계가 끝나면 코드에서 출력한 `rundir` 아래에 `profile.pb` 파일이 생깁니다.

- 3. 이 파일을 컴파일에 전달하면서 워크로드를 다시 실행합니다.

`profile.pb` 파일은 `--xla_gpu_pgle_profile_file_or_directory_path` 플래그로 전달해야 합니다.

```bash
 export XLA_FLAGS="--xla_gpu_enable_latency_hiding_scheduler=true --xla_gpu_pgle_profile_file_or_directory_path=/path/to/profile/profile.pb"
```

XLA에서 로깅을 켜고 프로파일이 올바른지 확인하려면 로깅 수준에 `INFO`가 포함되도록 설정하세요:

```bash
export TF_CPP_MIN_LOG_LEVEL=0
```

실제 워크플로를 실행하세요. 실행 로그에 다음과 같은 내용이 보이면 지연 시간 은닉 스케줄러가 프로파일을 사용하고 있다는 뜻입니다:

```
2023-07-21 16:09:43.551600: I external/xla/xla/service/gpu/gpu_hlo_schedule.cc:478] Using PGLE profile from /tmp/profile/plugins/profile/2023_07_20_18_29_30/profile.pb
2023-07-21 16:09:43.551741: I external/xla/xla/service/gpu/gpu_hlo_schedule.cc:573] Found profile, using profile guided latency estimator
```

#### 플래그

* **--xla_gpu_enable_latency_hiding_scheduler** 이 플래그는 비동기 통신을 계산과 효율적으로 겹치게 하는 지연 시간 은닉 스케줄러를 켭니다. 기본값은 False입니다.
* **--xla_gpu_memory_limit_slop_factor** 이 플래그는 사용 가능한 전체 메모리에 곱하는 배수로, 지연 시간 은닉 스케줄러(LHS)가 메모리 절감과 지연 시간 은닉 최적화 사이에서 균형을 잡는 기준이 되는 임계값을 만듭니다. 기본값은 95입니다.

  이 배수는 사실상 컴파일러 패스의 메모리 한도를 정하며, 스케줄러가 언제 무엇을 우선할지 결정합니다:
    1. 메모리 절감: 메모리 사용량이 계산된 임계값에 가까워지거나 이를 넘을 때.
    2. 지연 시간 은닉: 메모리 사용량이 임계값보다 낮을 때. 일시적으로 메모리 사용량이 늘어날 수 있지만 전체 성능을 높이는 더 공격적인 최적화를 허용합니다.

  이 배수를 조정하면 메모리 효율과 성능 최적화 사이의 절충을 세밀하게 조율할 수 있습니다.
* **--xla_gpu_all_gather_combine_threshold_bytes**
  **--xla_gpu_reduce_scatter_combine_threshold_bytes**
  **--xla_gpu_all_reduce_combine_threshold_bytes**
  이 플래그들은 여러 개의 작은 `AllGather`/`ReduceScatter`/`AllReduce`를 언제 하나의 큰 `AllGather`/`ReduceScatter`/`AllReduce`로 합쳐 장치 간 통신에 드는 시간을 줄일지 조절합니다. 예를 들어 Transformer 기반 워크로드에서 `AllGather`/`ReduceScatter` 임계값은 적어도 Transformer 레이어 하나의 가중치 `AllGather`/`ReduceScatter`를 합칠 수 있을 만큼 높게 조정하는 것을 고려해 보세요. 기본적으로 `combine_threshold_bytes`는 256으로 설정됩니다.

### GPU에서의 파이프라인 병렬화

#### XLA 플래그 사용하기
XLA는 SPMD 기반 파이프라인 병렬화 최적화를 구현합니다. 이는 순방향 패스와 역방향 패스를 여러 파이프라인 단계로 나누는 확장 기법입니다. 각 장치(또는 장치 그룹)는 이전 파이프라인 단계의 결과(또는 파이프라인 입력)를 처리하고, 파이프라인 끝에 도달할 때까지 부분 결과를 다음 단계로 보냅니다. 이 최적화는 계산의 지연 시간이 통신보다 클 때 가장 효과적입니다. 컴파일 시점에 통신이 계산과 겹치도록 연산이 재배치됩니다.

최적화된 스케줄을 위해 다음 XLA 플래그를 권장합니다:
```
--xla_gpu_enable_latency_hiding_scheduler=true
--xla_gpu_enable_command_buffer=''
--xla_disable_hlo_passes=collective-permute-motion
--xla_gpu_experimental_pipeline_parallelism_opt_level=PIPELINE_PARALLELISM_OPT_LEVEL_ENABLE
```

다음 JAX 예제는 통신 연산이 계산과 겹치도록 스케줄링되는 패턴을 보여 줍니다. 이 예제에서는 통신 링(장치 0 -> 장치 1 -> 장치 2 -> 장치 3 -> 장치 0)을 이루는 GPU 4개를 사용해 최적화된 파이프라인 병렬화 스케줄링을 구성하는 방법을 설명합니다. `0 -> 1 -> 2 -> 3` 패턴을 순방향 에지(forward edge), `3 -> 0`을 역방향 에지(back edge)라고 부르겠습니다.

```
# 임포트와 설정
import functools
import jax
from jax import sharding
from jax.experimental import mesh_utils
import jax.numpy as jnp
import jax.random

NUM_DEVICES = 4
NUM_MICROBATCHES = 5
NUM_CIRC_REPEATS = 2
CONTRACTING_DIM_SIZE = 4096
NON_CONTRACTING_DIM_SIZE = 8192
COMPUTE_INTENSITY = 32

# "순방향 에지"를 위한 collective permute를 만듭니다.
# 0->1, 1->2, ... (N-2)->(N-1)
def shift_right(arr):
  padding = [[1, 0]] + [[0, 0]] * (arr.ndim - 1)
  # 기울기가 pad가 되도록 보장하기 위해 lax.slice를 사용합니다.
  return jax.lax.slice(jnp.pad(arr, padding), [0] * arr.ndim, arr.shape)


# "역방향 에지"를 위한 collective permute를 만듭니다.
# (N-1)->0
def cycle_back(arr):
  padding = [[0, NUM_DEVICES - 1]] + [[0, 0]] * (arr.ndim - 1)
  return jax.lax.slice(
      jnp.pad(arr, padding),
      [NUM_DEVICES - 1] + [0] * (arr.ndim - 1),
      (NUM_DEVICES - 1 + arr.shape[0],) + arr.shape[1:],
  )


def select_on_first_device(then_value, else_value):
  assert then_value.shape == else_value.shape
  is_first_device = jax.lax.broadcasted_iota("int32", then_value.shape, 0) == 0
  return jnp.where(is_first_device, then_value, else_value)


def select_on_last_device(then_value, else_value):
  assert then_value.shape == else_value.shape
  is_last_device = (
      jax.lax.broadcasted_iota("int32", then_value.shape, 0) == NUM_DEVICES - 1
  )
  return jnp.where(is_last_device, then_value, else_value)


def select_on_first_cycle(i, then_value, else_value):
  assert then_value.shape == else_value.shape
  is_first_cycle = i < NUM_MICROBATCHES
  return jnp.where(is_first_cycle, then_value, else_value)


def while_body(carry, i):
  """Body of the pipeline while loop."""
  weights, input_buffer, output_buffer, fwd_edge_data, bwd_edge_data = carry

  # 입력 버퍼에서 입력 데이터를 읽습니다.
  input_data = jax.lax.dynamic_slice(
      input_buffer,
      (0, (i + 0) % NUM_MICROBATCHES, 0, 0),
      (NUM_DEVICES, 1, CONTRACTING_DIM_SIZE, NON_CONTRACTING_DIM_SIZE),
  )

  # "순방향 에지"의 collective permute는 데이터를 다음 단계로 옮깁니다.
  fwd_edge_data = shift_right(fwd_edge_data)

  # 장치와 파이프라인 사이클에 따라 계산 인자를 선택합니다.
  compute_argument = select_on_first_device(
      select_on_first_cycle(i, input_data, bwd_edge_data),
      fwd_edge_data,
  ).reshape((NUM_DEVICES, CONTRACTING_DIM_SIZE, NON_CONTRACTING_DIM_SIZE))

  # 계산을 흉내 내기 위한 몇 번의 matmul입니다.
  tmp = compute_argument
  for _ in range(COMPUTE_INTENSITY):
    tmp = jax.lax.dot_general(weights, tmp, (((2,), (1,)), ((0,), (0,))))
  compute_result = tmp.reshape(
      (NUM_DEVICES, 1, CONTRACTING_DIM_SIZE, NON_CONTRACTING_DIM_SIZE)
  )

  # 버퍼에서 데이터를 읽어 "역방향 에지"를 통해
  # 파이프라인의 첫 번째 장치로 전달합니다.
  bwd_edge_data = jax.lax.dynamic_slice(
      output_buffer,
      (0, (1 + i) % NUM_MICROBATCHES, 0, 0),
      (NUM_DEVICES, 1, CONTRACTING_DIM_SIZE, NON_CONTRACTING_DIM_SIZE),
  )

  # "역방향 에지"의 collective permute는 데이터를 첫 번째 장치로 전달합니다.
  bwd_edge_data = cycle_back(bwd_edge_data)

  # 출력 버퍼를 업데이트합니다. 데이터 의존성을 피하기 위해
  # 버퍼에서 읽은 뒤에 업데이트합니다.
  output_buffer = jax.lax.dynamic_update_slice(
      output_buffer,
      compute_result,
      (0, (2 + i) % NUM_MICROBATCHES, 0, 0),
  )

  fwd_edge_data = compute_result
  carry = (
      weights,
      input_buffer,
      output_buffer,
      fwd_edge_data,
      bwd_edge_data,
  )
  return carry, i


@jax.jit(static_argnames=["mesh"])
def entry_computation(weights, input_buffer, mesh):

  # 출력 버퍼를 초기화합니다.
  output_buffer = jnp.zeros_like(input_buffer)

  # while 루프를 통해 전달되는 순방향 및 역방향 에지용 더미 데이터를 초기화합니다.
  dummy_data = jnp.zeros(
      shape=(NUM_DEVICES, 1, CONTRACTING_DIM_SIZE, NON_CONTRACTING_DIM_SIZE)
  ).astype(jnp.float32)
  dummy_data = jax.device_put(
      dummy_data,
      sharding.NamedSharding(
          mesh, sharding.PartitionSpec("x")
      ),
  )

  # 파이프라인을 시작합니다.
  carry = weights, input_buffer, output_buffer, dummy_data, dummy_data
  num_iterations = NUM_CIRC_REPEATS * NUM_MICROBATCHES + NUM_DEVICES - 1
  carry, _ = jax.lax.scan(while_body, carry, xs=jnp.arange(num_iterations))
  _, _, output_buffer, _, _ = carry

  return output_buffer


def main(_):

  # 장치 수가 일정하다고 가정합니다.
  assert NUM_DEVICES == jax.local_device_count()

  # 메시를 만듭니다.
  mesh = sharding.Mesh(
      mesh_utils.create_device_mesh([NUM_DEVICES]),
      axis_names=["x"],
  )

  # 가중치를 초기화합니다.
  weights = 1.0 / CONTRACTING_DIM_SIZE
  weights = jax.lax.broadcast_in_dim(
      weights,
      shape=(NUM_DEVICES, CONTRACTING_DIM_SIZE, CONTRACTING_DIM_SIZE),
      broadcast_dimensions=(),
  )
  weights = jax.device_put(
      weights,
      sharding.NamedSharding(
          mesh, sharding.PartitionSpec("x")
      ),
  )

  # 무작위 입력을 초기화하고 모든 장치에 복제합니다.
  random_key = jax.random.key(0)
  input_buffer = jax.random.uniform(
      random_key,
      shape=(
          NUM_MICROBATCHES,
          CONTRACTING_DIM_SIZE,
          NON_CONTRACTING_DIM_SIZE,
      ),
  )
  input_buffer = jax.lax.broadcast_in_dim(
      input_buffer,
      shape=(
          NUM_DEVICES,
          NUM_MICROBATCHES,
          CONTRACTING_DIM_SIZE,
          NON_CONTRACTING_DIM_SIZE,
      ),
      broadcast_dimensions=[1, 2, 3],
  )
  input_buffer = jax.device_put(
      input_buffer,
      sharding.NamedSharding(
          mesh, sharding.PartitionSpec("x")
      ),
  )

  # 계산을 실행합니다.
  output_buffer = entry_computation(weights, input_buffer, mesh)
  print(f"output_buffer = \n{output_buffer}")
```

#### `psend`와 `precv` 사용하기

위의 JAX 예제는 `collective-permute` HLO 명령어로 로우어링(lowering)되며, GPU에서는 이 명령어가 `ncclSend`와 `ncclRecv`로 구현됩니다. 집합 연산의 순서를 더 세밀하게 제어하고 싶다면 `jax.lax.psend`와 `jax.lax.precv`를 직접 사용할 수 있습니다. 문법 면에서 이 두 함수는 대응하는 HLO 연산과 비슷합니다. *하나의* `psend` 또는 `precv`에 있는 소스-타깃 쌍이 사이클을 이루거나, `psend`에 짝이 되는 `precv`가 없거나 그 반대인 경우에는 프로그램이 교착 상태(deadlock)에 빠진다는 점에 유의해야 합니다.

장치 통신 패턴에 사이클이 필요하다면 다음 두 가지를 지켜 교착 상태를 피할 수 있습니다. (1) 어떤 `psend`나 `precv` 함수도 단독으로는 소스-타깃 쌍에 사이클이 없어야 하고, (2) 가짜 데이터 의존성을 삽입해 send/recv 쌍이 순차적으로 실행되게 해야 합니다. `psend`/`precv` 쌍 사이에는 어떤 집합 연산도 스케줄링될 수 없으며, JAX 수준에서 이를 제어하는 방법은 `jax.lax.optimization_barrier`뿐입니다. [`shard_map_test.py`](https://github.com/jax-ml/jax/blob/main/tests/shard_map_test.py) 파일의 테스트 케이스 `test_psend_precv_basic_with_no_deadlock_cycle`이 그런 예입니다.

앞 절의 파이프라인 병렬화 예제는 XLA 플래그 `--xla_gpu_experimental_pipeline_parallelism_opt_level`을 사용합니다. 직접 파이프라인을 구성한다면 이 플래그 없이 `psend`와 `precv`를 사용해 같은 프로그램을 다시 작성할 수 있습니다.

```
## 설정과 임포트는 위와 같습니다
def while_body(carry, i):
  (
      weights,
      input_buffer,
      output_buffer,
      prev_compute_res,
      prev_stage_slice_fwd,
      prev_stage_slice_bwd,
  ) = carry

  # 입력 버퍼에서 입력 데이터를 읽습니다.
  input_slice = jax.lax.dynamic_slice(
      input_buffer,
      (0, (i + 0) % NUM_MICROBATCHES, 0, 0),
      (1, 1, CONTRACTING_DIM_SIZE, NON_CONTRACTING_DIM_SIZE),
  )

  # send_fwd
  fwd_send_token = jax.lax.psend(
      prev_compute_res,
      axis_name="x",
      perm=[(0, 1), (1, 2), (2, 3)],
  )

  # 장치와 파이프라인 사이클에 따라 계산 인자를 선택합니다
  compute_argument = select_on_first_device(
      select_on_first_cycle(i, input_slice, prev_stage_slice_bwd),
      prev_stage_slice_fwd,
  ).reshape((1, CONTRACTING_DIM_SIZE, NON_CONTRACTING_DIM_SIZE))

  tmp = compute_argument
  for _ in range(COMPUTE_INTENSITY):
    tmp = jax.lax.dot_general(weights, tmp, (((2,), (1,)), ((0,), (0,))))
  compute_result = tmp.reshape(
      (1, 1, CONTRACTING_DIM_SIZE, NON_CONTRACTING_DIM_SIZE)
  )

  buffer_slice_for_bwd_ppermute = jax.lax.dynamic_slice(
      output_buffer,
      (0, (i + 1) % NUM_MICROBATCHES, 0, 0),
      (1, 1, CONTRACTING_DIM_SIZE, NON_CONTRACTING_DIM_SIZE),
  )

  # ppermute가 send_fwd 뒤에 스케줄링되게 합니다
  buffer_slice_for_bwd_ppermute_after_send_fwd, _ = (
      jax.lax.optimization_barrier(
          (buffer_slice_for_bwd_ppermute, fwd_send_token)
      )
  )
  # ppermute_bwd
  ppermute_bwd_data = jax.lax.ppermute(
      buffer_slice_for_bwd_ppermute_after_send_fwd,
      axis_name="x",
      perm=[(3, 0)],
  )

  # recv가 ppermute 뒤에 스케줄링되게 합니다
  precv_token, _ = jax.lax.optimization_barrier(
      (jax.lax.create_token(), ppermute_bwd_data)
  )

  # recv_fwd, 다음 반복의 send_fwd와 짝을 이룹니다
  fwd_recv_data = jax.lax.precv(
      precv_token,
      out_shape=jax.ShapeDtypeStruct(
          input_slice.shape, input_slice.dtype
      ),
      axis_name="x",
      perm=[(0, 1), (1, 2), (2, 3)],
  )
  update_output_buffer = jax.lax.dynamic_update_slice(
      output_buffer,
      compute_result,
      (0, (i + 2) % NUM_MICROBATCHES, 0, 0),
  )
  carry = (
      weights,
      input_buffer,
      update_output_buffer,
      compute_result,
      fwd_recv_data,
      ppermute_bwd_data,
  )
  return carry, i


def entry_computation(
    weights, input_buffer, dummy_data, mesh
):

  # 출력 버퍼를 초기화합니다.
  output_buffer = jnp.zeros_like(input_buffer)

  # 파이프라인을 시작합니다.
  dummy_slice_fwd = jax.lax.precv(
      jax.lax.create_token(),
      jax.ShapeDtypeStruct.like(dummy_data),
      axis_name="x",
      perm=[(0, 1), (1, 2), (2, 3)],
  )

  carry = (
      weights,
      input_buffer,
      output_buffer,
      dummy_slice_fwd,
      dummy_data,
      dummy_data,
  )

  num_iterations = NUM_CIRC_REPEATS * NUM_MICROBATCHES + NUM_DEVICES - 1
  carry, _ = jax.lax.scan(while_body, carry, xs=jnp.arange(num_iterations))

  _ = jax.lax.psend(
      carry[3],
      axis_name="x",
      perm=[(0, 1), (1, 2), (2, 3)],
  )

  _, _, output_buffer, _, _, _ = carry

  return output_buffer


def main(_):

  # 장치 수가 일정하다고 가정합니다.
  assert NUM_DEVICES == jax.local_device_count()

  # 메시를 만듭니다.
  mesh = Mesh(
      mesh_utils.create_device_mesh([NUM_DEVICES]),
      axis_names=["x"],
  )
  # 가중치를 초기화합니다.
  weights = 1.0 / CONTRACTING_DIM_SIZE
  weights = jax.lax.broadcast_in_dim(
      weights,
      shape=(NUM_DEVICES, CONTRACTING_DIM_SIZE, CONTRACTING_DIM_SIZE),
      broadcast_dimensions=(),
  )
  weights = jax.device_put(
      weights, NamedSharding(mesh, P("x"))
  )
  # 입력을 초기화합니다.
  random_key = jax.random.key(0)
  input_buffer = jax.random.uniform(
      random_key,
      shape=(
          NUM_MICROBATCHES,
          CONTRACTING_DIM_SIZE,
          NON_CONTRACTING_DIM_SIZE,
      ),
  )
  input_buffer = jax.lax.broadcast_in_dim(
      input_buffer,
      shape=(
          NUM_DEVICES,
          NUM_MICROBATCHES,
          CONTRACTING_DIM_SIZE,
          NON_CONTRACTING_DIM_SIZE,
      ),
      broadcast_dimensions=[1, 2, 3],
  )

  input_buffer = jax.device_put(
      input_buffer,
      NamedSharding(mesh, P("x")),
  )
  # while 루프를 통해 전달되는 순방향 및 역방향 에지용
  # 더미 데이터를 초기화합니다.
  dummy_slice = jnp.zeros(
      shape=(NUM_DEVICES, 1, CONTRACTING_DIM_SIZE, NON_CONTRACTING_DIM_SIZE)
  ).astype(jnp.float32)
  dummy_data = jax.device_put(
      dummy_slice,
      NamedSharding(mesh, P("x")),
  )

  entry = partial(entry_computation, mesh=mesh)

  output_buffer = jax.jit(
      jax.shard_map(
          entry,
          mesh=mesh,
          in_specs=P("x"),
          out_specs=P("x"),
          check_vma=False,
      )
  )(weights, input_buffer, dummy_data)
  print(f"output_buffer = \n{output_buffer}")
```

## NCCL 플래그

다음 Nvidia NCCL 플래그 값은 Nvidia GPU에서 단일 호스트, 여러 장치로 계산할 때 유용할 수 있습니다:

```python
os.environ.update({
  "NCCL_LL128_BUFFSIZE": "-2",
  "NCCL_LL_BUFFSIZE": "-2",
   "NCCL_PROTO": "SIMPLE,LL,LL128",
 })
```

이 NCCL 플래그들은 단일 호스트 통신 속도를 높일 수 있습니다. 멀티 호스트 통신에는 아직 유용하지 않은 것으로 보입니다.

## 멀티 프로세스

노드당 하나가 아니라 GPU당 하나의 프로세스를 사용할 것을 권장합니다. 경우에 따라 JIT 컴파일된 계산의 속도를 높일 수 있습니다. SLURM에서 실행하면 {func}`jax.distributed.initialize` API가 이 구성을 자동으로 인식합니다. 다만 이는 경험칙일 뿐이므로, GPU당 프로세스 하나와 노드당 프로세스 하나를 실제 사용 사례에서 모두 테스트해 보는 것이 좋습니다.
