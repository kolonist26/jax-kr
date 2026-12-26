(jax-201-gpu-memory-allocation)=
# GPU 메모리 할당

<!--* freshness: { reviewed: '2026-07-10' } *-->

**JAX는 첫 JAX 연산이 실행될 때 전체 GPU 메모리의 75%를 미리 할당하며, 기본 풀은 필요에 따라 그 이상으로 커질 수 있습니다.** 메모리 비율을 지정하는 두 환경 변수가 모두 설정되지 않은 경우, JAX는 XLA의 `0.75+` 메모리 정책을 선택합니다. 처음에 75%를 예약하고, 증가 상한은 전체 GPU 메모리의 100%로 두는 정책입니다. 실제로 얼마나 커지는지는 사용 가능한 메모리에 따라 다릅니다. 이는 공간적으로 분할되어 미리 할당되는 BFC 장치 메모리 풀에 적용되며, 집합 연산(collective) 버퍼는 여전히 초기 영역으로 제한됩니다. 다른 할당자 모드는 초기 비율을 사용하는 기존 동작을 유지합니다. `XLA_FLAGS`에 `--xla_gpu_memory_fraction_policy`를 명시하면 이 정책 대신 적용됩니다. `--xla_gpu_enable_nccl_user_buffers_in_default_space`를 켜면 집합 연산 메모리를 등록하기 위해 공간 분할 BFC 풀이 초기 크기로 고정됩니다.

미리 할당하면 할당 오버헤드와 메모리 단편화가 최소화되지만, 때로는 메모리 부족(OOM) 오류가 발생할 수 있습니다. 다음 환경 변수로 기본 동작을 바꿀 수 있습니다:

**`XLA_PYTHON_CLIENT_PREALLOCATE=false`**

사전 할당 동작을 끕니다. 대신 JAX는 필요할 때마다 GPU 메모리를 할당하므로 전체 메모리 사용량이 줄어들 수 있습니다. 하지만 이 방식은 GPU 메모리 단편화에 더 취약해서, 사용 가능한 GPU 메모리를 대부분 사용하는 JAX 프로그램은 사전 할당을 끄면 OOM이 발생할 수 있습니다. BFC 할당자에서는 메모리 비율을 명시하지 않는 한 기본 75% 메모리 한도가 유지됩니다.

**`XLA_CLIENT_MEM_FRACTION=.XX`**

BFC 할당자의 경우 전체 GPU 메모리의 XX%를 고정 한도로 설정하고, 그 비율을 넘어 커지지 않게 합니다. 사전 할당이 켜져 있으면 JAX는 그만큼의 메모리를 미리 할당합니다. 이전과 같은 고정 75% 한도를 유지하려면 `XLA_CLIENT_MEM_FRACTION=0.75`로 설정하세요. 사전 할당량을 낮추면 JAX 프로그램이 시작할 때 발생하는 OOM을 해결할 수 있습니다. (기존 코드에서 예전 이름인 `XLA_PYTHON_CLIENT_MEM_FRACTION`을 볼 수도 있습니다. 이 이름은 지원 중단 예정(deprecated)이며 `XLA_CLIENT_MEM_FRACTION`으로 대체되었습니다.)

**`XLA_PYTHON_CLIENT_ALLOCATOR=platform`**

JAX가 필요한 만큼만 그때그때 정확히 할당하고, 더 이상 필요하지 않은 메모리는 해제하게 합니다(GPU 메모리를 재사용하지 않고 해제하는 설정은 이것뿐입니다). 매우 느리므로 일반적인 용도로는 권장하지 않지만, GPU 메모리 사용량을 최소한으로 줄여 실행하거나 OOM 오류를 디버깅할 때 유용할 수 있습니다.

## OOM 오류의 흔한 원인

**여러 JAX 프로세스를 동시에 실행하는 경우.**

`XLA_CLIENT_MEM_FRACTION`으로 각 프로세스에 적절한 양의 메모리를 지정하거나, `XLA_PYTHON_CLIENT_PREALLOCATE=false`로 설정하세요.

**JAX와 GPU용 TensorFlow를 동시에 실행하는 경우.**

TensorFlow도 기본적으로 메모리를 미리 할당하므로, 여러 JAX 프로세스를 동시에 실행하는 경우와 비슷합니다.

한 가지 해결책은 CPU 전용 TensorFlow를 사용하는 것입니다(예: TF로 데이터 로딩만 하는 경우). `tf.config.experimental.set_visible_devices([], "GPU")` 명령으로 TensorFlow가 GPU를 사용하지 못하게 할 수 있습니다.

또는 `XLA_CLIENT_MEM_FRACTION`이나 `XLA_PYTHON_CLIENT_PREALLOCATE`를 사용하세요. TensorFlow의 GPU 메모리 할당을 설정하는 비슷한 옵션도 있습니다. [GPU 사용하기: GPU 메모리 증가 제한](https://www.tensorflow.org/guide/gpu#limiting_gpu_memory_growth)을 참고하세요.

**디스플레이용 GPU에서 JAX를 실행하는 경우.**

`XLA_CLIENT_MEM_FRACTION`이나 `XLA_PYTHON_CLIENT_PREALLOCATE`를 사용하세요.

**자동 재계산(rematerialization) 패스가 좋지 않은 선택을 하는 경우.**

때로는 XLA의 자동 재계산 HLO 패스를 꺼서 컴파일러가 좋지 않은 재계산 선택을 하지 않도록 하는 편이 낫습니다. 이 패스는 기본적으로 켜져 있으며, `jax.config.update('jax_compiler_enable_remat_pass', False)`로 끌 수 있습니다. 켜고 끄는 데 따라 계산량과 메모리 사이의 균형이 달라집니다. 이 패스의 알고리즘은 기본적인 수준이어서, 패스를 끄고 {func}`jax.checkpoint`(`jax.remat`이라고도 합니다. {ref}`jax-301-remat` 참고)로 직접 재계산을 적용하면 더 나은 균형을 얻는 경우가 많습니다.

## 실험적인 할당자 기능

여기서 소개하는 기능은 실험적이므로 주의해서 사용해야 합니다.

**`XLA_PYTHON_CLIENT_ALLOCATOR=vmm`**

CUDA의 가상 메모리 관리(VMM) 할당자(`cudaDeviceAddressVmmAllocator`)를 사용합니다. 가상 메모리를 세밀하게 제어할 수 있는 CUDA 전용의 실험적 할당자입니다. 메모리를 미리 할당하지 않으며, 사용할 GPU 메모리의 비율은 `XLA_CLIENT_MEM_FRACTION`으로 제어합니다.

**`TF_GPU_ALLOCATOR=cuda_malloc_async`**

XLA의 자체 BFC 메모리 할당자를 [`cudaMallocAsync`](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY__POOLS.html)로 대체합니다. 큰 메모리를 고정된 크기로 미리 할당하지 않고, 점점 커지는 메모리 풀을 사용합니다. `XLA_CLIENT_MEM_FRACTION`을 설정할 필요가 없어진다는 점이 기대되는 이점입니다.

위험 요소는 다음과 같습니다:

- 메모리 단편화 양상이 다르므로, 한도에 가깝게 사용하고 있다면 단편화로 인해 OOM이 발생하는 정확한 상황도 달라집니다.
- 할당 시간을 시작할 때 한꺼번에 치르지 않고 메모리 풀이 커져야 할 때마다 치르게 됩니다. 따라서 초반에는 속도가 덜 안정적일 수 있습니다(벤치마크에서는 처음 몇 번의 반복을 무시하는 것이 더욱 중요해집니다).

`TF_CUDA_MALLOC_ASYNC_SUPPORTED_PREALLOC=N`으로 상당한 크기의 메모리를 미리 할당하면, 커지는 메모리 풀의 이점을 유지하면서 이러한 위험을 완화할 수 있습니다. `N`이 `-1`이면 기본값과 같은 양을 미리 할당하고, 그 외에는 미리 할당할 크기를 바이트 단위로 나타냅니다.
