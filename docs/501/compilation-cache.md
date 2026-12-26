(jax-501-compilation-cache)=
# 영구 컴파일 캐시

<!--* freshness: { reviewed: '2026-09-22' } *-->

JAX에는 컴파일된 프로그램을 위한 선택적 디스크 캐시가 있습니다. 이를 활성화하면 JAX가 컴파일된 프로그램의 사본을 디스크에 저장하므로, 같거나 비슷한 작업을 반복해서 실행할 때 재컴파일 시간을 절약할 수 있습니다.

참고: 컴파일 캐시가 로컬 파일 시스템에 있지 않다면 [etils](https://pypi.org/project/etils/)를 설치해야 합니다.

```sh
pip install etils
```

```{warning}
컴파일 캐시는 신뢰할 수 있는 것으로 간주됩니다. 신뢰하지 않는 사용자와 컴파일 캐시를 공유하지 마세요. 예를 들어 다른 사람이 쓸 수 있는 디렉터리에 컴파일 캐시를 두면, 그 사용자들이 여러분의 JAX 프로세스가 임의의 코드를 실행하게 만들 수 있습니다. 컴파일 캐시를 공유하는 것은 캐시 디렉터리에 쓸 수 있는 모든 사람에게 여러분의 머신에서 코드를 실행하도록 허용하는 것과 같습니다.
```

## 사용법

### 빠른 시작

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir")

@jax.jit
def f(x):
  return x + 1

x = jnp.zeros((2, 2))
f(x)
```

### 캐시 디렉터리 설정하기

컴파일 캐시는 캐시 위치(`jax_compilation_cache_dir`)를 설정하면 활성화됩니다. 이 설정은 첫 번째 컴파일 전에 해야 합니다. 다음 방법 중 하나로 위치를 설정하세요:

(1) 환경 변수 사용

스크립트를 실행하기 전에 셸에서 설정합니다:

```sh
export JAX_COMPILATION_CACHE_DIR="/tmp/jax_cache"
```

또는 Python 스크립트의 맨 위에서 설정합니다:

```python
import os
os.environ["JAX_COMPILATION_CACHE_DIR"] = "/tmp/jax_cache"
```

(2) `jax.config.update()` 사용

```python
jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
```

(3) {func}`~jax.experimental.compilation_cache.compilation_cache.set_cache_dir` 사용

```python
from jax.experimental.compilation_cache import compilation_cache as cc
cc.set_cache_dir("/tmp/jax_cache")
```

### 캐싱 임계값

* `jax_persistent_cache_min_compile_time_secs`: 컴파일 시간이 지정한 값보다 긴 계산만 영구 캐시에 기록됩니다. 기본값은 1.0초입니다.

* `jax_persistent_cache_min_entry_size_bytes`: 영구 컴파일 캐시에 저장할 항목의 최소 크기(바이트)입니다:

   *  `-1`: 크기 제한을 비활성화하고 재정의(override)를 막습니다.

   *  재정의를 허용하려면 기본값(`0`)으로 둡니다. 재정의는 보통 캐시에 사용하는 파일 시스템에 맞는 최적의 최소 크기가 적용되도록 해 줍니다.

   *  `> 0`: 원하는 실제 최소 크기입니다. 재정의되지 않습니다.

함수가 캐시되려면 두 기준을 모두 충족해야 한다는 점에 유의하세요.

### 추가 캐싱

XLA는 추가적인 캐싱 메커니즘을 지원합니다. 이를 JAX의 영구 컴파일 캐시와 함께 활성화하면 재컴파일 시간을 더 줄일 수 있습니다.

* `jax_persistent_cache_enable_xla_caches`: 사용할 수 있는 값은 다음과 같습니다:

   * `all`: 모든 XLA 캐싱 기능을 활성화합니다

   * `none`: 추가 XLA 캐싱 기능을 활성화하지 않습니다

   * `xla_gpu_kernel_cache_file`: 커널 캐시만 활성화합니다

   * `xla_gpu_per_fusion_autotune_cache_dir`: (기본값) 자동 튜닝 캐시만 활성화합니다


### Google Cloud

Google Cloud에서 실행할 때는 컴파일 캐시를 Google Cloud Storage(GCS) 버킷에 둘 수 있습니다. 다음 구성을 권장합니다:

*  워크로드를 실행할 리전과 같은 리전에 버킷을 만듭니다.

*  워크로드의 VM과 같은 프로젝트에 버킷을 만듭니다. VM이 버킷에 쓸 수 있도록 권한을 설정했는지 확인하세요.

*  작은 워크로드에는 복제가 필요 없습니다. 큰 워크로드에는 복제가 도움이 될 수 있습니다.

*  버킷의 기본 스토리지 클래스로 "Standard"를 사용합니다.

*  소프트 삭제 정책을 가장 짧은 기간인 7일로 설정합니다.

*  객체 수명 주기를 예상되는 워크로드 실행 기간으로 설정합니다. 예를 들어 워크로드를 10일 동안 실행할 예정이라면 객체 수명 주기를 10일로 설정합니다. 이렇게 하면 전체 실행 기간에 발생하는 재시작에 대응할 수 있습니다. 수명 주기 조건에는 `age`를, 작업에는 `Delete`를 사용합니다. 자세한 내용은 [객체 수명 주기 관리](https://cloud.google.com/storage/docs/lifecycle)를 참고하세요. 제거(eviction) 메커니즘이 구현되어 있지 않으므로, 객체 수명 주기를 설정하지 않으면 캐시가 계속 커집니다.

*  모든 암호화 정책이 지원됩니다.

[Google Cloud Storage Fuse](https://cloud.google.com/storage/docs/cloud-storage-fuse)를 사용해 GCS 버킷을 로컬 디렉터리로 마운트하는 방법을 **권장합니다**. JAX를 멀티 노드 구성에서 실행하면 여러 노드가 동시에 캐시에 쓰려고 하여 GCS 속도 제한 오류가 발생할 수 있기 때문입니다. GCSFuse는 한 번에 한 프로세스만 파일에 쓸 수 있도록 보장하여 이런 오류를 방지합니다.

GCSFuse를 설정하려면 [GCE](https://cloud.google.com/storage/docs/cloud-storage-fuse/mount-bucket) 또는 [GKE](https://cloud.google.com/kubernetes-engine/docs/how-to/cloud-storage-fuse-csi-driver-setup)용 안내를 따르세요. 성능을 높이려면 파일 캐싱을 활성화하세요([GCE](https://cloud.google.com/storage/docs/cloud-storage-fuse/file-caching) 및 [GKE](https://cloud.google.com/kubernetes-engine/docs/how-to/cloud-storage-fuse-csi-driver-perf#enable-and-use-file-caching)).

GCSFuse를 설정했으면 JAX 캐시 디렉터리를 GCSFuse 마운트 지점으로 지정합니다:

```python
# GCS 버킷이 /gcs/my-bucket에 마운트되어 있다고 가정한 예제
jax.config.update("jax_compilation_cache_dir", "/gcs/my-bucket/jax-cache")
```

**GCS 직접 접근:**

GCSFuse를 사용하지 않기로 했다면 캐시가 GCS 버킷을 직접 가리키게 할 수 있습니다.

GCS 버킷이 `gs://jax-cache`라고 가정하면 캐시 위치를 다음과 같이 설정합니다:

```python
jax.config.update("jax_compilation_cache_dir", "gs://jax-cache")
```

## 동작 방식

캐시 키는 다음 항목의 해시이며, 이 항목들이 함께 컴파일된 프로그램을 식별합니다:

*  함수가 수행하는 계산. 해시 대상 JAX 함수의 최적화되지 않은 HLO로 표현됩니다

*  jaxlib 버전과 백엔드(플랫폼) 버전

*  관련 XLA 컴파일 플래그와 컴파일 옵션

*  장치 구성. 장치 수와 토폴로지로 표현됩니다. 현재 GPU의 경우 토폴로지에는 GPU 이름을 나타내는 문자열만 들어 있습니다

*  컴파일된 실행 파일을 압축하는 데 사용한 압축 알고리즘

*  `jax._src.cache_key.custom_hook()`이 생성하는 문자열. 기본적으로 빈 문자열을 반환합니다. 이 훅은 비공개이고 지원되는 확장 지점이 아니며, 예고 없이 바뀔 수 있습니다.

## 여러 노드에서의 캐싱

프로그램을 처음 실행할 때(영구 캐시가 콜드 상태이거나 비어 있을 때)는 모든 프로세스가 컴파일을 수행하지만, 전역 통신 그룹에서 랭크가 0인 프로세스만 영구 캐시에 씁니다. 이후 실행에서는 모든 프로세스가 영구 캐시에서 읽으려고 시도하므로, 영구 캐시를 공유 파일 시스템(예: NFS)이나 원격 스토리지(예: GCS)에 두는 것이 중요합니다. 영구 캐시가 랭크 0에만 로컬로 있다면, 이후 실행에서 랭크 0을 제외한 모든 프로세스는 캐시 미스가 발생하여 다시 컴파일합니다.

### 단일 노드에서 멀티 노드 프로그램 미리 컴파일하기

JAX는 여러 노드용으로 컴파일된 프로그램으로 컴파일 캐시를 채우는 작업을 단일 노드에서 수행할 수 있습니다. 단일 노드에서 캐시를 준비하면 클러스터에서 발생하는 값비싼 컴파일 시간을 줄이는 데 도움이 됩니다. 단일 노드에서 멀티 노드 프로그램을 컴파일하고 실행하려면 `jax_mock_gpu_topology` 설정 옵션을 사용해 가짜 원격 장치를 만들면 됩니다.

예를 들어 아래 코드 조각은 노드가 4개이고, 각 노드에서 프로세스 8개를 실행하며, 각 프로세스에 GPU 1개가 연결된 클러스터를 모의하도록 JAX에 지시합니다.

```python
jax.config.update("jax_mock_gpu_topology", "4x8x1")
```

이 설정으로 캐시를 채우고 나면 노드 4개, 노드당 프로세스 8개, 프로세스당 GPU 1개의 구성에서 재컴파일 없이 프로그램을 실행할 수 있습니다.

중요한 참고 사항은 다음과 같습니다:

* 모의 프로그램을 실행하는 프로세스에는 캐시를 사용할 노드와 같은 수의 GPU가 있어야 하고 GPU 모델도 같아야 합니다. 예를 들어 모의 토폴로지 `8x4x2`는 GPU가 2개인 프로세스에서 실행해야 합니다.

* 모의 토폴로지로 프로그램을 실행할 때 다른 노드와의 통신 결과는 정의되지 않습니다. 따라서 모의 환경에서 실행한 JAX 프로그램의 출력은 잘못되었을 가능성이 큽니다.


## 캐시 활동 로깅

디버깅할 때는 영구 컴파일 캐시가 정확히 무엇을 하고 있는지 살펴보면 도움이 됩니다. 시작하는 방법을 몇 가지 제안합니다.

관련 소스 파일의 로깅을 활성화하려면 스크립트 맨 위에 다음 코드를 넣으세요.

```python
import os
os.environ["JAX_DEBUG_LOG_MODULES"] = "jax._src.compiler,jax._src.lru_cache"
```

또는 다음과 같이 JAX의 전역 로깅 수준을 바꿀 수도 있습니다.

```python
import os
os.environ["JAX_LOGGING_LEVEL"] = "DEBUG"
# 또는 다음과 같이 로컬로 설정합니다
jax.config.update("jax_logging_level", "DEBUG")
```

### 캐시 미스 살펴보기

캐시 미스가 왜 발생하는지 이해할 수 있도록, JAX에는 캐시 미스를 로그로 남기고 트레이싱 캐시의 미스에 대해서는 이유까지 설명하는 설정 플래그가 있습니다. 영구 캐시가 활성화되어 있으면 영구 컴파일 캐시의 미스도 하나하나 로그로 남기고, 컴파일된 프로그램이 캐시에 기록되지 않은 이유(예: 최소 컴파일 시간보다 빨리 컴파일됨)도 함께 알려 줍니다. 다음과 같이 활성화합니다:

```python
jax.config.update("jax_explain_cache_misses", True)
```

## 함정

* 현재 영구 캐시는 자체 `custom_partitioning`을 구현하는 프리미티브를 사용하는 함수에서는 동작하지 않습니다.
  - 함수의 HLO에 `custom_partitioning` 콜백을 가리키는 포인터가 들어 있어서, 같은 계산인데도 실행할 때마다 캐시 키가 달라집니다.
  - 이 상황에서도 캐싱은 계속 진행되지만, 매번 다른 키가 생성되므로 캐시가 효과를 내지 못합니다.

### `custom_partitioning` 문제 우회하기

앞에서 언급했듯이 컴파일 캐시는 `custom_partitioning`을 구현하는 프리미티브로 구성된 함수에서는 동작하지 않습니다. 하지만 `shard_map`을 사용하면 이런 프리미티브의 `custom_partitioning`을 우회하여 컴파일 캐시가 예상대로 동작하게 만들 수 있습니다.

`custom_partitioning`을 구현하는 프리미티브 `LayerNorm`을 사용해 레이어 정규화를 수행한 다음 행렬 곱셈을 하는 함수 `F`가 있다고 해 봅시다:

```python
import jax

def F(x1, x2, gamma, beta):
   ln_out = LayerNorm(x1, gamma, beta)
   return ln_out @ x2
```
이 함수를 `shard_map` 없이 컴파일하면, 같은 코드를 실행할 때마다 `layernorm_matmul_without_shard_map`의 캐시 키가 달라집니다:

```python
layernorm_matmul_without_shard_map = jax.jit(F, in_shardings=(...), out_shardings=(...))(x1, x2, gamma, beta)
```

하지만 레이어 정규화 프리미티브를 `shard_map`으로 감싸고 같은 계산을 수행하는 함수 `G`를 정의하면, `LayerNorm`이 `custom_partitioning`을 구현하더라도 `layernorm_matmul_with_shard_map`의 캐시 키는 매번 같습니다:

```python
import jax

def G(x1, x2, gamma, beta, mesh, ispecs, ospecs):
   ln_out = jax.shard_map(LayerNorm, mesh=mesh, in_specs=ispecs, out_specs=ospecs, check_vma=False)(x1, gamma, beta)
   return ln_out @ x2

ispecs = jax.sharding.PartitionSpec(...)
ospecs = jax.sharding.PartitionSpec(...)
mesh = jax.sharding.Mesh(...)
layernorm_matmul_with_shard_map = jax.jit(G, static_argnames=['mesh', 'ispecs', 'ospecs'])(x1, x2, gamma, beta, mesh, ispecs, ospecs)
```

이 우회 방법을 쓰려면 `custom_partitioning`을 구현하는 프리미티브 자체를 `shard_map`으로 감싸야 한다는 점에 유의하세요. 바깥쪽 함수 `F`를 `shard_map`으로 감싸는 것으로는 충분하지 않습니다.
