(jax-501-multiprocess)=
# 멀티 컨트롤러 JAX(멀티 프로세스/멀티 호스트 JAX) 소개

<!--* freshness: { reviewed: '2026-09-22' } *-->

이 튜토리얼에서는 GPU 클러스터, Cloud TPU 포드(pod), 또는 CPU만 있는 여러 머신에서 실행할 때처럼 호스트 머신 한 대에 담을 수 있는 것보다 많은 장치로 JAX 계산을 확장하는 방법을 배웁니다.

핵심 내용은 다음과 같습니다:

- **여러 Python 프로세스를 실행합니다**. 이 프로세스를 "컨트롤러(controller)"라고 부르기도 합니다. 호스트 머신마다 하나 (이상)의 프로세스를 실행할 수 있습니다.
- **{func}`jax.distributed.initialize`로 클러스터를 초기화합니다**.
- **{class}`jax.Array` 하나가 모든 프로세스에 걸쳐 있을 수 있습니다**. 각 프로세스가 이 배열에 같은 JAX 함수를 적용하면, 하나의 큰 장치를 대상으로 프로그래밍하는 것과 같습니다.
- 데이터를 분산하고 계산을 병렬화하는 방식은 단일 컨트롤러 JAX와 **같은 [통합 샤딩 메커니즘][distributed_arrays]으로 제어합니다**. XLA는 호스트 사이에 TPU ICI나 NVLink 같은 고속 네트워크 링크가 있으면 자동으로 활용하고, 없으면 사용 가능한 호스트 네트워크(예: 이더넷, InfiniBand)를 사용합니다.
- **모든 프로세스가 (보통) 같은 Python 스크립트를 실행합니다**. 이 Python 코드는 단일 프로세스용 코드와 거의 똑같이 작성합니다. 인스턴스를 여러 개 실행하기만 하면 나머지는 JAX가 처리합니다. 다시 말해 배열 생성을 제외하면, 모든 장치가 연결된 거대한 머신 한 대가 있는 것처럼 JAX 코드를 작성할 수 있습니다.

이 튜토리얼은 단일 컨트롤러 JAX를 다루는 [분산 배열과 자동 병렬화][distributed_arrays]를 읽었다고 가정합니다.

```{figure} ../_static/multi_process/mcjax_overview.png
:alt: 멀티 호스트 TPU 포드 그림. 포드의 각 호스트는 PCI를 통해 TPU 칩 네 개가 있는 보드에 연결되어 있습니다. TPU 칩끼리는 고속 칩 간 인터커넥트로 연결되어 있습니다.

멀티 호스트 TPU 포드 그림. 포드의 각 호스트(녹색)는 PCI를 통해 TPU 칩 네 개(파란색)가 있는 보드에 연결되어 있습니다. TPU 칩끼리는 고속 칩 간 인터커넥트(ICI)로 연결되어 있습니다. JAX Python 코드는 예를 들어 ssh를 통해 각 호스트에서 실행됩니다. 각 호스트의 JAX 프로세스는 서로를 인식하므로, 포드 전체의 칩에 걸쳐 계산을 조율할 수 있습니다. GPU, CPU를 비롯해 JAX가 지원하는 다른 플랫폼에서도 원리는 같습니다.
```

## 간단한 예제

용어를 정의하고 세부 사항을 살펴보기 전에, 간단한 예제를 먼저 보겠습니다. 값이 담긴 {class}`jax.Array`를 여러 프로세스에 걸쳐 만들고 여기에 {mod}`jax.numpy` 함수를 적용하는 예제입니다.

```python
# 이 파일의 이름을 toy.py로 하고 모든 프로세스에서 동시에 실행합니다

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

# 이 예제에서는 멀티 프로세스 매개변수를 sys.argv에서 가져옵니다
import sys
proc_id = int(sys.argv[1])
num_procs = int(sys.argv[2])

# 분산 시스템을 초기화합니다
jax.distributed.initialize('localhost:10000', num_procs, proc_id)

# 이 예제는 장치가 총 8개라고 가정합니다
assert jax.device_count() == 8

# 모든 프로세스의 장치를 가리키는 2차원 메시를 만듭니다
mesh = jax.make_mesh((4, 2), ('i', 'j'))

# 간단한 예제 데이터를 만듭니다
global_data = np.arange(32).reshape((4, 8))

# 예제 데이터로 여러 프로세스와 장치에 걸친 배열을 만듭니다
sharding = NamedSharding(mesh, P('i', 'j'))
global_array = jax.device_put(global_data, sharding)
assert global_array.shape == global_data.shape

# 각 프로세스는 전역 배열의 서로 다른 샤드를 가집니다
for shard in global_array.addressable_shards:
  print(f"device {shard.device} has local data {shard.data}")

# 간단한 계산을 적용합니다. 자동으로 분할됩니다
global_result = jnp.sum(jnp.sin(global_array))
print(f'process={proc_id} got result: {global_result}')
```

여기서 `mesh`는 모든 프로세스의 장치를 포함합니다. 이 메시를 사용해 `global_array`를 만듭니다. 논리적으로는 하나의 공유 배열이지만, 모든 프로세스의 장치에 분산되어 저장됩니다.

모든 프로세스는 `global_array`에 같은 연산을 같은 순서로 적용해야 합니다. XLA는 이러한 계산을 자동으로 분할합니다. 예를 들어 전체 배열에 대한 `jnp.sum`을 계산하기 위해 통신 집합 연산(collective)을 삽입합니다. 최종 결과는 값이 모든 프로세스에 복제되어 있으므로 출력할 수 있습니다.

이 코드는 CPU로 로컬에서 실행할 수 있습니다. 예를 들어 프로세스 4개와 프로세스당 CPU 장치 2개를 사용하면 다음과 같습니다:

```bash
export JAX_NUM_CPU_DEVICES=2
num_processes=4

range=$(seq 0 $(($num_processes - 1)))

for i in $range; do
  python toy.py $i $num_processes > /tmp/toy_$i.out &
done

wait

for i in $range; do
  echo "=================== process $i output ==================="
  cat /tmp/toy_$i.out
  echo
done
```

출력:

```text
=================== process 0 output ===================
device cpu:0 has local data [[0 1 2 3]]
device cpu:1 has local data [[4 5 6 7]]
process=0 got result: -0.12398731708526611

=================== process 1 output ===================
device cpu:2048 has local data [[ 8  9 10 11]]
device cpu:2049 has local data [[12 13 14 15]]
process=1 got result: -0.12398731708526611

=================== process 2 output ===================
device cpu:4096 has local data [[16 17 18 19]]
device cpu:4097 has local data [[20 21 22 23]]
process=2 got result: -0.12398731708526611

=================== process 3 output ===================
device cpu:6144 has local data [[24 25 26 27]]
device cpu:6145 has local data [[28 29 30 31]]
process=3 got result: -0.12398731708526611
```

단일 컨트롤러 JAX 코드와 그다지 달라 보이지 않을 텐데, 사실 같은 프로그램의 단일 컨트롤러 버전도 정확히 이렇게 작성합니다! (단일 컨트롤러에서는 엄밀히 말해 {func}`jax.distributed.initialize`를 호출할 필요가 없지만, 호출해도 문제는 없습니다.) 같은 코드를 단일 프로세스에서 실행해 봅시다:

```text
JAX_NUM_CPU_DEVICES=8 python toy.py 0 1
```

출력:

```text
device cpu:0 has local data [[0 1 2 3]]
device cpu:1 has local data [[4 5 6 7]]
device cpu:2 has local data [[ 8  9 10 11]]
device cpu:3 has local data [[12 13 14 15]]
device cpu:4 has local data [[16 17 18 19]]
device cpu:5 has local data [[20 21 22 23]]
device cpu:6 has local data [[24 25 26 27]]
device cpu:7 has local data [[28 29 30 31]]
process=0 got result: -0.12398731708526611
```

데이터가 프로세스 네 개의 장치 여덟 개가 아니라 프로세스 하나의 장치 여덟 개에 샤딩되었을 뿐, 같은 데이터에 같은 연산을 실행하고 있습니다.

## 용어

몇 가지 용어를 정리하겠습니다.

JAX 계산을 실행하는 각 Python 프로세스를 **컨트롤러**라고 부르기도 합니다. 두 용어는 사실상 동의어입니다.

각 프로세스에는 **로컬 장치**가 있습니다. 프로세스는 다른 프로세스를 개입시키지 않고 로컬 장치의 메모리와 데이터를 주고받고 그 장치에서 계산을 실행할 수 있습니다. 로컬 장치는 보통 PCI 등을 통해 해당 프로세스의 호스트에 물리적으로 연결되어 있습니다. 한 장치는 한 프로세스에만 로컬일 수 있습니다. 즉, 각 프로세스의 로컬 장치 집합은 서로 겹치지 않습니다. 프로세스의 로컬 장치는 {func}`jax.local_devices()`를 평가하여 조회할 수 있습니다. 로컬과 같은 의미로 **주소 지정 가능(addressable)** 이라는 용어를 쓰기도 합니다.

```{figure} ../_static/multi_process/controller_and_local_devices.png
:alt: 프로세스/컨트롤러와 로컬 장치가 더 큰 멀티 호스트 클러스터에서 어떤 위치에 있는지 보여 주는 그림. "전역 장치"는 클러스터의 모든 장치입니다.

프로세스/컨트롤러와 로컬 장치가 더 큰 멀티 호스트 클러스터에서 어떤 위치에 있는지 보여 주는 그림. "전역 장치"는 클러스터의 모든 장치입니다.
```

모든 프로세스의 장치를 통틀어 **전역 장치**라고 합니다. 전역 장치 목록은 {func}`jax.devices()`로 조회합니다. 이 목록은 모든 프로세스에서 {func}`jax.distributed.initialize`를 실행하면 채워지며, 이 함수는 프로세스들을 연결하는 간단한 분산 시스템을 설정합니다.

일반적으로 여러 프로세스에 걸친 개념과 프로세스 안에 국한된 개념을 설명할 때 **전역(global)과** **로컬(local)이라는** 용어를 자주 사용합니다. 예를 들어 "로컬 배열"은 단일 프로세스에서만 보이는 NumPy 배열일 수 있고, JAX의 "전역 배열"은 개념적으로 모든 프로세스에서 보입니다.

## 여러 JAX 프로세스 설정하기

실제로 여러 JAX 프로세스를 설정하는 과정은 호스트 머신 한 대에서 실행한 앞의 간단한 예제와는 조금 다릅니다. 보통은 각 프로세스를 별도의 호스트에서 실행하거나, 여러 호스트에서 각각 여러 프로세스를 실행합니다. `ssh`로 직접 실행할 수도 있고, Slurm이나 Kubernetes 같은 클러스터 관리자를 사용할 수도 있습니다. 어떤 경우든 **각 호스트에서 JAX 프로그램을 직접 실행해야 합니다.** JAX는 프로그램을 한 번 실행했을 때 여러 프로세스를 자동으로 시작해 주지 않습니다.

어떤 방식으로 실행하든 Python 프로세스는 {func}`jax.distributed.initialize`를 실행해야 합니다. Slurm, Kubernetes, 또는 Cloud TPU 배포 환경에서는 인자가 자동으로 채워지므로 {func}`jax.distributed.initialize`를 인자 없이 실행할 수 있습니다. 시스템을 초기화하면 {func}`jax.devices()`를 실행하여 모든 프로세스의 모든 장치를 확인할 수 있습니다.

{func}`jax.distributed.initialize`가 시작하는 코디네이션 서비스(coordination service)에 대한 연결은 기본적으로 암호화되지도 인증되지도 않습니다. mTLS로 연결을 보호하려면 {doc}`security`를 참고하세요.

```{warning}
{func}`jax.distributed.initialize`는 {func}`jax.devices()`나 {func}`jax.local_devices()`를 실행하거나 (예: {mod}`jax.numpy`로) 장치에서 계산을 실행하기 전에 호출해야 합니다. 그렇지 않으면 JAX 프로세스가 로컬이 아닌 장치를 인식하지 못합니다. ({func}`jax.config`를 비롯해 장치에 접근하지 않는 기능은 사용해도 됩니다.) 장치에 접근한 뒤에 실수로 호출하면 {func}`jax.distributed.initialize`가 오류를 발생시킵니다.
```

### GPU 예제

[GPU 머신][gpu_machines] 클러스터에서 멀티 컨트롤러 JAX를 실행할 수 있습니다. 예를 들어 Google Cloud에서 GPU가 두 개씩 있는 VM 네 대를 만든 다음, 모든 VM에서 다음 JAX 프로그램을 실행할 수 있습니다. 이 예제에서는 {func}`jax.distributed.initialize`에 인자를 명시적으로 전달합니다. 코디네이터 주소, 프로세스 ID, 프로세스 수는 명령줄에서 읽습니다.

```python
# gpu_example.py 파일...

import jax
import sys

# 명령줄에서 coordinator_address, process_id, num_processes를 가져옵니다.
coord_addr = sys.argv[1]
proc_id = int(sys.argv[2])
num_procs = int(sys.argv[3])

# GPU 머신을 초기화합니다.
jax.distributed.initialize(coordinator_address=coord_addr,
                           num_processes=num_procs,
                           process_id=proc_id)
print("process id =", jax.process_index())
print("global devices =", jax.devices())
print("local devices =", jax.local_devices())
```

예를 들어 첫 번째 VM의 주소가 `192.168.0.1`이라면, 첫 번째 VM에서는 `python3 gpu_example.py 192.168.0.1:8000 0 4`를, 두 번째 VM에서는 `python3 gpu_example.py 192.168.0.1:8000 1 4`를 실행하는 식입니다. 네 VM 모두에서 JAX 프로그램을 실행하면 첫 번째 프로세스는 다음을 출력합니다.

```text
process id = 0
global devices = [CudaDevice(id=0), CudaDevice(id=1), CudaDevice(id=2), CudaDevice(id=3), CudaDevice(id=4), CudaDevice(id=5), CudaDevice(id=6), CudaDevice(id=7)]
local devices = [CudaDevice(id=0), CudaDevice(id=1)]
```

이 프로세스는 GPU 여덟 개 모두를 전역 장치로 인식하고, 자신의 로컬 장치 두 개도 인식합니다. 마찬가지로 두 번째 프로세스는 다음을 출력합니다.

```text
process id = 1
global devices = [CudaDevice(id=0), CudaDevice(id=1), CudaDevice(id=2), CudaDevice(id=3), CudaDevice(id=4), CudaDevice(id=5), CudaDevice(id=6), CudaDevice(id=7)]
local devices = [CudaDevice(id=2), CudaDevice(id=3)]
```

이 VM에서도 전역 장치는 같지만 로컬 장치는 다릅니다.

### TPU 예제

또 다른 예로 [Cloud TPU][cloud_tpu]에서 실행할 수 있습니다. (호스트 머신이 4대인) `v5litepod-16`을 만든 뒤에, 프로세스들을 연결하고 모든 장치를 나열할 수 있는지 테스트해 보고 싶을 수 있습니다:

```text
$ TPU_NAME=jax-demo
$ EXTERNAL_IPS=$(gcloud compute tpus tpu-vm describe $TPU_NAME --zone 'us-central1-a' \
                 | grep externalIp | cut -d: -f2)
$ cat << EOF > demo.py
import jax
jax.distributed.initialize()
if jax.process_index() == 0:
  print(jax.devices())
EOF
$ echo $EXTERNAL_IPS | xargs -n 1 -P 0 bash -c '
scp demo.py $0:
ssh $0 "pip -q install -U jax[tpu]"
ssh $0 "python demo.py" '
```

여기서는 `xargs`를 사용해 여러 `ssh` 명령을 병렬로 실행하며, 각 명령은 TPU 호스트 머신 한 대에서 같은 Python 프로그램을 실행합니다. Python 코드에서는 {func}`jax.process_index()`를 사용해 한 프로세스에서만 출력합니다. 출력 결과는 다음과 같습니다:

```text
[TpuDevice(id=0, process_index=0, coords=(0,0,0), core_on_chip=0), TpuDevice(id=1, process_index=0, coords=(1,0,0), core_on_chip=0), TpuDevice(id=4, process_index=0, coords=(0,1,0), core_on_chip=0), TpuDevice(id=5, process_index=0, coords=(1,1,0), core_on_chip=0), TpuDevice(id=2, process_index=1, coords=(2,0,0), core_on_chip=0), TpuDevice(id=3, process_index=1, coords=(3,0,0), core_on_chip=0), TpuDevice(id=6, process_index=1, coords=(2,1,0), core_on_chip=0), TpuDevice(id=7, process_index=1, coords=(3,1,0), core_on_chip=0), TpuDevice(id=8, process_index=2, coords=(0,2,0), core_on_chip=0), TpuDevice(id=9, process_index=2, coords=(1,2,0), core_on_chip=0), TpuDevice(id=12, process_index=2, coords=(0,3,0), core_on_chip=0), TpuDevice(id=13, process_index=2, coords=(1,3,0), core_on_chip=0), TpuDevice(id=10, process_index=3, coords=(2,2,0), core_on_chip=0), TpuDevice(id=11, process_index=3, coords=(3,2,0), core_on_chip=0), TpuDevice(id=14, process_index=3, coords=(2,3,0), core_on_chip=0), TpuDevice(id=15, process_index=3, coords=(3,3,0), core_on_chip=0)]
```

우와, 저 많은 TPU 코어 좀 보세요!

### Kubernetes 예제

Kubernetes 클러스터에서 멀티 컨트롤러 JAX를 실행하는 방법은 위의 GPU 및 TPU 예제와 취지가 거의 같습니다. 모든 파드가 같은 Python 프로그램을 실행하고, JAX가 피어를 찾아내며, 클러스터가 하나의 거대한 머신처럼 동작합니다.

1. **컨테이너 이미지**: JAX가 포함된 이미지에서 시작합니다. 예를 들어 Google Artifact Registry의 공개 JAX AI 이미지([TPU][google-artifact-tpu] / [GPU][google-artifact-gpu])나 NVIDIA의 이미지([NGC][nvidia-ngc] / [JAX-Toolbox][nvidia-jax-toolbox])를 사용합니다.

2. **워크로드 유형**: [JobSet][k8s-jobset]이나 [인덱스된 잡(indexed Job)][k8s-indexed-job]을 사용합니다. 각 레플리카는 JAX 프로세스 하나에 해당합니다.

3. **서비스 어카운트**: 프로세스들이 피어를 찾으려면 JAX에 작업에 속한 파드를 나열할 권한이 필요합니다. 최소한의 RBAC 설정은 [examples/k8s/svc-acct.yaml][rbac-svc-acct]에 있습니다.

다음은 레플리카 두 개를 실행하는 [최소한의 JobSet][minimal-jobset]입니다. 자리 표시자(이미지, GPU 수, 비공개 레지스트리 시크릿)를 여러분의 환경에 맞는 값으로 바꾸세요.

```yaml
apiVersion: jobset.x-k8s.io/v1alpha2
kind: JobSet
metadata:
  name: jaxjob
spec:
  replicatedJobs:
  - name: workers
    template:
      spec:
        parallelism: 2
        completions: 2
        backoffLimit: 0
        template:
          spec:
            serviceAccountName: jax-job-sa  # kubectl apply -f svc-acct.yaml
            restartPolicy: Never
            imagePullSecrets:
              # https://k8s.io/docs/tasks/configure-pod-container/pull-image-private-registry/
            - name: null
            containers:
            - name: main
              image: null  # 예: ghcr.io/nvidia/jax:jax
              imagePullPolicy: Always
              resources:
                limits:
                  cpu: 1
                  # https://k8s.io/docs/tasks/manage-gpus/scheduling-gpus/
                  nvidia.com/gpu: null
              command:
                - python
              args:
                - -c
                - |
                  import jax
                  jax.distributed.initialize()
                  print(jax.devices())
                  print(jax.local_devices())
                  assert jax.process_count() > 1
                  assert len(jax.devices()) > len(jax.local_devices())
```

매니페스트를 적용하고 파드가 완료되는 것을 지켜봅니다:

```bash
$ kubectl apply -f example.yaml
$ kubectl get pods -l jobset.sigs.k8s.io/jobset-name=jaxjob
NAME                       READY   STATUS      RESTARTS   AGE
jaxjob-workers-0-0-xpx8l   0/1     Completed   0          8m32s
jaxjob-workers-0-1-ddkq8   0/1     Completed   0          8m32s
```

작업이 끝나면 로그를 살펴보고 모든 프로세스가 가속기를 전부 인식했는지 확인합니다:

```bash
$ kubectl logs -l jobset.sigs.k8s.io/jobset-name=jaxjob
[CudaDevice(id=0), CudaDevice(id=1)]
[CudaDevice(id=0)]
[CudaDevice(id=0), CudaDevice(id=1)]
[CudaDevice(id=1)]
```

모든 파드에서 전역 장치는 같고 로컬 장치는 서로 달라야 합니다. 이제 인라인 스크립트를 실제 JAX 프로그램으로 바꾸면 됩니다.

프로세스 설정이 끝나면 전역 {class}`jax.Array`를 만들고 계산을 실행할 수 있습니다. 이 튜토리얼의 나머지 Python 코드 예제는 {func}`jax.distributed.initialize`를 실행한 뒤 모든 프로세스에서 동시에 실행한다고 가정합니다.

## 메시는 여러 프로세스와 호스트에 걸쳐 있을 수 있습니다

JAX에서 여러 프로세스를 프로그래밍하는 일은 장치가 더 많다는 점만 빼면 보통 단일 프로세스를 프로그래밍하는 일과 똑같습니다. 주된 예외는 외부 데이터 소스에서 불러올 때처럼 데이터가 JAX 안팎으로 오가는 부분입니다. 여기서는 먼저 단일 프로세스의 경우와 대체로 똑같은 멀티 프로세스 계산의 기초를 살펴봅니다. 데이터 로딩의 기초, 즉 JAX가 아닌 소스에서 JAX 배열을 만드는 방법은 이 문서의 뒷부분에서 다룹니다.

{class}`jax.sharding.Mesh`는 {class}`jax.Device` 배열과 이름 시퀀스를 짝지은 것이며, 배열의 축마다 이름이 하나씩 있다는 점을 떠올려 보세요. 다음은 {func}`jax.devices()`로 모든 프로세스의 장치를 가져와 `Mesh`를 직접 만드는 예제입니다:

```python
from jax.sharding import Mesh
mesh = Mesh(jax.devices(), ('a',))

# 다음과 비슷합니다
mesh = jax.make_mesh((jax.device_count(),), ('a',))  # 실제로는 이 방법을 사용하세요
```

실제로는 {func}`jax.make_mesh` 헬퍼를 사용해야 합니다. 더 간단할 뿐만 아니라 성능이 더 좋은 장치 순서를 자동으로 선택할 수 있기 때문입니다. 여기서는 무슨 일이 일어나는지 보여 주기 위해 `Mesh` 생성자를 직접 썼습니다. 기본적으로 `make_mesh`는 {func}`jax.devices()`와 마찬가지로 모든 프로세스의 모든 장치를 사용합니다.

### 메시의 통신 대역폭은 균일하지 않을 수 있습니다

더 큰 GPU 및 TPU 시스템으로 확장하면 메시 안의 장치 간 통신 대역폭이 더 이상 균일하지 않습니다. 따라서 통신이 가장 많은 연산에 가장 빠르고 대역폭이 가장 높은 인터커넥트가 쓰이도록 메시를 적절히 구성하는 것이 중요합니다.

JAX API는 TPU에서 유래한 명명법을 사용합니다. 가까운 칩 사이의 빠른 인터커넥트는 ICI(inter-chip interconnect), ICI로 연결된 칩의 모음은 슬라이스(slice), 슬라이스 간 통신에 쓰이는 더 느린 인터커넥트는 DCN(data-center network)이라고 합니다. 이 개념은 모두 GPU에도 똑같이 적용되지만, GPU에서 흔히 쓰는 용어는 조금 다릅니다:

| JAX/TPU | NVIDIA GPU                                 |
| ------- | ------------------------------------------ |
| ICI     | NVLink                                     |
| DCN     | InfiniBand(IB), 이더넷, EFA, TCPXO 등 |
| 슬라이스 | NVLink 도메인(예: GB200-NVL72 랙 스케일 시스템에서는 GPU가 4개씩 있는 호스트 18대, HGX B200 NVL8 시스템에서는 GPU가 8개인 호스트 1대 등) |

JAX는 {func}`jax.distributed.initialize`를 실행하는 동안 어떤 장치가 어느 슬라이스에 속하는지 자동으로 감지하고, 그에 따라 장치에 `slice_index` 값을 할당합니다.

단일 슬라이스(NVLink 도메인) 안의 장치만 사용한다면 {func}`jax.make_mesh`로 충분합니다.

여러 슬라이스에 걸친 더 큰 장치 메시를 사용한다면 {func}`jax.experimental.mesh_utils.create_hybrid_device_mesh`를 사용하세요. 예를 들면 다음과 같습니다:

```python
Mesh(create_hybrid_device_mesh((1, devices_per_slice), (num_slices, 1)), axis_names=("dcn", "ici"))
```

이렇게 하면 `dcn` 축은 DCN 인터커넥트에, `ici` 축은 ICI 인터커넥트에 매핑하는 메시가 만들어집니다. ({func}`jax.make_mesh`는 여러 슬라이스로 이루어진 토폴로지에서 오류를 발생시킵니다.)

```{warning}
NVIDIA DGX H100(GCP의 A3 인스턴스, AWS의 P5 등) 같은 널리 쓰이는 GPU 시스템에서는 각 노드가 하나의 NVLink 도메인이므로, 노드가 두 개뿐인 작업도 여러 슬라이스에 걸친 장치 메시가 됩니다.
```

`jax.devices()`를 원하는 형태로 바꾸기만 해서는 좋은 성능이 안정적으로 나오지 않습니다. 위에서 설명한 헬퍼 함수를 사용하세요.

## 배열과 계산을 여러 호스트에 분산할 수 있습니다

멀티 프로세스 메시가 있으면 이를 {class}`jax.sharding.Sharding`에 사용하여 배열을 메시에 샤딩할 수 있습니다. 여러 프로세스에 걸친 배열을 효율적으로 만드는 방법은 몇 가지가 있으며 마지막 섹션에서 자세히 설명합니다. 지금은 단순하게 `jax.device_put`만 사용하겠습니다:

```python
arr = jax.device_put(jnp.ones((32, 32)), NamedSharding(mesh, P('a')))
if jax.process_index() == 0:
  jax.debug.visualize_array_sharding(arr)
```

프로세스 0에서는 다음과 같이 출력됩니다:

```
┌───────────────────────┐
│         TPU 0         │
├───────────────────────┤
│         TPU 1         │
├───────────────────────┤
│         TPU 4         │
├───────────────────────┤
│         TPU 5         │
├───────────────────────┤
│         TPU 2         │
├───────────────────────┤
│         TPU 3         │
├───────────────────────┤
│         TPU 6         │
├───────────────────────┤
│         TPU 7         │
├───────────────────────┤
│         TPU 8         │
├───────────────────────┤
│         TPU 9         │
├───────────────────────┤
│        TPU 12         │
├───────────────────────┤
│        TPU 13         │
├───────────────────────┤
│        TPU 10         │
├───────────────────────┤
│        TPU 11         │
├───────────────────────┤
│        TPU 14         │
├───────────────────────┤
│        TPU 15         │
└───────────────────────┘
```

조금 더 흥미로운 계산을 해 봅시다!

```python
# Auto 축 타입: 중간값의 샤딩을 컴파일러가 선택하게 합니다
mesh = jax.make_mesh((jax.device_count() // 2, 2), ('a', 'b'),
                     axis_types=(jax.sharding.AxisType.Auto,) * 2)

def device_put(x, spec):
  return jax.device_put(x, NamedSharding(mesh, spec))

# 전역 메시에 샤딩하여 전역 배열을 만듭니다
x = device_put(jnp.ones((4096, 2048)), P('a', 'b'))
y = device_put(jnp.ones((2048, 4096)), P('b', None))

# 분산 행렬 곱셈을 실행합니다
z = jax.nn.relu(x @ y)

# 결과의 샤딩을 살펴봅니다
if jax.process_index() == 0:
  jax.debug.visualize_array_sharding(z)
  print()
  print(z.sharding)
```

프로세스 0에서는 다음과 같이 출력됩니다:

```
┌───────────────────────┐
│        TPU 0,1        │
├───────────────────────┤
│        TPU 4,5        │
├───────────────────────┤
│        TPU 8,9        │
├───────────────────────┤
│       TPU 12,13       │
├───────────────────────┤
│        TPU 2,3        │
├───────────────────────┤
│        TPU 6,7        │
├───────────────────────┤
│       TPU 10,11       │
├───────────────────────┤
│       TPU 14,15       │
└───────────────────────┘

NamedSharding(mesh=Mesh('a': 8, 'b': 2, axis_types=(Auto, Auto)), spec=P('a',), memory_kind=device)
```

여기서는 모든 프로세스에서 `x @ y`를 평가하기만 해도 XLA가 분산 행렬 곱셈을 자동으로 생성하고 실행합니다. 이 경우 행렬 곱셈에 `'b'` 축에 대한 `psum`이 포함되므로, 결과는 메시에 `P('a', None)`과 같이 샤딩됩니다. (기본값인 명시적 축 타입을 사용하면, 두 피연산자가 모두 축약되는 차원을 따라 샤딩되어 있으므로 `x @ y`는 대신 `out_sharding`을 지정하라는 오류를 발생시킵니다. {ref}`jax-201-sharding`을 참고하세요.)

```{warning}
여러 프로세스에 걸친 배열에 JAX 계산을 적용할 때 교착 상태(deadlock)와 멈춤을 피하려면, **참여하는 장치가 있는 모든 프로세스가 같은 계산을 같은 순서로 실행해야 합니다**. 계산에 집합 통신 배리어가 포함될 수 있기 때문입니다. 배열이 샤딩된 장치 중 하나가 컨트롤러가 같은 계산을 실행하지 않아 집합 연산에 참여하지 않으면, 다른 장치들은 계속 기다리게 됩니다. 예를 들어 처음 세 프로세스만 `x @ y`를 평가하고 마지막 프로세스는 `y @ x`를 평가한다면, 계산은 무한정 멈출 가능성이 큽니다. 이 가정(여러 프로세스에 걸친 배열에 대한 계산은 모든 참여 프로세스에서 같은 순서로 실행된다는 것)은 대부분 검사되지 않습니다.

따라서 멀티 프로세스 JAX에서 교착 상태를 피하는 가장 쉬운 방법은 모든 프로세스에서 같은 Python 코드를 실행하고, {func}`jax.process_index()`에 의존하면서 통신을 포함하는 제어 흐름을 조심하는 것입니다.
```

여러 프로세스에 걸친 배열이 서로 다른 프로세스의 장치에 샤딩되어 있다면, NumPy 배열로 변환하는 것처럼 데이터가 프로세스 로컬에 있어야 하는 연산을 수행하면 오류가 발생합니다. 예를 들어 앞의 예제에서 `np.asarray(z)`를 실행하면 다음과 같은 메시지가 나옵니다.

```
RuntimeError: Fetching value for `jax.Array` that spans non-addressable (non process local) devices is not possible. You can use `jax.experimental.multihost_utils.process_allgather` to print the global array or use `.addressable_shards` method of jax.Array to inspect the addressable (process local) shards.
```

(이런 배열을 출력하면 오류가 발생하지는 않지만, `Array(shape=(4096, 4096), dtype=float32)`처럼 형태와 dtype만 표시됩니다.)

전체 배열 값을 가져오려면 먼저 `jax.device_put` 등을 사용해 배열이 모든 프로세스에 복제되도록 해야 합니다(각 프로세스의 로컬 장치 전체에 복제할 필요는 없습니다). 위의 예제라면 끝에 다음과 같이 쓰면 됩니다:

```python
w = device_put(z, P(None, None))
if jax.process_index() == 0:
  print(np.asarray(w))
```

{func}`jax.device_put`을 `if process_index() == 0` 아래에 쓰지 않도록 주의하세요. 그러면 프로세스 0만 집합 통신을 시작하고 다른 프로세스를 무한정 기다리므로 교착 상태에 빠집니다. {mod}`jax.experimental.multihost_utils` 모듈에는 전역 {class}`jax.Array`를 더 쉽게 다룰 수 있게 해 주는 함수들이 있습니다(예: {func}`jax.experimental.multihost_utils.process_allgather`).

또는 프로세스 로컬 데이터만 출력하거나 그 데이터에 Python 연산을 수행하려면 `z.addressable_shards`에 접근하면 됩니다. 이 속성에 접근하는 데에는 통신이 필요 없으므로, 일부 프로세스가 다른 프로세스 없이 접근해도 됩니다. 이 속성은 {func}`jax.jit` 안에서는 사용할 수 없습니다.

### 일부 장치에서 실행하기

위의 예제에서는 모든 장치에 걸친 전역 메시를 사용했습니다. 멀티 컨트롤러 JAX는 일부 장치만으로 이루어진 메시도 지원하며, 이는 서로 다른 장치에서 서로 다른 계산을 동시에 실행할 때 유용합니다.

전역 장치의 절반만 포함하는 메시를 정의하고 여기에 데이터를 배치해 봅시다. `jax.make_mesh`의 `devices` 인자로 사용할 장치를 지정합니다.

```python
num_devices = jax.device_count() // 2
mesh = jax.make_mesh((num_devices,), ('a',),
                     devices=jax.devices()[num_devices:],
                     axis_types=(jax.sharding.AxisType.Explicit,))
sharding = NamedSharding(mesh, P('a'))

data = np.arange(64).reshape((8, 8))
x = jax.device_put(data, sharding)

# 결과의 샤딩을 살펴봅니다
if jax.process_index() == 0:
  jax.debug.visualize_array_sharding(x)
  print()
  print(x.sharding)

# 각 호스트에 로컬인 데이터를 살펴봅니다
print(f"Devices attached to process {jax.process_index()}: {jax.local_devices()}")
print(f"Addressable data for process {jax.process_index()}:")
for shard in x.addressable_shards:
  print(f"device {shard.device} has local data {shard.data}")
```

이번에도 호스트가 4대인 `v5litepod-16`에서 샤딩은 다음과 같습니다:

```
┌───────────────────────┐
│         TPU 8         │
├───────────────────────┤
│         TPU 9         │
├───────────────────────┤
│        TPU 10         │
├───────────────────────┤
│        TPU 11         │
├───────────────────────┤
│        TPU 15         │
├───────────────────────┤
│        TPU 14         │
├───────────────────────┤
│        TPU 13         │
├───────────────────────┤
│        TPU 12         │
└───────────────────────┘

NamedSharding(mesh=Mesh('a': 8, axis_types=(Explicit,)), spec=P('a',), memory_kind=device)
```

이 샤딩에는 프로세스 2와 3만 로컬 장치가 있고, 프로세스 0과 1은 참여하지 않습니다. 프로세스 0에는 이 배열의 주소 지정 가능한 데이터가 없으므로 다음과 같이 출력합니다:

```
Devices attached to process 0: [TpuDevice(id=0, process_index=0, coords=(0,0,0), core_on_chip=0), TpuDevice(id=1, process_index=0, coords=(1,0,0), core_on_chip=0), TpuDevice(id=4, process_index=0, coords=(0,1,0), core_on_chip=0), TpuDevice(id=5, process_index=0, coords=(1,1,0), core_on_chip=0)]

Addressable data for process 0:
```

프로세스 1도 비슷하게 출력합니다. 반면 프로세스 3의 로컬 장치에는 배열 데이터의 절반이 있으므로 다음과 같이 출력합니다:

```
Devices attached to process 3: [TpuDevice(id=10, process_index=3, coords=(2,2,0), core_on_chip=0), TpuDevice(id=11, process_index=3, coords=(3,2,0), core_on_chip=0), TpuDevice(id=14, process_index=3, coords=(2,3,0), core_on_chip=0), TpuDevice(id=15, process_index=3, coords=(3,3,0), core_on_chip=0)]
Addressable data for process 3:
device TPU_10(process=3,(2,2,0,0)) has local data [[16 17 18 19 20 21 22 23]]
device TPU_11(process=3,(3,2,0,0)) has local data [[24 25 26 27 28 29 30 31]]
device TPU_15(process=3,(3,3,0,0)) has local data [[32 33 34 35 36 37 38 39]]
device TPU_14(process=3,(2,3,0,0)) has local data [[40 41 42 43 44 45 46 47]]
```

이제 이 배열을 입력으로 사용해 위의 `toy.py`와 같은 계산을 실행해 봅시다. 이번에는 프로세스 2와 3에 연결된 장치만 참여하며, 집합 연산인 `jnp.sum`은 해당 장치에만 결과를 복제합니다.

```python
result = jnp.sum(jnp.sin(x))
print(f"process={jax.process_index()} got result: {result!r}")
```

프로세스 2(와 3)는 결과를 출력할 수 있습니다:
```
process=2 got result: Array(0.09658563, dtype=float32)
```

프로세스 0과 1에는 참여하는 장치가 없으므로 결과의 로컬 사본이 없습니다. 프로세스 0은 다음을 출력합니다.
```
process=0 got result: Array(shape=(), dtype=float32)
```

*샤딩에 참여하는 프로세스에서는* 각 프로세스가 같은 연산을 같은 순서로 적용해야 한다는 점을 기억하세요. 이전 예제에서는 모든 프로세스가 참여했습니다. 이 예제에서는 프로세스 2와 3에서만 계산을 실행해도 되지만, 참여하지 않는 프로세스에서 실행해도 문제없습니다. 이 경우 위의 프로세스 0처럼 로컬 데이터가 없는 배열이 만들어집니다.

### `jax.device_put`으로 프로세스 간 데이터 전송하기

{func}`jax.device_put`은 서로 다른 프로세스의 장치 간에도 데이터를 전송할 수 있습니다. 프로세스 간 집합 연산과 마찬가지로, 데이터는 TPU ICI나 NVLink 같은 고속 네트워크 링크가 있으면 이를 통해 전송됩니다. 프로세스 간 {func}`jax.device_put`은 원본 샤딩이나 대상 샤딩에 참여하는 모든 호스트에서 호출해야 합니다.

각 스테이지가 서로 다른 장치 집합에서 실행되는 파이프라인 병렬 프로그램이 한 가지 사용 사례입니다. 첫 번째 스테이지가 끝나면 {func}`jax.device_put`을 사용해 파이프라인의 다음 스테이지를 위한 다른 장치 집합으로 결과를 전송합니다. 다음은 이를 보여 주는 간단한 예입니다:

```python
# 파이프라인의 첫 번째 스테이지를 위해 전역 장치의 절반을 포함하는
# 샤딩을 만듭니다.
num_devices = jax.device_count() // 2
mesh_first_half = jax.make_mesh((num_devices,), ('a',),
                                devices=jax.devices()[:num_devices],
                                axis_types=(jax.sharding.AxisType.Explicit,))
sharding_first_half = NamedSharding(mesh_first_half, P('a'))

# 나머지 절반의 장치를 포함하는 샤딩을 만듭니다.
mesh_second_half = jax.make_mesh((num_devices,), ('a',),
                                 devices=jax.devices()[num_devices:],
                                 axis_types=(jax.sharding.AxisType.Explicit,))
sharding_second_half = NamedSharding(mesh_second_half, P('a'))

# 입력 데이터를 첫 번째 메시에 배치합니다.
data = np.arange(64).reshape((8, 8))
x = jax.device_put(data, sharding_first_half)

# `f`는 파이프라인의 첫 번째 스테이지입니다.
@jax.jit
def f(x):
  # 임의의 JAX 계산.
  return x

# `g`는 파이프라인의 두 번째 스테이지입니다
@jax.jit
def g(x):
  # 추가 JAX 연산.
  return x

# 첫 번째 장치 집합에서 첫 번째 스테이지를 실행합니다.
y = f(x)

# 두 번째 장치 집합으로 데이터를 전송합니다.
# `device_put`은 `y.sharding`이나 `sharding_second_half`에 참여하는
# 모든 프로세스에서 호출해야 합니다. 따라서 항상 `y`에 대한 참조를
# 갖도록, 첫 번째 스테이지에 참여하는 프로세스뿐만 아니라 모든
# 프로세스에서 `y = f(x)`를 호출하는 것이 중요합니다.
z = jax.device_put(y, sharding_second_half)

# 두 번째 장치 집합에서 두 번째 스테이지를 실행합니다.
result = g(z)
```

JAX의 {ref}`비동기 디스패치 <jax-201-async-dispatch>` 덕분에, 서로 다른 장치에서 실행되는 {func}`jax.jit` 함수와 {func}`jax.device_put`은 입력이 준비되어 있으면 병렬로 실행됩니다. 이를 활용하면 마이크로배치(microbatch) 방식의 파이프라인 병렬 처리를 아주 간단하게 구현할 수 있습니다:

```python
# 파이프라인 스테이지 함수입니다. 각 스테이지는 서로 다른 프로세스의 첫 번째
# 로컬 장치에서 실행되므로, 스테이지 사이의 이동은 모두 프로세스 간 전송입니다.
# (`jax.devices()`는 프로세스 순으로 정렬되므로, `jax.devices()[:4]`를 쓰면 보통
# 네 스테이지가 모두 프로세스 0에 놓입니다.) 프로세스가 4개 이상이라고 가정합니다.
pipeline_stages = [f, g, f, g]
devices = [jax.local_devices(process_index=i)[0]
           for i in range(len(pipeline_stages))]

microbatches = [np.arange(512**2).reshape((512, 512)) for _ in range(12)]

# 각 마이크로배치는 각 장치의 대기열에 순차적으로 추가되지만, 각 장치에는
# 개념적으로 독립된 계산 및 전송 대기열이 있어서 대기열끼리는 병렬로
# 실행될 수 있습니다. 예를 들어 마이크로배치 사이에는 데이터 의존성이
# 없으므로, 첫 번째 스테이지의 장치는 이전 마이크로배치가 끝나는 즉시
# 새 마이크로배치를 시작하며, 이는 두 번째 스테이지의 장치로 보내는
# `device_put`과 겹쳐서 실행됩니다. 프로세스 간 `device_put`이 모두 그렇듯
# 이 반복문은 스테이지 장치가 하나도 없는 프로세스를 포함해 모든
# 프로세스에서 실행됩니다.
results = []
for mb in microbatches:
  for d, s in zip(devices, pipeline_stages):
    mb = jax.device_put(mb, d)
    mb = s(mb)
  results.append(mb)
```

프로세스 간 {func}`jax.device_put`에는 TPU나 GPU처럼 호스트 간 전송을 지원하는 백엔드가 필요하며, 그렇지 않다면 `jax_cross_host_transfer_socket_address` 플래그로 DCN 기반 전송을 활성화해야 합니다. 또한 현재는 원본 샤딩과 대상 샤딩의 장치 수가 같고 샤드 형태도 같을 때만 지원됩니다. 이 제약이 지나치다고 느껴진다면 [GitHub 이슈](https://github.com/jax-ml/jax/issues)를 등록해 주세요.

## 외부 데이터로 여러 프로세스에 걸친 배열 만들기

외부 데이터 소스(예: 데이터 로더의 NumPy 배열)로 여러 프로세스에 걸친 {class}`jax.Array`를 만드는 주요 방법은 세 가지입니다:

1. 모든 프로세스에서 전체 배열을 만들거나 불러온 다음, {func}`jax.device_put`으로 장치에 샤딩합니다.

2. 각 프로세스에서 해당 프로세스의 장치에 샤딩되어 저장될 데이터만 담은 배열을 만들거나 불러온 다음, {func}`jax.make_array_from_process_local_data`로 장치에 샤딩합니다.

3. 각 프로세스의 장치마다 그 장치에 저장될 데이터를 담은 별도의 배열을 만들거나 불러온 다음, {func}`jax.make_array_from_single_device_arrays`로 데이터 이동 없이 조립합니다.

모든 프로세스에서 전체 전역 데이터를 실체화하는 것은 비용이 너무 큰 경우가 많으므로, 실제로는 뒤의 두 방법이 가장 많이 쓰입니다.

위의 간단한 예제는 {func}`jax.device_put`을 사용합니다.

{func}`jax.make_array_from_process_local_data`는 분산 데이터 로딩에 자주 쓰입니다. 프로세스 로컬 데이터의 어느 슬라이스가 각 로컬 장치로 가는지 직접 지정하지 않으므로 {func}`jax.make_array_from_single_device_arrays`만큼 범용적이지는 않습니다. 하지만 데이터 병렬 배치를 불러올 때는 어떤 마이크로배치가 어느 장치로 가는지가 정확히 중요하지 않으므로 편리합니다. 예를 들면 다음과 같습니다:

```python
# 클러스터 전체의 목표 (마이크로)배치 크기
batch_size = 1024
# 각 프로세스가 배치마다 불러와야 하는 예제 수
per_process_batch_size = batch_size // jax.process_count()
# 각 장치가 배치마다 처리할 예제 수
per_device_batch_size = batch_size // jax.device_count()

# 데이터 병렬 메시와 샤딩을 만듭니다
mesh = jax.make_mesh((jax.device_count(),), ('batch',))
sharding = NamedSharding(mesh, P('batch'))

# 데이터 로더를 흉내 냅니다. 각 프로세스가 서로 다른 예제 집합을 불러옵니다.
process_batch = np.random.rand(per_process_batch_size, 2048, 42)

# 모든 프로세스의 프로세스별 배치를 담은 전역 배열을 조립합니다
global_batch = jax.make_array_from_process_local_data(sharding, process_batch)

# 모든 데이터가 올바르게 샤딩되었는지 확인합니다
assert global_batch.shape[0] == batch_size
assert process_batch.shape[0] == per_process_batch_size
assert global_batch.addressable_shards[0].data.shape[0] == per_device_batch_size
```

{func}`jax.make_array_from_single_device_arrays`는 여러 프로세스에 걸친 배열을 만드는 가장 범용적인 방법입니다. 보통 {func}`jax.device_put`으로 각 장치에 필요한 데이터를 보낸 뒤에 사용합니다. 모든 데이터 이동을 ({func}`jax.device_put` 등으로) 직접 수행하므로 가장 저수준의 방법입니다. 다음은 그 예입니다:

```python
shape = (jax.process_count(), jax.local_device_count())
mesh = jax.make_mesh(shape, ('i', 'j'))
sharding = NamedSharding(mesh, P('i', 'j'))

# np.arange(jax.device_count())에 해당하는 장치별 데이터를 직접 만듭니다
# 즉, 각 장치는 0..N 중 스칼라 값 하나를 받습니다
local_arrays = [
    jax.device_put(
        jnp.array([[jax.process_index() * jax.local_device_count() + i]]),
        device)
    for i, device in enumerate(jax.local_devices())
]

# 모든 프로세스의 local_arrays로 전역 배열을 조립합니다
global_array = jax.make_array_from_single_device_arrays(
    shape=shape,
    sharding=sharding,
    arrays=local_arrays)

# 확인
assert (np.all(
    jax.experimental.multihost_utils.process_allgather(global_array) ==
    np.arange(jax.device_count()).reshape(global_array.shape)))
```

이 방법들은 모두 일부 프로세스에만 걸친 배열을 만드는 데에도 사용할 수 있습니다. 예를 들어 {func}`jax.make_array_from_single_device_arrays`를 사용해 프로세스 0과 1의 장치에 걸친 배열을 만들 수 있습니다:

```python
num_participating_processes = 2
shape = (num_participating_processes, jax.local_device_count())
devices = (jax.local_devices(process_index=0) +
           jax.local_devices(process_index=1))
mesh = jax.make_mesh(shape, ('i', 'j'),
                     axis_types=(jax.sharding.AxisType.Explicit,) * 2,
                     devices=devices)
sharding = NamedSharding(mesh, P('i', 'j'))

# 프로세스 0과 1에서 장치별 데이터를 직접 만듭니다.
if jax.process_index() in (0, 1):
  local_arrays = [
      jax.device_put(
          jnp.array([[jax.process_index() * jax.local_device_count() + i]]),
          device)
      for i, device in enumerate(jax.local_devices())
  ]
else:
  local_arrays = []

# 프로세스 0과 1의 local_arrays로 배열을 조립합니다
array = jax.make_array_from_single_device_arrays(
    shape=shape,
    sharding=sharding,
    arrays=local_arrays,
    dtype=jnp.int32)

# 확인
if jax.process_index() in (0, 1):
  for shard in array.addressable_shards:
    assert shard.data.size == 1
else:
  assert not array.addressable_shards
```

[cloud_tpu]: https://cloud.google.com/tpu?hl=en
[distributed_arrays]: ../201/sharding.md
[gpu_machines]: https://cloud.google.com/compute/docs/gpus
[google-artifact-tpu]: https://console.cloud.google.com/artifacts/docker/cloud-tpu-images/us/jax-ai-image/tpu
[google-artifact-gpu]: https://console.cloud.google.com/artifacts/docker/deeplearning-images/us-central1/jax-ai-image/gpu
[nvidia-ngc]: https://catalog.ngc.nvidia.com/orgs/nvidia/containers/jax
[nvidia-jax-toolbox]: https://github.com/NVIDIA/JAX-Toolbox
[k8s-jobset]: https://github.com/kubernetes-sigs/jobset
[k8s-indexed-job]: https://kubernetes.io/docs/concepts/workloads/controllers/job/#parallel-jobs
[rbac-svc-acct]: https://github.com/jax-ml/jax/blob/main/examples/k8s/svc-acct.yaml
[minimal-jobset]: https://github.com/jax-ml/jax/blob/main/examples/k8s/example.yaml
