(installation)=
# 설치

<!--* freshness: { reviewed: '2024-06-18' } *-->

JAX를 사용하려면 두 가지 패키지를 설치해야 합니다. 하나는 순수 Python으로 작성되어 플랫폼에 상관없이 동작하는 `jax`이고, 다른 하나는 컴파일된 바이너리가 들어 있어 운영 체제와 가속기마다 다른 빌드가 필요한 `jaxlib`입니다.

**요약:** 대부분의 사용자는 다음과 같은 방법으로 JAX를 설치합니다:

* **CPU 전용 (Linux/macOS/Windows)**
  ```
  pip install -U jax
  ```
* **GPU (NVIDIA, CUDA 13)**
  ```
  pip install -U "jax[cuda13]"
  ```
* **GPU (AMD, ROCm)**
  ```
  # ROCm이 시스템에 이미 설치된 경우(예: /opt/rocm). JAX ROCm 휠만 설치합니다
  pip install -U "jax[rocm7-local]"

  # jax[rocm]의 기본값은 ROCm 7(jax[rocm7]과 같음)이며, 지원되는 모든 GPU용 커널을 포함합니다
  pip install -U "jax[rocm]" --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/

  # ROCm 10
  pip install -U "jax[rocm10]" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
  ```

* **TPU (Google Cloud TPU VM)**
  ```
  pip install -U "jax[tpu]"
  ```

* **GPU (Intel, oneAPI)**
  ```
  pip install -U "jax[oneapi]"
  ```

(install-supported-platforms)=
## 지원되는 플랫폼

아래 표는 지원되는 모든 플랫폼과 설치 옵션을 보여 줍니다. 사용 중인 환경이 지원되는지 확인하고, *"예"* 또는 *"실험적"* 표시가 있다면 해당 링크를 클릭해 자세한 JAX 설치 방법을 알아보세요.

|                  | Linux, x86_64                         | Linux, aarch64                  | Mac, aarch64                          | Windows, x86_64          | Windows WSL2, x86_64                     |
|------------------|---------------------------------------|---------------------------------|---------------------------------------|--------------------------|------------------------------------------|
| CPU              | {ref}`예 <install-cpu>`               | {ref}`예 <install-cpu>`         | {ref}`예 <install-cpu>`               | {ref}`예 <install-cpu>`  | {ref}`예 <install-cpu>`                  |
| NVIDIA GPU       | {ref}`예 <install-nvidia-gpu>`        | {ref}`예 <install-nvidia-gpu>`  | 해당 없음                             | 아니오                   | {ref}`실험적 <install-nvidia-gpu>`       |
| Google Cloud TPU | {ref}`예 <install-google-tpu>`        | 해당 없음                       | 해당 없음                             | 해당 없음                | 해당 없음                                |
| AMD GPU          | {ref}`예 <install-amd-gpu>`           | 아니오                          | 해당 없음                             | 아니오                   | {ref}`실험적 <install-amd-gpu>`          |
| Apple GPU        | 해당 없음                             | 아니오                          | {ref}`실험적 <install-mac-gpu>`       | 해당 없음                | 해당 없음                                |
| Intel GPU        | {ref}`실험적 <install-intel-gpu>`     | 해당 없음                       | 해당 없음                             | 아니오                   | 아니오                                   |


(install-cpu)=
## CPU

### pip 설치: CPU

현재 JAX 팀은 다음 운영 체제와 아키텍처용 `jaxlib` 휠을 배포합니다:

- Linux, x86_64
- Linux, aarch64
- macOS, Apple ARM 기반
- Windows, x86_64 (*실험적*)

노트북에서 로컬 개발을 할 때 유용한 CPU 전용 버전의 JAX를 설치하려면 다음을 실행하세요:

```bash
pip install --upgrade pip
pip install --upgrade jax
```

Windows에서는 [Microsoft Visual Studio 2019 재배포 가능 패키지](https://learn.microsoft.com/en-US/cpp/windows/latest-supported-vc-redist?view=msvc-170#visual-studio-2015-2017-2019-and-2022)가 아직 설치되어 있지 않다면 함께 설치해야 할 수도 있습니다.

그 밖의 운영 체제와 아키텍처에서는 소스에서 빌드해야 합니다. 다른 운영 체제나 아키텍처에서 pip로 설치하려고 하면 `jax`와 함께 `jaxlib`이 설치되지 않을 수 있습니다. 이때 `jax`는 설치에 성공할 수도 있지만 실행 시점에 실패합니다.


(install-nvidia-gpu)=
## NVIDIA GPU

CUDA 12에서 JAX는 SM 버전 5.2(Maxwell) 이상인 NVIDIA GPU를 지원합니다. NVIDIA가 자사 소프트웨어에서 Kepler GPU 지원을 중단했으므로 JAX도 더 이상 Kepler 시리즈 GPU를 지원하지 않습니다. CUDA 13에서는 SM 버전 7.5 이상인 NVIDIA GPU를 지원합니다. NVIDIA는 CUDA 13에서 그 이전 GPU에 대한 지원을 중단했습니다.

먼저 NVIDIA 드라이버를 설치해야 합니다. NVIDIA에서 제공하는 가장 최신 드라이버를 설치하는 것을 권장하지만, 드라이버 버전은 Linux의 CUDA 12에서는 525 이상, Linux의 CUDA 13에서는 580 이상이어야 합니다.

NVIDIA 드라이버를 쉽게 업데이트할 수 없는 클러스터처럼 오래된 드라이버에서 더 새로운 CUDA 툴킷을 사용해야 하는 경우에는, NVIDIA가 이런 용도로 제공하는 [CUDA 상위 호환성(forward compatibility) 패키지](https://docs.nvidia.com/deploy/cuda-compatibility/)를 사용할 수 있을지도 모릅니다.

### pip 설치: NVIDIA GPU (CUDA를 pip로 설치, 더 쉬움)

NVIDIA GPU를 지원하는 JAX를 설치하는 방법은 두 가지입니다:

- pip 휠로 설치한 NVIDIA CUDA와 cuDNN 사용
- 직접 설치한 CUDA/cuDNN 사용

JAX 팀은 pip 휠로 CUDA와 cuDNN을 설치하기를 강력히 권장합니다. 훨씬 쉽기 때문입니다!

NVIDIA는 x86_64와 aarch64용 CUDA 패키지만 배포합니다.

```bash
pip install --upgrade pip

# NVIDIA CUDA 13 설치
# 참고: 휠은 Linux에서만 사용할 수 있습니다.
pip install --upgrade "jax[cuda13]"

# CUDA 12를 쓰려면 대신 다음을 사용하세요
# pip install --upgrade "jax[cuda12]"
```

CUDA 13 휠로 옮겨 갈 것을 권장합니다. 앞으로 언젠가는 CUDA 12 지원을 중단할 예정입니다.

JAX가 잘못된 버전의 NVIDIA CUDA 라이브러리를 감지한다면 다음 사항을 확인해야 합니다:

* `LD_LIBRARY_PATH`가 설정되어 있지 않은지 확인하세요. `LD_LIBRARY_PATH`가 NVIDIA CUDA 라이브러리를 덮어쓸 수 있습니다.
* 설치된 NVIDIA CUDA 라이브러리가 JAX가 요구하는 것인지 확인하세요. 위의 설치 명령을 다시 실행하면 해결됩니다.

### pip 설치: NVIDIA GPU (CUDA를 로컬에 설치, 더 어려움)

미리 설치된 NVIDIA CUDA를 사용하고 싶다면 먼저 NVIDIA [CUDA](https://developer.nvidia.com/cuda-downloads)와 [cuDNN](https://developer.nvidia.com/CUDNN)을 설치해야 합니다.

JAX는 **Linux x86_64와 Linux aarch64에만** 미리 빌드된 CUDA 호환 휠을 제공합니다. 다른 운영 체제와 아키텍처 조합도 가능하지만 소스에서 빌드해야 합니다(자세한 내용은 {ref}`building-from-source`를 참고하세요).

NVIDIA 드라이버 버전은 사용 중인 [NVIDIA CUDA 툴킷에 대응하는 드라이버 버전](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-major-component-versions__table-cuda-toolkit-driver-versions)과 같거나 그보다 최신이어야 합니다. NVIDIA 드라이버를 쉽게 업데이트할 수 없는 클러스터처럼 오래된 드라이버에서 더 새로운 CUDA 툴킷을 사용해야 하는 경우에는, NVIDIA가 이런 용도로 제공하는 [CUDA 상위 호환성(forward compatibility) 패키지](https://docs.nvidia.com/deploy/cuda-compatibility/)를 사용할 수 있을지도 모릅니다.

JAX는 현재 CUDA 12와 CUDA 13의 두 가지 CUDA 휠을 배포합니다:


CUDA 12 휠은 다음과 같습니다:

| 빌드 버전  | 호환 버전             |
|------------|-----------------------|
| CUDA 12.3  | CUDA >=12.1           |
| CUDNN 9.10 | CUDNN >=9.10.2, <10.0 |
| NCCL 2.19  | NCCL >=2.18           |


CUDA 13 휠은 다음과 같습니다:

| 빌드 버전  | 호환 버전           |
|------------|---------------------|
| CUDA 13.0  | CUDA >=13.0         |
| CUDNN 9.12 | CUDNN >=9.12, <10.0 |
| NCCL 2.19  | NCCL >=2.18         |


JAX는 라이브러리의 버전을 검사하고, 충분히 최신이 아니면 오류를 보고합니다. 환경 변수 `JAX_SKIP_CUDA_CONSTRAINTS_CHECK`를 설정하면 이 검사를 끌 수 있지만, 오래된 버전의 CUDA를 사용하면 오류가 발생하거나 잘못된 결과가 나올 수 있습니다.

NCCL은 선택적 의존성으로, 여러 GPU를 사용한 계산을 수행할 때만 필요합니다.

설치하려면 다음을 실행하세요:

```bash
pip install --upgrade pip


# NVIDIA CUDA 13 및 cuDNN 9.12 이상과 호환되는 휠을 설치합니다.
# 참고: 휠은 Linux에서만 사용할 수 있습니다.
pip install --upgrade "jax[cuda13-local]"

# NVIDIA CUDA 12 및 cuDNN 9.10 이상과 호환되는 휠을 설치합니다.
# 참고: 휠은 Linux에서만 사용할 수 있습니다.
# pip install --upgrade "jax[cuda12-local]"
```

**이 `pip` 설치 방법은 Windows에서 동작하지 않으며, 아무 메시지 없이 실패할 수 있습니다. [위](#지원되는-플랫폼)의 표를 참고하세요.**

CUDA 버전은 다음 명령으로 확인할 수 있습니다:

```bash
nvcc --version
```

JAX는 `LD_LIBRARY_PATH`로 CUDA 라이브러리를 찾고 `PATH`로 바이너리(`ptxas`, `nvlink`)를 찾습니다. 이 경로가 올바른 CUDA 설치를 가리키는지 확인하세요.

JAX에는 보통 cuda-nvvm 패키지에 들어 있는 libdevice10.bc가 필요합니다. 이 파일이 CUDA 설치에 포함되어 있는지 확인하세요.

미리 빌드된 휠에서 오류나 문제가 발생하면 [GitHub 이슈 트래커](https://github.com/jax-ml/jax/issues)를 통해 JAX 팀에 알려 주세요.

(docker-containers-nvidia-gpu)=
### NVIDIA GPU Docker 컨테이너

NVIDIA는 [JAX Toolbox](https://github.com/NVIDIA/JAX-Toolbox) 컨테이너를 제공합니다. jax의 나이틀리(nightly) 릴리스와 일부 모델 및 프레임워크가 들어 있는 최첨단 컨테이너입니다.

(install-google-tpu)=
## Google Cloud TPU

### pip 설치: Google Cloud TPU

JAX는 [Google Cloud TPU](https://cloud.google.com/tpu/docs/users-guide-tpu-vm)용으로 미리 빌드된 휠을 제공합니다. JAX를 알맞은 버전의 `jaxlib` 및 `libtpu`와 함께 설치하려면 클라우드 TPU VM에서 다음을 실행하세요:

```bash
pip install "jax[tpu]"
```

Colab(https://colab.research.google.com/) 사용자는 지원 중단된 구형 TPU 런타임이 아니라 *TPU v2*를 사용하고 있는지 확인하세요.

(install-mac-gpu)=
## Mac GPU

JAX는 Mac/OSX GPU를 지원하지 않습니다. 대신 표준 {ref}`CPU 설치 <install-cpu>` 명령을 사용하세요.

(install-amd-gpu)=
## AMD GPU (Linux)

AMD GPU는 AMD가 지원하는 ROCm JAX 플러그인을 통해 지원됩니다. ROCm이 지원하는 GPU SKU 목록은 [ROCm 호환성 매트릭스](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)에 있습니다.

설치 경로는 두 가지입니다:

* **pip로 설치하는 ROCm** (`jax[rocm7-device-gfx950]`, `jax[rocm10-device-gfx942]` 등). TheRock 휠은 `--extra-index-url`로 지정하는 AMD의 안정 버전 인덱스에서 가져옵니다. ROCm 7: `https://repo.amd.com/rocm/whl-multi-arch/`. ROCm 10: `https://stable.repo.amd.com/rocm/whl-next/`.
* **시스템 ROCm** (`jax[rocm7-local]`). ROCm이 이미 (보통 `/opt/rocm` 아래에) 설치되어 있는 경우입니다. JAX를 설치하기 전에 [ROCm 설치 가이드](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/quick-start.html)를 따르세요.

### ROCm 버전 호환성

JAX ROCm 플러그인의 각 릴리스는 특정 ROCm 버전을 대상으로 하므로, 설치된 ROCm은 플러그인을 빌드할 때 사용한 버전과 일치해야 합니다. 공식적인 대응 관계는 AMD가 [JAX on ROCm 호환성 매트릭스](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/3rd-party/jax-install.html)에서 관리합니다. 설치하기 전에 이 표에서 원하는 JAX 릴리스에 필요한 ROCm 버전을 확인하세요. `rocm7` 플러그인 패키지에는 ROCm 7.x가 설치되어 있어야 합니다. `rocm10` extra에는 자체 인덱스에서 설치한 ROCm 10.x가 필요합니다.

### pip 설치: AMD GPU (미리 설치된 ROCm)

호환되는 ROCm이 이미 설치되어 있다면(위 내용 참고) 다음 명령으로 JAX와 ROCm 플러그인을 설치하세요:

```bash
pip install --upgrade "jax[rocm7-local]"
```

ROCm 관련 수정 사항은 ROCm 플러그인/PJRT 패키지의 *포스트 릴리스*로 배포됩니다(예: `jax-rocm7-plugin==X.Y.Z.post1`). `jax[rocm7-local]`을 업그레이드하면 설정된 패키지 인덱스에서 받을 수 있는 가장 최신의 호환 포스트 릴리스가 설치됩니다.

```bash
python3 -c "import jax; print(jax.devices())"
```

설치가 제대로 되었다면 ROCm 장치 목록이 출력됩니다(예: `[RocmDevice(id=0), RocmDevice(id=1), ...]`).

ROCm JAX 휠을 소스에서 빌드하려면 [소스에서 ROCm JAX 빌드하기](https://github.com/jax-ml/jax/blob/main/build/rocm/README.md)를 참고하세요.

### pip 설치: AMD GPU (ROCm을 pip로 설치)

JAX는 AMD의 패키지 인덱스에서 [TheRock](https://github.com/ROCm/TheRock) ROCm 휠을 받아 올 수 있으므로 시스템에 ROCm이 없어도 됩니다. 이 휠은 PyPI에 없으므로 원하는 ROCm 계열의 인덱스를 `--extra-index-url`로 전달하세요.

Extra에는 GPU 아키텍처를 명시하세요. ROCm 수학 라이브러리(rocBLAS, MIOpen 등)는 GPU 커널을 아키텍처별로 분리된 휠로 배포하는데, pip는 설치할 때 하드웨어를 감지하지 않으므로 아키텍처를 명령줄에서 지정해야 합니다:

```bash
# ROCm 7, gfx950(MI350 시리즈)
pip install --upgrade "jax[rocm7-device-gfx950]" \
  --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/

# ROCm 10, gfx942(MI300 시리즈)
pip install --upgrade "jax[rocm10-device-gfx942]" \
  --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
```

ROCm이 설치된 머신에서는 다음과 같이 아키텍처를 확인할 수 있습니다:

```bash
rocminfo | grep -m1 -o 'gfx[0-9a-f]\+'
```

ROCm이 없다면 PyPI에 있는 AMD의 `rocm-bootstrap` 패키지가 대신 감지해 줍니다:

```bash
pip install rocm-bootstrap && rocm-bootstrap-detect
```

`gfx908`, `gfx90a`, `gfx942`, `gfx950`은 Instinct 가속기에 해당하고, `gfx10xx`, `gfx11xx`, `gfx12xx` 타깃은 Radeon 카드에 해당합니다.

설치 시점에 GPU를 알 수 없다면 아키텍처를 지정하지 않는 extra를 사용하세요. 아키텍처 플래그가 필요 없으며, 그 대신 지원되는 모든 타깃의 커널을 받아 옵니다:

```bash
# 모든 ROCm 7 타깃. jax[rocm]은 jax[rocm7]의 별칭입니다
pip install --upgrade "jax[rocm7]" \
  --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/

# 모든 ROCm 10 타깃
pip install --upgrade "jax[rocm10]" \
  --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
```



같은 프리뷰 작업의 일환으로, ROCm JAX 포크([ROCm/jax](https://github.com/ROCm/jax))는 TheRock ROCm으로 빌드한 [TheRock](https://github.com/ROCm/TheRock) 기반 JAX 휠을 다운로드 가능한 릴리스 애셋으로 게시합니다. [최신 ROCm/jax 릴리스](https://github.com/ROCm/jax/releases/latest)에서 `wheelhouse_*_theRock*.zip` 아카이브를 받아 압축을 풀고, 그 안에 있는 `jax-rocm7-pjrt`와 `jax-rocm7-plugin` 휠을 `pip install`로 설치하세요(버전별 정확한 명령은 릴리스 노트에 있습니다). 이 경로 역시 프리뷰이며 평가용입니다.

`/opt/rocm`에 설치된 ROCm과 함께 이 TheRock 기반 JAX 휠을 사용할 때는 `/opt/rocm`에도 `lib/rocm_sysdeps/lib`를 포함한 TheRock 기반 ROCm 배포판이 있어야 합니다. 기존 방식의 ROCm 설치는 플러그인에 필요한 `librocm_sysdeps_*` 라이브러리를 제공하지 않습니다.

정식 릴리스를 사용하려면 [위](#pip-설치-amd-gpu-미리-설치된-rocm)의 미리 설치된 ROCm 경로를 이용하세요.

(docker-containers-amd-gpu)=
### AMD GPU Docker 컨테이너

AMD는 ROCm, JAX, 그리고 필요한 모든 의존성을 포함한 ROCm JAX Docker 이미지를 미리 빌드해 제공합니다. ROCm을 직접 설치할 필요가 없으므로 가장 간단하게 시작하는 방법입니다. 다음 명령으로 최신 이미지를 받으세요:

```bash
docker pull rocm/jax:latest
```

권장하는 `docker run` 플래그와 버전이 고정된 이미지 태그는 [JAX on ROCm 설치 가이드](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/3rd-party/jax-install.html)를 참고하세요.

**참고**: Windows WSL2에서의 ROCm 지원은 실험적입니다. WSL에 설치하려면 다음 사항이 필요할 수 있습니다:
1. AMD의 공식 가이드에 따라 [WSL용 ROCm](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/)을 설치하세요
2. WSL 환경에서 표준 Linux용 ROCm JAX 설치 단계를 따르세요
3. 성능과 안정성이 네이티브 Linux 설치와 다를 수 있다는 점에 유의하세요

### 도움 받기

ROCm JAX 플러그인은 AMD가 관리합니다. 설치 문제, ROCm/드라이버 호환성, 플러그인/런타임 오류 등 ROCm과 관련된 JAX 이슈는 AMD가 모니터링하는 [ROCm 이슈 트래커](https://github.com/ROCm/ROCm/issues)에 신고해 주세요. ROCm과 관련 없는 JAX 자체의 이슈는 [JAX 이슈 트래커](https://github.com/jax-ml/jax/issues)를 이용하세요.

(install-intel-gpu)=
## Intel GPU

Intel은 JAX용 실험적 oneAPI PJRT 휠과 플러그인 휠을 PyPI에서 제공합니다. 이를 사용하면 XLA의 SYCL 플랫폼 지원을 통해 JAX 애플리케이션을 Intel GPU에서 실행할 수 있습니다.

JAX를 설치하기 전에 다음 방법 중 하나로 `intel-gpu-compute` 패키지를 설치하세요:

- [Intel GPU 소프트웨어 설치 가이드](https://dgpu-docs.intel.com/installation-guides/installing-omix.html)를 따릅니다.
- 필요한 드라이버 구성 요소가 이미 들어 있는 [Intel Compute Runtime 컨테이너](https://hub.docker.com/r/intel/compute-runtime)를 사용합니다. 자세한 내용은 [컨테이너 실행하기](https://hub.docker.com/r/intel/compute-runtime#running-the-container) 절을 참고하세요.

### pip 설치: Intel GPU (oneAPI)

필요한 GPU 드라이버를 설치했다면 다음 명령으로 oneAPI PJRT 휠과 플러그인 휠을 설치할 수 있습니다:

```bash
pip install --upgrade "jax[oneapi]"
```

이 명령은 필요한 소프트웨어 의존성을 모두 자동으로 설치합니다. 앞에서 설치한 GPU 드라이버 외에 별도의 수동 설정은 필요하지 않습니다.

```bash
python3 -c "import jax; print(jax.devices())"
```

설치가 올바르게 되었다면 사용할 수 있는 모든 oneAPI 장치가 출력됩니다(예: `[OneapiDevice(id=0), OneapiDevice(id=1), ...]`).

지원되는 플랫폼과 필요한 드라이버 버전은 [oneAPI JAX 릴리스 노트](https://github.com/Intel-tensorflow/jax/releases)를 참고하세요.

## Conda (커뮤니티 지원)

### Conda 설치

커뮤니티가 지원하는 `jax`의 Conda 빌드가 있습니다. `conda`로 설치하려면 다음을 실행하기만 하면 됩니다:

```bash
conda install jax -c conda-forge
```

NVIDIA GPU가 있는 머신에서 이 명령을 실행하면 CUDA가 활성화된 `jaxlib` 패키지가 설치됩니다.

설치하려는 jax 버전에 CUDA가 확실히 활성화되어 있도록 하려면 다음을 실행하세요:

```bash
conda install "jaxlib=*=*cuda*" jax -c conda-forge
```

JAX가 사용할 CUDA 릴리스를 직접 지정하거나 GPU가 없는 머신에 CUDA 빌드를 설치하려면 `conda-forge` 웹사이트의 [팁과 요령](https://conda-forge.org/docs/user/tipsandtricks.html#installing-cuda-enabled-packages-like-tensorflow-and-pytorch) 절에 있는 안내를 따르세요.

자세한 내용은 `conda-forge`의 [jaxlib](https://github.com/conda-forge/jaxlib-feedstock#installing-jaxlib) 및 [jax](https://github.com/conda-forge/jax-feedstock#installing-jax) 저장소를 참고하세요.


## JAX 나이틀리 설치

나이틀리(nightly) 릴리스는 빌드 시점의 JAX 메인 저장소 상태를 반영하며, 전체 테스트 스위트를 통과하지 못할 수도 있습니다.

JAX 릴리스를 설치하는 방법과 달리, 여기서는 JAX의 모든 패키지를 명령줄에 명시적으로 나열합니다. 그래야 더 새로운 버전이 있을 때 `pip`가 업그레이드합니다.

JAX는 나이틀리, 릴리스 후보(RC), 릴리스를 PyPI가 아닌 여러 [PEP 503](https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/) 인덱스에 게시합니다.

모든 JAX 패키지와 PyPI에서 미러링한 패키지는 `https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/` 인덱스에서 받을 수 있습니다. PyPI 패키지까지 미러링하므로 pip에서 --index (-i)를 설치 방법으로 사용해 나이틀리를 설치할 수 있습니다.

**참고:** 릴리스 직후 최신 나이틀리가 다시 빌드되기 전에는 `--pre`를 지정해도 통합 인덱스가 RC나 릴리스를 최신 버전으로 반환할 수 있습니다. 자동화나 테스트를 반드시 나이틀리로 수행해야 하거나 전체 인덱스를 사용할 수 없다면, 나이틀리 아티팩트만 들어 있는 추가 인덱스 `https://us-python.pkg.dev/ml-oss-artifacts-published/jax-public-nightly-artifacts-registry/simple/`을 사용하세요.

나이틀리 인덱스 URL은 직접 둘러볼 수도 있습니다. `--index` URL은 `pip`용 [PEP 503](https://peps.python.org/pep-0503/) 단순 저장소 인덱스이며, 패키지마다 하위 디렉터리가 있습니다. 예를 들어 사용 가능한 `jax` 패키지는 [https://us-python.pkg.dev/ml-oss-artifacts-published/jax-public-nightly-artifacts-registry/simple/jax](https://us-python.pkg.dev/ml-oss-artifacts-published/jax-public-nightly-artifacts-registry/simple/jax)에서, `jax-cuda12-pjrt` 패키지는 [https://us-python.pkg.dev/ml-oss-artifacts-published/jax-public-nightly-artifacts-registry/simple/jax-cuda12-pjrt](https://us-python.pkg.dev/ml-oss-artifacts-published/jax-public-nightly-artifacts-registry/simple/jax-cuda12-pjrt)에서, `jax-cuda13-pjrt` 패키지는 [https://us-python.pkg.dev/ml-oss-artifacts-published/jax-public-nightly-artifacts-registry/simple/jax-cuda13-pjrt](https://us-python.pkg.dev/ml-oss-artifacts-published/jax-public-nightly-artifacts-registry/simple/jax-cuda13-pjrt)에서 볼 수 있습니다.

- CPU 전용:

```bash
pip install -U --pre jax jaxlib -i https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/
```

- Google Cloud TPU:

```bash
pip install -U --pre jax jaxlib libtpu requests -i https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/ -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
```

- NVIDIA GPU (CUDA 13):

```bash
pip install -U --pre jax jaxlib "jax-cuda13-plugin[with-cuda]" jax-cuda13-pjrt -i https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/
```

- NVIDIA GPU (CUDA 12):

```bash
pip install -U --pre jax jaxlib "jax-cuda12-plugin[with-cuda]" jax-cuda12-pjrt -i https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/
```

(building-jax-from-source)=
## 소스에서 JAX 빌드하기

{ref}`building-from-source`를 참고하세요.

## 이전 버전의 `jaxlib` 휠 설치하기

Python 패키지 인덱스의 저장 공간 제한 때문에 JAX 팀은 http://pypi.org/project/jax 의 릴리스에서 오래된 `jaxlib` 휠을 주기적으로 삭제합니다. 삭제된 휠도 다음 URL을 통해 직접 설치할 수 있습니다. 예를 들면 다음과 같습니다:

```bash
# 휠 아카이브를 통해 CPU용 jaxlib을 설치합니다
pip install "jax[cpu]==0.3.25" -i https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/

# jaxlib 0.3.25 CPU 휠을 직접 설치합니다
pip install jaxlib==0.3.25 -i https://us-python.pkg.dev/ml-oss-artifacts-published/jax/simple/
```
특정한 이전 버전의 GPU 휠을 설치할 때는 반드시 `jax_cuda_releases.html` URL을 사용하세요. 예를 들면 다음과 같습니다
```bash
pip install jaxlib==0.3.25+cuda11.cudnn82 -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```
