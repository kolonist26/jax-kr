(building-from-source)=
# 소스에서 빌드하기

<!--* freshness: { reviewed: '2025-03-27' } *-->

먼저 JAX 소스 코드를 받습니다:

```
git clone https://github.com/jax-ml/jax
cd jax
```

JAX는 두 단계로 빌드합니다:

1. `jax`의 C++ 지원 라이브러리인 `jaxlib`을 빌드하거나 설치합니다.
2. `jax` Python 패키지를 설치합니다.

## `jaxlib` 빌드 또는 설치하기

### pip으로 `jaxlib` 설치하기

JAX의 Python 부분만 수정한다면 pip을 사용해 미리 빌드된 휠로 `jaxlib`을 설치하는 것이 좋습니다:

```
pip install jaxlib
```

pip 설치에 대한 전체 안내(GPU 및 TPU 지원 등)는 [JAX readme](https://github.com/jax-ml/jax#installation)를 참고하세요.

### 소스에서 `jaxlib` 빌드하기

```{warning}
대부분의 최신 컴파일러로 `jaxlib`을 소스에서 컴파일할 수 있겠지만, 빌드 테스트는 clang으로만 합니다. 다른 툴체인에 대한 지원을 개선하는 풀 리퀘스트는 환영하지만, 다른 컴파일러를 적극적으로 지원하지는 않습니다.
```

`jaxlib`을 소스에서 빌드하려면 다음 필수 항목도 설치해야 합니다:

- C++ 컴파일러:

  위 상자에서 언급했듯이 최신 버전의 clang을 사용하는 것이 가장 좋습니다(작성 시점에 테스트하는 버전은 18입니다). 다른 컴파일러(예: g++나 MSVC)도 동작할 수 있습니다.

  Ubuntu나 Debian에서는 [LLVM](https://apt.llvm.org/) 문서의 안내에 따라 clang의 최신 안정 버전을 설치할 수 있습니다.

  Mac에서 빌드한다면 XCode와 XCode 명령줄 도구가 설치되어 있는지 확인하세요.

  Windows에서 빌드하는 방법은 아래를 참고하세요.

- Python: 빌드 보조 스크립트를 실행하는 데 사용합니다. 시스템 Python은 빌드할 때 무시되므로 Python 의존성을 로컬에 설치할 필요는 없습니다. 자세한 내용은 [헤르메틱 Python 관리하기](#헤르메틱-python-관리하기)를 확인하세요.

CPU나 TPU용 `jaxlib`을 빌드하려면 다음을 실행합니다:

```
python build/build.py build --wheels=jaxlib --verbose
pip install dist/*.whl  # jaxlib을 설치합니다(XLA 포함)
```

현재 시스템에 설치된 것과 다른 버전의 Python용 휠을 빌드하려면 빌드 명령에 `--python_version` 플래그를 전달합니다:

```
python build/build.py build --wheels=jaxlib --python_version=3.12 --verbose
```

이 문서의 나머지 부분에서는 현재 시스템에 설치된 것과 같은 Python 버전용으로 빌드한다고 가정합니다. 다른 버전용으로 빌드해야 한다면 `python build/build.py`를 호출할 때마다 `--python_version=<py version>` 플래그를 추가하면 됩니다. `--python_version` 매개변수를 전달하든 하지 않든 Bazel 빌드는 항상 헤르메틱(hermetic) Python 설치본을 사용한다는 점에 유의하세요.

`jaxlib`과 CUDA 플러그인을 빌드하려면 다음을 실행합니다:
```
python build/build.py build --wheels=jaxlib,jax-cuda-plugin,jax-cuda-pjrt
```
그러면 휠 세 개(cuda가 없는 jaxlib, jax-cuda-plugin, jax-cuda-pjrt)가 생성됩니다. 기본적으로 모든 CUDA 컴파일 단계는 NVCC와 clang이 수행하지만, `--build_cuda_with_clang` 플래그를 사용해 clang만 사용하도록 제한할 수 있습니다.

설정 옵션은 `python build/build.py --help`에서 확인하세요. 여기서 `python`은 Python 3 인터프리터의 이름이어야 하며, 일부 시스템에서는 `python3`를 대신 사용해야 할 수 있습니다. 스크립트를 `python`으로 호출하더라도 Bazel은 항상 자체 헤르메틱 Python 인터프리터와 의존성을 사용합니다. 시스템 Python 인터프리터는 `build/build.py` 스크립트 자체를 처리하는 데만 쓰입니다. 휠은 기본적으로 현재 디렉터리의 `dist/` 하위 디렉터리에 저장됩니다.

*  v.0.4.32부터의 JAX 버전: 설정 옵션에서 원하는 CUDA 및 CUDNN 버전을 지정할 수 있습니다. Bazel이 이를 내려받아 타깃 의존성으로 사용합니다.

   특정 버전의 CUDA/CUDNN/NCCL 재배포판을 내려받으려면 `--cuda_version`과 `--cudnn_version` 플래그를 사용합니다:

   ```bash
   python build/build.py build --wheels=jax-cuda-plugin --cuda_version=12.3.2 \
   --cudnn_version=9.1.1 --nccl_version=2.28.9
   ```
   또는
   ```bash
   python build/build.py build --wheels=jax-cuda-pjrt --cuda_version=12.3.2 \
   --cudnn_version=9.1.1  --nccl_version=2.28.9
   ```

   이 매개변수들은 선택 사항입니다. 기본적으로 Bazel은 `.bazelrc`의 환경 변수 `HERMETIC_CUDA_VERSION`, `HERMETIC_CUDNN_VERSION`, `HERMETIC_NCCL_VERSION`에 각각 지정된 CUDA 및 CUDNN 재배포판 버전을 내려받습니다.

   로컬 파일 시스템에 있는 CUDA/CUDNN/NCCL 재배포판을 지정하려면 다음 명령을 사용합니다:

   ```bash
   python build/build.py build --wheels=jax-cuda-plugin \
   --bazel_options=--repo_env=LOCAL_CUDA_PATH="/foo/bar/nvidia/cuda" \
   --bazel_options=--repo_env=LOCAL_CUDNN_PATH="/foo/bar/nvidia/cudnn" \
   --bazel_options=--repo_env=LOCAL_NCCL_PATH="/foo/bar/nvidia/nccl"
   ```

   전체 안내는 [XLA 문서](https://github.com/google-ml-infra/rules_ml_toolchain/blob/main/gpu)를 참고하세요.

*  v.0.4.32 이전의 JAX 버전: CUDA와 CUDNN이 설치되어 있어야 하며, 설정 옵션으로 해당 경로를 제공해야 합니다.

### 수정한 XLA 저장소를 사용해 소스에서 jaxlib 빌드하기

JAX는 XLA에 의존하며, XLA의 소스 코드는 [XLA GitHub 저장소](https://github.com/openxla/xla)에 있습니다. 기본적으로 JAX는 버전을 고정한 XLA 저장소 사본을 사용하지만, JAX를 개발하다 보면 로컬에서 수정한 XLA 사본을 사용하고 싶을 때가 많습니다. 방법은 두 가지입니다:

- Bazel의 `override_module` 기능을 사용합니다. 다음과 같이 `build.py`에 명령줄 플래그로 전달할 수 있습니다:

  ```
  python build/build.py build --wheels=jaxlib --local_xla_path=/path/to/xla
  ```

- JAX 소스 트리 루트에 있는 `MODULE.bazel` 파일을 수정해 다른 XLA 아카이브를 가리키게 하거나 `local_path_override`를 사용합니다.

변경 사항을 XLA에 다시 기여하려면 XLA 저장소에 PR을 보내세요.

JAX가 고정해 사용하는 XLA 버전은 정기적으로 업데이트되며, 특히 `jaxlib`을 릴리스하기 전에는 매번 업데이트됩니다.

### Windows에서 소스로 `jaxlib`을 빌드할 때의 추가 참고 사항

참고: JAX는 Windows에서 CUDA를 지원하지 않습니다. CUDA를 사용하려면 WSL2를 사용하세요.

Windows에서는 [Visual Studio 설치](https://docs.microsoft.com/en-us/visualstudio/install/install-visual-studio?view=vs-2019) 안내에 따라 C++ 툴체인을 설정합니다. Visual Studio 2019 버전 16.5 이상이 필요합니다.

JAX 빌드는 심볼릭 링크를 사용하므로 [개발자 모드](https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development)를 활성화해야 합니다.

Python은 [Windows 설치 프로그램](https://www.python.org/downloads/)으로 설치할 수 있습니다. 원한다면 [Anaconda](https://docs.anaconda.com/anaconda/install/windows/)나 [Miniconda](https://docs.conda.io/en/latest/miniconda.html#windows-installers)로 Python 환경을 구성해도 됩니다.

Bazel의 일부 타깃은 스크립트 실행에 bash 유틸리티를 사용하므로 [MSYS2](https://www.msys2.org)가 필요합니다. 자세한 내용은 [Windows에 Bazel 설치하기](https://bazel.build/install/windows#install-compilers)를 참고하세요. 다음 패키지를 설치합니다:

```
pacman -S patch coreutils
```

coreutils를 설치하면 셸의 경로에 realpath 명령이 있어야 합니다.

모두 설치했으면 PowerShell을 열고 현재 세션의 경로에 MSYS2가 있는지 확인합니다. `bazel`, `patch`, `realpath`에 접근할 수 있는지도 확인합니다. 그리고 conda 환경을 활성화합니다.

```
python .\build\build.py build --wheels=jaxlib
```

디버그 정보를 포함해 빌드하려면 `--bazel_options='--copt=/Z7'` 플래그를 추가합니다.

### AMD GPU용 ROCM `jaxlib` 빌드에 대한 추가 참고 사항

ROCm을 지원하는 `jaxlib`을 빌드하는 자세한 방법은 공식 가이드를 참고하세요: [소스에서 ROCm JAX 빌드하기](https://github.com/jax-ml/jax/blob/main/build/rocm/README.md)

## 헤르메틱 Python 관리하기

JAX 빌드를 재현할 수 있고, 지원하는 모든 플랫폼(Linux, Windows, MacOS)에서 똑같이 동작하며, 로컬 시스템의 특성으로부터 제대로 격리되도록, Bazel로 실행하는 모든 빌드 및 테스트 명령에 헤르메틱 Python을 사용합니다([rules_python](https://github.com/bazelbuild/rules_python)이 제공하며, 자세한 내용은 [툴체인 등록](https://rules-python.readthedocs.io/en/latest/toolchains.html#bzlmod-toolchain-registration)을 참고하세요). 즉, 빌드할 때 시스템에 설치된 Python은 무시되고, Python 인터프리터 자체와 모든 Python 의존성을 bazel이 직접 관리합니다.

### Python 버전 지정하기

`build/build.py` 도구를 실행하면 헤르메틱 Python의 버전이 `build/build.py` 스크립트를 실행한 Python의 버전에 맞춰 자동으로 설정됩니다. 특정 버전을 명시적으로 선택하려면 도구에 `--python_version` 인자를 전달합니다:

```
python build/build.py build --python_version=3.12
```

내부적으로 헤르메틱 Python 버전은 `HERMETIC_PYTHON_VERSION` 환경 변수로 제어되며, `build/build.py`를 실행하면 이 변수가 자동으로 설정됩니다. bazel을 직접 실행한다면 다음 방법 중 하나로 이 변수를 명시적으로 설정해야 할 수 있습니다:

```
# `.bazelrc` 파일에 항목을 추가하거나
build --repo_env=HERMETIC_PYTHON_VERSION=3.12

# 또는 특정 빌드 명령에 직접 전달하거나
bazel build <target> --repo_env=HERMETIC_PYTHON_VERSION=3.12

# 또는 셸에서 환경 변수를 전역으로 설정합니다:
export HERMETIC_PYTHON_VERSION=3.12
```

실행할 때마다 `--python_version` 값만 바꾸면 같은 머신에서 여러 Python 버전에 대한 빌드와 테스트를 차례로 실행할 수 있습니다. 이전 빌드의 빌드 캐시 중 Python 버전에 의존하지 않는 부분은 모두 보존되어 이후 빌드에서 재사용됩니다.

### Python 의존성 지정하기

bazel로 빌드할 때 JAX의 모든 Python 의존성은 특정 버전으로 고정됩니다. 이는 빌드의 재현성을 보장하는 데 필요합니다. JAX 의존성의 전체 전이적 폐포에 대한 고정 버전과 그에 해당하는 해시는 `build/requirements_lock_<python version>.txt` 파일에 지정되어 있습니다(예: `Python 3.12`의 경우 `build/requirements_lock_3_12.txt`).

락 파일을 업데이트하려면 `build/requirements.in`에 원하는 직접 의존성 목록이 들어 있는지 확인한 다음, 아래 명령을 실행합니다(내부적으로 [pip-compile](https://pypi.org/project/pip-tools/)을 호출합니다):

```
python build/build.py requirements_update --python_version=3.12
```

더 세밀한 제어가 필요하다면 bazel 명령을 직접 실행해도 됩니다(두 명령은 동등합니다):

```
bazel run //build:requirements.update --repo_env=HERMETIC_PYTHON_VERSION=3.12
```

내부적으로는 여전히 `pip`과 `pip-compile` 도구를 사용하므로, 이 도구들이 지원하는 명령줄 인자와 기능은 대부분 Bazel requirements 업데이트 명령에서도 사용할 수 있습니다. 예를 들어 업데이트 도구가 사전 릴리스 버전도 고려하게 하려면 bazel 명령에 `--pre` 인자를 전달하면 됩니다:

```
bazel run //build:requirements.update --repo_env=HERMETIC_PYTHON_VERSION=3.12 -- --pre
```

### 로컬 휠을 의존성으로 지정하기

기본적으로 빌드는 저장소 루트의 `dist` 디렉터리에서 로컬 `.whl` 파일을 찾아 의존성 목록에 포함합니다. 휠이 특정 Python 버전용이라면 선택한 Python 버전과 일치하는 휠만 포함됩니다.

로컬 휠을 찾고 선택하는 로직은 `MODULE.bazel`에서 `pip.parse()`의 `local_wheels` 인자로 설정합니다.

필요하다면 로컬 휠 자동 검색 메커니즘을 거치지 않고 로컬 `.whl` 파일에 수동으로 의존할 수도 있습니다. 예를 들어 새로 빌드한 jaxlib 휠에 의존하려면 `build/requirements.in`에 휠의 경로를 추가하고, 선택한 Python 버전에 대해 requirements 업데이트 명령을 다시 실행하면 됩니다. 예를 들면 다음과 같습니다:

```
echo -e "\n$(realpath jaxlib-0.4.27.dev20240416-cp312-cp312-manylinux_2_27_x86_64.whl)" >> build/requirements.in
python build/build.py requirements_update --python_version=3.12
```

### 나이틀리 휠을 의존성으로 지정하기

불안정할 수 있는 최신 Python 의존성으로 빌드하고 테스트할 수 있도록, 의존성 업데이트 명령의 특별한 버전을 다음과 같이 제공합니다:

```
python build/build.py requirements_update --python_version=3.12 --nightly_update
```

`bazel`을 직접 실행한다면 다음과 같이 합니다(두 명령은 동등합니다):

```
bazel run //build:requirements_nightly.update --repo_env=HERMETIC_PYTHON_VERSION=3.12
```

일반 업데이트 도구와 다른 점은 기본적으로 사전 릴리스, 개발, 나이틀리 패키지를 허용하고, https://pypi.anaconda.org/scientific-python-nightly-wheels/simple 을 추가 인덱스 URL로 검색하며, 결과 requirements 락 파일에 해시를 넣지 않는다는 것입니다.

### 헤르메틱 Python 커스터마이즈하기(고급 사용법)

현재 지원되는 모든 Python 버전을 별도 설정 없이 지원하므로, 워크플로에 아주 특별한 요구 사항(예: 직접 만든 커스텀 Python 인터프리터를 사용해야 하는 경우)이 없다면 이 섹션은 통째로 건너뛰어도 됩니다.

요약하면, 표준적이지 않은 Python 워크플로를 사용하더라도 헤르메틱 Python 설정에서 상당한 유연성을 얻을 수 있습니다. 개념적으로 헤르메틱이 아닌 경우와의 차이는 한 가지뿐입니다. 설치가 아니라 파일을 기준으로 생각해야 한다는 점입니다(즉, 시스템에 어떤 파일을 설치해야 하는지가 아니라 빌드가 실제로 어떤 파일에 의존하는지를 생각합니다). 나머지는 거의 같습니다.

실제로 헤르메틱이든 아니든 Python 환경을 완전히 제어하려면 다음 세 가지를 할 수 있어야 합니다:

1) 어떤 Python 인터프리터를 사용할지 지정합니다(즉, 실제 `python` 또는 `python3` 바이너리와 같은 폴더에 함께 들어 있는 라이브러리를 고릅니다).
2) Python 의존성 목록(예: `numpy`)과 실제 버전을 지정합니다.
3) 목록에서 의존성을 쉽게 추가, 제거, 업데이트할 수 있어야 합니다. 각 의존성 자체도 커스텀(예: 직접 빌드한 것)일 수 있습니다.

헤르메틱이 아닌 Python 환경에서 위 단계를 모두 수행하는 방법은 이미 알고 있을 것입니다. 헤르메틱 환경에서는 (설치가 아니라 파일을 기준으로 접근해) 같은 일을 다음과 같이 합니다:

1) Python을 설치하는 대신 `tar`나 `zip` 파일로 된 Python 인터프리터를 구합니다. 상황에 따라 이미 있는 여러 배포판 중 하나(예: [python-build-standalone](https://github.com/indygreg/python-build-standalone/releases))를 가져오거나, 직접 빌드해서 아카이브로 묶을 수 있습니다(공식 [빌드 안내](https://devguide.python.org/getting-started/setup-building/#compile-and-build)를 따르면 됩니다). 예를 들어 Linux에서는 다음과 같습니다:
   ```
   ./configure --prefix python
   make -j12
   make altinstall
   tar -czpf my_python.tgz python
   ```
   tarball이 준비되면 `MODULE.bazel`에서 `python.override()`와 `python.single_version_platform_override()`를 사용해 툴체인을 설정합니다:
   ```starlark
   python.override(minor_mapping = {"3.14": "3.14.3"})
   python.single_version_platform_override(
       platform = "x86_64-unknown-linux-gnu",
       python_version = "3.14.3",
       urls = ["https://remote/url/to/my_python.tgz"],  # 또는 ["file:///local/path/to/my_python.tgz"]
       sha256 = "<file's_sha256_sum>",
       strip_prefix = "python",
   )
   ```

2) `pip install`을 하는 대신 의존성의 전체 전이적 폐포를 담은 `requirements_lock.txt` 파일을 만듭니다. 이 저장소에 이미 들어 있는 기존 파일을 사용해도 됩니다(커스텀 Python 버전에서 동작하는 경우). 만드는 방법에 특별한 지침은 없습니다. 이 문서의 [Python 의존성 지정하기](#python-의존성-지정하기)에서 권장하는 단계를 따라도 되고, pip-compile을 직접 호출하거나(락 파일은 헤르메틱이어야 하지만, 원한다면 언제든 헤르메틱이 아닌 Python에서 생성해도 됩니다) 수동으로 만들어도 됩니다(락 파일에서 해시는 선택 사항입니다).


3) 의존성 목록을 업데이트하거나 커스터마이즈해야 한다면, 다시 [Python 의존성 지정하기](#python-의존성-지정하기) 안내에 따라 `requirements_lock.txt`를 업데이트하거나, pip-compile을 직접 호출하거나, 수동으로 수정하면 됩니다. 사용하고 싶은 커스텀 패키지가 있다면 락 파일에서 해당 `.whl` 파일을 직접 가리키면 됩니다(설치가 아니라 파일을 기준으로 작업한다는 점을 기억하세요. `requirements.txt`와 `requirements_lock.txt` 파일은 로컬 휠 참조를 지원합니다). `requirements_lock.txt`가 이미 `MODULE.bazel`에 설정되어 있다면 더 할 일은 없습니다. 그렇지 않다면 다음과 같이 커스텀 파일을 지정할 수 있습니다:
   ```
   --repo_env=HERMETIC_REQUIREMENTS_LOCK="/absolute/path/to/custom_requirements_lock.txt"
   ```
   `HERMETIC_REQUIREMENTS_LOCK`을 사용하면 이 파일이 의존성 목록을 완전히 제어하며, 간섭하지 않도록 [로컬 휠을 의존성으로 지정하기](#로컬-휠을-의존성으로-지정하기)에서 설명한 로컬 휠 자동 해석 로직은 비활성화된다는 점에 유의하세요.

이것이 전부입니다. 요약하면, Python 인터프리터가 들어 있는 아카이브와 의존성의 전체 전이적 폐포를 담은 requirements_lock.txt 파일이 있으면 Python 환경을 완전히 제어할 수 있습니다.

#### 커스텀 헤르메틱 Python 예제

이 저장소에 이미 들어 있는 기본 `requirements_lock_3_13.txt`를 사용하면서 인터넷에서 받은 커스텀 `Python 3.13`으로 빌드하기(즉, 인터프리터는 커스텀이고 의존성은 기본값):

`MODULE.bazel`에 다음을 추가합니다:
```starlark
python.override(minor_mapping = {"3.13": "3.13.0"})
python.single_version_platform_override(
    platform = "x86_64-unknown-linux-gnu",
    python_version = "3.13.0",
    urls = ["https://github.com/indygreg/python-build-standalone/releases/download/20241016/cpython-3.13.0+20241016-x86_64-unknown-linux-gnu-install_only.tar.gz"],
    sha256 = "2c8cb15c6a2caadaa98af51df6fe78a8155b8471cb3dd7b9836038e0d3657fb4",
    strip_prefix = "python",
)
```
그런 다음 다음과 같이 빌드합니다:
```
bazel build <target> --repo_env=HERMETIC_PYTHON_VERSION=3.13
```

로컬 파일 시스템의 커스텀 Python 3.13으로 빌드하기:

`MODULE.bazel`에 다음을 추가합니다:
```starlark
python.override(minor_mapping = {"3.13": "3.13.0"})
python.single_version_platform_override(
    platform = "x86_64-unknown-linux-gnu",
    python_version = "3.13.0",
    urls = ["file:///path/to/cpython.tar.gz"],
    sha256 = "<sha256_sum>",
    strip_prefix = "prefix/to/strip/in/cython/tar/gz/archive",
)
```
그런 다음 다음과 같이 테스트합니다:
```
bazel test <target> --repo_env=HERMETIC_PYTHON_VERSION=3.13
```

기본 Python 인터프리터로 충분하고 커스텀 의존성만 필요한 경우:
```
bazel test <target> \
  --repo_env=HERMETIC_PYTHON_VERSION=3.13 \
  --repo_env=HERMETIC_REQUIREMENTS_LOCK="/absolute/path/to/build:custom_requirements_lock.txt"
```

## `jax` 설치하기

`jaxlib`을 설치했으면 다음을 실행해 `jax`를 설치할 수 있습니다:

```
pip install -e .  # jax를 설치합니다
```

GitHub의 최신 버전으로 업그레이드하려면 JAX 저장소 루트에서 `git pull`을 실행하고, 필요하면 `build.py`를 실행해 다시 빌드하거나 `jaxlib`을 업그레이드하세요. `pip install -e`가 site-packages에서 저장소로 연결되는 심볼릭 링크를 설정하므로 `jax`를 다시 설치할 필요는 없습니다.

(running-tests)=

## 테스트 실행하기

JAX 테스트를 실행하는 방법은 Bazel을 사용하는 것과 pytest를 사용하는 것, 두 가지를 지원합니다.

### Bazel 사용하기

먼저 `--configure_only` 플래그를 사용해 JAX 빌드를 설정합니다. CPU 테스트에는 `--wheel_list=jaxlib`을, GPU 테스트에는 CUDA/ROCM을 전달합니다:

```
python build/build.py build --wheels=jaxlib --configure_only
python build/build.py build --wheels=jax-cuda-plugin --configure_only
python build/build.py build --wheels=jax-rocm-plugin --configure_only
```

`build.py`에 추가 옵션을 전달해 빌드를 설정할 수 있습니다. 자세한 내용은 `jaxlib` 빌드 문서를 참고하세요.

기본적으로 Bazel 빌드는 소스에서 빌드한 `jaxlib`을 사용해 JAX 테스트를 실행합니다. JAX 테스트를 실행하려면 다음을 실행합니다:

```
bazel test //tests:cpu_tests //tests:backend_independent_tests
```

필요한 하드웨어가 있다면 `//tests:gpu_tests`와 `//tests:tpu_tests`도 사용할 수 있습니다.

`gpu` 테스트를 실행하려면 `cuda`를 설정해야 합니다:
```
python build/build.py build --wheels=jaxlib,jax-cuda-plugin,jax-cuda-pjrt --configure_only
```

`jaxlib`을 빌드하지 않고 미리 설치된 것을 사용하려면, 먼저 헤르메틱 Python에서 사용할 수 있게 만들어야 합니다. 헤르메틱 Python 안에 특정 버전의 `jaxlib`을 설치하려면 다음을 실행합니다(`jaxlib >= 0.4.26`을 예로 듭니다):

```
echo -e "\njaxlib >= 0.4.26" >> build/requirements.in
python build/build.py requirements_update
```

로컬 휠에서 `jaxlib`을 설치하려면 다음과 같이 합니다(Python 3.12라고 가정합니다):

```
echo -e "\n$(realpath jaxlib-0.4.26-cp312-cp312-manylinux_2_27_x86_64.whl)" >> build/requirements.in
python build/build.py requirements_update --python_version=3.12
```

`jaxlib`을 헤르메틱하게 설치했으면 다음을 실행합니다:

```
bazel test --//jax:build_jaxlib=false //tests:cpu_tests //tests:backend_independent_tests
```

여러 테스트 동작을 환경 변수로 제어할 수 있습니다(아래 참고). Bazel에 `--test_env=FLAG=value` 플래그를 사용하면 JAX 테스트에 환경 변수를 전달할 수 있습니다.

일부 JAX 테스트는 다중 가속기(즉, GPU, TPU)용입니다. JAX가 이미 설치되어 있다면 다음과 같이 GPU 테스트를 실행할 수 있습니다:

```
bazel test //tests:gpu_tests --local_test_jobs=4 --test_tag_filters=multiaccelerator --//jax:build_jaxlib=false --test_env=XLA_PYTHON_CLIENT_ALLOCATOR=platform
```

단일 가속기 테스트는 여러 가속기에서 병렬로 실행해 속도를 높일 수 있습니다. 이렇게 하면 가속기마다 여러 테스트가 동시에 실행됩니다. GPU에서는 다음과 같이 합니다:

```
NB_GPUS=2
JOBS_PER_ACC=4
J=$((NB_GPUS * JOBS_PER_ACC))
MULTI_GPU="--run_under $PWD/build/parallel_accelerator_execute.sh --test_env=JAX_ACCELERATOR_COUNT=${NB_GPUS} --test_env=JAX_TESTS_PER_ACCELERATOR=${JOBS_PER_ACC} --local_test_jobs=$J"
bazel test //tests:gpu_tests //tests:backend_independent_tests --test_env=XLA_PYTHON_CLIENT_PREALLOCATE=false --test_tag_filters=-multiaccelerator $MULTI_GPU
```

### `pytest` 사용하기
먼저 `pip install -r build/test-requirements.txt`를 실행해 의존성을 설치합니다.

`pytest`로 모든 JAX 테스트를 실행할 때는 테스트를 병렬로 실행할 수 있는 `pytest-xdist`를 사용하는 것이 좋습니다. 이 패키지는 `pip install -r build/test-requirements.txt` 명령을 실행하면 함께 설치됩니다.

저장소 루트 디렉터리에서 다음을 실행합니다:

```
pytest -n auto tests
```

### 테스트 동작 제어하기

JAX는 테스트 케이스를 조합 방식으로 생성합니다. 각 테스트에서 생성하고 검사할 케이스 수(기본값 10)는 `JAX_NUM_GENERATED_CASES` 환경 변수로 제어할 수 있습니다. 자동화된 테스트는 현재 기본적으로 25를 사용합니다.

예를 들어 다음과 같이 쓸 수 있습니다.

```
# Bazel
bazel test //tests/... --test_env=JAX_NUM_GENERATED_CASES=25`
```

또는

```
# pytest
JAX_NUM_GENERATED_CASES=25 pytest -n auto tests
```

자동화된 테스트는 기본 float과 int를 64비트로 설정한 상태(`JAX_ENABLE_X64`)에서도 테스트를 실행합니다:

```
JAX_ENABLE_X64=1 JAX_NUM_GENERATED_CASES=25 pytest -n auto tests
```

[pytest](https://docs.pytest.org/en/latest/usage.html#specifying-tests-selecting-tests)에 내장된 선택 메커니즘을 사용해 더 구체적인 테스트 집합을 실행할 수 있습니다. 또는 특정 테스트 파일을 직접 실행해 실행 중인 케이스에 대한 더 자세한 정보를 볼 수도 있습니다:

```
JAX_NUM_GENERATED_CASES=5 python tests/lax_numpy_test.py
```

환경 변수 JAX_SKIP_SLOW_TESTS=1을 전달하면 느린 것으로 알려진 일부 테스트를 건너뛸 수 있습니다.

테스트 파일에서 실행할 특정 테스트 집합을 지정하려면 `--test_targets` 플래그로 문자열이나 정규 표현식을 전달합니다. 예를 들어 `jax.numpy.pad`의 모든 테스트는 다음과 같이 실행할 수 있습니다:

```
python tests/lax_numpy_test.py --test_targets="testPad"
```

Colab 노트북은 문서 빌드 과정에서 오류가 없는지 테스트합니다.

### Hypothesis 테스트

일부 테스트는 [hypothesis](https://hypothesis.readthedocs.io/en/latest)를 사용합니다. 일반적으로 hypothesis는 여러 예제 입력으로 테스트하며, 테스트가 실패하면 여전히 실패를 일으키는 더 작은 예제를 찾으려고 합니다. 테스트 실패 메시지에서 아래와 같은 줄을 찾아, 메시지에 나온 데코레이터를 추가하세요:
```
You can reproduce this example by temporarily adding @reproduce_failure('6.97.4', b'AXicY2DAAAAAEwAB') as a decorator on your test case
```

대화형으로 개발할 때는 환경 변수 `JAX_HYPOTHESIS_PROFILE=interactive`(또는 이에 해당하는 플래그 `--jax_hypothesis_profile=interactive`)를 설정해 예제 수를 1로 줄이고 예제 최소화 단계를 건너뛸 수 있습니다.

### Doctest

JAX는 문서 안의 코드 예제를 테스트하기 위해 pytest를 doctest 모드로 사용합니다. doctest를 실행하는 최신 명령은 [`ci-build.yaml`](https://github.com/jax-ml/jax/blob/main/.github/workflows/ci-build.yaml)에서 확인할 수 있습니다. 예를 들어 다음을 실행할 수 있습니다:

```
JAX_TRACEBACK_FILTERING=off XLA_FLAGS=--xla_force_host_platform_device_count=8 pytest -n auto --tb=short --doctest-glob='*.md' --doctest-glob='*.rst' docs --doctest-continue-on-failure --ignore=docs/multi_process.md
```

또한 함수 docstring의 코드 예제가 올바르게 실행되는지 확인하기 위해 pytest를 `doctest-modules` 모드로도 실행합니다. 로컬에서는 예를 들어 다음과 같이 실행할 수 있습니다:

```
JAX_TRACEBACK_FILTERING=off XLA_FLAGS=--xla_force_host_platform_device_count=8 pytest --doctest-modules jax/_src/numpy/lax_numpy.py
```


## 타입 검사

타입 힌트 검사에는 `pyrefly`를 사용합니다. github CI 검사와 같은 설정으로 `pyrefly`를 실행하려면 [pre-commit](https://pre-commit.com/) 프레임워크를 사용하면 됩니다:

```
pip install pre-commit
pre-commit run pyrefly-check --all-files
```

## 린트

JAX는 코드 품질을 유지하기 위해 [ruff](https://docs.astral.sh/ruff/) 린터를 사용합니다. github CI 검사와 같은 설정으로 `ruff`를 실행하려면 [pre-commit](https://pre-commit.com/) 프레임워크를 사용하면 됩니다:

```
pip install pre-commit
pre-commit run ruff --all-files
```

## 문서 업데이트하기

문서를 다시 빌드하려면 몇 가지 패키지를 설치합니다:

```
pip install -r docs/requirements.txt
```

그런 다음 다음을 실행합니다:

```
sphinx-build -b html docs docs/build/html -j auto
```

문서 소스에 있는 노트북을 많이 실행하므로 시간이 오래 걸릴 수 있습니다. 노트북을 실행하지 않고 문서를 빌드하고 싶다면 다음을 실행합니다:

```
sphinx-build -b html -D nb_execution_mode=off docs docs/build/html -j auto
```

그러면 `docs/build/html/index.html`에서 생성된 문서를 볼 수 있습니다.

`-j auto` 옵션은 빌드의 병렬성을 제어합니다. `auto` 자리에 숫자를 넣어 사용할 CPU 코어 수를 지정할 수 있습니다.

(update-notebooks)=

### 노트북 업데이트하기

[jupytext](https://jupytext.readthedocs.io/)를 사용해 `docs/notebooks`에 있는 노트북을 동기화된 두 벌로 유지합니다. 하나는 `ipynb` 형식이고 다른 하나는 `md` 형식입니다. 전자는 Colab에서 바로 열어 실행할 수 있다는 장점이 있고, 후자는 버전 관리에서 변경 내용을 훨씬 쉽게 추적할 수 있다는 장점이 있습니다.

#### `ipynb` 편집하기

코드와 출력을 크게 바꾸는 대규모 수정은 Jupyter나 Colab에서 노트북을 편집하는 것이 가장 쉽습니다. Colab 인터페이스에서 노트북을 편집하려면 <http://colab.research.google.com>을 열고 로컬 저장소에서 `Upload`합니다.
필요한 만큼 수정한 다음 `Run all cells`를 실행하고 `Download ipynb`를 선택합니다. 위에서 설명한 대로 `sphinx-build`를 사용해 제대로 실행되는지 테스트하는 것이 좋습니다.

#### `md` 편집하기

노트북의 글을 조금만 수정한다면 텍스트 편집기로 `.md` 버전을 편집하는 것이 가장 쉽습니다.

#### 노트북 동기화하기

노트북의 ipynb 버전이나 md 버전을 편집한 뒤에는, [jupytext](https://jupytext.readthedocs.io/)를 사용해 업데이트한 노트북에 `jupytext --sync`를 실행하면 두 버전을 동기화할 수 있습니다. 예를 들면 다음과 같습니다:

```
pip install jupytext==1.16.4
jupytext --sync docs/notebooks/thinking_in_jax.ipynb
```

jupytext 버전은 [.pre-commit-config.yaml](https://github.com/jax-ml/jax/blob/main/.pre-commit-config.yaml)에 지정된 버전과 일치해야 합니다.

markdown 파일과 ipynb 파일이 제대로 동기화되었는지 확인하려면, [pre-commit](https://pre-commit.com/) 프레임워크를 사용해 github CI와 같은 검사를 수행할 수 있습니다:

```
pip install pre-commit
pre-commit run jupytext --all-files
```

#### 새 노트북 만들기

문서에 새 노트북을 추가하면서 여기서 설명한 `jupytext --sync` 명령을 사용하고 싶다면, 다음 명령으로 노트북에 jupytext를 설정할 수 있습니다:

```
jupytext --set-formats ipynb,md:myst path/to/the/notebook.ipynb
```

이 명령은 노트북 파일에 원하는 형식을 지정하는 `"jupytext"` 메타데이터 필드를 추가하며, `jupytext --sync` 명령은 호출될 때 이 필드를 인식합니다.

#### Sphinx 빌드에 포함되는 노트북

일부 노트북은 제출 전 검사와 [Read the docs](https://docs.jax.dev/en/latest) 빌드 과정에서 자동으로 빌드됩니다. 셀에서 오류가 발생하면 빌드가 실패합니다. 의도한 오류라면 오류를 잡거나 셀에 `raises-exceptions` 메타데이터를 태그로 붙이면 됩니다([예제 PR](https://github.com/jax-ml/jax/pull/2402/files)). 이 메타데이터는 `.ipynb` 파일에 직접 추가해야 합니다. 다른 사람이 노트북을 다시 저장해도 이 메타데이터는 보존됩니다.

계산이 오래 걸리는 등의 이유로 일부 노트북은 빌드에서 제외합니다. [conf.py](https://github.com/jax-ml/jax/blob/main/docs/conf.py)의 `exclude_patterns`를 참고하세요.

### `readthedocs.io`에서의 문서 빌드

JAX의 자동 생성 문서는 <https://docs.jax.dev/>에 있습니다.

문서 빌드는 프로젝트 전체에 대해 [readthedocs JAX 설정](https://readthedocs.org/dashboard/jax)으로 제어됩니다. 현재 설정에서는 GitHub `main` 브랜치에 코드가 푸시되면 바로 문서 빌드가 시작됩니다. 각 코드 버전의 빌드 과정은 `.readthedocs.yml`과 `docs/conf.py` 설정 파일을 따릅니다.

자동으로 실행된 각 문서 빌드의 [문서 빌드 로그](https://readthedocs.org/projects/jax/builds/)를 확인할 수 있습니다.

Readthedocs에서 문서가 생성되는지 테스트하고 싶다면 PR에 "documentation" GitHub 라벨을 추가하면 됩니다. 그러면 "docs/readthedocs.org:jax" GitHub 검사의 링크에서 문서를 볼 수 있습니다.

로컬에서 테스트할 때는 Readthedocs 로그에서 본 명령을 새 디렉터리에서 그대로 실행해 성공했습니다:

```
mkvirtualenv jax-docs  # 새 virtualenv
mkdir jax-docs  # 새 디렉터리
cd jax-docs
git clone --no-single-branch --depth 50 https://github.com/jax-ml/jax
cd jax
git checkout --force origin/test-docs
git clean -d -f -f
workon jax-docs

python -m pip install --upgrade --no-cache-dir pip
python -m pip install --upgrade --no-cache-dir -I Pygments==2.3.1 setuptools==41.0.1 docutils==0.14 mock==1.0.1 pillow==5.4.1 alabaster>=0.7,<0.8,!=0.7.5 commonmark==0.8.1 recommonmark==0.5.0 'sphinx<2' 'sphinx-rtd-theme<0.5' 'readthedocs-sphinx-ext<1.1'
python -m pip install --exists-action=w --no-cache-dir -r docs/requirements.txt
cd docs
python `which sphinx-build` -T -E -b html -d _build/doctrees-readthedocs -D language=en . _build/html
```
