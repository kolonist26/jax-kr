# Jax와 Jaxlib의 버전 관리

## `jax`와 `jaxlib`은 왜 별도의 패키지인가요?

JAX는 별개의 Python 휠 두 개로 배포됩니다. 하나는 순수 Python 휠인 `jax`이고, 다른 하나는 대부분 C++로 이루어진 휠로 다음과 같은 라이브러리를 담고 있는 `jaxlib`입니다:
* XLA
* XLA가 사용하는 LLVM의 일부
* StableHLO Python 바인딩 같은 MLIR 인프라
* 빠른 JIT과 PyTree 조작을 위한 JAX 전용 C++ 라이브러리

`jax`와 `jaxlib` 패키지를 따로 배포하면 C++ 코드를 빌드하거나 C++ 툴체인을 설치하지 않고도 JAX의 Python 부분을 쉽게 작업할 수 있습니다. `jaxlib`은 많은 사용자가 쉽게 빌드하기 어려운 큰 라이브러리이지만, JAX에 대한 대부분의 변경은 Python 코드만 건드립니다. Python 부분을 C++ 부분과 독립적으로 업데이트할 수 있게 하면 Python 변경의 개발 속도가 빨라집니다.

또한 `jaxlib`은 빌드 비용이 적지 않지만, CPU 자원이 넉넉하지 않은 환경, 예를 들어 GitHub Actions나 노트북 컴퓨터에서도 JAX 테스트를 실행하며 반복적으로 개발할 수 있어야 합니다. 많은 CI 빌드는 PR마다 JAX의 C++ 부분을 다시 빌드하는 대신 미리 빌드된 `jaxlib`을 그대로 사용합니다.

앞으로 보겠지만 `jax`와 `jaxlib`을 따로 배포하는 데에는 대가가 따릅니다. `jaxlib`을 변경할 때 하위 호환되는 API를 유지해야 한다는 점입니다. 하지만 전체적으로 보면, C++ 변경이 조금 더 어려워지더라도 Python 변경을 쉽게 만드는 편이 낫다고 판단합니다.


## `jax`와 `jaxlib`의 버전은 어떻게 매기나요?

요약: `jax`와 `jaxlib`은 JAX 소스 트리에서 같은 버전 번호를 공유하지만 별개의 Python 패키지로 릴리스됩니다. 설치된 상태에서 `jax` 패키지의 버전은 `jaxlib`의 버전보다 크거나 같아야 하고, `jaxlib`의 버전은 `jax`가 지정한 최소 `jaxlib` 버전보다 크거나 같아야 합니다.

`jax`와 `jaxlib` 릴리스에는 모두 `x.y.z` 형식의 번호가 붙습니다. 여기서 `x`는 메이저 버전, `y`는 마이너 버전, `z`는 선택적인 패치 릴리스입니다. 버전 번호는 [PEP 440](https://www.python.org/dev/peps/pep-0440/)을 따라야 합니다. 버전 번호는 정수 튜플을 사전식으로 비교합니다.

각 `jax` 릴리스에는 연관된 최소 `jaxlib` 버전 `mx.my.mz`가 있습니다. `jax` 버전 `x.y.z`의 최소 `jaxlib` 버전은 `x.y.z`보다 클 수 없습니다.

`jax` 버전 `x.y.z`와 `jaxlib` 버전 `lx.ly.lz`가 호환되려면 다음 조건이 성립해야 합니다:

* jaxlib 버전(`lx.ly.lz`)은 최소 jaxlib 버전(`mx.my.mz`)보다 크거나 같아야 합니다.
* jax 버전(`x.y.z`)은 jaxlib 버전(`lx.ly.lz`)보다 크거나 같아야 합니다.

이 제약에서 다음과 같은 릴리스 규칙이 나옵니다:
* `jax`는 `jaxlib`을 업데이트하지 않고 언제든지 단독으로 릴리스할 수 있습니다.
* 새로운 `jaxlib`을 릴리스하면 `jax`도 동시에 릴리스해야 합니다.

이러한 [버전 제약](https://github.com/jax-ml/jax/blob/main/jax/version.py)은 현재 Python 패키지 버전 제약으로 표현되는 대신 임포트 시점에 `jax`가 검사합니다. `jax`가 `pip` 패키지 버전 제약을 사용하지 않고 런타임에 `jaxlib` 버전을 검사하는 이유는, 다양한 하드웨어 및 소프트웨어 버전(예: GPU, TPU 등)을 위해 [별도의 `jaxlib` 휠을 제공](https://github.com/jax-ml/jax#installation)하기 때문입니다. 어떤 사용자에게 무엇이 올바른 선택인지 알 수 없으므로, `pip`이 `jaxlib` 패키지를 자동으로 설치하지 않게 하려는 것입니다.

앞으로는 `jaxlib`에서 하드웨어별 부분을 별도의 플러그인으로 분리하고자 하며, 그때가 되면 최소 버전을 Python 패키지 의존성으로 표현할 수 있을 것입니다. 지금은 `jax[cuda]`처럼 호환되는 jaxlib 버전을 설치하는 플랫폼별 추가 요구 사항(extra)을 제공합니다.

## `jaxlib`의 API를 안전하게 변경하려면 어떻게 해야 하나요?

* 최소 `jaxlib` 버전을 호환되는 버전으로 올리기만 하면, `jax`는 언제든지 이전 `jaxlib` 릴리스와의 호환성을 버릴 수 있습니다. 하지만 아직 릴리스되지 않은 `jax` 버전이라 하더라도 최소 `jaxlib`은 반드시 릴리스된 버전이어야 한다는 점에 유의하세요! 그래야 CI 빌드에서 릴리스된 `jaxlib` 휠을 사용할 수 있고, Python 개발자가 `jaxlib`을 빌드할 필요 없이 HEAD의 `jax`를 작업할 수 있습니다.

  예를 들어 `jax` Python 코드에서 오래된 하위 호환성 경로를 제거하려면, 최소 jaxlib 버전을 올린 다음 호환성 경로를 삭제하면 됩니다.

* `jaxlib`은 자신의 릴리스 버전 번호보다 낮은 이전 `jax` 릴리스와의 호환성을 버릴 수 있습니다. `jax`가 강제하는 버전 제약이 호환되지 않는 `jaxlib`의 사용을 막아 줍니다.

  예를 들어 `jaxlib`에서 이전 `jax` 버전이 사용하던 Python 바인딩 API를 없애려면 `jaxlib`의 마이너 또는 메이저 버전 번호를 올려야 합니다.

* 가능하면 `jaxlib`은 하위 호환되는 방식으로 변경해야 합니다.

  일반적으로 `jaxlib`은 `jax`가 최소 버전 이상의 모든 `jaxlib`과 호환되어야 한다는 규칙을 지키는 한 API를 자유롭게 변경할 수 있습니다. 이는 `jax`가 항상 적어도 두 가지 `jaxlib` 버전, 즉 마지막 릴리스와 사실상 다음 릴리스인 트리 최신(tip-of-tree) 버전과 호환되어야 한다는 뜻입니다. 호환성을 유지하면 이 일이 더 쉬워지지만, `jax`에서 버전을 검사하는 방법으로 호환되지 않는 변경을 할 수도 있습니다. 아래를 참고하세요.

  예를 들어 `jaxlib`에 새로운 함수를 추가하는 것은 보통 안전하지만, 현재 `jax`가 여전히 사용하고 있는 기존 함수를 제거하거나 그 시그니처를 변경하는 것은 안전하지 않습니다. `jax`에 대한 변경은 최소 버전보다 높은 것부터 HEAD까지의 모든 `jaxlib` 릴리스에서 동작하거나, 적어도 문제없이 기능이 저하되어야(degrade gracefully) 합니다.


여기서 설명한 호환성 규칙은 *릴리스된* `jax`와 `jaxlib` 버전에만 적용된다는 점에 유의하세요. 릴리스되지 않은 버전에는 적용되지 않습니다. 즉, `jaxlib`에 어떤 API를 도입했다가 제거하더라도, 그 API가 릴리스된 적이 없거나 릴리스된 `jax` 버전 중에 이를 사용하는 것이 없다면 괜찮습니다.

## `jaxlib` 소스는 어떻게 구성되어 있나요?

`jaxlib`은 두 개의 주요 저장소, 즉 [메인 JAX 저장소의 `jaxlib/` 하위 디렉터리](https://github.com/jax-ml/jax/tree/main/jaxlib)와 [XLA 저장소 안에 있는 XLA 소스 트리](https://github.com/openxla/xla)에 나뉘어 있습니다. XLA 안에 있는 JAX 전용 부분은 주로 [`xla/python` 하위 디렉터리](https://github.com/openxla/xla/tree/main/xla/python)에 있습니다.


Python 바인딩과 런타임 구성 요소 같은 JAX의 C++ 부분이 XLA 트리 안에 있는 데에는 역사적인 이유와 기술적인 이유가 모두 있습니다.

역사적인 이유는 `xla/python` 바인딩이 원래 다른 프레임워크와도 공유할 수 있는 범용 Python 바인딩으로 구상되었다는 것입니다. 실제로는 이 점이 점점 들어맞지 않게 되었습니다. `xla/python`에는 JAX 전용 부분이 여럿 포함되어 있고, 앞으로 더 많이 포함될 가능성이 높습니다. 따라서 `xla/python`은 그냥 JAX의 일부라고 생각하는 편이 가장 좋을 것입니다.

기술적인 이유는 XLA C++ API가 안정적이지 않다는 것입니다. XLA:Python 바인딩을 XLA 트리에 두면 그 C++ 구현을 XLA의 C++ API와 함께 원자적으로 업데이트할 수 있습니다. 하위 및 상위 호환성은 C++ API보다 Python API에서 유지하기가 더 쉬우므로, `xla/python`은 Python API를 노출하고 Python 수준에서 하위 호환성을 유지할 책임을 집니다.

`jaxlib`은 `jax` 저장소에서 Bazel을 사용해 빌드합니다. `jaxlib` 중 XLA 저장소에 있는 부분은 [Bazel 모듈 의존성으로](https://github.com/jax-ml/jax/blob/main/MODULE.bazel) 빌드에 포함됩니다. 빌드에 사용되는 XLA 버전을 업데이트하려면 `MODULE.bazel`에 고정된 버전을 업데이트해야 합니다. 이 작업은 필요할 때마다 수동으로 하지만, 빌드별로 재정의할 수 있습니다.


## 릴리스 사이에 `jax`와 `jaxlib`의 경계를 넘나드는 변경은 어떻게 하나요?

jaxlib 버전은 세밀하지 않은 도구입니다. 이 버전으로는 *릴리스*에 대해서만 판단할 수 있습니다.

하지만 `jax`와 `jaxlib` 코드는 한 번의 변경으로 원자적으로 업데이트할 수 없는 여러 저장소에 나뉘어 있으므로, 릴리스 주기보다 더 세밀한 단위로 호환성을 관리해야 합니다. 세밀한 호환성을 관리하기 위해 `jaxlib` 릴리스 버전 번호와는 독립적인 추가 버전 관리를 합니다.

[XLA 저장소의 `xla_client.py`](https://github.com/openxla/xla/blob/main/xla/python/xla_client.py)에 추가 버전 번호(`_version`)를 유지합니다. 이 버전 번호는 JAX의 C++ 부분과 함께 `xla/python`에 정의되고, JAX Python에서도 `jax._src.lib.jaxlib_extension_version`으로 접근할 수 있으며, XLA/Python 코드에 `jax`의 하위 호환성에 영향을 주는 변경이 있을 때마다 올려야 합니다. 그러면 JAX Python 코드에서 이 버전 번호를 사용해 하위 호환성을 유지할 수 있습니다. 예를 들면 다음과 같습니다:

```
from jax._src.lib import jaxlib_extension_version

# 123은 xla_client.py에 있는 _version의 새 버전 번호입니다
if jaxlib_extension_version >= 123:
  # 새로운 코드 경로를 사용합니다
  ...
else:
  # 기존 코드 경로를 사용합니다.
```

이 버전 번호는 릴리스된 버전 번호에 대한 제약에 *추가로* 적용된다는 점에 유의하세요. 즉, 이 버전 번호는 개발 중에 릴리스되지 않은 코드의 호환성을 관리하기 위한 것입니다. 릴리스는 위에서 설명한 호환성 규칙도 따라야 합니다.
