---
jupytext:
  formats: md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

(jax-401-ffi)=

# 외부 함수 인터페이스(FFI)

<!--* freshness: { reviewed: '2026-07-10' } *-->

*이 튜토리얼의 후반부에서는 커스텀 변환 규칙을 추가하기 위해 실험적 API인 `jax.experimental.hijax`를 사용합니다.*

다양한 수치 연산을 JAX에 내장된 `jax.numpy`와 `jax.lax` 인터페이스로 쉽고 효율적으로 구현할 수 있지만, 때로는 "외부 함수 인터페이스(foreign function interface, FFI)"를 통해 외부의 컴파일된 라이브러리를 명시적으로 호출하는 편이 유용합니다.
특정 연산이 이미 최적화된 C 또는 CUDA 라이브러리로 구현되어 있고 이를 JAX로 직접 다시 구현하기가 만만치 않을 때 특히 유용하며, JAX 프로그램의 실행 시간이나 메모리 성능을 최적화하는 데에도 도움이 됩니다.
그렇긴 하지만 FFI는 보통 최후의 수단으로 여겨야 합니다. 백엔드에 있는 XLA 컴파일러나 더 낮은 수준의 제어를 제공하는 Pallas 커널 언어가 대체로 더 적은 개발 및 유지보수 비용으로 성능 좋은 코드를 만들어 내기 때문입니다.

FFI 사용을 고려할 때 염두에 두어야 할 점이 하나 있습니다. *JAX는 외부 함수를 미분하는 방법을 자동으로 알지 못합니다*.
따라서 외부 함수와 함께 JAX의 자동 미분 기능을 사용하려면 해당하는 미분 규칙의 구현도 직접 제공해야 합니다.
아래에서 가능한 접근 방식을 몇 가지 살펴보겠지만, 이 제약은 미리 짚어 둘 필요가 있습니다.

JAX의 FFI 지원은 두 부분으로 제공됩니다:

1. XLA의 헤더 전용 C++ 라이브러리. v0.4.29부터 JAX에 함께 패키징되어 있으며, [openxla/xla](https://github.com/openxla/xla) 프로젝트에서도 구할 수 있습니다.
2. `jax.ffi` 서브모듈로 제공되는 Python 프런트엔드.

이 튜토리얼에서는 간단한 예제로 두 구성 요소의 사용법을 보여 주고, 이어서 더 복잡한 사용 사례를 위한 저수준 확장을 몇 가지 다룹니다.
먼저 CPU에서의 FFI를 소개하고, GPU나 다중 장치 환경으로 일반화하는 방법은 그 뒤에 설명합니다.

이 예제와 더 고급 사용 사례 몇 가지의 전체 코드는 GitHub의 JAX FFI 예제 프로젝트인 [JAX 저장소의 `examples/ffi`](https://github.com/jax-ml/jax/tree/main/examples/ffi)에서 볼 수 있습니다.

이 튜토리얼의 끝에서 FFI 호출을 샤딩하는 방법을 보여 줄 것이므로, 먼저 JAX가 여러 개의 CPU가 있는 것으로 인식하도록 환경을 설정하겠습니다:

```{code-cell}
# ruff: noqa
import os

os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
```

## 간단한 예제

FFI 인터페이스의 사용법을 보여 주기 위해 간단한 "RMS(root-mean-square, 제곱평균제곱근)" 정규화 함수를 구현하겠습니다.
RMS 정규화는 형태가 $(N,)$인 배열 $x$를 받아 다음을 반환합니다.

$$
y_n = \frac{x_n}{\sqrt{\frac{1}{N}\sum_{n=1}^N {x_n}^2 + \epsilon}}
$$

여기서 $\epsilon$은 수치 안정성을 위한 조정 매개변수입니다.

이것은 인위적인 예제입니다. JAX로 다음과 같이 쉽게 구현할 수 있기 때문입니다:

```{code-cell}
import jax
import jax.numpy as jnp


def rms_norm_ref(x, eps=1e-5):
  scale = jnp.sqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + eps)
  return x / scale
```

그래도 이해하기 쉬우면서 FFI의 핵심 세부 사항을 보여 주기에는 딱 적당한 만큼의 복잡함이 있습니다.
아래에서는 이 참조 구현을 사용해 FFI 버전을 테스트하겠습니다.

## 백엔드 코드

먼저 FFI로 노출할 RMS 정규화의 C++ 구현이 필요합니다.
특별히 성능이 좋도록 만든 코드는 아니지만, C++ 라이브러리에 더 나은 새 RMS 정규화 구현이 있다면 아래와 비슷한 인터페이스를 갖고 있으리라 상상해 볼 수 있습니다.
RMS 정규화의 간단한 C++ 구현은 다음과 같습니다:

```c++
#include <cmath>
#include <cstdint>

float ComputeRmsNorm(float eps, int64_t size, const float *x, float *y) {
  float sm = 0.0f;
  for (int64_t n = 0; n < size; ++n) {
    sm += x[n] * x[n];
  }
  float scale = 1.0f / std::sqrt(sm / static_cast<float>(size) + eps);
  for (int64_t n = 0; n < size; ++n) {
    y[n] = x[n] * scale;
  }
  return scale;
}
```

이 예제에서 FFI를 통해 JAX에 노출하려는 함수가 바로 이것입니다.

+++

### C++ 인터페이스

라이브러리 함수를 JAX와 XLA에 노출하려면, [XLA 프로젝트](https://github.com/openxla/xla)의 [`xla/ffi/api`](https://github.com/openxla/xla/tree/main/xla/ffi/api) 디렉터리에 있는 헤더 전용 라이브러리의 API를 사용해 얇은 래퍼를 작성해야 합니다.
이 인터페이스에 대한 자세한 내용은 [XLA 커스텀 호출 문서](https://openxla.org/xla/custom_call)를 참고하세요.
전체 소스 코드는 [여기](https://github.com/jax-ml/jax/blob/main/examples/ffi/src/jax_ffi_example/rms_norm.cc)에서 내려받을 수 있으며, 핵심 구현 부분만 아래에 옮겼습니다(`float32` dtype만 지원하도록 단순화했습니다. 전체 소스에서는 아래의 고급 주제에서 설명하듯 `ffi::AnyBuffer`를 사용해 여러 dtype을 지원합니다):

```c++
#include <functional>
#include <numeric>
#include <utility>

#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

// `ffi::Buffer`에서 필요한 차원을 추출하는 헬퍼 함수입니다.
// 이 예제에서는 앞쪽 차원을 모두 배치 차원으로 취급하므로,
// 이 함수는 버퍼의 전체 원소 수와 마지막 차원의 크기를
// 반환합니다.
template <ffi::DataType T>
std::pair<int64_t, int64_t> GetDims(const ffi::Buffer<T> &buffer) {
  auto dims = buffer.dimensions();
  if (dims.size() == 0) {
    return std::make_pair(0, 0);
  }
  return std::make_pair(buffer.element_count(), dims.back());
}

// XLA FFI 호출과 위의 라이브러리 함수 `ComputeRmsNorm`을
// 이어 주는 래퍼 함수입니다. 반복문 안에서 `ComputeRmsNorm`을
// 호출하여 배치 차원을 처리합니다.
ffi::Error RmsNormImpl(float eps, ffi::Buffer<ffi::F32> x,
                       ffi::ResultBuffer<ffi::F32> y) {
  auto [totalSize, lastDim] = GetDims(x);
  if (lastDim == 0) {
    return ffi::Error::InvalidArgument("RmsNorm input must be an array");
  }
  for (int64_t n = 0; n < totalSize; n += lastDim) {
    ComputeRmsNorm(eps, lastDim, &(x.typed_data()[n]), &(y->typed_data()[n]));
  }
  return ffi::Error::Success();
}

// `RmsNormImpl`을 감싸고 XLA에 대한 인터페이스를 지정합니다. 이 핸들러를
// 헤더에 선언해야 한다면 `XLA_FFI_DECLARE_HANDLER_SYMBOL` 매크로를
// 사용하면 됩니다: `XLA_FFI_DECLARE_HANDLER_SYMBOL(RmsNorm)`.
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    RmsNorm, RmsNormImpl,
    ffi::Ffi::Bind()
        .Attr<float>("eps")
        .Arg<ffi::Buffer<ffi::F32>>()  // x
        .Ret<ffi::Buffer<ffi::F32>>()  // y
);
```

맨 아래부터 보면, XLA가 제공하는 매크로 `XLA_FFI_DEFINE_HANDLER_SYMBOL`을 사용해 상용구 코드를 생성합니다. 이 코드는 적절한 시그니처를 가진 `RmsNorm`이라는 함수로 확장됩니다.
하지만 중요한 부분은 입력과 출력의 타입, 그리고 매개변수의 타입을 정의하는 `ffi::Ffi::Bind()` 호출입니다.

다음으로 `RmsNormImpl`은 버퍼의 형태 정보와 실제 데이터를 가리키는 포인터를 담은 `ffi::Buffer` 인자를 받습니다.
이 구현에서는 버퍼의 앞쪽 차원을 모두 배치 차원으로 취급하고 마지막 축을 따라 RMS 정규화를 수행합니다.
`GetDims`는 이러한 배치 처리 동작을 지원하는 헬퍼 함수입니다.
배치 처리 동작은 [아래](jax-401-ffi-call-vmap)에서 더 자세히 다루는데, 기본 발상은 입력 인자의 가장 왼쪽 차원들에 대한 배치 처리를 투명하게 다루면 유용하다는 것입니다.
여기서는 마지막 축을 제외한 모든 축을 배치 차원으로 취급하지만, 다른 외부 함수에서는 배치가 아닌 차원의 수가 다를 수 있습니다.

+++

### FFI 핸들러 빌드 및 등록

최소한의 FFI 래퍼를 구현했으니 이제 이 함수(`RmsNorm`)를 Python에 노출해야 합니다.
이 튜토리얼에서는 `RmsNorm`을 공유 라이브러리로 컴파일하고 [ctypes](https://docs.python.org/3/library/ctypes.html)로 불러오지만, 아래에서 설명하듯 [nanobind](https://nanobind.readthedocs.io/)나 [pybind11](https://pybind11.readthedocs.io/)을 사용하는 방식도 흔히 쓰입니다.

여기서는 공유 라이브러리를 컴파일하는 데 CMake를 사용하지만, 어떤 빌드 시스템이든 문제없이 동작할 것입니다.

```{code-cell}
:tags: [hide-output]

!cmake -DCMAKE_BUILD_TYPE=Release -B ffi/_build ffi
!cmake --build ffi/_build
!cmake --install ffi/_build
```

컴파일된 라이브러리가 준비되었으니 이제 {func}`~jax.ffi.register_ffi_target` 함수로 이 핸들러를 XLA에 등록해야 합니다.
이 함수는 핸들러(C++ 함수 `RmsNorm`을 가리키는 함수 포인터)가 [`PyCapsule`](https://docs.python.org/3/c-api/capsule.html)로 감싸여 있을 것을 요구합니다.
JAX는 이를 돕는 헬퍼 함수 {func}`~jax.ffi.pycapsule`을 제공합니다:

```{code-cell}
import ctypes
from pathlib import Path

path = next(Path("ffi").glob("librms_norm*"))
rms_norm_lib = ctypes.cdll.LoadLibrary(path)
jax.ffi.register_ffi_target(
    "rms_norm", jax.ffi.pycapsule(rms_norm_lib.RmsNorm), platform="cpu")
```

```{tip}
레거시 "커스텀 호출(custom call)" API에 익숙하다면, 키워드 인자 `api_version=0`을 직접 지정하여 {func}`~jax.ffi.register_ffi_target`으로 커스텀 호출 타깃을 등록할 수도 있다는 점을 알아 두세요. {func}`~jax.ffi.register_ffi_target`의 `api_version` 기본값은 `1`이며, 이는 여기서 사용하는 새로운 "타입이 있는(typed)" FFI API입니다.
```

**다른 접근 방식**:
핸들러를 Python에 노출하는 또 다른 흔한 방식은 [nanobind](https://nanobind.readthedocs.io/)나 [pybind11](https://pybind11.readthedocs.io/)을 사용해 임포트할 수 있는 작은 Python 확장을 정의하는 것입니다.
이 예제의 경우 nanobind 코드는 다음과 같습니다:

```c++
#include <type_traits>

#include "nanobind/nanobind.h"
#include "xla/ffi/api/c_api.h"

namespace nb = nanobind;

template <typename T>
nb::capsule EncapsulateFfiCall(T *fn) {
  // 이 검사는 선택 사항이지만, 잘못된 핸들러를 방지하는 데 도움이 됩니다.
  static_assert(std::is_invocable_r_v<XLA_FFI_Error *, T, XLA_FFI_CallFrame *>,
                "Encapsulated function must be an XLA FFI handler");
  return nb::capsule(reinterpret_cast<void *>(fn));
}

NB_MODULE(rms_norm, m) {
  m.def("rms_norm", []() { return EncapsulateFfiCall(RmsNorm); });
}
```

그런 다음 Python에서 다음과 같이 이 핸들러를 등록합니다:

```python
# `rms_norm`이라는 nanobind 확장을 컴파일했다고 가정합니다:
import rms_norm as rms_norm_lib

jax.ffi.register_ffi_target("rms_norm", rms_norm_lib.rms_norm(), platform="cpu")
```

+++

## 프런트엔드 코드

FFI 핸들러를 등록했으므로, 이제 {func}`~jax.ffi.ffi_call` 함수를 사용해 JAX에서 C++ 라이브러리를 간단히 호출할 수 있습니다:

```{code-cell}
import numpy as np


def rms_norm(x, eps=1e-5):
  # 이 함수는 `float32` 버전만 구현했으므로 먼저 dtype을 확인합니다.
  # FFI가 입력 및 출력 버퍼를 디코딩할 때도 타입을 검사하므로
  # 이 검사가 꼭 필요한 것은 아니지만, Python에서 타입을
  # 확인하면 더 유용한 정보를 담은 오류를 낼 수
  # 있습니다.
  if x.dtype != jnp.float32:
    raise ValueError("Only the float32 dtype is implemented by rms_norm")

  call = jax.ffi.ffi_call(
    # 타깃 이름은 위에서 `jax.ffi.register_ffi_target`으로
    # 타깃을 등록할 때 사용한 문자열과 같아야 합니다.
    "rms_norm",

    # 이 경우 FFI 함수의 출력은 입력과 형태 및 dtype이 같은
    # 배열 하나입니다. 출력 타입이 더 흥미로운 경우는
    # 아래에서 다룹니다.
    jax.ShapeDtypeStruct.like(x),
  )

  # 여기서는 속성 `eps`의 dtype을 지정하는 데 (`jax.numpy`가 아닌)
  # `numpy`를 사용합니다. FFI 함수는 이 값이 C++ `float` 타입(numpy의
  # `float32` 타입에 해당)이라고 기대하며, 정적 매개변수여야
  # 합니다(즉, JAX 배열이 아니어야 합니다).
  return call(x, eps=np.float32(eps))


# 참조 구현과 같은 결과가 나오는지 테스트합니다
x = jnp.linspace(-0.5, 0.5, 32).reshape((8, 4))
np.testing.assert_allclose(rms_norm(x), rms_norm_ref(x), rtol=1e-5)
```

이 코드 셀에는 인라인 주석이 많아서 무슨 일이 일어나는지 대부분 설명이 되겠지만, 몇 가지 짚어 볼 점이 있습니다.
여기서 대부분의 작업은 특정 입력에 대해 외부 함수를 호출하는 방법을 JAX에 알려 주는 {func}`~jax.ffi.ffi_call` 함수가 수행합니다.
{func}`~jax.ffi.ffi_call`의 첫 번째 인자는 위에서 {func}`~jax.ffi.register_ffi_target`을 호출할 때 사용한 타깃 이름과 일치하는 문자열이어야 합니다.

모든 속성(위의 C++ 래퍼에서 `Attr`로 정의한 것)은 {func}`~jax.ffi.ffi_call`에 키워드 인자로 전달해야 합니다.
FFI 라이브러리가 C `float`를 기대하기 때문에 `eps`를 `np.float32`로 명시적으로 캐스팅한 점에 주목하세요. 이 매개변수들은 정적 인자여야 하므로 여기서는 `jax.numpy`를 사용할 수 없습니다.

+++

(jax-401-ffi-call-vmap)=

## `vmap`과 `grad` 같은 변환 지원하기

위의 `rms_norm` 함수는 직접 평가할 때는 잘 동작하지만, 작성된 그대로는 아직 JAX의 함수 변환을 지원하지 않습니다.
JAX의 입장에서 {func}`~jax.ffi.ffi_call`은 불투명한 블랙박스입니다. JAX는 그 내부를 들여다보고 {func}`~jax.vmap` 아래에서 어떻게 동작해야 하는지, 또는 어떻게 미분해야 하는지 알아낼 수 없습니다.
따라서 예를 들어 위에서 정의한 `rms_norm`을 미분하려고 하면 실패합니다.

외부 함수를 변환하는 방법을 JAX에 알려 주기 위해 이 함수를 *hijax 프리미티브*로 감쌉니다. hijax 프리미티브는 실험적 모듈 `jax.experimental.hijax`의 `HiPrim`을 상속하여 정의하는 커스텀 JAX 연산입니다(자세한 내용은 {doc}`/301/custom-derivatives` 참고).
이 프리미티브에는 다음과 같은 몇 가지 메서드를 정의합니다:

* `expand`는 해당 연산을 다른 JAX 연산("lojax")으로 구현합니다. 여기서는 단순히 {func}`~jax.ffi.ffi_call`을 호출하며, 프리미티브가 변환되지 않을 때 실행됩니다.
* `vjp_fwd`와 `vjp_bwd_retval`은 함께 역방향 모드 자동 미분 규칙을 정의합니다({func}`~jax.grad`, {func}`~jax.vjp` 등에서 사용).
* `jvp`는 순방향 모드 규칙을 정의합니다({func}`~jax.jvp`에서 사용). {func}`~jax.custom_vjp`와 달리 hijax 프리미티브 하나로 순방향 모드와 역방향 모드 자동 미분 규칙을 *모두* 제공할 수 있습니다.
* `batch`는 {func}`~jax.vmap` 규칙을 정의합니다.

```{note}
Hijax는 새로운 실험적 API입니다. 인터페이스의 세부 사항은 향후 JAX 릴리스에서 바뀔 수 있습니다.
```

미분을 지원하기 위해 순방향 패스와 역방향 패스에 해당하는 FFI 타깃 두 개를 추가로 사용합니다:

1. `rms_norm_fwd`는 두 개의 출력을 반환합니다. (a) "프라이멀(primal)" 결과와 (b) 역방향 패스에서 사용하기 위해 저장하는 "잔차(residual)"입니다.
2. `rms_norm_bwd`는 잔차와 출력 코탄젠트(cotangent)를 받아 입력 코탄젠트를 반환합니다.

RMS 정규화 역방향 패스의 세부 내용은 다루지 않겠지만, 백엔드에서 이 함수들을 어떻게 구현했는지 궁금하다면 [C++ 소스 코드](https://github.com/jax-ml/jax/blob/main/examples/ffi/src/jax_ffi_example/rms_norm.cc)를 살펴보세요.

`rms_norm_fwd`가 계산하는 잔차는 프라이멀 출력과 형태가 다릅니다(행마다 값을 하나씩 저장합니다). 따라서 여기에 쓰인 {func}`~jax.ffi.ffi_call`은 형태가 서로 다른 출력 두 개를 반환합니다.
이 두 FFI 타깃은 작은 헬퍼 함수 `rms_norm_fwd`와 `rms_norm_bwd`를 통해 접근하고, 프리미티브의 자동 미분 규칙에서 이 함수들을 호출하겠습니다:

```{code-cell}
from jax.experimental.hijax import HiPrim

jax.ffi.register_ffi_target(
  "rms_norm_fwd", jax.ffi.pycapsule(rms_norm_lib.RmsNormFwd), platform="cpu")
jax.ffi.register_ffi_target(
  "rms_norm_bwd", jax.ffi.pycapsule(rms_norm_lib.RmsNormBwd), platform="cpu")


def rms_norm_fwd(x, eps):
  # 프라이멀 출력 `y`와 역방향 패스에 필요한 잔차 `res`를 반환합니다
  # (`res`는 행마다 값이 하나이므로 `y`와 형태가 다릅니다).
  out_type = (jax.typeof(x), jax.ShapeDtypeStruct(x.shape[:-1], x.dtype))
  return jax.ffi.ffi_call("rms_norm_fwd", out_type)(x, eps=eps)


def rms_norm_bwd(res, x, ct):
  # 출력 코탄젠트 `ct`를 입력 코탄젠트로 다시 매핑합니다.
  return jax.ffi.ffi_call("rms_norm_bwd", jax.typeof(x))(res, x, ct)


class RMSNorm(HiPrim):
  def __init__(self, aval, eps):
    if aval.dtype != jnp.float32:
      raise ValueError("Only the float32 dtype is implemented by rms_norm")
    self.in_avals = (aval,)
    self.out_aval = aval
    self.params = dict(eps=np.float32(eps))
    super().__init__()

  def expand(self, x):
    # 기본 구현: 변환하지 않을 때 사용하는
    # 단일 FFI 호출입니다.
    return jax.ffi.ffi_call("rms_norm", self.out_aval)(x, eps=self.eps)

  def vjp_fwd(self, nzs_in, x):
    # `nzs_in`은 어떤 입력의 탄젠트가 0이 아닌지 표시합니다. 여기서는 필요 없습니다.
    y, res = rms_norm_fwd(x, self.eps)
    return y, (res, x)

  def vjp_bwd_retval(self, res, ct):
    res, x = res
    return (rms_norm_bwd(res, x, ct),)

  def jvp(self, primals, tangents):
    (x,), (dx,) = primals, tangents
    y, res = rms_norm_fwd(x, self.eps)
    # RMS 정규화의 야코비안은 대칭이므로, 같은 `rms_norm_bwd` 커널을
    # 역방향 모드와 순방향 모드 규칙에 모두 사용할 수 있습니다.
    return y, rms_norm_bwd(res, x, dx)

  def batch(self, axis_data, args, dims):
    # 핸들러가 앞쪽 축을 모두 배치 차원으로 취급하므로, `vmap`을 지원하려면
    # 매핑된 축을 맨 앞으로 옮기고 `rms_norm`을 다시 적용하면 됩니다.
    x, = args
    bdim, = dims
    return rms_norm(jnp.moveaxis(x, bdim, 0), eps=self.eps), 0


def rms_norm(x, eps=1e-5):
  return RMSNorm(jax.typeof(x), eps)(x)
```

이제 `rms_norm`은 이전과 같은 값을 계산하면서 (순방향 모드와 역방향 모드 모두에서) 미분과 배치 처리도 지원합니다:

```{code-cell}
x = jnp.linspace(-0.5, 0.5, 32).reshape((8, 4))
np.testing.assert_allclose(rms_norm(x), rms_norm_ref(x), rtol=1e-5)
np.testing.assert_allclose(jax.jit(rms_norm)(x), rms_norm_ref(x), rtol=1e-5)

# 역방향 모드 자동 미분이 참조 구현과 일치합니다
ct_y = jnp.ones_like(x)
np.testing.assert_allclose(
  jax.vjp(rms_norm, x)[1](ct_y), jax.vjp(rms_norm_ref, x)[1](ct_y), rtol=1e-5)

# 순방향 모드 자동 미분도 일치합니다
dx = jnp.ones_like(x)
np.testing.assert_allclose(
  jax.jvp(rms_norm, (x,), (dx,))[1],
  jax.jvp(rms_norm_ref, (x,), (dx,))[1], rtol=1e-4, atol=1e-5)

# `vmap`도 마찬가지입니다
xs = jnp.linspace(-0.5, 0.5, 96).reshape((3, 8, 4))
np.testing.assert_allclose(jax.vmap(rms_norm)(xs), jax.vmap(rms_norm_ref)(xs), rtol=1e-5)
```

### 변환 조합하기

{func}`~jax.grad`, {func}`~jax.jvp`, {func}`~jax.vmap`은 각각 단독으로는 동작하지만, 이들을 *조합*하면 아직 동작하지 않습니다.
예를 들어 {func}`~jax.grad`에 {func}`~jax.vmap`을 적용하면(배치 처리된 기울기) 현재는 `ffi_call` 프리미티브에 대해 `vmap`이 지원되지 않는다는 `NotImplementedError`가 발생하며 실패합니다.

그 이유는 자동 미분 규칙이 `rms_norm_fwd`와 `rms_norm_bwd` 헬퍼를 호출하고 이 헬퍼들은 {func}`~jax.ffi.ffi_call`을 직접 호출하는데, 있는 그대로의 {func}`~jax.ffi.ffi_call`에는 자체 배치 규칙이 없기 때문입니다.
그래서 {func}`~jax.vmap`이 미분 규칙을 통과하려고 하면 결국 배치 처리할 수 없는 {func}`~jax.ffi.ffi_call`에 이르러 포기하게 됩니다.

해결책은 (`rms_norm`에서 했던 것과 똑같이) 각 FFI 호출을 별도의 작은 hijax 프리미티브로 감싸서 `batch` 규칙을 부여하는 것입니다.
`RMSNorm`의 규칙은 이미 `rms_norm_fwd`와 `rms_norm_bwd` 헬퍼를 이름으로 호출하고 있으므로 이 두 헬퍼만 교체하면 됩니다. `RMSNorm` 자체는 바뀌지 않습니다:

```{code-cell}
class RMSNormFwd(HiPrim):
  def __init__(self, aval, eps):
    self.in_avals = (aval,)
    self.out_aval = (aval, aval.update(shape=aval.shape[:-1]))  # y, res
    self.params = dict(eps=np.float32(eps))
    super().__init__()

  def expand(self, x):
    return jax.ffi.ffi_call("rms_norm_fwd", self.out_aval)(x, eps=self.eps)

  def batch(self, axis_data, args, dims):
    x, = args
    bdim, = dims
    return rms_norm_fwd(jnp.moveaxis(x, bdim, 0), self.eps), (0, 0)


def rms_norm_fwd(x, eps):
  return RMSNormFwd(jax.typeof(x), eps)(x)


class RMSNormBwd(HiPrim):
  def __init__(self, res_aval, x_aval, ct_aval):
    self.in_avals = (res_aval, x_aval, ct_aval)
    self.out_aval = x_aval
    self.params = {}
    super().__init__()

  def expand(self, res, x, ct):
    return jax.ffi.ffi_call("rms_norm_bwd", self.out_aval)(res, x, ct)

  def batch(self, axis_data, args, dims):
    # 매핑된 축을 각각 맨 앞으로 옮깁니다. 매핑되지 않은(`None`) 입력은 배치
    # 전체에서 상수이므로 새로운 앞쪽 축을 따라 브로드캐스팅합니다.
    def to_front(a, d):
      if d is None:
        return jnp.broadcast_to(a, (axis_data.size, *a.shape))
      return jnp.moveaxis(a, d, 0)
    res, x, ct = (to_front(a, d) for a, d in zip(args, dims))
    return rms_norm_bwd(res, x, ct), 0


def rms_norm_bwd(res, x, ct):
  return RMSNormBwd(jax.typeof(res), jax.typeof(x), jax.typeof(ct))(res, x, ct)
```

이제 헬퍼도 배치 처리가 가능하므로 변환을 조합할 수 있습니다. 다음은 `grad`에 `vmap`을 적용한 경우와 `jvp`에 `vmap`을 적용한 경우로, 둘 다 위에서는 동작하지 않았습니다:

```{code-cell}
np.testing.assert_allclose(
  jax.vmap(jax.grad(lambda x: rms_norm(x).sum()))(xs),
  jax.vmap(jax.grad(lambda x: rms_norm_ref(x).sum()))(xs), rtol=1e-4, atol=1e-5)

np.testing.assert_allclose(
  jax.vmap(lambda x, t: jax.jvp(rms_norm, (x,), (t,))[1])(xs, jnp.ones_like(xs)),
  jax.vmap(lambda x, t: jax.jvp(rms_norm_ref, (x,), (t,))[1])(xs, jnp.ones_like(xs)),
  rtol=1e-4, atol=1e-5)
```

이 프리미티브는 1차 자동 미분만 지원한다는 점에 유의하세요. `rms_norm_fwd`와 `rms_norm_bwd` 프리미티브에는 자체 미분 규칙이 없으므로(각 `expand`가 불투명한 FFI 호출입니다) 고차 자동 미분({func}`~jax.grad`에 {func}`~jax.grad`를 적용하는 등)은 여기서 사용할 수 없습니다.

+++

## 샤딩

JAX를 대규모로 사용하는 사용자는 대부분 JAX의 API로 여러 장치에 걸쳐 분산 계산을 수행합니다.
{ref}`jax-201-sharding`에서 설명했듯이 JAX의 병렬 처리는 데이터를 여러 장치에 샤딩하는 방식으로 제어합니다.
하지만 FFI 호출의 경우는 조금 더 복잡합니다. FFI 호출의 내부는 JAX와 XLA 모두에 불투명하므로, 입력이 샤딩되어 있을 때 FFI 호출은 보통 잘 분할되지 않습니다.

이것이 왜 중요한지 이해하기 위해, 앞의 구현이 입력의 앞쪽 축을 모두 *배치* 차원으로 취급하고 마지막 축을 따라 정규화한다는 점을 떠올려 보세요.
데이터가 배치 차원을 따라 샤딩되어 있고 마지막 축을 따라서는 복제되어 있다면, 이 정규화는 완전히 독립적으로 병렬화할 수 있어(embarrassingly parallel) 통신이 전혀 필요 없습니다.
XLA는 순수 JAX로 작성한 `rms_norm_ref`에서는 이 점을 활용할 수 있지만, FFI 호출은 내부를 들여다볼 수 없어 그렇게 하지 못합니다. 단순하게 입력을 샤딩하면 XLA는 먼저 `all-gather`로 전체 배열을 모든 장치에 모으고, 전체 데이터에 대해 FFI 호출을 중복 실행한 다음, 각 장치의 몫을 잘라 냅니다.

프리미티브 *내부*, 즉 `expand` 규칙에서 샤딩을 처리하면 더 잘할 수 있습니다.
JAX의 명시적 샤딩 모드({ref}`jax-201-sharding` 참고)를 사용할 때는 각 연산의 출력 샤딩이 입력의 샤딩에 따라 결정되며, 프리미티브의 `out_aval`이 그 샤딩 정보를 담고 있습니다.
`expand` 안에서 {func}`~jax.shard_map`을 사용해 수동("장치별") 모드로 내려가면, FFI 호출은 데이터의 로컬 샤드만 보게 됩니다.
RMS 정규화는 (복제된) 마지막 축에 대해서만 축약하므로, 각 샤드에서 독립적으로 FFI 호출을 실행해도 통신 없이 정확히 올바른 답을 얻습니다.

먼저 메시를 만들고 활성 메시로 설정합니다:

```{code-cell}
assert len(jax.devices()) == 4  # XLA_FLAGS 환경 변수로 설정됨
jax.set_mesh(jax.make_mesh((4,), ("x",)))
```

그런 다음 `expand`가 FFI 호출을 {func}`~jax.shard_map`으로 감싸도록 프리미티브를 다시 정의합니다.
예제가 샤딩에 집중할 수 있도록 여기서는 순방향 패스만 보여 주지만, 위의 `vjp_fwd`와 `vjp_bwd_retval` 규칙도 똑같이 `shard_map`으로 감싸면 미분된 프로그램도 잘 분할되게 만들 수 있습니다.

```{code-cell}
class RMSNorm(HiPrim):
  def __init__(self, aval, eps):
    if aval.dtype != jnp.float32:
      raise ValueError("Only the float32 dtype is implemented by rms_norm")
    self.in_avals = (aval,)
    self.out_aval = aval
    self.params = dict(eps=np.float32(eps))
    super().__init__()

  def expand(self, x):
    body = lambda x: jax.ffi.ffi_call("rms_norm", jax.typeof(x))(x, eps=self.eps)
    return jax.shard_map(body, out_specs=self.out_aval.sharding.spec)(x)


def rms_norm(x, eps=1e-5):
  return RMSNorm(jax.typeof(x), eps)(x)
```

입력을 배치 차원을 따라 샤딩하면, 컴파일된 프로그램은 `all-gather`, `all-reduce`를 비롯한 어떤 집합 연산(collective)도 없이 각 샤드에서 FFI 호출을 직접 실행합니다:

```{code-cell}
x_batch_shd = jax.device_put(x, jax.P("x"))
np.testing.assert_allclose(rms_norm(x_batch_shd), rms_norm_ref(x), rtol=1e-5)

hlo = jax.jit(rms_norm).lower(x_batch_shd).compile().as_text()
assert "all-" not in hlo
```

## GPU에서의 FFI 호출

지금까지는 CPU에서 실행되는 외부 함수만 다루었지만, JAX의 FFI는 GPU 코드 호출도 지원합니다.
이 문서 페이지는 GPU가 없는 머신에서 자동으로 생성되므로 GPU 전용 예제를 여기서 실행할 수는 없지만, 핵심 사항을 짚어 보겠습니다.

CPU용 FFI 래퍼를 정의할 때 사용한 함수 시그니처는 다음과 같았습니다:

```c++
ffi::Error RmsNormImpl(float eps, ffi::Buffer<ffi::F32> x,
                       ffi::ResultBuffer<ffi::F32> y)
```

CUDA 커널과 연동하도록 수정하면 시그니처는 다음과 같이 바뀝니다:

```c++
ffi::Error RmsNormImpl(cudaStream_t stream, float eps,
                       ffi::Buffer<ffi::F32> x,
                       ffi::ResultBuffer<ffi::F32> y)
```

그리고 핸들러 정의의 바인딩에 `Ctx`를 추가합니다:

```c++
XLA_FFI_DEFINE_HANDLER(
    RmsNorm, RmsNormImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<float>("eps")
        .Arg<ffi::Buffer<ffi::F32>>()  // x
        .Ret<ffi::Buffer<ffi::F32>>()  // y
);
```

그러면 `RmsNormImpl`은 이 CUDA 스트림을 사용해 CUDA 커널을 실행할 수 있습니다.

프런트엔드에서는 등록 코드가 적절한 플랫폼을 지정하도록 수정합니다:

```python
jax.ffi.register_ffi_target(
  "rms_norm_cuda", rms_norm_lib_cuda.rms_norm(), platform="CUDA"
)
```

+++

### 여러 플랫폼 지원하기

CPU 타깃 `rms_norm`과 GPU 타깃 `rms_norm_cuda`를 모두 등록했다고 해 봅시다.
함수를 두 플랫폼 어디서든 실행할 수 있게 하려면, 계산이 실행될 플랫폼에 따라 `expand` 안에서 FFI 타깃을 선택하면 됩니다.
명시적 샤딩 모드에서는 활성 메시가 대상 장치에 대한 추상적인 정보를 담고 있으며, 그 `platform`을 조회하여 알맞은 타깃 이름을 고를 수 있습니다. 이때 반환되는 값은 (`"cuda"`처럼) 소문자로 된 XLA 플랫폼 이름입니다. 반면 {func}`~jax.ffi.register_ffi_target`의 `platform` 인자는 대소문자를 구분하지 않으므로, 위에서 `"CUDA"`로 등록한 타깃이 여기서 `"cuda"`로 조회한 결과와 일치합니다:

```{code-cell}
class RMSNorm(HiPrim):
  def __init__(self, aval, eps):
    if aval.dtype != jnp.float32:
      raise ValueError("Only the float32 dtype is implemented by rms_norm")
    self.in_avals = (aval,)
    self.out_aval = aval
    self.params = dict(eps=np.float32(eps))
    super().__init__()

  def expand(self, x):
    platform = jax.sharding.get_abstract_mesh().abstract_device.platform
    name = {"cpu": "rms_norm", "cuda": "rms_norm_cuda"}[platform]
    body = lambda x: jax.ffi.ffi_call(name, jax.typeof(x))(x, eps=self.eps)
    return jax.shard_map(body, out_specs=self.out_aval.sharding.spec)(x)


def rms_norm(x, eps=1e-5):
  return RMSNorm(jax.typeof(x), eps)(x)


# CPU만 있는 이 머신에서는 `cpu` 타깃이 선택됩니다:
np.testing.assert_allclose(rms_norm(x), rms_norm_ref(x), rtol=1e-5)
```

GPU가 없더라도, GPU용으로 로우어링(lowering)할 때 `cuda` 타깃이 선택되는지 확인할 수 있습니다.
이를 위해 GPU 장치를 대신하는 추상 메시 아래에서 함수를 로우어링합니다(컴파일하거나 실행하지는 않습니다):

```{code-cell}
gpu_device = jax.sharding.AbstractDevice("gpu", 1, "cuda")
gpu_mesh = jax.sharding.AbstractMesh(
  (4,), ("x",), (jax.sharding.AxisType.Explicit,), abstract_device=gpu_device)
with jax.sharding.use_abstract_mesh(gpu_mesh):
  hlo = jax.jit(rms_norm).lower(x).as_text()
print(hlo)
```

위의 로우어링된 프로그램에서 볼 수 있듯이, CPU만 있는 머신에서 트레이싱했는데도 FFI 호출은 이제 `rms_norm_cuda`를 대상으로 합니다.

+++

## 지원 중단 예정인 `vmap_method` 인자

외부 함수를 배치 처리할 수 있게 만드는 권장 방법은 위에서처럼 hijax 프리미티브의 `batch` 규칙으로 {func}`~jax.vmap`을 지원하는 것입니다.
하지만 그 대신 {func}`~jax.ffi.ffi_call`에 `vmap_method` 문자열 인자를 직접 전달하는 오래된 코드를 만날 수도 있습니다.
이 인자는 hijax 프리미티브 방식으로 대체되어 지원 중단될 예정(deprecated)이며, 이 섹션에서는 이 인자가 어떤 역할을 했는지 설명합니다.

`vmap_method`를 지정하면 커스텀 프리미티브를 정의하지 않고도 {func}`~jax.ffi.ffi_call`만으로 {func}`~jax.vmap` 아래에서 매핑할 수 있었습니다.
예를 들어 앞의 RMS 정규화 예제의 배치 처리 동작은 예전에는 다음과 같이 작성했습니다:

```python
def rms_norm(x, eps=1e-5):
  return jax.ffi.ffi_call(
    "rms_norm",
    jax.ShapeDtypeStruct.like(x),
    vmap_method="broadcast_all",
  )(x, eps=np.float32(eps))
```

허용되는 값은 {func}`~jax.pure_callback`의 값과 같으며 다음과 같았습니다:

* `"sequential"`: 반복문 안에서 ({func}`~jax.lax.map`을 사용해) 외부 함수를 배치 원소 하나씩에 적용합니다. 가장 범용적이지만 가장 느린 옵션입니다.
* `"sequential_unrolled"`: `"sequential"`과 같지만 반복문을 펼칩니다(unroll).
* `"expand_dims"`: 앞쪽에 새 배치 차원을 삽입하고 외부 함수를 한 번 호출합니다. 추가된 차원을 해석하는 책임은 핸들러에 있습니다.
* `"broadcast_all"`: 모든 입력을 공통 배치 형태로 브로드캐스팅하고 외부 함수를 한 번 호출합니다(핸들러가 이미 앞쪽 축을 배치 차원으로 취급하므로 이 예제에 적합합니다).
* `"legacy_vectorized"`: 하위 호환성을 위해 유지되는 레거시 모드입니다.

각 방식의 의미에 대한 자세한 내용은 {func}`~jax.pure_callback` 문서를 참고하세요.
`vmap_method`에 의존하는 코드가 있다면, 위의 {ref}`변환 섹션 <jax-401-ffi-call-vmap>`에서 설명한 대로 {func}`~jax.ffi.ffi_call`을 hijax 프리미티브로 감싸고 `batch` 규칙을 구현하는 방식으로 마이그레이션하는 것을 권장합니다.

+++

## 고급 주제

이 튜토리얼은 JAX의 FFI를 시작하는 데 필요한 기본 단계를 대부분 다루지만, 고급 사용 사례에는 더 많은 기능이 필요할 수 있습니다.
이런 주제는 향후 튜토리얼로 미루되, 도움이 될 만한 참고 자료를 소개합니다:

* **여러 dtype 지원**: 이 튜토리얼의 예제에서는 `float32` 입력과 출력만 지원하도록 제한했지만, 실제로는 여러 입력 타입을 지원해야 하는 경우가 많습니다. 이를 처리하는 한 가지 방법은 지원하는 모든 입력 타입에 대해 서로 다른 FFI 타깃을 등록한 다음, Python에서 입력 타입에 따라 {func}`jax.ffi.ffi_call`에 사용할 적절한 타깃을 선택하는 것입니다. 하지만 지원하는 경우의 조합 수에 따라 이 방식은 금세 감당하기 어려워질 수 있습니다. 그래서 C++ 핸들러가 `ffi::Buffer<Dtype>` 대신 `ffi::AnyBuffer`를 받도록 정의할 수도 있습니다. 그러면 입력 버퍼가 `element_type()` 메서드를 갖게 되고, 이를 사용해 백엔드에서 적절한 dtype 디스패치 로직을 정의할 수 있습니다.

* **상태를 가진 외부 함수**: FFI를 사용해 연관된 상태가 있는 함수를 감쌀 수도 있습니다. [XLA 테스트 모음에 포함된 저수준 예제](https://github.com/openxla/xla/blob/737a7da3c5405583dc95773ac0bb11b1349fc9ea/xla/service/gpu/custom_call_test.cc#L794-L845)가 있으며, 향후 튜토리얼에서 더 자세히 다룰 예정입니다.
