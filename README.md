<div align="center">
<img src="https://raw.githubusercontent.com/jax-ml/jax/main/images/jax_logo_250px.png" alt="logo"></img>
</div>

# 대규모로 확장되는, 변환 가능한 수치 계산

> 이 저장소는 [JAX v0.12.2 공식 문서](https://github.com/jax-ml/jax/tree/jax-v0.12.2/docs)의 비공식 한국어 번역입니다. 번역된 문서는 [kolonist26-jax-kr.readthedocs.io](https://kolonist26-jax-kr.readthedocs.io/en/latest/)에서 읽을 수 있습니다.

[![Continuous integration](https://github.com/jax-ml/jax/actions/workflows/ci-build.yaml/badge.svg)](https://github.com/jax-ml/jax/actions/workflows/ci-build.yaml)
[![PyPI version](https://img.shields.io/pypi/v/jax)](https://pypi.org/project/jax/)

[**변환**](#변환)
| [**확장**](#확장)
| [**설치 가이드**](#설치)
| [**변경 로그**](https://docs.jax.dev/en/latest/changelog.html)
| [**참고 문서**](https://docs.jax.dev/en/latest/)


## JAX란 무엇인가?

JAX는 가속기 중심의 배열 계산과 프로그램 변환을 위한 Python 라이브러리로, 고성능 수치 계산과 대규모 머신러닝을 위해 설계되었습니다.

JAX는 네이티브 Python 및 NumPy 함수를 자동으로 미분할 수 있습니다. 반복문, 분기, 재귀, 클로저를 거쳐 미분할 수 있고, 도함수의 도함수의 도함수도 구할 수 있습니다. [`jax.grad`](#grad를-사용한-자동-미분)를 통한 역방향 모드 미분(역전파)과 순방향 모드 미분을 모두 지원하며, 두 방식을 임의의 차수까지 자유롭게 조합할 수 있습니다.

JAX는 [XLA](https://www.openxla.org/xla)를 사용해 NumPy 프로그램을 TPU, GPU 및 기타 하드웨어 가속기에서 컴파일하고 확장합니다. 직접 작성한 순수 함수는 [`jax.jit`](#jit을-사용한-컴파일)으로 컴파일할 수 있습니다. 컴파일과 자동 미분도 자유롭게 조합할 수 있습니다.

조금 더 깊이 들여다보면, JAX는 사실 [조합 가능한 함수 변환](#변환)을 [대규모](#확장)로 수행하기 위한 확장 가능한 시스템입니다.

JAX는 연구 프로젝트이며 공식 Google 제품이 아닙니다. [날카로운 모서리](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html)를 만날 수 있습니다. 직접 사용해 보고, [버그를 신고](https://github.com/jax-ml/jax/issues)하고, 의견을 들려주시면 큰 도움이 됩니다!

```python
import jax
import jax.numpy as jnp

def predict(params, inputs):
  for W, b in params:
    outputs = jnp.dot(inputs, W) + b
    inputs = jnp.tanh(outputs)  # 다음 계층으로의 입력
  return outputs                # 마지막 계층에는 활성화 함수를 적용하지 않음

def loss(params, inputs, targets):
  preds = predict(params, inputs)
  return jnp.sum((preds - targets)**2)

grad_loss = jax.jit(jax.grad(loss))  # 컴파일된 기울기 평가 함수
perex_grads = jax.jit(jax.vmap(grad_loss, in_axes=(None, 0, 0)))  # 예제별 기울기를 빠르게 계산
```

### 목차
* [변환](#변환)
* [확장](#확장)
* [현재 주의할 점](#주의할-점과-날카로운-모서리)
* [설치](#설치)
* [JAX 인용](#jax-인용)
* [참고 문서](#참고-문서)

## 변환

JAX의 핵심은 수치 함수를 변환하는 확장 가능한 시스템입니다. 여기서는 `jax.grad`, `jax.jit`, `jax.vmap` 세 가지를 소개합니다.

### `grad`를 사용한 자동 미분

[`jax.grad`](https://docs.jax.dev/en/latest/jax.html#jax.grad)를 사용하면 역방향 모드 기울기를 효율적으로 계산할 수 있습니다:

```python
import jax
import jax.numpy as jnp

def tanh(x):
  y = jnp.exp(-2.0 * x)
  return (1.0 - y) / (1.0 + y)

grad_tanh = jax.grad(tanh)
print(grad_tanh(1.0))
# 0.4199743 출력
```

`grad`로 임의의 차수까지 미분할 수 있습니다:

```python
print(jax.grad(jax.grad(jax.grad(tanh)))(1.0))
# 0.62162673 출력
```

Python 제어 흐름과 함께 미분을 자유롭게 사용할 수 있습니다:

```python
def abs_val(x):
  if x > 0:
    return x
  else:
    return -x

abs_val_grad = jax.grad(abs_val)
print(abs_val_grad(1.0))   # 1.0 출력
print(abs_val_grad(-1.0))  # -1.0 출력 (abs_val이 다시 평가됨)
```

자세한 내용은 [JAX 자동 미분 쿡북](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html)과 [자동 미분 참고 문서](https://docs.jax.dev/en/latest/jax.html#automatic-differentiation)를 확인하세요.

### `jit`을 사용한 컴파일

[`jit`](https://docs.jax.dev/en/latest/jax.html#just-in-time-compilation-jit)으로 함수를 XLA를 통해 처음부터 끝까지 컴파일할 수 있습니다. `@jit` 데코레이터로 쓸 수도 있고 고차 함수로 쓸 수도 있습니다.

```python
import jax
import jax.numpy as jnp

def slow_f(x):
  # 원소별 연산은 퓨전의 효과를 크게 봅니다
  return x * x + x * 2.0

x = jnp.ones((5000, 5000))
fast_f = jax.jit(slow_f)
%timeit -n10 -r3 fast_f(x)
%timeit -n10 -r3 slow_f(x)
```

`jax.jit`을 사용하면 함수에서 쓸 수 있는 Python 제어 흐름에 제약이 생깁니다. 자세한 내용은 [JIT에서의 제어 흐름과 논리 연산자](https://docs.jax.dev/en/latest/control-flow.html) 튜토리얼을 참고하세요.

### `vmap`을 사용한 자동 벡터화

[`vmap`](https://docs.jax.dev/en/latest/jax.html#vectorization-vmap)은 함수를 배열 축을 따라 매핑합니다. 다만 단순히 함수 적용을 반복하는 대신, 반복을 함수의 프리미티브 연산 안으로 밀어 넣습니다. 예를 들어 행렬-벡터 곱을 행렬-행렬 곱으로 바꿔 성능을 높입니다.

`vmap`을 사용하면 코드에서 배치 차원을 일일이 들고 다니지 않아도 됩니다:

```python
import jax
import jax.numpy as jnp

def l1_distance(x, y):
  assert x.ndim == y.ndim == 1  # 1차원 입력에서만 동작
  return jnp.sum(jnp.abs(x - y))

def pairwise_distances(dist1D, xs):
  return jax.vmap(jax.vmap(dist1D, (0, None)), (None, 0))(xs, xs)

xs = jax.random.normal(jax.random.key(0), (100, 3))
dists = pairwise_distances(l1_distance, xs)
dists.shape  # (100, 100)
```

`jax.vmap`을 `jax.grad` 및 `jax.jit`과 조합하면 야코비안 행렬이나 예제별 기울기를 효율적으로 구할 수 있습니다:

```python
per_example_grads = jax.jit(jax.vmap(jax.grad(loss), in_axes=(None, 0, 0)))
```

## 확장

수천 개의 장치로 계산을 확장하려면 다음 방법을 원하는 대로 조합해 사용할 수 있습니다:
* [**컴파일러 기반 자동 병렬화**](https://docs.jax.dev/en/latest/parallel.html): 하나의 거대한 머신을 사용하듯 프로그래밍하면, 데이터를 샤딩하고 계산을 분할하는 방법은 (사용자가 제공한 제약 조건 안에서) 컴파일러가 선택합니다.
* [**명시적 샤딩과 자동 분할**](https://docs.jax.dev/en/latest/parallel.html): 여전히 전역 관점으로 프로그래밍하지만, 데이터 샤딩이 JAX 타입에 명시적으로 드러나며 `jax.typeof`로 확인할 수 있습니다.
* [**장치별 수동 프로그래밍**](https://docs.jax.dev/en/latest/notebooks/shard_map.html): 장치별 관점에서 데이터와 계산을 다루며, 명시적 집합 연산(collective)으로 통신할 수 있습니다.

| 모드 | 관점 | 명시적 샤딩 | 명시적 집합 연산 |
|---|---|---|---|
| 자동 | 전역 | ❌ | ❌ |
| 명시적 | 전역 | ✅ | ❌ |
| 수동 | 장치별 | ✅ | ✅ |

```python
from jax.sharding import set_mesh, AxisType, PartitionSpec as P
mesh = jax.make_mesh((8,), ('data',), axis_types=(AxisType.Explicit,))
set_mesh(mesh)

# FSDP를 위해 파라미터를 샤딩:
for W, b in params:
  print(f'{jax.typeof(W)}')  # f32[512@data,512]
  print(f'{jax.typeof(b)}')  # f32[512]

# 배치 병렬화를 위해 데이터를 샤딩:
inputs, targets = jax.device_put((inputs, targets), P('data'))

# 기울기 계산이 자동으로 병렬화됩니다!
gradfun = jax.jit(jax.grad(loss))
param_grads = gradfun(params, (inputs, targets))
```

자세한 내용은 [튜토리얼](https://docs.jax.dev/en/latest/parallel.html)과 [고급 가이드](https://docs.jax.dev/en/latest/advanced_guide.html)를 참고하세요.

## 주의할 점과 날카로운 모서리

[주의할 점 노트북](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html)을 참고하세요.

## 설치

### 지원되는 플랫폼

|            | Linux x86_64 | Linux aarch64 | Mac aarch64   | Windows x86_64 | Windows WSL2 x86_64 |
|------------|--------------|---------------|---------------|----------------|---------------------|
| CPU        | 예           | 예            | 예            | 예             | 예                  |
| NVIDIA GPU | 예           | 예            | 해당사항 없음 | 아니오         | 실험적              |
| Google TPU | 예           | 해당사항 없음 | 해당사항 없음 | 해당사항 없음  | 해당사항 없음       |
| AMD GPU    | 예           | 아니오        | 해당사항 없음 | 아니오         | 실험적              |
| Apple GPU  | 해당사항 없음 | 아니오       | 실험적        | 해당사항 없음  | 해당사항 없음       |
| Intel GPU  | 실험적       | 해당사항 없음 | 해당사항 없음 | 아니오         | 아니오              |


### 설치 방법

| 플랫폼          | 설치 명령                                                                                                       |
|-----------------|-----------------------------------------------------------------------------------------------------------------|
| CPU             | `pip install -U jax`                                                                                            |
| NVIDIA GPU      | `pip install -U "jax[cuda13]"`                                                                                  |
| Google TPU      | `pip install -U "jax[tpu]"`                                                                                     |
| AMD GPU (Linux) | `pip install -U "jax[rocm]" --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/` |
| Intel GPU       | `pip install -U "jax[oneapi]"`|

다른 설치 방법은 [문서](https://docs.jax.dev/en/latest/installation.html)를 참고하세요. 소스 컴파일, Docker를 사용한 설치, 다른 CUDA 버전 사용, 커뮤니티가 지원하는 conda 빌드, 자주 묻는 질문에 대한 답변을 담고 있습니다.

## JAX 인용

이 저장소를 인용하려면 다음을 사용하세요:

```
@software{jax2018github,
  author = {James Bradbury and Roy Frostig and Peter Hawkins and Matthew James Johnson and Yash Katariya and Chris Leary and Dougal Maclaurin and George Necula and Adam Paszke and Jake Vander{P}las and Skye Wanderman-{M}ilne and Qiao Zhang},
  title = {{JAX}: composable transformations of {P}ython+{N}um{P}y programs},
  url = {http://github.com/jax-ml/jax},
  version = {0.3.13},
  year = {2018},
}
```

위 bibtex 항목에서 이름은 알파벳순이고, 버전 번호는 [jax/version.py](https://github.com/jax-ml/jax/blob/main/jax/version.py)의 값을 사용하도록 되어 있으며, 연도는 프로젝트가 오픈소스로 공개된 해입니다.

자동 미분과 XLA 컴파일만 지원하던 초기 버전의 JAX는 [SysML 2018에 발표된 논문](https://mlsys.org/Conferences/2019/doc/2018/146.pdf)에 설명되어 있습니다. 현재 JAX의 아이디어와 기능을 더 포괄적이고 최신 상태로 다루는 논문을 준비하고 있습니다.

## 참고 문서

JAX API에 대한 자세한 내용은 [참고 문서](https://docs.jax.dev/)를 확인하세요.

JAX 개발자로 시작하려면 [개발자 문서](https://docs.jax.dev/en/latest/developer.html)를 확인하세요.
