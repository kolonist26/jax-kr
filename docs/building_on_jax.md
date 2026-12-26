# JAX를 기반으로 개발하기

<!--* freshness: { reviewed: '2024-05-03' } *-->

JAX의 고급 사용법을 배우는 좋은 방법은 다른 라이브러리가 JAX를 어떻게 사용하는지 살펴보는 것입니다. JAX를 API에 어떻게 통합하는지, 수학적으로 어떤 기능을 더하는지, 계산 속도를 높이는 데 어떻게 활용하는지 볼 수 있습니다.


다음은 여러 분야와 소프트웨어 패키지에서 JAX의 기능으로 가속 계산을 정의하는 예입니다.

## 기울기 계산
기울기를 쉽게 계산할 수 있다는 점은 JAX의 핵심 기능입니다. [JaxOpt 라이브러리](https://github.com/google/jaxopt)는 [소스 코드](https://github.com/google/jaxopt/blob/main/jaxopt/_src/base.py#LL87C30-L87C44)의 여러 최적화 알고리즘에서 value and grad를 직접 활용합니다.

위에서 언급한 Dynamax와 Optax의 조합도 마찬가지로, 과거에는 어려웠던 추정 방법을 기울기 덕분에 사용할 수 있게 된 사례입니다: [Optax를 사용한 최대 우도 추정](https://probml.github.io/dynamax/notebooks/linear_gaussian_ssm/lgssm_learning.html).

## 여러 종류의 장치에서 단일 코어 계산 속도 향상
JAX로 정의한 모델은 JIT 컴파일을 통해 단일 계산의 속도를 높일 수 있습니다. 컴파일된 같은 코드를 CPU 장치로 보낼 수도 있고, 추가적인 속도 향상을 위해 GPU나 TPU 장치로 보낼 수도 있으며, 대개 코드를 더 바꿀 필요가 없습니다. 덕분에 개발에서 프로덕션까지 작업이 매끄럽게 이어집니다. Dynamax에서는 선형 상태 공간 모델 솔버에서 계산 비용이 큰 부분을 [JIT 컴파일](https://github.com/probml/dynamax/blob/main/dynamax/linear_gaussian_ssm/models.py#L579)합니다. 더 복잡한 예로 PyTensor는 JAX 함수를 동적으로 구성한 다음 [구성된 함수를 JIT 컴파일](https://github.com/pymc-devs/pytensor/blob/main/pytensor/link/jax/linker.py#L64)합니다.

## 병렬화를 통한 단일 및 다중 컴퓨터 속도 향상
JAX의 또 다른 장점은 `pmap`과 `vmap` 함수 호출이나 데코레이터로 계산을 간단하게 병렬화할 수 있다는 것입니다. Dynamax에서는 [VMAP 데코레이터](https://github.com/probml/dynamax/blob/main/dynamax/linear_gaussian_ssm/parallel_inference.py#L89)로 상태 공간 모델을 병렬화합니다. 다중 객체 추적이 이러한 활용의 실제 예입니다.

## 자신 또는 사용자의 워크플로에 JAX 코드 통합하기
JAX는 조합하기 쉬워 여러 방식으로 사용할 수 있습니다. 사용자가 모든 계산을 직접 정의하는 독립형 방식으로 사용할 수도 있고, 특정 기능을 제공하는 JAX 기반 라이브러리를 사용하는 방식도 있습니다. 이러한 라이브러리는 신경망이나 상태 공간 모델 등 특정 유형의 모델을 정의하기도 하고, 최적화 같은 특정 기능을 제공하기도 합니다. 각 방식의 구체적인 예는 다음과 같습니다.

### 직접 사용
이 웹사이트 곳곳에서 볼 수 있듯이 JAX를 직접 가져와 모델을 "처음부터" 만들 수 있습니다. 예를 들어 {ref}`JAX 101 튜토리얼 <jax-101>`이나 [JAX로 만드는 신경망](https://docs.jax.dev/en/latest/notebooks/neural_network_with_tfds_data.html)을 참고하세요. 풀려는 문제에 맞는 기존 코드를 찾을 수 없거나 코드베이스의 의존성을 줄이고 싶을 때 가장 좋은 선택일 수 있습니다.

### JAX를 드러내는 조합 가능한 도메인 특화 라이브러리
또 다른 일반적인 방식은 모델 정의나 특정 유형의 계산처럼 미리 만들어진 기능을 제공하는 패키지입니다. 이러한 패키지를 적절히 조합하면 모델을 정의하고 파라미터를 추정하는 전체 워크플로를 구성할 수 있습니다.

한 가지 예는 신경망 구성을 단순하게 해 주는 [Flax](https://github.com/google/flax)입니다. Flax는 보통 [Optax](https://github.com/deepmind/optax)와 함께 사용하며, Flax가 신경망 아키텍처를 정의하고 Optax가 최적화와 모델 적합 기능을 제공합니다.

또 다른 예는 상태 공간 모델을 쉽게 정의할 수 있는 [Dynamax](https://github.com/probml/dynamax)입니다. Dynamax에서는 [Optax를 사용한 최대 우도법](https://probml.github.io/dynamax/notebooks/linear_gaussian_ssm/lgssm_learning.html)으로 파라미터를 추정하거나, [Blackjax의 MCMC](https://probml.github.io/dynamax/notebooks/linear_gaussian_ssm/lgssm_hmc.html)로 전체 베이즈 사후 분포를 추정할 수 있습니다.

그 밖의 예로 차분 프라이버시 머신러닝을 위한 [JAX Privacy](https://github.com/google-deepmind/jax_privacy)와 노이즈를 고려한 그래프 모델 추정을 위한 [MBI](https://github.com/ryan112358/mbi)가 있습니다.

### JAX를 사용자에게 완전히 숨기는 방식
다른 라이브러리는 모델에 특화된 자체 API로 JAX를 완전히 감쌉니다. PyMC와 [Pytensor](https://github.com/pymc-devs/pytensor)가 그 예입니다. 사용자는 JAX를 직접 "보지" 않고, PyMC 전용 API로 감싼 [JAX 함수](https://pytensor.readthedocs.io/en/latest/extending/creating_a_numba_jax_op.html)를 사용하게 됩니다.
