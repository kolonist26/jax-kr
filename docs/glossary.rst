용어집
======

.. glossary::

    Array
      배열. JAX에서 :class:`numpy.ndarray`\ 에 해당하는 객체입니다. :class:`jax.Array`\ 를 참고하세요.

    CPU
      *중앙 처리 장치*\ (Central Processing Unit)의 약자로, 대부분의 컴퓨터에서 사용하는 표준 연산 아키텍처입니다. JAX는 CPU에서도 계산을 실행할 수 있지만, 대개 :term:`GPU`\ 와 :term:`TPU`\ 에서 훨씬 나은 성능을 얻습니다.

    Device
      장치. JAX가 계산을 수행하는 데 사용하는 :term:`CPU`, :term:`GPU`, :term:`TPU`\ 를 통틀어 이르는 말입니다.

    forward-mode autodiff
      순방향 모드 자동 미분. :term:`JVP`\ 를 참고하세요.

    functional programming
      함수형 프로그래밍. :term:`순수 함수<pure function>`\ 를 적용하고 조합해 프로그램을 정의하는 프로그래밍 패러다임입니다. JAX는 함수형 프로그램과 함께 사용하도록 설계되었습니다.

    GPU
      *그래픽 처리 장치*\ (Graphical Processing Unit)의 약자입니다. 원래는 화면에 이미지를 렌더링하는 연산에 특화되어 있었지만, 지금은 훨씬 범용적으로 쓰입니다. JAX는 GPU를 활용해 배열 연산을 빠르게 수행할 수 있습니다(:term:`CPU`\ 와 :term:`TPU`\ 도 참고).

    jaxpr
      *JAX 표현식*\ (JAX expression)을 줄인 말로, JAX가 생성하는 계산의 중간 표현입니다. jaxpr은 컴파일과 실행을 위해 :term:`XLA`\ 로 전달됩니다. 자세한 설명과 예제는 :ref:`jax-internals-jaxpr`\ 을 참고하세요.

    JIT
      *Just In Time* 컴파일의 약자입니다. JAX에서 JIT은 일반적으로 배열 연산을 :term:`XLA`\ 로 컴파일하는 것을 가리키며, 대개 :func:`jax.jit`\ 을 사용합니다.

    JVP
      *야코비안-벡터 곱*\ (Jacobian Vector Product)의 약자로, *순방향 모드* 자동 미분이라고도 합니다. 자세한 내용은 :ref:`jax-301-jvp`\ 를 참고하세요. JAX에서 JVP는 :func:`jax.jvp`\ 로 구현된 :term:`변환 <transformation>`\ 입니다. :term:`VJP`\ 도 참고하세요.

    primitive
      프리미티브. JAX 프로그램에서 사용하는 계산의 기본 단위입니다. :mod:`jax.lax`\ 의 함수는 대부분 개별 프리미티브를 나타냅니다. 계산을 :term:`jaxpr`\ 로 표현할 때 jaxpr의 각 연산이 프리미티브입니다.

    pure function
      순수 함수. 출력이 오직 입력에만 의존하고 부수 효과가 없는 함수입니다. JAX의 :term:`변환 <transformation>` 모델은 순수 함수와 함께 동작하도록 설계되었습니다. :term:`함수형 프로그래밍 <functional programming>`\ 도 참고하세요.

    pytree
      튜플, 리스트, 딕셔너리를 비롯해 배열 값을 담는 더 일반적인 컨테이너를 JAX가 일관된 방식으로 다룰 수 있게 해 주는 추상화입니다. 자세한 설명은 :ref:`jax-101-pytrees`\ 를 참고하세요.

    reverse-mode autodiff
      역방향 모드 자동 미분. :term:`VJP`\ 를 참고하세요.

    SPMD
      *단일 프로그램 다중 데이터*\ (Single Program Multi Data)의 약자로, 같은 계산(예: 신경망의 순방향 패스)을 서로 다른 입력 데이터(예: 배치 안의 서로 다른 입력)에 대해 서로 다른 장치(예: 여러 TPU)에서 병렬로 실행하는 병렬 계산 기법입니다. :func:`jax.pmap`\ 은 SPMD 병렬화를 구현하는 JAX :term:`변환 <transformation>`\ 입니다.

    static
      정적. :term:`JIT` 컴파일에서 트레이싱되지 않는 값을 말합니다(:term:`트레이서 <Tracer>` 참고). 정적 값에 대해 컴파일 시점에 수행하는 계산을 가리키기도 합니다.

    TPU
      *텐서 처리 장치*\ (Tensor Processing Unit)의 약자로, 딥러닝 애플리케이션에서 사용하는 N차원 텐서 연산을 빠르게 수행하도록 특별히 설계된 칩입니다. JAX는 TPU를 활용해 배열 연산을 빠르게 수행할 수 있습니다(:term:`CPU`\ 와 :term:`GPU`\ 도 참고).

    Tracer
      트레이서. Python 함수가 수행하는 연산의 순서를 알아내기 위해 JAX :term:`배열 <Array>` 대신 사용하는 객체입니다. JAX 내부에서는 `jax.core.Tracer` 클래스로 구현되어 있습니다.

    transformation
      변환. 고차 함수, 즉 함수를 입력으로 받아 변환된 함수를 출력하는 함수입니다. JAX의 변환으로는 :func:`jax.jit`, :func:`jax.vmap`, :func:`jax.grad` 등이 있습니다.

    VJP
      *벡터-야코비안 곱*\ (Vector Jacobian Product)의 약자로, *역방향 모드* 자동 미분이라고도 합니다. 자세한 내용은 :ref:`jax-301-vjp`\ 를 참고하세요. JAX에서 VJP는 :func:`jax.vjp`\ 로 구현된 :term:`변환 <transformation>`\ 입니다. :term:`JVP`\ 도 참고하세요.

    XLA
      *가속 선형 대수*\ (Accelerated Linear Algebra)의 약자로, 선형 대수 연산을 위한 도메인 특화 컴파일러이며 :term:`JIT` 컴파일된 JAX 코드의 주요 백엔드입니다. https://www.openxla.org/xla/ 를 참고하세요.

    weak type
      약한 타입. Python 스칼라와 같은 타입 승격 의미론을 갖는 JAX 데이터 타입입니다. :ref:`weak-types`\ 를 참고하세요.
