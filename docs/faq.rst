자주 묻는 질문(FAQ)
===================

.. comment Sphinx용 RST 입문서: https://thomas-cokelaer.info/tutorials/sphinx/rest_syntax.html
.. comment 여기서 참조하는 링크입니다. 참조할 때는 `JAX - The Sharp Bits`_ (끝에 밑줄)을 사용하세요.

.. _JAX - The Sharp Bits: https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html

자주 묻는 질문에 대한 답변을 이곳에 모으고 있습니다. 기여를 환영합니다!

``jit``\ 을 적용하면 함수의 동작이 바뀝니다
-------------------------------------------

:func:`jax.jit`\ 을 사용한 뒤 Python 함수의 동작이 바뀌었다면, 그 함수가 전역 상태를 사용하거나 부수 효과를 가지고 있을 수 있습니다. 다음 코드의 ``impure_func``\ 는 전역 변수 ``y``\ 를 사용하고, ``print`` 때문에 부수 효과가 있습니다::

    y = 0

    # @jit   # jit을 적용하면 동작이 달라짐
    def impure_func(x):
      print("Inside:", y)
      return x + y

    for y in range(3):
      print("Result:", impure_func(y))

``jit``\ 이 없으면 출력은 다음과 같습니다::

    Inside: 0
    Result: 0
    Inside: 1
    Result: 2
    Inside: 2
    Result: 4

``jit``\ 을 적용하면 다음과 같습니다::

    Inside: 0
    Result: 0
    Result: 1
    Result: 2

:func:`jax.jit`\ 을 적용하면 함수는 Python 인터프리터로 한 번 실행되고, 이때 ``Inside``\ 가 출력되며 ``y``\ 의 첫 번째 값이 관찰됩니다. 그런 다음 함수는 컴파일되어 캐싱되고, 서로 다른 ``x`` 값으로 여러 번 실행되지만 ``y``\ 는 처음 관찰된 값 그대로입니다.

더 읽을거리:

  * `JAX의 날카로운 모서리(The Sharp Bits) <JAX - The Sharp Bits_>`_

.. _faq-jit-numerics:

``jit``\ 을 적용하면 출력의 정확한 수치가 바뀝니다
--------------------------------------------------
함수를 :func:`jit`\ 으로 감싸면 출력이 달라질 수 있다는 사실에 놀라는 사용자가 있습니다. 예를 들면 다음과 같습니다:

>>> from jax import jit
>>> import jax.numpy as jnp
>>> def f(x):
...   return jnp.log(jnp.sqrt(x))
>>> x = jnp.pi
>>> print(f(x))
0.572365

>>> print(jit(f)(x))
0.5723649

출력의 이 미세한 차이는 XLA 컴파일러 내부의 최적화에서 비롯됩니다. XLA는 전체 계산을 더 효율적으로 만들기 위해 컴파일 중에 특정 연산을 재배열하거나 생략하기도 합니다.

이 경우 XLA는 로그의 성질을 이용해 ``log(sqrt(x))``\ 를 ``0.5 * log(x)``\ 로 바꿉니다. 수학적으로 똑같은 표현식이지만 원래보다 더 효율적으로 계산할 수 있습니다. 출력이 달라지는 이유는 부동소수점 연산이 실제 수학을 가깝게 근사한 것일 뿐이므로, 같은 표현식이라도 계산 방법에 따라 결과가 미묘하게 달라질 수 있기 때문입니다.

XLA의 최적화가 훨씬 더 큰 차이를 낳는 경우도 있습니다. 다음 예를 살펴보세요:

>>> def f(mask, x):
...   return mask.astype(jnp.float32) * x
>>> mask = jnp.array(False)
>>> x = jnp.inf
>>> print(f(mask, x))
nan

>>> print(jit(f)(mask, x))
0.0

JIT 컴파일하지 않고 연산을 하나씩 실행하는 모드에서는 ``mask.astype(jnp.float32)``\ 가 먼저 ``0.0``\ 으로 계산되고, 이어서 ``0.0 * inf = nan``\ 이 됩니다. 하지만 JIT을 적용하면 XLA가 ``convert(mask) * x``\ 를 ``select(mask, x, 0.0)``\ 으로 단순화하고, ``0.0 * inf``\ 를 계산하지 않은 채 ``0.0``\ 을 반환합니다.

안타깝게도 XLA의 대수적 단순화 전체 목록은 잘 문서화되어 있지 않습니다. 하지만 C++에 익숙하고 XLA 컴파일러가 어떤 최적화를 하는지 궁금하다면 소스 코드에서 확인할 수 있습니다: `algebraic_simplifier.cc`_.

.. _faq-slow-compile:

``jit``\ 으로 데코레이트한 함수의 컴파일이 매우 느립니다
--------------------------------------------------------

이 내용은 :ref:`jax-201-slow-compilation` 절로 옮겼습니다.

.. _faq-jit-class-methods:

메서드에 ``jit``\ 을 어떻게 사용하나요?
---------------------------------------

이 내용은 :ref:`jax-jit-class-methods` 절로 옮겼습니다.

.. _faq-jax-vs-numpy:

JAX가 NumPy보다 빠른가요?
-------------------------

사용자들이 이런 벤치마크로 자주 답하려고 하는 질문 중 하나는 JAX가 NumPy보다 빠른가 하는 것입니다. 두 패키지의 차이 때문에 간단히 답할 수는 없습니다.

대략적으로 말하면 다음과 같습니다:

- NumPy 연산은 즉시, 동기적으로, CPU에서만 실행됩니다.
- JAX 연산은 즉시 실행되거나 (:func:`jit` 안에 있다면) 컴파일된 뒤 실행됩니다. 비동기로 디스패치되며(:ref:`jax-201-async-dispatch` 참고), CPU, GPU, TPU에서 실행할 수 있습니다. 각 장치의 성능 특성은 서로 크게 다르고 계속 발전하고 있습니다.

이러한 구조적 차이 때문에 NumPy와 JAX를 직접 비교하는 의미 있는 벤치마크를 만들기는 어렵습니다.

또한 이러한 차이로 인해 두 패키지는 엔지니어링의 초점도 다릅니다. 예를 들어 NumPy는 개별 배열 연산의 호출당 디스패치 오버헤드를 줄이는 데 많은 노력을 기울였습니다. NumPy의 계산 모델에서는 이 오버헤드를 피할 수 없기 때문입니다. 반면 JAX에는 디스패치 오버헤드를 피하는 방법이 여러 가지(JIT 컴파일, 비동기 디스패치, 배치 변환 등) 있으므로, 호출당 오버헤드를 줄이는 일의 우선순위가 상대적으로 낮았습니다.

이 모든 점을 고려해 요약하면 이렇습니다. CPU에서 개별 배열 연산을 마이크로벤치마크한다면, 연산당 디스패치 오버헤드가 작은 NumPy가 JAX보다 빠르다고 일반적으로 예상할 수 있습니다. 코드를 GPU나 TPU에서 실행하거나, CPU에서 JIT 컴파일된 더 복잡한 연산 시퀀스를 벤치마크한다면, JAX가 NumPy보다 빠르다고 일반적으로 예상할 수 있습니다.

``where``\ 를 사용했는데 기울기에 `NaN`\ 이 들어 있습니다
---------------------------------------------------------

정의되지 않은 값을 피하려고 ``where``\ 를 사용해 함수를 정의할 때, 주의하지 않으면 역방향 미분에서 ``NaN``\ 을 얻을 수 있습니다::

  def my_log(x):
    return jnp.where(x > 0., jnp.log(x), 0.)

  my_log(0.) ==> 0.  # 정상
  jax.grad(my_log)(0.)  ==> NaN

간단히 설명하면, ``grad`` 계산 중에 정의되지 않은 ``jnp.log(x)``\ 에 대응하는 수반값(adjoint)이 ``NaN``\ 이 되고, 이것이 ``jnp.where``\ 의 수반값에 누적됩니다. 이런 함수를 올바르게 작성하려면 부분적으로만 정의된 함수의 *안쪽*\ 에 ``jnp.where``\ 를 두어 수반값이 항상 유한하도록 해야 합니다::

  def safe_for_grad_log(x):
    return jnp.log(jnp.where(x > 0., x, 1.))

  safe_for_grad_log(0.) ==> 0.  # 정상
  jax.grad(safe_for_grad_log)(0.)  ==> 0.  # 정상

원래의 것에 더해 안쪽에도 ``jnp.where``\ 가 필요할 수 있습니다. 예를 들면 다음과 같습니다::

  def my_log_or_y(x, y):
    """Return log(x) if x > 0 or y"""
    return jnp.where(x > 0., jnp.log(jnp.where(x > 0., x, 1.)), y)


더 읽을거리:

  * `이슈: 분기 중 하나가 nan일 때 jnp.where를 통과하는 기울기 <https://github.com/jax-ml/jax/issues/1052#issuecomment-514083352>`_.
  * `where를 사용할 때 NaN 기울기를 피하는 방법 <https://github.com/tensorflow/probability/blob/master/discussion/where-nan.pdf>`_.


정렬 순서에 기반한 함수의 기울기는 왜 0인가요?
----------------------------------------------

입력의 상대적 순서에 의존하는 연산(예: ``max``, ``greater``, ``argsort`` 등)으로 입력을 처리하는 함수를 정의하면, 기울기가 모든 곳에서 0이라는 사실에 놀랄 수 있습니다. 다음 예에서는 `x`\ 가 음수이면 `0`\ 을, 양수이면 `1`\ 을 반환하는 계단 함수 `f(x)`\ 를 정의합니다::

  import jax
  import numpy as np
  import jax.numpy as jnp

  def f(x):
    return (x > 0).astype(float)

  df = jax.vmap(jax.grad(f))

  x = jnp.array([-1.0, -0.5, 0.0, 0.5, 1.0])

  print(f"f(x)  = {f(x)}")
  # f(x)  = [0. 0. 0. 1. 1.]

  print(f"df(x) = {df(x)}")
  # df(x) = [0. 0. 0. 0. 0.]

기울기가 모든 곳에서 0이라는 사실은 언뜻 혼란스러울 수 있습니다. 입력에 따라 출력이 분명히 바뀌는데 어떻게 기울기가 0일 수 있을까요? 하지만 이 경우에는 0이 올바른 결과입니다.

왜 그럴까요? 미분은 ``x``\ 가 무한소만큼 변할 때 ``f``\ 가 얼마나 변하는지를 측정한다는 점을 떠올려 보세요. ``x=1.0``\ 일 때 ``f``\ 는 ``1.0``\ 을 반환합니다. ``x``\ 에 섭동을 주어 조금 더 크거나 작게 만들어도 출력은 바뀌지 않으므로, 정의에 따라 :code:`grad(f)(1.0)`\ 은 0이어야 합니다. 0보다 큰 ``f``\ 의 모든 값에 대해서도 같은 논리가 성립합니다. 입력에 무한소의 섭동을 주어도 출력이 바뀌지 않으므로 기울기는 0입니다. 마찬가지로 0보다 작은 모든 ``x`` 값에 대해 출력은 0입니다. ``x``\ 에 섭동을 주어도 이 출력은 바뀌지 않으므로 기울기는 0입니다. 이제 까다로운 경우인 ``x=0``\ 이 남습니다. ``x``\ 를 위쪽으로 섭동하면 분명히 출력이 바뀌지만, 여기에는 문제가 있습니다. ``x``\ 의 무한소 변화가 함수 값의 유한한 변화를 낳으므로 기울기가 정의되지 않습니다. 다행히 이 경우 기울기를 측정하는 다른 방법이 있습니다. 함수를 아래쪽으로 섭동하면 출력이 바뀌지 않으므로 기울기는 0입니다. JAX를 비롯한 자동 미분 시스템은 대체로 불연속점을 이런 식으로 다룹니다. 양의 방향 기울기와 음의 방향 기울기가 일치하지 않지만 하나는 정의되고 다른 하나는 정의되지 않는다면, 정의된 쪽을 사용합니다. 이러한 기울기의 정의에 따르면, 이 함수의 기울기는 수학적으로도 수치적으로도 모든 곳에서 0입니다.

문제는 이 함수가 ``x = 0``\ 에서 불연속이라는 데서 비롯됩니다. 여기서 ``f``\ 는 본질적으로 `헤비사이드 계단 함수 <Heaviside Step Function_>`_\ 이며, `시그모이드 함수 <Sigmoid Function_>`_\ 를 매끄러운 대체재로 사용할 수 있습니다. `x`\ 가 0에서 멀 때 시그모이드는 헤비사이드 함수와 거의 같지만, ``x = 0``\ 의 불연속점을 매끄럽고 미분 가능한 곡선으로 대체합니다. :func:`jax.nn.sigmoid`\ 를 사용하면 기울기가 잘 정의된 비슷한 계산을 얻을 수 있습니다::

  def g(x):
    return jax.nn.sigmoid(x)

  dg = jax.vmap(jax.grad(g))

  x = jnp.array([-10.0, -1.0, 0.0, 1.0, 10.0])

  with np.printoptions(suppress=True, precision=2):
    print(f"g(x)  = {g(x)}")
    # g(x)  = [0.   0.27 0.5  0.73 1.  ]

    print(f"dg(x) = {dg(x)}")
    # dg(x) = [0.   0.2  0.25 0.2  0.  ]

:mod:`jax.nn` 하위 모듈에는 순위에 기반한 다른 일반적인 함수의 매끄러운 버전도 있습니다. 예를 들어 :func:`jax.numpy.argmax` 대신 :func:`jax.nn.softmax`\ 를, :func:`jax.numpy.sign` 대신 :func:`jax.nn.soft_sign`\ 을, :func:`jax.nn.relu` 대신 :func:`jax.nn.softplus`\ 나 :func:`jax.nn.squareplus`\ 를 사용할 수 있습니다.

JAX 트레이서를 NumPy 배열로 변환하려면 어떻게 하나요?
-----------------------------------------------------
변환된 JAX 함수를 런타임에 살펴보면 배열 값이 `jax.core.Tracer` 객체로 대체되어 있는 것을 볼 수 있습니다::

  @jax.jit
  def f(x):
    print(type(x))
    return x

  f(jnp.arange(5))

이 코드는 다음을 출력합니다::

  <class 'jax.interpreters.partial_eval.DynamicJaxprTracer'>

이런 트레이서(tracer)를 어떻게 일반 NumPy 배열로 되돌릴 수 있는지 묻는 경우가 많습니다. 간단히 말해 **트레이서를 NumPy 배열로 변환하는 것은 불가능합니다**. 트레이서는 주어진 형태(shape)와 dtype을 가진 *모든 가능한* 값의 추상적인 표현이고, numpy 배열은 그 추상적인 클래스의 구체적인 원소이기 때문입니다. JAX 변환의 맥락에서 트레이서가 어떻게 동작하는지에 대한 자세한 논의는 `JIT의 동작 원리 <JIT mechanics_>`_\ 를 참고하세요.

트레이서를 배열로 되돌리는 문제는 보통 런타임에 계산의 중간값에 접근하려는 다른 목적이 있을 때 생깁니다. 예를 들면 다음과 같습니다:

- 디버깅을 위해 트레이싱된 값을 런타임에 출력하고 싶다면 :func:`jax.debug.print`\ 를 고려해 보세요.
- 변환된 JAX 함수 안에서 JAX가 아닌 코드를 호출하고 싶다면 :func:`jax.pure_callback`\ 을 고려해 보세요. 예제는 `순수 콜백 예제 <Pure callback example_>`_\ 에 있습니다.
- 런타임에 배열 버퍼를 입력하거나 출력하고 싶다면(예: 파일에서 데이터를 불러오거나 배열의 내용을 디스크에 기록) :func:`jax.experimental.io_callback`\ 을 고려해 보세요. 예제는 `IO 콜백 예제 <IO callback example_>`_\ 에 있습니다.

런타임 콜백에 대한 자세한 정보와 사용 예는 `JAX의 외부 콜백 <External callbacks in JAX_>`_\ 을 참고하세요.

일부 CUDA 라이브러리를 불러오거나 초기화하지 못하는 이유는 무엇인가요?
----------------------------------------------------------------------

동적 라이브러리를 찾을 때 JAX는 일반적인 `동적 링커 검색 패턴 <dynamic linker search pattern_>`_\ 을 사용합니다. JAX는 pip로 설치된 NVIDIA CUDA 패키지의 JAX 기준 상대 위치를 가리키도록 :code:`RPATH`\ 를 설정하므로, 이 패키지들이 설치되어 있으면 우선적으로 사용합니다. :code:`ld.so`\ 가 일반적인 검색 경로에서 CUDA 런타임 라이브러리를 찾지 못한다면, 해당 라이브러리의 경로를 :code:`LD_LIBRARY_PATH`\ 에 명시적으로 포함해야 합니다. CUDA 파일을 찾을 수 있도록 하는 가장 쉬운 방법은 표준 :code:`jax[cuda_12]` 설치 옵션에 포함된 :code:`nvidia-*-cu12` pip 패키지를 설치하는 것입니다.

런타임 라이브러리를 찾을 수 있게 해 두었는데도 라이브러리를 불러오거나 초기화할 때 문제가 생기는 경우가 간혹 있습니다. 흔한 원인은 단순히 런타임에 CUDA 라이브러리를 초기화할 메모리가 부족한 것입니다. JAX가 더 빠른 실행을 위해 현재 사용 가능한 장치 메모리를 너무 크게 미리 할당하면, 런타임 CUDA 라이브러리 초기화에 쓸 메모리가 부족해질 수 있습니다.

JAX 인스턴스를 여러 개 실행하거나, 자체적으로 메모리를 미리 할당하는 TensorFlow와 JAX를 함께 실행하거나, 다른 프로세스가 GPU를 많이 사용하고 있는 시스템에서 JAX를 실행할 때 특히 이런 문제가 생기기 쉽습니다. 확실하지 않다면 사전 할당량을 줄여 프로그램을 다시 실행해 보세요. :code:`XLA_PYTHON_CLIENT_MEM_FRACTION`\ 을 기본값인 :code:`.75`\ 보다 줄이거나 :code:`XLA_PYTHON_CLIENT_PREALLOCATE=false`\ 로 설정하면 됩니다. 자세한 내용은 `JAX GPU 메모리 할당 <JAX GPU memory allocation_>`_ 페이지를 참고하세요.

.. _faq-benchmark:

JAX 코드 벤치마크하기
---------------------

이 내용은 :ref:`jax-201-benchmarking` 절로 옮겼습니다.

.. _faq-donation:

버퍼 기부
---------

이 내용은 :ref:`jax-201-buffer-donation` 절로 옮겼습니다.


.. _JIT mechanics: https://docs.jax.dev/en/latest/notebooks/thinking_in_jax.html#jit-mechanics-tracing-and-static-variables
.. _External callbacks in JAX: https://docs.jax.dev/en/latest/notebooks/external_callbacks.html
.. _Pure callback example: https://docs.jax.dev/en/latest/notebooks/external_callbacks.html#example-pure-callback-with-custom-jvp
.. _IO callback example: https://docs.jax.dev/en/latest/notebooks/external_callbacks.html#exploring-jax-experimental-io-callback
.. _Heaviside Step Function: https://en.wikipedia.org/wiki/Heaviside_step_function
.. _Sigmoid Function: https://en.wikipedia.org/wiki/Sigmoid_function
.. _algebraic_simplifier.cc: https://github.com/openxla/xla/blob/33f815e190982dac4f20d1f35adb98497a382377/xla/hlo/transforms/simplifiers/algebraic_simplifier.cc#L4851
.. _JAX GPU memory allocation: https://docs.jax.dev/en/latest/gpu_memory_allocation.html
.. _dynamic linker search pattern: https://man7.org/linux/man-pages/man8/ld.so.8.html
