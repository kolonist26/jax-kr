=========
학습 쿡북
=========

전통적으로 머신러닝 코드베이스는 크고 복잡한 모델을 학습할 때 필요한 각종 관리 작업과 파라미터 처리를 라이브러리에 맡겨 왔습니다. 이런 라이브러리는 편리하지만, JAX가 제공하는 핵심 기능과 핵심 API를 추상화 뒤로 가려 버릴 수 있습니다. 따라서 이 쿡북의 목적은 단순하면서도 성능이 높은 머신러닝 학습 코드를 JAX로 직접 작성하는 모범 사례(또는 "레시피")를 보여 주는 것입니다. 아래에 정리한 패턴을 따르면, 머신러닝 워크로드가 성능과 다루기 쉬움(tractability) 면에서 JAX 컴파일러(XLA)를 최대한 활용할 준비를 갖추게 됩니다. 대부분의 학습 스크립트는 대략 다음과 같은 구조를 따릅니다:

.. tagged-block:: the-training-cookbook.py train-loop

위 코드의 각 줄에 대해 모범 사례를 설명하고, 단순하면서도 놀라울 만큼 성능이 좋은 JAX 코드를 작성할 수 있도록 마련해 둔 핵심 기술을 소개하겠습니다. 위 코드는 그 자체로 완결되어 온전히 동작하는 `동반 스크립트 <https://github.com/jax-ml/jax/blob/main/docs/the-training-cookbook.py>`_\ 의 일부입니다. 이 스크립트에서는 `Vaswani et al. (2017) <https://arxiv.org/abs/1706.03762>`_\ 의 Transformer 디코더를 초기화하고, 다음 토큰 예측을 위한 학습 손실과 `Adam 옵티마이저 <https://arxiv.org/abs/1412.6980>`_\ 를 순수 JAX로 정의합니다. 이 코드는 TPU, CPU, GPU는 물론 단일 호스트와 멀티 호스트 시스템 모두에 적합합니다. 그래서 이 문서에서는 TPU든 GPU든 CPU든 JAX가 주로 산술 연산을 수행하는 하드웨어를 가리킬 때 *장치(device)*\ 와 *가속기(accelerator)*\ 라는 용어를 같은 뜻으로 쓰고, 호스트 CPU만 사용해 수행하는 연산을 가리킬 때는 *호스트 시스템(host system)*\ 이라는 용어를 씁니다. 이 가이드에서는 빠른 진행을 위해 JAX API의 여러 측면을 간단히만 짚고 넘어갑니다. 자세한 내용은 API 문서에서 여유 있게 살펴볼 수 있습니다. 하지만 이어지는 내용 대부분을 제대로 이해하려면 반드시 자세히 짚고 넘어가야 할 JAX의 핵심 개념이 하나 있습니다.

장치 메시와 샤딩
----------------

JAX는 `단일 프로그램 다중 데이터(SPMD) <https://en.wikipedia.org/wiki/Single_program,_multiple_data>`_ 병렬 모델을 사용합니다. 즉, 여러 장치에서 실행되는 단일 프로그램을 작성하고, 각 장치가 데이터의 어느 부분을 담당할지는 애너테이션으로 지정합니다. 여기에 쓰이는 두 가지 주요 개념이 :class:`jax.sharding.Mesh`\ 와 :class:`jax.P`\ 입니다.

장치 메시
~~~~~~~~~
:class:`jax.sharding.Mesh`\ 는 모든 가속기를 NumPy ``ndarray``\ 로 배치하고, 이 장치 배열의 각 축에 문자열 이름을 붙인 것입니다. 배열을 사용하는 이유는 배열을 장치에 어떻게 분할할지를 아주 편리하게 표기할 수 있기 때문입니다. 이 소개 글에서는 순서가 있는 딕셔너리 표기 [#ordered]_\ 를 사용하겠습니다. 즉 ``{"x": 2, "y": 4}``\ 는 형태(shape)가 ``(2, 4)``\ 이고 축 이름이 ``"x"``\ 와 ``"y"``\ 인 장치 메시를 가리킵니다. 배열 ``param``\ 을 샤딩하려면 :class:`jax.P`\ 를 붙입니다. 이는 배열의 차원 수와 길이가 같고 ``str | None`` 요소로 이루어진 튜플입니다. ``jax.P``\ 는 배열의 어느 축을 장치의 어느 축에 걸쳐 샤딩할지 지정합니다. 샤딩 표기법과 샤딩된 계산에 대한 더 자세한 설명은 :ref:`jax-201-sharding`\ 에 있습니다. 데이터 병렬, 완전 샤딩 데이터 병렬, 기본적인 텐서 병렬 같은 흔한 샤딩 전략은 :ref:`achieving-high-performance`\ 에서 다룹니다.

.. admonition:: 예시

    ``{"x": 2, "y": 4}`` 장치 메시와 형태가 ``(32, 64, 64, 128)``\ 인 배열 ``param``\ 이 있다고 합시다. 이 배열을 ``jax.P(None, "x", "y", None)``\ 으로 샤딩하면 크기가 ``(32, 32, 16, 128)``\ 인 샤드들이 장치에 분산됩니다. ``None``\ 은 해당 축을 샤딩하지 않는다는 뜻입니다. JAX는 뒤쪽 축을 암묵적으로 브로드캐스팅하므로, 똑같은 샤딩을 ``jax.P(None, "x", "y")``\ 로 더 간결하게 표현할 수 있습니다. 따라서 (차원이 몇 개든) 완전히 복제된 배열은 줄여서 ``jax.P()``\ 로 나타냅니다.

.. admonition:: 예시

    더 복잡한 메시 구조는 장치의 통신 계층과 맞출 때 편리합니다. 호스트 간 통신은 보통 가속기 간 통신보다 느립니다. GPU가 8개씩 연결된 호스트 머신이 두 대 있다고 합시다. 이 장치들을 ``{"host": 2, "gpu": 8}`` 메시로 배치할 수 있습니다. 그러면 파라미터를 다음과 같이 샤딩할 수 있습니다:

    .. code-block:: python

        param = jnp.zeros((256, 192), out_sharding=jax.P("gpu", None))

    ``param`` 전체는 두 번 복제되지만, 각 호스트 안에서는 로컬에 연결된 GPU 8개에 걸쳐 나뉘어 각 GPU가 형태 ``(32, 192)``\ 인 샤드를 HBM에 저장합니다. 이 방식은 :ref:`fsdp-sharding`\ 에 특히 유용합니다.


.. _train-state-initialization:

학습 상태 초기화
----------------

.. tagged-block:: the-training-cookbook.py get-train-state
   :hl_lines: 4

시작하기 전에 가장 먼저 할 일은 학습 상태(train state)를 설정하는 것입니다. 학습 상태는 (당연하게도) 학습 과정에서 *상태를 가진* 모든 측면을 담습니다. 여기에는 보통 최소한 모델 파라미터와 옵티마이저 상태가 포함됩니다. 여기서는 이 함수를 다음과 같은 구조로 작성했습니다(물론 다르게 구성해도 됩니다):

1. 모델 파라미터를 담을 중첩 딕셔너리들을 만든 다음

2. 그 파라미터들에 :func:`jax.tree.map`\ 을 적용해, 함께 쓰일 옵티마이저 상태를 담을 비슷한 중첩 딕셔너리들을 만듭니다. (자세한 내용은 `아래 <#optimizer-initialization>`_\ 에서 다룹니다.)

.. _parameter-initialization:

파라미터 초기화
~~~~~~~~~~~~~~~
.. tagged-block:: the-training-cookbook.py get-train-state
   :hl_lines: 4

파라미터를 초기화하기 위해, 신경망의 의미 단위에 대응하는 중첩 딕셔너리들을 만듭니다. PyTorch나 Flax 같은 레이어 기반 라이브러리를 사용한다면 이들은 신경망 레이어에 대응할 것입니다. 사실 이 예제는 완전히 평탄화된 딕셔너리 하나로도 충분하지만, 중첩 방식은 JAX의 일부 API와 함께 쓰기에도, 코드를 구조화하기에도 편리합니다.

.. tagged-block:: the-training-cookbook.py get-param-state

``get_param_state`` 함수는 :mod:`jax.nn.initializers`\ 가 제공하는 ``constant``\ 와 ``he_normal`` 팩토리를 사용합니다. 이 팩토리들은 *초기화 함수(initializer)*\ 를 반환합니다. 초기화 함수는 다음 프로토콜을 따르는 함수입니다:

.. code-block:: python

    class Initializer(Protocol):
        def __call__(self, key, shape, dtype, out_sharding) -> jax.Array:
            ...

JAX는 함수형 스타일이므로 모든 무작위성을 명시적으로 처리해야 합니다(:ref:`jax-101-random` 참고). 그래서 PRNG 키를 내놓는 작은 이터레이터를 준비합니다. 그런 다음 ``params`` 중첩 딕셔너리의 각 위치에서, ``Config`` 클래스에 있는 파라미터의 형태, dtype, 샤딩을 전달해 파라미터를 초기화합니다.

.. note::

    여기서 샤딩을 지정하면 각 파라미터의 각 샤드가 장치 메시에서 실제로 있어야 할 장치에 바로 초기화됩니다. 따라서 불필요한 호스트-장치 전송이 일어나지 않고, 모델이 시스템 메모리에 다 들어가지 않는 경우에는 메모리 부족 오류도 피할 수 있습니다.

.. _optimizer-initialization:

옵티마이저 초기화
~~~~~~~~~~~~~~~~~
.. tagged-block:: the-training-cookbook.py get-train-state
   :hl_lines: 5

옵티마이저 상태를 설정하는 일은 모델 파라미터를 만들 때보다 조금 덜 단순합니다. `Adam 옵티마이저 <https://arxiv.org/abs/1412.6980>`_\ 는 파라미터마다 ``mu``, ``nu``, ``count``\ 라는 세 가지 최적화 상태를 관리해야 합니다. 가장 단순한 것은 ``count``\ 로, 지금까지 수행한 학습 스텝 수를 저장합니다. 이는 Adam 업데이트의 편향을 보정하는 데 쓰이는 스칼라일 뿐입니다. ``mu``\ 와 ``nu`` 상태는 짝이 되는 파라미터 ``param``\ 과 형태, dtype, 샤딩이 같은 배열입니다. [#zeros_like]_

.. tagged-block:: the-training-cookbook.py get-adam-state

:func:`jax.tree.map`\ 을 사용하면 ``train_state.params``\ 의 항목들을 순회합니다. 파라미터마다 대응하는 Adam 상태를 만들고, 그 결과 ``train_state.params``\ 의 구조를 그대로 본뜬 새 중첩 딕셔너리가 생깁니다. 이 새 구조의 각 리프에는 대응하는 파라미터의 옵티마이저 상태가 들어 있습니다.

학습 스텝(함수 변환)
--------------------

.. tagged-block:: the-training-cookbook.py train-step

학습 스텝에서는 현재 파라미터에 대한 모델의 기울기를 계산하고, 이 기울기와 옵티마이저를 사용해 파라미터를 업데이트합니다. JAX에서는 모델의 순방향 패스를 정의한 다음 JAX의 함수 변환을 활용해 역방향 패스를 자동으로 생성하고, 이를 사용해 기울기를 계산하고 업데이트를 수행합니다.

.. _model-forward-pass:

모델 순방향 패스
~~~~~~~~~~~~~~~~

.. tagged-block:: the-training-cookbook.py model-apply

``out_sharding`` 애너테이션을 지정했다는 점만 빼면 모델의 순방향 패스에 특별한 점은 거의 없습니다. 이 애너테이션은 연산을 실행한 뒤 결과의 샤딩이 어떠해야 하는지 선언합니다. 컴파일러는 이러한 활성화 값(activation) 샤딩과 `모델을 초기화 <#parameter-initialization>`_\ 할 때 지정한 파라미터 샤딩을 함께 사용해, 파라미터와 활성화 값을 장치 간에 실어 나르는 `통신 집합 연산(collective) <https://en.wikipedia.org/wiki/Collective_operation>`_\ 을 동적으로 삽입합니다. 샤딩 전략을 잘 선택하면 성능이 매우 뛰어난 학습(및 추론) 코드를 만들 수 있습니다. 대부분의 용도에 맞는 표준 전략 몇 가지는 :ref:`achieving-high-performance` 절에서 다룹니다. 샤딩 전략 설계의 바탕이 되는 원리에 대한 자세한 논의는 `The Scaling Cookbook <https://jax-ml.github.io/scaling-book/>`_\ 을 참고하세요.

기울기와 옵티마이저 업데이트
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. tagged-block:: the-training-cookbook.py train-step
   :hl_lines: 3-6

기울기를 계산하기 위해 학습 손실을 정의합니다. 학습 손실은 파라미터의 함수로, 현재 ``train_state`` 파라미터를 쓰는 모델이 데이터를 얼마나 잘 설명하는지를 요약한 스칼라를 반환합니다.

.. tagged-block:: the-training-cookbook.py train-step 8

이 함수를 :func:`jax.value_and_grad`\ 에 전달하면, 스칼라 값과 ``params``\ 에서 평가한 ``loss_fn``\ 의 기울기를 함께 반환하는 함수로 변환됩니다(각각 *value*\ 와 *grad*\ 입니다). 파라미터를 중첩 딕셔너리들로 정의했으므로 기울기도 파라미터의 구조를 그대로 본뜬 중첩 딕셔너리들이 됩니다. 반면 옵티마이저 상태에는 파라미터별 옵티마이저 상태에 해당하는 더 깊은 중첩 딕셔너리가 추가로 들어 있다는 점을 떠올려 보세요. 설명을 읽기 전에 잠시 시간을 내어 다음 함수 호출의 의미가 무엇일지 생각해 보세요:

.. tagged-block:: the-training-cookbook.py train-step 9

``adam_apply`` 함수의 호출 시그니처를 살펴보면 힌트를 얻을 수 있습니다:

.. tagged-block:: the-training-cookbook.py adam-apply

``train_state.params``\ 가 첫 번째 인자이므로 :func:`jax.tree.map`\ 은 이 인자의 트리 구조를 기준으로 매핑을 진행합니다. [#prefix_tree]_ 즉 ``train_state.opt``\ 는 ``train_state.params``\ 의 리프 깊이까지만 순회합니다. 따라서 각 파라미터의 옵티마이저 상태는 완전한 서브트리로 전달되며, ``adam_apply`` 안에서 주어진 ``param``\ 에 관련된 모든 상태(``mu``\ 와 ``nu`` 등)에 쉽게 접근할 수 있습니다.

.. tip::

    모델의 파라미터마다 다른 최적화 알고리즘과 상태를 사용하고 싶다면(또는 일부 파라미터를 고정하고 싶다면), ``adam_apply``\ 의 본문을 수정하고 :func:`jax.tree.map`\ 을 :func:`jax.tree_util.tree_map_with_path`\ 로 바꾸면 됩니다. 이 함수를 쓰면 피연산자 함수가 파라미터에 따라 동작을 달리할 수 있습니다.

학습 루프
---------
.. tagged-block:: the-training-cookbook.py train-loop
   :hl_lines: 11-13

학습하는 동안에는 두 주역인 호스트 시스템과 가속기 사이의 데이터 흐름을 조율해야 합니다. 두 시스템이 매끄럽게 맞물려 돌아가게 하는 것이 고성능 학습 코드를 작성하는 핵심입니다. 보통은 Python `GIL <https://en.wikipedia.org/wiki/Global_interpreter_lock>`_\ 이 큰 걸림돌이 되겠지만, JAX는 :ref:`비동기 디스패치 <jax-201-async-dispatch>` 패러다임을 채택해 이 문제를 우회하므로 이런 조율을 쉽게 해낼 수 있습니다. 다만 이 패러다임을 활용하려면 학습 스텝을 구성할 때 코드가 어떻게 실행될지 신경 써야 합니다.

비동기 디스패치로 효율 높이기
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
호스트 시스템이 수행하는 가장 중요한 작업 중 하나는 가속기가 데이터를 기다리는 일이 없도록 데이터를 가져와 가속기에 올려 두는 것입니다. 학습 스텝 사이에 가속기가 할 일 없이 기다리는 시간을 *스텝 버블(step bubble)*\ 이라고 합니다. 비동기 디스패치를 활용하면 스텝 버블을 최소화할 수 있습니다. ``record_writer``\ 에 관한 줄은 잠시 제쳐 두고, 학습 루프에서 이것이 어떻게 동작하는지 살펴보겠습니다.

.. tagged-block:: the-training-cookbook.py train-loop 5:7

이 코드를 실행하면 Python은 먼저 range 이터레이터에서 값이 ``0``\ 인 ``step``\ 을 얻고, ``next(batch)``\ 를 호출합니다. 배치를 가져오는 데는 시간이 조금 걸립니다. 그런 다음 ``train_step``\ 이 호출됩니다. 여기까지는 특별할 것이 없습니다.

흥미로운 일은 그다음에 일어납니다. :func:`jax.jit`\ 으로 데코레이트한 함수 호출은 블로킹하지 않으므로, ``train_step`` 호출은 Python 인터프리터로 곧바로 반환됩니다. 계산은 가속기의 대기열에 들어갔지만 실제로 수행된 작업은 아직 없습니다. Python 루프는 계속 진행되어 스텝 카운터를 증가시키고 *다음* 반복을 위해 ``next(batch)``\ 를 호출합니다. ``train_step``\ 을 두 번째로 호출할 때 입력은 이전 JIT 호출에서 나온, 변경된 ``train_state``\ 에 대한 참조와 새 데이터 배치입니다. 런타임은 영리해서, 두 번째 ``train_step`` 호출을 실행하려면 먼저 스텝 ``0``\ 의 결과인 ``train_state``\ 를 실제로 계산해 변경을 수행해야 한다는 사실을 알아챕니다. 그래서 첫 번째 스텝의 계산을 시작하는데, 결정적으로 이 일이 진행되는 동안에도 ``train_step``\ 은 또다시 즉시 반환되고 루프는 다음으로 넘어갑니다. 이제 Python은 스텝 3의 ``next(batch)`` 함수를 만날 때까지 앞서 달려 나갑니다. 이 함수는 (이번에는 진짜로) 첫 번째 학습 스텝이 실행되는 *동안* Python에서 실행되며 데이터를 불러옵니다. 이렇게 해서 전통적인 멀티프로세싱 없이도 데이터 로딩과 가속기에서의 수학 계산을 동시에 할 수 있습니다. [#sleep]_

.. mermaid::

    ---
    displayMode: compact
    ---
    gantt
        title Synchronous Dispatch: No Overlap
        axisFormat %

        section Host
        next(batch) :gb0, 0, 1000s
        next(batch) :gb1, after ajc0, 1000s
        next(batch) :gb2, after ajc1, 1000s

        section Accelerator

        train_step 0 :ajc0, after gb0, 2000s
        train_step 1 :ajc1, after gb1, 2000s


.. mermaid::

    ---
    displayMode: compact
    ---
    gantt
        title JAX Asynchronous Dispatch: Host-Device Overlap
        axisFormat %

        section Host
        %% Task: id, name, start, duration_or_end
        next(batch) :gb0, 0, 1000s
        next(batch) :gb1, after gb0, 1000s
        next(batch) :gb2, after gb1, 1000s
        next(batch) :gb3, after jc0, 1000s
        next(batch) :gb4, after jc1, 1000s

        section Accelerator
        %% Task: id, name, start, duration_or_end
        train_step 0 :jc0, after gb1, 2000s
        train_step 1 :jc1, after jc0, 2000s
        train_step 2 :jc2, after jc1, 2000s

흔한 실수
~~~~~~~~~
Python에서 비동기 디스패치 코드를 작성할 때, 세심하게 조율해 둔 계산의 흐름을 끊지 않으려면 크게 두 가지 실수를 조심해야 합니다.

장치-호스트 전송 요청하기
^^^^^^^^^^^^^^^^^^^^^^^^^
지금까지는 ``metrics`` 변수가 어떻게 되는지 다루지 않았습니다. 실제로 이 변수를 그대로 내버려 두면 아무 일도 일어나지 않고, 앞서 말한 대로 작업이 잘 겹칩니다. 하지만 대개는 현재 손실, 기울기 통계 등 학습 스텝의 텔레메트리를 관찰하고 싶어 합니다. 다음과 같은 코드를 넣었다고 합시다:

.. code-block:: python

    metrics = train_step(config, train_state, next(batch))
    print({"step": step} | metrics)

루프가 계속 돌아가는 대신, ``print``\ 가 ``metrics``\ 에 들어 있는 장치 위의 배열을 모두 장치에서 호스트로 전송하게 만듭니다. 이 때문에 Python 인터프리터가 멈추고 코드가 동기적으로 실행될 수밖에 없어 스텝 버블이 생깁니다. 해결책은 조금 직관에 어긋납니다. 각 스텝에서 *이전* 스텝의 텔레메트리를 수집하는 것입니다.

.. tagged-block:: the-training-cookbook.py record-writer

그리고

.. tagged-block:: the-training-cookbook.py train-loop 6:7

작업을 잘 겹치고 호스트 시스템과 가속기의 자원을 최대한 활용하려면 이런 작은 헬퍼 함수가 꼭 필요합니다. 물론 여기 있는 단순한 ``print`` 문은 가속기에 데이터를 요청하는 어떤 Python 연산으로도 바꿀 수 있습니다.

가속기 방해하기
^^^^^^^^^^^^^^^
클라우드 컴퓨팅 비용을 어마어마하게 낭비하는 또 다른 흔한 방법은, 학습 스텝 바깥에서 의도치 않게 수학 연산을 가속기의 대기열에 넣는 것입니다. 코사인 학습률 스케줄을 사용한다고 합시다.

.. code-block:: python

    def learning_rate(count, init_value: float = 1e-4, decay_steps: int = 10_000, alpha: float = 1e-6):
        cosine_decay = 0.5 * (1 + jnp.cos(jnp.pi * jnp.minimum(count, decay_steps) / decay_steps))
        return init_value * (1 - alpha) * cosine_decay

수집 중인 다른 지표와 함께 이 스케줄을 시각화하고 싶은 경우가 흔합니다. 하지만 앞에서 정의한 영리한 ``record_writer`` 클래스를 사용하더라도, 다음 코드는 가속기에 버블을 만듭니다.

.. code-block:: python

    metrics = train_step(config, train_state, next(batch))
    record_writer({"step": step, "learning_rate": learning_rate(step)} | metrics)


계산에 :mod:`jax.numpy`\ 를 사용했기 때문입니다. :func:`jax.numpy.minimum`\ 이 호출되면 Python 정수 ``step``\ 은 :class:`jax.Array`\ 로 승격되어 가속기로 전송됩니다(호스트-장치 전송). 이제 이 계산은 주된 ``train_step`` 바깥에서 가속기의 대기열에 들어갑니다. 결과를 ``print``\ 하려면 값을 다시 호스트로 전송해야 합니다(장치-호스트 전송). 이 왕복 때문에 가속기는 호스트와 동기화할 수밖에 없고, 성능 버블을 만들어 돈을 내다 버린 셈이 됩니다. 이를 피하는 방법은 두 가지입니다. 이런 계산에 NumPy를 사용하거나, :func:`jax.default_device` 컨텍스트 매니저를 사용하면 됩니다.

.. code-block:: python

    metrics = train_step(config, train_state, next(batch))
    with jax.default_device('cpu'):
      record_writer({"step": step, "learning_rate": learning_rate(step)} | metrics)


데이터 로딩
~~~~~~~~~~~
JAX에서는 데이터를 실제로 불러오는 작업(즉 네트워크 스토리지에서 호스트로 가져오는 작업)뿐 아니라, 데이터 자체의 호스트-장치 전송도 학습 스텝의 계산과 겹칠 수 있습니다. 특수 함수 :func:`jax.device_put`\ 은 블로킹하지 않고 비동기로 실행되도록 세심하게 설계되었으므로 학습 스텝에서 사용해도 전혀 문제가 없습니다. 하지만 데이터를 불러오는 작업을 위해 특별히 설계된 더 편리한 함수가 있습니다. 다음 코드에서 ``dataset``\ 은 배치로 묶은 데이터를 ``dict``\ 로 내놓는 평범한 Python 이터레이터입니다. 이 이터레이터에 :func:`jax.make_array_from_process_local_data`\ 를 매핑해 새 이터레이터를 만듭니다. 새 이터레이터가 내놓는 데이터는 장치에 배치되어 있어 학습 스텝에서 바로 쓸 수 있습니다. 내부적으로는 :func:`jax.tree.map`\ 으로 :class:`jax.Array` 객체를 만들고, 이를 장치로 전송할 대기열에 넣습니다. 데이터를 충분히 빠르게 배치로 묶을 수만 있다면, TPU와 GPU 모두에서 이 전송은 학습 스텝 계산과 겹쳐서 진행됩니다.

.. tagged-block:: the-training-cookbook.py get-dataset-on-device


.. _achieving-high-performance:

높은 성능 달성하기
------------------

이 절에서는 학습에 유용한 세 가지 주요 모델 병렬화 형태를 설명합니다. 학습에서는 *처리량(throughput)*\ 이 가장 중요합니다. 즉 초당 평균 연산 수를 최대화하고자 합니다. 이는 모든 연산을 가능한 한 짧은 시간에 끝내 *지연 시간(latency)*\ 을 최소화하는 것이 목표인 추론과 대조됩니다. 학습의 궁극적인 목표가 처리량이라는 점을 염두에 두고, 이 절에서는 학습 시 샤딩에 쓰이는 세 가지 주요 전략을 소개합니다. 전략마다 이를 구현하는 JAX 샤딩을 개략적으로 보여 주고 관련된 집합 연산을 설명합니다. 이를 알아 두면 프로그램 트레이스를 살펴볼 때 프로그램이 예상대로 동작하는지 확인할 이정표로 삼을 수 있습니다. 아래 코드 블록에서 정의하는 샤딩 변수는 `초기화 <#train-state-initialization>`_\ 와 `모델 순방향 패스 <#model-forward-pass>`_\ 에서 사용한 것과 대응합니다. 다만 동반 스크립트에서는 전역 ``Config`` 클래스를 사용해 이들을 비롯한 학습 코드의 여러 측면을 편리하게 설정합니다.

.. tagged-block:: the-training-cookbook.py config


데이터 병렬
~~~~~~~~~~~
데이터 병렬은 가장 흔하고 이해하기 쉬운 병렬화 형태입니다. 이 방식에서는 각 가속기가 모델 파라미터의 완전한 사본을 저장하고, 활성화 값을 배치 축을 따라 샤딩해 기울기 계산을 나눕니다. 기울기를 계산하기 위해 각 가속기는 순방향 패스와 역방향 패스를 개별적으로 수행합니다. 그런 다음 파라미터를 업데이트하기 전에, XLA가 ``AllReduce``\ 를 삽입해 업데이트를 공유하고 모델들을 동기화된 상태로 유지합니다.

*메시:*

.. code-block:: python

    mesh = jax.sharding.Mesh(jax.devices(), ('devices',))

*파라미터 샤딩:*

.. code-block:: python

    pos_embed = jax.P(None, None)
    att_qkv = jax.P(None, None, None, None)
    att_out = jax.P(None, None, None)
    mlp_in = jax.P(None, None)
    mlp_out = jax.P(None, None)
    in_kernel = jax.P(None, None)
    in_bias = jax.P(None)
    out_kernel = jax.P(None, None)
    out_bias = jax.P(None)

*활성화 값 샤딩:*

.. code-block:: python

    act_ids = jax.P("devices")
    act_seq = jax.P("devices", None, None)
    act_att = jax.P("devices", None, None, None)
    act_hidden = jax.P("devices", None, None)


.. _fsdp-sharding:

완전 샤딩 데이터 병렬(FSDP)
~~~~~~~~~~~~~~~~~~~~~~~~~~~
데이터 병렬 샤딩의 단점은 모델 파라미터의 전체 사본을 HBM에 여러 벌 중복해서 유지해야 한다는 점입니다. 작은 모델에는 성능이 아주 좋은 전략이지만, HBM은 넉넉하지 않으므로 모델 파라미터도 샤딩해야 합니다. *완전 샤딩 데이터 병렬(Fully-Sharded Data Parallel, FSDP)* 전략에서는 활성화 값과 모델 파라미터를 모두 샤딩합니다. 이제 순방향 패스가 진행되는 동안 파라미터는 활성화 값에 적용되기 전에 하나씩 (``AllGather``\ 를 통해) 샤딩이 풀려 온전한 배열이 됩니다. 하지만 샤딩이 풀린 상태는 짧고 일시적이므로 HBM을 크게 절약할 수 있습니다. 역방향 패스에서는 각 ``AllGather``\ 가 ``ReduceScatter``\ 로 바뀝니다. 그리고 옵티마이저 업데이트에서 기울기를 동기화하는 마지막 ``ReduceScatter``\ 가 있습니다. 데이터 병렬과 비교하면 전체 통신량은 50% 많지만, HBM 부담은 모델 크기를 장치 수로 나눈 만큼 줄어듭니다.

*메시:*

.. code-block:: python

    mesh = jax.make_mesh((128*4,), ("fsdp",))

*파라미터 샤딩:*

.. code-block:: python

    pos_embed = jax.P(None, None)
    att_qkv = jax.P(None, "fsdp", None, None)
    att_out = jax.P("fsdp", None, None)
    mlp_in = jax.P("fsdp", None)
    mlp_out = jax.P(None, "fsdp")
    in_kernel = jax.P(None, None)
    in_bias = jax.P(None)
    out_kernel = jax.P("fsdp", None)
    out_bias = jax.P(None)

*활성화 값 샤딩:*

.. code-block:: python

    act_ids = jax.P("fsdp")
    act_seq = jax.P("fsdp", None, None)
    act_att = jax.P("fsdp", None, None, None)
    act_hidden = jax.P("fsdp", None, None)


.. note::

    FSDP는 데이터 병렬보다 통신이 훨씬 많지만, 실제로는 통신을 계산과 겹쳐서 숨길 수 있으므로 HBM을 훨씬 적게 쓰면서도 같은 처리량을 달성합니다.

텐서 병렬
~~~~~~~~~
모델이 충분히 크고 구조가 적절하다면, 예시 하나에 대한 계산을 여러 가속기에 분할하는 것이 유리해집니다. 행렬 곱셈을 예로 들면, 큰 행렬 곱셈을 가속기 두 개 또는 네 개에 나눌 수 있습니다. 이렇게 하면 통신이 훨씬 많아지므로, 이 전략은 극단적으로 큰 행렬 곱셈처럼 산술 집약도(arithmetic intensity)가 매우 높은 계산에만 효과가 있습니다. 멀티 헤드 셀프 어텐션에서는 시퀀스 축을 복제하고 헤드를 따라 샤딩하는 방식을 택합니다. 가장 자연스러운 병렬성을 얻을 수 있기 때문입니다. MLP가 충분히 크다면 행렬 곱셈도 효율적으로 샤딩할 수 있습니다.

*메시:*

.. code-block:: python

    mesh = jax.make_mesh((128,4), ("fsdp", "tensor"))

*파라미터 샤딩:*

.. code-block:: python

    pos_embed = jax.P(None, "tensor")
    att_qkv = jax.P(None, "fsdp", "tensor", None)
    att_out = jax.P("fsdp", None, None)
    mlp_in = jax.P("fsdp", "tensor")
    mlp_out = jax.P("tensor", "fsdp")
    in_kernel = jax.P(None, None)
    in_bias = jax.P(None)
    out_kernel = jax.P("fsdp", None)
    out_bias = jax.P(None)

*활성화 값 샤딩:*

.. code-block:: python

    act_ids = jax.P("fsdp")
    act_seq = jax.P("fsdp", None, None)
    act_att = jax.P("fsdp", None, "tensor", None)
    act_hidden = jax.P("fsdp", None, "tensor")

.. [#ordered] 물론 최신 Python에서는 모든 딕셔너리가 순서를 유지하므로 이 표현은 다소 군더더기입니다.
.. [#zeros_like] 여기서는 ``zeros_like`` 생성자를 사용했지만, 여러 :mod:`jax.numpy` 함수의 ``devices`` 인자를 사용해 샤딩을 직접 지정할 수도 있습니다.
.. [#prefix_tree] ``grad``\ 를 첫 번째에 두어도 똑같이 동작합니다.
.. [#sleep] 이 설명에서는 ``next(batch)``\ 를 그냥 sleep이라고 생각해도 됩니다.
