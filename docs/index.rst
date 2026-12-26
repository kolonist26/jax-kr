JAX: 고성능 배열 컴퓨팅
=======================

.. raw:: html
   :file: hero.html

.. grid:: 3
   :class-container: product-offerings
   :margin: 0
   :padding: 0
   :gutter: 0

   .. grid-item-card:: 익숙한 API
      :columns: 12 6 6 4
      :class-card: sd-border-0
      :shadow: None

      JAX는 연구자와 엔지니어가 쉽게 도입할 수 있도록 익숙한 NumPy 스타일 API를 제공합니다.

   .. grid-item-card:: 변환
      :columns: 12 6 6 4
      :class-card: sd-border-0
      :shadow: None

      JAX는 컴파일, 배치 처리, 자동 미분, 병렬화를 위한 조합 가능한 함수 변환을 제공합니다.

   .. grid-item-card:: 어디서든 실행
      :columns: 12 6 6 4
      :class-card: sd-border-0
      :shadow: None

      같은 코드를 CPU, GPU, TPU를 비롯한 여러 백엔드에서 실행할 수 있습니다

.. grid:: 3
    :class-container: color-cards

    .. grid-item-card:: :material-regular:`laptop_chromebook;2em` 설치
      :columns: 12 6 6 4
      :link: installation
      :link-type: ref
      :class-card: installation

    .. grid-item-card:: :material-regular:`rocket_launch;2em` 시작하기
      :columns: 12 6 6 4
      :link: jax-101
      :link-type: ref
      :class-card: getting-started

    .. grid-item-card:: :material-regular:`library_books;2em` API 레퍼런스
      :columns: 12 6 6 4
      :link: jax
      :link-type: doc
      :class-card: jax-101

신경망을 학습시키는 데 JAX를 사용하고 싶다면 `JAX AI Stack`_ 을 확인해 보세요!

문서
----

이 문서는 단계별로 구성되어 있습니다. 101부터 순서대로 읽거나, 하려는 일에 맞는 단계로 바로 이동하세요:

* :doc:`JAX 101 <101/index>`, **계산 표현하기**: 배열과 :mod:`jax.numpy`, 변환(:func:`jax.grad`, :func:`jax.vmap`), 트레이싱의 동작 방식, pytree, 난수, 상태를 다룹니다.

* :doc:`JAX 201 <201/index>`, **성능과 확장**: :func:`jax.jit`\ 을 사용한 컴파일, 사전 컴파일, 제어 흐름, 데이터 배치, 샤딩과 자동 병렬화, ``shard_map``\ 을 사용한 장치별 프로그래밍, 콜백을 다룹니다. 프로파일링, 디버깅, 컴파일 시간, 수치 정밀도, GPU 메모리를 위한 진단 도구도 소개합니다.

* :doc:`JAX 301 <301/index>`, **고급 자동 미분과 JAX 확장**: 자동 미분 쿡북(JVP, VJP, 야코비안, 헤시안), 샤딩과 자동 미분, 커스텀 미분 규칙, 가변 상태와 자동 미분, 기울기 체크포인팅, 새로운 JAX 타입 정의를 다룹니다.

* :doc:`JAX 401 <401/index>`, **커널과 FFI**: Pallas로 커스텀 GPU 및 TPU 커널을 작성하는 방법과, 외부 함수 인터페이스(FFI)로 외부 코드를 호출하는 방법을 다룹니다.

* :doc:`JAX 501 <501/index>`, **시스템 주제**: 여러 호스트에 걸친 멀티 컨트롤러 JAX, 분산 데이터 로딩, 내결함성, 내보내기와 직렬화, 영구 컴파일 캐시, 전송 가드를 다룹니다.

* :doc:`JAX 601 <601/index>`, **내부 구조**: jaxpr 언어, 프리미티브, 그리고 JAX의 핵심을 처음부터 만들어 보는 Autodidax를 다룹니다.

이미 JAX를 알고 있나요? 이 문서에서 처음으로 다루는 기능은 :doc:`whats-new`\ 에서 확인하세요.

생태계
------
JAX 자체는 범위를 좁게 잡아 효율적인 배열 연산과 프로그램 변환에 집중합니다. JAX를 중심으로 머신러닝과 수치 계산 도구의 생태계가 계속 발전하고 있으며, 다음은 그중 일부에 지나지 않습니다:

.. grid:: 2
    :class-container: ecosystem-grid

    .. grid-item:: :material-outlined:`hub;2em` **신경망**

       - Flax_
       - Equinox_
       - Keras_

    .. grid-item:: :material-regular:`show_chart;2em` **옵티마이저와 솔버**

       - Optax_
       - Optimistix_
       - Lineax_
       - Diffrax_

    .. grid-item:: :material-outlined:`storage;2em` **데이터 로딩**

       - Grain_
       - `TensorFlow Datasets`_
       - `Hugging Face Datasets`_

    .. grid-item:: :material-regular:`construction;2em` **기타 도구**

       - Orbax_
       - Chex_

    .. grid-item:: :material-regular:`lan;2em` **확률적 프로그래밍**

       - Blackjax_
       - Numpyro_
       - PyMC_

    .. grid-item:: :material-regular:`bar_chart;2em` **확률 모델링**

       - `TensorFlow Probability`_
       - Distrax_

    .. grid-item:: :material-outlined:`animation;2em` **물리와 시뮬레이션**

       - `JAX MD`_
       - Brax_

    .. grid-item:: :material-regular:`language;2em` **LLMs**

       - MaxText_
       - AXLearn_
       - Levanter_
       - EasyLM_
       - Marin_


이 밖에도 많은 JAX 기반 라이브러리가 개발되었습니다. 커뮤니티가 운영하는 `Awesome JAX`_ 페이지에서 최신 목록을 볼 수 있습니다.

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: 시작하기

   installation

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: 문서

   whats-new
   101/index
   201/index
   301/index
   401/index
   501/index
   601/index
   notebooks/Common_Gotchas_in_JAX
   pallas/index

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: 더 많은 자료

   advanced_guides
   accuracy
   jax
   api_compatibility
   deprecation
   contributor_guide
   extensions
   about


.. toctree::
   :hidden:
   :maxdepth: 1

   faq
   changelog
   glossary

.. toctree::
   :hidden:
   :maxdepth: 2

   config_options

.. _Awesome JAX: https://github.com/n2cholas/awesome-jax
.. _AXLearn: https://github.com/apple/axlearn
.. _Blackjax: https://blackjax-devs.github.io/blackjax/
.. _Brax: https://github.com/google/brax/
.. _Chex: https://chex.readthedocs.io/
.. _Diffrax: https://docs.kidger.site/diffrax/
.. _Distrax: https://github.com/google-deepmind/distrax
.. _EasyLM: https://github.com/young-geng/EasyLM
.. _Equinox: https://docs.kidger.site/equinox/
.. _Flax: https://flax.readthedocs.io/
.. _Grain: https://github.com/google/grain
.. _Hugging Face Datasets: https://huggingface.co/docs/datasets/
.. _JAX MD: https://jax-md.readthedocs.io/
.. _JAX AI Stack: https://docs.jaxstack.ai/en/latest/getting_started.html
.. _Keras: https://keras.io/
.. _Levanter: https://github.com/stanford-crfm/levanter
.. _Marin: https://github.com/marin-community/marin
.. _Lineax: https://github.com/patrick-kidger/lineax
.. _MaxText: https://github.com/google/maxtext/
.. _Numpyro: https://num.pyro.ai/en/latest/index.html
.. _Optax: https://optax.readthedocs.io/
.. _Optimistix: https://github.com/patrick-kidger/optimistix
.. _Orbax: https://orbax.readthedocs.io/
.. _PyMC: https://www.pymc.io/
.. _TensorFlow Datasets: https://www.tensorflow.org/datasets
.. _TensorFlow Probability: https://www.tensorflow.org/probability
