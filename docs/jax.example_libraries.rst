``jax.example_libraries`` 모듈
==============================

JAX는 머신러닝을 위한 작은 실험적 라이브러리를 몇 가지 제공합니다. 도구를 제공하는 동시에 JAX로 이러한 라이브러리를 만드는 방법을 보여 주는 예제이기도 합니다. 각각 소스 코드가 300줄도 되지 않으니, 내부를 살펴보고 필요에 맞게 고쳐 쓰세요!

.. note::
  각 미니 라이브러리는 *영감*\ 을 주기 위한 것이며, 정답을 제시하려는 것이 아닙니다.

  이 목적에 맞게 코드 예제를 최소한으로 유지하는 것이 가장 좋으므로, 새로운 기능을 추가하는 **PR은 일반적으로 병합하지 않습니다**. 대신 멋진 풀 리퀘스트와 설계 아이디어는 `Haiku`_ 나 `Flax`_ 처럼 기능을 더 충실히 갖춘 라이브러리에 보내 주세요.


.. toctree::
    :maxdepth: 1

    jax.example_libraries.optimizers
    jax.example_libraries.stax

.. automodule:: jax.example_libraries


.. _Haiku: https://github.com/deepmind/dm-haiku
.. _Flax: https://github.com/google/flax
