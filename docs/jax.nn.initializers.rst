``jax.nn.initializers`` 모듈
============================

.. currentmodule:: jax.nn.initializers

.. automodule:: jax.nn.initializers


초기화 함수
-----------

이 모듈은 Keras와 Sonnet에서 사용하는 정의와 일치하는, 널리 쓰이는 신경망 계층 초기화 함수를 제공합니다.

초기화 함수는 세 인자 ``(key, shape, dtype)``\ 을 받아 차원이 ``shape``\ 이고 데이터 타입이 ``dtype``\ 인 배열을 반환하는 함수입니다. ``key`` 인자는 (:func:`jax.random.key` 등으로 만든) PRNG 키로, 배열을 초기화할 난수를 생성하는 데 사용됩니다.

.. autosummary::
  :toctree: _autosummary

    constant
    delta_orthogonal
    glorot_normal
    glorot_uniform
    he_normal
    he_uniform
    kaiming_normal
    kaiming_uniform
    lecun_normal
    lecun_uniform
    normal
    ones
    orthogonal
    truncated_normal
    uniform
    variance_scaling
    xavier_normal
    xavier_uniform
    zeros
    Initializer
