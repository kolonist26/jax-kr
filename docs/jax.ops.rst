``jax.ops`` 모듈
================

.. currentmodule:: jax.ops

.. automodule:: jax.ops

.. _syntactic-sugar-for-ops:

JAX 0.2.22에서 지원 중단 예정이 되었던 ``jax.ops.index_update``, ``jax.ops.index_add`` 등의 함수는 제거되었습니다. 대신 JAX 배열의 :attr:`jax.numpy.ndarray.at` 속성을 사용하세요.

세그먼트 리덕션 연산자
----------------------

.. autosummary::
  :toctree: _autosummary

    segment_max
    segment_min
    segment_prod
    segment_sum
