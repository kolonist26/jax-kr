
``jax.debug`` 모듈
==================

.. currentmodule:: jax.debug

.. automodule:: jax.debug

런타임 값 디버깅 유틸리티
-------------------------

:doc:`/201/debugging`\ 에서 JAX의 런타임 값 디버깅 기능을 사용하는 방법을 설명합니다.

.. autosummary::
  :toctree: _autosummary

  callback
  print
  breakpoint

샤딩 디버깅 유틸리티
--------------------

스테이징된 함수 안팎에서 배열 샤딩을 검사하고 시각화하는 함수입니다.

.. autosummary::
  :toctree: _autosummary

  inspect_array_sharding
  visualize_array_sharding
  visualize_sharding
