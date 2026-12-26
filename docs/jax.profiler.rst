.. currentmodule:: jax.profiler

``jax.profiler`` 모듈
=====================

.. automodule:: jax.profiler

트레이싱과 시간 프로파일링
--------------------------

:doc:`/201/profiling`\ 에서 JAX의 트레이싱 및 시간 프로파일링 기능을 사용하는 방법을 설명합니다.

.. autosummary::
  :toctree: _autosummary

  start_server
  start_trace
  stop_trace
  trace
  annotate_function
  TraceAnnotation
  StepTraceAnnotation
  register_subprocess
  export_profile_data
  ProfileSession


장치 메모리 프로파일링
----------------------

JAX의 장치 메모리 프로파일링 기능에 대한 소개는 :ref:`jax-201-memory-profiling`\ 을 참고하세요.

.. autosummary::
  :toctree: _autosummary

  device_memory_profile
  save_device_memory_profile
