``jax.export`` 모듈
===================

.. automodule:: jax.export

:mod:`jax.export`\ 는 JAX 함수를 영구 보관할 수 있도록 내보내고 직렬화하는 라이브러리입니다.

:ref:`jax-501-export` 문서를 참고하세요.

클래스
------

.. autosummary::
  :toctree: _autosummary

.. autoclass:: Exported
  :members:

.. autoclass:: DisabledSafetyCheck
  :members:

함수
----

.. autosummary::
  :toctree: _autosummary

  export
  deserialize
  minimum_supported_calling_convention_version
  maximum_supported_calling_convention_version
  default_export_platform
  register_pytree_node_serialization
  register_namedtuple_serialization

형태 다형성 관련 함수
---------------------

.. autosummary::
  :toctree: _autosummary

  symbolic_shape
  symbolic_args_specs
  is_symbolic_dim
  symbolic_dim_bounds
  SymbolicScope

상수
----

.. data:: jax.export.minimum_supported_serialization_version

   지원되는 최소 직렬화 버전입니다. :ref:`jax-501-export-calling-convention-version`\ 을 참고하세요.

.. data:: jax.export.maximum_supported_serialization_version

   지원되는 최대 직렬화 버전입니다. :ref:`jax-501-export-calling-convention-version`\ 을 참고하세요.
