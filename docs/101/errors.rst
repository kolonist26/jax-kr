
.. _jax-101-errors:

오류
====

이 페이지에서는 JAX를 사용할 때 만날 수 있는 몇 가지 오류와 이를 해결하는 대표적인 예를 소개합니다. ``Tracer...Error``\ 와 ``ConcretizationTypeError`` 항목을 모두 포함해, 이 중 상당수는 구체적인 값이 필요한 코드에 트레이싱이 추상적인 값만 제공할 때 발생합니다. 그 이유는 :ref:`jax-101-tracing`\ 의 트레이싱 모델에서 설명합니다.

.. currentmodule:: jax.errors
.. autoclass:: InconclusiveDimensionOperation
.. autoclass:: JaxprTypeError
.. autoclass:: JaxRuntimeError
.. autoclass:: JAXTypeError
.. autoclass:: JAXIndexError
.. autoclass:: ConcretizationTypeError
.. autoclass:: KeyReuseError
.. autoclass:: NonConcreteBooleanIndexError
.. autoclass:: TracerArrayConversionError
.. autoclass:: TracerBoolConversionError
.. autoclass:: TracerIntegerConversionError
.. autoclass:: UnexpectedTracerError
