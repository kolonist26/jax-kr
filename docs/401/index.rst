
JAX 401: 커널과 FFI
===================

컴파일러만으로는 부족할 때가 있습니다. 장치 코드를 직접 작성하고 싶거나, JAX 바깥에 있는 코드를 호출하고 싶은 경우입니다. 이 섹션에서는 이 두 가지 비상구를 모두 다룹니다.

1. :doc:`pallas`: GPU 및 TPU용 커스텀 커널을 작성하기 위한 JAX의 커널 언어인 Pallas를 소개합니다. 대부분은 `pallas.jax.dev <https://pallas.jax.dev>`_ 에 있는 방대한 Pallas 문서로 안내하는 내용입니다.
2. :doc:`cute-dsl`: NVIDIA의 CuTe DSL로 고성능 GPU 커널을 작성하고 JAX에서 호출하는 방법을 다룹니다.
3. :doc:`ffi`: 외부 함수 인터페이스(FFI)를 다룹니다. 외부 C++/CUDA 코드를 JAX 연산으로 감싸고, ``jit``, ``vmap``, ``grad``, 샤딩과 함께 동작하게 만드는 방법을 설명합니다.

.. toctree::
   :hidden:
   :maxdepth: 1

   pallas
   cute-dsl
   ffi
