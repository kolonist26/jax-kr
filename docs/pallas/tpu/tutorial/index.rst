.. _pallas-tpu-tutorial:

TPU 튜토리얼
============

여러 장으로 구성된 이 튜토리얼에서는 :func:`~jax.pallas.kernel`\ (``pl.kernel``)과 ``pltpu.emit_pipeline``\ 을 사용해 Pallas에서 커스텀 TPU 커널을 작성하는 방법을 기초부터 살펴봅니다. TPU 하드웨어의 기본에서 시작해 파이프라인 행렬 곱셈, 제자리 변경, 동적 SMEM 인덱싱, 수동 비동기 DMA, SparseCore 프로그래밍까지 단계적으로 나아갑니다.

.. note::
   먼저 5분 만에 훑어보고 싶다면 :ref:`TPU 빠른 시작 <pallas-tpu-quickstart>`\ 부터 읽어 보세요. 지원되는 연산, 벡터 레이아웃, 하드웨어 사양을 간단히 찾아보려면 :doc:`Pallas로 TPU 커널 작성하기 <../details>`\ 와 :ref:`TPU 하드웨어 레퍼런스 <pallas_tpu_hardware_reference>`\ 를 참고하세요.

.. toctree::
   :caption: 1부: 기초
   :maxdepth: 2

   01_tpus

.. toctree::
   :caption: 2부: 중급 개념
   :maxdepth: 2

   05_aliasing_mutation
