.. _pallas:

Pallas: JAX 커널 언어
=====================

Pallas는 GPU와 TPU용 커스텀 커널을 작성하기 위한 JAX의 확장입니다. XLA의 자동 최적화만으로는 부족할 때 최고 성능을 얻기 위해 사용하며, 특히 다음과 같은 경우에 유용합니다:

- XLA가 자동으로 만들어 내지 못하는 커스텀 퓨전을 작성할 때
- 메모리 이동과 파이프라이닝을 명시적으로 제어할 때
- 저수준 하드웨어 기능에 직접 접근할 때

두 백엔드는 공통된 개념(``Ref``, ``BlockSpec``, 파이프라이닝)을 바탕으로 하지만, 하드웨어별로 서로 다른 API를 제공합니다.

.. note::
   Pallas는 활발히 개발 중입니다. 최근 변경 사항은 :ref:`pallas-changelog`\ 를 참고하세요.

.. grid:: 2
   :gutter: 3
   :margin: 0
   :padding: 0

   .. grid-item-card:: GPU 빠른 시작
      :link: pallas-gpu-quickstart
      :link-type: ref

      NVIDIA Hopper(H100) 및 Blackwell(B200) GPU용 커스텀 커널.

   .. grid-item-card:: TPU 빠른 시작
      :link: pallas-tpu-quickstart
      :link-type: ref

      TPU의 TensorCore와 SparseCore용 커스텀 커널.

   .. grid-item-card:: TPU 튜토리얼
      :link: pallas-tpu-tutorial
      :link-type: ref

      TPU 하드웨어, ``Ref``, ``emit_pipeline``, 행렬 곱셈, 동적 SMEM 인덱싱, 비동기 DMA, SparseCore를 여러 장에 걸쳐 단계별로 살펴봅니다.

   .. grid-item-card:: 핵심 개념
      :link: pallas_refs
      :link-type: ref

      GPU와 TPU에 공통된 개념 모델: ``Ref``, 그리드와 ``BlockSpec``, 소프트웨어 파이프라이닝.

.. toctree::
   :caption: TPU 백엔드 가이드
   :hidden:
   :maxdepth: 2

   tpu/index

.. toctree::
   :caption: Mosaic GPU 백엔드 가이드
   :hidden:
   :maxdepth: 2

   gpu/index

.. toctree::
   :hidden:
   :caption: 가이드

   refs
   grid_blockspec
   pipelining

.. toctree::
   :caption: API 레퍼런스
   :hidden:
   :maxdepth: 2

   API 레퍼런스 <../jax.pallas>

.. toctree::
   :caption: 설계 노트
   :hidden:
   :maxdepth: 2

   design/index

.. toctree::
   :caption: 기타
   :hidden:
   :maxdepth: 1

   CHANGELOG
