``jax.pallas`` 모듈
===================

.. automodule:: jax.pallas

백엔드
------

.. toctree::
    :maxdepth: 1

    Pallas TPU (TensorCore) <jax.pallas.tpu>
    Pallas TPU (SparseCore) <jax.pallas.tpu_sc>
    Pallas MGPU <jax.pallas.mosaic_gpu>

라이브러리
----------

.. toctree::
    :maxdepth: 1

    Fuser <jax.pallas.fuser>

클래스
------

.. autosummary::
  :toctree: _autosummary

  Blocked
  BlockSpec
  BoundedSlice
  Buffered
  CompilerParams
  CostEstimate
  Element
  Indirect
  MemoryRef
  MemorySpace
  RefUnion
  RevisitMode
  Slice
  Squeezed
  semaphore

함수
----

.. autosummary::
  :toctree: _autosummary

  kernel
  pallas_call
  program_id
  num_programs

  cdiv
  dslice
  ds
  empty
  empty_like
  empty_ref_like
  pad_ref

  broadcast_to
  debug_check
  debug_print
  delay
  get_global
  loop
  multiple_of
  run_scoped
  run_state
  select_ref
  when
  with_scoped

유틸리티
--------

.. autosummary::
  :toctree: _autosummary

  align_to
  next_power_of_2
  strides_from_shape

비용 추정과 로우어링
--------------------

.. autosummary::
  :toctree: _autosummary

  estimate_cost
  lower_as_mlir
  pallas_export_experimental

디버깅
------

.. autosummary::
  :toctree: _autosummary

  enable_debug_checks
  enable_poison_buffers

동기화
------

.. autosummary::
  :toctree: _autosummary

  semaphore_read
  semaphore_signal
  semaphore_wait

별칭
----

.. autosummary::
  :toctree: _autosummary

  ANY
  HOST
  BlockDim
  no_block_spec
  squeezed
