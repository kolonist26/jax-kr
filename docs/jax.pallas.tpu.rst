``jax.pallas.tpu`` 모듈
=======================

.. automodule:: jax.pallas.tpu

클래스
------

.. autosummary::
   :toctree: _autosummary

   ChipVersion
   CompilerParams
   CoreType
   GridDimensionSemantics
   LoweringException
   MemorySpace
   PrefetchScalarGridSpec
   SemaphoreType
   SideEffectType
   TensorCoreMesh
   Tiling
   TpuInfo
   dma_semaphore

함수
----

.. autosummary::
   :toctree: _autosummary

   load
   store

   bitcast
   einshape
   reciprocal
   roll
   stochastic_round

   join_bits
   pack_elementwise
   pack_fp6
   split_bits
   unpack_elementwise
   unpack_fp6

통신
----

.. autosummary::
   :toctree: _autosummary

   async_copy
   async_remote_copy
   make_async_copy
   make_async_remote_copy
   sync_copy

행렬 곱셈
---------

.. autosummary::
   :toctree: _autosummary

   conv
   matmul_acc_lhs
   matmul_lhs_fifo
   matmul_pop
   matmul_pop_fifo
   matmul_push_rhs

파이프라이닝
------------

.. autosummary::
   :toctree: _autosummary

   BufferedRef
   BufferType
   PipelineStep
   emit_pipeline
   emit_pipeline_with_allocations
   emit_pipeline_with_async_prefetch

의사 난수 생성
--------------

.. autosummary::
   :toctree: _autosummary

   prng_random_bits
   prng_seed
   sample_block
   stateful_bernoulli
   stateful_bits
   stateful_normal
   stateful_uniform
   to_pallas_key

인터프리트 모드
---------------

.. autosummary::
   :toctree: _autosummary

   force_tpu_interpret_mode
   InterpretParams
   reset_tpu_interpret_mode_state
   set_tpu_interpret_mode

기타
----

.. autosummary::
   :toctree: _autosummary

   annotate
   core_barrier
   get_barrier_semaphore
   get_tpu_info
   get_tpu_info_for_chip
   has_memory_space
   is_tpu_device
   request_p_state
   run_on_first_core
   touch
   trace_value
   with_memory_space_constraint

별칭
----

.. autosummary::
   :toctree: _autosummary

   ACC
   CMEM
   HBM
   SEMAPHORE
   SMEM
   VMEM
   VMEM_SHARED

   ARBITRARY
   CORE_PARALLEL
   PARALLEL
   SUBCORE_PARALLEL
