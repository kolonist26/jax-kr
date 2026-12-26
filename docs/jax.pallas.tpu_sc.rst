``jax.pallas.tpu_sc`` 모듈
==========================

.. automodule:: jax.pallas.tpu_sc

클래스
------

.. autosummary::
   :toctree: _autosummary

   Indices
   PackFormat
   ScalarSubcoreMesh
   SparseCorePushStreamWarning
   VectorSubcoreMesh

함수
----

.. autosummary::
   :toctree: _autosummary

   bitcast
   pack
   parallel_loop
   sort_key_val
   unpack

메모리 연산
-----------

.. autosummary::
   :toctree: _autosummary

   addupdate
   addupdate_compressed
   addupdate_scatter
   fetch_and_add
   load_expanded
   load_gather
   slice_subcore_vmem_from_shared
   store_compressed
   store_scatter

리덕션과 스캔
-------------

.. autosummary::
   :toctree: _autosummary

   all_reduce_ffs
   all_reduce_population_count
   cummax
   cumsum
   scan_count

기타
----

.. autosummary::
   :toctree: _autosummary

   get_sparse_core_info
   subcore_barrier
