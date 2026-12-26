``jax.pallas.fuser`` 모듈
=========================

.. automodule:: jax.pallas.fuser

클래스
------

.. autosummary::
   :toctree: _autosummary

   BlockIndexTransform
   Fusion

함수
----

.. autosummary::
   :toctree: _autosummary

   custom_fusion
   evaluate
   fuse
   fusible

블록 명세
---------

.. autosummary::
   :toctree: _autosummary

   block_spec_with_prefetch
   filter_no_block_specs
   make_scalar_prefetch_handler
   pull_block_spec
   push_block_spec
   push_pull_block_spec

퓨전 값
-------

.. autosummary::
   :toctree: _autosummary

   get_fusion_values
   get_stateful_input_fusion_values
   get_stateful_output_fusion_values
