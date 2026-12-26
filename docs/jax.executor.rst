``jax.executor`` 모듈
=====================

.. automodule:: jax.executor

예제와 사용법은 :doc:`Executor 사용자 가이드 <executor>`\ 를 참고하세요.

함수
----

.. autosummary::
   :toctree: _autosummary

   all_gather
   all_reduce
   all_to_all
   async_done
   async_start
   call_jax
   collective_group
   collective_permute
   cond
   copy
   custom_call
   jit
   memset
   memzero
   ptx_kernel
   reduce_scatter
   switch
   while_loop

프리미티브
----------

.. autosummary::
   :toctree: _autosummary

   all_gather_p
   all_reduce_p
   all_to_all_p
   async_done_p
   async_start_p
   call_executor_p
   call_jax_p
   collective_group_p
   collective_permute_p
   cond_p
   copy_p
   custom_call_p
   memset_p
   memzero_p
   ptx_kernel_p
   reduce_scatter_p
   while_p
