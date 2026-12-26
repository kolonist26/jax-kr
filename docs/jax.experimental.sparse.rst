``jax.experimental.sparse`` 모듈
================================

.. automodule:: jax.experimental.sparse

.. currentmodule:: jax.experimental.sparse

희소 API 레퍼런스
-----------------
.. autosummary::
   :toctree: _autosummary

   sparsify
   grad
   value_and_grad
   empty
   eye
   todense
   random_bcoo
   JAXSparse


BCOO 데이터 구조
~~~~~~~~~~~~~~~~
:class:`BCOO`\ 는 *배치 COO 형식*\ (Batched COO format)으로, :mod:`jax.experimental.sparse`\ 에 구현된 주요 희소 데이터 구조입니다. BCOO의 연산은 배치 처리(예: :func:`jax.vmap`)와 자동 미분(예: :func:`jax.grad`)을 포함한 JAX의 핵심 변환과 호환됩니다.

.. autosummary::
   :toctree: _autosummary

   BCOO
   bcoo_broadcast_in_dim
   bcoo_concatenate
   bcoo_dot_general
   bcoo_dot_general_sampled
   bcoo_dynamic_slice
   bcoo_extract
   bcoo_fromdense
   bcoo_gather
   bcoo_multiply_dense
   bcoo_multiply_sparse
   bcoo_update_layout
   bcoo_reduce_sum
   bcoo_reshape
   bcoo_slice
   bcoo_sort_indices
   bcoo_squeeze
   bcoo_sum_duplicates
   bcoo_todense
   bcoo_transpose


BCSR 데이터 구조
~~~~~~~~~~~~~~~~
:class:`BCSR`\ 은 *배치 압축 희소 행*\ (Batched Compressed Sparse Row) 형식이며, 아직 개발 중입니다. BCSR의 연산은 배치 처리(예: :func:`jax.vmap`)와 자동 미분(예: :func:`jax.grad`)을 포함한 JAX의 핵심 변환과 호환됩니다.

.. autosummary::
   :toctree: _autosummary

   BCSR
   bcsr_dot_general
   bcsr_extract
   bcsr_fromdense
   bcsr_todense


기타 희소 데이터 구조
~~~~~~~~~~~~~~~~~~~~~
그 밖의 희소 데이터 구조로는 :class:`COO`, :class:`CSR`, :class:`CSC`\ 가 있습니다. 이들은 몇 가지 핵심 연산만 구현한 단순한 희소 구조의 참조 구현입니다. 이들의 연산은 대체로 :func:`jax.grad` 같은 자동 미분 변환과 호환되지만, :func:`jax.vmap` 같은 배치 처리 변환과는 호환되지 않습니다.

.. autosummary::
   :toctree: _autosummary

   COO
   CSC
   CSR
   coo_fromdense
   coo_matmat
   coo_matvec
   coo_todense
   csr_fromdense
   csr_matmat
   csr_matvec
   csr_todense

``jax.experimental.sparse.linalg``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: jax.experimental.sparse.linalg

.. currentmodule:: jax.experimental.sparse.linalg

.. autosummary::
   :toctree: _autosummary

   spsolve
   lobpcg_standard