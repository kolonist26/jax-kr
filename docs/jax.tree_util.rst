``jax.tree_util`` 모듈
======================

.. currentmodule:: jax.tree_util

.. automodule:: jax.tree_util

함수 목록
---------

.. autosummary::
   :toctree: _autosummary

   Partial
   all_leaves
   flatten_one_level
   flatten_one_level_with_keys
   is_tree_node
   register_dataclass
   register_pytree_node
   register_pytree_node_class
   register_pytree_with_keys
   register_pytree_with_keys_class
   register_static
   tree_flatten_with_path
   tree_leaves_with_path
   tree_map_with_path
   treedef_children
   treedef_is_leaf
   treedef_tuple
   KeyEntry
   KeyPath
   keystr

레거시 API
----------
이 API들은 이제 :mod:`jax.tree`\ 를 통해 사용합니다.

.. autosummary::
   :toctree: _autosummary

   tree_all
   tree_broadcast
   tree_flatten
   tree_leaves
   tree_map
   tree_reduce
   tree_reduce_associative
   tree_structure
   tree_transpose
   tree_unflatten

