``jax.lax`` 모듈
================

.. automodule:: jax.lax

:mod:`jax.lax`\ 는 :mod:`jax.numpy` 같은 라이브러리의 토대가 되는 프리미티브 연산 라이브러리입니다. JVP나 배치 처리 규칙 같은 변환 규칙은 일반적으로 :mod:`jax.lax` 프리미티브에 대한 변환으로 정의됩니다.

많은 프리미티브는 이에 대응하는 XLA 연산을 얇게 감싼 래퍼이며, 해당 연산은 `XLA 연산 의미론 <https://www.openxla.org/xla/operation_semantics>`_ 문서에 설명되어 있습니다. JAX가 XLA와 다른 경우도 몇 가지 있는데, 대개 연산의 집합이 JVP 및 전치 규칙에 대해 닫혀 있도록 하기 위해서입니다.

가능하면 :mod:`jax.lax`\ 를 직접 사용하기보다 :mod:`jax.numpy` 같은 라이브러리를 사용하세요. :mod:`jax.numpy` API는 NumPy를 따르므로 :mod:`jax.lax` API보다 안정적이고 바뀔 가능성이 낮습니다.

연산자
------

.. autosummary::
  :toctree: _autosummary

    abs
    acos
    acosh
    acospi
    add
    after_all
    approx_max_k
    approx_min_k
    argmax
    argmin
    asin
    asinh
    asinpi
    atan
    atan2
    atan2pi
    atanh
    atanpi
    batch_matmul
    bessel_i0e
    bessel_i1e
    betainc
    bitcast_convert_type
    bitwise_and
    bitwise_not
    bitwise_or
    bitwise_xor
    population_count
    broadcast
    broadcast_in_dim
    broadcast_like
    broadcast_shapes
    broadcast_to_rank
    broadcasted_iota
    cbrt
    ceil
    clamp
    clz
    collapse
    complex
    composite
    concatenate
    conj
    conv
    convert_element_type
    conv_dimension_numbers
    conv_general_dilated
    conv_general_dilated_local
    conv_general_dilated_patches
    conv_transpose
    conv_with_general_padding
    cos
    cosh
    cospi
    cumlogsumexp
    cummax
    cummin
    cumprod
    cumsum
    digamma
    div
    dot
    dot_general
    dot_general_ext
    dynamic_index_in_dim
    dynamic_slice
    dynamic_slice_in_dim
    dynamic_update_index_in_dim
    dynamic_update_slice
    dynamic_update_slice_in_dim
    empty
    eq
    erf
    erfc
    erf_inv
    exp
    exp2
    exp2m1
    expand_dims
    expm1
    fft
    floor
    fma
    fmuladd
    full
    full_like
    gather
    ge
    gt
    igamma
    igamma_grad_a
    igammac
    imag
    index_in_dim
    index_take
    integer_pow
    iota
    is_finite
    le
    lgamma
    log
    log1p
    log2
    log2p1
    logistic
    lt
    max
    min
    mul
    mulhi
    ne
    neg
    nextafter
    one_minus_square
    optimization_barrier
    pad
    platform_dependent
    polynomial
    polygamma
    population_count
    pow
    random_gamma_grad
    ragged_all_to_all
    ragged_dot
    ragged_dot_general
    real
    reciprocal
    reduce
    reduce_and
    reduce_max
    reduce_min
    reduce_or
    reduce_precision
    reduce_prod
    reduce_sum
    reduce_window
    reduce_xor
    rem
    reshape
    rev
    rng_bit_generator
    rng_uniform
    round
    rsqrt
    scaled_dot
    scatter
    scatter_add
    scatter_apply
    scatter_max
    scatter_min
    scatter_mul
    scatter_sub
    shift_left
    shift_right_arithmetic
    shift_right_logical
    sign
    sin
    sinh
    sinpi
    slice
    slice_in_dim
    sort
    sort_key_val
    split
    sqrt
    square
    squeeze
    stack
    stage
    sub
    tan
    tanh
    tanpi
    tile
    top_k
    transpose
    unstack
    zeta

.. _lax-control-flow:

제어 흐름 연산자
----------------

.. autosummary::
  :toctree: _autosummary

    associative_scan
    cond
    fori_loop
    map
    scan
    select
    select_n
    switch
    while_loop

커스텀 기울기 연산자
--------------------

.. autosummary::
  :toctree: _autosummary

    stop_gradient
    custom_linear_solve
    custom_root

.. _jax-parallel-operators:

병렬 연산자
-----------

.. autosummary::
  :toctree: _autosummary

    all_gather
    all_to_all
    psum
    psum_scatter
    pmax
    pmin
    pmean
    ppermute
    pshuffle
    pswapaxes
    axis_index
    axis_size
    psend
    precv
    pbroadcast

샤딩 관련 연산자
----------------
.. autosummary::
  :toctree: _autosummary

    with_sharding_constraint

선형 대수 연산자 (jax.lax.linalg)
---------------------------------

.. automodule:: jax.lax.linalg

.. autosummary::
  :toctree: _autosummary

    cholesky
    cholesky_update
    eig
    eigh
    hessenberg
    householder_product
    lu
    lu_pivots_to_permutation
    ormqr
    qdwh
    qr
    schur
    svd
    SvdAlgorithm
    symmetric_product
    triangular_solve
    tridiagonal
    tridiagonal_solve

.. autoclass:: EigImplementation
   :members:
   :undoc-members:
.. autoclass:: EighImplementation
   :members:
   :undoc-members:


인자 클래스
-----------

.. currentmodule:: jax.lax

.. autoclass:: AccuracyMode
   :members:
   :undoc-members:
.. autoclass:: BlockScaling
.. autoclass:: ConvDimensionNumbers
.. autoclass:: ConvGeneralDilatedDimensionNumbers
.. autoclass:: DotAlgorithm
.. autoclass:: DotAlgorithmPreset
   :members:
   :undoc-members:
   :member-order: bysource
.. autoclass:: DotDimensionNumbers
.. autoclass:: FftType
  :members:
.. autoclass:: GatherDimensionNumbers
.. autoclass:: GatherScatterMode
.. autoclass:: Precision
.. autoclass:: PrecisionLike
.. autoclass:: RaggedDotDimensionNumbers
.. autoclass:: RandomAlgorithm
  :members:
  :member-order: bysource
.. autoclass:: RoundingMethod
  :members:
  :member-order: bysource
.. autoclass:: ScatterDimensionNumbers
.. autoclass:: StructuredSparsity
.. autoclass:: Tolerance
