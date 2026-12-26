``jax.numpy`` 모듈
==================

.. currentmodule:: jax.numpy

.. automodule:: jax.numpy

:mod:`jax.lax`\ 의 프리미티브를 사용해 NumPy API를 구현합니다.

JAX는 NumPy API를 최대한 가깝게 따르려 하지만, NumPy를 정확히 따를 수 없는 경우도 있습니다.

* 대표적으로, JAX 배열은 불변이므로 배열을 제자리(in-place)에서 변경하는 NumPy API는 JAX에서 구현할 수 없습니다. 하지만 순수 함수형 대안 API를 제공할 수 있는 경우가 많습니다. 예를 들어 배열의 제자리 업데이트(:code:`x[i] = y`) 대신, 순수 인덱스 업데이트 함수 :code:`x.at[i].set(y)`\ 를 제공합니다(:attr:`ndarray.at` 참고).

* 이와 관련해, 일부 NumPy 함수는 가능하면 배열의 뷰를 반환합니다(예: :func:`transpose`, :func:`reshape`). 이러한 함수의 JAX 버전은 뷰 대신 복사본을 반환합니다. 다만 일련의 연산을 :func:`jax.jit`\ 으로 컴파일하면 XLA의 최적화로 이러한 복사가 제거되는 경우가 많습니다.

* NumPy는 값을 :code:`float64` 타입으로 매우 적극적으로 승격합니다. JAX는 타입 승격에 덜 적극적일 때가 있습니다(:ref:`type-promotion` 참고).

* 일부 NumPy 루틴은 출력 형태가 데이터에 따라 달라집니다(예: :func:`unique`, :func:`nonzero`). XLA 컴파일러는 컴파일 시점에 배열 형태를 알아야 하므로 이러한 연산은 JIT과 호환되지 않습니다. 그래서 JAX는 이러한 함수에 선택적 인자 ``size``\ 를 추가했으며, 이를 정적으로 지정하면 JIT과 함께 사용할 수 있습니다.

적용 가능한 거의 모든 NumPy 함수가 ``jax.numpy`` 네임스페이스에 구현되어 있으며, 그 목록은 다음과 같습니다.

.. Generate the list below as follows:
   >>> import jax.numpy, numpy
   >>> fns = set(dir(numpy)) & set(dir(jax.numpy))
   >>> print('\n'.join('    ' + x for x in fns if callable(getattr(jax.numpy, x))))  # doctest: +SKIP

   # Finally, sort the list using sort(1), which is different than Python's
   # sorted() function.

.. autosummary::
  :toctree: _autosummary

    ndarray.at
    abs
    absolute
    acos
    acosh
    add
    all
    allclose
    amax
    amin
    angle
    any
    append
    apply_along_axis
    apply_over_axes
    arange
    arccos
    arccosh
    arcsin
    arcsinh
    arctan
    arctan2
    arctanh
    argmax
    argmin
    argpartition
    argsort
    argwhere
    around
    array
    array_equal
    array_equiv
    array_repr
    array_split
    array_str
    asarray
    asin
    asinh
    astype
    atan
    atanh
    atan2
    atleast_1d
    atleast_2d
    atleast_3d
    average
    bartlett
    bincount
    bitwise_and
    bitwise_count
    bitwise_invert
    bitwise_left_shift
    bitwise_not
    bitwise_or
    bitwise_right_shift
    bitwise_xor
    blackman
    block
    bool_
    broadcast_arrays
    broadcast_shapes
    broadcast_to
    c_
    can_cast
    cbrt
    cdouble
    ceil
    character
    choose
    clip
    column_stack
    complex_
    complex128
    complex64
    complexfloating
    ComplexWarning
    compress
    concat
    concatenate
    conj
    conjugate
    convolve
    copy
    copysign
    corrcoef
    correlate
    cos
    cosh
    count_nonzero
    cov
    cross
    csingle
    cumprod
    cumsum
    cumulative_prod
    cumulative_sum
    deg2rad
    degrees
    delete
    diag
    diag_indices
    diag_indices_from
    diagflat
    diagonal
    diff
    digitize
    divide
    divmod
    dot
    double
    dsplit
    dstack
    dtype
    ediff1d
    einsum
    einsum_path
    empty
    empty_like
    equal
    exp
    exp2
    expand_dims
    expm1
    extract
    eye
    fabs
    fill_diagonal
    finfo
    flatnonzero
    flexible
    flip
    fliplr
    flipud
    float_
    float_power
    float16
    float32
    float64
    floating
    floor
    floor_divide
    fmax
    fmin
    fmod
    frexp
    frombuffer
    fromfile
    fromfunction
    fromiter
    frompyfunc
    fromstring
    from_dlpack
    full
    full_like
    gcd
    generic
    geomspace
    get_printoptions
    gradient
    greater
    greater_equal
    hamming
    hanning
    heaviside
    histogram
    histogram_bin_edges
    histogram2d
    histogramdd
    hsplit
    hstack
    hypot
    i0
    identity
    iinfo
    imag
    index_exp
    indices
    inexact
    inner
    insert
    int_
    int16
    int32
    int64
    int8
    integer
    interp
    intersect1d
    invert
    isclose
    iscomplex
    iscomplexobj
    isdtype
    isfinite
    isin
    isinf
    isnan
    isneginf
    isposinf
    isreal
    isrealobj
    isscalar
    issubdtype
    iterable
    ix_
    kaiser
    kron
    lcm
    ldexp
    left_shift
    less
    less_equal
    lexsort
    linspace
    load
    log
    log10
    log1p
    log2
    logaddexp
    logaddexp2
    logical_and
    logical_not
    logical_or
    logical_xor
    logspace
    mask_indices
    matmul
    matrix_transpose
    matvec
    max
    maximum
    mean
    median
    meshgrid
    mgrid
    min
    minimum
    minmax
    mod
    modf
    moveaxis
    multiply
    nan_to_num
    nanargmax
    nanargmin
    nancumprod
    nancumsum
    nanmax
    nanmean
    nanmedian
    nanmin
    nanpercentile
    nanprod
    nanquantile
    nanstd
    nansum
    nanvar
    ndarray
    ndim
    negative
    nextafter
    nonzero
    not_equal
    number
    object_
    ogrid
    ones
    ones_like
    outer
    packbits
    pad
    partition
    percentile
    permute_dims
    piecewise
    place
    poly
    polyadd
    polyder
    polydiv
    polyfit
    polyint
    polymul
    polysub
    polyval
    positive
    pow
    power
    printoptions
    prod
    promote_types
    ptp
    put
    put_along_axis
    quantile
    r_
    rad2deg
    radians
    ravel
    ravel_multi_index
    real
    reciprocal
    remainder
    repeat
    reshape
    resize
    result_type
    right_shift
    rint
    roll
    rollaxis
    roots
    rot90
    round
    s_
    save
    savez
    searchsorted
    select
    set_printoptions
    setdiff1d
    setxor1d
    shape
    sign
    signbit
    signedinteger
    sin
    sinc
    single
    sinh
    size
    sort
    sort_complex
    spacing
    split
    sqrt
    square
    squeeze
    stack
    std
    subtract
    sum
    swapaxes
    take
    take_along_axis
    tan
    tanh
    tensordot
    tile
    top_k
    trace
    trapezoid
    transpose
    tri
    tril
    tril_indices
    tril_indices_from
    trim_zeros
    triu
    triu_indices
    triu_indices_from
    true_divide
    trunc
    ufunc
    uint
    uint16
    uint32
    uint64
    uint8
    union1d
    unique
    unique_all
    unique_counts
    unique_inverse
    unique_values
    unpackbits
    unravel_index
    unstack
    unsignedinteger
    unwrap
    vander
    var
    vdot
    vecdot
    vecmat
    vectorize
    vsplit
    vstack
    where
    zeros
    zeros_like

jax.numpy.fft
-------------

.. automodule:: jax.numpy.fft

.. autosummary::
  :toctree: _autosummary

  fft
  fft2
  fftfreq
  fftn
  fftshift
  hfft
  ifft
  ifft2
  ifftn
  ifftshift
  ihfft
  irfft
  irfft2
  irfftn
  rfft
  rfft2
  rfftfreq
  rfftn

jax.numpy.linalg
----------------

.. automodule:: jax.numpy.linalg

.. autosummary::
  :toctree: _autosummary

  cholesky
  cond
  cross
  det
  diagonal
  eig
  eigh
  eigvals
  eigvalsh
  inv
  lstsq
  matmul
  matrix_norm
  matrix_power
  matrix_rank
  matrix_transpose
  multi_dot
  norm
  outer
  pinv
  qr
  slogdet
  solve
  svd
  svdvals
  tensordot
  tensorinv
  tensorsolve
  trace
  vector_norm
  vecdot

JAX 배열
--------
JAX의 :class:`~jax.Array`\ (및 별칭인 :class:`jax.numpy.ndarray`)는 JAX의 핵심 배열 객체로, :class:`numpy.ndarray`\ 에 해당한다고 생각하면 됩니다. :class:`numpy.ndarray`\ 와 마찬가지로 대부분의 사용자는 :class:`~jax.Array` 객체를 직접 인스턴스화할 필요가 없습니다. 대신 :func:`~jax.numpy.array`, :func:`~jax.numpy.arange`, :func:`~jax.numpy.linspace` 등 위에 나열된 :mod:`jax.numpy` 함수로 생성합니다.

복사와 직렬화
~~~~~~~~~~~~~
JAX :class:`~jax.Array` 객체는 필요한 경우 Python 표준 라이브러리 도구와 매끄럽게 동작하도록 설계되었습니다.

내장 :mod:`copy` 모듈의 :func:`copy.copy`\ 나 :func:`copy.deepcopy`\ 가 :class:`~jax.Array`\ 를 만나면 :meth:`~jax.Array.copy` 메서드를 호출한 것과 같으며, 원본 배열과 같은 장치에 버퍼의 복사본을 만듭니다. 이는 트레이싱되거나 JIT 컴파일되는 코드 안에서도 올바르게 동작하지만, 이 경우 컴파일러가 복사 연산을 생략할 수 있습니다.

내장 :mod:`pickle` 모듈이 :class:`~jax.Array`\ 를 만나면, 피클링된 :class:`numpy.ndarray` 객체와 비슷하게 간결한 비트 표현으로 직렬화합니다. 언피클링하면 *기본 장치에 놓인* 새로운 :class:`~jax.Array` 객체가 만들어집니다. 일반적으로 피클링과 언피클링은 서로 다른 런타임 환경에서 일어날 수 있고, 한 런타임의 장치 ID를 다른 런타임의 장치 ID에 대응시킬 일반적인 방법이 없기 때문입니다. 트레이싱되거나 JIT 컴파일되는 코드에서 :mod:`pickle`\ 을 사용하면 :class:`~jax.errors.ConcretizationTypeError`\ 가 발생합니다.

.. _python-array-api:

Python Array API 표준
---------------------

.. note::

  JAX v0.4.32 이전에는 JAX 배열에서 Array API를 활성화하려면 ``import jax.experimental.array_api``\ 가 필요했습니다. JAX v0.4.32부터는 이 모듈을 가져올 필요가 없으며, 가져오면 지원 중단 경고가 발생합니다. JAX v0.5.0부터는 이 모듈을 가져오면 오류가 발생합니다.

JAX v0.4.32부터 :class:`jax.Array`\ 와 :mod:`jax.numpy`\ 는 `Python Array API 표준 <Python Array API Standard_>`_\ 과 호환됩니다. Array API 네임스페이스는 :meth:`jax.Array.__array_namespace__`\ 로 접근할 수 있습니다::

    >>> def f(x):
    ...   nx = x.__array_namespace__()
    ...   return nx.sin(x) ** 2 + nx.cos(x) ** 2

    >>> import jax.numpy as jnp
    >>> x = jnp.arange(5)
    >>> f(x).round()
    Array([1., 1., 1., 1., 1.], dtype=float32)

JAX는 몇 가지 점에서 표준과 다릅니다. 특히 JAX 배열은 불변이므로 제자리 업데이트를 지원하지 않습니다. 이러한 비호환성 중 일부는 `array-api-compat`_ 모듈을 통해 해결되고 있습니다.

자세한 내용은 `Python Array API 표준 <Python Array API Standard_>`_ 문서를 참고하세요.

.. _Python Array API Standard: https://data-apis.org/array-api
.. _array-api-compat: https://github.com/data-apis/array-api-compat