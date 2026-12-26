.. _type-promotion:

타입 승격 의미론
================

이 문서에서는 JAX의 타입 승격 규칙, 즉 각 타입 쌍에 대한 :func:`jax.numpy.promote_types`\ 의 결과를 설명합니다. 아래 내용을 설계할 때 고려한 배경은 `JAX 타입 승격 의미론의 설계 <https://docs.jax.dev/en/latest/jep/9407-type-promotion.html>`_\ 를 참고하세요.

JAX의 타입 승격 동작은 다음 타입 승격 격자(lattice)로 결정됩니다:

.. image:: ../_static/type_lattice.svg

.. 위 그림은 다음 코드로 생성했습니다:
    import networkx as nx
    import matplotlib.pyplot as plt
    lattice = {
      'b1': ['i*'], 'u1': ['u2', 'i2'], 'u2': ['i4', 'u4'], 'u4': ['u8', 'i8'], 'u8': ['f*'],
      'i*': ['u1', 'i1'], 'i1': ['i2'], 'i2': ['i4'], 'i4': ['i8'], 'i8': ['f*'],
      'f*': ['c*', 'f2', 'bf'], 'bf': ['f4'], 'f2': ['f4'], 'f4': ['c8', 'f8'], 'f8': ['c16'],
      'c*': ['c8'], 'c8': ['c16'], 'c16': [],
    }
    graph = nx.from_dict_of_lists(lattice, create_using=nx.DiGraph)
    pos = {
      'b1': [0, 0], 'u1': [2, 0], 'u2': [3, 0], 'u4': [4, 0], 'u8': [5, 0],
      'i*': [1, 1], 'i1': [2, 2], 'i2': [3, 2], 'i4': [4, 2], 'i8': [5, 2],
      'f*': [6, 1], 'bf': [7.5, 0.6], 'f2': [7.5, 1.4], 'f4': [9, 1], 'f8': [10, 1],
      'c*': [7, 2], 'c8': [10, 2], 'c16': [11, 2],
    }
    fig, ax = plt.subplots(figsize=(8, 2.6))
    nx.draw(graph, with_labels=True, node_size=650, node_color='lightgray', pos=pos, ax=ax)
    fig.savefig('type_lattice.svg', bbox_inches='tight')

여기서 각 기호의 의미는 예를 들어 다음과 같습니다:

* ``b1``: :code:`np.bool_`
* ``i2``: :code:`np.int16`
* ``u4``: :code:`np.uint32`
* ``bf``: :code:`np.bfloat16`
* ``f2``: :code:`np.float16`
* ``c8``: :code:`np.complex64`
* ``i*``: Python :code:`int` 또는 약한 타입의 :code:`int`
* ``f*``: Python :code:`float` 또는 약한 타입의 :code:`float`
* ``c*``: Python :code:`complex` 또는 약한 타입의 :code:`complex`

약한 타입에 대한 자세한 내용은 아래의 :ref:`weak-types`\ 을 참고하세요.

두 타입 사이의 승격 결과는 이 격자에서 두 타입의 `결합(join) <https://en.wikipedia.org/wiki/Join_and_meet>`_\ 으로 정해지며, 이로부터 다음과 같은 이항 승격 표가 만들어집니다:

.. raw:: html

    <style>
        #types table {
          border: 2px solid #aaa;
        }

        #types td, #types th {
          border: 1px solid #ddd;
          padding: 3px;
        }
        #types th {
          border-bottom: 1px solid #aaa;
        }
        #types tr:nth-child(even){background-color: #f2f2f2;}
        #types .d {
          background-color: #ccf2cc;
        }
        #types td:first-child{
          background-color: #f2f2f2;
          border-right: 1px solid #aaa;
          font-weight: bold;
        }
        #types tr:first-child{background-color: #f2f2f2;}
    </style>

    <table id="types">
    <tr><th></th><th>b1</th><th>u1</th><th>u2</th><th>u4</th><th>u8</th><th>i1</th><th>i2</th><th>i4</th><th>i8</th><th>bf</th><th>f2</th><th>f4</th><th>f8</th><th>c8</th><th>c16</th><th>i*</th><th>f*</th><th>c*</th></tr>
    <tr><td>b1</td><td>b1</td><td>u1</td><td>u2</td><td>u4</td><td>u8</td><td>i1</td><td>i2</td><td>i4</td><td>i8</td><td class="d">bf</td><td>f2</td><td>f4</td><td>f8</td><td>c8</td><td>c16</td><td>i*</td><td>f*</td><td>c*</td></tr>
    <tr><td>u1</td><td>u1</td><td>u1</td><td>u2</td><td>u4</td><td>u8</td><td>i2</td><td>i2</td><td>i4</td><td>i8</td><td class="d">bf</td><td>f2</td><td>f4</td><td>f8</td><td>c8</td><td>c16</td><td class="d">u1</td><td>f*</td><td>c*</td></tr>
    <tr><td>u2</td><td>u2</td><td>u2</td><td>u2</td><td>u4</td><td>u8</td><td>i4</td><td>i4</td><td>i4</td><td>i8</td><td class="d">bf</td><td class="d">f2</td><td>f4</td><td>f8</td><td>c8</td><td>c16</td><td class="d">u2</td><td>f*</td><td>c*</td></tr>
    <tr><td>u4</td><td>u4</td><td>u4</td><td>u4</td><td>u4</td><td>u8</td><td>i8</td><td>i8</td><td>i8</td><td>i8</td><td class="d">bf</td><td class="d">f2</td><td class="d">f4</td><td>f8</td><td class="d">c8</td><td>c16</td><td class="d">u4</td><td>f*</td><td>c*</td></tr>
    <tr><td>u8</td><td>u8</td><td>u8</td><td>u8</td><td>u8</td><td>u8</td><td>f*</td><td>f*</td><td>f*</td><td>f*</td><td class="d">bf</td><td class="d">f2</td><td class="d">f4</td><td>f8</td><td class="d">c8</td><td>c16</td><td class="d">u8</td><td>f*</td><td>c*</td></tr>
    <tr><td>i1</td><td>i1</td><td>i2</td><td>i4</td><td>i8</td><td>f*</td><td>i1</td><td>i2</td><td>i4</td><td>i8</td><td class="d">bf</td><td>f2</td><td>f4</td><td>f8</td><td>c8</td><td>c16</td><td class="d">i1</td><td>f*</td><td>c*</td></tr>
    <tr><td>i2</td><td>i2</td><td>i2</td><td>i4</td><td>i8</td><td>f*</td><td>i2</td><td>i2</td><td>i4</td><td>i8</td><td class="d">bf</td><td class="d">f2</td><td>f4</td><td>f8</td><td>c8</td><td>c16</td><td class="d">i2</td><td>f*</td><td>c*</td></tr>
    <tr><td>i4</td><td>i4</td><td>i4</td><td>i4</td><td>i8</td><td>f*</td><td>i4</td><td>i4</td><td>i4</td><td>i8</td><td class="d">bf</td><td class="d">f2</td><td class="d">f4</td><td>f8</td><td class="d">c8</td><td>c16</td><td class="d">i4</td><td>f*</td><td>c*</td></tr>
    <tr><td>i8</td><td>i8</td><td>i8</td><td>i8</td><td>i8</td><td>f*</td><td>i8</td><td>i8</td><td>i8</td><td>i8</td><td class="d">bf</td><td class="d">f2</td><td class="d">f4</td><td>f8</td><td class="d">c8</td><td>c16</td><td>i8</td><td>f*</td><td>c*</td></tr>
    <tr><td>bf</td><td class="d">bf</td><td class="d">bf</td><td class="d">bf</td><td class="d">bf</td><td class="d">bf</td><td class="d">bf</td><td class="d">bf</td><td class="d">bf</td><td class="d">bf</td><td class="d">bf</td><td class="d">f4</td><td class="d">f4</td><td class="d">f8</td><td class="d">c8</td><td class="d">c16</td><td class="d">bf</td><td class="d">bf</td><td class="d">c8</td></tr>
    <tr><td>f2</td><td>f2</td><td>f2</td><td class="d">f2</td><td class="d">f2</td><td class="d">f2</td><td>f2</td><td class="d">f2</td><td class="d">f2</td><td class="d">f2</td><td class="d">f4</td><td>f2</td><td>f4</td><td>f8</td><td>c8</td><td>c16</td><td class="d">f2</td><td class="d">f2</td><td class="d">c8</td></tr>
    <tr><td>f4</td><td>f4</td><td>f4</td><td>f4</td><td class="d">f4</td><td class="d">f4</td><td>f4</td><td>f4</td><td class="d">f4</td><td class="d">f4</td><td class="d">f4</td><td>f4</td><td>f4</td><td>f8</td><td>c8</td><td>c16</td><td class="d">f4</td><td class="d">f4</td><td class="d">c8</td></tr>
    <tr><td>f8</td><td>f8</td><td>f8</td><td>f8</td><td>f8</td><td>f8</td><td>f8</td><td>f8</td><td>f8</td><td>f8</td><td class="d">f8</td><td>f8</td><td>f8</td><td>f8</td><td>c16</td><td>c16</td><td>f8</td><td>f8</td><td>c16</td></tr>
    <tr><td>c8</td><td>c8</td><td>c8</td><td>c8</td><td class="d">c8</td><td class="d">c8</td><td>c8</td><td>c8</td><td class="d">c8</td><td class="d">c8</td><td class="d">c8</td><td>c8</td><td>c8</td><td>c16</td><td>c8</td><td>c16</td><td class="d">c8</td><td class="d">c8</td><td class="d">c8</td></tr>
    <tr><td>c16</td><td>c16</td><td>c16</td><td>c16</td><td>c16</td><td>c16</td><td>c16</td><td>c16</td><td>c16</td><td>c16</td><td class="d">c16</td><td>c16</td><td>c16</td><td>c16</td><td>c16</td><td>c16</td><td>c16</td><td>c16</td><td>c16</td></tr>
    <tr><td>i*</td><td>i*</td><td class="d">u1</td><td class="d">u2</td><td class="d">u4</td><td class="d">u8</td><td class="d">i1</td><td class="d">i2</td><td class="d">i4</td><td>i8</td><td class="d">bf</td><td class="d">f2</td><td class="d">f4</td><td>f8</td><td class="d">c8</td><td>c16</td><td>i*</td><td>f*</td><td>c*</td></tr>
    <tr><td>f*</td><td>f*</td><td>f*</td><td>f*</td><td>f*</td><td>f*</td><td>f*</td><td>f*</td><td>f*</td><td>f*</td><td class="d">bf</td><td class="d">f2</td><td class="d">f4</td><td>f8</td><td class="d">c8</td><td>c16</td><td>f*</td><td>f*</td><td>c*</td></tr>
    <tr><td>c*</td><td>c*</td><td>c*</td><td>c*</td><td>c*</td><td>c*</td><td>c*</td><td>c*</td><td>c*</td><td>c*</td><td class="d">c8</td><td class="d">c8</td><td class="d">c8</td><td>c16</td><td class="d">c8</td><td>c16</td><td>c*</td><td>c*</td><td>c*</td></tr>
    </table><p>

.. 위 표는 다음 Python 코드로 생성했습니다.
    import numpy as np
    import jax.numpy as jnp
    from jax._src import dtypes

    types = [np.bool_, np.uint8, np.uint16, np.uint32, np.uint64,
              np.int8, np.int16, np.int32, np.int64,
              jnp.bfloat16, np.float16, np.float32, np.float64,
              np.complex64, np.complex128, int, float, complex]

    def name(d):
      if d == jnp.bfloat16:
        return "bf"
      itemsize = "*" if d in {int, float, complex} else np.dtype(d).itemsize
      return f"{np.dtype(d).kind}{itemsize}"

    out = "<tr><th></th>"
    for t in types:
      out += "<th>{}</th>".format(name(t))
    out += "</tr>\n"

    for t1 in types:
      out += "<tr><td>{}</td>".format(name(t1))
      for t2 in types:
        t, weak_type = dtypes.lattice_result_type(t1, t2)
        if weak_type:
          t = type(t.type(0).item())
        different = jnp.bfloat16 in (t1, t2) or jnp.promote_types(t1, t2) is not np.promote_types(t1, t2)
        out += "<td{}>{}</td>".format(" class=\"d\"" if different else "", name(t))
      out += "</tr>\n"

    print(out)

위 표에서 배경이 녹색으로 강조된 셀은 JAX의 타입 승격 규칙이 :func:`numpy.promote_types`\ 로 주어지는 NumPy의 규칙과 다른 경우입니다. 차이점은 크게 세 가지입니다:

* 약한 타입의 값을 같은 범주에 속하는 타입 있는 JAX 값과 함께 승격할 때, JAX는 항상 JAX 값의 정밀도를 우선합니다. 예를 들어 ``jnp.int16(1) + 1``\ 은 ``int16``\ 을 반환하지만, :func:`numpy.promote_types`\ 라면 ``int64``\ 가 됩니다. (NumPy 1.x의 산술 연산도 ``int64``\ 로 승격했습니다. NumPy 2는 `NEP 50 <https://numpy.org/neps/nep-0050-scalar-promotion.html>`_\ 에서 약한 Python 스칼라를 채택했으므로, 이제 NumPy의 산술 연산은 이 점에서 JAX와 일치합니다.) 이는 Python 스칼라 값에만 적용됩니다. 상수가 NumPy 배열이라면 위의 격자에 따라 타입이 승격됩니다. 예를 들어 ``jnp.int16(1) + np.array(1)``\ 은 ``int64``\ 를 반환합니다(64비트 타입이 비활성화되어 있으면 ``int32``\ 를 반환합니다. :ref:`default-dtypes`\ 를 참고하세요).

* 정수 또는 불리언 타입을 부동소수점 또는 복소수 타입과 함께 승격할 때, JAX는 항상 부동소수점 또는 복소수 쪽의 타입을 우선합니다.

* JAX는 신경망 학습에 유용한 비표준 16비트 부동소수점 타입인 `bfloat16 <https://en.wikipedia.org/wiki/Bfloat16_floating-point_format>`_\ (:code:`jax.numpy.bfloat16`)을 지원합니다. 눈여겨볼 만한 승격 동작은 IEEE-754 :code:`float16`\ 과의 관계뿐이며, :code:`bfloat16`\ 과 함께 쓰면 :code:`float32`\ 로 승격됩니다.

NumPy와 JAX가 다른 이유는 GPU나 TPU 같은 가속기 장치가 64비트 부동소수점 타입을 사용할 때 상당한 성능 손실을 겪거나(GPU), 64비트 부동소수점 타입을 아예 지원하지 않기(TPU) 때문입니다. 기존 NumPy의 승격 규칙은 64비트 타입으로 지나치게 쉽게 승격하므로, 가속기에서 실행하도록 설계된 시스템에는 문제가 됩니다.

JAX는 최신 가속기 장치에 더 적합하고 부동소수점 타입을 덜 공격적으로 승격하는 규칙을 사용합니다. JAX가 부동소수점 타입에 사용하는 승격 규칙은 PyTorch의 규칙과 비슷합니다.

Python 연산자 디스패치의 영향
-----------------------------
``+`` 같은 Python 연산자는 더하는 두 값의 Python 타입에 따라 디스패치된다는 점을 기억하세요. 즉 ``np.int32(1) + np.float16(1)``\ 은 NumPy 규칙으로 승격되고, ``jnp.int32(1) + jnp.float16(1)``\ 은 JAX 규칙으로 승격됩니다. 둘을 섞으면 승격에 결합 법칙이 성립하지 않아 혼란스러울 수 있습니다. ``np.int32(1) + np.float16(1) + jnp.float16(1)``\ 은 먼저 NumPy의 규칙에 따라 64비트 부동소수점으로 승격되지만, ``np.int32(1) + (np.float16(1) + jnp.float16(1))``\ 은 처음부터 끝까지 JAX의 규칙이 적용되어 ``float16``\ 으로 유지됩니다.

.. _weak-types:

JAX의 약한 타입 값
------------------
JAX의 *약한 타입*\ (weakly-typed) 값은 대부분의 경우 Python 스칼라와 같은 승격 동작을 하는 값으로 생각할 수 있습니다. 다음 코드의 정수 스칼라 ``2``\ 가 그 예입니다:

.. code-block:: python

   >>> x = jnp.arange(5, dtype='int8')
   >>> 2 * x
   Array([0, 2, 4, 6, 8], dtype=int8)

JAX의 약한 타입 체계는 JAX 값과, Python 스칼라 리터럴처럼 사용자가 타입을 명시하지 않은 값 사이의 이항 연산에서 원치 않는 타입 승격을 막기 위해 설계되었습니다. 예를 들어 ``2``\ 가 약한 타입으로 취급되지 않는다면 위의 표현식에서는 암묵적인 타입 승격이 일어날 것입니다:

.. code-block:: python

   >>> jnp.int32(2) * x
   Array([0, 2, 4, 6, 8], dtype=int32)

JAX에서 Python 스칼라를 사용하면, JIT 컴파일된 함수에 전달할 때처럼 :class:`jax.Array` 객체로 변환되는 경우가 있습니다. 이때도 원하는 승격 의미론을 유지하도록 :class:`jax.Array` 객체는 ``weak_type`` 플래그를 지니며, 배열의 문자열 표현에서 이를 확인할 수 있습니다:

.. code-block:: python

   >>> jnp.asarray(2)
   Array(2, dtype=int32, weak_type=True)

``dtype``\ 을 명시적으로 지정하면 표준적인 강한 타입의 배열 값이 만들어집니다:

.. code-block:: python

   >>> jnp.asarray(2, dtype='int32')
   Array(2, dtype=int32)


.. _strict-dtype-promotion:

엄격한 dtype 승격
-----------------
상황에 따라서는 암묵적인 타입 승격을 비활성화하고 모든 승격을 명시하도록 요구하는 편이 유용할 수 있습니다. JAX에서는 ``jax_numpy_dtype_promotion`` 플래그를 ``'strict'``\ 로 설정하면 됩니다. 지역적으로는 컨텍스트 매니저를 사용할 수 있습니다:

.. code-block:: python

  >>> x = jnp.float32(1)
  >>> y = jnp.int32(1)
  >>> with jax.numpy_dtype_promotion('strict'):
  ...   z = x + y  # doctest: +SKIP
  ...
  Traceback (most recent call last):
  TypePromotionError: Input dtypes ('float32', 'int32') have no available implicit
  dtype promotion path when jax_numpy_dtype_promotion=strict. Try explicitly casting
  inputs to the desired output type, or set jax_numpy_dtype_promotion=standard.

편의를 위해 엄격한 승격 모드에서도 부동소수점 원소의 정밀도가 같은 실수 dtype과 복소수 dtype 사이의 승격(``float32``\ 와 ``complex64``, ``float64``\ 와 ``complex128``)과 안전한 약한 타입 승격은 허용됩니다. 따라서 JAX 배열과 Python 스칼라를 섞는 코드는 그대로 작성할 수 있습니다:

.. code-block:: python

  >>> with jax.numpy_dtype_promotion('strict'):
  ...   z = x + 1
  >>> print(z)
  2.0

이 설정을 전역으로 적용하고 싶다면 표준 설정 업데이트를 사용하세요::

  jax.config.update('jax_numpy_dtype_promotion', 'strict')

기본값인 표준 타입 승격으로 되돌리려면 이 설정을 ``'standard'``\ 로 설정하세요::

  jax.config.update('jax_numpy_dtype_promotion', 'standard')
