랭크 승격 경고
==============

`NumPy 브로드캐스팅 규칙
<https://numpy.org/doc/stable/user/basics.broadcasting.html#general-broadcasting-rules>`\ _에
따르면 인자의 랭크(rank, 배열 축의 개수)가 다른 랭크로 자동 승격될 수 있습니다. 의도한 경우라면 편리하지만, 랭크 승격이 조용히 일어나 근본적인 형태(shape) 오류를 가리면 예상치 못한 버그로 이어질 수 있습니다.

다음은 랭크 승격의 예입니다:

>>> from jax import numpy as jnp
>>> x = jnp.arange(12).reshape(4, 3)
>>> y = jnp.array([0, 1, 0])
>>> x + y
Array([[ 0,  2,  2],
       [ 3,  5,  5],
       [ 6,  8,  8],
       [ 9, 11, 11]], dtype=int32)

뜻밖의 동작을 피하려면, 랭크 승격이 필요한 표현식이 경고나 오류를 내도록 :code:`jax.numpy`\ 를 설정할 수 있습니다. 일반 NumPy처럼 허용하도록 둘 수도 있습니다. 설정 옵션의 이름은 :code:`jax_numpy_rank_promotion`\ 이며, 문자열 값 :code:`allow`, :code:`warn`, :code:`raise`\ 를 받습니다. 기본값은 :code:`allow`\ 로, 경고나 오류 없이 랭크 승격을 허용합니다. :code:`raise`\ 로 설정하면 랭크 승격 시 오류가 발생하고, :code:`warn`\ 으로 설정하면 랭크 승격이 처음 일어날 때 경고가 발생합니다.

:func:`jax.numpy_rank_promotion` 컨텍스트 매니저를 사용하면 이 옵션을 지역적으로 설정할 수 있습니다:

.. code-block:: python

   with jax.numpy_rank_promotion("warn"):
     z = x + y

전역으로 설정하는 방법도 여러 가지입니다. 그중 하나는 코드에서 :code:`jax.config`\ 를 사용하는 것입니다:

.. code-block:: python

  import jax
  jax.config.update("jax_numpy_rank_promotion", "warn")

환경 변수 :code:`JAX_NUMPY_RANK_PROMOTION`\ 을 사용할 수도 있습니다. 예를 들면 :code:`JAX_NUMPY_RANK_PROMOTION='warn'`\ 과 같습니다. 마지막으로, :code:`absl-py`\ 를 사용한다면 명령줄 플래그로 옵션을 설정할 수 있습니다.
