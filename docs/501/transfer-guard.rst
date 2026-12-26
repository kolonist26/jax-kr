
.. _jax-501-transfer-guard:

전송 가드
=========

JAX는 타입 변환이나 입력 샤딩을 수행하는 동안 호스트와 장치 사이, 또는 장치와 장치 사이에서 데이터를 전송할 수 있습니다. 의도하지 않은 전송을 로그로 남기거나 금지하려면 JAX 전송 가드(transfer guard)를 설정하세요.

JAX 전송 가드는 전송을 두 가지 유형으로 구분합니다:

* 명시적 전송: ``jax.device_put*()`` 및 ``jax.device_get()`` 호출.
* 암시적 전송: 그 밖의 전송(예: ``jax.Array`` 출력).

전송 가드는 가드 수준에 따라 다음과 같이 동작합니다:

* ``"allow"``: 모든 전송을 조용히 허용합니다(기본값).
* ``"log"``: 암시적 전송을 로그로 남기고 허용합니다. 명시적 전송은 조용히 허용합니다.
* ``"disallow"``: 암시적 전송을 금지합니다. 명시적 전송은 조용히 허용합니다.
* ``"log_explicit"``: 모든 전송을 로그로 남기고 허용합니다.
* ``"disallow_explicit"``: 모든 전송을 금지합니다.

전송을 금지할 때 JAX는 ``RuntimeError``\ 를 발생시킵니다.

전송 가드는 표준 JAX 설정 시스템을 사용합니다:

* 명령줄 플래그 ``--jax_transfer_guard=GUARD_LEVEL``\ 과 ``jax.config.update("jax_transfer_guard", GUARD_LEVEL)``\ 은 전역 옵션을 설정합니다.
* 컨텍스트 관리자 ``with jax.transfer_guard(GUARD_LEVEL): ...``\ 은 컨텍스트 관리자의 범위 안에서 스레드 로컬 옵션을 설정합니다.

다른 JAX 설정 옵션과 마찬가지로, 새로 생성된 스레드는 자신이 생성된 범위에서 활성화되어 있던 스레드 로컬 옵션이 아니라 전역 옵션을 사용한다는 점에 유의하세요.

전송 가드는 전송 방향에 따라 더 선택적으로 적용할 수도 있습니다. 이때 플래그와 컨텍스트 관리자의 이름 뒤에는 해당 전송 방향이 붙습니다(예: ``--jax_transfer_guard_host_to_device``\ 와 ``jax.transfer_guard_host_to_device``):

* ``"host_to_device"``: Python 값이나 NumPy 배열을 JAX 온디바이스 버퍼로 변환합니다.
* ``"device_to_device"``: JAX 온디바이스 버퍼를 다른 장치로 복사합니다.
* ``"device_to_host"``: JAX 온디바이스 버퍼를 가져옵니다.

CPU 장치의 버퍼를 가져오는 것은 전송 가드 수준과 관계없이 항상 허용됩니다.

다음은 가속기에서 전송 가드를 사용하는 예입니다. (위에서 설명했듯이 CPU에서는 ``z``\ 를 가져오는 것이 허용됩니다.)

.. code-block:: python

   >>> jax.config.update("jax_transfer_guard", "allow")  # 기본값입니다.
   >>>
   >>> x = jnp.array(1)
   >>> y = jnp.array(2)
   >>> z = jnp.array(3)
   >>>
   >>> print("x", x)  # 모든 전송이 허용됩니다.
   x 1
   >>> with jax.transfer_guard("disallow"):
   ...   print("x", x)  # x는 이미 호스트로 가져온 상태입니다.
   ...   print("y", jax.device_get(y))  # 명시적 전송은 허용됩니다.
   ...   try:
   ...     print("z", z)  # 암시적 전송은 금지됩니다.
   ...     assert False, "This line is expected to be unreachable."
   ...   except:
   ...     print("z could not be fetched")  # doctest: +SKIP
   x 1
   y 2
   z could not be fetched
