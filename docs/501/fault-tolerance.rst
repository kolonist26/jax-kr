
.. _jax-501-fault-tolerance:

.. raw:: html

    <link href="../_static/fault_tolerance/fault_tolerance.css" rel="stylesheet" />
    <script src="../_static/fault_tolerance/fault_tolerance.js"></script>


내결함성을 갖춘 분산 JAX
========================

:doc:`멀티 컨트롤러 JAX <multiprocess>`\ 를 사용하면 JAX 프로그램 하나를 여러 머신에 분산해 실행할 수 있습니다. 기본적으로는 이 머신 중 *하나라도* 장애가 발생하면 *모든* 머신이 함께 실패합니다. 즉, 멀티 컨트롤러 JAX는 기본적으로 **내결함성(fault tolerance)**\ 이 없습니다.

이 글은 세 부분으로 이루어져 있습니다. 1부에서는 내결함성을 갖춘 멀티 컨트롤러 JAX 프로그램을 작성하는 기본 방법을 설명합니다. 2부에서는 내결함성을 갖춘 멀티 컨트롤러 JAX 프로그램의 예를 몇 가지 보여 줍니다. 3부에서는 멀티 컨트롤러 JAX가 내결함성을 어떻게 구현하는지 살펴봅니다.

.. warning::

    JAX의 내결함성 지원은 아직 실험적입니다. 현재 GPU에서만 완전하게 동작합니다. 아직 다듬어지지 않은 부분이 있고, 아마 버그도 있을 것이며, 언제든 바뀔 수 있습니다. 사용에 따르는 위험은 직접 감수해야 합니다.

.. note::

    TPU에서 내결함성을 갖춘 멀티 컨트롤러 JAX의 대안을 찾고 있다면 `Pathways`_ 사용을 고려해 보세요.


.. _jax-501-ft-part1:

1부: 내결함성의 기초
--------------------

기본적으로는 내결함성이 없음
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

기본적으로 멀티 컨트롤러 JAX 프로그램은 내결함성이 없습니다. *어느* 프로세스 하나라도 크래시되면 나머지 *모든* 프로세스도 의도적으로 크래시됩니다. 구체적으로 확인하기 위해 다음의 아주 간단한 스크립트 ``example.py``\ 를 살펴봅시다. 이 스크립트는 ``jax.distributed.initialize``\ 를 호출해 멀티 컨트롤러 JAX를 초기화한 다음 무한 루프에 들어갑니다.

.. literalinclude:: ../_static/fault_tolerance/while_loop.py
    :language: python
    :emphasize-lines: 12-18
    :lines: 15-
    :linenos:
    :caption: ``example.py``

GPU가 네 개인 VM에서 다음 네 명령을 각각 다른 터미널에서 실행하여, ``example.py``\ 를 프로세스 네 개로 실행하세요. ``jax.distributed.initialize``\ 의 ``local_device_ids`` 인자는 각 프로세스에 GPU 네 개 중 하나만 할당되도록 합니다. ``heartbeat_timeout_seconds`` 인자는 잠시 뒤에 설명하겠습니다.

.. code-block:: shell

    python example.py --i=0 --n=4  # 터미널 1에서
    python example.py --i=1 --n=4  # 터미널 2에서
    python example.py --i=2 --n=4  # 터미널 3에서
    python example.py --i=3 --n=4  # 터미널 4에서

이 명령을 실행하면 각 프로세스가 매초 현재 시각을 출력하는 것을 볼 수 있습니다. 이제 네 번째 프로세스에 장애를 일으켜 보세요: ``pkill -9 -f 'python example.py --i=3 --n=4'``. 약 10초 뒤에 다른 프로세스들도 종료되면서 다음과 비슷한 오류 메시지를 출력합니다:

.. code-block::

   E0926 17:26:32.075402  157988 coordination_service_agent.cc:332] Polled an error from coordination service (this can be an error from this or another task).
   F0926 17:26:32.075587  157988 client.h:77] Terminating process because the JAX distributed service detected fatal errors. This most likely indicates that another task died; see the other task logs for more details. Disable Python buffering, i.e. `python -u`, to be sure to see all the previous output. absl::Status: UNAVAILABLE: The following tasks are unhealthy (stopped sending heartbeats):
   /job:jax_worker/replica:0/task:3
   The tasks have crashed. Check the task logs for an earlier error, or scheduler events (e.g. preemption, eviction) to debug further.

   RPC: /tensorflow.CoordinationService/PollForError [type.googleapis.com/tensorflow.CoordinationServiceError='']

멀티 컨트롤러 JAX 프로그램의 프로세스는 동료 프로세스가 크래시된 것을 알아차리면 자신도 크래시되기로 합니다. 프로세스들이 `운명을 공유하는(share fate) <share fate_>`__ 것입니다. ``jax.distributed.initialize``\ 의 ``heartbeat_timeout_seconds`` 인자는 프로세스가 얼마나 기다린 뒤에 동료 프로세스가 죽었다고 결론 내릴지를 정합니다. 네 번째 프로세스를 종료하고 약 10초 뒤에 처음 세 프로세스가 크래시된 이유는 ``jax.distributed.initialize``\ 에 ``heartbeat_timeout_seconds=10``\ 을 인자로 전달했기 때문입니다.

장애에서 살아남기
^^^^^^^^^^^^^^^^^

아래와 같이 ``example.py``\ 에 ``--xla_gpu_nccl_terminate_on_error=false`` 플래그와 ``jax_enable_recoverability`` 설정 옵션을 추가하면 운명 공유(fate-sharing)를 비활성화할 수 있습니다:

.. literalinclude:: ../_static/fault_tolerance/dont_fail.py
    :language: python
    :emphasize-lines: 1-2,15
    :linenos:
    :lines: 15-

스크립트를 다시 네 개의 프로세스로 실행한 다음 네 번째 프로세스를 종료하세요. 이번에는 나머지 세 프로세스가 아무렇지 않게 계속 실행됩니다.

다음으로 프로세스 0에 장애를 일으켜 보세요. 네 프로세스가 모두 종료되면서 다음과 비슷한 오류 메시지가 나타납니다:

.. code-block::

   E0929 17:42:48.594192 1044529 coordination_service_agent.cc:332] Polled an error from coordination service (this can be an error from this or another task).
   F0929 17:42:48.594200 1044529 client.h:77] Terminating process because the JAX distributed service detected fatal errors. This most likely indicates that another task died; see the other task logs for more details. Disable Python buffering, i.e. `python -u`, to be sure to see all the previous output. absl::Status: UNAVAILABLE: Failed to send RPC to coordination service. Either the leader task was preempted/died/restarted unexpectedly or this task is experiencing network issues. Check earlier logs from 1) this task, 2) the leader (usually slice 0 task 0), and 3) cluster scheduler to debug further.
   Additional GRPC error information from remote target coordination_service while calling /tensorflow.CoordinationService/PollForError:
   :UNKNOWN:Error received from peer  {grpc_message:"Socket closed", grpc_status:14}

프로세스 0은 특별합니다. 프로세스 0에 장애가 발생하면 운명 공유를 비활성화했더라도 모든 프로세스가 실패합니다. 모든 프로세스가 서로 조율하는 데 사용하는 코디네이션 서비스(coordination service)라는 RPC 서비스를 프로세스 0이 실행하기 때문입니다. 코디네이션 서비스에 장애가 발생하면 다른 모든 프로세스도 실패할 수밖에 없습니다. 자세한 내용은 :ref:`jax-501-ft-part3`\ 을 참고하세요.

집합 연산에서 멈추는 문제
^^^^^^^^^^^^^^^^^^^^^^^^^

이제 ``example.py``\ 는 장애에서 살아남을 수 있지만, 프로세스끼리 전혀 통신하지 않습니다. 현실적인 멀티 컨트롤러 JAX 프로그램이라면 프로세스 간 통신이 있기 마련입니다(그렇지 않다면 멀티 컨트롤러 JAX를 쓸 이유가 있을까요?). 루프의 매 반복에서 프로세스들이 집합 연산(collective)인 ``jnp.sum``\ 을 수행하도록 ``example.py``\ 를 수정해 봅시다.

.. literalinclude:: ../_static/fault_tolerance/collectives.py
    :language: python
    :emphasize-lines: 27-32
    :linenos:
    :lines: 15-

위의 강조된 코드에서 프로세스들은 네 프로세스에 걸쳐 샤딩된 배열 ``x``\ 를 만든 다음 분산 ``jnp.sum``\ 을 수행합니다. 다시 프로그램을 실행하고 네 번째 프로세스에 장애를 일으켜 보세요. 처음 세 프로세스는 크래시되지는 않지만 *멈춰* 버립니다. 기본적으로 (``jnp.sum`` 같은) 분산 계산에 참여하던 프로세스에 장애가 발생하면, 그 계산에 참여한 나머지 프로세스는 *영원히* 멈춥니다.

.. _`jax-501-ft-canceling-collectives`:

집합 연산 취소하기
^^^^^^^^^^^^^^^^^^

장애가 발생한 참여자가 있는 집합 연산을 취소하면 멈추는 문제를 피할 수 있습니다. 아래에 강조된 것처럼 플래그와 환경 변수를 몇 개 더 지정하면 집합 연산 취소를 활성화할 수 있습니다.

.. literalinclude:: ../_static/fault_tolerance/cancel_collectives.py
    :language: python
    :emphasize-lines: 1-8,22,33-35
    :linenos:
    :lines: 15-

스크립트가 동작하려면 ``jax.experimental.multihost_utils._live_devices`` 호출도 넣어야 합니다. 보통은 이렇게 하면 안 됩니다. 대신 곧 소개할 ``live_devices`` API를 사용해야 합니다. 지금 단계에서 ``_live_devices``\ 는 올바른 API를 설명하기 전에 스크립트를 동작시키기 위한 임시방편입니다.

다시 스크립트를 실행하고 네 번째 프로세스에 장애를 일으켜 보세요. 처음 세 프로세스는 ``jnp.sum`` 호출에서 멈추지만, 약 10초 뒤에 호출이 취소되고 ``jnp.sum``\ 이 다음과 비슷한 예외를 발생시킵니다:

.. code-block::

    jaxlib._jax.XlaRuntimeError: FAILED_PRECONDITION: Task with incarnation id 3446767950926952685 is not connected


누가 살아 있는지 알아내기
^^^^^^^^^^^^^^^^^^^^^^^^^

어떤 프로세스가 죽고 나면, *살아 있는* 나머지 프로세스들은 누가 죽었고 누가 살아 있는지 알아야 합니다. 이때 JAX 내결함성의 핵심 API인 ``live_devices``\ 를 사용합니다. ``live_devices``\ 는 장치 목록을 인자로 받아 그중 살아 있는 장치의 부분집합을 내어 주는 컨텍스트 관리자입니다. 아래에서는 ``live_devices``\ 를 호출하도록 ``example.py``\ 를 수정합니다.

.. literalinclude:: ../_static/fault_tolerance/live_devices.py
    :language: python
    :emphasize-lines: 34-46
    :linenos:
    :lines: 15-

위의 강조된 코드에서는 모든 장치(``jax.devices()``)로 ``live_devices``\ 를 호출하여 살아 있는 장치의 집합 ``devices``\ 를 얻습니다. 그런 다음 배열 ``x``\ 를 이 장치들에 샤딩하고 ``jnp.sum``\ 을 수행합니다. ``jnp.sum``\ 을 실행하는 동안 프로세스에 장애가 발생하면 ``jnp.sum``\ 이 취소되고, 살아 있는 나머지 장치에서 예외가 발생합니다. 엄밀히 말하면 집합 연산이 반드시 실패한다는 보장은 없습니다. 이 점은 :ref:`jax-501-ft-atomicity`\ 에서 다시 다루겠습니다. 일단은 실패한다고 가정합시다.

.. note::

    ``jax.devices()``\ 는 일부 장치가 장애가 발생한 프로세스에 있더라도 항상 *모든* 장치의 집합을 반환합니다. 이 중 어떤 장치가 살아 있는지 알아내려면 ``jax.experimental.multihost_utils.live_devices``\ 를 사용하세요.

다시 스크립트를 실행하고 네 번째 프로세스에 장애를 일으켜 보세요. 살아 있는 나머지 세 프로세스가 ``jnp.sum``\ 이 발생시킨 예외를 잡고 while 루프의 다음 반복으로 넘어갑니다. 이 다음 반복에서는 장애가 발생한 네 번째 프로세스의 장치가 ``devices``\ 에 포함되지 않습니다. 네 번째 프로세스가 죽었는데도 살아 있는 세 프로세스는 계속 올바르게 실행됩니다.

이제 네 번째 프로세스를 다시 시작하세요. 네 번째 프로세스가 재시작되면 ``live_devices``\ 가 반환하는 살아 있는 장치의 집합에 그 장치가 다시 포함됩니다. 이후 네 프로세스는 모두 정상적으로 계속 실행됩니다.

``live_devices``\ 는 언뜻 보면 아주 단순해 보입니다. 장치 목록을 주면 살아 있는 장치를 돌려줍니다. 복잡해 봐야 얼마나 복잡하겠습니까? 아쉽게도 `분산 시스템의 많은 일들 <many things in distributed systems_>`__\ 이 그렇듯, 풀어야 할 미묘한 문제가 많습니다. 다음으로 ``live_devices``\ 의 **배리어(barrier)** 시맨틱과 **원자성(atomicity)** 속성을 설명합니다.

배리어 시맨틱
^^^^^^^^^^^^^

:doc:`멀티 컨트롤러 JAX <multiprocess>` 프로그램의 모든 프로세스는 보조를 맞춰 실행되어야 합니다. 즉, 같은 명령을 같은 순서로 실행해야 합니다. 그렇게 하지 않으면 *거의 틀림없이* 교착 상태(deadlock), 크래시, 이상 동작이 일어납니다.

``live_devices``\ 의 경우에는 현재 어떤 프로세스가 살아 있는지에 대해 모든 프로세스의 의견이 일치해야 합니다. 이는 보장하기 어렵습니다. 모든 프로세스가 서로 다를 수 있는 속도로 독립적으로 실행되고, 언제든지 장애가 발생할 수 있기 때문입니다. 위의 ``example.py`` 스크립트를 네 개의 프로세스로 실행하는 경우를 다시 생각해 봅시다. 프로세스 0과 1이 ``live_devices``\ 를 호출한 뒤 프로세스 3에 장애가 발생하고, 그다음 프로세스 2가 ``live_devices``\ 를 호출한다고 합시다. 프로세스 0과 1은 프로세스 3이 살아 있다고 생각하는데 프로세스 2는 죽었다고 생각할 수도 있습니다.

이런 상황을 피하기 위해 ``live_devices``\ 는 모든 프로세스에 똑같은 살아 있는 장치 집합을 반환하도록 보장합니다. 이를 위해 배리어를 사용합니다. ``live_devices(devices)`` 호출은 ``devices``\ 에 있는 장치를 가진 살아 있는 모든 프로세스가 ``live_devices``\ 를 호출할 때까지 블록됩니다. 살아 있는 모든 프로세스가 ``live_devices`` 배리어에 들어오면 ``live_devices``\ 는 모든 프로세스에 똑같은 살아 있는 장치 집합을 반환합니다.

.. important::

    ``live_devices``\ 는 배리어를 사용하여 살아 있는 모든 프로세스에 *항상* 똑같은 살아 있는 장치 집합을 반환합니다.

``live_devices``\ 는 배리어를 구현하므로 잘못 사용하면 교착 상태에 빠지기 쉽습니다. 프로그램에 ``with live_devices`` 블록을 하나만 두기를 권장합니다. ``live_devices``\ 를 여러 번 호출하면 동작을 파악하기 어렵고 교착 상태가 일어날 수 있습니다.

``live_devices`` 배리어의 구현 방법과 `선형화 가능성(linearizability) <linearizability_>`__\ 에 기반한 형식 시맨틱에 대한 자세한 내용은 :ref:`jax-501-ft-part3`\ 을 참고하세요.

.. _jax-501-ft-atomicity:

원자성
^^^^^^

계산에 참여하는 모든 프로세스가 연산의 성공 여부에 대해 의견이 일치할 때, 그 분산 계산을 **원자적(atomic)**\ 이라고 합니다. 위의 ``example.py`` 스크립트에서는 ``jnp.sum``\ 을 실행하는 동안 프로세스에 장애가 발생하면 ``jnp.sum``\ 이 중단되고 살아 있는 나머지 프로세스에서 예외가 발생했습니다. 그러면 ``jnp.sum``\ 은 원자적일까요?

아쉽게도 그렇지 않습니다.

(``jnp.sum`` 같은) 집합 연산을 실행하는 동안 프로세스에 장애가 발생하면, 나머지 프로세스는 연산을 취소하고 예외를 발생시킬 수도 있고 연산을 성공적으로 마칠 수도 있습니다. JAX의 집합 연산에는 본래 원자성 속성이 전혀 없습니다.

그런데 집합 연산이 원자적이지 않으면 멀티 컨트롤러 JAX 프로세스들이 갈라질(diverge) 수 있습니다. 예를 들어 머신러닝 모델의 학습 스텝 중에 프로세스에 장애가 발생하면, 어떤 프로세스는 장애를 감지하고 모델을 체크포인트로 되돌리는 반면 다른 프로세스는 스텝이 성공했다고 생각하고 계속 학습할 수도 있습니다.

비원자적 실행의 복잡함을 피할 수 있도록, ``live_devices``\ 는 집합 연산이 원자적이지 않은데도 자체적으로 원자성을 보장합니다. 구체적으로 말하면, ``with live_devices`` 블록의 본문은 모든 프로세스에서 성공적으로 완료되거나 모든 프로세스에서 예외를 발생시키거나 둘 중 하나임이 보장됩니다. 아래 코드 조각을 예로 들면, 모든 프로세스가 분기 A를 실행하거나 모든 프로세스가 분기 B를 실행합니다. 일부 프로세스는 A를, 나머지는 B를 실행하는 일은 있을 수 없습니다.

.. code-block:: python

    try:
      with live_devices(jax.devices()) as devices:
        ...
    except Exception as e:
      ... # 분기 A
    else:
      ... # 분기 B

.. warning::

    크래시된 프로세스 때문에 집합 연산이 실패한 경우 외의 이유로 코드 블록이 비결정적으로 예외를 발생시키면, ``with live_devices`` 블록은 원자성을 보장하지 않습니다. 예를 들어 한 프로세스가 메모리 부족으로 예외를 발생시키면 이 예외는 다른 프로세스로 전파되지 않습니다.

JAX는 :ref:`비동기 디스패치 <jax-201-async-dispatch>`\ 를 사용한다는 점을 떠올려 보세요. ``jnp.sum`` 같은 연산은 완료될 때까지 블록되지 않습니다. 대신 퓨처(future) 역할을 하는 ``jax.Array`` 객체를 반환합니다. 이런 비동기성은 ``live_devices``\ 와 예상치 못한 방식으로 맞물릴 수 있습니다. 예를 들어 ``jnp.sum``\ 을 수행하고 결과를 ``y``\ 에 할당한 다음 ``y``\ 를 출력하는 다음 코드를 살펴봅시다:

.. code-block:: python

    x = ...
    y = ...
    try:
      with live_devices(jax.devices()) as devices:
        y = jnp.sum(x)
    except Exception as e:
      ... # 분기 A
    else:
      ... # 분기 B
    print(y)

``with live_devices`` 블록이 모든 프로세스에서 성공적으로 실행되었다고 합시다. 즉, 모든 프로세스가 분기 B를 실행합니다. 이것이 보장하는 바는 모든 프로세스가 퓨처를 성공적으로 만들어 ``y``\ 에 할당했다는 것뿐입니다. ``jnp.sum``\ 의 실제 계산은 블록을 벗어난 뒤로 미뤄질 수 있습니다. 따라서 어떤 프로세스는 ``jnp.sum``\ 을 성공적으로 마치고 ``y``\ 의 값을 출력하는데, 다른 프로세스는 ``jnp.sum``\ 을 마치지 못하고 ``y``\ 를 출력하려 할 때 예외를 발생시킬 수도 있습니다.

이를 피하려면 ``jax.block_until_ready``\ 를 사용해 계산이 ``with live_devices`` 블록 안에서 수행되도록 하세요. 아래 코드 조각은 ``y``\ 에 할당할 때 ``jax.block_until_ready``\ 를 호출하므로, 모든 프로세스가 ``jnp.sum``\ 을 성공적으로 실행하거나 모든 프로세스가 예외를 발생시킨다는 것이 보장됩니다.

.. code-block:: python

    x = ...
    y = ...
    try:
      with live_devices(jax.devices()) as devices:
        y = jax.block_until_ready(jnp.sum(x))
    except Exception as e:
      ... # 분기 A
    else:
      ... # 분기 B
    print(y)

원자성의 구현 방법에 대한 자세한 내용은 :ref:`jax-501-ft-part3`\ 을 참고하세요.

2부: 예제
---------

``live_devices``\ 만 쓴다고 멀티 컨트롤러 JAX 프로그램이 내결함성을 갖추게 되는 것은 아닙니다. 이 API는 애플리케이션에 가장 알맞은 방식으로 내결함성을 직접 구현하기 위한 도구입니다.

내결함성을 구현하는 구체적인 방법은 애플리케이션의 성격에 따라 크게 달라집니다. 이 섹션에서는 ``live_devices``\ 를 사용하는 예제를 몇 가지 소개합니다. 이 예제들은 이해를 돕기 위한 것이지 반드시 따라야 하는 방법은 아닙니다. 내결함성을 구현하는 방법은 이 밖에도 많습니다.

예제 1: 내결함성을 갖춘 데이터 병렬 학습
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

이 예제에서는 파라미터가 하나뿐인 아주 간단한 선형 모델(:math:`y = \alpha x`)을 네 개의 프로세스에서 데이터 병렬로 학습합니다. 억지로 만든 예제이기는 합니다(파라미터가 하나뿐인 모델을 머신 네 대로 학습할 일은 없을 테니까요). 하지만 내결함성에 집중하기 위해 일부러 모델을 단순하게 유지했습니다.

데이터 병렬 방식에서는 내결함성을 비교적 쉽게 구현할 수 있습니다. 모든 프로세스가 모델 가중치의 전체 사본을 가지고 있으므로, 어떤 프로세스에 장애가 발생하면 무시하고 학습을 계속하면 됩니다. 이 예제는 임의의 개수의 프로세스 장애(프로세스 0 제외)를 견디지만, 한번 장애가 발생한 프로세스는 복구되지 않는다고 가정합니다. 다음 예제에서는 프로세스 복구를 처리하는 방법을 보여 줍니다.

먼저 운명 공유를 비활성화하고 집합 연산 취소를 활성화하는 플래그를 설정합니다. 필요한 임포트를 하고 플래그도 몇 개 정의합니다.

.. literalinclude:: ../_static/fault_tolerance/data_parallelism.py
    :language: python
    :lines: 15-33
    :lineno-start: 1

다음으로 장치 집합에 복제된 배열을 반환하는 ``replicated`` 함수를 정의합니다. ``replicated``\ 가 실제로 데이터를 옮기지는 않습니다. 이 함수는 인자 ``x``\ 의 값이 이미 모든 프로세스에서 같다고 가정합니다. 그리고 여러 프로세스에 걸친, 복제 샤딩을 가진 ``jax.Array``\ 로 그 데이터의 새로운 뷰를 반환합니다.

.. literalinclude:: ../_static/fault_tolerance/data_parallelism.py
    :language: python
    :lines: 35-49
    :lineno-start: 21

비슷하게, 장치 집합에 샤딩된 배열을 반환하는 ``sharded`` 함수도 정의합니다. ``sharded`` 역시 프로세스 간에 실제로 데이터를 옮기지 않습니다.

.. literalinclude:: ../_static/fault_tolerance/data_parallelism.py
    :language: python
    :lines: 52-64
    :lineno-start: 38

이제 학습 루프를 작성할 준비가 되었습니다. 먼저 ``jax.distributed.initialize``\ 를 호출해 멀티 컨트롤러 JAX를 초기화합니다.

.. literalinclude:: ../_static/fault_tolerance/data_parallelism.py
    :language: python
    :lines: 67-76
    :lineno-start: 53

그런 다음 간단한 선형 모델을 정의하고, 무작위 학습 데이터를 생성하고, 기본적인 하이퍼파라미터를 초기화합니다.

.. literalinclude:: ../_static/fault_tolerance/data_parallelism.py
    :language: python
    :lines: 78-97
    :lineno-start: 64

마지막으로 메인 학습 루프에 들어갑니다.

.. literalinclude:: ../_static/fault_tolerance/data_parallelism.py
    :language: python
    :lines: 99-125
    :lineno-start: 85

- 루프의 매 반복에서 ``live_devices``\ 를 호출하여 현재 어떤 장치가 살아 있는지 알아냅니다.
- 그런 다음 모델 가중치가 이 장치들에 복제되고 학습 데이터가 이 장치들에 샤딩되도록 합니다. 이때 장치 간에 실제로 데이터를 옮기지는 않으며, 알맞은 복제 및 샤딩 메타데이터를 가진 JAX 배열을 만들 뿐입니다.
- ``loss_and_grad``\ 를 호출해 현재 데이터 배치에 대한 가중치의 기울기를 계산한 다음 새 가중치를 계산합니다. 학습 스텝이 실패할 경우에 대비해, 새 가중치를 ``weights``\ 에 할당하지 않고 ``new_weights``\ 에 할당한다는 점에 주목하세요. 또한 ``jax.block_until_ready``\ 를 호출하여, ``live_devices`` 블록을 벗어날 때는 모든 프로세스가 새 가중치를 계산한 상태가 되도록 합니다.
- 학습 스텝을 실행하는 동안 장애가 발생한 프로세스가 없으면 ``else`` 분기로 갑니다. 스텝을 증가시키고 ``weights``\ 를 업데이트합니다. 장애가 발생했다면 예외가 발생하고 ``except`` 분기로 갑니다. 이 경우에는 ``step``\ 이나 ``weights``\ 를 업데이트하지 않고, 다음 반복에서 살아 있는 장치의 새로운 집합으로 스텝을 다시 시도합니다.

전체 예제는 다음과 같습니다:

.. literalinclude:: ../_static/fault_tolerance/data_parallelism.py
    :language: python
    :linenos:
    :lines: 15-

예제 2: 복구 기능이 있는 내결함성 데이터 병렬 학습
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

이제 장애가 발생한 프로세스가 복구될 수 있도록 위 예제를 수정합니다. 프로세스가 복구되면 현재 스텝과 모델 가중치를 받아야 합니다. 프로세스 0에는 절대 장애가 발생하지 않는다고 가정하므로(프로세스 0에 장애가 발생하면 모든 프로세스가 실패한다는 점을 떠올려 보세요), 프로세스 0이 복구 중인 프로세스에 현재 스텝과 가중치를 보내도록 합니다.

먼저 ``shard_map``\ 을 사용해 한 장치에서 다른 장치로 데이터를 보내는 ``send``\ 와 ``recv`` 함수를 정의합니다. 보내는 쪽은 ``send``\ 를, 받는 쪽은 ``recv``\ 를 호출합니다.

.. literalinclude:: ../_static/fault_tolerance/data_parallelism_with_recovery.py
    :language: python
    :lines: 69-90
    :lineno-start: 55

``allgather``\ 는 장치 집합에 걸쳐 float 값 하나의 AllGather를 수행합니다.

.. literalinclude:: ../_static/fault_tolerance/data_parallelism_with_recovery.py
    :language: python
    :lines: 93-100
    :lineno-start: 79

마지막으로 아래의 강조된 코드처럼 복구 중인 프로세스를 처리하도록 학습 루프를 수정합니다.

.. literalinclude:: ../_static/fault_tolerance/data_parallelism_with_recovery.py
    :language: python
    :lines: 135-178
    :lineno-start: 121
    :emphasize-lines: 7-22

복구는 두 단계로 이루어집니다. 첫째, 어떤 프로세스가 복구 중인지 감지해야 합니다. 둘째, 프로세스 0이 복구 중인 프로세스에 스텝과 가중치를 보내야 합니다.

1. 어떤 프로세스가 복구 중인지 감지하기 위해, 살아 있는 모든 프로세스의 스텝에 대해 AllGather를 수행합니다. 장애가 발생했던 프로세스가 복구되면 그 프로세스의 ``step``\ 은 ``0``\ 이고 프로세스 ``0``\ 의 ``step``\ 은 어떤 양수입니다. 따라서 어떤 프로세스의 스텝이 프로세스 0의 스텝과 다르면 그 프로세스는 복구 중입니다.
2. 그런 다음 위에서 정의한 ``send``\ 와 ``recv`` 함수를 호출하여 현재 스텝과 모델 가중치를 프로세스 0에서 복구 중인 프로세스로 전송합니다. 스텝 카운터를 받은 뒤에는 그 로컬 값을 Python 정수로 변환합니다.

전체 예제는 다음과 같습니다:

.. literalinclude:: ../_static/fault_tolerance/data_parallelism_with_recovery.py
    :language: python
    :linenos:
    :lines: 15-

.. _jax-501-ft-part3:


3부: 구현 세부 사항
-------------------

3부에서는 멀티 컨트롤러 JAX의 아키텍처와 ``live_devices``\ 의 시맨틱 및 구현을 자세히 다룹니다. 내결함성을 갖춘 멀티 컨트롤러 JAX 프로그램을 작성하는 데만 관심이 있다면 앞의 1부와 2부로 충분합니다.

코디네이션 서비스
^^^^^^^^^^^^^^^^^

멀티 컨트롤러 JAX 프로그램을 시작하면 첫 번째 프로세스(즉, 프로세스 0)가 **코디네이션 서비스(coordination service)**\ 라는 독립형 RPC 서버를 실행합니다. 또한 (프로세스 0을 포함한) 모든 프로세스가 코디네이션 서비스에 연결하는 RPC 클라이언트를 만듭니다. 구체적으로 :func:`jax.distributed.initialize`\ 의 ``coordinator_address`` 인자가 코디네이션 서비스의 주소입니다. 이 인자를 통해 프로세스 0은 어느 주소에서 서버를 실행할지 알고, 모든 프로세스는 어느 주소로 연결할지 압니다.

코디네이션 서비스는 멀티 컨트롤러 JAX의 **컨트롤 플레인(control plane)**\ 을 구현합니다. 예를 들어 모든 프로세스에 걸친 분산 배리어를 수행할 수 있고, 프로세스들이 적은 양의 메타데이터를 주고받는 데 쓸 수 있는 키-값 저장소를 구현합니다. 단, **데이터 플레인(data plane)**\ (예: 프로그램 데이터에 대한 모든 집합 연산)은 프로세스 사이에 직접 구현되며 코디네이션 서비스를 거치지 않습니다.

코디네이션 서비스의 가장 중요한 기능 중 하나는 상태 확인(health checking)입니다. 모든 프로세스는 주기적으로 코디네이션 서비스에 하트비트(heartbeat)를 보냅니다. 프로세스에 장애가 발생하면 하트비트를 보내지 않게 됩니다. 코디네이션 서비스는 한동안 어떤 프로세스에서 하트비트를 받지 못하면 그 프로세스에 장애가 발생했다고 가정합니다.

아래의 인터랙티브 시각화가 이를 보여 줍니다. 위쪽에는 코디네이션 서비스가, 아래쪽에는 멀티 컨트롤러 JAX 프로세스 세 개가 있습니다. 프로세스들이 주기적으로 코디네이션 서비스에 하트비트를 보내고, 코디네이션 서비스는 마지막으로 하트비트를 받은 시각을 기준으로 각 프로세스의 상태를 관리하는 것을 확인하세요. "Fail" 버튼을 클릭해 프로세스 2에 장애를 일으켜 보세요. 프로세스가 하트비트를 보내지 않게 되고, 결국 코디네이션 서비스가 그 프로세스를 죽은 것으로 간주하는 과정을 관찰할 수 있습니다.

.. raw:: html

    <div class="cluster" id="cluster_1"></div>
    <script>
      init_cluster("cluster_1", {
        share_fate: false,
        live_devices: false,
        barrier: false,
      });
    </script>

기본적으로 코디네이션 서비스는 프로세스의 장애를 감지하면 다른 모든 프로세스에 스스로 종료하라고 요청하는 메시지를 보냅니다. 다시 말해 멀티 컨트롤러 JAX 프로그램의 모든 프로세스는 `운명을 공유합니다(share fate) <share fate_>`__. 아래 시각화에서 다시 "Fail" 버튼을 클릭해 프로세스 2에 장애를 일으키고, 코디네이션 서비스가 다른 프로세스에 종료하라고 알리는 과정을 관찰하세요.

.. raw:: html

    <div class="cluster" id="cluster_2"></div>
    <script>
      init_cluster("cluster_2", {
        share_fate: true,
        live_devices: false,
        barrier: false,
      });
    </script>

이렇게 운명을 공유한다는 것은 멀티 컨트롤러 JAX 프로그램에 내결함성이 전혀 없다는 뜻입니다. 오히려 결함을 *견디지 못합니다*. 내결함성을 갖추려면 두 가지가 필요합니다:

- 첫째, 운명 공유를 제거하여 동료 프로세스가 죽더라도 프로세스가 계속 실행될 수 있게 해야 합니다. 이는 :ref:`jax-501-ft-part1`\ 에서 설명한 대로 ``jax_enable_recoverability`` 옵션으로 활성화할 수 있습니다. 여기서는 이 옵션이 설정되어 있다고 가정합니다.
- 둘째, 어떤 프로세스가 살아 있고 어떤 프로세스에 장애가 발생했는지 프로세스가 알아낼 수 있는 API를 제공해야 합니다. 이것이 :ref:`jax-501-ft-part1`\ 에서 소개한 ``live_devices`` API입니다.

``live_devices`` API를 구현하는 데는 놀라울 만큼 깊고 미묘한 기술적 문제가 있습니다. 이제 이 API의 설계와 구현을 단계별로 살펴보겠습니다. 더 단순한 ``live_processes`` API에서 시작해, ``live_devices`` API에 이를 때까지 조금씩 개선해 나가겠습니다.

살아 있는 프로세스
^^^^^^^^^^^^^^^^^^

새로운 가상의 JAX API인 ``jax.live_processes``\ 를 설계해 봅시다. 이름에서 알 수 있듯이 ``jax.live_processes()``\ 는 현재 살아 있는 모든 프로세스의 집합을 반환해야 합니다. 다음은 단순하지만 (곧 보게 되듯이) 잘못된 구현입니다. 프로세스가 ``jax.live_processes()``\ 를 호출하면 코디네이션 서비스에 RPC 요청을 보냅니다. 코디네이션 서비스는 이미 하트비트를 사용해 어떤 프로세스가 죽었고 어떤 프로세스가 살아 있는지 관리하고 있으므로, ``jax.live_processes`` 요청을 받으면 살아 있다고 생각하는 프로세스의 집합으로 응답합니다.

아래 그림이 이를 보여 줍니다. 각 프로세스 아래에는 "Call live_processes" 버튼이 있습니다. 이 버튼을 클릭하면 그 프로세스가 ``jax.live_processes``\ 를 호출합니다. 코디네이션 서비스가 ``live_processes`` 요청에 살아 있는 프로세스의 집합으로 응답하는 것을 확인하세요. "Fail" 버튼을 클릭해 프로세스 2에 장애를 일으키고, 이후의 ``jax.live_processes`` 호출에 어떤 영향을 주는지 살펴보세요.

.. raw:: html

    <div class="cluster" id="cluster_3"></div>
    <script>
      init_cluster("cluster_3", {
        share_fate: false,
        live_devices: true,
        barrier: false,
      });
    </script>

이 단순한 구현은 간단하지만 잘못되었습니다. 멀티 컨트롤러 JAX 작업의 모든 프로세스는 같은 명령을 같은 순서로 실행해야 합니다. 프로세스들이 JAX 프로그램에서 서로 다른 코드 경로를 실행하여 갈라지기(diverge) 시작하면 작업이 이상하게 동작합니다. 크래시되거나 멈추거나 쓰레기 값을 만들어 낼 가능성이 높고, 무슨 일이 일어나는지 파악하기가 매우 어려워질 것이 확실합니다.

``jax.live_processes``\ 의 단순한 구현은 아주 쉽게 프로세스들을 갈라지게 할 수 있습니다. 예를 들어 프로세스가 세 개인 멀티 컨트롤러 JAX 작업을 생각해 봅시다. 프로세스 2에 장애가 발생하는 것과 거의 동시에 프로세스 0과 1이 모두 ``jax.live_processes``\ 를 호출하면, 코디네이션 서비스가 프로세스 0에는 모든 프로세스가 살아 있다고 알리고 프로세스 1에는 프로세스 0과 1만 살아 있다고 알릴 수도 있습니다. 아래 시각화에서 이 시나리오를 만들어 보세요:

.. raw:: html

    <div class="cluster" id="cluster_4"></div>
    <script>
      init_cluster("cluster_4", {
        share_fate: false,
        live_devices: true,
        barrier: false,
      });
    </script>

어떤 프로세스가 살아 있는지에 대해 프로세스들의 의견이 다르면 거의 틀림없이 갈라집니다. ``jax.live_processes``\ 에 배리어 시맨틱을 더하면 이런 일을 피할 수 있습니다.

배리어 시맨틱
^^^^^^^^^^^^^

코디네이션 서비스가 ``jax.live_processes()`` 요청을 받았을 때 바로 응답하지 않도록 ``jax.live_processes``\ 의 구현을 바꿔 봅시다. 대신 코디네이션 서비스는 살아 있는 *모든* 프로세스가 ``jax.live_processes()``\ 를 호출한 다음에야 응답합니다. 살아 있는 모든 프로세스가 ``jax.live_processes()`` 배리어에 들어오면 코디네이션 서비스는 살아 있는 프로세스의 집합을 반환합니다. 코디네이션 서비스가 모든 프로세스에 *똑같은* 집합을 반환하므로 프로세스들이 갈라지지 않습니다.

아래 그림이 이를 보여 줍니다. 이제 코디네이션 서비스는 어떤 프로세스가 ``live_processes`` 배리어에 있는지도 관리합니다. 모든 프로세스에서 ``live_processes``\ 를 호출해 보세요. 모든 프로세스가 배리어에 들어올 때까지 코디네이션 서비스가 응답하지 않는 것을 확인하세요. 그런 다음 프로세스 2에 장애를 일으키고 프로세스 0과 프로세스 1에서 ``live_processes``\ 를 호출하세요.

.. raw:: html

    <div class="cluster" id="cluster_5"></div>
    <script>
      init_cluster("cluster_5", {
        share_fate: false,
        live_devices: true,
        barrier: true,
      });
    </script>

형식 시맨틱
^^^^^^^^^^^

분산 시스템은 복잡하기로 악명이 높습니다. 머신에는 언제든지 장애가 발생할 수 있고, 네트워크 메시지는 유실되거나 지연되거나 순서가 뒤바뀔 수 있습니다. 이 섹션에서는 이런 복잡함을 다스리는 데 도움이 되도록 ``jax.live_processes`` API의 형식 시맨틱(formal semantics)을 소개합니다. ``jax.live_processes``\ 의 시맨틱을 엄밀하게 생각하면 병적인 실행에서도 API가 어떻게 동작하는지 이해하는 데 도움이 됩니다.

``jax.live_processes``\ 의 형식 시맨틱은 `선형화 가능성(linearizability) <linearizability_>`__\ 에 바탕을 둡니다. 선형화 가능성은 많은 분산 API의 시맨틱을 정의하는 데 널리 쓰이는 형식 체계입니다. 구체적으로 분산 시스템을 여러 프로세스로 모델링합니다. 각 프로세스는 여러 이벤트를 순차적으로 수행합니다. 이벤트에는 네 가지 종류가 있습니다:

1. 프로세스는 **시작(start)**\ 할 수 있습니다(👶). 프로세스가 시작되면 코디네이션 서비스에 연결하므로, 코디네이션 서비스는 프로세스가 시작되었음을 안다고 가정합니다.
2. 프로세스에 **장애(fail)**\ 가 발생할 수 있습니다(💀). 시작과 달리, 코디네이션 서비스는 프로세스에 장애가 발생했다는 사실을 바로 알지 못할 수도 있습니다.
3. 프로세스는 코디네이션 서비스에 ``jax.live_processes`` 요청을 **보낼(send)** 수 있습니다.
4. 프로세스는 코디네이션 서비스에서 ``jax.live_processes`` 요청에 대한 응답을 **받을(receive)** 수 있습니다.

아래는 세 프로세스 0, 1, 2의 실행을 나타낸 그림입니다. 시간은 왼쪽에서 오른쪽으로 흐릅니다. 먼저 세 프로세스가 모두 시작합니다. 아기 이모지가 이를 나타냅니다. 그런 다음 세 프로세스가 모두 코디네이션 서비스에 ``jax.live_processes`` 요청을 보냅니다. 색칠된 두꺼운 영역의 시작점이 이를 나타냅니다. 나중에 세 프로세스는 모두 코디네이션 서비스에서 살아 있는 프로세스의 집합 ``0,1,2``\ 를 응답으로 받습니다.

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 160">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>
        <text x="0" y="100" class="proc">2</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>
        <line x1="10" y1="100" x2="300" y2="100" class="proc-axis"></line>

        <!-- Process 1 -->
        <text x="25" y="0" class="event">👶</text>
        <line x1="50" y1="0" x2="250" y2="0" class="rpc p0-color"></line>
        <text x="250" y="-15" class="reply">0,1,2</text>

        <!-- Process 2 -->
        <text x="25" y="50" class="event">👶</text>
        <line x1="50" y1="50" x2="250" y2="50" class="rpc p1-color"></line>
        <text x="250" y="35" class="reply">0,1,2</text>

        <!-- Process 2 -->
        <text x="25" y="100" class="event">👶</text>
        <line x1="50" y1="100" x2="250" y2="100" class="rpc p2-color"></line>
        <text x="250" y="85" class="reply">0,1,2</text>
      </svg>
    </div>

이 단순한 실행에서는 ``jax.live_processes``\ 가 올바르게 동작한다는 것이 분명합니다. 이 직관을 다음과 같은 형식 시맨틱으로 표현할 수 있습니다.

.. attention::

   ``jax.live_processes``\ 가 살아 있는 프로세스의 집합 ``P``\ 를 반환할 때마다, ``P``\ 의 모든 프로세스가 ``live_processes`` 배리어에 있고 나머지 모든 프로세스는 죽어 있는 어떤 순간이 존재하면 그 실행은 유효합니다. ``live_processes`` 구현이 유효한 실행만 허용하면 그 구현은 올바릅니다.

나중에 미묘한 특수 사례를 다루기 위해 이 형식 시맨틱을 수정하겠지만, 지금은 이 단순화된 시맨틱을 가정합시다.

위 예제에서 ``live_processes``\ 는 ``0,1,2``\ 를 반환합니다. 아래 시각화는 프로세스 0, 1, 2가 모두 배리어에 있고 나머지 모든 프로세스(여기서는 없습니다)가 죽어 있는 순간이 실제로 존재함을 보여 줍니다. 그 순간을 빨간 세로 막대로 표시했습니다.

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 160">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>
        <text x="0" y="100" class="proc">2</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>
        <line x1="10" y1="100" x2="300" y2="100" class="proc-axis"></line>

        <!-- Process 1 -->
        <text x="25" y="0" class="event">👶</text>
        <line x1="50" y1="0" x2="250" y2="0" class="rpc p0-color"></line>
        <text x="250" y="-15" class="reply">0,1,2</text>

        <!-- Process 2 -->
        <text x="25" y="50" class="event">👶</text>
        <line x1="50" y1="50" x2="250" y2="50" class="rpc p1-color"></line>
        <text x="250" y="35" class="reply">0,1,2</text>

        <!-- Process 2 -->
        <text x="25" y="100" class="event">👶</text>
        <line x1="50" y1="100" x2="250" y2="100" class="rpc p2-color"></line>
        <text x="250" y="85" class="reply">0,1,2</text>

        <!-- Snapshot -->
        <line x1="150" y1="-20" x2="150" y2="120" class="snapshot"></line>
      </svg>
    </div>

위 시각화에서 고른 특정 순간에 특별한 의미는 없습니다. 중요한 것은 ``P``\ 의 모든 프로세스가 배리어에 있고 나머지 모든 프로세스가 죽어 있는 순간이 *하나라도 존재한다*\ 는 점뿐입니다. 아래에서 볼 수 있듯이 이 속성을 만족하는 순간은 많습니다.

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 160">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>
        <text x="0" y="100" class="proc">2</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>
        <line x1="10" y1="100" x2="300" y2="100" class="proc-axis"></line>

        <!-- Process 1 -->
        <text x="25" y="0" class="event">👶</text>
        <line x1="50" y1="0" x2="250" y2="0" class="rpc p0-color"></line>
        <text x="250" y="-15" class="reply">0,1,2</text>

        <!-- Process 2 -->
        <text x="25" y="50" class="event">👶</text>
        <line x1="50" y1="50" x2="250" y2="50" class="rpc p1-color"></line>
        <text x="250" y="35" class="reply">0,1,2</text>

        <!-- Process 2 -->
        <text x="25" y="100" class="event">👶</text>
        <line x1="50" y1="100" x2="250" y2="100" class="rpc p2-color"></line>
        <text x="250" y="85" class="reply">0,1,2</text>

        <!-- Snapshot -->
        <line x1="150" y1="-20" x2="150" y2="120" class="snapshot">
          <animate attributeName="x1" values="50;250;50" dur="4s" repeatCount="indefinite"/>
          <animate attributeName="x2" values="50;250;50" dur="4s" repeatCount="indefinite"/>
        </line>
      </svg>
    </div>

다음 예제에서 프로세스 0과 1은 시작한 뒤 ``jax.live_processes``\ 를 호출하고 ``0,1``\ 을 응답으로 받습니다. 프로세스 2는 실행 내내 죽어 있습니다.

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 160">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>
        <text x="0" y="100" class="proc">2</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>
        <line x1="10" y1="100" x2="300" y2="100" class="proc-axis"></line>

        <!-- Process 1 -->
        <text x="25" y="0" class="event">👶</text>
        <line x1="50" y1="0" x2="250" y2="0" class="rpc p0-color"></line>
        <text x="250" y="-15" class="reply">0,1</text>

        <!-- Process 2 -->
        <text x="25" y="50" class="event">👶</text>
        <line x1="50" y1="50" x2="250" y2="50" class="rpc p1-color"></line>
        <text x="250" y="35" class="reply">0,1</text>

        <!-- Process 2 -->
        <text x="25" y="100" class="event">💀</text>
      </svg>
    </div>

프로세스 0과 1이 배리어에 있고 프로세스 2가 죽어 있는 순간이 존재하므로, 이 실행은 위의 형식 시맨틱에 따르면 유효합니다.

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 160">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>
        <text x="0" y="100" class="proc">2</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>
        <line x1="10" y1="100" x2="300" y2="100" class="proc-axis"></line>

        <!-- Process 1 -->
        <text x="25" y="0" class="event">👶</text>
        <line x1="50" y1="0" x2="250" y2="0" class="rpc p0-color"></line>
        <text x="250" y="-15" class="reply">0,1</text>

        <!-- Process 2 -->
        <text x="25" y="50" class="event">👶</text>
        <line x1="50" y1="50" x2="250" y2="50" class="rpc p1-color"></line>
        <text x="250" y="35" class="reply">0,1</text>

        <!-- Process 2 -->
        <text x="25" y="100" class="event">💀</text>

        <!-- Snapshot -->
        <line x1="150" y1="-20" x2="150" y2="120" class="snapshot"></line>
      </svg>
    </div>

다음 실행에서 프로세스 0은 ``jax.live_processes``\ 를 호출하고 ``0``\ 을 응답으로 받습니다. 프로세스 1은 ``jax.live_processes``\ 를 호출하지만 응답을 받기 전에 죽습니다.

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 110">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>

        <!-- Process 0 -->
        <text x="25" y="0" class="event">👶</text>
        <line x1="50" y1="0" x2="250" y2="0" class="rpc p0-color"></line>
        <text x="250" y="-15" class="reply">0</text>

        <!-- Process 1 -->
        <text x="25" y="50" class="event">👶</text>
        <line x1="50" y1="50" x2="150" y2="50" class="rpc p1-color"></line>
        <text x="150" y="50" class="event">💀</text>
      </svg>
    </div>

이 실행은 유효할까요? 그렇습니다. 아래와 같이 프로세스 0이 배리어에 있고 프로세스 1이 죽어 있는 순간이 존재합니다. 프로세스 1이 ``jax.live_processes``\ 를 호출했더라도 코디네이션 서비스의 응답에 프로세스 1이 포함된다는 보장은 없습니다.

예를 들어 프로세스 1의 ``jax.live_processes`` 요청이 네트워크에서 유실되어 코디네이션 서비스가 받지 못했을 수도 있습니다. 그러면 코디네이션 서비스의 관점에서 프로세스 1은 완전히 죽은 것이며 ``live_processes`` 배리어에 들어온 적도 없습니다.

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 110">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>

        <!-- Process 0 -->
        <text x="25" y="0" class="event">👶</text>
        <line x1="50" y1="0" x2="250" y2="0" class="rpc p0-color"></line>
        <text x="250" y="-15" class="reply">0</text>

        <!-- Process 1 -->
        <text x="25" y="50" class="event">👶</text>
        <line x1="50" y1="50" x2="150" y2="50" class="rpc p1-color"></line>
        <text x="150" y="50" class="event">💀</text>

        <!-- Snapshot -->
        <line x1="200" y1="-20" x2="200" y2="70" class="snapshot"></line>
      </svg>
    </div>

똑같은 실행에서 프로세스 0이 코디네이션 서비스로부터 ``0,1``\ 을 응답으로 받는다면 어떨까요?

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 110">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>

        <!-- Process 0 -->
        <text x="25" y="0" class="event">👶</text>
        <line x1="50" y1="0" x2="250" y2="0" class="rpc p0-color"></line>
        <text x="250" y="-15" class="reply">0,1</text>

        <!-- Process 1 -->
        <text x="25" y="50" class="event">👶</text>
        <line x1="50" y1="50" x2="150" y2="50" class="rpc p1-color"></line>
        <text x="150" y="50" class="event">💀</text>
      </svg>
    </div>

아래에서 확인할 수 있듯이 이것도 유효한 실행입니다. 직관적으로 설명하면, 코디네이션 서비스가 프로세스 0과 1 모두에서 ``jax.live_processes`` 요청을 받고 둘 다에 ``0,1``\ 이라는 응답을 보냈을 수 있습니다. 이 응답이 네트워크를 지나는 동안 프로세스 1에 장애가 발생한 것입니다. 따라서 프로세스 0이 응답을 받을 때 프로세스 1이 죽어 있더라도 이 실행은 여전히 유효합니다.

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 110">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>

        <!-- Process 0 -->
        <text x="25" y="0" class="event">👶</text>
        <line x1="50" y1="0" x2="250" y2="0" class="rpc p0-color"></line>
        <text x="250" y="-15" class="reply">0,1</text>

        <!-- Process 1 -->
        <text x="25" y="50" class="event">👶</text>
        <line x1="50" y1="50" x2="150" y2="50" class="rpc p1-color"></line>
        <text x="150" y="50" class="event">💀</text>

        <!-- Snapshot -->
        <line x1="100" y1="-20" x2="100" y2="70" class="snapshot"></line>
      </svg>
    </div>

이 점은 다시 한번 강조할 만합니다. ``jax.live_processes``\ 가 프로세스의 집합 ``P``\ 를 반환한다고 해서 ``P``\ 의 모든 프로세스가 *현재* 살아 있고 나머지 모든 프로세스가 *현재* 죽어 있다는 뜻은 아닙니다. 이것이 참이었던 *시점이 존재했다*\ 는 뜻일 뿐입니다.

다음 실행에서 프로세스 1은 ``jax.live_processes``\ 를 호출한 뒤 장애가 발생합니다. 나중에 프로세스 0이 시작하여 ``jax.live_processes``\ 를 호출하고 ``0,1``\ 을 응답으로 받습니다.

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 110">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>

        <!-- Process 0 -->
        <text x="175" y="0" class="event">👶</text>
        <line x1="200" y1="0" x2="250" y2="0" class="rpc p0-color"></line>
        <text x="250" y="-15" class="reply">0,1</text>

        <!-- Process 1 -->
        <text x="25" y="50" class="event">👶</text>
        <line x1="50" y1="50" x2="100" y2="50" class="rpc p1-color"></line>
        <text x="100" y="50" class="event">💀</text>
      </svg>
    </div>

지금까지 설명한 형식 시맨틱에 따르면 이것은 유효한 실행이 *아닙니다*. 프로세스 0과 1이 모두 살아 있는 시점이 전혀 없기 때문입니다. 하지만 이것은 유효한 실행으로 *인정되어야* 합니다.

그 이유는 분산 시스템에서 장애를 100% 정확하게 감지하기란 불가능하다는, 피할 수 없는 사실과 관련이 있습니다. 코디네이션 서비스는 한동안 어떤 프로세스에서 하트비트를 받지 못하면 그 프로세스를 죽은 것으로 간주합니다. 하지만 프로세스가 언제 죽었는지, 실제로 죽기는 했는지를 100% 확실하게 알아낼 수는 없습니다. 오래전에 죽었을 수도 있고, 아주 최근에 죽었을 수도 있고, 살아 있지만 네트워크 분할의 반대편에 있을 수도 있습니다.

구체적인 예로 위의 실행을 다시 살펴봅시다. 코디네이션 서비스가 프로세스 1의 ``live_processes`` 요청을 성공적으로 받았다고 합시다. 그 뒤 프로세스 1에 장애가 발생했지만 코디네이션 서비스는 장애를 바로 감지하지 못했습니다. 그사이에 코디네이션 서비스가 프로세스 0의 ``live_processes`` 요청을 받았습니다. 이 시점에 코디네이션 서비스는 두 프로세스가 모두 살아 있다고 생각했고 두 프로세스가 모두 배리어에 있는 것을 확인했으므로, 자연스럽게 두 프로세스에 ``0,1``\ 을 반환했습니다(프로세스 1은 죽어 있었으므로 프로세스 0만 응답을 받았습니다).

코디네이션 서비스는 프로세스 1이 죽었는데도 살아 있다고 생각했습니다. 반대로 때로는 살아 있는 프로세스를 죽었다고 생각할 수도 있습니다. 이상적이지는 않지만, 이런 실행은 피할 수 없으므로 받아들여야 합니다.

그래서 형식 시맨틱을 수정하여, 같은 프로세스의 다른 이벤트를 넘어가지 않는 한 장애를 시간상 앞이나 뒤로 옮길 수 있도록 합니다. 직관적으로 말하면, 장애를 실제로 발생한 시점에서 코디네이션 서비스가 발생했다고 생각한 시점으로 옮길 수 있습니다. 위의 예를 이어 가면, 프로세스 1의 장애를 뒤로 미뤄서 프로세스 0과 1이 모두 배리어에 있는 순간을 만들 수 있고, 이로써 이 실행이 유효함이 확인됩니다.

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 110">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>

        <!-- Process 0 -->
        <text x="175" y="0" class="event">👶</text>
        <line x1="200" y1="0" x2="250" y2="0" class="rpc p0-color"></line>
        <text x="250" y="-15" class="reply">0,1</text>

        <!-- Process 1 -->
        <text x="25" y="50" class="event">👶</text>
        <line x1="50" y1="50" x2="100" y2="50" class="rpc p1-color">
          <animate attributeName="x2" values="100;275;100" dur="4s" repeatCount="indefinite"/>
        </line>
        <text x="100" y="50" class="event">
          <animate attributeName="x" values="100;275;100" dur="4s" repeatCount="indefinite"/>
          💀
        </text>

        <!-- Snapshot -->
        <line x1="225" y1="-20" x2="225" y2="70" class="snapshot">
          <animate attributeName="opacity" values="0;0;0;1;0;0;0" dur="4s" repeatCount="indefinite"/>
        </line>
      </svg>
    </div>

아래의 비슷한 실행을 살펴봅시다.

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 110">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>

        <!-- Process 0 -->
        <text x="25" y="0" class="event">👶</text>
        <line x1="100" y1="0" x2="200" y2="0" class="rpc p0-color"></line>
        <text x="200" y="-15" class="reply">0</text>

        <!-- Process 1 -->
        <text x="25" y="50" class="event">👶</text>
        <line x1="50" y1="50" x2="250" y2="50" class="rpc p1-color"></line>
        <text x="250" y="50" class="event">💀</text>
      </svg>
    </div>

이대로는 프로세스 0이 살아 있고 프로세스 1이 죽어 있는 순간이 없습니다. 하지만 프로세스 1의 장애를 왼쪽으로 옮기면 그런 순간이 생깁니다. 이런 실행은 어떻게 일어날 수 있을까요? 프로세스 1이 네트워크 분할로 코디네이션 서비스와 단절되었다고 해 봅시다. 코디네이션 서비스는 하트비트를 포함해 프로세스 1의 어떤 메시지도 받지 못합니다. 그래서 프로세스 1이 죽지 않았는데도 죽었다고 결론 내립니다. 그런 다음 코디네이션 서비스는 프로세스 0의 ``live_processes`` 요청을 받고 ``0``\ 으로 응답합니다.

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 110">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>

        <!-- Process 0 -->
        <text x="25" y="0" class="event">👶</text>
        <line x1="100" y1="0" x2="200" y2="0" class="rpc p0-color"></line>
        <text x="200" y="-15" class="reply">0</text>

        <!-- Process 1 -->
        <text x="25" y="50" class="event">👶</text>
        <line x1="50" y1="50" x2="250" y2="50" class="rpc p1-color">
          <animate attributeName="x2" values="250;100;250" dur="4s" repeatCount="indefinite"/>
        </line>
        <text x="250" y="50" class="event">
          <animate attributeName="x" values="250;100;250" dur="4s" repeatCount="indefinite"/>
          💀
        </text>

        <!-- Snapshot -->
        <line x1="150" y1="-20" x2="150" y2="70" class="snapshot">
          <animate attributeName="opacity" values="0;0;0;1;0;0;0" dur="4s" repeatCount="indefinite"/>
        </line>
      </svg>
    </div>

하지만 프로세스의 장애를 그 프로세스의 다른 이벤트 너머로 옮길 수는 없습니다. 예를 들어 다음 실행은 *유효하지 않습니다*. 프로세스 1의 장애를 어디로 옮기더라도 두 프로세스가 모두 배리어에 있는 순간이 없기 때문입니다.

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 110">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>

        <!-- Process 0 -->
        <text x="175" y="0" class="event">👶</text>
        <line x1="200" y1="0" x2="250" y2="0" class="rpc p0-color"></line>
        <text x="250" y="-15" class="reply">0,1</text>

        <!-- Process 1 -->
        <text x="25" y="50" class="event">👶</text>
        <text x="175" y="50" class="event">👶</text>
        <line x1="50" y1="50" x2="100" y2="50" class="rpc p1-color">
          <animate attributeName="x2" values="100;150;100" dur="2s" repeatCount="indefinite"/>
        </line>
        <text x="100" y="50" class="event">
          <animate attributeName="x" values="100;150;100" dur="2s" repeatCount="indefinite"/>
          💀
        </text>
      </svg>
    </div>

이 형식 시맨틱을 사용하면 복잡한 실행도 이해할 수 있습니다. 예를 들어 다음 실행을 살펴봅시다.

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 160">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>
        <text x="0" y="100" class="proc">2</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>
        <line x1="10" y1="100" x2="300" y2="100" class="proc-axis"></line>

        <!-- Process 0 -->
        <text x="25" y="0" class="event">👶</text>
        <line x1="40" y1="0" x2="150" y2="0" class="rpc p0-color"></line>
        <text x="150" y="-15" class="reply">0</text>
        <line x1="175" y1="0" x2="275" y2="0" class="rpc p0-color"></line>
        <text x="275" y="-15" class="reply">0,2</text>

        <!-- Process 1 -->
        <text x="50" y="50" class="event">👶</text>
        <line x1="65" y1="50" x2="125" y2="50" class="rpc p1-color"></line>
        <text x="125" y="50" class="event">💀</text>
        <text x="150" y="50" class="event">👶</text>
        <line x1="165" y1="50" x2="290" y2="50" class="rpc p1-color"></line>
        <text x="290" y="50" class="event">💀</text>

        <!-- Process 2 -->
        <text x="100" y="100" class="event">👶</text>
        <line x1="115" y1="100" x2="150" y2="100" class="rpc p2-color"></line>
        <text x="150" y="100" class="event">💀</text>
      </svg>
    </div>


몇몇 프로세스 장애를 옮기면 이 실행이 유효함을 알 수 있습니다.

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 160">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>
        <text x="0" y="100" class="proc">2</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>
        <line x1="10" y1="100" x2="300" y2="100" class="proc-axis"></line>

        <!-- Process 0 -->
        <text x="25" y="0" class="event">👶</text>
        <line x1="40" y1="0" x2="150" y2="0" class="rpc p0-color"></line>
        <text x="150" y="-15" class="reply">0</text>
        <line x1="175" y1="0" x2="275" y2="0" class="rpc p0-color"></line>
        <text x="275" y="-15" class="reply">0,2</text>

        <!-- Process 1 -->
        <text x="50" y="50" class="event">👶</text>
        <line x1="65" y1="50" x2="75" y2="50" class="rpc p1-color"></line>
        <text x="75" y="50" class="event">💀</text>
        <text x="150" y="50" class="event">👶</text>
        <line x1="165" y1="50" x2="200" y2="50" class="rpc p1-color"></line>
        <text x="200" y="50" class="event">💀</text>

        <!-- Process 2 -->
        <text x="100" y="100" class="event">👶</text>
        <line x1="115" y1="100" x2="275" y2="100" class="rpc p2-color"></line>
        <text x="275" y="100" class="event">💀</text>

        <!-- Snapshot -->
        <line x1="87" y1="-20" x2="87" y2="120" class="snapshot"></line>
        <line x1="225" y1="-20" x2="225" y2="120" class="snapshot"></line>
      </svg>
    </div>

반면 다음 실행은 유효하지 않습니다.

.. raw:: html

    <div class="svgbox">
      <svg viewBox="-10 -30 325 160">
        <!-- Process names -->
        <text x="0" y="0" class="proc">0</text>
        <text x="0" y="50" class="proc">1</text>
        <text x="0" y="100" class="proc">2</text>

        <!-- Process axes -->
        <line x1="10" y1="0" x2="300" y2="0" class="proc-axis"></line>
        <line x1="10" y1="50" x2="300" y2="50" class="proc-axis"></line>
        <line x1="10" y1="100" x2="300" y2="100" class="proc-axis"></line>

        <!-- Process 0 -->
        <text x="165" y="0" class="event">👶</text>
        <line x1="180" y1="0" x2="275" y2="0" class="rpc p0-color"></line>
        <text x="275" y="-15" class="reply">0,2</text>

        <!-- Process 1 -->
        <text x="25" y="50" class="event">👶</text>
        <line x1="40" y1="50" x2="125" y2="50" class="rpc p1-color"></line>
        <text x="125" y="35" class="reply">1</text>
        <text x="140" y="50" class="event">💀</text>

        <!-- Process 2 -->
        <text x="25" y="100" class="event">👶</text>
        <line x1="40" y1="100" x2="275" y2="100" class="rpc p2-color"></line>
        <text x="275" y="100" class="event">💀</text>
      </svg>
    </div>


원자성
^^^^^^

이제 ``jax.live_processes``\ 를 갖추었으니, 내결함성을 갖춘 멀티 컨트롤러 JAX 코드를 작성해 봅시다.

.. code-block:: python

   step = 0
   while True:
       # 살아 있는 모든 프로세스의 장치를 구합니다.
       procs = jax.live_processes()
       devices = [d for d in jax.devices() if d.process_index in procs]

       # 배열 x를 이 장치들에 샤딩합니다.
       mesh = jax.make_mesh((len(devices),), ("i",), devices=devices)
       spec = jax.sharding.PartitionSpec("i")
       sharding = jax.sharding.NamedSharding(mesh, spec)
       x = jax.make_array_from_process_local_data(sharding, np.ones(1))

       # jnp.sum을 시도합니다.
       try:
           print(jnp.sum(x))
       except:
           # jnp.sum이 실패했습니다.
           pass
       else:
           # jnp.sum이 성공했습니다.
           step += 1

이 코드는 다음을 반복합니다.

- ``jax.live_processes``\ 를 호출해 어떤 프로세스가 살아 있는지 알아내고,
- 정상 프로세스에 있는 장치의 집합을 계산하고,
- 이 정상 장치들에 배열을 샤딩하고,
- 배열에 ``jnp.sum``\ (즉, AllReduce)을 수행하고,
- ``jnp.sum``\ 이 성공하면 ``step``\ 을 증가시킵니다.

이 코드는 올바른 것처럼 *보이지만* 미묘한 버그가 있습니다. ``jnp.sum``\ 이 프로세스 집합 ``P``\ 에 걸쳐 수행된다고 가정합시다. ``jnp.sum``\ 을 실행하는 동안 ``P``\ 의 프로세스 하나(또는 그 이상)에 장애가 발생하면 ``jnp.sum``\ 은 프로세스마다 다르게 동작할 수 있습니다. ``P``\ 의 어떤 프로세스에서는 ``jnp.sum``\ 이 올바른 결과를 반환할 수도 있습니다. 어떤 프로세스에서는 ``jnp.sum``\ 이 예외를 발생시킬 수도 있습니다. 또 다른 프로세스에서는 ``jnp.sum``\ 이 잘못된 결과를 반환할 수도 있습니다.

.. warning::

   집합 연산 도중에 프로세스에 장애가 발생하면, 그 연산은 프로세스마다 다르게 동작할 수 있습니다.

즉, 위 예제 코드를 실행하는 프로세스들이 갈라질 수 있습니다. 어떤 프로세스는 ``step``\ 을 증가시키고 어떤 프로세스는 그러지 않을 수 있습니다. 위의 간단한 예제 코드에서는 이런 차이가 해롭지 않지만, 실제 프로그램에서는 크래시, 교착 상태, 쓰레기 출력으로 이어질 가능성이 높습니다. 예를 들어 데이터 병렬 방식으로 모델을 학습하는 멀티 컨트롤러 JAX 프로그램이 갈라지기 시작하면, 어떤 프로세스는 모델 가중치를 이전 체크포인트로 되돌리는데 다른 프로세스는 학습을 계속할 수도 있습니다. 그 결과 모델 가중치가 무엇이어야 하는지 아무도 의견이 일치하지 않는 "프랑켄모델(franken-model)"이 만들어집니다.

갈라지지 않는 내결함성 코드를 작성하려면 **원자성(atomicity)**\ 이 필요합니다. 위의 ``jnp.sum`` 같은 코드 블록을 실행할 때 *모든* 프로세스가 코드를 성공적으로 실행하거나, *모든* 프로세스가 코드 실행이 실패했음을 알게 되기를 원합니다. 어떤 프로세스는 성공하고 어떤 프로세스는 실패하는 상황은 원하지 않습니다.

코드 블록 앞과 뒤에서 한 번씩, ``live_processes``\ 를 두 번 호출하면 원자성을 얻을 수 있습니다. 블록 앞에서 살아 있던 모든 프로세스가 블록 뒤에도 살아 있다면 코드 블록은 살아 있는 모든 프로세스에서 성공적으로 실행된 것입니다. 반대로 어떤 프로세스라도 죽었다면, 나머지 모든 프로세스는 코드 블록이 제대로 실행되지 못했다는 데 의견이 일치할 수 있습니다. 대략 다음과 같은 모습입니다:

.. code-block:: python

        # 코드 블록 전에 살아 있는 프로세스의 집합을 구합니다.
        procs_before = jax.live_processes()

        # 코드 블록을 실행합니다.
        ...

        # 코드 블록 후에 살아 있는 프로세스의 집합을 구합니다
        procs_after = jax.live_processes()
        if procs_before == procs_after:
            # 코드 블록이 procs_before의 모든 프로세스에서
            # 성공적으로 실행되었습니다.
            pass
        else:
            # 코드 블록이 성공적으로 실행되지 않았습니다. 모든 프로세스가
            # 실패했다는 데 의견이 일치합니다.
            pass

위 코드를 보면 ``live_processes``\ 를 두 번 호출해 원자성을 얻는 방법을 대략 알 수 있지만, 완전히 올바른 코드가 되려면 해결해야 할 작은 문제가 아직 몇 가지 있습니다. 예를 들면 다음과 같습니다.

- 코드 블록이 예외를 던지면 어떻게 될까요? 예외를 잡고, 그래도 ``live_processes``\ 를 두 번째로 호출한 다음, 예외를 다시 발생시켜야 합니다.
- ``live_processes``\ 의 첫 번째 호출 뒤에 프로세스에 장애가 발생했다가 두 번째 호출 전에 복구되면 어떻게 될까요? 코드 블록은 실패하지만 블록 앞뒤의 프로세스는 같지 않을까요? 모든 프로세스는 시작할 때마다 무작위로 **인카네이션 ID(incarnation id)**\ 를 생성합니다. 프로세스의 집합이 바뀌지 않았는지 확인하는 것에 더해, 인카네이션 ID도 바뀌지 않았는지 확인합니다.
- 어떤 프로세스가 복구된 뒤 처음 호출한 ``live_processes``\ 가 다른 프로세스의 두 번째 ``live_processes`` 호출과 짝지어지면 어떻게 될까요? 교착 상태로 이어지지 않을까요? 그렇습니다. 프로그램의 한 지점에서만 ``live_processes``\ 를 호출하면 이 문제를 피할 수 있습니다. 약간 재치를 발휘하면 ``live_processes`` 호출 하나를 두 가지 목적으로 쓸 수 있습니다. 이전 ``live_processes`` 호출 이후로 프로세스의 집합이 바뀌지 않았는지 확인하는 동시에, 다음에 원자적 코드 블록을 실행할 때 사용할 살아 있는 프로세스의 집합을 구하는 것입니다.

이런 세부 사항은 모두 :ref:`jax-501-ft-part1`\ 에서 소개한 ``live_devices`` API가 추상화하여 대신 처리합니다. ``live_devices``\ 는 코드 블록의 원자적 실행을 보장하는 컨텍스트 관리자입니다. 아래 코드 조각에서 ``devices``\ 는 살아 있는 모든 프로세스에 있는 장치의 목록입니다. 코드 블록 ``A``\ 는 이 프로세스들에서 원자적으로 실행됩니다. 즉, 모든 프로세스에서 코드가 예외를 발생시키거나(분기 ``B``), 모든 프로세스에서 코드가 성공합니다(분기 ``C``).

.. code-block:: python

    try:
      with live_devices(jax.devices()) as devices:
        pass # A
    except Exception as e:
      pass # B
    else:
      pass # C

집합 연산 취소하기
^^^^^^^^^^^^^^^^^^

:ref:`jax-501-ft-canceling-collectives`\ 에서 언급했듯이, 집합 연산에 참여하는 프로세스에 장애가 발생하면 다른 참여 프로세스는 영원히 멈춥니다. 살아 있는 참여자가 계속 진행할 수 있게 하려면 이런 집합 연산을 명시적으로 취소해야 합니다. ``live_devices`` API는 모든 JAX 백엔드(즉, CPU, GPU, TPU)에서 지원되지만, 집합 연산 취소는 GPU 백엔드에서만 지원됩니다. 여기서는 집합 연산 취소의 구현 세부 사항을 간단히 설명합니다.

GPU 백엔드는 NVIDIA의 집합 통신 라이브러리인 `NCCL`_\ 을 사용해 집합 연산을 구현합니다. 프로세스들이 집합 연산을 수행하려면 **NCCL 커뮤니케이터(communicator)**\ 를 구성합니다. 그러면 이 커뮤니케이터를 사용해 집합 연산을 반복해서 수행할 수 있습니다. 커뮤니케이터를 만들려면 네트워크 통신이 필요하므로 비용이 많이 듭니다. 그래서 JAX 백엔드는 참여하는 프로세스의 집합과 그 인카네이션 ID를 키로 하여 커뮤니케이터를 캐시합니다.

내부적으로 JAX 클라이언트는 코디네이션 서비스를 폴링하여 모든 프로세스의 현재 상태를 확인합니다. 어떤 프로세스가 죽었거나 새 인카네이션 ID로 재시작한 것을 클라이언트가 감지하면, 캐시 키에 실패한 인카네이션 ID가 들어 있는 모든 커뮤니케이터를 중단시킵니다.

.. _NCCL: https://developer.nvidia.com/nccl
.. _Pathways: https://docs.cloud.google.com/ai-hypercomputer/docs/workloads/pathways-on-cloud/pathways-intro
.. _linearizability: https://cs.brown.edu/~mph/HerlihyW90/p463-herlihy.pdf
.. _many things in distributed systems: https://en.wikipedia.org/wiki/Fallacies_of_distributed_computing
.. _share fate: https://en.wikipedia.org/wiki/Fate-sharing
