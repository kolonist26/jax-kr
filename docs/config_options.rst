.. _jax:

.. This target is required to prevent the Sphinx build error "Unknown target name: jax".
.. The custom directive list_config_options imports JAX to extract real configuration
.. data, which causes Sphinx to look for a target named "jax". This dummy target
.. satisfies that requirement while allowing the actual JAX import to work.

설정 옵션
=========

JAX는 동작을 조정할 수 있는 다양한 설정 옵션을 제공합니다. 이 옵션들은 수치 정밀도부터 디버깅 기능까지 폭넓게 제어합니다.

설정 옵션 사용 방법
-------------------

JAX 설정 옵션은 여러 방법으로 지정할 수 있습니다:

1. **환경 변수** (프로그램 실행 전에 설정):

   .. code-block:: bash

      export JAX_ENABLE_X64=True
      python my_program.py

2. **런타임 설정** (Python 코드 안에서):

   .. code-block:: python

      import jax
      jax.config.update("jax_enable_x64", True)

3. **명령줄 플래그** (Abseil 사용):

   .. code-block:: python

      # 코드에서:
      import jax
      jax.config.parse_flags_with_absl()

   .. code-block:: bash

      # 실행할 때:
      python my_program.py --jax_enable_x64=True

자주 사용하는 설정 옵션
-----------------------

가장 자주 사용하는 설정 옵션은 다음과 같습니다:

- ``jax_enable_x64``: 64비트 부동 소수점 정밀도를 활성화합니다. TPU에서 ``float64``\ 는 IEEE binary64가 아닙니다. :ref:`tpu-float64`\ 를 참고하세요.
- ``jax_disable_jit``: 디버깅을 위해 JIT 컴파일을 비활성화합니다
- ``jax_debug_nans``: NaN을 검사하고 발견하면 오류를 발생시킵니다
- ``jax_platforms``: JAX가 초기화할 백엔드(CPU/GPU/TPU)를 제어합니다
- ``jax_numpy_rank_promotion``: 자동 랭크 승격 동작을 제어합니다
- ``jax_default_matmul_precision``: 행렬 곱셈 연산의 기본 정밀도를 설정합니다

.. raw:: html

   <div style="margin-top: 30px;"></div>

전체 설정 옵션
--------------

다음은 사용할 수 있는 모든 JAX 설정 옵션의 목록입니다:

.. list_config_options::
