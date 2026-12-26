JAX 201: 성능과 확장
====================

:doc:`JAX 101 문서 </101/index>`\ 에서는 배열과 :mod:`jax.numpy`, :func:`jax.grad`\ 와 :func:`jax.vmap` 같은 변환, pytree, 난수, 상태 등 계산을 *표현*\ 하는 방법을 다뤘습니다. 하지만 그중 어느 것도 코드를 빠르게 만들어 주지는 않았습니다. 이번 문서들의 주제는 성능입니다. 코드를 컴파일하고, 성능을 측정하고, 칩 하나에서 수천 개로 확장하고, 튜닝하는 방법을 설명합니다.

**핵심 과정**\ 은 순서대로 읽도록 구성되어 있으며, 장치 하나에서 컴파일하는 것부터 여러 장치를 프로그래밍하는 것까지 이어집니다:

1. :doc:`jit`: :func:`jax.jit`\ 의 동작 방식과 잘 사용하는 방법을 다룹니다. 트레이싱과 재트레이싱, 정적 인자, 캐싱, ref와 버퍼 기부를 이용한 제자리 업데이트, 비동기 디스패치를 설명합니다.
2. :doc:`aot`: ``jit`` 파이프라인의 각 단계를 살펴보거나 제어합니다.
3. :doc:`control-flow`: 조건문과 반복문을 컴파일할 수 있는 형태로 표현합니다. ``jit``\ 에서 Python 제어 흐름에 적용되는 제약과 ``lax.cond``, ``lax.scan`` 같은 구조적 대안을 다룹니다.
4. :doc:`placement`: 배열이 어디에 놓이는지 다룹니다. 배치(placement)의 단위인 메시(장치가 하나뿐인 메시 포함), 커밋된(committed) 배열과 커밋되지 않은(uncommitted) 배열, 메시 간 데이터 이동을 설명합니다.
5. :doc:`sharding`: 프로그램 하나를 여러 장치로 확장하는 전역 관점(global-view) 프로그래밍 모델입니다. 분산 데이터 레이아웃으로서의 샤딩, 명시적, 자동, 수동 샤딩 모드, 장치 로컬 레이아웃을 다룹니다.
6. :doc:`shard-map`: 수동 모드의 전체 튜토리얼입니다. 계산과 통신의 분할 방식을 완전히 제어할 수 있도록, 명시적 집합 연산을 사용해 장치별로 프로그래밍하는 방법을 설명합니다.
7. :doc:`callbacks`: 컴파일된 코드에서 ``pure_callback``\ 과 ``io_callback``\ 으로 호스트 Python을 다시 호출합니다. 콜백이 샤딩된 데이터와 어떻게 상호작용하는지도 다룹니다.

**진단과 튜닝** 문서는 필요할 때 어떤 순서로든 찾아보면 됩니다:

8. :doc:`profiling`: 성능을 측정하는 방법입니다. 벤치마크의 함정, (분산 코드를 포함한) 프로파일러 트레이스의 수집과 해석, 장치 메모리 프로파일링을 다룹니다.
9. :doc:`debugging`: 컴파일된 코드 안의 값을 출력하고 살펴보는 방법과 가장 유용한 디버깅 플래그를 소개합니다.
10. :doc:`slow-compilation`: 진단용 플래그, 로그 읽는 법, JAX의 캐시를 무력화하는 Python 패턴을 다룹니다.
11. :doc:`precision`: 내적(dot) 알고리즘, 기존의 ``Precision`` 수준, 전역 기본값을 다룹니다.
12. :doc:`controlling-xla`: 함수별 또는 프로세스 전체에 XLA 플래그를 적용하고, 연산에 메타데이터를 붙입니다.
13. :doc:`gpu-memory`: JAX의 GPU 메모리 할당자가 동작하는 방식과 메모리 부족 오류에 대처하는 방법을 설명합니다.
14. :doc:`memory-spaces`: 호스트 오프로딩을 다룹니다. 파라미터, 활성값, 옵티마이저 상태를 호스트 메모리에 두어 장치 메모리를 절약합니다.

성능과 관련된 주제가 하나 더 있습니다. 계산과 통신의 중첩(overlap)은 JAX의 해당 부분이 안정화되는 대로 이곳에 추가할 예정입니다.

.. toctree::
   :hidden:
   :maxdepth: 1

   jit
   aot
   control-flow
   placement
   sharding
   shard-map
   callbacks
   profiling
   debugging
   slow-compilation
   precision
   controlling-xla
   gpu-memory
   memory-spaces
