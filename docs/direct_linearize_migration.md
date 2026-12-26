---
orphan: true
---
(direct-linearize-migration)=
# JAX 직접 선형화

<!--* freshness: { reviewed: '2025-07-21 } *-->

### 무엇이 바뀌나요?

JAX가 내부에서 자동 미분을 구현하는 방식을 바꾸고 있습니다. 이전에는 grad가 JVP, 부분 평가, 전치의 세 단계로 이루어졌습니다. 이번 변경에서는 앞의 두 단계인 JVP와 부분 평가를 선형화(linearization)라는 새로운 변환 하나로 묶었습니다.

사용자에게 보이는 동작은 대부분 바뀌지 않지만, 다음과 같은 예외가 있습니다:

  * 자동 미분 중에 트레이싱된 값을 출력하면 JVPTracer 대신 LinearizeTracer가 보입니다.

  * 일부 수치가 달라질 수 있습니다. 프로그램을 조금만 바꿔도 수치 결과가 미세하게 달라질 수 있다는 일반적인 이유 때문입니다.


### 왜 바꾸나요?

이번 개선으로 다음과 같은 새로운 기능이 가능해집니다:

  * Pallas 방식의 가변 배열 참조가 포함된 미분

  * custom_vjp/jvp 같은 사용자 정의 자동 미분 규칙을 더 간단하고 유연하게 작성

  * 사용자 정의 타입에 대한 자동 미분 동작 제어

### 이 변경 때문에 제 코드가 깨졌어요!

지금은 use_direct_linearize 설정 옵션을 해제하면 이전 동작을 그대로 사용할 수 있습니다:

  * 셸 환경 변수를 거짓에 해당하는 값으로 설정합니다. 예: JAX_USE_DIRECT_LINEARIZE=0

  * 설정 옵션을 지정합니다: jax.config.update('jax_use_direct_linearize', False)

  * absl로 플래그를 파싱한다면 명령줄 플래그 --jax_use_direct_linearize=false를 전달할 수 있습니다

이 설정 옵션은 2025년 8월 16일에 제거할 계획입니다.
