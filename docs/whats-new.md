(whats-new)=
# 새로 추가된 문서

처음으로 문서화된 기능들입니다. {doc}`changelog`도 함께 참고하세요.

## 2026년 8월

- **{doc}`자동 미분과 샤딩 <301/sharding-ad>`.** 명시적 모드에서 코탄젠트의 샤딩이 프라이멀의 샤딩으로부터 어떻게 정해지는지, 그리고 *unreduced* 및 *reduced* 샤딩으로 역방향 패스의 통신을 제어하는 방법을 설명합니다.

- **{ref}`Ref: 가변 배열 <jax-101-refs>`.** {func}`jax.new_ref <jax.ref.new_ref>`는 제자리에서 읽고 쓸 수 있는 배열 *ref*를 만들며, 이는 변환과도 조합됩니다. `jit` 안에서의 제자리 업데이트는 {ref}`jax-201-jit-refs`에서, ref를 사용한 자동 미분은 {ref}`jax-301-refs`에서 다룹니다.

- **{doc}`일급 VJP 객체 <301/vjp-objects>`.** {func}`jax.vjp`가 반환하는 호출 가능 객체는 pytree입니다. 순방향 패스와 역방향 패스를 별도의 함수로 얻는 방법을 소개합니다.

- `jax.vjp`의 **{ref}`saveable_args <jax-301-saveable-args>`.** 가중치 같은 인자 값을 VJP가 저장하는 대상에서 제외합니다.

- **{doc}`hijax 프리미티브를 사용한 커스텀 미분 <301/custom-derivatives>`.** 하나의 프리미티브에 두 가지 미분 모드와 배치 처리에 대한 규칙을 모두 담을 수 있습니다. `jax.custom_vjp`와 `jax.custom_jvp`보다 강력한 대안입니다.

- **{ref}`역방향 패스 로깅 <jax-301-bwd-logging>`.** 기울기 진단 등을 위해 역방향 패스에서 데이터를 꺼내 옵니다.

- **{ref}`구조화된 잔차 <jax-301-structured-residuals>`.** 순방향 패스가 역방향 패스를 위해 저장하는 값을 체계적으로 구성합니다.

- **{doc}`hijax로 만드는 새로운 JAX 타입 <301/hijax-types>`.** 고유한 탄젠트 타입, 배치 처리 동작, 샤딩을 갖는 새로운 타입을 정의하고, 직접 만든 hijax 프리미티브에서 사용합니다.

- **{ref}`hijax를 사용한 FFI <jax-401-ffi>`.** 외부 함수 인터페이스 문서를 hijax 프리미티브 중심으로 다시 작성했습니다. 덕분에 외부 호출이 배치 처리, 미분, 샤딩에 대한 자체 규칙을 가질 수 있으며, `vmap`, `grad`, 분할된 입력과 조합됩니다.

- **{doc}`내결함성 <501/fault-tolerance>`.** `jax.live_devices`를 사용해 멀티 호스트 작업에서 머신 장애를 견디는 방법을 설명합니다.

- **{doc}`컴파일러 제어 <201/controlling-xla>`.** `jit`으로 컴파일한 함수별 컴파일 노력 수준과 연산별 XLA 메타데이터를 다룹니다.

- **{ref}`행렬 곱셈 정밀도 제어 <jax-201-precision>`.** 행렬 곱셈 알고리즘을 연산별로, 그리고 전역으로 제어하는 방법을 설명합니다.
