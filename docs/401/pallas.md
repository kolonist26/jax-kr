(jax-401-pallas)=
# Pallas: JAX에서 커스텀 커널 작성하기

<!--* freshness: { reviewed: '2026-07-10' } *-->

대부분의 경우 커널을 직접 작성할 일은 없습니다. `jax.numpy` 프로그램을 작성하면 이를 어떤 장치 코드로 바꿀지는 컴파일러가 결정하고, 보통은 잘 해냅니다. 하지만 컴파일러가 모르는 것을 여러분이 알고 있을 때가 있습니다. 컴파일러가 찾지 못하는 퓨전(fusion), (FlashAttention처럼) 스스로 발견하지 못하는 메모리 접근 패턴, 활용하지 못하는 희소 구조가 그렇습니다. 이럴 때 남은 성능을 끌어내는 방법은 커널을 직접 작성하는 것입니다.

Pallas는 JAX의 커널 언어입니다. JAX의 트레이싱(tracing)과 `jax.numpy` API를 그대로 유지하면서, 생성되는 코드를 세밀하게 제어하는 GPU 및 TPU용 커스텀 커널을 작성할 수 있게 해 주는 JAX의 확장입니다. 커널은 빠른 온칩 메모리에 있는 `Ref`를 다루는 함수로 작성하고, `pl.pallas_call`로 그리드(grid)에 걸쳐 실행합니다(또는 `pl.kernel`로 코어 메시에 걸쳐 실행합니다). 커널은 JAX의 다른 기능과도 조합되므로, 커널을 포함한 코드에 `jit`과 `vmap`을 적용하고 미분할 수 있습니다.

Pallas에는 방대한 자체 문서 사이트가 있으므로 여기서 같은 내용을 반복하지는 않겠습니다:

**[pallas.jax.dev](https://pallas.jax.dev)**

처음 읽기 좋은 문서는 다음과 같습니다:

* {doc}`GPU 빠른 시작 </pallas/gpu/quickstart>`과 {doc}`TPU 빠른 시작 </pallas/tpu/quickstart>`: GPU와 TPU에서 첫 커스텀 커널을 작성합니다.
* {doc}`Ref </pallas/refs>`, {doc}`그리드와 BlockSpec </pallas/grid_blockspec>`, {doc}`파이프라이닝 </pallas/pipelining>`: 가변 메모리 버퍼를 다루고 온칩 메모리를 통해 데이터를 스트리밍하기 위한 핵심 개념입니다.
* {doc}`TPU 백엔드 가이드 </pallas/tpu/index>`와 {doc}`Mosaic GPU 백엔드 가이드 </pallas/gpu/index>`: 플랫폼별 세부 사항, 로우어링(lowering) 경로, 플랫폼 고유 기능을 다룹니다.
* {mod}`jax.pallas` 모듈의 API 레퍼런스.

Pallas는 실험적이며 자주 바뀝니다. 최근 변경 사항은 {ref}`Pallas 변경 로그 <pallas-changelog>`를 참고하세요.
