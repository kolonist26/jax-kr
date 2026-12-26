JAX 개선 제안 (JEP)
===================

대부분의 변경은 간단한 이슈나 토론, 풀 리퀘스트로 논의할 수 있습니다.

하지만 범위가 조금 더 크거나 더 많은 논의가 필요한 변경도 있으며, 이런 변경은 JAX 개선 제안(JAX Enhancement Proposal, JEP)으로 진행해야 합니다. JEP를 사용하면 풀 리퀘스트 안에서 직접 논의할 수 있는 긴 문서를 작성할 수 있습니다.

JEP의 구조는 처음에는 가능한 한 가볍게 유지하며, 나중에 확장될 수 있습니다.

JEP를 사용해야 하는 경우
------------------------

- 변경에 설계 문서가 필요한 경우. 설계를 JEP로 모아 두면 찾기 쉽고 나중에 참고하기도 좋습니다.

- 변경에 폭넓은 논의가 필요한 경우. 비교적 짧은 논의는 이슈나 풀 리퀘스트에서 해도 괜찮지만, 논의가 길어지면 나중에 내용을 파악하기 어려워집니다. JEP를 사용하면 논의를 요약해 본문을 갱신할 수 있고, 이러한 갱신도 JEP를 추가하는 풀 리퀘스트에서 논의할 수 있습니다.

JEP를 시작하는 방법
-------------------

먼저 `JEP 레이블 <JEP label_>`_\ 을 붙여 이슈를 만듭니다. JEP와 관련된 모든 풀 리퀘스트(JEP 자체를 추가하는 풀 리퀘스트와 이를 구현하는 모든 풀 리퀘스트)는 이 이슈에 연결해야 합니다.

그런 다음 `%d-{short-title}.md`\ 라는 이름의 파일을 추가하는 풀 리퀘스트를 만듭니다. 여기서 숫자는 이슈 번호입니다.

.. _JEP label: https://github.com/jax-ml/jax/issues?q=label%3AJEP

.. toctree::
  :maxdepth: 1

  263: JAX PRNG 설계 <263-prng>
  2026: JAX로 변환 가능한 함수를 위한 커스텀 JVP/VJP 규칙 <2026-custom-derivatives>
  4008: 커스텀 VJP와 `nondiff_argnums` 업데이트 <4008-custom-vjp-update>
  4410: 옴니스테이징 <4410-omnistaging>
  9263: 타입이 있는 키와 교체 가능한 RNG <9263-typed-keys>
  9407: JAX의 타입 승격 의미론 설계 <9407-type-promotion>
  9419: Jax와 Jaxlib의 버전 관리 <9419-jax-versioning>
  10657: JAX에서 부수 효과의 순서 지정 <10657-sequencing-effects>
  11830: `jax.remat` / `jax.checkpoint`의 새로운 구현 <11830-new-remat-checkpoint>
  12049: JAX의 타입 어노테이션 로드맵 <12049-type-annotations>
  14273: 간단한 장치별 코드를 위한 `shard_map` (`shmap`) <14273-shard-map>
  15856: 확장 모듈 `jax.extend` <15856-jex>
  17111: `shard_map`(및 다른 맵)의 효율적인 전치 <17111-shmap-transpose>
  18137: JAX NumPy 및 SciPy 래퍼의 범위 <18137-numpy-scipy-scope>
  25516: 노력 기반 버전 관리 <25516-effver>
  28661: `__jax_array__` 프로토콜 지원 <28661-jax-array-protocol>
  28845: JAX의 상태를 가진 무작위성 <28845-stateful-rng>


초기의 여러 JEP는 다른 문서, 이슈, 풀 리퀘스트를 사후에 변환한 것이므로, 위에서 설명한 절차를 정확히 반영하지 않을 수 있습니다.
