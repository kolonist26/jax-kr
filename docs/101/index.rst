.. _jax-101:


JAX 101: 계산 표현하기
======================

JAX는 고성능 수치 계산과 머신러닝을 위한 Python 라이브러리입니다. :mod:`jax.numpy`\ 를 중심으로 하는 인터페이스는 NumPy를 써 본 사람에게 익숙할 것입니다. JAX의 차별점은 여러분이 작성한 함수로 무엇을 할 수 있느냐에 있습니다. 함수를 변환해 기울기를 계산하거나 배치에 대해 벡터화할 수 있고, 함수를 컴파일해 CPU, GPU, TPU에서 어떤 규모로든 빠르게 실행할 수 있습니다.

이 페이지들은 그 이야기의 전반부, 즉 JAX에서 계산을 *표현하는* 방법을 다룹니다. 다음 순서대로 읽도록 구성되어 있습니다:

1. :doc:`arrays`: JAX의 배열 타입과 :mod:`jax.numpy` API를 소개합니다. NumPy와 같은 점, 다른 점, 그리고 그 이유를 설명합니다.
2. :doc:`transformations`: :func:`jax.grad`\ 로 기울기를 계산하고 :func:`jax.vmap`\ 으로 벡터화하는 방법과, 모든 JAX 변환의 바탕이 되는 트레이싱(tracing) 모델을 다룹니다.
3. :doc:`pytrees`: 중첩된 딕셔너리나 배열의 리스트처럼 구조화된 데이터를 JAX가 다루는 방식을 설명합니다.
4. :doc:`random`: 명시적인 PRNG 키로 의사 난수를 만듭니다. 숨겨진 생성기 상태 없이 키 값에 대한 순수 함수를 사용합니다.
5. :doc:`state`: 상태를 가진 계산을 다룹니다. 순수 함수 사이로 상태를 전달하는 방법과, JAX의 가변 배열 타입인 ref로 제자리(in-place) 변경을 하는 방법을 설명합니다.

**레퍼런스 페이지**\ 는 필요할 때 순서에 상관없이 찾아보면 됩니다:

6. :doc:`errors`: 자주 만나는 JAX 오류를 설명합니다. 대부분은 트레이싱과 호환되지 않는 방식으로 무언가를 표현해서 생기므로, :doc:`transformations`\ 에서 다루는 트레이싱 모델이 해결의 열쇠입니다.
7. :doc:`convolutions`: :func:`jax.lax.conv_general_dilated`\ 를 사용한 배치 N차원 합성곱을 다룹니다. 차원 번호, 스트라이드, 팽창(dilation), 전치 합성곱을 설명합니다.
8. :doc:`default_dtypes`: JAX가 기본 dtype을 고르는 방식과 X64 플래그를 설명합니다.
9. :doc:`type_promotion`: 타입 승격의 전체 의미론을 다룹니다. 모든 타입 쌍에 대해 결합한 결과를 보여 줍니다.
10. :doc:`rank_promotion_warning`: 암묵적인 랭크 승격이 일어날 때 경고나 오류를 내도록 :mod:`jax.numpy`\ 를 설정하는 방법을 설명합니다.

성능과 확장을 다루는 문서인 :doc:`/201/index`\ 에서는 이러한 계산을 빠르게 만드는 방법, 즉 :func:`jax.jit`\ 을 사용한 컴파일, 샤딩된 배열과 병렬 처리, 프로파일링을 설명합니다.

.. toctree::
   :hidden:
   :maxdepth: 1

   arrays
   transformations
   pytrees
   random
   state
   errors
   convolutions
   default_dtypes
   type_promotion
   rank_promotion_warning
