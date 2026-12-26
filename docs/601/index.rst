.. _jax-601:

JAX 601: 내부 구조
==================

JAX가 내부에서 어떻게 동작하는지 설명합니다. 이 페이지들은 호기심 많은 독자, 기여자, 그리고 가장 낮은 수준에서 JAX를 확장하려는 사람을 위한 것입니다. JAX를 *사용하는* 데는 여기 있는 내용이 전혀 필요하지 않습니다.

1. :doc:`jaxpr`: jaxpr 언어. 트레이싱이 만들어 내는 중간 표현과 그 문법, 읽는 방법을 다룹니다.
2. :doc:`jax-primitives`: 프리미티브 연산의 동작 방식. JAX가 프리미티브에 요구하는 것과, ``jax.extend.core.Primitive``\ 로 새 프리미티브를 정의하는 방법을 다룹니다.
3. :doc:`../autodidax`: 밑바닥부터 만드는 JAX 코어. 순수 Python으로 트레이싱, jaxpr, 자동 미분, jit을 한 층씩 만들어 봅니다.
4. :doc:`../autodidax2_part1`: Autodidax2, 1부. JAX의 현재 내부 구조를 반영해 밑바닥부터 다시 만듭니다.

.. toctree::
   :hidden:
   :maxdepth: 1

   jaxpr
   jax-primitives
   ../autodidax
   ../autodidax2_part1
