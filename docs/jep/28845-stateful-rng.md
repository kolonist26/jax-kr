(stateful-randomness-jep)=
# JEP 28845: JAX의 상태를 가진 무작위성

[@jakevdp](http://github.com/jakevdp), *2025년 11월*

이 문서에서는 JAX에서 사용할 **선택적인** 상태를 가진(stateful) 의사 난수 생성기(PRNG)를 추가하는 방안을 살펴봅니다. 이는 {ref}`jax-101-random`에 설명된 기존의 함수형 PRNG와 함께, 상태가 있는 편이 편리한 경우에 사용하기 위한 것입니다.

## 배경

JAX는 함수형 프로그래밍 패러다임의 일환으로 사용자가 난수 상태를 명시적으로 관리하도록 항상 요구해 왔습니다(배경은 {ref}`prng-design-jep` 참고). 여기에는 충분한 이유가 있지만, 상태를 가진 의사 난수 API에 익숙한 새로운 사용자들은 이 [날카로운 모서리](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html#random-numbers)에 자주 부딪힙니다.

최근 JAX에 제한된 범위의 [가변 ref](https://docs.jax.dev/en/latest/array_refs.html)가 도입되면서, 이제 기존 함수형 PRNG의 성능상 이점을 대부분 유지하면서도 NumPy, Pytorch 및 다른 수치 계산 라이브러리에 익숙한 사용자에게 훨씬 자연스러운 API를 제공하는, 상태를 가진 PRNG를 JAX에서 구현할 수 있게 되었습니다.

이 JAX 개선 제안([JEP](https://docs.jax.dev/en/latest/jep/index.html))에서는 상태를 가진 PRNG API를 {mod}`jax.experimental.random`에 도입할 것을 제안하며, 궁극적으로는 {mod}`jax.random` 자체에 포함하는 것을 목표로 합니다.

## API 설계

더 넓은 수치 계산 Python 커뮤니티에서 발전해 온 모범 사례에 맞추기 위해, 상태를 가진 PRNG API를 NumPy의 최신 PRNG API에 맞출 것을 제안합니다. NumPy의 이 API는 {class}`numpy.random.Generator`에 있으며, 보통 {func}`numpy.random.default_rng` 함수로 생성합니다. 제안하는 구현의 전체 초안은 {jax-issue}`#28845`에서 볼 수 있으며, 여기서는 구현의 주요 특징을 요약합니다.

상태를 가진 PRNG 생성기 코드를 단순화하면 다음과 같습니다(함수와 인자의 이름은 {mod}`numpy.random` API를 따릅니다):

```python
def stateful_rng(seed: ArrayLike) -> StatefulPRNG:
  """Create a stateful PRNG Generator given an integer seed."""
  return StatefulPRNG(jax.random.key(seed), jax.new_ref(0))


@tree_util.register_dataclass
@dataclass(frozen=True)
class StatefulPRNG:
  """Stateful PRNG Generator class."""
  base_key: jax.Array
  counter: jax.core.Ref

  def key(self) -> jax.Array:
    """Generate a new jax PRNG key"""
    key = jax.random.fold_in(self.base_key, self.counter[...])
    jax.ref.addupdate(self.counter, ..., 1)  # 카운터를 증가시킵니다
    return key

  def random(self, size: Sequence[int], dtype: DType = float):
    """Return random floats in the half-open interval [0, 1)"""
    return random.uniform(self.key(), shape=size, dtype=dtype)

  # uniform(), normal(), integers() 등도 비슷하게 구현합니다.
```

이 구현을 {mod}`jax.experimental.random` 네임스페이스에 노출하면, 사용법은 {func}`numpy.random.default_rng`와 사실상 똑같습니다:

```python
>>> from jax.experimental.random import stateful_rng
>>> rng = stateful_rng(1701)
>>> rng.random((5,))
Array([0.09609699, 0.26730824, 0.5619041 , 0.24421775, 0.7715055 ], dtype=float32)
>>> rng.random((5,))  # 상태가 갱신됨 -> 새로운 난수가 나옵니다!
Array([0.8131045 , 0.33873856, 0.88808906, 0.96005905, 0.7616446 ], dtype=float32)

>>> import numpy as np
>>> rng = np.random.default_rng(1701)
>>> rng.random((5,))
array([0.4020733 , 0.30563311, 0.67668051, 0.15821208, 0.79247763])
>>> rng.random((5,))
array([0.09419469, 0.36753944, 0.06388928, 0.96431608, 0.35200998])

```

{class}`jax.experimental.random.StatefulPRNG`의 상태는 가변 ref를 통해 관리되므로, 일반적으로 순수 함수 의미론을 요구하는 {func}`jax.jit` 같은 변환 안에서 생성기를 사용하더라도 난수 상태가 올바르게 갱신됩니다.

### `vmap` 및 `shard_map`과의 상호작용

제안하는 상태를 가진 RNG 설계는 ref를 기반으로 하므로, `vmap`과 `shard_map`에서는 ref의 제약을 그대로 물려받습니다. 예를 들어 매핑되지 않은 `rng`를 vmap이 적용된 함수 안에서 직접 사용할 수 없습니다:

```python
rng = stateful_rng(0)

def f(x):
  return x + rng.uniform()

jax.vmap(f)(jnp.arange(10))
```
```pytb
Exception: performing an addupdate operation with vmapped value on an unbatched
           array reference of type Ref{int32[]}. Move the array reference to be
           an argument to the vmapped function?
```

따라서 매핑되거나 샤딩된 코드에 생성기를 전달하려면 생성기를 분할할 수 있어야 합니다. 이를 위해 `StatefulPRNG` 클래스에 다음과 같은 `split` 메서드를 추가합니다:

```python
class StatefulPRNG:
  ...

  def split(self, num: int | Sequence[int]) -> StatefulPRNG:
    return StatefulPRNG(
      base_key=jax.random.split(self.key(), num),
      counter=jnp.zeros(num, dtype=int),
    )
```

이 메서드가 있으면 상태를 가진 rng를 명시적으로 분할하여 vmap이 적용된 함수에 전달할 수 있습니다:

```python
rng = jax.experimental.random.stateful_rng(0)

def f(x, rng):
  return x + rng.uniform()

result = jax.vmap(f)(jnp.arange(5), rng.split(5))
print(result)  # [0.07174575 1.0163325  2.0435536  3.4391735  4.534091  ]
```

샤딩된 계산에도 비슷한 접근 방식을 쓸 수 있지만, `split`에 `sharding` 인자를 추가해야 할 가능성이 큽니다.

이렇게 분할을 도입하면, 사용자가 `rng.split(10).uniform()`처럼 분할된 생성기에서 직접 난수를 생성하려고 할 때 어떻게 해야 하는지가 문제가 됩니다. 이 경우에는 배치 처리된 키를 받았을 때 기존의 상태가 없는 `jax.random` API가 보이는 선례를 따라, 유용한 정보를 담은 오류를 발생시킵니다.

## 통계적 고려 사항

제안하는 설계에서 난수 상태는 기본 키(base key)와, 키를 생성할 때마다 증가하는 정수 카운터로 관리합니다. 키 자체를 변경하는 대신 이 접근 방식을 선택한 것은 반복적인 분할의 함정을 피하기 위해서입니다(INSERT_REF_HERE 참고). 특히 이는 상태를 가진 생성기가 다시 0으로 돌아가 처음 키를 반복하기 전에 항상 32비트 또는 64비트 키 공간을 완전히 탐색한다는 뜻입니다.

## 장점

이 접근 방식의 주된 장점은 친숙함입니다. 많은 사용자가 NumPy에 익숙하고, NumPy의 상태를 가진 RNG 유틸리티에도 익숙합니다. 따라서 낯선 함수형 PRNG API를 익히는 과정 없이 더 곧바로 JAX를 사용하기 시작할 수 있습니다.

이는 JAX 사용자에게만 해당하는 이야기가 아닙니다. JAX 개발자들조차 함수형 PRNG가 필요 없는 변환 바깥에서는 편의를 위해 맥락을 전환해 상태를 가진 NumPy API를 사용하는 경향이 있습니다. 이는 JAX 사용자에게 혼란을 줍니다(예를 들어 [이 github 토론](https://github.com/jax-ml/jax/issues/30881) 참고). JAX 자체에 상태를 가진 API가 있으면 라이브 데모와 글로 된 튜토리얼에서 항상 JAX PRNG를 사용하기가 더 편리해질 것입니다.

함수형 PRNG의 또 다른 함정은 실수로 키를 재사용할 가능성입니다. 명시적인 상태가 필요하다는 점에 익숙하지 않은 사용자는 키를 여러 번 사용하여 의도치 않게 통계적으로 종속된 난수 값을 생성할 수 있습니다(예를 들어 [이 StackOverflow 질문](https://stackoverflow.com/q/76135488) 참고). 새로운 JAX 사용자에게 상태를 가진 PRNG를 사용하도록 권장하면 이런 조용한 함정을 피할 수 있습니다.

마지막으로, 이 API에서는 `rng.key()`를 호출해 표준 함수형 PRNG 키를 만들 수 있으며, 이 키는 일반적인 함수형 방식으로 사용할 수 있습니다. 명시적으로 상태를 관리해야 하는 경우에 그 방식으로 쉽게 넘어갈 수 있는 진입로가 되는 셈입니다.

## 제약 사항

상태를 가진 PRNG 키를 가변 ref로 구현하는 데는 몇 가지 본질적인 제약이 따릅니다. 구체적으로는 다음과 같습니다:

**순차적 의존성은 컴파일러를 제약합니다:** 이런 키를 사용하는 프로그램에는 본질적으로 순차적 의존성이 생기므로, 컴파일러가 의사 난수 값에 의존하는 연산의 순서를 자유롭게 바꿀 수 없습니다. 이 경우의 함정은 조용합니다. 이것이 문제가 될 수 있는 지점을 알아차리고, 미리 생성한 키나 값의 시퀀스에 대한 배치 실행 방식으로 전환하는 것은 사용자의 몫입니다. 다만 이러한 순차적 의존성의 함정은 사용자가 JAX 문서의 현재 사용 권장 사항을 따를 때도 존재한다는 점에 유의하세요: [https://docs.jax.dev/en/latest/jax.random.html\#basic-usage](https://docs.jax.dev/en/latest/jax.random.html#basic-usage).

**순차적 의존성은 사용자를 제약합니다:** 마찬가지로, 컴파일러가 난수를 바꾸지 않고는 연산의 순서를 바꿀 수 없듯이, 사용자도 이 순차적 의존성 때문에 구체적으로 뽑히는 난수를 바꾸지 않고는 코드를 쉽게 리팩터링할 수 없습니다. 한 가지 예로, 신경망 안에서 상태를 가진 RNG를 사용하는데 내부 레이어 하나를 난수를 다르게 뽑는 레이어로 교체하기로 했다고 해 봅시다. 그러면 키가 소비되어 이후 모든 레이어에서 뽑히는 난수에 영향을 미칩니다.

**remat과 호환되지 않습니다:** 가변 ref는 JAX의 효과 시스템(effect system)에 의존하므로, 효과가 지원되지 않는 곳에서는 이 API를 사용할 수 없습니다. 특히 현재 JAX 구현에서 상태를 가진 키는 `remat`과 호환되지 않으며, 이 때문에 신경망 구현에서의 유용성이 제한될 수 있습니다. 이 경우의 함정은 요란합니다. remat 안에서 가변 ref를 사용하려고 하면 명시적인 오류가 발생합니다. 향후 `remat`을 다시 설계하면 이 비호환성이 사라질 가능성도 있습니다(이에 관한 진행 상황은 {jax-issue}`#33018` 참고).

**ref는 반환값이 될 수 없습니다:** 변환된 JAX 함수의 반환값에는 가변 ref가 있을 수 없으며, 제안하는 상태를 가진 RNG 객체도 이 제약을 물려받습니다. 이 역시 명시적인 제약입니다. 변환된 함수에서 `StatefulPRNG`를 반환하려고 하면 명시적인 오류가 발생합니다.

## 평가

상태를 가진 PRNG API의 장점이 제약보다 클 수 있으며, 일단은 {mod}`jax.experimental.random` 모듈에 새로운 실험적 {func}`~jax.experimental.random.stateful_rng` API를 도입해야 한다는 것이 저희의 판단입니다.
이 API가 얼마나 유용한지 감을 잡고 나면, 궁극적으로 {mod}`jax.random` 모듈로 승격할 수도 있으며, {mod}`jax.numpy.random`에 `default_rng` 별칭을 둘 수도 있습니다.
