(prng-design-jep)=
# JAX PRNG 설계
우리가 원하는 PRNG 설계는 다음과 같습니다.
1. **표현력이 풍부합니다.** 사용하기 편하고, 사용자가 원하는 동작을 정확히 구현하는 수치 프로그램을 작성하는 데 제약이 없습니다.
2. 백엔드와 무관하게 **재현 가능한** 프로그램 실행을 지원합니다.
3. 의미론이 **`@jit` 컴파일 경계와 장치 백엔드에 대해 불변입니다.**
4. SIMD 하드웨어를 사용해 **배열 값 생성을 벡터화**할 수 있습니다.
5. **병렬화할 수 있습니다.** 즉, 원래 데이터 의존성이 없는 난수 함수 호출 사이에 순서 제약을 추가하지 않습니다.
6. **멀티 레플리카, 멀티 코어, 분산 계산**으로 확장됩니다.
7. **JAX와 XLA의 의미론에 잘 맞고** 설계 철학에도 부합합니다(이 철학은 궁극적으로 다른 현실적인 고려 사항에서 비롯된 것입니다).

여기서 따라 나오는 결론 하나는 설계가 함수형이어야 한다는 것입니다. 또 다른 결론은, 적어도 현재의 하드웨어 제약에서는 PRNG를 소프트웨어로 구현하게 된다는 것입니다.

> 요약
> **JAX PRNG = [Threefry 카운터 PRNG](https://thesalmons.org/john/random123/papers/random123sc11.pdf) + 배열 지향의 함수형 [분할 모델](https://dl.acm.org/doi/10.1145/2503778.2503784)**

## 목차
* [세 가지 프로그래밍 모델과 간단한 예제 프로그램](#세-가지-프로그래밍-모델과-간단한-예제-프로그램)
* [설계](#설계)
* [좀 더 현실적인 사용자 프로그램 예제](#좀-더-현실적인-사용자-프로그램-예제)
* [절충점과 대안](#절충점과-대안)


## 세 가지 프로그래밍 모델과 간단한 예제 프로그램

다음은 NumPy 프로그램에서 흔히 쓰이는 것과 같은 **상태를 가진 전역** PRNG의 간단한 예입니다:

```python
def foo(): return bar() + baz()
def bar(): return rand(RNG, (3, 4))
def baz(): return rand(RNG, (3, 4))
def main():
  global RNG
  RNG = RandomState(0)
  return foo()
```

여기서 재현성을 얻으려면 bar()와 baz() 사이에 명시적인 데이터 의존성이 없는데도 두 함수의 평가 순서를 제어해야 합니다. 재현성(#2) 때문에 생기는 이런 순서 요구는 병렬화 가능성(#5)을 해치고, 하위 표현식을 어떤 순서로든 평가할 수 있는 JAX나 XLA의 함수형 의미론(#6)과도 맞지 않습니다. 재현성을 요구하지 않고 어떤 평가 순서든 허용하더라도, 공유 상태를 갱신해야 하므로 여러 호출에 걸친 병렬화(#5)는 여전히 어렵습니다. 게다가 Python과 컴파일된 코드 양쪽에서 같은 PRNG 상태에 접근하고 이를 유지해야 하므로, 이 모델에서는 컴파일 불변성(#3)을 달성하고 여러 레플리카로 확장하는(#6) 데 엔지니어링상의 어려움이 따를 가능성이 높습니다. 마지막으로, foo()가 자신의 (암묵적인) PRNG 상태에 영향을 주지 않고 bar()나 baz()를 호출할 방법이 없으므로 표현력(#1)도 제한됩니다.

이 모델이 벡터화(#4)를 지원하는지는 몇 가지 추가적인 세부 사항에 달려 있습니다. NumPy에서 PRNG 벡터화는 *순차적 동등성 보장* 때문에 제한됩니다:

```python
In [1]: rng = np.random.RandomState(0)

In [2]: rng.randn(2)
Out[2]: array([1.76405235, 0.40015721])

In [3]: rng = np.random.RandomState(0)

In [4]: np.stack([rng.randn() for _ in range(2)])
Out[4]: array([1.76405235, 0.40015721])
```

배열을 생성하는 프리미티브 PRNG 함수 호출(예: 형태 인자를 받는 rand() 호출) 안에서 벡터화(#4)를 할 수 있도록, 우리는 이 순차적 동등성 보장을 포기합니다. 이 벡터화는 이 절에서 다루는 세 가지 프로그래밍 모델 모두에서 지원할 수 있지만, 다음 절에서 설명할 카운터 기반 PRNG로 구현하게 되는 동기가 됩니다.

상태를 가진 PRNG를 쓰는 사용자 프로그래밍 모델은 유망하지 않습니다. 다음은 함수형 모델이지만, 우리가 분할(splitting)이라고 부르는 핵심 요소가 빠진 예입니다:

```python
def foo(rng_1):
   y, rng_2 = baz(rng_1)
   z, rng_3 = bar(rng_2)
   return y + z, rng_3

def bar(x, rng):
  val, new_rng = rand(rng, (3, 4))
  return val, new_rng

def baz(x, rng):
  val, new_rng = rand(rng, (3, 4))
  return val, new_rng

def main():
  foo(RandomState(0))
```

이 모델은 난수 값을 생성하는 모든 함수(프리미티브든 아니든)에 PRNG 상태를 명시적으로 엮어 전달합니다. 즉, 난수를 다루는 모든 함수가 상태를 인자로 받고 반환해야 합니다. 이제 foo() 안에서 baz() 호출과 bar() 호출 사이에 명시적인 데이터 의존성이 있으므로 데이터 흐름(따라서 실행 순서)이 명시적으로 드러나며, 앞의 모델과 달리 JAX의 기존 의미론(#7)과 맞습니다. 이렇게 상태를 명시적으로 전달하면 의미론이 컴파일 경계에 대해 불변이 되도록 할 수도 있습니다(#3).

상태를 명시적으로 전달하는 일은 프로그래머에게 불편합니다. 더 큰 문제는 표현력(#1)이 실제로 나아지지 않았다는 점입니다. foo()가 자신의 PRNG 상태를 유지하면서 bar()나 baz()를 호출할 방법은 여전히 없습니다. 함수는 자신을 호출하는 쪽이나 자신이 호출하는 서브루틴에 대해 알지 못하므로, 어디에서나 방어적으로 rng 상태를 넘겨받고 반환해야 합니다. 또한 함수형 프로그래밍의 의미에서 순서가 명시적으로 드러났을 뿐 모든 것이 여전히 순차적이므로, 병렬화(#5)나 여러 레플리카로의 확장(#6) 가능성도 나아지지 않습니다.

요컨대 상태를 명시적으로 전달해 코드를 함수형으로 만드는 것만으로는 표현력(#1)과 성능(#5, #6) 목표를 달성할 수 없습니다.

앞의 두 모델에 공통된 핵심 문제는 순서 제약이 너무 많다는 것입니다. 순차적 의존성을 줄이기 위해 우리는 **함수형 [분할 가능](https://dl.acm.org/doi/10.1145/2503778.2503784) PRNG를** 사용합니다. 분할은 PRNG가 갖춰야 할 일반적인 성질을 유지하면서 새로운 PRNG 상태를 두 개의 PRNG 상태로 '포크'하는 메커니즘입니다(새로 만들어진 두 스트림은 계산상 병렬화할 수 있고 독립적인 난수 값을 생성합니다. 즉 [멀티스트림(multistream)](https://thesalmons.org/john/random123/papers/random123sc11.pdf)처럼 동작합니다).

```python
def foo(rng_1):
   rng_2, rng_3 = split(rng_1, 2)
   return bar(rng_2) + baz(rng_3)

def bar(x, rng):
  return rand(rng, (3, 4))

def baz(x, rng):
  return rand(rng, (3, 4))

def main():
  foo(RandomState(0))
```

몇 가지 눈여겨볼 점은 다음과 같습니다:

1. bar() 호출과 baz() 호출 사이에 순차적 의존성이 없으므로 결과 값에 영향을 주지 않고 어떤 순서로든 평가할 수 있습니다. 이로써 남은 성능 목표(#5, #6)가 해결됩니다.
2. 함수가 갱신된 PRNG를 반환할 필요가 없고, 기존 PRNG 상태에 영향을 주지 않으면서 난수 서브루틴을 간단히 호출할 수 있습니다. 따라서 앞의 함수형 모델보다 표현력(#1)이 좋아집니다.

예제에는 드러나지 않지만, (2)를 선택한 결과로 PRNG 상태를 진행시키는 유일한 방법은 split()을 호출하는 것입니다. 즉, (1)을 달성하는 방법은 두 가지이며, 위 예제처럼 사용자 프로그램에 split()을 명시적으로 호출하는 부담을 지우느냐, 아니면 상태를 명시적으로 전달하는 부담을 지우느냐가 다릅니다. 우리는 전자, 즉 명시적으로 분할하는 방식을 선호합니다. 이 방식을 사용하면 명시적으로 전달하는 방식도 쉽게 구현할 수 있기 때문입니다.

## 설계

[Parallel random numbers: as easy as 1, 2, 3](https://thesalmons.org/john/random123/papers/random123sc11.pdf)에 설명된 *카운터 기반 PRNG* 설계, 그중에서도 Threefry 해시 함수를 사용할 수 있습니다. 카운터는 효율적인 벡터화를 위해 사용합니다. 주어진 키에 대해 정수 범위 [k + 1, …, k + sample_size]에 해시 함수를 매핑하면 값의 배열을 벡터화된 방식으로 생성할 수 있습니다. 그리고 키를 해시 함수와 함께 사용해 [분할 가능 PRNG](https://dl.acm.org/doi/10.1145/2503778.2503784)를 구현합니다. 즉, 분할은 기존 키 하나에서 새로운 키 두 개를 생성하는 방법입니다.

```haskell
type Sample = Int256
type Key = Sample  -- important identification for splitting
type Count = Int32

hash :: Key -> Count -> Int256  -- output type equal to Key and Sample

split :: Key -> (Key, Key)
split key = (hash key 0, hash key 1)

draw_samples :: Key -> Int -> [Sample]
draw_samples key n = map (hash key) [1..n]
```

놀랍게도 샘플을 뽑는 일은 분할과 매우 비슷합니다! 핵심은 출력 타입의 차이입니다(두 타입을 동일시하기는 하지만). 한쪽에서는 그 값을 원하는 난수 샘플을 만드는 데 사용하고(예: 난수 비트를 정규 분포 난수를 나타내는 Float으로 변환), 다른 쪽에서는 그 값을 추가 해싱을 위한 키로 사용합니다.

해시 함수의 인자인 Key 타입과 Count 타입은 비대칭적입니다. 후자는 정숫값만 증가시키면 되므로 임의의 양만큼 진행시키는 일이 간단하고 계산 비용도 적지만, 전자는 해싱으로만 진행시킬 수 있습니다. 그래서 벡터화에는 카운트 인자를 사용합니다.

## 좀 더 현실적인 사용자 프로그램 예제

각 스텝에 PRNG가 필요한 경우(예를 들어 드롭아웃이나 VAE 학습) 호스트에서 실행되는 학습 루프는 다음과 같은 모습일 것입니다:

```python
rng = lax.rng.new_rng()
for i in xrange(num_steps):
  rng, rng_input = lax.rng.split(rng)
  params = compiled_update(rng_input, params, next(batches))
```

사용자에게 rng를 명시적으로 분할하는 부담을 지우기는 하지만, 코드에서 rng를 반환할 필요는 전혀 없다는 점에 주목하세요.

다음은 신경망 빌더 라이브러리인 stax에서 이 PRNG 모델을 사용해 드롭아웃을 구현하는 방법입니다:

```python
def Dropout(rate, mode='train'):
  def init_fun(input_shape):
    return input_shape, ()
  def apply_fun(rng, params, inputs):
    if mode == 'train':
      keep = lax.random.bernoulli(rng, rate, inputs.shape)
      return np.where(keep, inputs / rate, 0)
    else:
      return inputs
  return init_fun, apply_fun
```

여기서 rng 값은 특별한 객체가 아니라 그저 해시에 사용되는 키입니다. rng 인자는 모든 apply_fun에 전달되므로, 직렬 및 병렬 결합자(combinator)에서 분할을 사용해 처리해야 합니다:

```python
def serial(*layers):
  init_funs, apply_funs = zip(*layers)
  def init_fun(input_shape):
    ...
  def apply_fun(rng, params, inputs):
    rngs = split(rng, len(layers))
    for rng, param, apply_fun in zip(rngs, params, apply_funs):
      inputs = apply_fun(rng, param, inputs)
    return inputs
  return init_fun, apply_fun

def parallel(*layers):
  init_funs, apply_funs = zip(*layers)
  def init_fun(input_shape):
    ...
  def apply_fun(rng, params, inputs):
    rngs = split(rng, len(layers))
    return [f(r, p, x) for f, r, p, x in zip(apply_funs, rngs, params, inputs)]
  return init_fun, apply_fun
```

여기서는 여러 개의 사본을 만들 수 있도록 split을 간단히 확장한 버전을 사용합니다.

## 절충점과 대안

1. 장치의 하드웨어 PRNG는 활용하지 않습니다.
   - 현재 모든 백엔드에서 하드웨어 PRNG의 상태를 충분히 제어할 수 있는 것은 아닙니다.
   - 설령 제어할 수 있더라도 백엔드에 종속적이며, 결정론적 순서와 그에 따른 재현성을 보장하려면 난수 호출 사이에 순차적 의존성을 도입해야 할 수도 있습니다.
   - 소프트웨어 PRNG가 병목이 될 만한 워크로드는 알려진 바가 없습니다.
   - 다른 요건(엄격한 재현성 등)을 포기하더라도 하드웨어 PRNG를 쓰고 싶은 사용자를 위해, 이에 접근할 수 있는 별도의 API를 제공하는 방안을 고려할 수 있습니다.
2. 한 번의 호출로 난수 배열을 만들 때와, 평탄화된 배열을 난수 원소 하나씩 만들 때 같은 값이 나온다는 순차적 동등성 보장을 포기합니다.
   - 이 성질은 (우선순위가 높은) 벡터화와 양립하기 어려울 가능성이 높습니다.
   - 이 성질이 중요한 사용자나 사례는 알려진 바가 없습니다.
   - 사용자가 이 API 위에 계층을 하나 작성해 이 보장을 제공할 수도 있습니다.
3. `numpy.random` API를 정확히 따를 수는 없습니다.
