# 복제를 유발하는 집합 연산의 효율적인 전치
*mattjj@*, *dougalm@*

*2023년 8월*

## 동기

특정 집합 연산(collective)이 들어 있는 `shmap`을 자동으로 전치할 때 효율성 문제가 있습니다. 이 문제는 `psum`과 `all_gather`에서, 구체적으로는 집합 연산의 출력이 매핑되지 않은 출력으로 호출자에게 반환될 때 발생합니다. 게다가 이는 예외적인 상황이 아닙니다. 예를 들어 `psum`으로 전체 손실을 계산하는, `shmap` 기반 배치 데이터 병렬 신경망 손실 함수에 `grad`를 적용할 때 발생합니다.

이 문제는 한동안 알려져 있었습니다. `pmap`에도 비슷한 문제가 있지만, `grad`를 `pmap` 바깥이 아니라 안쪽에 두는 방식으로 우회해 왔습니다. 완성되지 못한 이름 있는 aval(avals-with-names) 작업의 주요 목표 중 하나가 바로 이 전치 효율성 문제의 한 형태를 해결하는 것이었습니다. 이 문서는 그 아이디어를 바탕으로 하되, 더 많은 경우를 다루고 훨씬 쉽게 반영할 수 있도록 이를 확장하고 수정합니다. 실제로 여기서 제안하는 해결책은 `shmap` 구현에만 영향을 줍니다. 시스템의 나머지 부분은 (아직은) 바꿀 필요가 없습니다.

이 문서의 주된 목적은 이 전치 효율성 문제를 정의하고, 쉽게 반영할 수 있는 해결책을 제안하는 것입니다.

이 문서는 다음을 다루지 않습니다:
* 배열의 논리적 축 이름(여기서 축 이름은 `shmap`과 원조 `pmap`에서 쓰는 것뿐입니다)
* 자동 미분 의미론의 변경(모든 수치와 오류 발생 여부는 그대로이며, 더 효율적으로 만들 뿐입니다)
* 사용자 코드가 새로운 정보를 들여다볼 수 있게 하는 것, 또는 사용자 코드에 어떤 식으로든 영향을 주는 것

## 문제: `psum`이나 `all_gather`의 효율적인 전치는 코탄젠트가 장치 간에 변동하지 않는지에 달려 있습니다

다음은 파라미터를 복제하는 배치 데이터 병렬 손실 함수를 본뜬, 어느 정도 현실적인 예제입니다:

```python
devices = jax.devices()  # 장치 8개

@partial(shmap, mesh=Mesh(devices, ('batch',)),
         in_specs=(P(None, None), P('batch', None)),
         out_specs=P())
def loss(params, batch):
  inputs, targets = batch
  predictions = predict(params, inputs)
  local_loss = jnp.mean(jnp.sum(predictions - targets, -1))
  global_loss = lax.pmean(local_loss, 'batch'))
  return global_loss
```

매핑되지 않은 출력을 나타내는 `out_specs=P()`에 주목하세요. 매핑되지 않은 출력이라는 개념이 익숙하지 않다면 이 문서 맨 아래의 부록을 참고하세요.

`loss` 예제의 세부 사항은 대부분 중요하지 않습니다. 여기서 중요한 것은 마지막에 `psum`(정확히는 `pmean = lambda x, name: psum(x, name) / psum(1, name)`)을 적용한다는 점뿐입니다. 그래서 핵심만 추리면 다음과 같습니다:

```python
# 예제 1: psum과 매핑되지 않은 출력이 있어 전치가 비효율적인 shmap
f1 = shmap(lambda x: psum(g(x), 'i'),
           in_specs=P('i'), out_specs=P())
```

`mesh` 인자를 생략하여 표기도 단순화했습니다. 이어지는 예제에서는 문맥에서 이를 추론할 수 있습니다.

전치는 어떤 모습일까요? 함수의 전치를 `t`로 쓰면, 아래의 `¿f1_transpose?` 함수를 적용하여 임의의 `ybar`에 대해 `t(f1)(ybar)`를 효율적으로 평가할 수 있습니다:

```python
# 예제 1의 효율적인 "전치" (하지만 이것을 다시 전치하지는 마세요!)
¿f1_transpose? = shmap(t(g), in_specs=P(), out_specs=P('i'))
```

하지만 현재 t(f1)로 얻는 전치는 이것이 아닙니다.

현재의 전치 방법은 대략 `in_specs`와 `out_specs`를 맞바꾸고, 매핑되지 않은 출력에 대해 나눗셈으로 스케일을 조정하고, 본문을 전치하는 것입니다. `psum`은 (all-reduce 합으로서) 자기 자신이 전치이므로, 결국 다음과 같은 전치가 만들어집니다:

```python
# 현재 예제 1에서 얻는 전치 (다시 전치해도 괜찮습니다)
t(f1) = shmap(lambda ybar: t(g)(psum(ybar / 8, 'i')),
              in_specs=P(), out_specs=P('i'))
```

이 전치는 수치는 올바르지만 낭비가 있습니다. 전치의 `in_specs=P()`로부터 `ybar`가 모든 함수 인스턴스에서 같은 값을 갖는다는 것, 즉 `i`라는 이름의 메시 축을 따라 놓인 장치들 사이에서 그 값이 변동하지 않는다는 것을 정적으로 알 수 있습니다. 그런데도 여기에 `psum`을 적용합니다! 단지 각 장치의 값에 8을 곱하려고 비용이 큰 통신을 사용하는 셈입니다. (여기서 8은 축 i의 크기입니다. 8로 나누는 것은 원래 함수의 `out_specs=P()`에서 비롯되며, 이 나눗셈과 자명한 `psum`은 사실상 서로 상쇄됩니다.)

무엇이 잘못된 걸까요? `f1`의 매핑되지 않은 출력에 대응하는 코탄젠트 `ybar`가 장치 간에 변동하지 않는다고 보장된다는 사실을 활용하지 않고 있습니다. `psum`의 전치는 자신이 가진 로컬 정보만으로는 이를 확신할 수 없기 때문에, 마치 변동하는 값인 것처럼 방어적으로 `psum`을 적용하고 있는 것입니다. `f2`를 첫 번째 인자에 대해 전치할 때처럼 `psum`이 꼭 필요한 경우도 있습니다:

```python
# 예제 2: psum과 *매핑된* 출력이 있어 전치가 효율적인 shmap
f2 = shmap(lambda x, y: psum(g(x), 'i') * y,
          in_specs=(P('i'), P('i')), out_specs=P('i'))

# 현재 예제 2에서 얻는 전치는 효율적입니다
t(f2, 0) = shmap(lambda y, zbar: t(g)(psum(zbar * y, 'i')),
                in_specs=(P('i'), P('i')), out_specs=P('i'))
```

직관적으로 말해, 전치 메커니즘이 예제 1과 예제 2의 차이를 구별할 수 있다면 가능한 곳에서 psum과 나눗셈을 피해 더 나은 결과를 얻을 수 있습니다.

비효율적인 예제는 이보다 더 작을 수도 있습니다. 다음과 같은 저주받은 항등 함수를 전치한다고 해 봅시다:

```python
# 예제 3: 저주받은 항등 함수
cursed_identity = shmap(lambda x: x, P(), P())

# 현재는 이렇게 비효율적인 전치를 얻습니다
t(cursed_identity) = shmap(lambda x: psum(x / 8, 'i'), P(), P())
t(t(cursed_identity)) = shmap(lambda x: psum(psum(x / 8 / 8, 'i'), 'i')), P(), P())
...
```

전치할수록 점점 더 커집니다. 이렇게 민망할 수가!

`psum`만 범인인 것도 아닙니다. `all_gather`에서도 비슷한 일이 벌어집니다:

```python
# 예제 4: 매핑되지 않은 출력으로 가는 all_gather
f4 = shmap(lambda x: all_gather(x, 'i'), P('i'), P())

# 현재는 이렇게 비효율적인 전치를 얻습니다
t(f4) = shmap(lambda ybar: psum_scatter(ybar / 8, 'i'), P(), P('i'))
```

이 프로그램은 조금 인위적입니다. 본문에서 `all_gather`를 건너뛰고 그냥 `out_specs=P('i')`로 결과를 모으면 될 텐데, 왜 `all_gather`를 하고 그 결과를 매핑되지 않은 출력으로 내보낼까요? 하지만 억지로 만든 예제라 해도, 불필요하게 통신을 수행하는 전치를(통신이 필요 없는 슬라이스만 수행해도 되었습니다) 보여 준다는 점에서는 `psum`의 예제 1과 비슷합니다.

또한 `psum` 예제와 마찬가지로, 방어적인 `psum_scatter`가 꼭 필요한 경우도 있습니다:

```python
# 예제 5: 매핑된 출력으로 가는 all_gather
f5 = shmap(lambda x, y: all_gather(x, 'i') * y,
           in_specs=(P('i'), P('i')), out_specs=P('i'))

# 현재는 이렇게 효율적인 전치를 얻습니다
t(f5, 0) = shmap(lambda y, zbar: psum_scatter(zbar * y, 'i'),
                 in_specs=(P('i'), P('i')), out_specs=P('i'))
```

그렇다면 이런 비효율적인 전치를 어떻게 피할 수 있을까요?

## 해결책

두 가지 해결책을 생각해 볼 수 있습니다. 둘은 서로 배타적이지 않습니다. 하지만 (스포일러 주의) 두 번째가 더 낫고, 그것만으로 충분합니다.

### 부분적인 해결책 "P-sum": `out_specs`에 `psum`을 표현하는 기능 추가하기

이 해결책은 프로그램을 작성하는 어색한 방법만 제공할 것이므로 약간은 허수아비에 가깝습니다. 게다가 모든 것을 고쳐 주지도 않습니다! 하지만 더 완전한 해결책의 동기를 보여 주기 위해서라도 살펴볼 가치가 있습니다.

위의 예제 4가 인위적인 이유는 본문에서 `all_gather`를 하는 대신 그냥 `out_specs`를 사용할 수 있었기 때문입니다:

```python
# 다시 예제 4
f4 = shmap(lambda x: all_gather(x, 'i'), P('i'), P())

# 그냥 이렇게 쓰면 되지 않았을까요?
f4_better = shmap(lambda x: x, P('i'), P('i'))
```

전치 문제는 본문의 집합 연산에서 발생하므로, `f4_better` 버전에는 전치 문제가 전혀 없습니다.

비슷하게, 합산을 표현할 수 있도록 `out_specs`를 확장하면 예제 1을 고칠 수 있습니다:

```python
# 다시 예제 1
f1 = shmap(lambda x: psum(g(x), 'i'),
           in_specs=P('i'), out_specs=P())

# 출력 합을 이렇게 쓸 수 있다면 어떨까요?
f1_better = shmap(g, in_specs=P('i'), out_specs=P(sum='i'))  # sum='i'는 그 축에 걸친 합을 뜻합니다

# 그러면 다음과 같이 전치할 수 있습니다:
t(f1_better) = shmap(t(g), in_specs=P(), out_specs=P('i'))
t(t(f1_better)) = shmap(t(t(g)), in_specs=P('i'), P(sum='i'))
```

이처럼 `out_specs`에 내장된 `psum`을 제공하면 예제 1의 전치 문제가 해결됩니다. 하지만 예제 3의 저주받은 항등 함수의 전치는 완전히 고쳐지지 않습니다:

```python
# 다시 예제 3
cursed_identity = shmap(lambda x: x, P(), P())

# P-sum 부분 해결책을 사용하면 다음과 같이 전치됩니다:
t(cursed_identity) = shmap(lambda x: x / 8, P(), P(sum='i'))
t(t(cursed_identity)) = shmap(lambda x: x / 8, P(), P(sum='i'))
```

전치를 계속해도 프로그램이 더 이상 커지지 않으므로 나아지기는 했지만, 여전히 낭비되는 통신을 하고 있습니다.

### 완전한 해결책: 장치 변동 중간값과 장치 비변동 중간값을 정적으로 추적하고, 새로운 프리미티브 추가하기

이 해결책은 두 가지 요소로 이루어집니다:
1. 특정 메시 축에 걸쳐 값이 장치 비변동(device-invariant)임이 보장되는지, 장치 변동(device-varying)인지 추적합니다.
2. 새로운 `pbroadcast` 프리미티브를 도입해 `psum`을 두 단계 과정으로 분해하고, `all_gather`와 그 전치를 위한 새로운 프리미티브를 도입합니다.

본질적으로 장치 비변동과 장치 변동 정보를 추적하는 것은 타입 수준의 문제입니다. 하지만 첫 구현을 빠르게 진행하기 위해, 이 정보를 추상 값이나 jaxpr 타입에 문자 그대로 추가할 필요는 없습니다. 구현을 다루기 전에 먼저 타입을 사용해 아이디어를 소개하겠습니다.

사용자 API를 편리하고 하위 호환되게 만드는 방법도 뒤에서 논의합니다. 하지만 우선은 아이디어를 소개하기 위해 편의성은 무시하고, 가능한 한 명시적으로 코드를 작성하겠습니다.

#### aval에서 장치 비변동성 추적하기 (일명 avals-with-names의 부활)

`shmap` 본문에 있는 일부 중간 변수의 값은 메시 축을 따라 변동하지 않는다고 보장되며, 때로는 정적 정보만으로 이를 알 수 있습니다. 변동하지 않는다는 것은 메시 축을 따라 놓인 함수 인스턴스들(그리고 이에 대응하는 장치들)이 모두 같은 값으로 계산하고 있어야 한다는 뜻입니다. 이런 값을 장치 비변동이라고 부르겠습니다. 장치 비변동이 아닌 값은 장치 변동이라고 부르겠지만, 실제로는 타입 시스템의 관점에서 장치 간에 변동할 가능성이 있다는 뜻입니다.

장치 변동 여부를 타입에 나타내기 위해 배열의 타입 문법을 확장합니다. `x:f32[3,4]{i}`와 같이 쓰면 `x`가 메시 축 `i`를 따라 (잠재적으로) 장치 변동임을 나타냅니다(그리고 `shmap`의 다른 모든 메시 축에 걸쳐서는 장치 비변동입니다). 더 일반적으로, 배열 타입 문법은 다음과 비슷하다고 하겠습니다.

```
shaped_array ::= <dtype>[<int_literal>, ...]<device_variance_type>
device_variance_type ::= {<axis_name>, ...}
```

장치 변동 타입을 처리하도록 타입 규칙도 갱신합니다:
* 집합 연산이 아닌 1차 프리미티브의 경우
  - 인자가 여러 개인 프리미티브에서는 형태(shape)가 같아야 하는 곳에서 피연산자의 장치 변동 타입도 같아야 합니다. 예를 들어 `mul x:f32[s1]{r1} y:f32[s2][r2]`에는 `s1 == s2`뿐 아니라 `r1 == r2`도 필요합니다.
  - 출력의 장치 변동 타입은 피연산자와 같아야 합니다.
* 고차 프리미티브의 경우
  - 장치 변동 타입을 포함한 모든 타입 변수를 인스턴스화하기만 하면 됩니다(그리고 타입이 같은지 검사할 때 장치 변동 타입이 같은지도 검사합니다).
  - (`cond`의 분기 등에 대해 타입 추론을 수행할 때는 장치 변동 타입에 있는 축 이름 집합의 합집합을 취합니다.)
* 1차 집합 연산의 경우
  - 집합 연산은 (축 이름 매개변수에 대응하는 메시 축을 따라) 장치 변동 입력이나 장치 비변동 입력 중 하나를 받을 수 있습니다. 장치 변동 피연산자를 받는 집합 연산에 장치 비변동 피연산자를 전달하거나 그 반대로 하면 오류입니다.
  - 집합 연산은 장치 변동 출력이나 장치 비변동 출력 중 하나를 만들 수 있습니다.
  - 아래 표를 참고하세요.
부수적인 이점으로, 이 타입 검사를 구현하는 로직은 `shmap` 본문 함수가 매핑되지 않은 `out_specs`와 호환되는지 확인하는 `shmap`의 "정적 분석" 검사를 포괄할 수 있습니다.

다음은 집합 연산 프리미티브의 장치 변동 타입을 요약한 표입니다:

| 이름 | 장치 변동 타입 | 예 | 로우어링되는 HLO | 전치 |
| ---  |         ---          |   ---   |     ---       |    ---    |
| `psum2` | `Varying -> Invariant` | `y:f32[3]{j} = psum(x:f32[3]{i,j}, axis='i')` | `AllReduceSum` (통신) | `pbroadcast` |
| `pbroadcast` | `Invariant -> Varying` | `y:f32[3]{i} = pbroadcast(x:f32[3], 'i')` | no-op (통신 없음) | `psum` |
| `all_to_all` | `Varying -> Varying` | `y:f32[16]{i} = all_to_all(x:f32[16]{i}, 'i', 0, 0)` `AllToAll` (통신) | `all_to_all` |
| `axis_index` | `() -> Varying` | `idx:i32[]{i} = axis_index('i')` | `ReplicaId`와 약간의 산술 연산 (통신 없음) | 해당 없음 |
| `psum_scatter` | `Varying -> Varying` | `y:f32[2]{i} = psum_scatter(x:f32[16]{i}, 'i')` | `ReduceScatterSum` (통신) | `all_gather` |
| `all_gather` | `Varying -> Varying` | `y:f32[16]{i} = all_gather(x:f32[2]{i}, 'i')` | `AllGather` (통신) | `psum_scatter` |
| `pscatter` | `Invariant -> Varying` | `y:f32[2]{i} = pscatter(x:f32[16], 'i')` | `lambda x: x[axis_index('i'), None]` (통신 없음) | `all_gather_invariant` |
| `all_gather_invariant` | `Varying -> Invariant` | `y:f32[16] = all_gather_invariant(x:f32[2]{i}, 'i')` | `AllGather` (통신) | `pscatter` |


여기에는 몇 가지 놀라운 점이 있습니다!
* 다음과 같은 새로운 프리미티브를 도입했습니다.
  - `pbroadcast`: 흥미롭게도 no-op으로 로우어링(lowering)됩니다.
  - `all_gather_invariant`: `all_gather`와 같은 것으로 로우어링되지만 장치 변동 타입이 다릅니다(본질적으로 `all_gather`에는 `pbroadcast`가 융합되어 있지만 `all_gather_invariant`에는 그렇지 않습니다).
  - `pscatter`: `all_gather_invariant`의 쌍대(전치)입니다.
* all_gather의 결과는 장치 변동입니다.

직관적으로 `pbroadcast`를 도입하는 이유는 (타입 규칙이 성립하게 하는 것 외에도) `psum`이 물리적인 no-op으로 전치될 수 있게 하기 위해서입니다. `all_gather`의 결과가 장치 변동이어야 하는 이유는 이를 `psum_scatter`로 전치할 수 있게 하기 위해서입니다. 만약 결과를 장치 비변동으로 두면 그 뒤에 `pbroadcast`가 필요할 수 있고, 이 합성은 비효율적인 `psum`과 그 뒤를 잇는 슬라이싱 / `pscatter`로 전치됩니다. 그래서 대신 `pbroadcast`를 `all_gather`에 "융합"하여 `psum_scatter`로 효율적으로 전치되게 합니다. `all_gather_invariant`와 그 전치인 `pscatter`는 주로 완전성을 위해 제공합니다. 사용자에게 필요할 가능성은 낮습니다(이는 예제 4의 상황에 해당하며, `out_specs`를 사용해 쉽게 다르게 작성할 수 있습니다).

흥미롭게도 `psum`과 `pbroadcast`라는 전치 쌍은 사용자들이 `pmap`으로 LLM을 학습시키면서 도입한 `psum_idrev`와 `id_psumrev`에 해당합니다.

#### 이 시스템이 비효율적인 전치 예제를 해결하는 방법

동기를 설명할 때 사용한 단순화된 예제를 다시 살펴봅시다:

```python
# 다시 예제 1
f1 = shmap(lambda x: psum(g(x), 'i'),
           in_specs=P('i'), out_specs=P())

# 중간값의 장치 변동 타입을 표시한 예제 1
@partial(shmap, in_specs=P('i'), out_specs=P())
def f1(x: f32[3,4]{i}):
  w:f32[]{i} = g(x)
  y:f32[]{} = psum(w, 'i')
  return y
```

이 새로운 규칙을 적용하면 전치는 다음과 같습니다:

```python
# 장치 변동 타입을 사용한 예제 1의 전치 (얼마든지 다시 전치하세요!)
t(f1) = shmap(lambda ybar: t(g)(pbroadcast(ybar, 'i')),
              in_specs=P(), out_specs=P('i'))

# 중간값의 장치 변동 타입을 표시한 예제 1의 전치
@partial(shmap, in_specs=P('i'), out_specs=P())
def f1_transpose(ybar: f32[]):
  wbar:f32[]{i} = pbroadcast(ybar, 'i')
  xbar:f32[3,4]{i} = transpose(g)(wbar)
  return xbar
```

여기서 `pbroadcast` 적용을 평가하는 데는 통신도 FLOP도 전혀 들지 않습니다. no-op이기 때문입니다. 전치를 계속해도 본문의 크기가 커지지 않는다는 점에 주목하세요. 실제로 `t(t(f1)) == f1`입니다. 효율성을 달성했습니다!

필요한 곳에 `pbroadcast`를 넣어 타입 검사를 통과하게만 하면 다른 예제들도 망가지지 않습니다:

```python
# 명시적인 pbroadcast로 다시 쓴 예제 2
f2 = shmap(lambda x, y: pbroadcast(psum(g(x), 'i'), 'i') * y,
           in_specs=(P('i'), P('i')), out_specs=P('i'))

# 장치 변동 타입을 사용한 예제 2의 전치
t(f2, 0) = shmap(lambda y, zbar: t(g)(pbroadcast(psum(zbar * y, 'i'), 'i')),
                 in_specs=(P('i'), P('i')), out_specs=P('i'))


# 다시 예제 3
cursed_identity = shmap(lambda x: x, P(), P())
# 여기서 본문은 `f32[...] -> f32[...]`, 즉 장치 변동 타입이 없습니다.

# 장치 변동 타입을 사용한 예제 3의 전치
t(cursed_identity) = shmap(lambda x: x, P(), P())
t(t(cursed_identity)) = shmap(lambda x: x, P(), P())
```

직관적으로 보면, 예제 1에는 이제 "원래 psum의 절반"만 있고, 예제 2에는 두 "절반"이 모두 있습니다. 예제 3의 본문에는 어떤 연산도 전혀 필요하지 않습니다.

`all_gather` 예제의 경우, 예제 4가 효율적으로 전치되려면 `all_reduce_invariant`를 사용해야 합니다(다만 본문의 집합 연산 대신 `out_specs`를 사용하는 편이 더 낫습니다):

```python
# 명시적인 all_reduce_invariant로 다시 쓴 예제 4
f4 = shmap(lambda x: all_gather_invariant(x, 'i'), P('i'), P())

# 중간값의 장치 변동 타입을 표시한 예제 4
@partial(shmap, P('i'), P())
def f4(x:f32[1]{i}):
  y:f32[8]{} = all_gather_invariant(x, 'i')
  return y

# 중간값의 장치 변동 타입을 표시한 예제 4의 전치
@partial(shmap, in_specs=P(), out_specs=P('i'))
def f4_transpose(ybar:f32[8]):
  xbar:f32[1]{i} = pscatter(ybar, 'i')
  return xbar
```

예제 5의 경우, 장치 변동 `all_gather`를 사용하면 원하는 대로 동작합니다:

```python
# 중간값의 장치 변동 타입을 표시한 예제 5
@partial(shmap, in_specs=(P('i'), P('i')), out_specs=P('i'))
def f5(x:f32[1]{i}, y:f32[8]{i}):
  z:f32[8]{i} = all_gather(x, 'i')
  w:f32[8]{i} = z * y
  return w

# 첫 번째 인자에 대한 전치
@partial(shmap, in_specs=(P('i'), P('i')), out_specs=P('i'))
def f5_transpose(y:f32[8]{i}, wbar:f32[8]{i}):
  zbar:f32[8]{i} = wbar * y
  xbar:f32[1]{i} = psum_scatter(zbar, 'i')
  return xbar
```

### 사용자에게 편리하고 하위 호환되는 API를 만드는 방법

하지만 어떤 사용자가 `pbroadcast`를 직접 쓰고 싶어 할까요? 그리고 매핑되지 않은 출력으로 이어지지 않는 `psum`이 들어 있는 수많은 기존 사용자 코드를 깨뜨리고 싶은 개발자가 어디 있을까요? 저는 아닙니다!

대신 `pbroadcast`를 자동으로 삽입할 수 있습니다. 이는 `jax.numpy` 계층에서 이항 연산자의 랭크 불일치 오류를 피하려고 브로드캐스트를 삽입하는 자동 랭크 승격과 조금 비슷합니다. 하지만 형태 튜플을 다룰 필요가 없으므로 훨씬 간단합니다. 일반적인 규칙은 이렇습니다. 피연산자들의 장치 변동 타입이 서로 다른 다인자 연산을 만날 때마다, 피연산자들의 장치 변동 타입에 있는 축 이름 집합의 합집합을 구하고, `pbroadcast`를 삽입해 각 피연산자를 그 결과 장치 변동 타입으로 끌어올립니다.

필요하기 직전에 `pbroadcast`를 자동으로 삽입하면 같은 피연산자에 같은 `pbroadcast`를 여러 번 적용하여 공통 부분식이 생길 수 있습니다. 이를 전치하면 합의 `psum`이 아니라 `psum`들의 합이 될 수 있습니다. 이런 부분은 컴파일러가 적절히 정리해 줄 것으로 기대합니다. 문제가 된다면 `pbroadcast` 삽입 패스에 간단한 메모이제이션을 추가할 수 있습니다.

사용자 API의 `all_gather`는 기본적으로 (`all_gather_invariant_p`가 아니라) `all_gather_p`를 뜻하게 됩니다. 이는 일반적인 경우를 다루며, `pbroadcast`를 삽입할 필요가 없다는 뜻입니다.

이러한 `pbroadcast` 자동 삽입을 비활성화하는 옵션을 `shmap`에 제공할 수 있으며, 이 경우 타입이 올바른지 확인하는 일은 사용자의 몫입니다. 역방향 패스에서 `psum`이 어디에서 일어나는지 명시적으로 드러내고 싶은 사람에게는 이런 명시적인 옵션이 매력적일 수 있습니다.

### 해결책을 구현하는 방법

구현을 가볍게 만드는 핵심은 **이 타입들을 aval이나 jaxpr에 추가하지 않는다**는 것입니다. 적어도 처음에는 그렇습니다. 추가하려면 JAX의 나머지 부분도 갱신해야 하므로 비용이 클 수 있습니다. 예를 들어 aval과 jaxpr을 사용하는 모든 코드가 새로운 타입을 처리해야 할 수도 있습니다. 같은 함정에 또 빠지지는 않을 겁니다!

대신 현재의 "`out_specs`에 대한 복제 검사" 메커니즘이 `shmap` 내부에 있는 것처럼, 이 확장된 타입을 `shmap` 내부의 메타데이터로 유지합니다. 실제로 이 해결책은 기존 메커니즘을 비교적 조금 확장하는 정도입니다. 기존 메커니즘은 이미 같은 정보를 추적하고 있었고, 이제 `pbroadcast`만 추가하는 것입니다.

`pbroadcast` 삽입을 수행할 위치에는 적어도 두 가지 선택지가 있습니다:
1. 전치 직전, 전치할 계산의 jaxpr이 있는 전치 규칙 안에서 수행합니다.
2. 현재의 "`out_specs`에 대한 복제 검사" 메커니즘처럼, 즉시 실행되든 스테이징되든 모든 `shmap` 본문에서 수행합니다.
전자는 jaxpr인 경우와 선형 프리미티브만 처리하면 되므로 결국 더 쉬울 수 있습니다. 하지만 이 구현이 기존 복제 검사 로직을 엄밀히 수정하고 확장한 것이 되도록, 먼저 후자를 시도해 볼 것입니다.

## 부록: 매핑되지 않은 입력과 출력이 있는 맵의 정의와 동기

구체적으로 설명하기 위해 주로 `shmap`에 초점을 맞추겠지만, 같은 아이디어가 `pmap` 등에도 적용되며 아마 `xmap`에도 적용될 것입니다.

`in_specs`의 대응하는 항목이 어떤 메시 축의 이름을 언급하지 않으면, 그 인자/입력은 해당 메시 축을 따라 *매핑되지 않은* 것입니다. 논리적으로는 그 메시 축을 따라 놓인 각 함수 인스턴스가 인자로 같은 값을 받는다는 뜻입니다. 호출자의 관점에서 각 피연산자는 매핑된 메시 축에 따라 잘리며, 매핑되지 않은 메시 축에 대해서는 잘리지 않습니다.

`out_specs`의 대응하는 항목이 어떤 메시 축의 이름을 언급하지 않으면, 그 출력은 해당 메시 축을 따라 *매핑되지 않은* 것입니다. 논리적으로는 그 메시 축을 따라 놓인 각 함수 인스턴스가 같은 값을 반환해야 한다는 뜻입니다. 호출자의 관점에서 `shmap`의 각 결과는 출력이 매핑된 축을 따라 모든 함수 인스턴스의 반환값을 이어 붙여 만들어지며, 출력이 매핑되지 않은 메시 축에 대해서는 값의 복사본 하나만 사용됩니다.

매핑되지 않은 입력과 출력의 예는 [`shmap` JEP](https://docs.jax.dev/en/latest/jep/14273-shard-map.html)를 참고하세요. 비교하자면 `vmap`에서는 (`int` 대신) `None`인 `in_axes` / `out_axes`를 사용해 매핑되지 않은 입력/출력을 나타냅니다.

`shmap`에서 매핑되지 않은 입력과 출력이 좋은 이유는 다음과 같습니다:
* **`pjit`과 같은 표현력.** `pjit`이 할 수 있는 일은 탈출구인 `shmap`도 할 수 있어야 합니다. 그렇지 않으면 부족한 탈출구가 될 것입니다! `shmap`에 매핑되지 않은 출력이 없다면 `pjit`과 같은 배치 병렬 손실 함수 계산을 표현할 수 없습니다.
* **클로저로 캡처한 입력.** 클로저로 캡처한 입력은 본질적으로 매핑되지 않은 입력에 해당하며, 그리고...
* **전치에 대해 닫혀 있음.** 매핑되지 않은 입력이 있다면, 매핑되지 않은 출력으로 전치할 수 있는 것이 자연스럽습니다.

따라서 매핑되지 않은 출력은 정석적이면서도 유용합니다!
