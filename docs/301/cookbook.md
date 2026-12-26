---
jupytext:
  formats: md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

(jax-301-cookbook)=
# 자동 미분 쿡북: JVP와 VJP

<!--* freshness: { reviewed: '2026-07-16' } *-->

JAX는 꽤 범용적인 자동 미분 시스템을 갖추고 있습니다. 이 문서에서는 각자의 작업에 골라 쓸 수 있는 유용한 자동 미분 아이디어를 잔뜩 살펴봅니다. `jax.grad`의 기초(`argnums`, 컨테이너에 대한 미분, `value_and_grad`, 유한 차분으로 도함수 검사하기)는 101 문서({ref}`jax-101-transformations`)에서 다루므로, 여기서는 한 단계 위에서 시작합니다. 헤시안-벡터 곱, 전체 야코비안, 이 모든 것의 밑바탕인 `jvp`/`vjp`의 원리, 그리고 복소수 미분을 다룹니다.

```{code-cell}
import jax.numpy as jnp
from jax import grad, jit, vmap
from jax import random

key = random.key(0)
```

## 준비: 계속 사용할 예제

이 문서 전체에서 101 문서와 같은 로지스틱 회귀 모델을 예제로 사용합니다:

```{code-cell}
def sigmoid(x):
    return 0.5 * (jnp.tanh(x / 2) + 1)

# 레이블이 참일 확률을 출력합니다.
def predict(W, b, inputs):
    return sigmoid(jnp.dot(inputs, W) + b)

# 간단한 데이터셋을 만듭니다.
inputs = jnp.array([[0.52, 1.12,  0.77],
                   [0.88, -1.08, 0.15],
                   [0.52, 0.06, -1.30],
                   [0.74, -2.49, 1.39]])
targets = jnp.array([True, True, False, True])

# 학습 손실은 학습 예제의 음의 로그 가능도입니다.
def loss(W, b):
    preds = predict(W, b, inputs)
    label_probs = preds * targets + (1 - preds) * (1 - targets)
    return -jnp.sum(jnp.log(label_probs))

# 모델 계수를 무작위로 초기화합니다
key, W_key, b_key = random.split(key, 3)
W = random.normal(W_key, (3,))
b = random.normal(b_key, ())
```

## `jacfwd`와 `jacrev`로 야코비안과 헤시안 구하기

+++

`jacfwd`와 `jacrev` 함수로 전체 야코비안 행렬을 계산할 수 있습니다:

```{code-cell}
from jax import jacfwd, jacrev

# 가중치 행렬에서 예측값으로 가는 함수만 분리합니다
f = lambda W: predict(W, b, inputs)

J = jacfwd(f)(W)
print("jacfwd result, with shape", J.shape)
print(J)

J = jacrev(f)(W)
print("jacrev result, with shape", J.shape)
print(J)
```

두 함수는 (기계 정밀도 수준의 오차를 제외하면) 같은 값을 계산하지만 구현이 다릅니다. `jacfwd`는 순방향 모드 자동 미분을 사용하므로 "세로로 긴" 야코비안 행렬(출력이 입력보다 많은 경우)에 더 효율적이고, `jacrev`는 역방향 모드를 사용하므로 "가로로 넓은" 야코비안 행렬(입력이 출력보다 많은 경우)에 더 효율적입니다. 정사각형에 가까운 행렬에서는 아마 `jacfwd`가 `jacrev`보다 조금 유리할 것입니다.

+++

`jacfwd`와 `jacrev`는 컨테이너 타입에도 사용할 수 있습니다:

```{code-cell}
def predict_dict(params, inputs):
    return predict(params['W'], params['b'], inputs)

J_dict = jacrev(predict_dict)({'W': W, 'b': b}, inputs)
for k, v in J_dict.items():
    print("Jacobian from {} to logits is".format(k))
    print(v)
```

순방향 모드와 역방향 모드에 대한 자세한 내용, 그리고 `jacfwd`와 `jacrev`를 최대한 효율적으로 구현하는 방법이 궁금하다면 계속 읽어 보세요!

+++

두 함수를 합성하면 밀집 헤시안 행렬을 계산할 수 있습니다:

```{code-cell}
def hessian(f):
    return jacfwd(jacrev(f))

H = hessian(f)(W)
print("hessian, with shape", H.shape)
print(H)
```

이 형태는 이치에 맞습니다. 함수 $f : \mathbb{R}^n \to \mathbb{R}^m$에서 시작하면, 점 $x \in \mathbb{R}^n$에서 다음과 같은 형태를 기대할 수 있습니다.

* $f(x) \in \mathbb{R}^m$, $x$에서 $f$의 값
* $\partial f(x) \in \mathbb{R}^{m \times n}$, $x$에서의 야코비안 행렬
* $\partial^2 f(x) \in \mathbb{R}^{m \times n \times n}$, $x$에서의 헤시안

그 이상의 도함수도 마찬가지입니다.

`hessian`을 구현할 때 `jacfwd(jacrev(f))`나 `jacrev(jacfwd(f))`, 또는 둘의 다른 어떤 합성을 써도 됩니다. 하지만 보통은 순방향-오버-역방향(forward-over-reverse)이 가장 효율적입니다. 안쪽 야코비안 계산에서는 (손실 함수 $f : \mathbb{R}^n \to \mathbb{R}$처럼) 야코비안이 가로로 넓은 함수를 미분하는 경우가 많고, 바깥쪽 야코비안 계산에서는 ($\nabla f : \mathbb{R}^n \to \mathbb{R}^n$이므로) 야코비안이 정사각형인 함수를 미분하는데, 바로 이때 순방향 모드가 유리하기 때문입니다.

+++

(jax-301-stopping-gradients)=
## 기울기 멈추기

때로는 자동 미분이 어떤 값을 상수로 취급하게 하고 싶을 수 있습니다. 순방향 패스에서는 평소처럼 사용하되, 그 값을 통해서는 도함수를 전파하지 않는 것입니다. `jax.lax.stop_gradient`가 바로 그 일을 합니다. 항등 함수이지만 도함수는 항상 0입니다.

대표적인 용도는 미분하려는 파라미터와 같은 파라미터로 만든 타깃에 맞춰 최적화하는 경우입니다. 예를 들어 강화 학습의 TD(0) 업데이트에서는 가치 함수의 타깃이 파라미터에 의존하지만, 올바르게 업데이트하려면 타깃을 상수로 취급해야 합니다:

```{code-cell}
from jax import lax

def value_fn(theta, state):
  return jnp.dot(theta, state)

def td_loss(theta, s_prev, r, s):
  v_prev = value_fn(theta, s_prev)
  target = r + value_fn(theta, s)
  return -0.5 * (lax.stop_gradient(target) - v_prev) ** 2

theta = jnp.array([0.1, -0.1, 0.])
s_prev, r, s = jnp.array([1., 2., -1.]), 1., jnp.array([2., 1., 0.])
print(grad(td_loss)(theta, s_prev, r, s))
```

`stop_gradient`가 없으면 기울기에 `target`을 통해 흐르는 두 번째 항이 포함되어 다른 (그리고 여기서는 원하지 않는) 알고리즘이 됩니다.

*스트레이트 스루 추정기*(straight-through estimator)도 대표적인 예입니다. 순방향 패스에서는 미분할 수 없는(또는 도함수가 0인) 함수를 적용하되, 미분할 때는 항등 함수인 것처럼 처리합니다. `stop_gradient`를 사용하는 잘 알려진 한 줄짜리 구현이 있습니다:

```{code-cell}
def straight_through_round(x):
  return x + lax.stop_gradient(jnp.round(x) - x)

print(straight_through_round(1.7))        # round처럼 반올림합니다
print(grad(straight_through_round)(1.7))  # 항등 함수처럼 미분됩니다
```

순방향 패스에서는 `x`끼리 상쇄되어 `round(x)`만 남습니다. 미분할 때는 `stop_gradient` 항이 0이 되므로 항등 함수의 도함수만 남습니다. (이런 커스텀 도함수 동작을 함수나 타입에 더 원칙적으로 부여하는 방법은 {doc}`custom-jvp-vjp`와 {ref}`jax-301-hijax-types`의 스트레이트 스루 예제를 참고하세요.)

+++

## 만들어지는 원리: 자동 미분의 두 가지 기초 함수

+++

(jax-301-jvp)=

### 야코비안-벡터 곱(JVP, 순방향 모드 자동 미분)

JAX에는 순방향 모드와 역방향 모드 자동 미분이 모두 효율적이고 범용적으로 구현되어 있습니다. 익숙한 `grad` 함수는 역방향 모드를 기반으로 하지만, 두 모드의 차이와 각각이 유용한 경우를 설명하려면 약간의 수학적 배경이 필요합니다.

#### 수학에서의 JVP

수학적으로, 함수 $f : \mathbb{R}^n \to \mathbb{R}^m$이 주어졌을 때 입력 점 $x \in \mathbb{R}^n$에서 계산한 $f$의 야코비안은 $\partial f(x)$로 표기하며, 흔히 다음과 같은 행렬로 생각합니다:

$\qquad \partial f(x) \in \mathbb{R}^{m \times n}$.

하지만 $\partial f(x)$를 선형 사상으로 볼 수도 있습니다. 이 사상은 점 $x$에서 $f$의 정의역의 접공간(이 역시 $\mathbb{R}^n$의 복사본입니다)을 점 $f(x)$에서 $f$의 공역의 접공간($\mathbb{R}^m$의 복사본)으로 보냅니다:

$\qquad \partial f(x) : \mathbb{R}^n \to \mathbb{R}^m$.

이 사상을 $x$에서 $f$의 [푸시포워드 사상(pushforward map)](https://en.wikipedia.org/wiki/Pushforward_(differential))이라고 합니다. 야코비안 행렬은 이 선형 사상을 표준 기저에서 나타낸 행렬일 뿐입니다.

특정한 입력 점 $x$ 하나로 고정하지 않으면, 함수 $\partial f$는 먼저 입력 점을 받아 그 점에서의 야코비안 선형 사상을 반환하는 함수로 볼 수 있습니다:

$\qquad \partial f : \mathbb{R}^n \to \mathbb{R}^n \to \mathbb{R}^m$.

특히 이를 언커링(uncurrying)하면, 입력 점 $x \in \mathbb{R}^n$과 탄젠트 벡터 $v \in \mathbb{R}^n$을 받아 $\mathbb{R}^m$의 출력 탄젠트 벡터를 돌려주는 함수가 됩니다. $(x, v)$ 쌍을 출력 탄젠트 벡터로 보내는 이 사상을 *야코비안-벡터 곱*이라 부르고 다음과 같이 씁니다.

$\qquad (x, v) \mapsto \partial f(x) v$

#### JAX 코드에서의 JVP

다시 Python 코드로 돌아오면, JAX의 `jvp` 함수가 이 변환을 나타냅니다. $f$를 계산하는 Python 함수가 주어지면, JAX의 `jvp`로 $(x, v) \mapsto (f(x), \partial f(x) v)$를 계산하는 Python 함수를 얻을 수 있습니다.

```{code-cell}
from jax import jvp

# 가중치 행렬에서 예측값으로 가는 함수만 분리합니다
f = lambda W: predict(W, b, inputs)

key, subkey = random.split(key)
v = random.normal(subkey, W.shape)

# `W`에서 계산한 `f`를 따라 벡터 `v`를 앞으로 밀어냅니다(push forward)
y, u = jvp(f, (W,), (v,))
```

[Haskell 스타일의 타입 시그니처](https://wiki.haskell.org/Type_signature)로는 다음과 같이 쓸 수 있습니다.

```haskell
jvp :: (a -> b) -> a -> T a -> (b, T b)
```

여기서 `T a`는 `a`의 접공간 타입을 나타냅니다. 말로 풀면, `jvp`는 `a -> b` 타입의 함수, `a` 타입의 값, `T a` 타입의 탄젠트 벡터 값을 인자로 받습니다. 그리고 `b` 타입의 값과 `T b` 타입의 출력 탄젠트 벡터로 이루어진 쌍을 돌려줍니다.

+++

`jvp`로 변환된 함수는 원래 함수와 거의 같은 방식으로 계산되지만, `a` 타입의 각 프라이멀 값과 짝을 이루어 `T a` 타입의 탄젠트 값을 함께 밀고 나갑니다. 원래 함수가 적용했을 각 기본 수치 연산마다, `jvp`로 변환된 함수는 그 프리미티브의 "JVP 규칙"을 실행합니다. 이 규칙은 프라이멀에 대해 프리미티브를 계산하는 동시에, 그 프라이멀 값에서 프리미티브의 JVP를 적용합니다.

이 계산 방식은 계산 복잡도에 곧바로 영향을 줍니다. JVP를 진행하면서 바로 계산하므로 나중을 위해 저장해 둘 것이 없고, 따라서 메모리 비용은 계산의 깊이와 무관합니다. 또한 `jvp`로 변환된 함수의 FLOP 비용은 함수를 그냥 계산하는 비용의 약 3배입니다(예를 들어 `sin(x)`처럼 원래 함수를 계산하는 데 1, `cos(x)`처럼 선형화하는 데 1, `cos_x * v`처럼 선형화된 함수를 벡터에 적용하는 데 1만큼의 작업이 듭니다). 다시 말해, 고정된 프라이멀 점 $x$에 대해 $v \mapsto \partial f(x) \cdot v$를 계산하는 한계 비용은 $f$를 계산하는 비용과 거의 같습니다.

이 메모리 복잡도는 꽤 매력적으로 들립니다! 그렇다면 머신러닝에서 순방향 모드가 잘 보이지 않는 이유는 무엇일까요?

이 질문에 답하려면, 먼저 JVP로 전체 야코비안 행렬을 만드는 방법을 생각해 봅시다. 원-핫 탄젠트 벡터에 JVP를 적용하면, 입력한 0이 아닌 항목에 해당하는 야코비안 행렬의 열 하나가 드러납니다. 따라서 전체 야코비안을 한 번에 한 열씩 만들 수 있고, 각 열을 구하는 비용은 함수를 한 번 계산하는 비용과 비슷합니다. 이 방식은 야코비안이 "세로로 긴" 함수에는 효율적이지만 "가로로 넓은" 야코비안에는 비효율적입니다.

머신러닝에서 기울기 기반 최적화를 한다면, 대개 $\mathbb{R}^n$의 파라미터에서 $\mathbb{R}$의 스칼라 손실 값으로 가는 손실 함수를 최소화하려 할 것입니다. 그러면 이 함수의 야코비안은 매우 넓은 행렬 $\partial f(x) \in \mathbb{R}^{1 \times n}$이 되며, 이를 흔히 기울기 벡터 $\nabla f(x) \in \mathbb{R}^n$과 동일시합니다. 호출할 때마다 원래 함수를 계산하는 것과 비슷한 수의 FLOP을 쓰면서 그 행렬을 한 열씩 만드는 것은 확실히 비효율적으로 보입니다! 특히 $f$가 학습 손실 함수이고 $n$이 수백만에서 수십억에 이를 수 있는 신경망 학습에서는 이 방식으로 도저히 확장할 수 없습니다.

이런 함수를 더 잘 다루려면 역방향 모드를 쓰면 됩니다.

+++

(jax-301-vjp)=

### 벡터-야코비안 곱(VJP, 역방향 모드 자동 미분)

순방향 모드가 야코비안-벡터 곱을 계산하는 함수를 돌려주고, 이를 이용해 야코비안 행렬을 한 번에 한 열씩 만들 수 있다면, 역방향 모드는 벡터-야코비안 곱(같은 말로, 전치된 야코비안과 벡터의 곱)을 계산하는 함수를 얻는 방법이며, 이를 이용하면 야코비안 행렬을 한 번에 한 행씩 만들 수 있습니다.

#### 수학에서의 VJP

다시 함수 $f : \mathbb{R}^n \to \mathbb{R}^m$을 생각해 봅시다. JVP의 표기에서 출발하면 VJP의 표기는 꽤 간단합니다:

$\qquad (x, v) \mapsto v \partial f(x)$,

여기서 $v$는 $f(x)$에서 $f$의 공역의 여접공간(cotangent space)의 원소입니다(이 공간은 $\mathbb{R}^m$의 또 다른 복사본과 동형입니다). 엄밀하게 말하면 $v$는 선형 사상 $v : \mathbb{R}^m \to \mathbb{R}$로 생각해야 하고, $v \partial f(x)$는 함수 합성 $v \circ \partial f(x)$를 뜻합니다. $\partial f(x) : \mathbb{R}^n \to \mathbb{R}^m$이므로 타입도 맞아떨어집니다. 하지만 일반적인 경우에는 $v$를 $\mathbb{R}^m$의 벡터와 동일시하고 둘을 거의 같은 것처럼 바꿔 쓸 수 있습니다. "열벡터"와 "행벡터"를 별다른 언급 없이 오가는 것과 마찬가지입니다.

이렇게 동일시하면, VJP의 선형 부분을 JVP의 선형 부분의 전치(또는 수반)로 볼 수도 있습니다:

$\qquad (x, v) \mapsto \partial f(x)^\mathsf{T} v$.

주어진 점 $x$에 대해 시그니처는 다음과 같이 쓸 수 있습니다.

$\qquad \partial f(x)^\mathsf{T} : \mathbb{R}^m \to \mathbb{R}^n$.

여접공간 사이의 이 사상을 흔히 $x$에서 $f$의 [풀백(pullback)](https://en.wikipedia.org/wiki/Pullback_(differential_geometry))이라고 합니다. 여기서 중요한 점은, 전치된 선형 함수에서 기대할 수 있듯이 $f$의 출력처럼 생긴 것에서 $f$의 입력처럼 생긴 것으로 간다는 것입니다.

#### JAX 코드에서의 VJP

수학에서 다시 Python으로 돌아오면, JAX 함수 `vjp`는 $f$를 계산하는 Python 함수를 받아 VJP $(x, v) \mapsto (f(x), v^\mathsf{T} \partial f(x))$를 계산하는 Python 함수를 돌려줍니다.

```{code-cell}
from jax import vjp

# 가중치 행렬에서 예측값으로 가는 함수만 분리합니다
f = lambda W: predict(W, b, inputs)

y, vjp_fun = vjp(f, W)

key, subkey = random.split(key)
u = random.normal(subkey, y.shape)

# `W`에서 계산한 `f`를 따라 코벡터 `u`를 뒤로 당겨옵니다(pull back)
v = vjp_fun(u)
```

[Haskell 스타일의 타입 시그니처](https://wiki.haskell.org/Type_signature)로는 다음과 같이 쓸 수 있습니다.

```haskell
vjp :: (a -> b) -> a -> (b, CT b -> CT a)
```

여기서 `CT a`는 `a`의 여접공간 타입을 나타냅니다. 말로 풀면, `vjp`는 `a -> b` 타입의 함수와 `a` 타입의 점을 인자로 받아, `b` 타입의 값과 `CT b -> CT a` 타입의 선형 사상으로 이루어진 쌍을 돌려줍니다.

이 방식의 장점은 야코비안 행렬을 한 번에 한 행씩 만들 수 있고, $(x, v) \mapsto (f(x), v^\mathsf{T} \partial f(x))$를 계산하는 FLOP 비용이 $f$를 계산하는 비용의 약 3배에 불과하다는 것입니다. 특히 함수 $f : \mathbb{R}^n \to \mathbb{R}$의 기울기를 구할 때는 단 한 번의 호출로 끝납니다. 수백만에서 수십억 개의 파라미터를 가진 신경망 학습 손실 함수 같은 목적 함수에서도 `grad`가 기울기 기반 최적화에 효율적인 이유가 바로 이것입니다.

하지만 대가가 있습니다. FLOP은 부담이 없지만 메모리는 계산의 깊이에 비례해 늘어납니다. 또한 역방향 모드의 구현은 전통적으로 순방향 모드보다 복잡합니다. 다만 JAX에는 비장의 카드가 있습니다. 다음에서 보겠지만, JAX는 순방향 모드로 역방향 모드를 만들어 냅니다.

역방향 모드의 동작 원리를 더 알고 싶다면 [2017년 Deep Learning Summer School의 튜토리얼 영상](http://videolectures.net/deeplearning2017_johnson_automatic_differentiation/)을 참고하세요.

+++

### `jax.linearize`: 순방향 패스 한 번으로 여러 JVP 계산하기

`jvp(f, (x,), (v,))`를 호출할 때마다 순방향 패스가 다시 실행됩니다. 즉 $\partial f(x) v$와 함께 $f(x)$도 매번 계산합니다. *같은* 점 $x$에서 여러 벡터 $v$에 대한 야코비안-벡터 곱이 필요하다면 이는 낭비입니다. $x$에만 의존하는 작업은 한 번만 하면 되기 때문입니다. `jax.linearize`가 바로 이 기능을 제공합니다:

```{code-cell}
from jax import linearize

f = lambda W: predict(W, b, inputs)

y, f_jvp = linearize(f, W)
print(y)
```

Haskell 스타일의 타입 시그니처로는 다음과 같습니다.

```haskell
linearize :: (a -> b) -> a -> (b, T a -> T b)
```

`vjp`처럼 `linearize`도 프라이멀 출력과 함수의 쌍을 반환합니다. 하지만 여기서 반환되는 함수는 *푸시포워드* $v \mapsto \partial f(x) v$이며, 순방향 패스는 이미 끝났고 필요한 중간값도 저장된 상태입니다. `f_jvp`를 호출할 때마다 드는 비용은 대략 선형 부분의 작업뿐입니다:

```{code-cell}
key, k1, k2 = random.split(key, 3)
v1, v2 = random.normal(k1, W.shape), random.normal(k2, W.shape)
print(f_jvp(v1))
print(f_jvp(v2))
```

효율성 외에도, `linearize`는 역방향 모드를 이해하는 방법을 제공합니다. 함수 `f_jvp`는 반드시 *선형*이며, 선형 함수는 전치할 수 있습니다(JAX는 이 연산을 `jax.linear_transpose`로 제공합니다). 역방향 모드는 이 둘의 합성입니다. 함수를 $x$에서 선형화한 다음, 그 결과로 얻은 선형 사상을 전치합니다:

```{code-cell}
from jax import linear_transpose, vjp

f_vjp = linear_transpose(f_jvp, W)      # 선형화한 함수를 전치하면...

y2, f_vjp_ref = vjp(f, W)               # ...vjp가 계산하는 것과 정확히 같습니다

u = jnp.ones_like(y)
print(jnp.allclose(f_vjp(u)[0], f_vjp_ref(u)[0]))
```

이 "선형화한 다음 전치" 분해가 JAX가 내부적으로 `vjp`와 `grad`를 구현하는 방식이며, 이 문서 섹션의 나머지 부분에서도 이 용어를 사용합니다. ({doc}`sharding-ad`와 {doc}`custom-derivatives`에서처럼) 한 연산이 다른 연산으로 "전치된다"고 말할 때는 선형화된 계산을 이렇게 전치한다는 뜻입니다.

+++

### VJP로 벡터 값 기울기 구하기

(`tf.gradients`처럼) 벡터 값 기울기를 구하고 싶다면 다음과 같이 합니다:

```{code-cell}
from jax import vjp

def vgrad(f, x):
  y, vjp_fn = vjp(f, x)
  return vjp_fn(jnp.ones(y.shape))[0]

print(vgrad(lambda x: 3*x**2, jnp.ones((2, 2))))
```

### 순방향 모드와 역방향 모드를 함께 사용한 헤시안-벡터 곱

+++

헤시안-벡터 곱 함수는 매끄러운 볼록 함수를 최소화하는 [절단 뉴턴 켤레 기울기 알고리즘](https://en.wikipedia.org/wiki/Truncated_Newton_method)에 쓰거나, 신경망 학습 목적 함수의 곡률을 연구할 때(예: [1](https://arxiv.org/abs/1406.2572), [2](https://arxiv.org/abs/1811.07062), [3](https://arxiv.org/abs/1706.04454), [4](https://arxiv.org/abs/1802.03451)) 유용합니다. 핵심은 *헤시안 행렬을 실제로 만들지 않고* 곱 $v \mapsto \partial^2 f(x) \cdot v$를 계산하는 것입니다. 파라미터가 수백만에서 수십억 개인 스칼라 손실에서는 전체 $n \times n$ 헤시안을 저장하는 것이 불가능하지만, 헤시안-벡터 곱의 비용은 $f$를 계산하는 비용의 작은 상수 배에 불과합니다.

가장 효율적인 레시피는 순방향-오버-역방향 합성을 사용합니다.

수학적으로, 미분할 함수 $f : \mathbb{R}^n \to \mathbb{R}$, 함수를 선형화할 점 $x \in \mathbb{R}^n$, 벡터 $v \in \mathbb{R}^n$이 주어졌을 때 구하려는 헤시안-벡터 곱 함수는 다음과 같습니다.

$(x, v) \mapsto \partial^2 f(x) v$

$f$의 도함수(또는 기울기)로 정의한 보조 함수 $g : \mathbb{R}^n \to \mathbb{R}^n$, 즉 $g(x) = \partial f(x)$를 생각해 봅시다. 필요한 것은 이 함수의 JVP뿐입니다. 그러면 다음을 얻기 때문입니다.

$(x, v) \mapsto \partial g(x) v = \partial^2 f(x) v$.

이를 거의 그대로 코드로 옮길 수 있습니다:

```{code-cell}
from jax import jvp, grad

# 순방향-오버-역방향
def hvp(f, primals, tangents):
  return jvp(grad(f), primals, tangents)[1]
```

덤으로, `jnp.dot`을 직접 호출할 필요가 없었으므로 이 `hvp` 함수는 어떤 형태의 배열이든, (중첩된 리스트/딕셔너리/튜플로 저장한 벡터 같은) 어떤 컨테이너 타입이든 처리할 수 있고, `jax.numpy`에 의존하지도 않습니다.

사용 예는 다음과 같습니다:

```{code-cell}
def f(X):
  return jnp.sum(jnp.tanh(X)**2)

key, subkey1, subkey2 = random.split(key, 3)
X = random.normal(subkey1, (30, 40))
V = random.normal(subkey2, (30, 40))

ans1 = hvp(f, (X,), (V,))
ans2 = jnp.tensordot(hessian(f)(X), V, 2)

print(jnp.allclose(ans1, ans2, 1e-4, 1e-4))
```

역방향-오버-순방향(reverse-over-forward)으로 작성하는 방법도 생각해 볼 수 있습니다:

```{code-cell}
# 역방향-오버-순방향
def hvp_revfwd(f, primals, tangents):
  g = lambda primals: jvp(f, primals, tangents)[1]
  return grad(g)(primals)
```

하지만 이 방법은 앞의 방법만큼 좋지는 않습니다. 순방향 모드는 역방향 모드보다 오버헤드가 적고, 여기서 바깥쪽 미분 연산자는 안쪽보다 더 큰 계산을 미분해야 하므로 순방향 모드를 바깥쪽에 두는 편이 가장 좋습니다. 비교를 위해 역방향-오버-역방향(reverse-over-reverse)도 작성하고, 세 방법의 실행 시간을 전체 헤시안을 실제로 만드는 경우와 비교해 보겠습니다:

```{code-cell}
# 역방향-오버-역방향, 인자가 하나일 때만 동작합니다
def hvp_revrev(f, primals, tangents):
  x, = primals
  v, = tangents
  return grad(lambda x: jnp.vdot(grad(f)(x), v))(x)


print("Forward over reverse")
%timeit -n10 -r3 hvp(f, (X,), (V,))
print("Reverse over forward")
%timeit -n10 -r3 hvp_revfwd(f, (X,), (V,))
print("Reverse over reverse")
%timeit -n10 -r3 hvp_revrev(f, (X,), (V,))

print("Naive full Hessian materialization")
%timeit -n10 -r3 jnp.tensordot(hessian(f)(X), V, 2)
```

## VJP, JVP, `vmap` 합성하기

+++

### 야코비안-행렬 곱과 행렬-야코비안 곱

`jvp`와 `vjp` 변환으로 벡터를 하나씩 밀어내거나 당겨오는 함수를 얻었으니, 이제 JAX의 `vmap` 변환({ref}`jax-101-transformations`)을 사용해 기저 전체를 한 번에 밀고 당길 수 있습니다. 특히 이를 이용하면 빠른 행렬-야코비안 곱과 야코비안-행렬 곱을 작성할 수 있습니다.

```{code-cell}
# 가중치 행렬에서 예측값으로 가는 함수만 분리합니다
f = lambda W: predict(W, b, inputs)

# `W`에서 계산한 `f`를 따라 모든 `i`에 대해 코벡터 `m_i`를 당겨옵니다.
# 먼저 리스트 컴프리헨션으로 행렬 M의 행을 순회합니다.
def loop_mjp(f, x, M):
    y, vjp_fun = vjp(f, x)
    return jnp.vstack([jnp.asarray(vjp_fun(mi)) for mi in M])

# 이번에는 vmap을 사용해, 벡터-행렬 곱셈을 바깥쪽 루프로 반복하는 대신
# 빠른 행렬-행렬 곱셈 한 번으로 처리하는 계산을 만듭니다.
def vmap_mjp(f, x, M):
    y, vjp_fun = vjp(f, x)
    outs, = vmap(vjp_fun)(M)
    return outs

key = random.key(0)
num_covecs = 128
U = random.normal(key, (num_covecs,) + y.shape)

loop_vs = loop_mjp(f, W, M=U)
print('Non-vmapped Matrix-Jacobian product')
%timeit -n10 -r3 loop_mjp(f, W, M=U)

print('\nVmapped Matrix-Jacobian product')
vmap_vs = vmap_mjp(f, W, M=U)
%timeit -n10 -r3 vmap_mjp(f, W, M=U)

assert jnp.allclose(loop_vs, vmap_vs), 'Vmap and non-vmapped Matrix-Jacobian Products should be identical'
```

```{code-cell}
def loop_jmp(f, W, M):
    # jvp는 프라이멀 값과 탄젠트 값을 튜플로 바로 반환하므로,
    # 리스트 컴프리헨션에서 계산한 뒤 탄젠트만 골라냅니다
    return jnp.vstack([jvp(f, (W,), (mi,))[1] for mi in M])

def vmap_jmp(f, W, M):
    _jvp = lambda s: jvp(f, (W,), (s,))[1]
    return vmap(_jvp)(M)

num_vecs = 128
S = random.normal(key, (num_vecs,) + W.shape)

loop_vs = loop_jmp(f, W, M=S)
print('Non-vmapped Jacobian-Matrix product')
%timeit -n10 -r3 loop_jmp(f, W, M=S)
vmap_vs = vmap_jmp(f, W, M=S)
print('\nVmapped Jacobian-Matrix product')
%timeit -n10 -r3 vmap_jmp(f, W, M=S)

assert jnp.allclose(loop_vs, vmap_vs), 'Vmap and non-vmapped Jacobian-Matrix products should be identical'
```

### `jacfwd`와 `jacrev`의 구현

+++

빠른 야코비안-행렬 곱과 행렬-야코비안 곱을 살펴봤으니, `jacfwd`와 `jacrev`를 어떻게 작성할지 짐작하기 어렵지 않습니다. 같은 기법으로 표준 기저 전체(항등 행렬과 동형입니다)를 한 번에 밀어내거나 당겨오면 됩니다.

```{code-cell}
from jax import jacrev as builtin_jacrev

def our_jacrev(f):
    def jacfun(x):
        y, vjp_fun = vjp(f, x)
        # vmap을 사용해 행렬-야코비안 곱을 계산합니다.
        # 여기서 행렬은 유클리드 기저이므로,
        # 야코비안의 모든 항목을 한 번에 얻습니다.
        J, = vmap(vjp_fun, in_axes=0)(jnp.eye(len(y)))
        return J
    return jacfun

assert jnp.allclose(builtin_jacrev(f)(W), our_jacrev(f)(W)), 'Incorrect reverse-mode Jacobian results!'
```

```{code-cell}
from jax import jacfwd as builtin_jacfwd

def our_jacfwd(f):
    def jacfun(x):
        _jvp = lambda s: jvp(f, (x,), (s,))[1]
        Jt = vmap(_jvp, in_axes=1)(jnp.eye(len(x)))
        return jnp.transpose(Jt)
    return jacfun

assert jnp.allclose(builtin_jacfwd(f)(W), our_jacfwd(f)(W)), 'Incorrect forward-mode Jacobian results!'
```

흥미롭게도 [Autograd](https://github.com/hips/autograd)에서는 이것이 불가능했습니다. Autograd에서 저희가 작성한 역방향 모드 `jacobian`의 [구현](https://github.com/HIPS/autograd/blob/96a03f44da43cd7044c61ac945c483955deba957/autograd/differential_operators.py#L60)은 바깥쪽 루프의 `map`으로 벡터를 하나씩 당겨와야 했습니다. 계산에 벡터를 하나씩 통과시키는 것은 `vmap`으로 모두 묶어 배치 처리하는 것보다 훨씬 비효율적입니다.

+++

Autograd에서 불가능했던 또 하나는 `jit`입니다. 미분할 함수에서 Python의 동적 기능을 아무리 많이 사용하더라도, 계산의 선형 부분에는 언제나 `jit`을 사용할 수 있습니다. 예를 들면 다음과 같습니다:

```{code-cell}
def f(x):
    try:
        if x < 3:
            return 2 * x ** 3
        else:
            raise ValueError
    except ValueError:
        return jnp.pi * x

y, f_vjp = vjp(f, 4.)
print(jit(f_vjp)(1.))
```

사실 `jax.vjp`가 반환하는 호출 가능 객체는 그 자체로 일급 값이며, 저장된 잔차(residual)를 리프로 갖는 pytree입니다. 이를 이용해 순방향 패스와 역방향 패스를 따로 컴파일된 함수로 나누고, 직접 일정을 조정하고, 무엇을 저장할지 제어할 수 있습니다. 이 내용은 {doc}`vjp-objects`에서 다룹니다.

(jax-301-complex)=
## 복소수와 미분

JAX에서 복소수 값 함수의 미분은 그 바탕에 있는 실수 도함수를 기준으로 정의됩니다. 야코비안-벡터 곱(JVP)과 벡터-야코비안 곱(VJP)은 정칙성(holomorphy)을 요구하지 않고 실선형 사상 위에서 동작합니다. 유일하게 규약을 선택해야 하는 부분은 코벡터를 복소수로 표현하는 방식입니다. JAX는 반쌍선형(sesquilinear) 페어링이 아니라 쌍선형(bilinear) 페어링으로 코벡터를 벡터와 동일시하며, 그 결과 `grad`에서는 기울기 벡터의 켤레 복소수가 나타납니다.

### 모호하지 않은 부분: JVP와 VJP

$\mathbb{C} \cong \mathbb{R}^2$라는 동일시 아래에서, 임의의 함수 $f : \mathbb{C} \to \mathbb{C}$는 다음과 같이 정의되는 실함수 $F : \mathbb{R}^2 \to \mathbb{R}^2$에 대응합니다.

$\qquad f(x + y i) = u(x, y) + v(x, y) i
\quad\leftrightarrow\quad F(x, y) = (u(x, y), v(x, y)).$

한 점에서 $F$의 도함수는 실수 $2 \times 2$ 야코비안 행렬입니다.

$\qquad J = \begin{bmatrix} \partial_0 u & \partial_1 u \\ \partial_0 v & \partial_1 v \end{bmatrix}.$

$f$의 **JVP**는 이 실선형 사상을 탄젠트 벡터에 적용하여 정의되는 푸시포워드이며, 여기서 복소수는 실수 쌍을 표현하는 역할을 합니다. 즉 탄젠트 $t = t_1 + t_2 i$에 대한 출력 탄젠트는 $J (t_1, t_2)$의 복소수 표현입니다. 이 정의는 정칙성과 관계없이 모든 미분 가능한 함수에 적용됩니다:

```{code-cell}
def u(x, y): return x**2 + jnp.sin(y)
def v(x, y): return x * y

def fun(z):  # 정칙 함수가 아닙니다!
  x, y = jnp.real(z), jnp.imag(z)
  return u(x, y) + v(x, y) * 1j

z = 1.5 + 0.5j
x, y = jnp.real(z), jnp.imag(z)
J = jnp.array([[grad(u, 0)(x, y), grad(u, 1)(x, y)],
               [grad(v, 0)(x, y), grad(v, 1)(x, y)]])

t = 0.7 - 0.3j
_, t_out = jvp(fun, (z,), (t,))
t_pair = J @ jnp.array([jnp.real(t), jnp.imag(t)])
print(jnp.allclose(t_out, t_pair[0] + t_pair[1] * 1j))
```

$f$가 정칙이면 코시-리만 방정식에 따라 $J$는 $f'(z)$를 곱하는 복소수 곱셈에 해당하는 스케일된 회전이 되고, JVP는 $t \mapsto f'(z)\, t$로 단순해집니다.

**VJP**는 도함수의 풀백(쌍대 사상)입니다. 도함수의 쌍대 사상은 합성을 통해 출력의 선형 범함수 $\varphi$를 입력의 선형 범함수로 보냅니다. 즉 $\varphi \mapsto \varphi \circ \partial F(x)$입니다. $f$는 일반적으로 $\mathbb{R}$-미분 가능할 뿐이므로, 접공간과 여접공간은 $\mathbb{R}$ 위의 벡터 공간이고, 코탄젠트는 복소수가 아니라 $\mathbb{R}$로 가는 $\mathbb{R}$-선형 범함수입니다.

그럼에도 JAX의 `vjp`는 프라이멀 값과 같은 타입의 코탄젠트를 반환하므로, 코벡터를 복소수로 *표현*해야 하고, 그러려면 각 범함수를 어떤 수와 동일시해야 합니다. 비퇴화 실수 값 페어링 $\langle \cdot, \cdot \rangle$이 바로 그런 동일시입니다. 수 $w$를 범함수 $\langle w, \cdot \rangle$에 대응시키기 때문입니다. 정의역과 공역에서 선택한 페어링을 기준으로, $\mathbb{R}$-선형 사상 $A$의 전치 $A^\mathsf{T}$는 다음 식으로 특징지어집니다.

$\qquad \langle w, A t \rangle = \langle A^\mathsf{T} w, t \rangle
\quad \text{for all } t, w.$

$\mathbb{C} \cong \mathbb{R}^2$에서 실수 값 페어링의 표준적인 선택지는 두 가지입니다:

* **쌍선형** 페어링 $\langle w, t \rangle = \operatorname{Re}(w t) = w_1 t_1 - w_2 t_2$
* **반쌍선형** 페어링 $\langle w, t \rangle = \operatorname{Re}(\bar{w} t) = w_1 t_1 + w_2 t_2$. 이는 $\mathbb{R}^2$의 표준 유클리드 내적입니다.

두 페어링은 첫 번째 인자의 켤레만큼 다르므로, 각각이 유도하는 전치는 요소별 켤레만큼 다릅니다. **JAX는 쌍선형 페어링을 채택합니다**.

수에서 범함수를 풀어내면 다음과 같습니다. `vjp`가 반환하는 코탄젠트 $w = w_1 + w_2 i$는 $\mathbb{R}$-선형 범함수 $t \mapsto \operatorname{Re}(w t)$를 나타내며, 이 범함수는 실수 쌍 $(t_1, t_2)$에 $w_1 t_1 - w_2 t_2$로 작용합니다. 따라서 표준 쌍대 기저에 대한 성분은 $(w_1, -w_2)$, 즉 $\bar{w}$의 성분입니다. 이것이 아래의 `grad`에서 다시 나타나는 켤레입니다.

이 규약에서 `vjp`는 다음 식으로 특징지어집니다.

$\qquad \operatorname{Re}(w \cdot \texttt{jvp}(t)) \; = \;
\operatorname{Re}(\texttt{vjp}(w) \cdot t)
\qquad \text{for all } t, w,$

여기서는 명시적인 켤레 없이 표준 복소수 곱을 사용합니다:

```{code-cell}
w = -0.2 + 1.1j

_, fun_vjp = vjp(fun, z)
w_out, = fun_vjp(w)

print(jnp.allclose(jnp.real(w * t_out), jnp.real(w_out * t)))       # True
print(jnp.allclose(jnp.real(jnp.conj(w) * t_out),
                   jnp.real(jnp.conj(w_out) * t)))                  # False!
```

또한 $f$가 정칙이면 JVP와 VJP는 모두 복소수 곱셈으로 단순해집니다:

$\qquad \texttt{jvp}(t) = f'(z)\,t, \qquad \texttt{vjp}(w) = f'(z)\,w.$

```{code-cell}
_, t_out = jvp(jnp.sin, (z,), (t,))
_, sin_vjp = vjp(jnp.sin, z)
w_out, = sin_vjp(w)
print(jnp.allclose(t_out, jnp.cos(z) * t))
print(jnp.allclose(w_out, jnp.cos(z) * w))
```

반쌍선형 페어링이라면 정칙 함수의 VJP는 $w \mapsto \overline{f'(z)}\, w$가 됩니다.

일반적인 $\mathbb{R}$-미분 가능 사상 $\mathbb{C} \to \mathbb{C}$의 도함수는 실수 자유도가 4입니다. JVP나 VJP 한 번은 2차원 사영을 계산하고, 선형 독립인 두 탄젠트(예를 들어 $1$과 $i$)에 대해 두 번 계산하면 전체 야코비안을 복원할 수 있습니다. 정의역이나 공역이 실수인 함수는 한 번의 계산으로 충분합니다. $\mathbb{R} \to \mathbb{C}$ 함수의 도함수는 `jvp` 한 번으로, $\mathbb{C} \to \mathbb{R}$ 함수의 도함수는 `vjp`(또는 `grad`) 한 번으로 결정됩니다. 복소 도함수의 의미가 헷갈릴 때는 `jvp`와 `vjp`를 직접 사용하세요. 어떤 함수에 대해서든 항상 잘 정의됩니다.

### 복소수 입력에 대한 `grad`

$f(x + yi) = u(x, y)$인 스칼라 함수 $f : \mathbb{C} \to \mathbb{R}$에 대해, JAX는 `grad(f)(z)`를 `vjp(f, z)[1](1.0)[0]`으로 정의합니다. 쌍선형 전치 공식을 적용하면 다음과 같습니다.

$\qquad \texttt{grad}(f)(z) = \partial_0 u(x, y) - \partial_1 u(x, y)\, i.$

이는 $\mathbb{R}^2$의 기울기 벡터 $(\partial_0 u, \partial_1 u)$의 켤레 복소수입니다. 쌍선형 규약에서는 방향 도함수가 곱의 실수부로 바로 주어집니다:

$\qquad \lim_{\epsilon \to 0} \tfrac{1}{\epsilon}(f(z + \epsilon t) - f(z))
= \operatorname{Re}(\texttt{grad}(f)(z) \cdot t).$

따라서 복소평면에서 가장 가파르게 상승하는 방향은 $\overline{\texttt{grad}(f)(z)}$이고, 경사 하강법 업데이트는 $z \leftarrow z - \eta\, \overline{\texttt{grad}(f)(z)}$ 형태가 됩니다. 켤레를 취하지 않은 기울기를 따라 업데이트하면 하강 스텝의 허수 성분의 부호가 뒤집힙니다:

```{code-cell}
def f(z):
  x, y = jnp.real(z), jnp.imag(z)
  return x**2 + y**2      # |z|^2, z = 0에서 최소

print(grad(f)(3. + 4j))   # 6 - 8j: 최급상승 방향 6 + 8j의 켤레
```

```{code-cell}
z = 3. + 4j
for _ in range(100):
  z = z - 0.05 * jnp.conj(grad(f)(z))   # 켤레를 취하면 하강합니다
print(f(z))

z = 3. + 4j
for _ in range(100):
  z = z - 0.05 * grad(f)(z)             # 취하지 않으면 허수부가 커집니다!
print(f(z))
```

JAX의 규약에서는 다음과 같습니다:

1. 복소수 파라미터에 대해 실수 값 손실을 최적화하려면 `grad`의 켤레인 $\overline{\texttt{grad}(f)(z)}$를 따라 스텝을 밟아야 합니다. 실수 파라미터를 염두에 두고 작성된 옵티마이저 라이브러리는 이 켤레를 적용하지 않으므로, 복소수 파라미터에 사용하는 옵티마이저는 반드시 점검하세요.
2. 1차 테일러 근사와 방향 도함수에는 켤레를 취하지 않은 곱을 사용합니다: $f(z + t) \approx f(z) + \operatorname{Re}(\texttt{grad}(f)(z) \cdot t)$.

### 왜 쌍선형 규약인가요?

두 페어링은 대합(involution)만큼만 다르므로 담고 있는 정보가 같습니다. 둘 중 무엇을 선택하느냐는 켤레가 어디에 나타나는지를 결정할 뿐이며, 이 선택에는 장단점이 있습니다.

쌍선형 페어링의 장점은 다음과 같습니다:

1. **정칙 함수에는 켤레가 필요 없습니다.** JVP와 VJP가 모두 단순히 $f'(z)$를 곱하는 연산이고, `grad(f, holomorphic=True)`는 켤레가 아니라 $f'(z)$ 자체를 반환합니다.
2. **일반적인 곱으로 이루어진 항등식.** 위의 특징 항등식과 1차 테일러 전개 $f(z + t) \approx f(z) + \operatorname{Re}(\texttt{grad}(f)(z) \cdot t)$는 켤레 없이 보통의 복소수 곱을 사용합니다.
3. **실수용으로 구현한 도함수 규칙이 그대로 동작합니다.** $\operatorname{Re}((cw)t) = \operatorname{Re}(w(ct))$이므로, $c$를 곱하는 연산을 전치하면 $c$를 곱하는 연산이 됩니다. 따라서 정칙 프리미티브의 VJP는 일반적인 복소 도함수에 들어오는 코탄젠트 $w$를 곱한 것으로 실수의 경우와 식이 같고, 대부분의 단순한 수학 프리미티브는 실수용 구현의 도함수 규칙을 바꿀 필요가 없습니다. (예를 들어 `sin`의 VJP 규칙은 실수든 복소수든 $w \mapsto w \cos(z)$입니다.) 이는 Autograd처럼 VJP 규칙을 직접 작성하든, JAX처럼 선형화된 계산을 전치하여 유도하든 마찬가지입니다. 반쌍선형 규약이라면 이런 규칙마다 켤레를 추가해야 합니다.

반면 반쌍선형 페어링을 택했다면 다음과 같은 장점이 있습니다:

1. **`grad`가 곧바로 최급상승 방향이 됩니다.** 반쌍선형 페어링은 $\mathbb{R}^2$의 유클리드 내적이므로, 코벡터와 벡터의 동일시는 리스(Riesz) 표현입니다. 이 경우 `grad`는 기울기 벡터 자체를 반환하고, 실수 파라미터용으로 작성된 옵티마이저도 켤레 없이 올바르게 스텝을 밟습니다. PyTorch와 TensorFlow가 이 규약을 채택하고 있습니다(아래의 비르팅거 도함수 논의를 참고하세요).
2. **익숙한 계량 쌍대성.** 이 페어링에 대한 전치는 일반적인 선형대수의 켤레 전치이고, $\langle w, w \rangle = |w|^2 \geq 0$입니다.

요약하면, 쌍선형 규약은 켤레를 옵티마이저 스텝에 두고, 반쌍선형 규약은 켤레를 정칙 함수의 도함수와 모든 전치 규칙에 둡니다. 전자는 대수적 쌍대성($\mathbb{C}$를 복소선형 쌍대와 동일시)이고, 후자는 계량 쌍대성(리스 표현)입니다.

### 비르팅거 도함수와의 관계

비르팅거(Wirtinger) 도함수는 실수 야코비안을 다른 좌표로 표현하는 방법입니다:

$\qquad \frac{\partial}{\partial z} = \tfrac{1}{2}\left(\frac{\partial}{\partial x} - i \frac{\partial}{\partial y}\right), \qquad
\frac{\partial}{\partial \bar z} = \tfrac{1}{2}\left(\frac{\partial}{\partial
x} + i \frac{\partial}{\partial y}\right).$

함수 $f : \mathbb{C} \to \mathbb{C}$의 네 가지 실수 편도함수는 두 복소수 $\partial f/\partial z$와 $\partial f/\partial \bar z$로 매개변수화되며, JVP는 다음과 같이 표현됩니다.

$\qquad \texttt{jvp}(t) = \frac{\partial f}{\partial z}\, t + \frac{\partial f}{\partial \bar z}\, \bar{t}.$

```{code-cell}
z = 1.5 + 0.5j                # 위에서 J를 계산한 점

fx = J[0, 0] + J[1, 0] * 1j   # df/dx = du/dx + i dv/dx
fy = J[0, 1] + J[1, 1] * 1j   # df/dy = du/dy + i dv/dy
dfdz    = 0.5 * (fx - 1j * fy)
dfdzbar = 0.5 * (fx + 1j * fy)

_, t_out = jvp(fun, (z,), (t,))
print(jnp.allclose(t_out, dfdz * t + dfdzbar * jnp.conj(t)))
```

함수가 정칙일 필요충분조건은 $\partial f/\partial \bar z = 0$(코시-리만 방정식)이고, 이때 $\partial f/\partial z = f'(z)$입니다. 실수 값 함수 $f$에 대해 JAX의 `grad`는 $\texttt{grad}(f)(z) = 2\, \partial f/\partial z$를 계산하는 반면, 최급상승 벡터는 $2\, \partial f/\partial \bar z = \overline{\texttt{grad}(f)(z)}$입니다. PyTorch와 TensorFlow를 비롯한 다른 프레임워크는 실수 값 손실 $L$의 기울기를 최급상승 벡터 $2\, \partial L/\partial \bar z$로 정의하여, 반환되는 도함수에 켤레를 포함시킵니다. 두 방식은 같은 실수 도함수를 서로 다른 동일시 규약으로 표현한 것입니다.

### 정칙 함수와 `grad(f, holomorphic=True)`

출력이 복소수인 함수 $f : \mathbb{C} \to \mathbb{C}$에 `grad`를 적용하면 오류가 발생합니다. 네 개의 실수 도함수 성분을 복소수 스칼라 하나로 유일하게 표현할 수 없기 때문입니다. 일반적으로는 `jax.vjp`나 `jax.jvp`를 직접 사용해야 합니다.

$f$가 정칙이면 코시-리만 방정식이 야코비안을 스케일된 회전으로 제한하므로, 도함수는 복소수 $f'(z)$ 하나로 완전히 결정됩니다. `holomorphic=True`로 설정하면 이 조건이 성립한다는 뜻이며, `grad`는 코탄젠트 $1.0$에서 VJP를 계산하여 $f'(z)$를 반환합니다:

```{code-cell}
print(grad(jnp.sin, holomorphic=True)(3. + 4j))
print(jnp.cos(3. + 4j))
```

`holomorphic=True` 매개변수는 정칙성을 검증하지 않고 복소수 출력에 대한 오류 검사만 끕니다. 정칙이 아닌 함수에 적용하면 출력의 실수 성분의 도함수를 반환하고 허수 성분은 버립니다:

```{code-cell}
def f(z):
  return jnp.conjugate(z)   # 정칙 함수가 아닙니다!

grad(f, holomorphic=True)(3. + 4j)
```

복소수는 행렬 분해를 포함해 JAX의 변환과 선형대수 연산 전반에서 지원됩니다. 다음은 복소 에르미트 행렬의 숄레스키 분해를 거쳐 계산되는 실수 값 손실입니다. 숄레스키 분해는 (켤레가 들어가므로) 정칙이 아니어서 일반 `grad`를 써야 하며, 위에서 본 방향 도함수 항등식을 행렬 항목에 대해 합산하면 결과를 유한 차분과 비교해 확인할 수 있습니다:

```{code-cell}
A = jnp.array([[5.,    2.+3j,    5j],
              [2.-3j,   7.,  1.+7j],
              [-5j,  1.-7j,    12.]])

def f(X):
  L = jnp.linalg.cholesky(X)
  return jnp.sum(jnp.abs(L - jnp.sin(L))**2)   # 실수 값

G = grad(f)(A)

T = jnp.array([[1., 1j, 0.], [-1j, 0., 2.], [0., 2., -1.]])  # 에르미트 방향
eps = 1e-3
print((f(A + eps * T) - f(A - eps * T)) / (2 * eps))  # 유한 차분
print(jnp.real(jnp.sum(G * T)))                        # Re(grad(f)(A) · T)
```

## 더 고급 자동 미분

지금까지 JAX에서 자동 미분을 활용하는 쉬운 예부터 점점 더 복잡한 예까지 살펴봤습니다. 이제 JAX에서 도함수를 구하는 일이 쉽고 강력하다고 느끼셨기를 바랍니다. 이 문서 섹션의 나머지 부분에서는 더 깊이 들어갑니다:

- {doc}`vjp-objects`: pytree로서의 VJP 객체를 다룹니다. 순방향 패스와 역방향 패스를 따로 컴파일된 함수로 나누어 원하는 일정에 맞춰 실행합니다.
- {doc}`sharding-ad`: 자동 미분과 샤딩의 상호작용을 다룹니다. 이 페이지와 같은 코탄젠트 타입 추론을 분산 배열로 확장합니다.
- {doc}`custom-derivatives`: hijax 프리미티브로 도함수 규칙을 직접 정의합니다(고정점에서의 효율적인 도함수 포함). 고전적인 데코레이터 API는 {doc}`custom-jvp-vjp`에서 다룹니다.
- {doc}`refs`: 자동 미분과 가변 배열의 상호작용을 다룹니다. 역방향 패스에서 값을 꺼내고 기울기를 제자리에서 누적합니다.
- {doc}`remat`: 자동 미분이 저장하는 것과 재계산하는 것을 제어하여, 메모리를 아끼는 대신 FLOP을 더 씁니다.
- {ref}`jax-301-hijax-types`: 완전히 새로운 타입에 대해 미분합니다.
