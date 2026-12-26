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

```{code-cell}
:tags: [remove-cell]

# 아래 코드 셀에 나타나는 트레이스백을 간결하게 만듭니다.
%xmode minimal
```

(jax-101-transformations)=
# 변환: `grad`와 `vmap`

<!--* freshness: { reviewed: '2026-07-09' } *-->

JAX의 핵심은 일련의 *함수 변환*입니다. 함수 변환은 여러분이 작성한 수치 함수를 받아, 그와 관련된 무언가를 계산하는 새 함수를 반환하는 고차 함수입니다. 가장 많이 쓰이는 두 가지는 다음과 같습니다:

- {func}`jax.grad`: 자동 미분을 통해 함수를 그 기울기를 계산하는 함수로 변환합니다.
- {func}`jax.vmap`: 자동 벡터화를 통해 예제 하나를 다루도록 작성된 함수를 배치 단위로 효율적으로 동작하는 함수로 변환합니다.

세 번째 대표적인 변환은 함수를 컴파일해 빠르게 실행되도록 하는 {func}`jax.jit`입니다. `jax.jit`은 성능만 바꿀 뿐 함수가 무엇을 계산하는지는 바꾸지 않으므로, 자세한 내용은 성능과 확장을 다루는 문서로 미룹니다({ref}`jax-201-jit` 참고). 하지만 이 페이지의 모든 내용은 이 변환에도 똑같이 적용됩니다.

변환은 조합할 수 있습니다. 벡터화된 함수를 미분할 수도, 도함수를 벡터화할 수도, 그중 무엇이든 컴파일할 수도 있습니다. 이 페이지에서는 `grad`와 `vmap`을 소개한 다음, 모든 변환을 가능하게 하는 트레이싱(tracing) 메커니즘을 설명합니다.

## `jax.grad`를 사용한 자동 미분

{func}`jax.grad`는 스칼라 값을 반환하는 함수를 받아 그 기울기를 계산하는 새 함수를 반환합니다:

```{code-cell}
import jax
import jax.numpy as jnp

grad_tanh = jax.grad(jnp.tanh)
print(grad_tanh(2.0))
```

`f`가 수학 함수 $f$를 계산하는 Python 함수라면, `jax.grad(f)`는 $\nabla f$를 계산하는 Python 함수입니다. 따라서 `grad(f)(x)`는 기울기 값 $\nabla f(x)$입니다.

`jax.grad`는 함수를 함수로 바꾸므로, 반복해서 적용하면 고차 도함수를 구할 수 있습니다:

```{code-cell}
f = lambda x: x**3 + 2*x**2 - 3*x + 1

dfdx = jax.grad(f)
d2fdx = jax.grad(dfdx)
d3fdx = jax.grad(d2fdx)

print(dfdx(1.0))   # 3x² + 4x - 3  1에서 계산하면 4
print(d2fdx(1.0))  # 6x + 4        1에서 계산하면 10
print(d3fdx(1.0))  # 6
```

### 다른 인자에 대해 미분하기

기본적으로 `jax.grad`는 첫 번째 인자에 대해 미분합니다. `argnums` 매개변수로 다른 인자를 선택하거나 여러 인자를 한꺼번에 선택할 수 있습니다. 다음은 로지스틱 회귀 모델로, 가중치 `W`에 대한 기울기, 편향 `b`에 대한 기울기, 또는 둘 다가 필요할 수 있습니다:

```{code-cell}
def sigmoid(x):
  return 0.5 * (jnp.tanh(x / 2) + 1)

# 레이블이 참일 확률을 출력합니다.
def predict(W, b, inputs):
  return sigmoid(jnp.dot(inputs, W) + b)

# 간단한 예제 데이터셋과 파라미터 값입니다.
inputs = jnp.array([[0.52, 1.12,  0.77],
                    [0.88, -1.08, 0.15],
                    [0.52, 0.06, -1.30],
                    [0.74, -2.49, 1.39]])
targets = jnp.array([True, True, False, True])
W = jnp.array([0.1, 0.4, -0.3])
b = 0.5

# 학습 손실은 학습 예제의 음의 로그 가능도입니다.
def loss(W, b):
  preds = predict(W, b, inputs)
  label_probs = preds * targets + (1 - preds) * (1 - targets)
  return -jnp.sum(jnp.log(label_probs))
```

```{code-cell}
# 첫 번째 위치 인자에 대해 `loss`를 미분합니다:
W_grad = jax.grad(loss, argnums=0)(W, b)
print(f'{W_grad=}')

# argnums=0이 기본값이므로 다음도 똑같이 동작합니다:
W_grad = jax.grad(loss)(W, b)
print(f'{W_grad=}')

# 다른 값을 고를 수도 있고, 키워드를 생략해도 됩니다:
b_grad = jax.grad(loss, 1)(W, b)
print(f'{b_grad=}')

# 튜플 값도 가능합니다:
W_grad, b_grad = jax.grad(loss, (0, 1))(W, b)
print(f'{W_grad=}')
print(f'{b_grad=}')
```

실제 모델은 파라미터를 별개의 위치 인자로 두지 않고, 딕셔너리 같은 중첩된 컨테이너를 사용합니다. `jax.grad`는 이런 컨테이너를 기본으로 지원하며, 이것이 다음 페이지인 {ref}`jax-101-pytrees`의 주제입니다.

### `value_and_grad`와 보조 출력

예컨대 학습 진행 상황을 기록할 때처럼, 기울기뿐 아니라 손실 값도 필요한 경우가 많습니다. {func}`jax.value_and_grad`는 두 값을 한 번에 계산합니다:

```{code-cell}
loss_value, Wb_grad = jax.value_and_grad(loss, (0, 1))(W, b)
print(loss_value)
```

또한 미분할 스칼라와 함께 반환하면 좋을 중간 결과를 함수가 자연스럽게 계산하는 경우도 있습니다. 이럴 때는 함수가 `(scalar_output, aux_data)` 쌍을 반환하게 하고 `has_aux=True`를 전달하세요:

```{code-cell}
def loss_and_preds(W, b):
  preds = predict(W, b, inputs)
  label_probs = preds * targets + (1 - preds) * (1 - targets)
  return -jnp.sum(jnp.log(label_probs)), preds

W_grad, preds = jax.grad(loss_and_preds, has_aux=True)(W, b)
print(preds)
```

### 도함수를 수치적으로 검증하기

도함수는 유한 차분과 비교해 쉽게 확인할 수 있습니다:

```{code-cell}
eps = 1e-4
b_grad_numerical = (loss(W, b + eps / 2.) - loss(W, b - eps / 2.)) / eps
print('b_grad_numerical', b_grad_numerical)
print('b_grad_autodiff', jax.grad(loss, 1)(W, b))
```

JAX에는 이 작업을 임의의 차수까지 자동으로 해 주는 편의 기능이 있습니다:

```{code-cell}
from jax.test_util import check_grads

check_grads(loss, (W, b), order=2)  # 2차 도함수까지 확인
```

`jax.grad`는 훨씬 더 깊은 자동 미분 시스템으로 들어가는 입구 중 하나이며, 그 시스템은 근본적인 변환인 {func}`jax.jvp`와 {func}`jax.vjp`를 토대로 합니다. 이 변환들은 고급 자동 미분 문서에서 다룹니다. {ref}`jax-301`을 참고하세요.

## `jax.vmap`을 사용한 자동 벡터화

{func}`jax.vmap`은 단일 입력을 다루도록 작성된 함수를 입력 배치에 대해 효율적으로 동작하는 함수로 변환합니다. 1차원 벡터 두 개의 합성곱을 계산하는 함수를 생각해 봅시다:

```{code-cell}
x = jnp.arange(5.0)
w = jnp.array([2., 3., 4.])

def convolve(x, w):
  output = []
  for i in range(1, len(x) - 1):
    output.append(jnp.dot(x[i-1:i+2], w))
  return jnp.array(output)

convolve(x, w)
```

이 함수를 `x`와 `w`의 배치 전체에 적용하고 싶다고 가정해 봅시다:

```{code-cell}
xs = jnp.stack([x, x])
ws = jnp.stack([w, w])
```

단순한 방법은 배치에 대해 Python 반복문을 도는 것입니다:

```{code-cell}
def manually_batched_convolve(xs, ws):
  output = []
  for i in range(xs.shape[0]):
    output.append(convolve(xs[i], ws[i]))
  return jnp.stack(output)

manually_batched_convolve(xs, ws)
```

결과는 올바르지만 예제를 한 번에 하나씩 처리하므로, 배열 수준의 병렬 처리에 맞춰진 하드웨어에서는 성능이 좋지 않습니다. 계산을 효율적으로 배치 처리하려면 보통은 모든 연산이 배치 차원에 대해 동작하도록 함수를 직접 다시 작성해야 합니다. 이 예제에서는 할 만하지만, 현실적인 함수에서는 번거롭고 실수하기도 쉽습니다.

`jax.vmap`은 이 재작성을 자동으로 해 줍니다:

```{code-cell}
auto_batch_convolve = jax.vmap(convolve)

auto_batch_convolve(xs, ws)
```

변환된 함수는 각 예제에 `convolve`를 호출한 *것처럼* 동작하지만, 내부적으로는 모든 연산이 배치 전체에 한꺼번에 적용됩니다. Python 반복문도, 직접 재작성할 필요도 없습니다.

### `in_axes`와 `out_axes`로 매핑할 축 선택하기

기본적으로 `vmap`은 모든 입력의 맨 앞 축에 대해 매핑합니다. `in_axes`와 `out_axes` 인자로 이를 바꿀 수 있습니다. 예를 들어 데이터의 배치가 *두 번째* 축에 있다면 다음과 같이 합니다:

```{code-cell}
auto_batch_convolve_v2 = jax.vmap(convolve, in_axes=1, out_axes=1)

xst = jnp.transpose(xs)
wst = jnp.transpose(ws)

auto_batch_convolve_v2(xst, wst)
```

`in_axes`의 항목이 `None`이면 "이 인자는 매핑하지 않는다"는 뜻으로, 모든 호출에 같은 값이 전달됩니다. 다음은 `x`의 배치를 공유된 하나의 `w`와 합성곱하는 예입니다:

```{code-cell}
batch_convolve_v3 = jax.vmap(convolve, in_axes=(0, None))

batch_convolve_v3(xs, w)
```

### `vmap` 조합하기

모든 JAX 변환과 마찬가지로 `vmap`도 조합할 수 있습니다. `vmap`을 중첩하면 "모든 쌍"에 대한 계산을 간결하게 표현할 수 있습니다:

```{code-cell}
def dist(x, y):
  return jnp.sqrt(jnp.sum((x - y) ** 2))

def all_pairs(f):
  return jax.vmap(jax.vmap(f, in_axes=(None, 0)), in_axes=(0, None))

points = jnp.array([[0., 0.], [1., 0.], [0., 2.]])
all_pairs(dist)(points, points)
```

`vmap`과 `grad`를 조합하면 다른 방법으로는 표현하기 까다로운 문제를 풀 수 있습니다. 예를 들어 앞에서 본 로지스틱 회귀 손실의 기울기를 (배치에 대해 합산하지 않고) *예제마다 따로* 구한다고 해 봅시다. 예제별 손실을 작성하고, 이를 미분한 다음, 도함수를 벡터화하면 됩니다:

```{code-cell}
def example_loss(W, b, x, y):
  pred = predict(W, b, x)
  label_prob = pred * y + (1 - pred) * (1 - y)
  return -jnp.log(label_prob)

per_example_grads = jax.vmap(jax.grad(example_loss, (0, 1)),
                             in_axes=(None, None, 0, 0))
W_grads, b_grads = per_example_grads(W, b, inputs, targets)
print(W_grads)  # 예제마다 기울기 하나
print(b_grads)
```

각 변환은 개념적으로 단순한 일 하나씩만 했고, 나머지는 조합이 해냈습니다. 이것이 JAX의 전형적인 패턴입니다. 수학적으로 자연스러운 단일 예제 함수를 작성하고, 나머지는 모두 변환으로 만들어 냅니다.

(jax-101-tracing)=
## 변환의 작동 원리: 트레이싱

함수를 변환하려면 JAX는 그 함수가 무엇을 *하는지* 알아야 합니다. JAX는 이를 **트레이싱**으로 알아냅니다. 배열 대신 특별한 *트레이서*(tracer) 객체를 넣어 Python 함수를 호출하고, 트레이서가 자신에게 적용되는 모든 JAX 연산을 가로채게 하는 방식입니다.

변환된 함수 안에서 인자를 출력해 보면 트레이서를 직접 볼 수 있습니다:

```{code-cell}
def f(x):
  print("x =", x)
  print("jax.typeof(x) =", jax.typeof(x))
  return x * 2

result = jax.vmap(f)(jnp.arange(3))
```

출력된 값은 배열이 아니라 `jnp.arange(3)`의 원소를 대신하는 트레이서입니다. 트레이서의 *JAX 타입*은 항상 그것이 대신하는 값의 JAX 타입과 같으며, {func}`jax.typeof`로 조회할 수 있습니다. 여기서 `x`의 타입은 `int32[]`입니다. 변환된 함수 안에서 `x`는 `f`가 기대하는 그대로 랭크 0의 `int32` 배열입니다(형태가 `()`이므로 대괄호가 비어 있습니다). 트레이서의 출력에는 `vmap`이 내부적으로 관리하는 정보, 즉 이런 값 세 개로 이루어진 배치도 드러납니다. 트레이싱되는 함수가 실행되는 동안 `x * 2` 같은 각 연산을 변환이 가로챕니다. 그다음에 일어나는 일은 적용 중인 변환에 따라 다릅니다. `vmap`은 가로챈 각 연산을 배치 버전으로 바꾸고, `grad`는 각 연산의 미분 규칙을 적용합니다.

변환이 할 수 있는 또 다른 일은 모든 연산과 그 데이터 의존성을 기록하는 것입니다. 그 결과는 트레이싱된 함수가 수행한 계산을, 주어진 입력의 JAX 타입에 특화된 형태로 나타냅니다. 이런 계산을 표현하는 JAX의 데이터 타입이 *jaxpr*입니다. jaxpr을 보기 위해, 성능 문서에서 제대로 만나게 될 컴파일 변환인 {func}`jax.jit`을 잠시 빌려 트레이싱 단계만 실행하도록 해 봅시다:

```{code-cell}
def g(x):
  return jnp.sin(x) * 2.0

jax.jit(g).trace(1.0).jaxpr
```

앞으로 함수가 무엇으로 트레이싱되는지 보고 싶을 때마다 이 `.trace(...).jaxpr` 관용구를 사용하겠습니다. jaxpr에 무엇이 나타나는지 눈여겨보세요. JAX 연산만 있고, 모든 변수에는 JAX 타입이 표시되어 있습니다(`f32[]`는 `float32[]`의 줄임 표기입니다). Python 함수의 다른 정보는 전혀 기록되지 않습니다. 변수 이름도, 주석도 없고, 특히 JAX가 가로채지 않은 부수 효과는 전혀 기록되지 않습니다.

jaxpr을 이용하면 변환이 프로그램을 어떻게 바꾸는지도 정확히 볼 수 있습니다. 다음은 앞서 본 `convolve`를 예제 하나에 적용한 기록입니다:

```{code-cell}
jax.jit(convolve).trace(x, w).jaxpr
```

윈도 세 개, 내적 세 번, 이어 붙이기(concatenate) 한 번입니다. 이제 `vmap`을 적용한 버전을 배치에 적용해 봅시다:

```{code-cell}
jax.jit(jax.vmap(convolve)).trace(xs, ws).jaxpr
```

연산 하나하나까지 똑같은 프로그램입니다. 유일한 차이는 모든 연산에 배치 축이 추가되었다는 점입니다. `f32[5]`는 `f32[2,5]`가 되었고, 각 `f32[3]`은 `f32[2,3]`이 되었으며, 각 `dot_general`에는 배치 차원이 생겼습니다. "`vmap`은 가로챈 각 연산을 배치 버전으로 바꾼다"는 말의 구체적인 의미가 바로 이것입니다. 배치 처리는 배열 수준의 하드웨어 병렬성이 있는 각 연산 *안에서* 일어나고, 프로그램의 크기는 배치 크기와 상관없이 그대로입니다.

이를 Python 반복문 버전인 `manually_batched_convolve`와 비교해 보세요. 이 버전의 기록에는 본문의 전체 복사본이 *배치 원소마다* 들어 있습니다. `dot_general`은 세 개가 아니라 여섯 개이고, 배치 크기에 비례해 늘어납니다:

```{code-cell}
jax.jit(manually_batched_convolve).trace(xs, ws).jaxpr
```

이 설계에서 두 가지 중요한 결과가 따라옵니다.

### 결과 1: 변환하려면 함수를 트레이싱할 수 있어야 합니다

JAX 변환은 트레이싱 메커니즘이 가로채는 연산에만 작동합니다. 트레이싱 가능성을 보장하는 일반적인 충분조건은 *함수적 순수성*입니다. 출력은 입력(인자와 클로저로 캡처한 값)에만 의존하고, 출력은 JAX 연산을 적용해 만들어지며, 부수 효과가 일어나지 않아야 합니다.

순수성은 트레이싱 구현과 상관없이도 가치가 있습니다. 코드를 이해하기 쉬워지고, 컴파일러가 최적화하고 병렬화하고 확장하기도 쉬워집니다. 또한 변환의 의미도 단순하고 명확해집니다. 순수 함수는 수학 함수를 나타내고, 변환은 그 함수에 대한 수학적 연산자입니다. `jax.grad(f)`는 $\nabla f$를 의미하고, `jax.vmap(f)`는 "각 원소에 적용한 $f$"를 의미하므로 어떤 부수 효과가 어떤 순서로 일어나는지 따질 필요가 없습니다. `jax.jit(f)`는 자유롭게 캐싱하고 최적화하면서도 `f`가 반환하는 것과 정확히 같은 결과를 반환한다고 약속할 수 있습니다.

그리고 트레이싱은 이를 좋은 조언에서 실질적인 요구 사항으로 바꿉니다. Python 내장 `print` 호출 같은 함수 안의 부수 효과는 변환된 계산이 실행될 때가 아니라 *트레이싱 시점*에 일어납니다. 앞의 `vmap` 예제가 이미 이를 보여 주었습니다. 배치에는 원소가 세 개 있었지만 `print`는 한 번만 실행되었습니다. `vmap`은 함수를 한 번만 트레이싱하면서 연산을 가로채는 대로 하나씩 변환하기 때문입니다. `jax.jit`에서는 이 효과가 더욱 두드러집니다. 트레이싱 결과가 캐싱되므로, 부수 효과가 첫 번째 호출에서만 일어나고 그 뒤로는 다시 일어나지 않을 수 있습니다. 변환된 코드에서 *런타임* 값을 출력하고 싶다면 전용 도구인 {func}`jax.debug.print`를 사용하세요. {ref}`jax-201-debugging`을 참고하세요.

가변 상태를 읽을 때는 같은 문제가 반대 방향으로 생깁니다. 전역 값은 트레이싱 시점에 상수로 박혀 버리기 쉬우므로, 이후에 그 값을 업데이트해도 변환된 코드는 이를 조용히 무시합니다.

트레이싱 가능한 코드에서 상태를 다루는 방법은 {ref}`jax-101-state`를 참고하세요.

### 결과 2: 트레이싱되는 코드가 데이터 값에 항상 특화될 수는 없습니다

트레이서는 자신이 대신하는 값에 대해 얼마나 알고 있을까요? 이는 변환에 따라 다릅니다. `vmap`의 트레이서는 사실 꽤 많은 것을 알고 있습니다. 트레이싱이 진행되는 동안 값의 배치 전체를 들고 다니기 때문입니다. 트레이서의 `.val` 속성을 통해 트레이싱 도중에 배치를 엿볼 수도 있습니다:

```{code-cell}
# 주의: `.val`은 지원되지 않는 내부 구현이므로 실제 코드에서 의존하지 마세요!
jax.vmap(lambda x: print(x.val))(jnp.arange(3.0))
```

따라서 값이 있을 수도 있습니다. 트레이싱되는 코드가 할 수 없는 일은 그 값에 *특화*되는 것입니다. 적용되는 연산은 배치의 모든 원소에 대해 동작해야 하므로, 트레이싱되는 코드는 특정 원소 하나의 값을 기준으로 특정 제어 흐름 분기를 선택할 수 없습니다. 원소마다 원하는 분기가 다를 수 있는데 트레이싱은 하나만 기록할 수 있습니다:

```{code-cell}
:tags: [raises-exception]

def absolute(x):
  if x > 0:      # 답은 하나여야 하는데, x는 값의 배치 전체를 대신함
    return x
  else:
    return -x

jax.vmap(absolute)(jnp.arange(-2.0, 3.0))
```

오류 메시지에는 해결 방법으로 가는 링크가 있습니다. 데이터에 의존하는 선택은 {func}`jax.numpy.where` 같은 배열 연산으로 표현하세요. 이런 연산은 하나의 분기를 강제하지 않고 원소별로 답을 계산합니다:

```{code-cell}
def absolute(x):
  return jnp.where(x > 0, x, -x)

jax.vmap(absolute)(jnp.arange(-2.0, 3.0))
```

(데이터에 의존하는 반복문이나 더 복잡한 제어 흐름을 위해 JAX는 `jax.lax.cond`와 `jax.lax.scan` 같은 구조적 제어 흐름 연산을 제공합니다. {ref}`jax-201-control-flow`를 참고하세요.)

`jax.jit`은 극단적인 경우입니다. 기록된 프로그램이 해당 JAX 타입의 *모든* 값에 대해 동작해야 하므로, 이때의 트레이서는 값을 전혀 담지 않고 JAX 타입만 담습니다. 같은 제약이 더욱 강력한 이유로 따라옵니다. 애초에 참조할 값이 없기 때문입니다.

반면 JAX 타입에만 의존하는 것은 트레이싱 중에 자유롭게 쓸 수 있습니다. 트레이싱 시점에 평범한 Python 값이기 때문입니다. 고정된 범위에 대한 Python `for` 반복문, 형태(shape)에 대한 `if` 문, 형태 산술은 모두 괜찮습니다. 앞의 `convolve` 함수는 `len(x)`로 범위가 정해지는 Python 반복문을 사용했습니다. 이 반복문은 트레이싱 중에 펼쳐지며, 기록된 연산은 펼친 버전을 직접 작성한 것과 같습니다. `import numpy as np`를 함께 두는 것이 유용한 이유도 여기에 있습니다. 형태에 대한 `np` 연산은 트레이싱 시점에 즉시 실행되므로, "정적 값에 대한 계산"과 "트레이싱되는 계산"(`jnp`)을 구분할 수 있습니다.

(jax-101-grad-control-flow)=
### `grad`는 Python 제어 흐름과 함께 쓸 수 있습니다

`vmap` 트레이서가 값의 배치 전체를 대신하고 `jit` 트레이서가 알맞은 JAX 타입의 임의의 값을 대신한다면, `jax.grad`의 트레이서는 정반대 쪽에 있습니다. `jax.grad`를 단독으로 적용하면, 미분에 필요한 정보와 함께 정확히 하나의 구체적인 값을 담은 트레이서로 함수를 실행합니다. 값이 하나이면 데이터에 의존하는 Python 제어 흐름도 모호하지 않습니다. 따라서 `grad`만 사용한다면 데이터에 의존하는 `if`, `while`, 재귀 등 무엇이든 쓸 수 있습니다:

```{code-cell}
def f(x):
  if x < 3:
    return 3. * x ** 2
  else:
    return -4. * x

print(jax.grad(f)(2.0))  # 3x² 분기를 미분: x=2에서 6x
print(jax.grad(f)(4.0))  # -4x 분기를 미분
```

각 호출은 실제로 선택된 분기를 미분하므로, 손으로 직접 구한 것과 똑같은 구간별 도함수를 얻습니다. 반복 횟수가 데이터에 따라 달라지는 반복문도 괜찮습니다. 다음은 반복 횟수가 입력에 따라 달라지는 뉴턴법 제곱근 계산을 미분하는 예입니다:

```{code-cell}
def sqrt_newton(a):
  x = a
  while abs(x * x - a) > 1e-6:   # 데이터에 의존하는 반복문
    x = 0.5 * (x + a / x)
  return x

print(sqrt_newton(2.0))
print(jax.grad(sqrt_newton)(2.0))  # 1/(2√2) ≈ 0.3536
```

이러한 유연성은 JAX의 계보에서 비롯됩니다. JAX의 자동 미분은 [Autograd](https://github.com/hips/autograd)에서 발전했으며, Autograd의 목적은 바로 분기, 반복문, 클로저를 포함한 평범하고 관용적인 Python 및 NumPy 코드를 미분하는 것이었습니다.

추상적으로 트레이싱하는 변환과 조합하는 순간 제약은 다시 나타납니다. `jax.jit(jax.grad(f))`나 `jax.vmap(jax.grad(f))`에서는 위의 `if`가 다시 실패하므로 `jnp.where`, `lax.cond` 등으로 다시 작성해야 합니다({ref}`jax-201-control-flow`). 이 절충은 이 문서 전체의 구분을 압축해서 보여 줍니다. `grad`만 쓰면 표현할 수 있는 범위가 가장 넓고, 제어 흐름을 명시적으로 만들라고 요구하는 것은 속도를 위한 컴파일입니다.

### `jit`의 자리

{func}`jax.jit`도 같은 트레이싱 메커니즘을 사용하지만, 가로챈 연산을 그 자리에서 바꾸는 대신 모두 기록합니다. 그리고 그 기록을 XLA 컴파일러에 넘겨 연산을 융합한 빠른 기계어 코드를 만들고, 입력의 JAX 타입을 키로 하여 컴파일 결과를 캐싱합니다. 실제로는 데코레이터로 적용하는 경우가 가장 많습니다:

```{code-cell}
@jax.jit          # sum_sq = jax.jit(sum_sq)와 같음
def sum_sq(x):
  return jnp.sum(x ** 2)

sum_sq(jnp.arange(3.0))
```

특정 입력 JAX 타입 조합으로 처음 호출할 때는 트레이싱과 컴파일 비용이 듭니다. 이후의 호출은 곧바로 컴파일된 코드로 넘어갑니다. `jit`에 대한 나머지 이야기는 성능에 관한 것(컴파일, 캐싱과 재트레이싱, 정적 인자, 비동기 디스패치)이며, 성능과 확장을 다루는 문서가 바로 여기서 시작합니다. {ref}`jax-201-jit`을 참고하세요.

## 다음 단계

실제 프로그램은 배열만이 아니라 파라미터 딕셔너리, 배치 리스트, 중첩된 설정처럼 더 풍부한 구조를 주고받습니다. 다음 페이지인 {ref}`jax-101-pytrees`에서는 JAX가 이러한 구조를 어떻게 다루는지 보여 줍니다.
