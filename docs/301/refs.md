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

(jax-301-refs)=
# ref를 사용하는 자동 미분

<!--* freshness: { reviewed: '2026-07-10' } *-->

ref({ref}`jax-101-refs`에서 소개한 JAX의 가변 배열)는 불변 값으로는 표현할 수 없는 방식으로 자동 미분과 상호작용합니다. 역방향 패스에서 데이터를 꺼내고, 여러 기여분의 기울기를 제자리에서 누적하고, 가변 상태 자체에 대해 미분할 수 있습니다. 이 페이지에서는 이런 상호작용을 자세히 다루고, 마지막으로 ref를 사용해 `jax.lax.scan`의 고정된 접근 패턴을 완화하는 레시피를 소개합니다.

```{code-cell}
import jax
import jax.numpy as jnp
```

## `Ref`와 자동 미분

순수 함수에는 내부에서 배열 ref를 사용하더라도 전과 다름없이 자동 미분을 적용할 수 있습니다. 예를 들면 다음과 같습니다:

```{code-cell}
@jax.jit
def pure(x):
  ref = jax.new_ref(x)
  ref[...] = ref[...] + ref[...]
  return ref[...]

print(jax.grad(pure)(3.0))  # 2.0
```

배열 ref를 인자로 받는 함수에도 자동 미분을 적용할 수 있습니다. 가장 단순한 경우는 이런 ref 인자가 데이터를 옮기는 통로 역할만 하고 미분에는 관여하지 않는 경우입니다. 예를 들어 `jax.grad`는 기본적으로 함수의 첫 번째 인자에 대해 미분하므로, 다른 위치의 ref 인자는 그대로 통과합니다. 이런 통로용 ref에는 미분 대상이 아닌 값만 쓸 수 있습니다:

```{code-cell}
# jax.grad를 적용하면 오류: 미분 대상인 값을 통로용 ref에 씁니다
def bad(x, some_plumbing_ref):
  y = x + x
  some_plumbing_ref[...] += y
  return y

# 문제없음
def good(x, some_plumbing_ref):
  y = x + x
  some_plumbing_ref[...] += jax.lax.stop_gradient(y)
  return y
```

ref 타입 인자에 *대해* 미분하는 것은 다른 문제입니다. ref에 대한 기울기 자체가 ref에 저장되어야 하므로, (`argnums` 등으로) `jax.grad`가 ref 타입 인자를 가리키게 하면 오류가 발생합니다. 대신 아래에서 설명하는 `jax.vjp`와 `with_refs`를 사용하세요.

통로용 ref를 {func}`~jax.custom_vjp`와 결합하면 미분되는 함수의 역방향 패스에서 데이터를 꺼낼 수 있습니다. (순수 함수형이면서 기본적으로 데이터를 버리는 대안은 hijax 프리미티브를 사용한 역방향 패스 로깅, {ref}`jax-301-bwd-logging`을 참고하세요.)

```{code-cell}
# 먼저 헬퍼 `stash_grads`를 정의합니다:

@jax.custom_vjp
def stash_grads(grads_ref, x):
  return x

def stash_grads_fwd(grads_ref, x):
  return x, grads_ref

def stash_grads_bwd(grads_ref, g):
  grads_ref[...] = g
  return None, g

stash_grads.defvjp(stash_grads_fwd, stash_grads_bwd)
```

```{code-cell}
# 이제 `stash_grads`로 중간 기울기를 보관합니다:

def f(x, grads_ref):
  x = stash_grads(grads_ref, x)
  x = jnp.sin(x)
  return x

grads_ref = jax.new_ref(0.)
jax.grad(f)(1., grads_ref)
print(grads_ref)  # Ref(0.54), 보관 지점의 기울기: cos(1.)
```

여기서 `stash_grads_fwd`가 `Ref`를 반환한다는 점에 주목하세요. 이는 `custom_vjp`의 fwd 규칙에만 특별히 허용되는 것으로, 실제로는 fwd 규칙과 bwd 규칙이 어떤 ref 인자를 공유하는지 나타내는 문법입니다. 따라서 fwd 규칙이 반환하는 ref는 모두 그 fwd 규칙의 인자여야 합니다.

## `Ref` 인자에 대해 미분하기

위의 통로용 ref는 계산에서 데이터를 꺼내 나를 뿐이고, 이를 통해 기울기가 흐르지는 않습니다. ref 인자에 *대해* 미분할 수도 있습니다. `Ref` 타입 입력에 대한 기울기 자체가 `Ref` 타입이므로 여기에는 `jax.grad`를 사용할 수 없습니다. 대신 `jax.vjp`를 사용하고, `with_refs` 메서드로 VJP 함수에 기울기 ref를 바인딩합니다:

```{code-cell}
def f(x_ref):
  return x_ref[...] ** 2

x_ref = jax.new_ref(2.)
y, f_vjp = jax.vjp(f, x_ref)

x_grad_ref = jax.new_ref(0.)
f_vjp.with_refs(x_grad_ref)(1.0)  # 기울기 ref를 바인딩한 다음 VJP를 적용합니다
print(x_grad_ref)  # Ref(4.)
```

여기서 `with_refs`는 미분된 함수의 인자마다 항목을 하나씩 받아, 그 기울기 ref들이 바인딩된 새 VJP 함수를 반환합니다. ref 인자에 대해 미분할 때는 반드시 `with_refs`를 사용해야 합니다. 기울기를 누적할 ref가 필요하므로, ref를 바인딩하지 않고 VJP 함수를 호출하면 오류가 발생합니다:

```{code-cell}
_, f_vjp = jax.vjp(f, jax.new_ref(2.))
try:
  f_vjp(1.0)  # 오류! ref 타입 인자의 기울기에 바인딩된 ref가 없습니다
except Exception as e:
  print(e)  # ... gradient must be accumulated into a ref ... `with_refs` ...
```

기울기는 `+=`로 바인딩된 ref에 누적됩니다. 즉 ref에 이미 들어 있는 값을 덮어쓰지 않고 거기에 더합니다:

```{code-cell}
x_grad_ref = jax.new_ref(100.)
_, f_vjp = jax.vjp(f, jax.new_ref(2.))
f_vjp.with_refs(x_grad_ref)(1.0)
print(x_grad_ref)  # Ref(104.), 즉 100. + 4.: 덮어쓰지 않고 누적됩니다
```

값을 설정하지 않고 누적하는 것이 이상한 선택처럼 보일 수 있지만, 덕분에 아래 예제에서처럼 추가 메모리 트래픽 없이 기울기 ref 하나에 여러 역방향 패스의 기여분을 모을 수 있습니다.

미분되는 함수 안에서 ref 인자를 제자리 업데이트하면 그 업데이트도 함께 미분됩니다. 결과는 ref의 초깃값에 대한 기울기입니다:

```{code-cell}
def g(x_ref):
  x_ref[...] = jnp.sin(x_ref[...])
  return x_ref[...] ** 2

x_ref = jax.new_ref(2.)
_, g_vjp = jax.vjp(g, x_ref)  # g를 실행하므로 여기서 x_ref가 제자리에서 업데이트됩니다
g_grad_ref = jax.new_ref(0.)
g_vjp.with_refs(g_grad_ref)(1.0)
print(g_grad_ref)  # Ref(-0.757), 즉 2*sin(2)*cos(2)
```

## 값 인자를 위한 기울기 ref

일반적인 `Array` 인자에 대해 미분할 때는 `with_refs`를 꼭 쓸 필요는 없습니다. VJP 함수를 직접 호출해 평소처럼 기울기를 값으로 돌려받을 수도 있고, ref를 바인딩해 기울기를 그 ref에 제자리로 누적할 수도 있습니다:

```{code-cell}
_, sin_vjp = jax.vjp(jnp.sin, 1.0)
x_bar, = sin_vjp(1.0)  # 일반적인 방식: 기울기를 값으로 반환합니다
print(x_bar)  # 0.54

grad_ref = jax.new_ref(0.)
_, sin_vjp = jax.vjp(jnp.sin, 1.0)
sin_vjp.with_refs(grad_ref)(1.0)  # 기울기가 grad_ref에 누적됩니다
print(grad_ref)  # Ref(0.54)
```

두 방식을 섞어 쓸 수도 있습니다. `with_refs`의 각 항목은 다음 중 하나입니다:

* `Ref`: 이 인자의 기울기를 ref에 제자리로 누적합니다(이때 VJP를 호출하면 해당 위치에 `jax.ad.GradRef()` 자리표시자가 반환됩니다).
* `jax.ad.GradValue()`: 이 인자의 기울기를 평소처럼 값으로 반환합니다(기본값).
* `jax.ad.DontWant()`: 이 인자의 기울기를 아예 계산하지 않습니다(VJP를 호출하면 해당 위치에 `jax.ad.DidntWant()` 자리표시자가 반환됩니다. 자세한 내용은 아래에서 다룹니다).

여기서 기울기 ref를 사용하는 이유 중 하나는 희소성을 활용하기 위해서입니다. 입력을 슬라이싱하는 함수를 미분한다고 해 봅시다:

```{code-cell}
@jax.jit
def take(x, i):
  return x[i]

x = jnp.arange(10.)

_, take_vjp = jax.vjp(take, x, 3)
x_bar, _ = take_vjp(1.0)
print(x_bar)  # [0., 0., 0., 1., 0., 0., 0., 0., 0., 0.]
```

`x`에 대한 기울기는 원-핫입니다. 역방향 패스는 0으로 채운 밀집 배열을 실제로 만든 다음 그중 원소 하나만 설정합니다. 희소 접근을 반복하는 루프에서처럼 이런 기울기를 많이 계산해 합산한다면, 각 기여분은 원소 하나만 건드리는데도 매번 밀집 배열 하나만큼의 메모리 트래픽을 치르게 됩니다.

대신 `with_refs`로 기울기 ref를 바인딩하면, 각 역방향 패스는 필요한 곳에만 쓰는 희소한 제자리 덧셈 업데이트를 수행합니다:

```{code-cell}
grad_ref = jax.new_ref(jnp.zeros(10))

for i in [3, 5, 3]:
  _, take_vjp = jax.vjp(take, x, i)
  take_vjp.with_refs(grad_ref, jax.ad.GradValue())(1.0)  # i에 대한 기울기 ref는 없음

print(grad_ref)  # Ref([0., 0., 0., 2., 0., 1., 0., 0., 0., 0.])
```

VJP를 한 번 적용할 때의 jaxpr을 살펴보면 업데이트가 희소하다는 것을 확인할 수 있습니다:

```{code-cell}
@jax.make_jaxpr
def take_vjp_jaxpr():
  _, take_vjp = jax.vjp(take, x, 3)
  take_vjp.with_refs(grad_ref, jax.ad.GradValue())(1.0)

print(take_vjp_jaxpr())
```

역방향 패스는 결국 `b[c:c+1] += j`, 즉 기울기 ref의 원소 하나에 대한 제자리 덧셈 업데이트로 귀결되며, 밀집 원-핫 배열은 만들지 않습니다.

어떻게 이런 일이 가능할까요? 전치 과정에서 각 프리미티브의 역방향 규칙은 입력마다 *기울기 누적기*(gradient accumulator)를 전달받으며, 기울기 ref가 바인딩되어 있으면 누적기는 그 ref를 저장소로 사용합니다. (위의 인덱싱을 구현하는) `dynamic_slice` 같은 내장 프리미티브는 ref를 사용하는 누적기인지 확인한 뒤, 자신이 건드린 항목에만 제자리 덧셈 업데이트를 수행합니다. hijax로 커스텀 도함수를 정의한다면 직접 만든 프리미티브도 똑같이 동작하게 할 수 있습니다. 편의용 래퍼인 `vjp_bwd_retval` 대신 범용 `vjp_bwd` 메서드를 구현하고, `RefAccum`인 경우를 제자리 업데이트로 처리하면 됩니다. 자세한 내용과 실제 예제는 {ref}`jax-301-vjp-bwd-accums`를 참고하세요.

## `DontWant`: 필요 없는 기울기 건너뛰기

`jax.vjp`가 반환하는 VJP 함수는 미분된 함수의 모든 인자에 대한 기울기를 계산합니다. 하지만 데이터가 아니라 파라미터에 대해서만 미분할 때처럼 모든 기울기가 필요하지는 않은 경우도 있습니다. 어떤 인자에 `jax.ad.DontWant()`를 전달하면 역방향 패스가 그 인자의 기울기를 아예 계산하지 않습니다. `jax.vjp`에서 이것이 하는 역할은 `jax.grad`에서 `argnums`가 하는 역할과 같습니다:

```{code-cell}
def predict(W, x):
  return W @ x

W = jnp.ones((4, 4))
x = jnp.ones(4)

_, f_vjp = jax.vjp(predict, W, x)
W_bar, x_bar = f_vjp.with_refs(jax.ad.GradValue(), jax.ad.DontWant())(jnp.ones(4))
print(W_bar[0])  # [1., 1., 1., 1.]
print(x_bar)  # DidntWant()
```

이는 일종의 즉시 실행되는 죽은 코드 제거(dead code elimination)처럼 역방향 패스의 작업을 실질적으로 줄여 줄 수 있습니다. 전치 규칙은 `DontWant`인지 확인하여 해당 코탄젠트의 계산을 건너뛸 수 있습니다. 예를 들어 행렬 곱셈의 전치는 보통 피연산자마다 하나씩, 두 개의 내적을 계산하지만, `DontWant`가 있으면 하나만 계산합니다. VJP를 적용한 각 jaxpr에서 `dot_general` 연산의 수를 세어 보면 이를 확인할 수 있습니다:

```{code-cell}
_, f_vjp = jax.vjp(predict, W, x)
both = jax.make_jaxpr(lambda: f_vjp(jnp.ones(4)))()
only_W = jax.make_jaxpr(
    lambda: f_vjp.with_refs(jax.ad.GradValue(), jax.ad.DontWant())(jnp.ones(4)))()

print(str(both).count('dot_general'))    # 2, 기울기마다 내적 하나
print(str(only_W).count('dot_general'))  # 1, x_bar를 위한 내적은 건너뜀
```

## 예제: 마이크로배치에 걸친 기울기 누적

이제 지금까지의 내용을 결합한 좀 더 현실적인 레시피를 살펴보겠습니다. 파이프라인 학습에서는 배치를 마이크로배치로 나누고, 마이크로배치 하나씩 순방향 패스와 역방향 패스를 실행하면서 가중치 기울기를 누적하는 경우가 많습니다. `with_refs`를 사용하면 각 마이크로배치의 역방향 패스가 고정된 기울기 버퍼 하나에 직접 누적합니다:

```{code-cell}
NUM_LAYERS = 3
NUM_MUBATCHES = 5
MUBATCH_SIZE = 7

def mubatch_loss(Ws, xs):
  # 레이어에 대한 안쪽 루프
  act, _ = jax.lax.scan(lambda x, W: (jnp.dot(x, W), None), xs, Ws)
  return jnp.mean(act)

def process_batch(Ws, xs_batch):
  grad_acc = jax.new_ref(jnp.zeros_like(Ws))

  def process_mubatch(_, xs):
    loss, f_vjp = jax.vjp(lambda Ws: mubatch_loss(Ws, xs), Ws)
    f_vjp.with_refs(grad_acc)(jnp.ones_like(loss))  # 제자리에서 누적합니다
    return (), loss

  xs_mubatches = xs_batch.reshape(NUM_MUBATCHES, MUBATCH_SIZE, -1)
  # 마이크로배치에 대한 바깥쪽 루프
  (), losses = jax.lax.scan(process_mubatch, (), xs_mubatches)
  return jax.freeze(grad_acc), losses

Ws = jnp.ones((NUM_LAYERS, 4, 4))
xs_batch = jnp.ones((NUM_MUBATCHES * MUBATCH_SIZE, 4))
grads, losses = process_batch(Ws, xs_batch)
```

바깥쪽 scan은 반복할 때마다 마이크로배치 하나에 대한 순방향 패스와 역방향 패스를 실행하고, `with_refs(grad_acc)` 덕분에 역방향 패스는 그 마이크로배치의 기울기 기여분을 `grad_acc`에 바로 더합니다. scan의 본문은 `grad_acc`를 클로저로 캡처하는데, `scan`에서는 괜찮지만 `vmap`이나 `shard_map`에서는 허용되지 않는다는 점에 유의하세요({ref}`jax-101-refs`의 ref 제약 사항 참고). 모든 마이크로배치를 처리한 뒤에는 누적기를 `freeze`하여 전체 배치의 기울기를 불변 `Array`로 얻습니다.

결과는 합산한 손실을 직접 미분했을 때와 같습니다:

```{code-cell}
xs_mubatches = xs_batch.reshape(NUM_MUBATCHES, MUBATCH_SIZE, -1)
grads_expected = jax.grad(
    lambda Ws: sum(mubatch_loss(Ws, xs) for xs in xs_mubatches))(Ws)
print(jnp.allclose(grads, grads_expected, atol=1e-3, rtol=1e-3))  # True
```

하지만 그 버전과 달리, ref 기반 버전은 마이크로배치마다 모델 전체의 기울기를 만들지 않습니다. 처리하는 마이크로배치가 몇 개든, 각 레이어의 기여분은 한 번만 할당한 기울기 버퍼 하나에 곧바로 더해집니다.

## `scan`을 작성하는 새로운 방법, `foreach`

`jax.lax.scan`은 스캔하는 입력과 출력에 대해 고정된 접근 패턴이 내장된 루프 구성 요소입니다. 접근 패턴이 내장된 것은 자동 미분 때문입니다. 불변 입력을 직접 슬라이싱하면, 앞의 `take` 예제에서처럼 역방향 모드 자동 미분이 원-핫 기울기를 만들어 합산하게 되는데, 이는 점근적으로 비효율적일 수 있습니다. [Dex 논문의 5.3.3절](https://arxiv.org/pdf/2104.05372)을 참고하세요.

하지만 `Ref`의 슬라이스를 읽을 때는 이런 효율성 문제가 없습니다. 역방향 모드 자동 미분에서 이 읽기는 항상 제자리 누적 연산이 되기 때문입니다. 따라서 더 이상 `scan`의 고정된 접근 패턴에 얽매일 필요가 없고, 비순차적 접근 등을 하는 더 유연한 루프를 작성할 수 있습니다.

게다가 값을 변경할 수 있으면 몇 가지 문법적 기교도 쓸 수 있습니다. 다음의 `foreach` 데코레이터 레시피가 그 예입니다:

```{code-cell}
import jax
import jax.numpy as jnp
from jax.lax import scan

def foreach(*args):
  def decorator(body):
    return scan(lambda _, elts: (None, body(*elts)), None, args)[1]
  return decorator
```

```{code-cell}
r = jax.new_ref(0)
xs = jnp.arange(10)

@foreach(xs)
def ys(x):
  r[...] += x
  return x * 2

print(r)   # Ref(45, dtype=int32)
print(ys)  # [ 0  2  4  6  8 10 12 14 16 18]
```

여기서 루프는 즉시 실행되어 `r`을 제자리에서 업데이트하고, 본문의 출력을 쌓은 결과를 `ys`에 바인딩합니다.

### 반복마다 원소를 둘 이상 읽기

데이터 자체가 아니라 인덱스를 순회하면, 반복마다 ref에서 필요한 것을 무엇이든 읽을 수 있습니다. `scan`의 접근 패턴으로는 다루기 까다로운 흔한 경우로 `x[n]`과 `x[n-1]`이 모두 필요한 루프가 있습니다. `scan`에서는 입력을 서로 어긋나게 한 두 복사본 `(xs[1:], xs[:-1])`을 스캔하거나, 이전 원소를 루프 carry로 넘겨야 합니다. ref를 사용하면 반복마다 둘 다 그냥 읽으면 됩니다. 다음은 1차 고역 통과 필터 $y_n = \alpha (y_{n-1} + x_n - x_{n-1})$이며, 상태도 ref에 저장합니다:

```{code-cell}
def highpass(xs, alpha=0.9):
  xs_ref = jax.new_ref(xs)
  y_ref = jax.new_ref(0.)

  @foreach(jnp.arange(1, len(xs)))
  def ys(n):
    y_ref[...] = alpha * (y_ref[...] + xs_ref[n] - xs_ref[n - 1])
    return y_ref[...]

  return ys
```

이 결과는 어긋나게 한 복사본을 묶어 사용하는 `scan` 버전과 일치하며, 기울기도 마찬가지입니다:

```{code-cell}
def highpass_scan(xs, alpha=0.9):
  def step(y, x_and_prev):
    x, x_prev = x_and_prev
    y = alpha * (y + x - x_prev)
    return y, y
  return scan(step, 0., (xs[1:], xs[:-1]))[1]

xs = jnp.sin(jnp.arange(8.)) + jnp.arange(8.) / 4
loss = lambda f: lambda xs: jnp.sum(f(xs) ** 2)
print(jnp.allclose(highpass(xs), highpass_scan(xs)))
print(jnp.allclose(jax.grad(loss(highpass))(xs),
                   jax.grad(loss(highpass_scan))(xs)))
```

역방향 패스도 바라던 그대로입니다:

```{code-cell}
ys, highpass_vjp = jax.vjp(highpass, xs)
print(jax.make_jaxpr(highpass_vjp)(jnp.ones_like(ys)))
```

역순 scan은 반복할 때마다 `f32[8]` 기울기 ref 하나에서 정확히 두 항목, 즉 `x[n]`에 해당하는 `h[j]`와 `x[n-1]`에 해당하는 `h[k]`에만 값을 더합니다. 입력을 어긋나게 복사하지도 않고 원-핫 배열을 만들지도 않습니다. `x[n-2]`, `x[n-1]`, `x[n]`을 함께 읽는 경우처럼 이웃의 집합이 고정되어 있다면 무엇이든 같은 방법을 쓸 수 있습니다.
