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

(jax-301-remat)=
# `jax.checkpoint`(`jax.remat`)를 사용한 기울기 체크포인팅

<!--* freshness: { reviewed: '2026-07-10' } *-->

함수를 역방향 모드로 미분하면, JAX의 자동 미분은 *잔차*(residual)라고 하는 순방향 패스의 중간값을 저장해 두었다가 역방향 패스에서 사용합니다. 큰 모델에서는 잔차가 차지하는 메모리가 주된 메모리 문제인 경우가 많습니다. {func}`jax.checkpoint` 데코레이터(별칭은 {func}`jax.remat`)를 사용하면 어떤 중간값을 저장하고 어떤 중간값을 *재계산*(rematerialization)할지, 즉 역방향 패스에서 다시 계산할지 제어할 수 있습니다. 메모리를 아끼는 대신 FLOP을 더 쓰는 셈입니다.

이 페이지에서는 JAX의 새로운 재계산 구현을 설명합니다. 이 구현은 `jax_remat3` 플래그로 활성화하며, 앞으로 기본값이 될 예정입니다:

```{code-cell}
import jax

jax.config.update('jax_remat3', True)

import jax.numpy as jnp
```

## 무엇이 저장되는지 살펴보기

작은 3층 네트워크를 생각해 봅시다:

```{code-cell}
def g(W, x):
  y = jnp.dot(W, x)
  return jnp.sin(y)

def f(W1, W2, W3, x):
  x = g(W1, x)
  x = g(W2, x)
  x = g(W3, x)
  return x

W1 = jnp.ones((5, 4))
W2 = jnp.ones((6, 5))
W3 = jnp.ones((7, 6))
x = jnp.ones(4)

# `jax.grad(f)(W1, W2, W3, x)`를 평가할 때 순방향 패스에서
# 저장될 '잔차' 값을 살펴봅니다.
from jax.ad_checkpoint import print_saved_residuals
print_saved_residuals(f, W1, W2, W3, x)
```

{func}`jax.checkpoint`를 데코레이터로 붙이거나 특정 적용 지점에서 하위 함수에 적용하면, JAX가 그 하위 함수의 잔차를 전혀 저장하지 않게 됩니다. 대신 {func}`jax.checkpoint`를 적용한 함수의 입력만 저장될 수 있고, 역방향 패스에서 소비하는 잔차는 필요할 때 이 입력에서 다시 계산합니다:

```{code-cell}
def f2(W1, W2, W3, x):
  x = jax.checkpoint(g)(W1, x)
  x = jax.checkpoint(g)(W2, x)
  x = jax.checkpoint(g)(W3, x)
  return x

print_saved_residuals(f2, W1, W2, W3, x)
```

여기서는 두 `sin` 적용의 출력이 저장됩니다. 이 출력이 이후에 적용되는 체크포인트된 `g`의 입력이고, {func}`jax.checkpoint`를 적용한 함수의 입력은 저장될 수 있기 때문입니다. 하지만 `cos`의 출력은 하나도 저장되지 않습니다.

미분할 함수를 수정하지 않고 무엇을 저장할지 제어하려면, 관심 있는 값에 {func}`jax.ad_checkpoint.checkpoint_name`으로 이름을 붙이고 재계산 *정책*(policy)으로 그 이름 중에서 선택하세요:

```{code-cell}
from jax.ad_checkpoint import checkpoint_name

def f3(W1, W2, W3, x):
  x = checkpoint_name(g(W1, x), name='a')
  x = checkpoint_name(g(W2, x), name='b')
  x = checkpoint_name(g(W3, x), name='c')
  return x

f3 = jax.checkpoint(f3, policy=jax.checkpoint_policies.save_only_these_names('a'))
print_saved_residuals(f3, W1, W2, W3, x)
```

이런 간단한 예제로 실험할 때는, 여기서 정의하는 커스텀 유틸리티 `print_fwd_bwd`로 무슨 일이 일어나는지 더 자세히 볼 수 있습니다:

```{code-cell}
from jax.tree_util import tree_flatten, tree_unflatten

from rich.console import Console
from rich.table import Table
import rich.text

def print_fwd_bwd(f, *args, **kwargs) -> None:
  args, in_tree = tree_flatten((args, kwargs))

  def f_(*args):
    args, kwargs = tree_unflatten(in_tree, args)
    return f(*args, **kwargs)

  fwd = jax.jit(lambda *args: jax.vjp(f_, *args)).trace(*args).jaxpr.jaxpr

  y, f_vjp = jax.vjp(f_, *args)
  res, in_tree = tree_flatten(f_vjp)

  def g_(*args):
    *res, y = args
    f_vjp = tree_unflatten(in_tree, res)
    return f_vjp(y)

  bwd = jax.jit(g_).trace(*res, y).jaxpr.jaxpr

  table = Table(show_header=False, show_lines=True, padding=(1, 2, 0, 2), box=None)
  table.add_row("[bold green]forward computation:",
                "[bold green]backward computation:")
  table.add_row(rich.text.Text.from_ansi(str(fwd)),
                rich.text.Text.from_ansi(str(bwd)))
  console = Console(width=240, force_jupyter=True)
  console.print(table)

def _renderable_repr(self):
  return self.html
rich.jupyter.JupyterRenderable._repr_html_ = _renderable_repr
```

```{code-cell}
# `jax.checkpoint`를 사용하지 않을 때:
print_fwd_bwd(f, W1, W2, W3, x)
```

```{code-cell}
# save_only_these_names 정책으로 `jax.checkpoint`를 사용할 때:
print_fwd_bwd(f3, W1, W2, W3, x)
```

## 차근차근 생각해 봅시다

### `jax.checkpoint` 기초

{func}`jax.linearize`와 {func}`jax.vjp`에서는 일부 값을 언제 어떻게 계산할지에 선택의 여지가 있습니다. 어떤 선택을 하느냐에 따라 메모리 사용량과 FLOP을 맞바꿀 수 있습니다. JAX에서는 {func}`jax.checkpoint`로 이런 선택을 제어할 수 있습니다.

그중 하나는 야코비안 계수를 입력이 준비되자마자 순방향 패스에서 계산할지, 아니면 계수가 필요해지기 직전에 역방향 패스에서 계산할지입니다. `sin_vjp` 예제를 생각해 봅시다:

```{code-cell}
def sin_vjp(x):
  y = jnp.sin(x)
  cos_x = jnp.cos(x)
  return y, lambda y_bar: cos_x * y_bar
```

`jnp.cos(x)`의 값을 순방향 패스가 아니라 역방향 패스에서 계산하는 것도 올바른 구현입니다:

```{code-cell}
def sin_vjp2(x):
  y = jnp.sin(x)
  return y, lambda y_bar: jnp.cos(x) * y_bar
```

이 함수의 경우 두 버전이 사용하는 메모리의 양은 같습니다. 다만 프라이멀 계산(순방향 패스)의 FLOP은 줄고 코탄젠트 계산(역방향 패스)의 FLOP은 늘었습니다.

함수 합성에도 또 다른 선택지가 있습니다. 두 함수의 합성에 대한 VJP 규칙을 떠올려 봅시다:

```{code-cell}
def f(x):
  y = g(x)
  z = h(y)
  return z

def f_vjp(x):
  y, g_vjp = jax.vjp(g, x)
  z, h_vjp = jax.vjp(h, y)
  def f_bwd(z_bar):
    y_bar, = h_vjp(z_bar)
    x_bar, = g_vjp(y_bar)
    return x_bar
  return z, f_bwd
```

다음과 같이 할 수도 있습니다:

```{code-cell}
def f_vjp_checkpoint(x):
  y = g(x)
  z, h_vjp = jax.vjp(h, y)
  def f_bwd2(z_bar):
    y_bar, = h_vjp(z_bar)
    _, g_vjp = jax.vjp(g, x)
    x_bar, = g_vjp(y_bar)
    return x_bar
  return z, f_bwd2
```

말로 설명하면, 이 대안 구현은 `g_vjp`나 그 클로저에 담긴 잔차 값을 순방향 패스에서 계산하지 않고 역방향 패스 `f_bwd2`에서만 계산합니다. 따라서 `f_vjp_checkpoint`는 메모리가 덜 필요합니다. `g`와 `h`의 잔차에 필요한 메모리가 서로 비슷하고 각각 `x`보다 훨씬 크다면, `f_vjp_checkpoint(x)`가 만드는 함수에는 `f_vjp(x)`가 만드는 함수의 절반만큼만 메모리가 필요합니다.

그 대가는 중복 작업입니다. `f_bwd2`에서 `jax.vjp(g, x)`의 일부로 `g(x)`를 다시 평가해야 하는데, 그 값은 그냥 버려집니다(`_, g_vjp = jax.vjp(g, x)` 줄의 밑줄 변수에 들어갑니다).

VJP 함수를 직접 작성하지 않고도 자동 미분에서 이런 VJP 동작을 얻을 수 있습니다. 원래 함수 `f`를 {func}`jax.checkpoint`를 사용해 다음과 같이 다르게 정의하면 됩니다:

```{code-cell}
def f_checkpoint(x):
  y = jax.checkpoint(g)(x)
  z = h(y)
  return z
```

다시 말해, `f` 자체가 아니라 `f`의 첫 번째 단계인 `g`에 {func}`jax.checkpoint`를 적용합니다. 이렇게 하면 `jax.grad(f_checkpoint)(x)`를 평가할 때 다음과 같이 계산합니다:

1. `g`의 순방향 패스를 실행하고 잔차 값은 버립니다.
2. `h`의 순방향 패스를 실행하고 잔차를 저장합니다.
3. `h`의 역방향 패스를 실행하면서 2단계의 잔차를 소비합니다.
4. `g`의 순방향 패스를 다시 실행하고 잔차를 저장합니다.
5. `g`의 역방향 패스를 실행하면서 4단계의 잔차를 소비합니다.

즉, `jax.grad(f_checkpoint)(x)`를 평가하면 다음과 같은 계산이 됩니다:

```{code-cell}
def f_checkpoint_grad(x):
  y = g(x)                  # 1단계
  z, h_vjp = jax.vjp(h, y)  # 2단계
  y_bar, = h_vjp(1.0)       # 3단계
  _, g_vjp = jax.vjp(g, x)  # 4단계
  x_bar, = g_vjp(y_bar)     # 5단계
  return x_bar
```

일반적으로 `jax.checkpoint(foo)`는 `foo`와 입출력 동작이 같은 새 함수이지만 자동 미분에서는 다르게 동작합니다. 특히 {func}`jax.linearize`와 {func}`jax.vjp`(그리고 {func}`jax.grad` 같은 그 래퍼)에서 다르게 동작하며, {func}`jax.jvp`에서는 그렇지 않습니다. 미분하면 {func}`jax.checkpoint`를 적용한 함수의 입력만 순방향 패스에서 저장됩니다. 잔차(`foo`의 중간값과 역방향 패스에 필요한 야코비안 계수 값)는 역방향 패스에서 다시 계산됩니다.

미분하려는 함수가 `f = lambda x: h(g(x))`라면(다시 말해 `jax.grad(f)`를 적용하려 한다면), {func}`jax.checkpoint`를 `f` 자체에 적용해도 메모리가 전혀 절약되지 않는다는 점에 유의하세요. `jax.grad(jax.checkpoint(f))(x)`를 평가하면 다음과 같이 계산하기 때문입니다:

1. 순방향 패스를 실행하고 모든 잔차를 버립니다.
2. 곧바로 순방향 패스를 다시 실행하고 잔차를 저장합니다.
3. 역방향 패스를 실행하면서 2단계의 잔차를 소비합니다.

코드로 나타내면 다음과 비슷합니다:

```{code-cell}
def f_grad_bad(x):
  _ = f(x)                  # 1단계
  _, f_vjp = jax.vjp(f, x)  # 2단계
  x_bar, = f_vjp(1.0)       # 3단계
  return x_bar
```

`f`의 두 번째 단계인 `h`에 {func}`jax.checkpoint`를 적용해도 메모리는 절약되지 않습니다. `jax.grad(lambda x: jax.checkpoint(h)(g(x)))`를 평가하면 다음과 같이 계산하기 때문입니다:

1. `g`의 순방향 패스를 실행하고 잔차를 저장합니다.
2. `h`의 순방향 패스를 실행하고 잔차를 버립니다.
3. 곧바로 `h`의 순방향 패스를 다시 실행하고 잔차를 저장합니다.
4. `h`의 역방향 패스를 실행하면서 3단계의 잔차를 소비합니다.
5. `g`의 역방향 패스를 실행하면서 1단계의 잔차를 소비합니다.

코드로 나타내면 다음과 비슷합니다:

```{code-cell}
def f_grad_bad2(x):
  y, g_vjp = jax.vjp(g, x)  # 1단계
  z = h(y)                  # 2단계
  _, h_vjp = jax.vjp(h, y)  # 3단계
  y_bar, = h_vjp(1.0)       # 4단계
  x_bar, = g_vjp(y_bar)     # 5단계
  return x_bar
```

조금 더 일반화해서, `f = lambda x: f3(f2(f1(x)))`처럼 함수를 연쇄적으로 합성했고 `jax.grad(f)`를 평가하려 한다면 다음과 같이 정리할 수 있습니다:

* 함수 `f` 전체에는 {func}`jax.checkpoint`를 적용하지 않아야 합니다. 메모리가 전혀 절약되지 않고 쓸데없는 재계산만 하기 때문입니다.
* 마지막 하위 함수 `f3`에도 {func}`jax.checkpoint`를 적용하지 않아야 합니다. 역시 메모리가 전혀 절약되지 않고 쓸데없는 재계산만 하기 때문입니다.
* `f1`, `f2` 또는 이 둘의 합성인 `lambda x: f2(f1(x))`에는 {func}`jax.checkpoint`를 적용할 수 있습니다. 어느 쪽이든 메모리를 절약할 수 있고, 메모리와 재계산 사이의 서로 다른 절충점을 나타냅니다.

### 정책: 저장할 수 있는 값에 이름 붙이기

지금까지 본 것처럼, {func}`jax.checkpoint`를 사용하면 한쪽 극단에서 다른 쪽 극단으로 바뀝니다:

* {func}`jax.checkpoint`가 없으면, JAX의 자동 미분은 가능한 한 모든 것을 순방향 패스에서 계산하고 역방향 패스를 위해 저장하는 경향이 있습니다.
* {func}`jax.checkpoint` 데코레이터를 붙이면, 반대로 순방향 패스에서는 가능한 한 적게 계산하고 값이 필요할 때 역방향 패스에서 다시 계산합니다.

이 두 극단 사이에서 일부만 저장하고 나머지는 저장하지 않으려면 {func}`jax.checkpoint`의 `policy` 인자를 사용합니다. 정책은 어떤 값을 잔차로 저장해도 되는지 지정하며, 나머지는 모두 다시 계산합니다. 다음 두 단계를 거칩니다:

1. 미분할 함수 안에서 {func}`jax.ad_checkpoint.checkpoint_name`으로 **값에 이름을 붙입니다**. `checkpoint_name` 자체는 레이블을 붙이는 항등 함수입니다.
2. {obj}`jax.checkpoint_policies`에 있는 생성자 중 하나를 사용해, 정책에서 **이름을 선택합니다**:

   * `save_only_these_names(*names)`: 이 이름을 가진 값은 저장할 수 있고, 나머지는 모두 다시 계산합니다.
   * `save_any_names_but_these(*names)`: 이 이름을 제외하고 *이름이 있는* 모든 값을 저장할 수 있습니다.
   * `save_and_offload_only_these_names(...)`: `save_only_these_names`와 비슷하지만, 일부 이름은 그대로 두지 않고 다른 메모리 공간으로 오프로드합니다(아래에서 더 설명합니다).
   * `everything_saveable`과 `nothing_saveable`: 비상구 역할을 하는 양극단입니다. `everything_saveable`은 `jax.checkpoint`가 아예 없는 것처럼 동작하고, `nothing_saveable`은 정책 없는 `jax.checkpoint`와 똑같이 전부 재계산합니다.

예를 들어, 미분할 함수가 다음과 같고 레이어의 출력에 이름이 붙어 있다고 해 봅시다:

```{code-cell}
def loss(params, x, y):
  return jnp.sum((predict(params, x) - y)**2)

def predict(params, x):
  *Ws, Wlast = params
  for i, W in enumerate(Ws):
    x = layer(W, x)
    x = checkpoint_name(x, name=f'layer{i}_output')
  x = jnp.dot(Wlast, x)
  return x

def layer(W, x):
  return jnp.sin(jnp.dot(W, x))

W1 = W2 = W3 = jnp.ones((4, 4))
params = [W1, W2, W3]
x = jnp.ones(4)
y = jnp.ones(4)
```

```{code-cell}
print_saved_residuals(loss, params, x, y)
```

```{code-cell}
loss_checkpoint = jax.checkpoint(
    loss, policy=jax.checkpoint_policies.save_any_names_but_these('layer1_output'))
print_saved_residuals(loss_checkpoint, params, x, y)
```

정책을 지정할 때 `loss`, `predict`, `layer`를 *호출하는* 방식은 바꿀 필요가 없었다는 점에 주목하세요. 이름은 모델 코드에 두고, 정책은 (학습 스크립트 같은) 호출하는 쪽 코드에서 바꿔 가며 실험할 수 있습니다. 그리고 정책은 무엇을 *저장할 수 있는지*만 나타냅니다. 값은 역방향 패스에 실제로 필요할 때만 저장됩니다.

(jax-301-remat-offload)=
### 다시 계산하는 대신 오프로드하기

잔차를 가속기 메모리에 두지 않는 방법이 재계산만 있는 것은 아닙니다. 잔차를 순방향 패스에서 다른 메모리 공간(보통은 호스트 메모리)으로 *오프로드*(offload)했다가 역방향 패스에서 필요할 때 다시 가져올 수도 있습니다. 이때는 FLOP 대신 전송 대역폭을 씁니다.

`jax.checkpoint_policies.save_and_offload_only_these_names` 정책은 네 개의 인자를 받습니다. `names_which_can_be_saved`(장치에 유지), `names_which_can_be_offloaded`(목적지 메모리 공간으로 이동), 그리고 오프로드의 출발지와 목적지입니다. 다른 이름을 가진 값과 이름이 없는 값은 다시 계산합니다.

```{code-cell}
from functools import partial

policy = jax.checkpoint_policies.save_and_offload_only_these_names(
    names_which_can_be_saved=['y'], names_which_can_be_offloaded=['z'],
    offload_src='device', offload_dst='pinned_host')

@partial(jax.checkpoint, policy=policy)
def f_offload(x):
  y = checkpoint_name(jnp.sin(x), 'y')   # 장치에 저장
  z = checkpoint_name(jnp.sin(y), 'z')   # 고정된(pinned) 호스트 메모리로 오프로드
  w = checkpoint_name(jnp.sin(z), 'w')   # 역방향 패스에서 다시 계산
  return jnp.sum(w)

print(jax.grad(f_offload)(jnp.arange(4.)))
print_saved_residuals(f_offload, jnp.arange(4.))
```

`f32<host>[4]` 잔차가 오프로드된 값입니다. 이 값은 유지되지만 장치 메모리가 아니라 호스트 메모리에 있습니다.

## `custom_vjp.defremat`을 사용한 커스텀 remat 동작

이름 기반 정책은 함수에서 이름을 붙인 값 중에서 고릅니다. 하지만 때로는 함수의 *작성자*가 더 나은 방법을 알고 있습니다. 저장하면 역방향 패스가 저렴해지므로 저장할 가치가 있는 특정한 값이나, 재계산을 완전히 재구성하는 방법 같은 것입니다. {func}`jax.custom_vjp` 함수에는 {func}`~jax.custom_vjp.defremat`으로 정의한 자체 재계산 동작을 담을 수 있습니다.

{func}`jax.remat`에서, `custom_vjp` 함수가 `defvjp`로 받은 `fwd` 규칙은 다른 코드와 똑같이 재계산됩니다. `f.defremat(fwd, rem, bwd)`를 호출하면 이 기본 동작이 다음 세 규칙으로 바뀝니다:

* `fwd(*args) -> (out, res)`는 순방향 패스의 *재계산되는 영역 안에서* 실행되며, 어떤 잔차를 남길지(또는 남기지 않을지) 결정합니다.
* `rem(res, *args) -> (out, res2)`는 역방향 패스에서 실행되어 재계산을 수행합니다. `fwd`가 남긴 것과 원래 인자를 받아, 출력과 역방향 규칙에 필요한 잔차를 (다시) 계산합니다.
* `bwd(res2, g) -> arg_cotangents`는 역방향 규칙입니다.

`f`를 {func}`jax.remat` 바깥에서 미분하면, `rem`은 순방향 패스에서 `fwd` 바로 다음에 실행되고 `bwd`에 필요한 것만 저장됩니다. 재계산을 하지 않는 것과 같습니다. (`rem`을 역방향 패스에서 실행하도록 바꾸는 것이 `f`를 {func}`jax.remat`으로 감싸는 일의 역할입니다.) {func}`jax.remat` 바깥에서 사용할 다른 VJP를 정의하려면 `defvjp`도 호출하세요. `defremat`을 쓰려면 `jax_custom_vjp3` 플래그로 활성화하는 새 `custom_vjp` 구현이 필요합니다.

예를 들어 `sin`의 도함수는 `cos`이므로, 재계산을 할 때 `sin`에 대한 좋은 메모리/FLOP 절충안은 표준 규칙이라면 다시 계산했을 코사인 값을 저장하는 것일 수 있습니다. 다음은 재계산할 때 항상 코사인을 저장하는 `sin`입니다:

```{code-cell}
jax.config.update('jax_custom_vjp3', True)

sin = jax.custom_vjp(jnp.sin)
sin.defremat(lambda x: (jnp.sin(x), jnp.cos(x)),     # cos(x)를 유지
             lambda cos_x, x: (jnp.sin(x), cos_x),  # 재계산
             lambda cos_x, g: (cos_x * g,))         # 역방향 규칙

f = jax.remat(lambda x: sin(sin(x)))
print(jax.grad(f)(1.0))
print(jax.grad(jnp.sin)(jnp.sin(1.0)) * jnp.cos(1.0))  # 비교를 위한 연쇄 법칙
```

{func}`jax.custom_gradient`에 `remat=True`를 전달하면, 명시적인 잔차 대신 클로저를 사용해 같은 규칙을 작성할 수 있습니다. 이때 데코레이터를 붙인 함수는 출력과 함께 함수 `rem`을 반환하고, `rem`은 같은 인자를 받아 출력과 함께 VJP 함수를 반환합니다. `rem`이 클로저로 캡처한 값은 순방향 패스에서 저장되고, VJP 함수가 클로저로 캡처한 값은 `rem`이 다시 계산하는 값입니다:

```{code-cell}
@jax.custom_gradient(remat=True)
def sin(x):
  cos_x = jnp.cos(x)             # rem이 클로저로 캡처하므로 저장됨
  def rem(x):                    # 역방향 패스에서 실행됨
    return jnp.sin(x), lambda g: (g * cos_x,)
  return jnp.sin(x), rem

f = jax.remat(lambda x: sin(sin(x)))
print(jax.grad(f)(1.0))
```

## 고급: 재귀적 `jax.checkpoint`

{func}`jax.checkpoint`를 적절히 적용하면 메모리 사용량과 (재)계산 사이의 여러 절충점을 표현할 수 있습니다. 놀라운 예가 *재귀적* 체크포인팅입니다. {func}`jax.checkpoint`를 적용한 함수들을 호출하는 함수에 다시 {func}`jax.checkpoint`를 적용하면, 함수 $D$개를 연쇄적으로 합성할 때의 메모리 사용량이 $\mathcal{O}(D)$가 아니라 $\mathcal{O}(\log_2 D)$로 늘어납니다.

간단한 예로 {func}`jax.numpy.sin` 함수 여러 개를 연쇄적으로 합성해 봅시다:

```{code-cell}
def chain_compose(funs):
  def f(x):
    for fun in funs:
      x = fun(x)
    return x
  return f

f = chain_compose([jnp.sin] * 8)
print_saved_residuals(f, 3.)
```

일반적으로 저장되는 잔차의 수는 합성한 함수의 수에 비례해 선형으로 늘어납니다:

```{code-cell}
f = chain_compose([jnp.sin] * 16)
print_saved_residuals(f, 3.)
```

하지만 {func}`jax.checkpoint`를 재귀적으로 적용하면 이 증가 속도를 개선할 수 있습니다:

```{code-cell}
def recursive_checkpoint(funs):
  if len(funs) == 1:
    return funs[0]
  elif len(funs) == 2:
    f1, f2 = funs
    return lambda x: f1(f2(x))
  else:
    f1 = recursive_checkpoint(funs[:len(funs)//2])
    f2 = recursive_checkpoint(funs[len(funs)//2:])
    return lambda x: f1(jax.checkpoint(f2)(x))
```

```{code-cell}
f = recursive_checkpoint([jnp.sin] * 8)
print_saved_residuals(f, 3.)
```

```{code-cell}
f = recursive_checkpoint([jnp.sin] * 16)
print_saved_residuals(f, 3.)
```

여기서도 대가는 재계산입니다. 구체적으로는 FLOP이 $\mathcal{O}(\log_2 D)$배로 늘어납니다:

```{code-cell}
f = chain_compose([jnp.sin] * 8)
print_fwd_bwd(f, 3.)
```

```{code-cell}
f = recursive_checkpoint([jnp.sin] * 8)
print_fwd_bwd(f, 3.)
```

## 실용적인 참고 사항

미분된 함수를 XLA로 스테이징해 컴파일하면(예를 들어 {func}`jax.grad` 호출이 들어 있는 함수에 {func}`jax.jit`을 적용하면), XLA는 값을 언제 계산하고 언제 재계산할지에 대한 결정을 포함해 계산을 자동으로 최적화합니다. 따라서 **{func}`jax.jit` 안에서 미분된 함수에는 {func}`jax.checkpoint`가 필요하지 않은 경우가 많습니다**.

한 가지 예외는 {func}`jax.lax.scan`처럼 스테이징되는 제어 흐름을 사용할 때입니다. 여러 제어 흐름 프리미티브에 걸친 자동 컴파일러 최적화(예: 순방향 패스의 `scan`과 이에 대응하는 역방향 패스의 `scan`에 걸친 최적화)는 대개 그만큼 철저하지 않습니다. 따라서 {func}`jax.lax.scan`에 전달하는 본문 함수에는 {func}`jax.checkpoint`를 사용하는 것이 좋은 경우가 많습니다.

예를 들어 큰 [트랜스포머 모델](https://en.wikipedia.org/wiki/Transformer_(machine_learning_model))에서는 컴파일 시간을 줄이기 위해 아키텍처를 레이어에 대한 {func}`jax.lax.scan`으로 표현하는 패턴이 흔합니다. 간단한 완전 연결 네트워크에 빗대어 설명하면, 다음과 같이 작성하는 대신에:

```{code-cell}
LayerParam = tuple[jax.Array, jax.Array]  # 레이어 하나의 가중치-편향 쌍.
ParamsList = list[LayerParam]

def net(params: ParamsList, x: jax.Array):
  for W, b in params:
    x = jnp.maximum(jnp.dot(x, W) + b, 0.)
  return x
```

{func}`jax.lax.scan`으로 레이어 적용을 반복합니다:

```{code-cell}
params = [(jnp.array([[0.5, 0.5], [1., 1.]]), jnp.array([0.5, 0.5])),
          (jnp.array([[0.5, 0.5], [1., 1.]]), jnp.array([0.5, 0.5]))]

all_weights = jnp.stack([W for W, _ in params])
all_biases = jnp.stack([b for _, b in params])

def layer(x, W_b_pair):
  W, b = W_b_pair
  out = jnp.maximum(jnp.dot(x, W) + b, 0.)
  return out, None

def net(all_weights, all_biases, x):
  x, _ = jax.lax.scan(layer, x, (all_weights, all_biases))
  return x
```

이렇게 레이어에 대해 스캔하는 버전은 컴파일 시간을 줄여 주지만, 일부 컴파일러 최적화를 방해해서 기울기를 비효율적으로 계산하게 만들 수 있습니다. 이 문제를 완화하려면 스캔하는 함수에 {func}`jax.checkpoint`를 사용하면 됩니다. 그냥 적용해도 되고, 메모리를 쓸 가치가 있다고 알고 있는 잔차를 유지하도록 이름 기반 정책과 함께 적용해도 됩니다:

```{code-cell}
@partial(jax.checkpoint,
         policy=jax.checkpoint_policies.save_only_these_names('preactivation'))
def layer(x, W_b_pair):
  W, b = W_b_pair
  pre = checkpoint_name(jnp.dot(x, W) + b, 'preactivation')
  out = jnp.maximum(pre, 0.)
  return out, None
```

{func}`jax.checkpoint`를 이렇게 사용하면, JAX의 자동 미분이 순방향 패스와 역방향 패스 사이에 어떤 값을 저장할지 직접 제어하게 되므로, XLA 최적화가 대신 골라 주기를 기대하지 않아도 됩니다.
