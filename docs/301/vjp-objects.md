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

(jax-301-vjp-objects)=
# 일급 값으로서의 VJP

<!--* freshness: { reviewed: '2026-07-16' } *-->

`jax.vjp`가 반환하는 호출 가능 객체는 *VJP 객체*이며, 일급 값입니다. 순방향 패스가 저장한 잔차(residual) 값을 리프로 갖는 pytree이므로, 다른 데이터와 마찬가지로 컴파일된 함수에 전달하거나 함수에서 반환받을 수 있고, 직렬화하거나 오프로드할 수도 있습니다(심지어 {ref}`jax-301-vjp-in-hiprim`에서처럼 커스텀 미분 규칙의 잔차로 저장할 수도 있습니다). 저장된 상태를 들여다보고 수정하는 것도 가능합니다. 이 페이지에서는 이를 통해 할 수 있는 일을 다룹니다. 순방향 패스와 역방향 패스를 따로 컴파일된 함수로 나누어 원하는 일정에 맞춰 실행하는 방법, 그리고 `saveable_args`로 (가중치 같은) 인자 값을 저장되는 상태에서 제외하는 방법입니다. 후자는 예를 들어 샤딩된 가중치를 저장하는 대신 역방향 패스에서 다시 모을 때 사용합니다.

```{code-cell}
import jax
import jax.numpy as jnp
from jax import grad, jit

jax.config.update('jax_num_cpu_devices', 4)  # 아래의 샤딩 예제에서 사용합니다
```

(jax-301-fwd-bwd-split)=
## 순방향 패스와 역방향 패스 나누기

`jax.grad`와 `jax.vjp`는 순방향 패스와 역방향 패스를 하나로 묶습니다. `jax.jit` 안에서는 두 패스가 하나의 프로그램으로 컴파일됩니다. 보통은 이것이 원하는 동작이지만, 순방향 패스와 역방향 패스를 *따로* 컴파일된 함수로 실행하는 편이 유용할 때도 있습니다. 예를 들어 서로 다른 마이크로배치나 파이프라인 단계의 순방향 패스와 역방향 패스를 직접 정한 일정에 따라 교차 실행하면서, 각 함수는 한 번만 컴파일해 여러 번 재사용하는 경우입니다.

이는 `jax.vjp`만으로 직접 만들 수 있습니다:

```{code-cell}
def fwd_and_bwd(f):
  def fwd(*args):
    return jax.vjp(f, *args)
  def bwd(f_vjp, y_bar):
    return f_vjp(y_bar)
  return jit(fwd), jit(bwd)
```

이것이 동작하는 이유는 `jax.vjp`가 반환하는 호출 가능 객체 자체가 pytree이기 때문입니다. 리프는 순방향 패스가 저장한 잔차 값이고, 트리 구조는 역방향 패스 계산을 기록합니다. 따라서 다른 데이터와 마찬가지로 JIT 컴파일된 한 함수에서 반환해 다른 함수에 전달할 수 있습니다. `bwd`에는 `f`에 특화된 내용이 전혀 없다는 점에 주목하세요. 그저 인자를 적용할 뿐입니다.

`fwd`와 `bwd`는 각각 한 번씩만 컴파일되며, 원하는 횟수만큼 원하는 순서로 호출할 수 있습니다:

```{code-cell}
def layer(W, x):
  return jnp.tanh(x @ W)

fwd, bwd = fwd_and_bwd(layer)

W1, W2 = jnp.ones((3, 3)), 2. * jnp.ones((3, 3))
x0 = jnp.ones((2, 3))

# 두 레이어를 순방향으로 거친 뒤, 역방향으로 돌아오는 과정을 직접 정한 일정대로 실행합니다:
x1, res1 = fwd(W1, x0)
x2, res2 = fwd(W2, x1)
dW2, dx1 = bwd(res2, jnp.ones_like(x2))
dW1, dx0 = bwd(res1, dx1)
```

이 코드는 전체에 `jax.grad`를 적용했을 때와 같은 기울기를 계산합니다:

```{code-cell}
def two_layers(W1, W2, x):
  return jnp.sum(layer(W2, layer(W1, x)))

dW1_ref, dW2_ref = grad(two_layers, argnums=(0, 1))(W1, W2, x0)
print(jnp.allclose(dW1, dW1_ref), jnp.allclose(dW2, dW2_ref))
```

JAX는 이 패턴을 미리 만들어 둔 `jax.fwd_and_bwd`도 제공합니다. `argnums` 인자로 어떤 입력에 대한 코탄젠트를 만들지 선택합니다:

```{code-cell}
fwd, bwd = jax.fwd_and_bwd(layer, argnums=(0, 1))

y, residuals = fwd(W1, x0)
dW1, dx0 = bwd(residuals, jnp.ones_like(y))
print(dW1.shape, dx0.shape)
```

## VJP 객체가 저장하는 것

VJP 객체는 저장된 상태를 세 가지 속성으로 노출합니다. `args_res`는 역방향 패스에 *그대로* 필요한 인자 값을 인자의 구조에 맞춰 담고, `opaque_residuals`는 순방향 패스 중에 계산된 값을 담습니다. `structured_residuals`는 세 번째 채널로, 아래에서 설명합니다. `layer`의 경우 `x @ W`의 역방향 패스에는 `x`와 `W`가 모두 원래 값 그대로 필요합니다:

```{code-cell}
y, f_vjp = jax.vjp(layer, W1, x0)
print(f_vjp.args_res)
```

(역방향 패스에 필요하지 않은 인자라면 그 자리에 `NotNeeded()` 센티널이 나타납니다.)

따라서 위의 파이프라인 예제에서 모든 VJP 객체는 해당 레이어 가중치의 전체 복사본을 갖고 있습니다. 역방향 패스를 적용하기 전에 같은 레이어에 많은 마이크로배치를 통과시키거나, 각 VJP 객체를 직렬화하거나 오프로드한다면, 객체마다 가중치가 중복됩니다. 가중치는 보통 저장된 상태에서 가장 큰 부분이고 이미 갖고 있는 값이기도 합니다. 마이크로배치마다 달라지는 것은 활성값뿐입니다.

세 번째 속성인 `structured_residuals`는 불투명한 리스트로 평탄화되지 않고 사용자에게 의미 있는 구조를 유지하는 잔차를 담습니다. 커스텀 미분 규칙은 여기에 이름을 붙인 잔차 pytree를 저장할 수 있고, 변환은 그 구조를 유지한 채 전달합니다. `scan`은 반복마다의 항목을 쌓고, `cond`는 어느 분기가 실행되었는지 표시하는 태그된 합(tagged sum)을 기록하며, `shard_map`은 샤드별 항목을 앞쪽 메시 축을 따라 쌓습니다. JAX는 저장할 값의 중복을 제거하여, 여러 이름으로 나타나는 값을 한 번만 저장할 수도 있습니다(이는 최적화일 뿐 보장된 동작은 아닙니다). 일반적인 프로그램에서 `structured_residuals`는 비어 있습니다. 여기에 값을 채우는 것은 hijax 프리미티브 규칙의 몫이며, {ref}`jax-301-structured-residuals`에서 다룹니다.

(jax-301-saveable-args)=
## 저장할 수 없는 인자로 표시하기: `saveable_args`

`jax.vjp`의 `saveable_args` 인자는 bool로 이루어진 튜플 트리(bool을 리프로 갖는 중첩 튜플)이며, 인자마다 항목이 하나씩 있습니다. 기본값은 단일 bool인 `True`로, 모든 것을 저장할 수 있다는 뜻입니다. `False`가 적용되는 위치에서는 그대로 저장되었을 인자 값이 `NotSaveable()` 센티널로 대체됩니다:

```{code-cell}
y, f_vjp = jax.vjp(layer, W1, x0, saveable_args=(False, True))
print(f_vjp.args_res)
```

`NotSaveable`은 빈 pytree 노드이므로, (직렬화하거나 오프로드하기 위해) VJP 객체를 평탄화하면 해당 인자에 대한 리프가 포함되지 않습니다:

```{code-cell}
print(len(jax.tree.leaves(f_vjp)))  # 4가 아니라 3: W1은 저장된 상태에 포함되지 않습니다
```

## 역방향 패스 전에 복원하기

VJP 함수를 적용하려면 먼저 빠진 값을 복원해야 합니다. 복원하지 않고 호출하면 아직 복원이 필요한 인자를 알려 주는 오류가 발생합니다:

```{code-cell}
try:
  f_vjp(jnp.ones_like(y))
except ValueError as e:
  print(e)
```

`args_res`에 대입하거나, 더 함수형에 가까운 방식으로 `replace`를 사용해 복원합니다:

```{code-cell}
f_vjp.args_res[0] = W1
# 또는: f_vjp = f_vjp.replace(args_res=[W1, f_vjp.args_res[1]])
dW1, dx0 = f_vjp(jnp.ones_like(y))
print(dW1.shape, dx0.shape)
```

다음은 앞의 파이프라인 예제를 다시 작성한 것입니다. 이번에는 가중치를 저장된 상태에서 제외하고 역방향 함수에 직접 전달합니다:

```{code-cell}
def fwd_light(W, x):
  return jax.vjp(layer, W, x, saveable_args=(False, True))

def bwd_light(f_vjp, W, y_bar):
  f_vjp.args_res[0] = W
  return f_vjp(y_bar)

fwd_light, bwd_light = jit(fwd_light), jit(bwd_light)

x1, res1 = fwd_light(W1, x0)
x2, res2 = fwd_light(W2, x1)
dW2, dx1 = bwd_light(res2, W2, jnp.ones_like(x2))
dW1, dx0 = bwd_light(res1, W1, dx1)
print(jnp.allclose(dW1, dW1_ref), jnp.allclose(dW2, dW2_ref))
```

(jax-301-fsdp-vjp)=
## 예제: 샤딩된 가중치 다시 모으기

완전 샤딩 데이터 병렬화(fully sharded data parallelism, FSDP)에서는 각 장치가 가중치 행렬마다 샤드 하나만 저장하고, 사용하기 직전에 all-gather로 전체 행렬을 모읍니다({ref}`jax-201-shard-map`에서는 이를 `jax.remat`으로 구현합니다). 자동 미분은 보통 모은 가중치를 역방향 패스를 위해 저장하므로, 결국 모든 장치가 모든 가중치 행렬 전체를 보유하게 됩니다. `saveable_args`를 사용하면 레이어가 자신의 샤드만 저장하고 역방향 패스에서 다시 모으게 할 수 있습니다.

다음은 임의의 레이어 함수 `layer(w, x)`에 대해 이 일을 하는 데코레이터입니다. 여기서 `w`는 메시 축 `'devices'`에 걸쳐 맨 앞 축을 따라 샤딩된 가중치 배열 또는 pytree입니다. 이 데코레이터는 `jax.custom_vjp`({doc}`custom-jvp-vjp` 참고)로 역방향 패스를 넘겨받습니다. 순방향 규칙은 모은 가중치를 저장할 수 없는 것으로 표시하고 `jax.vjp`를 호출합니다. 역방향 규칙은 가중치를 다시 모아 VJP 객체에 복원하고, 가중치 기울기를 reduce-scatter하여 다시 샤드로 나눕니다:

```{code-cell}
jax.set_mesh(jax.make_mesh((4,), ('devices',)))

def gather(w_frag):
  return jax.tree.map(lambda a: jax.lax.all_gather(a, 'devices', tiled=True), w_frag)

def scatter(w_bar):
  return jax.tree.map(lambda a: jax.lax.psum_scatter(
      a, 'devices', scatter_dimension=0, tiled=True), w_bar)

def fsdp(layer, prevent_cse=True):
  @jax.custom_vjp
  def f(w_frag, x):
    return layer(gather(w_frag), x)

  def f_fwd(w_frag, x):
    y, layer_vjp = jax.vjp(layer, gather(w_frag), x, saveable_args=(False, True))
    return y, (layer_vjp, w_frag)  # 모은 가중치가 아니라 샤드를 저장합니다

  def f_bwd(res, y_bar):
    layer_vjp, w_frag = res
    if prevent_cse:
      w_frag = jax.lax.optimization_barrier(w_frag)
    layer_vjp.args_res[0] = gather(w_frag)  # 다시 모읍니다
    w_bar, x_bar = layer_vjp(y_bar)
    return scatter(w_bar), x_bar

  f.defvjp(f_fwd, f_bwd)
  return f
```

여기서 {func}`~jax.lax.optimization_barrier`는 중요한 역할을 합니다. 이 예제의 순방향 패스와 역방향 패스는 하나의 프로그램으로 컴파일됩니다. 배리어가 없으면 XLA의 공통 부분식 제거(common-subexpression elimination, CSE)가 역방향 패스의 `gather(w_frag)`가 순방향 패스의 것과 같다는 사실을 알아채고 순방향 결과를 재사용합니다. 그러면 모은 가중치가 역방향 패스까지 살아 있게 되는데, 이는 바로 피하려고 했던 일입니다. (`jax.checkpoint`는 `prevent_cse` 옵션으로 같은 문제를 막습니다. 여기서도 그 이름을 따왔습니다.)

가중치와 배치를 모두 네 장치에 걸쳐 샤딩한 작은 3층 네트워크에 적용해 보고, 샤딩하지 않은 기준 구현과 기울기를 비교해 보겠습니다:

```{code-cell}
def dense(W, x):
  return jnp.tanh(x @ W)

def make_loss(layer):
  @jax.shard_map(in_specs=(jax.P('devices'), jax.P('devices')), out_specs=jax.P())
  def loss(Ws, xs):
    for W in Ws:
      xs = layer(W, xs)
    return jax.lax.pmean(jnp.mean(xs ** 2), 'devices')
  return loss

def loss_ref(Ws, xs):
  for W in Ws:
    xs = dense(W, xs)
  return jnp.mean(xs ** 2)

Ws = [jax.random.normal(jax.random.key(i), (16, 16)) / 4 for i in range(3)]
xs = jax.random.normal(jax.random.key(3), (8, 16))
Ws_sharded, xs_sharded = jax.device_put((Ws, xs), jax.P('devices'))

loss_fsdp = make_loss(fsdp(dense))
grads = jax.jit(jax.grad(loss_fsdp))(Ws_sharded, xs_sharded)
grads_ref = jax.jit(jax.grad(loss_ref))(Ws, xs)
print(all(jnp.allclose(g, g_ref, atol=1e-5) for g, g_ref in zip(grads, grads_ref)))
print(jax.typeof(grads[0]))  # 가중치와 똑같이 샤딩됨
```

컴파일된 기울기 계산에서 all-gather의 수를 세어 보면 배리어가 제 역할을 하고 있음을 알 수 있습니다:

```{code-cell}
def count_all_gathers(loss, *args):
  hlo = jax.jit(jax.grad(loss)).lower(*args).compile().as_text()
  return hlo.count('all-gather(')

print(count_all_gathers(loss_fsdp, Ws_sharded, xs_sharded))
print(count_all_gathers(make_loss(fsdp(dense, prevent_cse=False)),
                        Ws_sharded, xs_sharded))
```

배리어가 있으면 5개입니다. 순방향 패스에서 레이어마다 하나씩, 그리고 역방향 패스에서 다시 모으는 것이 2개입니다. (첫 번째 레이어의 가중치는 입력 데이터에 대한 기울기를 구할 때만 필요한데, 여기서는 그 기울기를 계산하지 않습니다.) 배리어가 없으면 XLA가 다시 모으는 연산을 순방향의 all-gather에 병합하여 3개만 남으며, 이는 모은 가중치를 저장한 것과 다를 바 없습니다.

## 세부 사항

`saveable_args`는 느슨한 의미에서 인자의 트리 접두사(tree prefix)를 이루어야 합니다. 컨테이너는 자식의 수로만 대응시키므로 튜플 항목이 딕셔너리 인자와 대응할 수 있고, 단일 bool은 인자의 서브트리 전체에 브로드캐스트됩니다(기본값 `True`가 모든 것에 적용되는 원리입니다). 복원할 때는 원래 pytree 구조의 값을 대입하면 됩니다:

```{code-cell}
def g(d):
  return d['bye'] @ d['hi']

d = {'hi': jnp.ones((4, 5)), 'bye': jnp.ones((3, 4))}
_, g_vjp = jax.vjp(g, d, saveable_args=((True, False),))
g_vjp.args_res = [d]  # 원래 딕셔너리로 복원합니다
d_grad, = g_vjp(jnp.ones((3, 5)))
print(jax.tree.map(jnp.shape, d_grad))
```

세 가지 세부 사항이 더 있습니다:

- *그대로* 저장되는 인자 값만 영향을 받습니다. 인자로부터 *계산된* 잔차는 평소처럼 `opaque_residuals`에 저장되며, `saveable_args`가 재계산을 일으키는 일은 없습니다. 저장과 재계산 사이의 트레이드오프는 {doc}`remat`을 참고하세요.
- 역방향 패스에 필요하지 않은 인자는 `False`로 표시하더라도 `NotNeeded()`로 유지되므로, `args_res`를 보면 어떤 값을 복원해야 하는지 정확히 알 수 있습니다.
- 위의 FSDP 예제처럼 순방향 패스와 같은 컴파일된 프로그램 안에서 값을 *재계산*하여 복원한다면, 재계산의 입력에 {func}`jax.lax.optimization_barrier`를 적용하세요. 그렇지 않으면 XLA의 공통 부분식 제거가 순방향 패스의 복사본을 재사용하여 메모리 절약 효과를 조용히 없앨 수 있습니다. `fwd_light`와 `bwd_light`처럼 순방향 함수와 역방향 함수를 따로 컴파일한 경우에는 CSE가 프로그램 경계를 넘어 작용하지 않으므로 이 조치가 필요 없습니다.
