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

(jax-301-sharding-ad)=
# 자동 미분과 샤딩

<!--* freshness: { reviewed: '2026-07-10' } *-->

명시적 샤딩 모드({ref}`jax-201-sharding`)에서는 샤딩이 JAX 타입의 일부입니다. 예를 들어 `jax.typeof(x)`가 `float32[8@X,4]`를 출력하면, 맨 앞의 축이 메시 축 `X`를 따라 샤딩되어 있다는 뜻입니다. 이 페이지에서는 이런 프로그램을 미분하면 어떤 일이 일어나는지 다룹니다. 핵심은 순방향 패스에 대해 국소적으로 추론하는 것만으로 역방향 패스의 샤딩 방식을 제어할 수 있다는 점입니다.

그 바탕에는 *코탄젠트 타입은 프라이멀 타입의 함수*라는 규칙이 있습니다. 역방향 패스에 나오는 각 기울기 값의 타입(형태, dtype, 샤딩)은 순방향 패스에서 대응하는 값의 타입에 따라 정해집니다. 순방향 패스의 타입을 알면 역방향 패스의 타입을 알 수 있고, 따라서 역방향 패스의 통신이 어디서 일어나는지도 알 수 있습니다.

이 페이지를 관통하는 두 번째 주제가 있습니다. 만약 모든 배열의 모든 축이 그저 *샤딩*되어 있기만 하다면 자동 미분에 새로운 것은 필요 없습니다. 샤딩된 프라이멀에는 샤딩된 코탄젠트가 대응하고, 어디에서도 통신이 일어나지 않습니다. 새로운 것이 필요한 이유는 *복제*(replication), 즉 배열의 전체 사본을 여러 장치에 두는 방식 때문입니다. 전치할 때 복제의 쌍대는 *리덕션*(reduction), 즉 장치 간 합산이며, 이 합산을 어디서 할지 누군가는 정해야 합니다. 복제가 있는 상황에서 효율적인 자동 미분과 국소적 추론을 모두 얻으려다 보면, 아래에서 소개할 두 가지 새로운 샤딩 상태인 `unreduced`와 `reduced`에 이르게 됩니다.

이 페이지는 대부분 명시적 모드를 다루며, 마지막 절에서는 {func}`jax.shard_map` 안의 수동 모드에서 같은 내용을 살펴봅니다.

이 페이지 전체에서 CPU 장치 두 개와 축이 하나인 메시를 사용합니다:

```{code-cell}
import jax
import jax.numpy as jnp
jax.config.update('jax_num_cpu_devices', 2)

jax.set_mesh(jax.make_mesh((2,), ('X',)))  # 기본적으로 명시적 모드
```

## 코탄젠트 샤딩은 프라이멀 샤딩의 함수입니다

다음은 데이터 병렬 손실입니다. 배치 `x`는 `X`를 따라 샤딩되고, 가중치 `w`는 복제됩니다(모든 장치에 전체 사본이 있습니다):

```{code-cell}
x = jax.device_put(jnp.arange(8 * 4.).reshape(8, 4), jax.P('X', None))
w = jax.device_put(jnp.arange(4 * 2.).reshape(4, 2) / 10., jax.P(None, None))

def loss(w, x):
  return jnp.sum((x @ w) ** 2)

dw, dx = jax.grad(loss, argnums=(0, 1))(w, x)
print(jax.typeof(w), '->', jax.typeof(dw))
print(jax.typeof(x), '->', jax.typeof(dx))
```

샤딩된 입력에 대한 기울기는 같은 방식으로 샤딩되고, 복제된 입력에 대한 기울기는 복제됩니다. 이는 `jax.grad`의 최상위 입력과 출력에만 해당하는 이야기가 아니라, 역방향 패스의 모든 중간값에서 성립합니다. jaxpr에서 확인해 보면 각 코탄젠트 값의 샤딩이 프라이멀의 샤딩과 일치합니다:

```{code-cell}
print(jax.jit(jax.grad(loss)).trace(w, x).jaxpr)
```

마지막 두 방정식이 `dw`를 계산합니다. `@X`를 따라 샤딩된 두 값의 `dot_general`이 복제된(샤딩되지 않은) 결과를 만들고, 이어서 전치합니다. 이 dot에 드는 비용은 뒤에서 다시 다룹니다.

코탄젠트 샤딩이 프라이멀 샤딩에 따라 정해져야 한다고 JAX가 고집하는 이유는 두 가지입니다:

1. **사용자의 제어.** 명시적 모드의 목표는 사용자가 작성한 코드가 계산의 모든 샤딩을, 예측하기 쉽고 국소적인 방식으로 결정하는 것입니다. 역방향 패스도 계산의 일부지만, 여러분이 아니라 자동 미분이 작성합니다. 코탄젠트 샤딩을 프라이멀 샤딩의 함수로 만들면, 순방향 패스의 샤딩을 결정하는 것이 *곧* 역방향 패스의 샤딩을 결정하는 것이 됩니다. (컴파일러 기반의 자동 샤딩 모드에는 이에 해당하는 보장이 없습니다. 그 모드에서는 컴파일러가 대응하는 프라이멀 샤딩과 무관하게 역방향 패스의 샤딩을 고를 수 있습니다.)

2. **모호함의 배제.** 순방향 패스에서 변수 하나를 두 번 이상 사용하면(팬아웃), 자동 미분은 역방향 패스에 코탄젠트의 덧셈을 만듭니다. 코탄젠트 샤딩이 프라이멀 샤딩과 무관할 수 있다면 두 항의 샤딩이 서로 *다를* 수 있고, 이 덧셈에는 코드 어디에도 지정되지 않은 통신이 필요해집니다. (마찬가지로 자동 미분이 만드는 0 코탄젠트의 샤딩도 정해지지 않습니다.) 코탄젠트 샤딩이 프라이멀 샤딩의 함수이면 두 항은 자동으로 일치합니다. 둘 다 같은 프라이멀 변수의 코탄젠트이므로 타입이 같기 때문입니다.

이는 JAX 자동 미분의 일반 원칙이 적용된 특수한 경우입니다. 코탄젠트 타입은 항상 대응하는 프라이멀 타입의 함수이며, 여기서 타입이란 형태와 dtype, 그리고 이제 샤딩까지 뜻합니다. 덕분에 세 가지를 얻습니다. 각 연산의 역방향 규칙은 명확한 타입을 가지며 어떤 종류의 코탄젠트를 받을지 정확히 압니다. 타입이 올바른 순방향 프로그램에서는 항상 타입이 올바른 역방향 프로그램이 나옵니다. 그리고 프로그램의 나머지 부분이 어떻게 생겼는지 몰라도, 순방향 패스 코드만 보고 역방향 패스의 타입을 예측할 수 있습니다.

## 역방향 패스의 통신이 생기는 곳

위 예제에서 `x @ w`의 역방향 패스에 나오는 타입을 보세요. `w`가 복제되어 있으므로 코탄젠트 `dw`도 복제되어야 합니다. 하지만 그 재료가 되는 데이터는 여러 장치에 흩어져 있습니다. `dw`는 배치 축 `@X`를 따라 샤딩된 두 배열을 축약한 결과(의 전치)입니다. 샤딩된 축에 대한 축약에서 복제된 결과를 만들려면 장치 간 합산, 즉 AllReduce가 필요합니다. 이 연산은 파티셔너가 마지막 `dot_general` 안에 삽입합니다.

이것이 데이터 병렬 학습에서 익숙한 기울기 동기화이며, 순전히 국소적으로 예측할 수 있다는 점에 주목하세요. `w`는 복제되어 있고 각 장치는 배치의 일부만 다루므로, 역방향 패스 어딘가에서 장치별 기울기 기여분을 합산해야 합니다. 타입을 보면 통신이 있다는 것은 알 수 있지만, 위의 jaxpr에서는 이 통신이 *암묵적*입니다. 피연산자의 축약 차원이 샤딩된 연산 안에 숨어 있기 때문입니다. 이 페이지의 나머지 부분에서는 이 통신을 명시적으로 만드는 방법, 즉 타입에서 볼 수 있고, 옮길 수 있고, 한데 묶을 수 있는 대상으로 만드는 방법을 다룹니다.

## unreduced: 실행을 기다리는 리덕션

*축약되는*(contracting) 차원이 샤딩된 행렬 곱셈을 생각해 봅시다:

```{code-cell}
a = jax.device_put(jnp.arange(4.).reshape(2, 2), jax.P(None, 'X'))
b = jax.device_put(jnp.arange(4., 8.).reshape(2, 2), jax.P('X', None))
print(jax.typeof(a))
print(jax.typeof(b))
```

```{code-cell}
:tags: [raises-exception]

a @ b
```

여기에는 실제로 선택의 여지가 있으므로, JAX는 원하는 바를 명시하라고 요구합니다. 각 장치가 가진 데이터를 봅시다:

```text
     a: P(None, 'X')       b: P('X', None)
  (device k has column k)  (device k has row k)

        [ 0 | 1 ]             [ 4  5 ]
                      @       ---------
        [ 2 | 3 ]             [ 6  7 ]
```

장치 0은 자신이 가진 `a`의 열과 `b`의 행을 통신 없이 곱할 수 있고, 장치 1도 마찬가지입니다. 각 로컬 행렬 곱셈은 전체 형태의 *부분합*을 만들며, 진짜 답은 두 부분합의 원소별 합입니다. 한 가지 방법은 일반 출력 샤딩을 요청해서 AllReduce로 작업을 끝내는 것입니다:

```{code-cell}
c = jnp.einsum('ij,jk->ik', a, b, out_sharding=jax.P(None, None))
print(jax.typeof(c))
print(c)
```

다른 방법은 *리덕션 직전에 멈추는 것*입니다:

```{code-cell}
c = jnp.einsum('ij,jk->ik', a, b,
               out_sharding=jax.P(None, None, unreduced={'X'}))
print(jax.typeof(c))
```

타입 `float32[2,2]{U:X}`는 메시 축 `X`를 따라 *unreduced*인, 즉 아직 리듀스되지 않은 2×2 배열이라고 읽습니다. `X` 위의 각 장치는 전체 형태의 부분합을 가지고 있으며, 배열의 실제 값은 이 조각들의 합입니다:

```{code-cell}
for shard in c.addressable_shards:
  print(f'device {shard.device.id}:\n{shard.data}')
```

unreduced 배열은 실행을 기다리는 리덕션입니다. 리덕션을 수행하려면 일반 샤딩으로 재샤딩하세요. 그러면 미뤄 둔 AllReduce가 실행됩니다:

```{code-cell}
print(jax.reshard(c, jax.P(None, None)))
```

이렇게 미루면 더 많은 작업을 먼저 하고, 집합 연산(collective)의 비용은 더 적은 횟수로 더 크게 묶어서 치를 수 있습니다. unreduced 배열에는 *선형* 연산만 의미가 있습니다. 같은 축을 따라 unreduced인 두 배열을 더하는 것은 괜찮습니다. 부분합의 합은 합의 부분합이기 때문입니다:

```{code-cell}
c2 = jnp.einsum('ij,jk->ik', 2. * a, b,
                out_sharding=jax.P(None, None, unreduced={'X'}))
print(jax.typeof(c + c2))
```

그래서 샤딩된 행렬 곱셈의 합(예: LoRA 방식의 `x @ W + x @ A @ B`)을, 행렬 곱셈마다 AllReduce를 하는 대신 마지막에 한 번만 해서 계산할 수 있습니다. 반면 비선형 연산에는 unreduced 입력에 대한 규칙이 *있을 수 없습니다*. 합의 코사인은 코사인의 합과 같지 않으므로, 각 장치의 부분합에 `cos`를 적용하면 잘못된 답이 나옵니다. 이런 연산은 오류를 발생시킵니다:

```{code-cell}
:tags: [raises-exception]

jnp.cos(c)
```

한 가지 덧붙이자면, 위의 `c + c2`처럼 분기나 반복이 없는 코드에서는 XLA가 인접한 AllReduce를 스스로 합칠 수 있는 경우가 많으므로, 컴파일된 프로그램은 어느 쪽이든 똑같이 좋을 수 있습니다. 타입 수준의 보장은 컴파일러가 합칠 수 있는 지점을 찾지 못할 때, 무엇보다 루프의 여러 반복에 걸쳐 있을 때 중요합니다. 아래의 마이크로배치 예제가 그런 경우입니다.

## reduced: unreduced 기울기 선택하기

다시 자동 미분으로 돌아갑시다. 코탄젠트 샤딩은 프라이멀 샤딩의 함수라고 했고, 지금까지 이 함수의 두 항목을 보았습니다. 샤딩된 프라이멀에는 샤딩된 코탄젠트가, 복제된 프라이멀에는 복제된 코탄젠트가 대응합니다.

역방향 패스의 통신은 바로 이 복제 항목에서 생깁니다. 복제를 전치하면 장치 간 합산이 되기 때문입니다. `CT(Replicated) = Replicated`라면 자동 미분은 이 합산을 *즉시* 수행합니다. 앞에서 본 `dw`의 dot처럼, 복제된 프라이멀의 코탄젠트를 만드는 역방향 패스 연산마다 그 자리에서 암묵적으로 AllReduce를 합니다. 통신하기 전, 이런 코탄젠트의 자연스러운 상태는 장치별 부분합의 모음, 즉 *unreduced* 배열입니다. 자동 미분이 코탄젠트를 그 상태로 남겨 두고, 언제 리듀스할지는 우리가 정하게 하고 싶다고 해 봅시다.

이를 순방향 패스에서 요청할 방법이 필요하며, 코탄젠트 타입은 프라이멀 타입의 함수이므로 그 방법은 새로운 *타입*이어야 합니다. `reduced`가 바로 그 역할을 합니다:

```{code-cell}
w_ = jax.reshard(w, jax.P(None, None, reduced={'X'}))
print(jax.typeof(w_))
```

`X`를 따라 *reduced*인 배열은 `{R:X}`로 표기하며, 물리적으로는 복제된 배열과 똑같습니다. `X` 위의 모든 장치에 전체 사본이 있습니다. (이 이름은 "unreduced"의 과거형에 해당합니다. 리덕션이 일어난 뒤의 배열 상태를 가리킵니다.) 순방향 패스에서는 복제된 배열과 완전히 똑같이 동작하고, 위의 재샤딩은 데이터를 전혀 옮기지 않습니다. 유일한 차이는 자동 미분이 이 배열을 다루는 방식입니다. 코탄젠트 대응 관계 전체는 다음과 같습니다:

| 프라이멀 타입     | 코탄젠트 타입     |
|-------------------|-------------------|
| 샤딩됨 `@X`       | 샤딩됨 `@X`       |
| 복제됨            | 복제됨            |
| reduced `{R:X}`   | unreduced `{U:X}` |
| unreduced `{U:X}` | reduced `{R:X}`   |

`Replicated`를 쓰면 복제된 기울기를 얻고, `Reduced`를 쓰면 unreduced 기울기를 얻습니다.

위에서 reduced로 재샤딩한 것은 순방향 패스에서 통신이 없는 캐스트입니다. 이를 전치하면 역방향 패스에서 unreduced로부터의 재샤딩이 되고, 이것이 바로 AllReduce입니다. 순방향 코드의 공짜 캐스트 하나가 역방향 코드에서 집합 연산이 실행될 위치를 정하므로, 역방향 패스의 통신은 순방향 패스를 작성하면서 보고 배치할 수 있는 대상이 됩니다. 캐스트가 있을 때와 없을 때 데이터 병렬 손실의 역방향 패스를 비교해 보세요:

```{code-cell}
def loss2(w, x):
  w = jax.reshard(w, jax.P(None, None, reduced={'X'}))
  return jnp.sum((x @ w) ** 2)

print(jax.jit(jax.grad(loss2)).trace(w, x).jaxpr)
```

원래 jaxpr에는 암묵적인 AllReduce가 안에 숨은 `dot_general`이 있었지만, 여기서는 dot이 명시적인 `f32[2,4]{U:X}` 값을 만들고 마지막 `reshard`(캐스트의 전치)가 이를 복제된 `dw`로 바꿉니다. 수학도 같고 전체 통신량도 같지만, 이제 리덕션이 프로그램 안에서 눈에 보이고 옮길 수 있는 대상이 되었습니다.

눈에 보이면 옮길 수 있습니다. 헤드가 두 개이거나, 마이크로배치가 두 개이거나, LoRA 분기가 있을 때처럼 가중치를 두 번 사용한다고 해 봅시다:

```{code-cell}
def loss_fanout(w, x1, x2):
  w = jax.reshard(w, jax.P(None, None, reduced={'X'}))
  return jnp.sum(x1 @ w) + jnp.sum(x2 @ w)

x1 = jax.device_put(jnp.ones((8, 4)), jax.P('X', None))
x2 = jax.device_put(jnp.ones((8, 4)), jax.P('X', None))
print(jax.jit(jax.grad(loss_fanout)).trace(w, x1, x2).jaxpr)
```

역방향의 두 dot은 모두 `{U:X}` 기여분을 만들고, 팬아웃에 따른 덧셈은 *unreduced 상태로* 이루어지며(덧셈은 선형입니다), 단 한 번의 `reshard`가 전체 기울기에 대해 AllReduce를 한 번 수행합니다. 캐스트가 없었다면 각 기여분이 자신의 dot 안에서 따로 리듀스되었을 것입니다. 여기서는 이렇게 합쳐진다는 것을 컴파일러의 패턴 매칭에 맡기지 않고 타입으로 보장하며, 이 점이 다음 예제에서 중요합니다.

## 예제: 마이크로배치 기울기 누적

대표적인 경우가 기울기 누적입니다. 현실적인 학습 스텝에는 컴파일러가 꿰뚫어 볼 수 없는 루프가 *두 개* 있습니다. 모델 안에서 레이어에 대해 도는 scan과, 기울기를 누적하면서 마이크로배치에 대해 도는 scan이며, 업데이트는 마지막에 한 번 합니다. 기울기의 AllReduce는 스텝마다 한 번만 일어나야 합니다. 하지만 가중치가 복제되어 있으면 마이크로배치의 역방향 패스마다 두 루프 안에서 자신의 기울기 기여분을 동기화하며, XLA는 집합 연산을 루프 밖으로 끌어올려 주지 못합니다. `reduced` 가중치를 사용하면 기울기가 unreduced로 나오고, 누적값이 scan 전체에 걸쳐 unreduced로 유지되며, 리듀스는 한 번만 합니다:

```{code-cell}
def predict(stacked_ws, xs):  # stacked_ws: [layer, features, features]
  def apply_layer(xs, w):
    return jnp.tanh(xs @ w), None
  final_xs, _ = jax.lax.scan(apply_layer, xs, stacked_ws)
  return final_xs

def loss3(stacked_ws, batch):
  return jnp.sum(predict(stacked_ws, batch) ** 2)

@jax.jit
def step(stacked_ws, xs):  # xs: [microbatch, batch@X, features]
  def microbatch_step(grad_acc, xs_mb):
    grads = jax.grad(loss3)(stacked_ws, xs_mb)
    # ws가 reduced이므로 grads는 unreduced이며, 이를 직접 검사할 수 있습니다!
    assert jax.typeof(grads).sharding.spec.unreduced == {'X'}
    return grad_acc + grads, None

  grad_acc = jax.reshard(jnp.zeros_like(stacked_ws), jax.P(unreduced={'X'}))
  grad_acc, _ = jax.lax.scan(microbatch_step, grad_acc, xs)
  grads = jax.reshard(grad_acc, jax.P())        # 단 한 번의 AllReduce
  ws = jax.reshard(stacked_ws, jax.P())         # 공짜: 이미 전체 사본이 있음
  return ws - 0.01 * grads

stacked_ws = jax.device_put(jnp.stack([jnp.eye(4) / 2] * 3),
                            jax.P(reduced={'X'}))
xs = jax.device_put(jnp.ones((5, 2, 4)), jax.P(None, 'X', None))

new_ws = step(stacked_ws, xs)
print(jax.typeof(new_ws))
```

모든 것이 국소적으로 타입 검사를 통과합니다. 가중치가 `{R:X}`이므로 각 마이크로배치의 기울기는 `{U:X}`로 나옵니다(레이어에 대한 scan으로 계산하는데도 그렇습니다). unreduced 배열은 덧셈을 지원하므로 마이크로배치 scan의 캐리가 기울기를 누적하고, 복제된 상태로 재샤딩하는 연산 하나가 이 스텝의 유일한 AllReduce입니다. scan 본문의 `assert`에 주목하세요. 샤딩이 JAX 타입의 일부이므로, "기울기가 unreduced이다"는 트레이싱되는 코드 안에서 트레이싱 시점에 `jax.typeof`로 검사할 수 있는 값의 속성입니다. 업데이트된 가중치는 복제된 상태로 반환되며, 다음 스텝을 위해 이를 다시 `{R:X}`로 캐스트하는 데는 비용이 들지 않습니다. 그리고 컴파일된 프로그램에는 두 루프 바깥에 정확히 하나의 AllReduce가 있습니다:

```{code-cell}
import re

def print_all_reduces(jitted, *args):
  hlo = jitted.lower(*args).compile().as_text()
  for line in hlo.splitlines():
    if 'all-reduce(' in line or 'all-reduce-start(' in line:
      print(re.search(r'op_name="([^"]*)"', line).group(1))

print_all_reduces(step, stacked_ws, xs)
```

같은 스텝을 평범한 복제된 가중치로 작성한 것과 비교해 보세요:

```{code-cell}
@jax.jit
def step_replicated(stacked_ws, xs):
  def microbatch_step(grad_acc, xs_mb):
    grads = jax.grad(loss3)(stacked_ws, xs_mb)  # 복제됨: 안에 AllReduce가 있습니다!
    return grad_acc + grads, None
  grad_acc = jnp.zeros_like(stacked_ws)
  grad_acc, _ = jax.lax.scan(microbatch_step, grad_acc, xs)
  return stacked_ws - 0.01 * grad_acc

ws_replicated = jax.reshard(stacked_ws, jax.P())
print_all_reduces(step_replicated, ws_replicated, xs)
```

연산 이름 `while/body/.../while/body`를 보면, 이 AllReduce가 마이크로배치 scan 안의 전치된 레이어 scan 안에 있다는 것을 알 수 있습니다. 즉, 마이크로배치마다 레이어당 한 번씩 실행됩니다. 기울기 리덕션을 두 루프 밖으로 끌어올려 마이크로배치마다 레이어당 한 번에서 스텝당 한 번으로 줄이면, 실제 프로덕션 LLM 학습에서 큰 이득을 얻을 수 있었습니다(한 사례에서는 스텝마다 기울기 리덕션에 드는 시간이 몇 분의 일로 줄었습니다). 컴파일러는 루프를 가로질러 집합 연산을 패턴 매칭할 수 없으므로, 이 변환을 스스로 할 수 없습니다.

## 왜 이렇게 설계했나요?

설계에 대해 자주 나오는 질문이 몇 가지 있습니다.

**왜 Replicated의 코탄젠트를 Unreduced로 하지 않나요?** 그렇게 해도 일관성은 있지만 선택지가 줄어듭니다. 복제된 값을 반환하는 코드는 많으며(손실 값이 한 예입니다), 그 코탄젠트를 unreduced로 만들면 기존 프로그램에 예상치 못한 통신 요구가 생깁니다. `Replicated ↔ Replicated`를 유지하고 `Reduced ↔ Unreduced`를 별도의 쌍으로 추가하면, 기울기가 복제된 상태로 나올지(리덕션을 즉시 대신 해 줍니다) unreduced로 나올지(리덕션을 어디에 둘지는 여러분이 정합니다) 배열마다 선택할 수 있으며, 그 선택은 순방향 패스에서 통신 없는 캐스트로 이루어집니다.

**Unreduced에 이론적 근거가 있나요, 아니면 그저 실용적인 요령인가요?** 이와 비슷한 무언가가 필연적이라는 논증이 있습니다. 다음 조건을 원한다고 합시다. 어느 하나도 따로 보면 별난 조건이 아닙니다:

1. 자동 미분은 연산 단위로 통신 비용을 보존해야 합니다. 즉, 통신이 필요 없는 순방향 연산은 통신이 필요 없는 역방향 연산으로 전치되어야 합니다(적어도 그런 역방향 패스를 작성할 *어떤* 방법은 있어야 합니다).
2. 복제를 표현할 수 있어야 합니다(샤딩된 축*만* 있기를 원하지는 않습니다).
3. 통신이 없는 순방향 연산인, 복제된 스칼라와 샤딩된 벡터의 곱셈을 표현할 수 있어야 합니다.
4. 코탄젠트의 형태는 프라이멀의 형태와 같아야 합니다.

(3)을 스칼라에 대해 전치하면, 샤딩된 코탄젠트 벡터를 복제된 스칼라의 코탄젠트로 매핑하게 됩니다. 이를 통신 없이 하려면(1), 형태는 스칼라이면서(4) 아직 합산하지 않은 답의 장치별 *조각*만 담고 있는 상태가 필연적으로 필요합니다. 그것이 바로 Unreduced입니다. (전제 4가 없다면 장치로 인덱싱하는 축을 하나 더 붙여서 흉내 낼 수 있습니다. Unreduced는 사실상 그 축을 형태가 아니라 샤딩에서 관리하는 것입니다.)

## 수동 모드: 자동 미분과 `shard_map`

수동 모드({ref}`jax-201-shard-map`)에서는 장치별 코드를 작성하며 통신이 명시적입니다. AllReduce는 `out_sharding`에 함축되어 있거나 `reshard`가 수행하는 것이 아니라, 여러분이 직접 배치하는 `jax.lax.psum`입니다. 위에서 설명한 모든 장치에는 수동 모드에서 대응하는 것이 있으며, 코탄젠트 타입은 프라이멀 타입의 함수라는 같은 규칙을 따릅니다.

`shard_map` 안에서 타입은, 맵이 수동으로 다루는 메시 축마다 각 값이 다른 장치의 대응하는 값과 어떤 관계인지 기록합니다. 축마다 네 가지 상태가 있으며, 이는 바깥의 네 가지 샤딩 상태에 대응합니다(더 자세한 소개는 {ref}`jax-201-shard-map` 문서를 참고하세요):

| 바깥(명시적 모드)        | 안(수동 모드)           | `X`를 따라 각 장치가 가진 것   |
|--------------------------|-------------------------|--------------------------------|
| 샤딩됨, `f32[8@X]`       | varying, `f32[4]{V:X}`  | 서로 다른 값                   |
| 복제됨, `f32[4]`         | invarying, `f32[4]`     | 같은 값                        |
| unreduced, `f32[4]{U:X}` | unreduced, `f32[4]{U:X}`| 실제 값의 부분합               |
| reduced, `f32[4]{R:X}`   | reduced, `f32[4]{R:X}`  | 같은 값이며 코탄젠트가 unreduced |

이 대응 관계는 `in_specs`와 `out_specs`가 이어 줍니다. `P('X')` 입력은 안에서 varying 값에, `P()`는 invarying 값에 바인딩되고, `P(unreduced={'X'})`와 `P(reduced={'X'})`는 그대로 통과합니다. (바깥 타입과 다른 점이 하나 있습니다. 샤딩됨은 `8@X`처럼 나뉘는 배열 축을 지정하지만, 안에서는 이미 나뉜 뒤이므로 varying은 메시 축에 대한 사실일 뿐입니다.) 코탄젠트 대응 관계는 위의 것과 같습니다. varying과 invarying은 각각 자기 자신이 코탄젠트 타입이고, unreduced와 reduced는 서로 바뀝니다.

다음은 unreduced 절의 행렬 곱셈을 같은 `a`와 `b`를 사용해 장치별 코드로 작성한 것입니다:

```{code-cell}
@jax.shard_map(in_specs=(jax.P(None, 'X'), jax.P('X', None)),
               out_specs=jax.P(None, None, unreduced={'X'}))
def matmul_partial(a, b):
  out = a @ b   # 이 장치가 가진 조각들의 로컬 행렬 곱셈: 부분합
  return jax.lax.pcast(out, 'X', to='unreduced')

c = matmul_partial(a, b)
print(jax.typeof(c))
```

각 장치는 `a`의 열 블록과 `b`의 행 블록을 곱하며, 이 계산의 결과는 `X`에 대해 *varying*입니다. 즉, 장치마다 다른 부분합을 가집니다. unreduced로의 `pcast`는 varying을 unreduced로 바꾸는 공짜 캐스트입니다. 본문의 출력 타입이 unreduced `out_specs`와 일치해야 하므로 `shard_map`은 여기서 이 캐스트를 요구합니다. 바깥에서는 앞서 `out_sharding`으로 만든 것과 똑같은 `float32[2,2]{U:X}` 값을 얻습니다. 역방향 패스는 다음과 같습니다:

```{code-cell}
def matmul_loss(a, b):
  return jnp.sum(jax.reshard(matmul_partial(a, b), jax.P(None, None)))

print(jax.jit(jax.grad(matmul_loss, argnums=(0, 1))).trace(a, b).jaxpr)
```

두 `shard_map` 방정식을 읽어 봅시다. 순방향 방정식의 본문은 varying 피연산자에 대한 로컬 `dot_general`과 그 뒤에 오는 공짜 `vary_unreduced_cast`입니다. 역방향 방정식에서는 unreduced 출력의 코탄젠트가 `in_specs=P(None, None, reduced={'X'})`로 들어오고(경계의 스펙도 코탄젠트 대응 관계를 따릅니다), 본문은 `reduced_vary_cast`(순방향의 공짜 캐스트를 전치한 것으로, 역시 공짜입니다)와 그 뒤에 오는 로컬 dot 두 개입니다. 어느 본문에도 통신은 없습니다. 유일한 AllReduce는 바깥 `reshard`의 전치이며, 명시적 모드가 두었던 바로 그 자리에 있습니다.

더 일반적으로 말하면, 수동 모드에서 모든 타입 캐스트(`jax.lax.pcast`)는 공짜이고 통신은 `psum`이 담당하며, 전치하면 둘이 짝을 이룹니다:

| 순방향                           | 타입                 | 전치                             | 타입                  |
|----------------------------------|----------------------|----------------------------------|-----------------------|
| `jax.lax.psum`                   | varying → invarying  | `jax.lax.pcast(..., to='varying')` | invarying → varying |
| `jax.lax.pcast(..., to='reduced')` | invarying → reduced | unreduced 값에 대한 `jax.lax.psum` | unreduced → invarying |
| `jax.lax.pcast(..., to='unreduced')` | varying → unreduced | `jax.lax.pcast(..., to='varying')` | reduced → varying |

첫 번째 행은 고전적인 이야기입니다([shard_map 전치 JEP](https://docs.jax.dev/en/latest/jep/17111-shmap-transpose.html)와 {ref}`jax-201-shard-map` 문서의 집합 연산 표를 참고하세요). 합산을 전치하면 varying으로 표시하는 연산이 됩니다. 두 번째 행은 이 페이지에서 소개한 핵심 요령의 수동 모드 버전입니다. 순방향 패스에서 reduced로 바꾸는 공짜 캐스트를 전치하면, 역방향 패스에서 그 비용을 치르는 `psum`이 됩니다. 그리고 세 번째 행은 양방향 모두 공짜입니다. 값이 부분합이라고 선언하는 것은 어느 방향으로든 데이터를 옮기지 않기 때문입니다. 명시적 모드에서와 마찬가지로, 순방향 코드의 어디에 공짜 캐스트를 두느냐가 역방향 패스의 `psum`이 실행되는 위치를 결정합니다.

따라서 reduced 가중치 패턴을 그대로 가져다 쓸 수 있습니다. 가중치가 들어올 때 reduced 타입을 지정하면, 역방향 패스 어디에도 `psum` 없이 기울기가 unreduced로 나옵니다:

```{code-cell}
w_r = jax.reshard(w, jax.P(None, None, reduced={'X'}))

@jax.shard_map(in_specs=(jax.P('X', None), jax.P(None, None, reduced={'X'})),
               out_specs=jax.P('X', None))
def apply_layer(x, w):
  return jnp.tanh(x @ w)

dw = jax.grad(lambda w, x: jnp.sum(apply_layer(x, w) ** 2))(w_r, x)
print(jax.typeof(dw))
```

따라서 레이어를 `shard_map`으로 작성한 모델도 위 예제와 똑같이, 스텝마다 단 한 번의 AllReduce로 마이크로배치에 걸쳐 unreduced 기울기를 누적합니다. 집합 연산과 그 전치의 전체 표는 {ref}`jax-201-shard-map` 문서를 참고하세요.
