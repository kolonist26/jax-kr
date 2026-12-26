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

(jax-101-state)=
# 상태를 가진 계산

<!--* freshness: { reviewed: '2026-07-09' } *-->

실제 프로그램에는 상태가 있습니다. 학습 스텝마다 바뀌는 모델 파라미터, 옵티마이저의 모멘텀, 이동 통계량, 카운터 등이 그렇습니다. 이 페이지에서는 JAX에서 상태를 가진 계산을 표현하는 두 가지 방법을 다룹니다:

1. **순수 함수 사이로 상태 전달하기**: 상태가 인자로 들어가고 반환값으로 나옵니다. 고전적인 패턴이며, JAX 생태계 거의 전체가 이 방식으로 상태를 다룹니다.
2. **Ref**: 명시적인 가변 배열입니다. 상태를 일일이 전달하기가 번거롭거나 메모리에 제자리(in-place)로 쓰고 싶을 때 사용합니다.

## 트레이싱할 수 없는 상태의 문제

상태를 가진 간단한 프로그램인 카운터로 시작해 봅시다.

```{code-cell}
import jax
import jax.numpy as jnp

class Counter:
  """A simple counter."""

  def __init__(self):
    self.n = 0

  def count(self) -> int:
    """Increments the counter and returns the new value."""
    self.n += 1
    return self.n

counter = Counter()

for _ in range(3):
  print(counter.count())
```

`n` 속성은 호출 사이에 카운터의 *상태*를 유지하며, 부수 효과로 업데이트됩니다. 평범한 Python에서는 잘 동작하지만 JAX 변환을 적용하면 무너집니다. {ref}`jax-101-tracing`에서 본 jaxpr 확인 관용구로 트레이싱이 무엇을 기록하는지 살펴보면 정확한 이유를 알 수 있습니다:

```{code-cell}
counter = Counter()
jax.jit(counter.count).trace().jaxpr
```

기록된 프로그램은 입력을 받지 않고, 아무 연산도 수행하지 않으며, 항상 1을 반환합니다. 부수 효과인 `self.n += 1`은 트레이싱 시점에 한 번 실행되었습니다. `self.n`이 만들어 낸 *값*은 상수로 캡처되었고, 상태 업데이트 자체는 jaxpr 어디에도 없습니다. 트레이싱된 이 결과를 바탕으로 동작하는 변환은 모두 영원히 1을 반환하는 함수를 다루게 됩니다. (트레이싱 결과를 캐싱하는 `jax.jit`에서는 정확히 그런 현상을 보게 됩니다. 컴파일된 카운터는 호출할 때마다 1을 반환합니다.)

## 순수 함수 사이로 상태 전달하기

해결 방법은 상태를 함수 인터페이스의 일부로 만드는 것입니다. 현재 상태를 인자로 받고, 업데이트된 상태를 출력과 함께 반환합니다.

```{code-cell}
CounterState = int

class CounterV2:

  def count(self, n: CounterState) -> tuple[int, CounterState]:
    # n+1을 한 번만 반환해도 되지만, 여기서는 설명을 위해
    # 출력으로서의 역할과 카운터 상태로서의 역할을 구분했습니다.
    return n + 1, n + 1

  def reset(self) -> CounterState:
    return 0

counter = CounterV2()
state = counter.reset()

for _ in range(3):
  value, state = counter.count(state)
  print(value)
```

이제 호출하는 쪽에서 상태를 명시적으로 관리합니다. 그 대신 `count`는 순수 함수가 되어 트레이싱하기 쉬워졌고, jaxpr도 사뭇 달라집니다:

```{code-cell}
jax.jit(counter.count).trace(0).jaxpr
```

상태는 기록된 프로그램을 통해 눈에 보이게 흐릅니다. 인자로 들어가서 결과로 나옵니다. 상수로 박히거나 숨겨진 것이 없으므로 모든 변환이 이 함수를 올바르게 다룹니다.

카운터에 적용한 이 방법은 상태를 가진 모든 계산에 통합니다. 다음과 같은 형태의 클래스를

```python
class StatefulClass:

  state: State

  def stateful_method(self, *args, **kwargs) -> Output:
    ...
```

다음과 같은 형태의 함수로 바꾸면 됩니다

```python
def stateless_method(state: State, *args, **kwargs) -> tuple[Output, State]:
  ...
```

이는 흔히 쓰이는 [함수형 프로그래밍](https://en.wikipedia.org/wiki/Functional_programming) 패턴이며, 거의 모든 JAX 프로그램이 이 방식으로 상태를 표현합니다. 가장 흔한 예는 학습 루프입니다. 파라미터와 옵티마이저 상태가 스텝마다 순수한 `update` 함수를 거쳐 갑니다:

```{code-cell}
def update(params, opt_state, batch):
  """One training step: consume state, produce new state."""
  grads = jax.grad(loss_fn)(params, batch)
  new_params, new_opt_state = optimizer_step(params, grads, opt_state)
  return new_params, new_opt_state

def loss_fn(params, batch):
  x, y = batch
  return jnp.mean((params['w'] * x + params['b'] - y) ** 2)

def optimizer_step(params, grads, opt_state, lr=0.1, decay=0.9):
  # 모멘텀을 사용한 경사 하강법: 모멘텀이 옵티마이저 상태입니다
  new_opt_state = jax.tree.map(
      lambda m, g: decay * m + g, opt_state, grads)
  new_params = jax.tree.map(
      lambda p, m: p - lr * m, params, new_opt_state)
  return new_params, new_opt_state

params = {'w': jnp.float32(1.0), 'b': jnp.float32(0.0)}
opt_state = jax.tree.map(jnp.zeros_like, params)
batch = (jnp.array([1.0, 2.0, 3.0]), jnp.array([3.0, 5.0, 7.0]))

for step in range(100):
  params, opt_state = update(params, opt_state, batch)

print(jax.tree.map(lambda x: round(float(x), 2), params))  # y = 2x + 1에 맞음
```

여기서 상태가 *pytree*라는 점에 주목하세요. 덕분에 이 패턴은 형태를 바꾸지 않고도 카운터 하나에서 모델 전체로 확장됩니다({ref}`jax-101-pytrees` 참고). JAX 생태계 어디에서나 만나게 될 관례이기도 합니다. [Optax](https://optax.readthedocs.io/) 같은 옵티마이저 라이브러리는 `update(grads, opt_state, ...) -> (updates, new_opt_state)`를 중심으로 만들어졌고, 신경망 라이브러리도 파라미터를 같은 방식으로 다룹니다.

상태를 값으로 전달하면 또 다른 이점이 있습니다. 각 상태가 불변 스냅샷이므로 변환이 깔끔하게 적용됩니다. 별칭이 있는 메모리가 변경될까 걱정하지 않고 업데이트 스텝을 통과해 미분하거나, `vmap`으로 여러 독립적인 학습을 한꺼번에 실행할 수 있습니다.

(jax-101-refs)=
## Ref: 가변 배열

값을 전달하는 것이 표준적인 접근 방식이지만 불편할 때도 있습니다. 호출 스택 깊숙한 곳에 있는 함수가 정규화 통계량을 업데이트하거나 메트릭을 기록하려면, 그 경로에 있는 모든 함수가 시그니처를 통해 상태를 받고 돌려주어야 합니다.

이런 경우를 위해 JAX에는 제자리에서 읽고 쓸 수 있는 가변 배열인 **ref**가 있습니다. {func}`jax.new_ref <jax.ref.new_ref>`로 만듭니다:

```{code-cell}
x_ref = jax.new_ref(jnp.zeros(3))  # 초깃값이 [0., 0., 0.]인 새 배열 ref

@jax.jit
def f():
  x_ref[1] += 1.  # 인덱스를 사용한 덧셈 업데이트

print(x_ref)  # Ref([0., 0., 0.])
f()
f()
print(x_ref)  # Ref([0., 2., 0.])
```

`x_ref`라는 ref가 있을 때, `x_ref[...]`라고 쓰면 전체 값을 `Array`로 읽을 수 있고, `Array` 값을 갖는 표현식 `A`에 대해 `x_ref[...] = A`라고 쓰면 전체 값을 쓸 수 있습니다:

```{code-cell}
def g(x):
  x_ref = jax.new_ref(0.)
  x_ref[...] = jnp.sin(x)
  return x_ref[...]

print(jax.grad(g)(1.0))  # 0.54
```

Ref는 `Array`와 별개의 타입이며 몇 가지 중요한 제약과 한계가 있습니다. 특히 ref로 할 수 있는 일은 인덱스를 사용한 읽기와 쓰기가 거의 *전부*입니다. `Array`가 필요한 곳에 ref를 전달할 수 없습니다:

```{code-cell}
:tags: [raises-exception]

x_ref = jax.new_ref(1.0)
jnp.sin(x_ref)  # 오류! ref로는 수학 연산을 할 수 없음
```

수학 연산을 하려면 `jnp.sin(x_ref[...])`처럼 먼저 ref의 값을 읽어야 합니다.

읽기와 쓰기에는 모든 NumPy 인덱싱 표현식을 쓸 수 있습니다:

```{code-cell}
x_ref = jax.new_ref(jnp.arange(12.).reshape(3, 4))

# 정수 인덱싱
row = x_ref[0]
x_ref[1] = row

# 튜플 인덱싱
val = x_ref[1, 2]
x_ref[2, 3] = val

# 슬라이스 인덱싱
col = x_ref[:, 1]
x_ref[0, :3] = col

# 고급 정수 배열 인덱싱
vals = x_ref[jnp.array([0, 0, 1]), jnp.array([1, 2, 3])]
x_ref[jnp.array([1, 2, 1]), jnp.array([0, 0, 1])] = vals
```

인덱싱은 대체로 NumPy의 동작을 따르지만, 인덱스 값을 미리 알 수 있을 때 범위를 벗어나면 오류가 발생합니다(`Array`의 경우 읽기는 경계로 제한되고 쓰기는 버려지는 것과 다릅니다. {ref}`jax-101-arrays`를 참고하세요).

변경을 마쳤다면 {func}`jax.freeze <jax.ref.freeze>`를 사용하세요. 이 함수는 ref를 무효화하고(이후에 접근하면 오류가 발생합니다) 최종 값을 평범한 불변 `Array`로 반환합니다:

```{code-cell}
final = jax.freeze(x_ref)
final
```

(jax-101-ds)=
### `jax.ds`를 사용한 동적 슬라이싱

{func}`jax.jit`이나 {func}`jax.lax.fori_loop`처럼 트레이싱되는 코드 안에서는 JAX가 트레이싱 시점에 형태(shape)를 결정할 수 있도록 슬라이스의 길이를 정적으로 알 수 있어야 합니다. 경계가 트레이싱되는 값이면 `x_ref[start : stop]` 같은 표준 Python 슬라이스 문법은 실패합니다. 예를 들어 반복문에서 고정된 크기의 블록을 순회할 때는 각 슬라이스의 길이가 `4`로 일정한데도 실패합니다:

```{code-cell}
:tags: [raises-exception]

buf = jax.new_ref(jnp.ones(12))

def step_bad(i, _):
  prev = buf[(i - 1) * 4 : i * 4]
  buf[i * 4 : (i + 1) * 4] += prev

jax.lax.fori_loop(1, 3, step_bad, None)
```

동적 값을 사용해 `start` 인덱스에서 시작하는 `size` 크기의 슬라이스를 얻으려면 {func}`jax.ds(start, size) <jax.ds>`를 사용하세요(`jit` 안에서 새 JAX `Array`를 만들 때는 `size`가 여전히 정적이어야 합니다). `Ref`를 읽고 쓸 때 모두 동작하며, 일반 `Array`의 슬라이싱과 `.at` 업데이트에도 쓸 수 있습니다({ref}`jax-101-arrays` 참고):

```{code-cell}
@jax.jit
def block_cumsum(x_ref):
  block_size = 4
  def step(i, _):
    prev = x_ref[jax.ds((i - 1) * block_size, block_size)]
    x_ref[jax.ds(i * block_size, block_size)] += prev

  jax.lax.fori_loop(1, x_ref.shape[0] // block_size, step, None)

block_cumsum(buf)
print(buf)
```

### Ref와 순수성

Ref는 {ref}`jax-101-transformations`에서 다룬 순수성 조건과 어떻게 양립할까요? 함수적 순수성의 주된 이점 세 가지를 떠올려 봅시다. 사용자가 코드와 변환을 이해하기 쉬워지고, 컴파일러가 코드를 최적화하고 병렬화하고 확장하기 쉬워지며, JAX가 코드를 트레이싱하기 쉬워집니다.

역순으로 살펴보겠습니다. ref에 대한 연산은 가로챌 수 있으므로 트레이싱은 문제가 되지 않습니다. ref는 컴파일러의 최적화 능력을 어느 정도 제약하지만, 명시적으로 상태를 전달할 때와 같은 수준입니다. 이제 이해하기 쉬운지의 문제가 남는데, 여기서 새로 배워야 할 핵심은 ref가 변환과 어떻게 상호작용하는지입니다.

ref를 내부에서만 사용하는 함수는 여전히 순수 함수로 봅니다. 더 정확히 말하면, 명시적인 인자로든 클로저를 통해서든 ref를 입력으로 받는 함수만 순수하지 않습니다. 순수성은 호출하는 쪽의 관점에서 정해집니다. 따라서 ref를 내부에서 사용하는 함수는 여느 순수 함수와 똑같이 변환됩니다:

```{code-cell}
def normalize(x):        # 순수함: ref를 내부에서만 사용
  acc = jax.new_ref(0.0)
  acc[...] = jnp.sum(x)  # (실제 프로그램이라면 이보다 덜 자명한 일을 할 것입니다)
  return x / acc[...]

jax.grad(lambda x: normalize(x)[0])(jnp.arange(1.0, 4.0))
```

순수하지 않은 함수, 즉 ref를 입력으로 받는 함수는 제약이 더 많지만 그래도 여러 변환과 함께 쓸 수 있습니다. 예를 들어 ref 항목의 배치에 대해 순수하지 않은 함수를 `vmap`할 수 있습니다:

```{code-cell}
def scale_into(x, out_ref):   # 순수하지 않음: ref 인자를 받음
  out_ref[...] = 2.0 * x

xs = jnp.arange(3.0)
out_ref = jax.new_ref(jnp.zeros(3))
jax.vmap(scale_into)(xs, out_ref)   # 각 인스턴스가 자기 항목에 씀
print(out_ref[...])
```

*할 수 없는* 일은 ref를 클로저로 캡처한 함수를 `vmap`하는 것입니다. 배치의 모든 원소가 공유된 같은 위치에 쓰게 되므로 최종 값이 모호해집니다:

```{code-cell}
:tags: [raises-exception]

r = jax.new_ref(0.0)

def write_shared(x):
  r[...] = x    # 배치의 모든 원소가 같은 ref에 씁니다!

jax.vmap(write_shared)(jnp.arange(3.0))
```

### Ref의 제약

Ref에는 두 ref가 같은 메모리를 가리키는 *별칭*(aliasing)이나 그 밖에 프로그램의 의미가 불분명해지는 상황을 막기 위한 제약이 있습니다:

- `jit`으로 컴파일된 함수나 `jax.lax.scan` 같은 제어 흐름 연산의 본문에서 ref를 반환할 수 없습니다.
- `jit`으로 컴파일된 함수에 같은 ref를 두 번 전달할 수 없고, 함수가 바깥 스코프에서 캡처한 ref를 인자로 다시 전달할 수도 없습니다.
- ref는 생성된 스코프에서만 `freeze`할 수 있습니다.
- ref를 가리키는 ref는 만들 수 없습니다.
- 앞서 설명했듯이 ref를 클로저로 캡처한 함수에는 `vmap`(또는 `shard_map`)을 적용할 수 없습니다.

이 중 하나에 걸리면 오류 메시지가 그 사실을 직접 알려 줍니다. 일부 제약은 시간이 지나면 풀릴 수도 있습니다.

### Ref의 성능과 더 읽을거리

Ref는 성능을 위한 도구이기도 합니다. Ref에 쓰면 새 배열을 할당하지 않고 해당 버퍼를 제자리에서 업데이트합니다. 성능에 대한 자세한 내용은 {ref}`jax-201-jit`에서 다룹니다.

Ref는 자동 미분과도 상호작용합니다. 역방향 패스에서 값을 꺼내 오고, 여러 마이크로배치에 걸쳐 기울기를 제자리에서 누적하고, ref 인자에 대해 미분할 수 있습니다. 이 내용은 {ref}`jax-301-refs`에서 다룹니다.

## 다음 단계

이것으로 JAX에서 계산을 표현하는 방법을 모두 둘러보았습니다. 배열과 `jax.numpy`, `grad`와 `vmap`, 구조를 위한 pytree, 무작위성을 위한 키, 상태를 위한 값 전달 또는 ref를 살펴보았습니다.

이러한 계산을 *빠르게* 만드는 일은 `jax.jit`, 샤딩, 프로파일링의 몫이며, 성능과 확장을 다루는 문서가 여기서부터 이어집니다: {ref}`jax-201-jit`.
