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

# 아래에 나오는 코드 셀 트레이스백을 간결하게 표시합니다.
%xmode minimal
```

```{code-cell}
:tags: [remove-cell]

import jax
jax.config.update('jax_num_cpu_devices', 8)  # 샤딩 절에서 사용할 장치 8개를 시뮬레이션합니다
```

(jax-201-callbacks)=
# 외부 콜백

<!--* freshness: { reviewed: '2026-07-10' } *-->

이 문서에서는 컴파일된 JAX 코드가 호스트에서 Python 코드를 실행할 수 있게 해 주는 JAX의 콜백 {func}`jax.pure_callback`, {func}`jax.experimental.io_callback`, {func}`jax.debug.callback`을 다룹니다. {func}`~jax.jit`, {func}`~jax.vmap`, {func}`~jax.grad` 같은 JAX 변환 안에서도 콜백을 사용할 수 있지만, 콜백 종류마다 지원하는 변환이 다릅니다.

## 콜백이 필요한 이유

콜백 루틴은 런타임에 코드를 **호스트에서** 실행하는 방법입니다. 간단한 예로, 계산 도중에 어떤 변수의 *값*을 출력하고 싶다고 합시다. 단순히 Python {func}`print` 문을 사용하면 다음과 같습니다:

```{code-cell}
import jax

@jax.jit
def f(x):
  y = x + 1
  print("intermediate value: {}".format(y))
  return y * 2

result = f(2)
```

출력된 것은 런타임 값이 아니라 트레이싱 시점의 추상 값입니다. (JAX의 *트레이싱*이 낯설다면 {ref}`jax-101-tracing`의 입문 설명을 참고하세요.)

런타임에 값을 출력하려면 {func}`jax.debug.print` 같은 콜백이 필요합니다(디버깅에 관한 자세한 내용은 {doc}`debugging`에서 다룹니다):

```{code-cell}
@jax.jit
def f(x):
  y = x + 1
  jax.debug.print("intermediate value: {}", y)
  return y * 2

result = f(2)
```

이 코드는 `y`의 런타임 값을 CPU {class}`jax.Array`로 호스트 프로세스에 다시 전달하고, 호스트가 이를 출력하는 방식으로 동작합니다.

(jax-201-callbacks-flavors)=
## 콜백의 종류

JAX는 상황에 맞게 설계된 여러 가지 콜백을 제공합니다:

- {func}`jax.pure_callback`: 순수 함수, 즉 부수 효과가 없는 함수에 적합합니다. {ref}`jax-201-pure-callback`를 참고하세요.
- {func}`jax.experimental.io_callback`: 디스크에서 데이터를 읽거나 쓰는 함수처럼 순수하지 않은 함수에 적합합니다. {ref}`jax-201-io-callback`를 참고하세요.
- {func}`jax.debug.callback`: 컴파일러의 실행 동작을 그대로 반영해야 하는 함수에 적합합니다. {ref}`jax-201-debug-callback`를 참고하세요.

(앞에서 사용한 {func}`jax.debug.print` 함수는 {func}`jax.debug.callback`을 감싼 래퍼입니다.)

사용자 관점에서 이 세 가지 콜백의 주된 차이는 어떤 변환과 컴파일러 최적화를 허용하는가에 있습니다.

|콜백 함수 | 반환값 지원 | `jit` | `vmap` | `grad` | `scan`/`while_loop` | 실행 보장 |
|-------------------------------------|----|----|----|----|----|----|
|{func}`jax.pure_callback`            | ✅ | ✅ | ✅ | ❌¹ | ✅ | ❌ |
|{func}`jax.experimental.io_callback` | ✅ | ✅ | ✅/❌² | ❌ | ✅³ | ✅ |
|{func}`jax.debug.callback`           | ❌ | ✅ | ✅ | ✅ | ✅ | ❌ |

¹ `jax.pure_callback`은 `custom_jvp`와 함께 사용하면 자동 미분과 호환되게 만들 수 있습니다.

² `jax.experimental.io_callback`은 `ordered=False`일 때만 `vmap`과 호환됩니다.

³ `io_callback`을 포함한 `scan`/`while_loop`에 `vmap`을 적용할 때의 의미론은 복잡하며, 향후 릴리스에서 동작이 바뀔 수 있습니다.

(jax-201-pure-callback)=
### `pure_callback` 살펴보기

순수 함수, 즉 (값 출력, 디스크에서 데이터 읽기, 전역 상태 업데이트 같은) 부수 효과가 없는 함수를 호스트에서 실행하고 싶다면 일반적으로 {func}`jax.pure_callback`을 사용하면 됩니다.

{func}`jax.pure_callback`에 전달하는 함수가 실제로 순수해야 하는 것은 아니지만, JAX의 변환과 고차 함수는 이 함수가 순수하다고 가정합니다. 따라서 아무런 경고 없이 생략되거나 여러 번 호출될 수 있습니다.

```{code-cell}
import jax
import jax.numpy as jnp
import numpy as np

def f_host(x):
  # jax.numpy가 아닌 numpy 연산을 호출합니다:
  return np.sin(x).astype(x.dtype)

def f(x):
  result_shape = jax.ShapeDtypeStruct.like(x)
  return jax.pure_callback(f_host, result_shape, x, vmap_method='sequential')

x = jnp.arange(5.0)
f(x)
```

JAX는 `pure_callback`을 자유롭게 생략하거나 중복 실행할 수 있으므로, `jit` 같은 변환은 물론 `scan`과 `while_loop` 같은 고차 프리미티브와도 그대로 호환됩니다:

```{code-cell}
jax.jit(f)(x)
```

```{code-cell}
def body_fun(_, x):
  return _, f(x)
jax.lax.scan(body_fun, None, jnp.arange(5.0))[1]
```

`pure_callback`을 호출할 때 `vmap_method`를 지정했으므로 `vmap`과도 호환됩니다:

```{code-cell}
jax.vmap(f)(x)
```

하지만 JAX가 콜백의 내용을 들여다볼 방법이 없으므로 `pure_callback`의 자동 미분 의미론은 정의되어 있지 않습니다:

```{code-cell}
:tags: [raises-exception]

jax.grad(f)(x)
```

`pure_callback`을 {func}`jax.custom_jvp`와 함께 사용하는 예제는 아래의 {ref}`jax-201-callbacks-custom-jvp`을 참고하세요.

`pure_callback`에 전달한 함수는 설계상 부수 효과가 없는 것으로 취급됩니다. 그 결과 함수의 출력이 사용되지 않으면 컴파일러가 콜백을 완전히 제거할 수도 있습니다:

```{code-cell}
def print_something():
  print('printing something')
  return np.int32(0)

@jax.jit
def f1():
  return jax.pure_callback(print_something, np.int32(0))
f1();
```

```{code-cell}
@jax.jit
def f2():
  jax.pure_callback(print_something, np.int32(0))
  return 1.0
f2();
```

`f1`에서는 콜백의 출력이 함수의 반환값에 사용되므로 콜백이 실행되고 출력 내용이 보입니다. 반면 `f2`에서는 콜백의 출력이 사용되지 않으므로, 컴파일러가 이를 알아채고 함수 호출을 제거합니다. 부수 효과가 없는 함수에 대한 콜백으로서는 이것이 올바른 의미론입니다.

#### `pure_callback`과 예외

JAX 변환의 맥락에서 Python 런타임 예외는 부수 효과로 보아야 합니다. 즉 `pure_callback` 안에서 의도적으로 오류를 발생시키면 API 계약을 어기는 것이며, 그 결과 만들어진 프로그램의 동작은 정의되지 않습니다. 특히 그런 프로그램이 어떤 식으로 중단되는지는 일반적으로 백엔드에 따라 다르고, 세부 동작은 향후 릴리스에서 바뀔 수 있습니다.

또한 `pure_callback`에 순수하지 않은 함수를 전달하면 {func}`jax.jit`이나 {func}`jax.vmap` 같은 변환에서 예상치 못한 동작이 나타날 수 있습니다. `pure_callback`의 변환 규칙은 콜백 함수가 순수하다는 가정 아래 정의되어 있기 때문입니다. 다음은 순수하지 않은 콜백이 `vmap`에서 예상과 다르게 동작하는 간단한 예입니다:
```python
import jax
import jax.numpy as jnp

def raise_via_callback(x):
  def _raise(x):
    raise ValueError(f"value of x is {x}")
  return jax.pure_callback(_raise, x, x, vmap_method='sequential')

def raise_if_negative(x):
  return jax.lax.cond(x < 0, raise_via_callback, lambda x: x, x)

x_batch = jnp.arange(4)

[raise_if_negative(x) for x in x_batch]  # 오류가 발생하지 않습니다

jax.vmap(raise_if_negative)(x_batch)  # 오류 발생: "ValueError: value of x is 0"
```
`vmap` 안에서 배치 처리된 `cond`는 두 분기를 모두 평가하므로, 음수가 아닌 항목에 대해서도 콜백이 실행됩니다. 이런 예상치 못한 동작을 피하려면 `pure_callback`으로 런타임 오류를 발생시키지 않는 것이 좋습니다.


(jax-201-io-callback)=
### `io_callback` 살펴보기

{func}`jax.pure_callback`과 달리 {func}`jax.experimental.io_callback`은 순수하지 않은 함수, 즉 부수 효과가 있는 함수에 사용하도록 만들어졌습니다.

예를 들어 다음은 호스트에 있는 전역 NumPy 난수 생성기를 호출하는 콜백입니다. NumPy에서 난수를 생성하면 난수 상태가 업데이트되는 부수 효과가 있으므로 이는 순수하지 않은 연산입니다. (이 코드는 `io_callback`을 보여 주기 위한 간단한 예제일 뿐, JAX에서 난수를 생성하는 권장 방법이 아닙니다!)

```{code-cell}
from jax.experimental import io_callback
from functools import partial

global_rng = np.random.default_rng(0)

def host_side_random_like(x):
  """Generate a random array like x using the global_rng state"""
  # 여기에는 두 가지 부수 효과가 있습니다:
  # - 형태와 dtype 출력
  # - global_rng 호출과 그에 따른 상태 업데이트
  print(f'generating {x.dtype}{list(x.shape)}')
  return global_rng.uniform(size=x.shape).astype(x.dtype)

@jax.jit
def numpy_random_like(x):
  return io_callback(host_side_random_like, x, x)

x = jnp.zeros(5)
numpy_random_like(x)
```

`io_callback`은 기본적으로 `vmap`과 호환됩니다:

```{code-cell}
jax.vmap(numpy_random_like)(x)
```

다만 이때 매핑된 콜백이 어떤 순서로든 실행될 수 있다는 점에 유의하세요. 예를 들어 GPU에서 실행하면 매핑된 출력의 순서가 실행할 때마다 달라질 수 있습니다.

콜백의 순서를 반드시 유지해야 한다면 `ordered=True`로 설정하세요. 이 경우 `vmap`을 적용하려 하면 오류가 발생합니다:

```{code-cell}
:tags: [raises-exception]

@jax.jit
def numpy_random_like_ordered(x):
  return io_callback(host_side_random_like, x, x, ordered=True)

jax.vmap(numpy_random_like_ordered)(x)
```

반면 `scan`과 `while_loop`는 순서를 강제하는지와 관계없이 `io_callback`과 함께 동작합니다:

```{code-cell}
def body_fun(_, x):
  return _, numpy_random_like_ordered(x)
jax.lax.scan(body_fun, None, jnp.arange(5.0))[1]
```

`pure_callback`과 마찬가지로 `io_callback`도 미분 대상 변수를 전달받으면 자동 미분에서 실패합니다:

```{code-cell}
:tags: [raises-exception]

jax.grad(numpy_random_like)(x)
```

하지만 콜백이 미분 대상 변수에 의존하지 않으면 실행됩니다:

```{code-cell}
@jax.jit
def f(x):
  io_callback(lambda: print('hello'), None)
  return x

jax.grad(f)(1.0);
```

`pure_callback`과 달리, 이 경우 콜백의 출력이 이후 계산에 사용되지 않더라도 컴파일러는 콜백 실행을 제거하지 않습니다.


(jax-201-debug-callback)=
### `debug.callback` 살펴보기

`pure_callback`과 `io_callback`은 모두 호출하는 함수의 순수성에 대해 일정한 가정을 강제하며, JAX의 변환과 컴파일 체계가 할 수 있는 일을 여러 방식으로 제한합니다. `debug.callback`은 콜백 함수에 대해 사실상 *아무것도* 가정하지 않으므로, 콜백의 동작은 프로그램이 실행되는 동안 JAX가 하는 일을 정확히 반영합니다. 또한 `debug.callback`은 프로그램에 어떤 값도 반환할 수 *없습니다*.

```{code-cell}
from jax import debug

def log_value(x):
  # 실제 로깅 호출이 들어갈 수도 있지만, 여기서는
  # 설명을 위해 print()를 사용합니다
  print("log:", x)

@jax.jit
def f(x):
  debug.callback(log_value, x)
  return x

f(1.0);
```

디버그 콜백은 `vmap`과 호환됩니다:

```{code-cell}
x = jnp.arange(5.0)
jax.vmap(f)(x);
```

`grad`를 비롯한 자동 미분 변환과도 호환됩니다:

```{code-cell}
jax.grad(f)(1.0);
```

따라서 범용 디버깅에는 `pure_callback`이나 `io_callback`보다 `debug.callback`이 더 유용할 수 있습니다. `jax.debug.print`와 함께 {doc}`debugging`에서 더 자세히 다룹니다.

(jax-201-callbacks-sharding)=
## 콜백과 샤딩

콜백은 컴파일된 계산 밖인 호스트에서 실행됩니다. 인자가 여러 장치에 걸쳐 샤딩되어 있을 때({doc}`sharding` 참고) 콜백이 어디서 실행되고 무엇을 보게 되는지는 모드에 따라 다릅니다.

전역 관점 모드(명시적 샤딩 또는 자동 샤딩)에서 콜백은 프로그램의 나머지 부분과 마찬가지로 커다란 기계가 하나 있는 것처럼 동작합니다. 인자를 장치 하나로 모은 다음, 그 장치의 호스트에서 전체 전역 값으로 콜백을 한 번 실행합니다:

```{code-cell}
def host_fn(x):
  print(f"callback received shape {x.shape}")
  return np.asarray(x) * 2

def f(x):
  return jax.pure_callback(host_fn, jax.ShapeDtypeStruct.like(x), x)

mesh = jax.make_mesh((8,), ('i',))

with jax.set_mesh(mesh):
  x = jax.device_put(jnp.arange(8.0), jax.P('i'))
  out = jax.jit(f)(x)  # 한데 모은 전체 배열로 콜백이 한 번 실행됩니다
out
```

이는 의미론적으로 일관된 동작이지만 비용이 따릅니다. 배열 전체(와 콜백의 작업)가 장치 하나와 그 호스트에 집중되므로, 규모가 커지면 느려지거나 메모리를 초과할 수 있습니다.

{func}`jax.shard_map`({doc}`shard-map`)을 사용하는 완전 수동 모드에서는 유지해야 할 전역 관점이 없습니다. 본문이 장치별로 실행되고 콜백도 마찬가지여서, 장치마다 한 번씩 호출되며 각 호출은 자신의 샤드만 봅니다:

```{code-cell}
with jax.set_mesh(mesh):
  out = jax.shard_map(f, in_specs=jax.P('i'), out_specs=jax.P('i'))(x)  # 장치마다 콜백 한 번
out
```

이러한 장치별 동작이 일반적으로 쓰이는 패턴입니다. 데이터를 로컬에 유지할 수 있고, 분산 프로그램에서 샤드별 로깅이나 호스트별 데이터 로딩을 표현하는 방법이기도 합니다.

(jax-201-callbacks-custom-jvp)=
## 예제: `custom_jvp`와 함께 사용하는 `pure_callback`

{func}`jax.pure_callback`을 유용하게 활용하는 한 가지 방법은 {func}`jax.custom_jvp`와 결합하는 것입니다. ({func}`jax.custom_jvp`에 관한 자세한 내용은 {ref}`jax-301-custom-jvp-vjp`를 참고하세요.)

아직 {mod}`jax.scipy`나 {mod}`jax.numpy`에서 제공하지 않는 SciPy 또는 NumPy 함수를 감싸 JAX와 호환되는 래퍼를 만들고 싶다고 합시다.

여기서는 {func}`scipy.special.jv`로 제공되는 제1종 베셀 함수의 래퍼를 만들어 보겠습니다. 먼저 간단한 {func}`~jax.pure_callback`을 정의합니다:

```{code-cell}
import jax
import jax.numpy as jnp
import scipy.special

def jv(v, z):
  v, z = jnp.asarray(v), jnp.asarray(z)

  # 차수 v가 정수 타입이어야 한다고 제한합니다. 이렇게 하면
  # 아래의 JVP 규칙이 단순해집니다.
  assert jnp.issubdtype(v.dtype, jnp.integer)

  # 입력을 비정밀(inexact) 타입(부동소수점/복소수)으로 승격합니다.
  # jnp.result_type()은 enable_x64 플래그를 고려합니다.
  z = z.astype(jnp.result_type(float, z.dtype))

  # 기대하는 dtype을 반환하도록 scipy 함수를 감쌉니다.
  _scipy_jv = lambda v, z: scipy.special.jv(v, z).astype(z.dtype)

  # 출력의 기대 형태와 dtype을 정의합니다.
  result_shape_dtype = jax.ShapeDtypeStruct(
      shape=jnp.broadcast_shapes(v.shape, z.shape),
      dtype=z.dtype)

  # scipy.special.jv는 브로드캐스트된 입력을 처리하므로 vmap_method="broadcast_all"을 사용합니다.
  return jax.pure_callback(_scipy_jv, result_shape_dtype, v, z, vmap_method="broadcast_all")
```

이제 {func}`~jax.jit`과 {func}`~jax.vmap`으로 변환한 경우를 포함해, 변환된 JAX 코드에서 {func}`scipy.special.jv`를 호출할 수 있습니다:

```{code-cell}
from functools import partial
j1 = partial(jv, 1)
z = jnp.arange(5.0)
```

```{code-cell}
print(j1(z))
```

{func}`~jax.jit`을 적용해도 결과는 같습니다:

```{code-cell}
print(jax.jit(j1)(z))
```

{func}`~jax.vmap`을 적용해도 역시 결과는 같습니다:

```{code-cell}
print(jax.vmap(j1)(z))
```

하지만 이 함수에는 자동 미분 규칙이 정의되어 있지 않으므로 {func}`~jax.grad`를 호출하면 오류가 발생합니다:

```{code-cell}
:tags: [raises-exception]

jax.grad(j1)(z)
```

이 함수의 커스텀 기울기 규칙을 정의해 봅시다. [제1종 베셀 함수](https://en.wikipedia.org/?title=Bessel_function_of_the_first_kind)의 정의를 살펴보면, 인자 `z`에 대한 도함수에 비교적 간단한 점화 관계가 있습니다:

$$
\frac{d}{dz} J_\nu(z) = \left\{
\begin{eqnarray}
-J_1(z),\ &\nu=0\\
[J_{\nu - 1}(z) - J_{\nu + 1}(z)]/2,\ &\nu\ne 0
\end{eqnarray}\right.
$$

$\nu$에 대한 기울기는 더 복잡하지만, `v` 인자를 정수 타입으로 제한했으므로 이 예제에서는 신경 쓰지 않아도 됩니다.

{func}`jax.custom_jvp`를 사용해 콜백 함수에 이 자동 미분 규칙을 정의할 수 있습니다:

```{code-cell}
jv = jax.custom_jvp(jv)

@jv.defjvp
def _jv_jvp(primals, tangents):
  v, z = primals
  _, z_dot = tangents  # 참고: v는 정수이므로 v_dot은 항상 0입니다.
  jv_minus_1, jv_plus_1 = jv(v - 1, z), jv(v + 1, z)
  djv_dz = jnp.where(v == 0, -jv_plus_1, 0.5 * (jv_minus_1 - jv_plus_1))
  return jv(v, z), z_dot * djv_dz
```

이제 함수의 기울기가 올바르게 계산됩니다:

```{code-cell}
j1 = partial(jv, 1)
print(jax.grad(j1)(2.0))
```

게다가 JVP 규칙이 `jv` 자체를 이용해 정의되었으므로, 2차 이상의 도함수도 덤으로 얻을 수 있습니다:

```{code-cell}
jax.hessian(j1)(2.0)
```

이 모든 것이 JAX에서 올바르게 동작하기는 하지만, 콜백 기반의 `jv` 함수를 호출할 때마다 입력 데이터를 장치에서 호스트로 전달하고 {func}`scipy.special.jv`의 출력을 호스트에서 장치로 다시 전달한다는 점을 기억하세요.

GPU나 TPU 같은 가속기에서 실행할 때는 이러한 데이터 이동과 호스트 동기화 때문에 `jv`를 호출할 때마다 상당한 오버헤드가 생길 수 있습니다.

하지만 단일 CPU에서 JAX를 실행한다면("호스트"와 "장치"가 같은 하드웨어에 있는 경우) JAX는 일반적으로 이 데이터 전송을 복사 없이(zero-copy) 빠르게 처리하므로, 이 패턴은 JAX의 기능을 비교적 간단하게 확장하는 방법이 됩니다.
