# `custom_vjp`와 `nondiff_argnums` 업데이트 가이드
*mattjj@*
*2020년 10월 14일*

이 문서는 [JAX로 변환 가능한 Python 함수를 위한 커스텀 미분 규칙](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html) 노트북에서 설명하는 `jax.custom_vjp`에 익숙하다고 가정합니다.

## 업데이트할 내용

JAX [PR #4008](https://github.com/jax-ml/jax/pull/4008) 이후로는 `custom_vjp` 함수의 `nondiff_argnums`에 전달하는 인자가 `Tracer`(또는 `Tracer`를 담은 컨테이너)일 수 없습니다. 이는 기본적으로, 임의로 변환할 수 있는 코드를 작성하려면 배열 값 인자에 `nondiff_argnums`를 사용해서는 안 된다는 뜻입니다. `nondiff_argnums`는 Python 호출 가능 객체, 형태 튜플, 문자열처럼 배열이 아닌 값에만 사용해야 합니다.

지금까지 배열 값에 `nondiff_argnums`를 사용하던 곳에서는 이제 해당 값을 일반 인자로 전달하면 됩니다. `bwd` 규칙에서는 이 인자에 대응하는 값을 만들어야 하지만, 대응하는 기울기 값이 없음을 나타내는 `None` 값을 만들면 됩니다.

예를 들어 다음은 `clip_gradient`를 작성하는 **예전** 방식입니다. `hi`나 `lo`가 어떤 JAX 변환에서 온 `Tracer`이면 동작하지 않습니다.

```python
from functools import partial
import jax

@partial(jax.custom_vjp, nondiff_argnums=(0, 1))
def clip_gradient(lo, hi, x):
  return x  # 항등 함수

def clip_gradient_fwd(lo, hi, x):
  return x, None  # 저장할 잔차 값이 없습니다

def clip_gradient_bwd(lo, hi, _, g):
  return (jnp.clip(g, lo, hi),)

clip_gradient.defvjp(clip_gradient_fwd, clip_gradient_bwd)
```

다음은 임의의 변환을 지원하는 **새롭고** 멋진 방식입니다:

```python
import jax

@jax.custom_vjp  # nondiff_argnums가 없습니다!
def clip_gradient(lo, hi, x):
  return x  # 항등 함수

def clip_gradient_fwd(lo, hi, x):
  return x, (lo, hi)  # lo와 hi 값을 잔차로 저장합니다

def clip_gradient_bwd(res, g):
  lo, hi = res
  return (None, None, jnp.clip(g, lo, hi))  # lo와 hi에 대해서는 None을 반환합니다

clip_gradient.defvjp(clip_gradient_fwd, clip_gradient_bwd)
```

새로운 방식 대신 예전 방식을 사용하면, 문제가 생길 수 있는 모든 경우(즉 `nondiff_argnums` 인자에 `Tracer`가 전달된 경우)에 오류가 확실하게 발생합니다.

다음은 `custom_vjp`에 `nondiff_argnums`가 실제로 필요한 경우입니다:

```python
from functools import partial
import jax

@partial(jax.custom_vjp, nondiff_argnums=(0,))
def skip_app(f, x):
  return f(x)

def skip_app_fwd(f, x):
  return skip_app(f, x), None

def skip_app_bwd(f, _, g):
  return (g,)

skip_app.defvjp(skip_app_fwd, skip_app_bwd)
```


## 설명

`nondiff_argnums` 인자에 `Tracer`를 전달하는 동작에는 항상 버그가 있었습니다. 올바르게 동작하는 경우도 있었지만, 복잡하고 혼란스러운 오류 메시지로 이어지는 경우도 있었습니다.

버그의 본질은 `nondiff_argnums`가 어휘적 클로저(lexical closure)와 매우 비슷하게 동작하도록 구현되었다는 점이었습니다. 하지만 당시에는 `Tracer`에 대한 어휘적 클로저가 `custom_jvp`/`custom_vjp`와 함께 동작하도록 의도되지 않았습니다. `nondiff_argnums`를 그런 방식으로 구현한 것은 실수였습니다!

**[PR #4008](https://github.com/jax-ml/jax/pull/4008)은 `custom_jvp`와 `custom_vjp`의 모든 어휘적 클로저 문제를 해결합니다.** 야호! 즉, 이제 `custom_jvp` 및 `custom_vjp` 함수와 규칙은 마음껏 `Tracer`를 클로저로 캡처할 수 있습니다. 자동 미분이 아닌 모든 변환에서는 그냥 잘 동작합니다. 자동 미분 변환에서는 `custom_jvp`나 `custom_vjp`가 클로저로 캡처한 값에 대해 미분할 수 없는 이유를 알려 주는 명확한 오류 메시지가 나옵니다:

> Detected differentiation of a custom_jvp function with respect to a closed-over
>
> Try passing the closed-over value into the custom_jvp function as an argument,

이렇게 `custom_jvp`와 `custom_vjp`를 엄격하고 견고하게 다듬는 과정에서, `custom_vjp`가 `nondiff_argnums`로 `Tracer`를 받도록 허용하려면 상당한 양의 관리 작업이 필요하다는 점을 알게 되었습니다. 사용자의 `fwd` 함수를 해당 값을 잔차로 반환하도록 재작성해야 하고, 사용자의 `bwd` 함수도 (`nondiff_argnums`에서처럼 특별한 선행 인자로 받는 대신) 일반 잔차로 받도록 재작성해야 합니다. 이 정도는 감당할 만해 보이지만, 임의의 pytree를 어떻게 처리해야 하는지까지 생각해 보면 이야기가 달라집니다! 게다가 그런 복잡성은 필요하지도 않습니다. 사용자 코드에서 배열과 비슷한 미분 불가능한 인자를 일반 인자와 잔차처럼 다루면 이미 모든 것이 동작합니다. ([#4039](https://github.com/jax-ml/jax/pull/4039) 이전에는 자동 미분에 정숫값 입력과 출력이 관여하면 JAX가 불평했을 수도 있지만, [#4039](https://github.com/jax-ml/jax/pull/4039) 이후로는 그냥 잘 동작합니다!)

`custom_vjp`와 달리 `custom_jvp`는 `Tracer`인 `nondiff_argnums` 인자와 함께 동작하도록 만들기가 쉬웠습니다. 따라서 이러한 업데이트는 `custom_vjp`에만 필요합니다.
