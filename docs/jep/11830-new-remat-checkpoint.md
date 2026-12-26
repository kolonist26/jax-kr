# `jax.remat` / `jax.checkpoint` 변경 사항: 알아야 할 내용

이 문서에서는 2022년 8월에 릴리스된 JAX v0.3.17에서 확정된 `jax.checkpoint`(별칭 `jax.remat`)의 변경 사항을 설명합니다.

## 목차


* [무슨 일이 있었나요?](#무슨-일이-있었나요)
* [당분간 변경을 비활성화하고 이전 동작으로 돌아가려면 어떻게 하나요?](#당분간-변경을-비활성화하고-이전-동작으로-돌아가려면-어떻게-하나요)
* [왜 이렇게 바꾸나요?](#왜-이렇게-바꾸나요)
* [업그레이드 후에 어떤 문제가 생길 수 있나요?](#업그레이드-후에-어떤-문제가-생길-수-있나요)



## 무슨 일이 있었나요?

[#11830](https://github.com/jax-ml/jax/pull/11830)부터 {func}`jax.checkpoint`, 즉 {func}`jax.remat`(두 이름은 서로의 별칭입니다)의 새로운 구현을 사용합니다. **대부분의 코드에서는 아무 변화가 없습니다.** 하지만 특수한 경우에는 눈에 띄는 차이가 있을 수 있습니다. [업그레이드 후에 어떤 문제가 생길 수 있나요?](#업그레이드-후에-어떤-문제가-생길-수-있나요)를 참고하세요.


## 당분간 변경을 비활성화하고 이전 동작으로 돌아가려면 어떻게 하나요?

이 변경 때문에 문제가 생기면, **`jax==0.3.16` 버전까지는** 다음 방법 중 하나로 `jax_new_checkpoint` 설정 옵션을 False로 지정해 새로운 구현을 끌 수 있습니다:

1. 셸 환경 변수 `JAX_NEW_CHECKPOINT=0`을 설정합니다.
2. `jax.config.update('jax_new_checkpoint', False)`를 실행합니다.
3. `absl`로 플래그를 파싱한다면 `--jax_new_checkpoint=False` 옵션을 전달합니다.

이전 구현으로 되돌려야 한다면, 새로운 구현이 여러분의 환경에서 동작하도록 만들 수 있게 GitHub 이슈로 **꼭 알려 주세요**.

`jax==0.3.17`부터는 `jax_new_checkpoint` 설정 옵션을 더 이상 사용할 수 없습니다. 문제가 있다면 해결을 도울 수 있도록 [이슈 트래커](https://github.com/jax-ml/jax/issues)에 알려 주세요!


## 왜 이렇게 바꾸나요?

이 글을 쓰는 시점에 JAX에는 `jax.checkpoint`의 구현이 두 가지 병존합니다. 새로운 구현은 몇 달 동안 (예를 들어 Pax와 Flaxformer/T5X에서) 옵트인 방식으로 사용되어 왔습니다. 하지만 기본으로 켜져 있지는 않았습니다.

우리는 새로운 구현이 기본으로 켜지도록 전환한 다음 이전 구현을 삭제하려고 합니다. 새로운 구현을 사용하고 이전 구현을 제거하면 사용자에게 몇 가지 이점이 있습니다.


### 사용자가 정의할 수 있는 재계산 정책

새로운 구현의 가장 큰 장점은 `policy` 인자에 해당하는 새로운 기능입니다. 자동 미분의 순방향 패스에서 어떤 중간값을 (재계산하지 않고) 저장할지 사용자가 정밀하게 제어할 수 있게 하는 것이 핵심입니다. 메모리 사용량과 재계산 사이의 절충을 이렇게 제어하면 상당한 성능 향상을 얻을 수 있으며, 큰 모델과 우리의 LLM MLPerf 제출에서 특히 그랬습니다!

이 기능의 전체 문서는 아직 준비 중이지만, 간단한 예는 다음과 같습니다:


```python
from functools import partial
import jax

def apply_layer(W, x):
  return jnp.sin(jnp.dot(W, x))

@partial(jax.checkpoint, policy=jax.checkpoint_policies.checkpoint_dots)
def predict(params, x):
  for W in params[:-1]:
    x = apply_layer(W, x)
  return jnp.dot(params[-1], x)
```


여기서 `policy=jax.checkpoint_policies.checkpoint_dots`로 `jax.checkpoint`를 적용하면 순방향 패스에서 행렬 곱셈의 결과만 저장할 수 있습니다. `cos` 적용에서 나오는 야코비안 계수 값과 이를 계산하는 데 필요한 `sin` 적용의 값은 순방향 패스에서 저장하지 않고 역방향 패스에서 다시 계산합니다. (이런 정책은 원소별 계산은 사실상 공짜이지만 행렬 연산 장치의 결과는 저장할 가치가 있는 TPU에서 효과적일 수 있습니다.)


### 인자에 데이터 의존성이 있는 연산뿐 아니라 상수도 재계산하는 기능

이전 `jax.checkpoint` 구현은 데코레이터가 붙은 함수의 인자에 데이터 의존성이 없는 계산은 실제로 재계산할 수 없었습니다. 다음과 같은 간단한 예를 생각해 보세요:


```python
@jax.checkpoint
def f(x):
  a = some_function(jnp.arange(10_000_000))  # `a`는 `x`에 의존하지 않습니다
  return a * x
```


이전 `jax.checkpoint` 구현은 `a`의 값을 저장할 수밖에 없었고, 여기에는 많은 메모리가 필요할 수 있었습니다. 새로운 `jax.checkpoint` 구현은 `a`의 값을 저장하는 대신 재계산할 수 있습니다.


### 일부 경우에 크게 줄어든 Python 오버헤드

새로운 `jax.checkpoint`는 일부 경우에 Python 오버헤드가 훨씬 적습니다. [간단한 오버헤드 벤치마크](https://github.com/jax-ml/jax/blob/88636d2b649bfa31fa58a30ea15c925f35637397/benchmarks/api_benchmark.py#L511-L539)는 10배 빨라졌습니다. 이런 오버헤드는 연산을 하나씩 즉시 실행(eager)할 때만 발생하므로, `jax.jit` 등의 안에서 `jax.checkpoint`를 사용하는 일반적인 경우에는 이 속도 향상이 해당되지 않습니다. 그래도 좋은 일이죠!


### 내부 단순화로 가능해지는 새로운 JAX 기능

이 변경은 사용자 정의 배치 처리 규칙(`custom_vjp`에 대응하는 `vmap`용 기능)과 순방향 미분을 지원하는 `custom_vjp` 업그레이드처럼, 앞으로 사용자에게 큰 도움이 될 기능의 길도 열어 줍니다. 또한 JAX 코드베이스 여러 부분의 복잡성을 크게 줄여, 전반적으로 유지보수와 버그 수정에도 도움이 됩니다.


## 업그레이드 후에 어떤 문제가 생길 수 있나요?


### 무해한 수치 변화

새로운 구현은 크기가 클 수 있는 상수의 계산을 포함해 더 많은 계산을 재계산할 수 있으므로, 일부 코드에서 작은 수치 변화가 나타날 수 있습니다. 수치 변화의 크기는 부동소수점 연산의 순서 변경처럼 컴파일러 최적화가 바뀔 때 예상되는 범위 안에 있을 것입니다. 하지만 허용 오차가 지나치게 빡빡한 일부 테스트는 허용 오차를 조금 완화해야 할 수 있습니다.


### `concrete=True` 옵션이 제거되었습니다.

이전 `jax.checkpoint` 구현에는 불리언 `concrete` 옵션이 있어서, (모든 계산을 미루고 추상화된 값에 대해서만 트레이싱하는 대신) 구체적인 Python 값에 대해 트레이싱할 수 있었습니다. 이 옵션은 거의 사용되지 않았고, 사용된 경우에도 훨씬 더 간단한 대안이 있었습니다. 그래서 새로운 `jax.checkpoint`에서는 이 옵션을 제거했습니다.

예를 들어 Google 코드에서 `concrete=True`는 압도적으로 `is_training` 같은 인자를 전달하기 위해 사용되었습니다:


```python
@partial(jax.checkpoint, concrete=True)  # 이전 jax.checkpoint API
def foo(x, is_training):
  if is_training:
    return g(x)
  else:
    return h(x)
```


새로운 `jax.checkpoint` 구현에서는 `static_argnums` 옵션으로 같은 일을 할 수 있습니다:


```python
@partial(jax.checkpoint, static_argnums=(1,))  # 새로운 jax.checkpoint API
def foo(x, is_training):
  if is_training:
    ...
```


정적 인자에 `jax.numpy` 연산을 수행하되 수치 결과를 미루지 않고 Python 트레이싱 중에 계산해야 한다면, `static_argnums`를 `jax.ensure_compile_time_eval()`과 함께 사용할 수 있습니다. 하지만 이런 기능이 필요한 경우는 드물 것입니다!
