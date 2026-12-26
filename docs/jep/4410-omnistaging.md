# 옴니스테이징
*mattjj@*
*2020년 9월 25일*

이 문서는 설계 문서라기보다는 업그레이드 가이드에 가깝습니다.

## 목차

* [요약](#요약)
* ["옴니스테이징"이란 무엇이며 왜 유용한가요?](#옴니스테이징이란-무엇이며-왜-유용한가요)
* [옴니스테이징을 켜면 어떤 문제가 생길 수 있나요?](#옴니스테이징을-켜면-어떤-문제가-생길-수-있나요)
  * [형태 계산에 `jax.numpy` 사용하기](#형태-계산에-jaxnumpy-사용하기)
  * [부수 효과](#부수-효과)
  * [XLA 최적화에 따른 작은 수치 차이](#xla-최적화에-따른-작은-수치-차이)
  * [변경된 JAX 내부 API에 대한 의존](#변경된-jax-내부-api에-대한-의존)
  * [XLA 컴파일 타임 버그 유발](#xla-컴파일-타임-버그-유발)

## 요약

### 무슨 일이 있었나요?

"옴니스테이징(omnistaging)"이라는 JAX 트레이싱 인프라의 변경 사항([jax-ml/jax#3370](https://github.com/jax-ml/jax/pull/3370))이 jax==0.2.0에서 켜졌습니다. 이 변경은 메모리 성능과 트레이스 실행 시간을 개선하고 jax 내부를 단순화하지만, 일부 기존 코드를 깨뜨릴 수 있습니다. 코드가 깨지는 것은 대개 버그가 있는 코드 때문이므로 장기적으로는 버그를 고치는 것이 가장 좋지만, 임시 해결책으로 옴니스테이징을 비활성화할 수도 있습니다. 수정에 도움이 필요하면 기꺼이 돕겠습니다!

### 옴니스테이징 때문에 코드가 깨졌는지 어떻게 알 수 있나요?

옴니스테이징이 원인인지 알아보는 가장 쉬운 방법은 옴니스테이징을 비활성화하고 문제가 사라지는지 확인하는 것입니다. 아래의 [옴니스테이징을 켜면 어떤 문제가 생길 수 있나요?](#옴니스테이징을-켜면-어떤-문제가-생길-수-있나요) 절을 참고하세요.

### 당분간 옴니스테이징을 비활성화하려면 어떻게 하나요?

*참고: 이 내용은 JAX 버전 0.2.0부터 0.2.11까지 적용됩니다. JAX 버전 0.2.12 이상에서는 옴니스테이징을 비활성화할 수 없습니다.*

다음 방법으로 옴니스테이징을 임시로 비활성화할 수 있습니다.
1. 셸 환경 변수 `JAX_OMNISTAGING`을 거짓으로 취급되는 값으로 설정합니다.
2. 코드에서 absl로 플래그를 파싱한다면 불리언 플래그 `jax_omnistaging`을 거짓으로 취급되는 값으로 설정합니다.
3. 메인 파일의 맨 위 근처에 다음 문장을 사용합니다:
```python
jax.config.disable_omnistaging()
```

### 옴니스테이징으로 드러난 버그는 어떻게 고치나요?

옴니스테이징에서 단연 가장 흔한 문제는 `jax.numpy`로 형태 값이나 그 밖의 트레이싱 시점 상수를 계산하는 것입니다. 간단한 예는 아래 코드 블록을 보세요. 자세한 내용과 다른 문제는 [옴니스테이징을 켜면 어떤 문제가 생길 수 있나요?](#옴니스테이징을-켜면-어떤-문제가-생길-수-있나요) 절을 참고하세요.

다음과 같이 하는 대신:

```python
@jit
def f(x):
  input_size = jnp.prod(x.shape)
  if input_size > 100:
    ...
```

이렇게 하세요:

```python
import numpy as np

@jit
def f(x):
  input_size = np.prod(x.shape)
  if input_size > 100:
    ...
```

`jax.numpy`를 `numpy` 대신 그대로 끼워 쓸 수 있는 대체품으로 생각하기보다는, 이제는 (GPU 같은) 가속기에서 계산을 수행하고 싶을 때만 `jax.numpy` 연산을 사용한다고 생각하는 편이 좋습니다.


## "옴니스테이징"이란 무엇이며 왜 유용한가요?

옴니스테이징은 연산을 하나씩 실행하는(op-by-op) Python에서 XLA로 더 많은 계산을 스테이징하고, `jit`, `pmap`, 제어 흐름 프리미티브에서 "트레이싱 시점 상수 폴딩"을 피하기 위한 JAX 코어 업그레이드의 이름입니다. 그 결과 옴니스테이징은 트레이싱 중의 단편화를 줄이고 XLA에 전달되는 큰 컴파일 타임 상수를 줄여 JAX의 메모리 성능을 (때로는 극적으로) 개선합니다. 또한 트레이싱 시점에 연산을 하나씩 실행하는 일을 없애 트레이싱 성능도 개선할 수 있습니다. 나아가 JAX 코어 내부를 단순화해 오랫동안 남아 있던 많은 버그를 고치고, 앞으로 나올 중요한 기능의 토대를 마련합니다.

"옴니스테이징"이라는 이름은 스테이징할 수 있는 모든 것을 스테이징한다는 뜻입니다.

### 간단한 예

`jit`과 `pmap` 같은 JAX 변환은 계산을 XLA로 스테이징합니다. 즉, 여러 프리미티브 연산으로 이루어진 함수에 이런 변환을 적용하면 연산이 Python에서 하나씩 실행되는 대신, 처음부터 끝까지 최적화된 하나의 XLA 계산에 모두 포함됩니다.

그런데 정확히 어떤 연산이 스테이징될까요? 옴니스테이징 이전까지 JAX는 데이터 의존성만을 기준으로 계산을 스테이징했습니다. 다음은 예제 함수와, 옴니스테이징 변경 *이전에* 이 함수에서 스테이징되던 XLA HLO 프로그램입니다:

```python
from jax import jit
import jax.numpy as jnp

@jit
def f(x):
  y = jnp.add(1, 1)
  return x * y

f(3)
```

```
ENTRY jit_f.6 {
  constant.2 = pred[] constant(false)
  parameter.1 = s32[] parameter(0)
  constant.3 = s32[] constant(2)
  multiply.4 = s32[] multiply(parameter.1, constant.3)
  ROOT tuple.5 = (s32[]) tuple(multiply.4)
}
```

`add` 연산이 스테이징되지 않았다는 점에 주목하세요. 곱셈만 보입니다.

다음은 옴니스테이징 변경 *이후에* 이 함수에서 생성된 HLO입니다:

```
ENTRY jit_f.8 {
  constant.2 = pred[] constant(false)
  parameter.1 = s32[] parameter(0)
  constant.3 = s32[] constant(1)
  constant.4 = s32[] constant(1)
  add.5 = s32[] add(constant.3, constant.4)
  multiply.6 = s32[] multiply(parameter.1, add.5)
  ROOT tuple.7 = (s32[]) tuple(multiply.6)
}
```

### 조금 덜 간단한 예

다음은 불리언 마스크를 만들 때 실제로 마주칠 수 있는, 조금 덜 간단한 예입니다:

```python
import jax.numpy as jnp
from jax import lax

@jit
def select_tril(x):
  mask = jnp.arange(x.shape[0])[:, None] > jnp.arange(x.shape[1])
  return lax.select(mask, x, jnp.zeros_like(x))  # lax.select는 jnp.where와 비슷합니다

x = np.arange(12).reshape((3, 4))
select_tril(x)
```

옴니스테이징 *이전*:

```
ENTRY jit_select_tril.8 {
  constant.3 = pred[] constant(false)
  constant.1 = pred[3,4]{1,0} constant({...})
  parameter.2 = s32[3,4]{1,0} parameter(0)
  constant.4 = s32[] constant(0)
  broadcast.5 = s32[3,4]{1,0} broadcast(constant.4), dimensions={}
  select.6 = s32[3,4]{1,0} select(constant.1, parameter.2, broadcast.5)
  ROOT tuple.7 = (s32[3,4]{1,0}) tuple(select.6)
}
```

`select` 연산은 스테이징되었지만 상수 `mask`를 만드는 연산은 스테이징되지 않았습니다. `mask`를 만드는 연산은 스테이징되는 대신 Python 트레이싱 시점에 하나씩 실행되고, XLA는 `mask`의 값을 나타내는 컴파일 타임 상수 `constant.1`만 보게 됩니다. 이는 아쉬운 일입니다. `mask`를 만드는 연산을 스테이징했다면 XLA가 이를 `select`에 융합해 결과를 아예 구체화하지 않을 수 있었기 때문입니다. 결국 상당히 클 수도 있는 상수로 메모리를 낭비하고, 융합되지 않은 여러 XLA 계산을 하나씩 디스패치하느라 시간을 낭비하며, 메모리 단편화까지 일으킬 수 있습니다.

(`jnp.zeros_like(x)`의 영 배열을 만드는 것에 해당하는 `broadcast`가 스테이징된 것은, [jax-ml/jax#1668](https://github.com/jax-ml/jax/pull/1668) 이후로 JAX가 아주 단순한 표현식을 지연 처리하기 때문입니다. 옴니스테이징 이후에는 이 지연 하위 언어를 제거해 JAX 내부를 단순화할 수 있습니다.)

`mask`를 만드는 연산이 스테이징되지 않은 이유는 옴니스테이징 이전의 `jit`이 데이터 의존성에 따라 동작하기 때문입니다. 즉, `jit`은 함수의 연산 가운데 인자에 데이터 의존성이 있는 것만 스테이징합니다. 제어 흐름 프리미티브와 `pmap`도 비슷하게 동작합니다. `select_tril`의 경우 상수 `mask`를 만드는 연산은 인자 x에 데이터 의존성이 없으므로 스테이징되지 않습니다. `lax.select` 호출에만 데이터 의존성이 있습니다.

옴니스테이징을 사용하면 `jit`으로 변환된 함수의 동적 컨텍스트에 있는 모든 `jax.numpy` 호출이 XLA로 스테이징됩니다. 즉, 옴니스테이징 이후 XLA가 보는 `select_tril`의 계산은 다음과 같습니다.

```
ENTRY jit_select_tril.16 {
  constant.4 = pred[] constant(false)
  iota.1 = s32[3]{0} iota(), iota_dimension=0
  broadcast.5 = s32[3,1]{1,0} broadcast(iota.1), dimensions={0}
  reshape.7 = s32[3]{0} reshape(broadcast.5)
  broadcast.8 = s32[3,4]{1,0} broadcast(reshape.7), dimensions={0}
  iota.2 = s32[4]{0} iota(), iota_dimension=0
  broadcast.6 = s32[1,4]{1,0} broadcast(iota.2), dimensions={1}
  reshape.9 = s32[4]{0} reshape(broadcast.6)
  broadcast.10 = s32[3,4]{1,0} broadcast(reshape.9), dimensions={1}
  compare.11 = pred[3,4]{1,0} compare(broadcast.8, broadcast.10), direction=GT
  parameter.3 = s32[3,4]{1,0} parameter(0)
  constant.12 = s32[] constant(0)
  broadcast.13 = s32[3,4]{1,0} broadcast(constant.12), dimensions={}
  select.14 = s32[3,4]{1,0} select(compare.11, parameter.3, broadcast.13)
  ROOT tuple.15 = (s32[3,4]{1,0}) tuple(select.14)
}
```

## 옴니스테이징을 켜면 어떤 문제가 생길 수 있나요?

`jit`이나 `pmap`의 동적 컨텍스트에서 모든 `jax.numpy` 연산이 Python에서 XLA로 스테이징되므로, 이전에는 동작하던 일부 코드에서 확실한 오류가 발생하기 시작할 수 있습니다. 아래에서 설명하듯 이런 동작에는 옴니스테이징 이전에도 이미 버그가 있었지만, 옴니스테이징은 이를 명백한 오류로 만듭니다.

### 형태 계산에 `jax.numpy` 사용하기

#### 예
```
from jax import jit
import jax.numpy as jnp

@jit
def ex1(x):
  size = jnp.prod(jnp.array(x.shape))
  return x.reshape((size,))

ex1(jnp.ones((3, 4)))
```

#### 오류 메시지

```
[... full traceback ...]
  File "/home/mattjj/packages/jax/jax/core.py", line 862, in raise_concretization_error
    raise ConcretizationTypeError(msg)
jax.core.ConcretizationTypeError: Abstract tracer value encountered where concrete value is expected.

The error arose in jax.numpy.reshape.

While tracing the function ex1 at ex1.py:4, this value became a tracer due to JAX operations on these lines:

  operation c:int32[] = reduce_prod[ axes=(0,) ] b:int32[2]
    from line ex1.py:6 (ex1)

You can use transformation parameters such as `static_argnums` for `jit` to avoid tracing particular arguments of transformed functions.

See https://docs.jax.dev/en/latest/faq.html#abstract-tracer-value-encountered-where-concrete-value-is-expected-error for more information.

Encountered tracer value: Traced<ShapedArray(int32[])>with<DynamicJaxprTrace(level=0/1)>
```

#### 설명

옴니스테이징에서는 위의 `jnp.prod`처럼 형태 계산에 `jax.numpy`를 사용할 수 없습니다. jit 함수의 동적 컨텍스트에서 이런 연산은 실행 시점에 계산될 값으로 Python 밖으로 스테이징되지만, 형태 계산에는 컴파일 타임(따라서 트레이싱 시점) 상수가 필요하기 때문입니다.

옴니스테이징 이전에는 이 코드가 오류를 일으키지 않았지만, 이는 흔한 성능 버그였습니다. `jnp.prod` 계산이 트레이싱 시점에 장치에서 실행되어 추가적인 컴파일, 전송, 동기화, 할당이 발생하고 메모리 단편화까지 일어날 수 있었습니다.


#### 해결책

해결책은 이런 형태 계산에 원래의 `numpy`를 사용하는 것입니다. 그러면 오류를 피할 수 있을 뿐 아니라 계산을 (더 낮은 오버헤드로) 호스트에 유지할 수 있습니다.

이 문제는 코드에서 아주 흔했기 때문에 오류 메시지를 특히 잘 만들려고 노력했습니다. 추상 트레이서 값이 문제를 일으킨 위치를 보여 주는 스택 트레이스(전체 스택 트레이스에서 omni.py:10의 `jnp.reshape` 줄)에 더해, 애초에 이 값이 트레이서가 된 이유도 설명합니다. 값을 추상 트레이서로 만든 상위 프리미티브 연산(omni.py:9의 `jnp.prod`에서 나온 `reduce_prod`)과, 트레이서가 속한 `jit` 데코레이터가 붙은 함수(omni.py:6의 `ex1`)를 짚어 줍니다.


### 부수 효과

#### 예

```python
from jax import jit
from jax import random

key = random.PRNGKey(0)

def init():
  global key
  key, subkey = random.split(key)
  return random.normal(subkey, ())

print(init())  # -1.2515389
print(init())  # -0.58665067

init = jit(init)
print(init())  # 0.48648298
print(init())  # 0.48648298  !!
```

마지막 호출은 난수가 반복되지만, Python을 다시 실행하지 않으므로 명백한 오류는 발생하지 않습니다. 하지만 `key`를 살펴보면, *옴니스테이징이 켜져 있을 때는* 탈출한 트레이서가 보입니다:
```python
print(key) # Traced<ShapedArray(uint32[2])>with<DynamicJaxprTrace(level=0/1)>
```
옴니스테이징 이전에는 `random.split` 호출이 스테이징되지 않으므로 탈출한 트레이서가 생기지 않았습니다. 그렇더라도 이 코드에는 여전히 버그가 있습니다. (같은 PRNG 키를 반복해서 사용하므로) JIT 컴파일된 함수가 원래 함수의 의미론을 재현하지 못하며, 근본적인 원인은 부수 효과입니다.

옴니스테이징이 켜진 상태에서 `key`를 다시 건드리면 탈출한 트레이서 오류가 발생합니다:

```python
random.normal(key, ())
```

#### 오류 메시지

```
[... full stack trace …]
  File "/home/mattjj/packages/jax/jax/interpreters/partial_eval.py", line 836, in _assert_live
    raise core.escaped_tracer_error(msg)
jax.core.UnexpectedTracerError: Encountered an unexpected tracer. Perhaps this tracer escaped through global state from a previously traced function.
The functions being transformed should not save traced values to global state. Detail: tracer created on line example.py:8 (init).
```

#### 설명

우리가 발견한 옴니스테이징 문제 중 두 번째로 큰 부류는 부수 효과가 있는 코드와 관련이 있었습니다. 이런 코드는 부수 효과가 있는 함수를 변환했다는 점에서 이미 JAX의 보증 범위를 벗어났지만, 옴니스테이징 이전의 "트레이싱 시점 상수 폴딩" 동작 덕분에 일부 함수는 부수 효과가 있어도 올바르게 동작할 수 있었습니다. 옴니스테이징은 이런 오류를 더 많이 잡아냅니다.

#### 해결책

해결책은 부수 효과에 의존하는 JAX 변환 함수를 찾아내고, 부수 효과가 없도록 다시 작성하는 것입니다.


### XLA 최적화에 따른 작은 수치 차이

옴니스테이징에서는 일부 계산이 트레이싱 시점에 실행되는 대신 더 많은 계산이 XLA로 스테이징되므로, 부동소수점 연산의 순서가 바뀔 수 있습니다. 그 결과 옴니스테이징을 켰을 때 수치적 동작이 달라져, 허용 오차가 지나치게 빡빡한 테스트가 실패하는 사례가 있었습니다.


### 변경된 JAX 내부 API에 대한 의존

옴니스테이징에는 내부 함수의 제거나 변경을 비롯해 JAX 코어 코드에 대한 큰 폭의 수정이 포함되었습니다. 이런 JAX 내부 API에 의존하는 코드는 옴니스테이징을 켜면 (pytype의) 빌드 오류나 런타임 오류로 깨질 수 있습니다.

### XLA 컴파일 타임 버그 유발

옴니스테이징은 더 많은 코드를 XLA로 스테이징하므로, 일부 백엔드에서 기존에 있던 XLA 컴파일 타임 버그를 유발하는 사례가 있었습니다. 이런 경우에는 XLA 팀과 함께 수정할 수 있도록 버그를 신고해 주시는 것이 가장 좋습니다.
