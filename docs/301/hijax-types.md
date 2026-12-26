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

(jax-301-hijax-types)=
# hijax로 새로운 JAX 타입 정의하기

<!--* freshness: { reviewed: '2026-07-10' } *-->

JAX의 내장 데이터 타입은 배열입니다. 변환을 적용하는 함수는 배열을 받아 배열을 내보내고, 트레이싱 과정에서 다루는 모든 중간값은 `f32[3,4]` 같은 배열 타입을 가집니다. 여러 데이터를 묶어서 다루고 싶을 때는 보통 pytree({ref}`jax-101-pytrees`)를 사용합니다. 배열을 컨테이너로 묶으면, JAX가 모든 경계에서 이 묶음을 배열 리프로 투명하게 평탄화합니다.

하지만 투명하지 않은 편이 나을 때도 있습니다. 어떤 데이터는 고유한 정체성을 지닌 새로운 *타입*으로 모델링하는 것이 가장 좋습니다:

* jaxpr에 배열 리프의 리스트가 아니라 단일 타입의 단일 값으로 나타나야 하는 경우.
* 내부 불변 조건이 있어서, 사용자가 구성 요소를 자유롭게 생성하거나 패턴 매칭하는 대신 정해진 연산을 통해서만 값을 만들고 소비해야 하는 경우.
* *탄젠트 타입*이 프라이멀 구조와 다를 수 있어서, 이 타입에 대한 도함수가 단순히 "같은 pytree의 탄젠트 버전"이 아닌 경우.
* `vmap`에서 고유한 배치 처리 개념을 가질 수 있는 경우.
* 샤딩 정보를 타입에 담아 JAX의 명시적 샤딩 모드에 참여할 수 있는 경우.

hijax 타입("hi 타입"이라고도 합니다)은 이런 기능을 제공합니다. `HiType`을 상속해 타입을 정의하고, 이 타입의 값을 담는 Python 클래스를 등록하고, 입력과 출력 타입에 새 타입을 사용하는 hijax 프리미티브를 작성하면 됩니다. 이 문서에서는 양자화된 배열 타입을 예제로 삼아 전 과정을 차례로 설명합니다.

hijax 프리미티브에 어느 정도 익숙하다고 가정합니다. 소개는 {ref}`jax-301-custom-derivatives` 문서를 참고하세요. hijax의 다른 기능과 마찬가지로 이 기능도 실험적입니다. `jax.experimental.hijax`에서 임포트해야 하고, API도 앞으로 바뀔 수 있습니다.

## 요약(TL;DR)

* `HiType`을 상속하고 `lo_ty`, `lower_val`, `raise_val`을 구현해, 타입과 그 값을 일반("lojax") 배열로 로우어링하는 방법을 지정합니다. 그런 다음 `register_hitype`을 호출해 값 클래스를 타입에 연결합니다.
* `in_avals`/`out_aval`에 새 타입을 사용하는 `HiPrim` 서브클래스를 작성합니다. 이 타입의 값은 오직 이 프리미티브들을 통해서만 만들고 소비합니다.
* 자동 미분을 지원하려면 타입에는 `to_tangent_aval`을, 프리미티브에는 VJP/JVP 규칙을 구현합니다.
* `vmap`을 지원하려면 타입에 `dec_rank`와 `inc_rank`를 구현하고, `MappingSpec`의 서브클래스를 직접 설계하고, 프리미티브에 `batch` 규칙을 구현합니다. 매핑 대상인 hi 타입 인자에는 스펙을 값으로 하는 `in_axes`/`out_axes` 항목을 지정하며, 매핑되는 배열 인자가 없으면 `axis_size`도 명시적으로 지정합니다.
* 타입에 포함된 샤딩(명시적 모드)을 지원하려면 타입에 샤딩 데이터를 기록하고(예: `NamedSharding` 필드), `lo_ty`에서 이를 사용하고, 프리미티브의 타입 규칙에서 전파합니다.

## 예제: 양자화된 배열

`int8`로 양자화된 배열을 다룬다고 해 봅시다. 양자화된 배열은 사실 한 쌍의 배열입니다. 하나는 `int8` 값이고, 다른 하나는 각 행이 공유하는 부동소수점 스케일입니다(즉, 흔히 쓰는 행별/채널별 양자화 방식처럼 마지막 축을 따라 행마다 스케일을 하나씩 두고 양자화합니다):

```{code-cell}
import os
os.environ["XLA_FLAGS"] = '--xla_force_host_platform_device_count=8'
# (CPU 장치 8개, 끝부분의 샤딩 절에서 사용)

from dataclasses import dataclass

import jax
import jax.numpy as jnp

@dataclass(frozen=True)
class QArray:
  qvalue: jax.Array   # int8[*leading, n]
  scale: jax.Array    # f32[*leading]
```

`QArray`를 pytree로 등록하고 끝낼 수도 있습니다. 하지만 그러면 무엇을 포기하게 되는지 생각해 보세요:

* **불변 조건.** 두 구성 요소는 서로 얽혀 있습니다. `scale`의 형태는 `qvalue`의 형태에서 마지막 축을 뺀 것이어야 하고, `qvalue`는 `scale`과 함께 있을 때만 의미가 있습니다. pytree로 두면 코드에서 값과 스케일의 짝을 잘못 맞추어도 막을 방법이 없습니다. 변환을 적용할 때 JAX도 서로 독립된 리프만 보게 됩니다.
* **jaxpr의 타입.** pytree로 두면 양자화된 배열이 트레이싱된 코드에 서로 무관한 두 배열 값으로 나타납니다. 그보다는 한 타입의 값 하나로 나타나서 jaxpr이 의미를 그대로 드러내는 편이 좋습니다.
* **탄젠트.** 양자화된 배열의 값은 이산적인 격자 위에 있으므로, 무한소만큼 섭동하는 것은 의미가 없습니다. 그런데 pytree의 탄젠트 타입은 리프들의 탄젠트 타입으로 이루어진 pytree로 정해져 있고, `qvalue` 같은 정수 배열의 탄젠트 타입은 자명한 내용만 담을 수 있는 `float0` 배열입니다. 따라서 pytree로 두면 양자화된 배열에는 쓸모 있는 섭동이 전혀 없게 됩니다. 우리가 원하는 것은 양자화된 배열 전체에 대한 탄젠트 타입을 직접 고르는 것입니다. 예를 들어 양자화된 값이 근사하는 *연속적인* `f32` 배열을 탄젠트 타입으로 고를 수 있습니다.

그래서 `QArray`를 pytree 대신 hijax 타입으로 만들겠습니다.

## 타입

hijax 타입은 `HiType`의 서브클래스입니다. 반드시 구현해야 하는 핵심은 많지 않습니다:

* `lo_ty`는 이 타입을 구성하는 lojax(배열) 타입을 알려 줍니다.
* `lower_val`과 `raise_val`은 값을 그 배열들의 리스트로 변환하거나 반대로 되돌립니다.
* 타입은 해시할 수 있고 동등 비교가 가능해야 합니다(frozen 데이터클래스를 쓰면 둘 다 해결됩니다).

pytree의 flatten/unflatten 인터페이스와 비슷하지만, 이 인터페이스는 *타입* 수준에서 동작합니다. 실제 값이 없어도 타입만 주어지면 JAX가 로우어링된 타입을 계산할 수 있습니다.

타입에는 값이 여러 장치에 어떻게 분할되는지 기록하는 `sharding` 필드도 둡니다. 이 필드는 문서 끝부분의 샤딩 절에 이를 때까지 무시해도 됩니다. 구성 요소 `qvalue`의 분할을 기술하는 데는 JAX의 `NamedSharding`을 그대로 사용하고, `scale`의 분할은 여기서 마지막 축을 빼서 유도합니다. 이 필드는 JAX에 특별한 의미가 없으며 JAX가 해석하는 일도 없습니다. 이 필드를 사용하는 것은 우리가 작성한 메서드뿐이고, 그중에서도 주로 `lo_ty`가 구성 요소 타입에 샤딩을 새겨 넣는 데 사용합니다. 같은 방식으로 사용하기만 한다면, 직접 설계한 객체로 타입의 샤딩 정보를 관리해도 됩니다.

```{code-cell}
from jax.experimental.hijax import HiType, ShapedArray, register_hitype
from jax.sharding import NamedSharding

@dataclass(frozen=True)
class QArrayTy(HiType):
  shape: tuple[int, ...]
  sharding: NamedSharding  # qvalue의 샤딩이며, scale의 샤딩은 여기서 유도됨

  # 로우어링: 이 타입을 구성하는 배열 타입과 값의 변환 방법
  def lo_ty(self):
    scale_sharding = self.sharding.update(spec=jax.P(*self.sharding.spec[:-1]))
    return [ShapedArray(self.shape, jnp.dtype('int8'),
                        sharding=self.sharding),
            ShapedArray(self.shape[:-1], jnp.dtype('float32'),
                        sharding=scale_sharding)]
  def lower_val(self, q):
    return [q.qvalue, q.scale]
  def raise_val(self, qvalue, scale):
    return QArray(qvalue, scale)

  # 자동 미분: 양자화된 배열의 탄젠트는 일반 float 배열(아래 참고)
  def to_tangent_aval(self):
    return ShapedArray(self.shape, jnp.dtype('float32'),
                       sharding=self.sharding)

  # 출력 형식(jaxpr 등에서 사용)
  def str_short(self, short_dtypes=False, mesh_axis_types=False):
    dims = [str(d) if p is None else f'{d}@{p}'
            for d, p in zip(self.shape, self.sharding.spec)]
    return f'q8[{",".join(dims)}]'
  __repr__ = str_short

register_hitype(QArray, lambda q: QArrayTy(q.qvalue.shape,
                                           jax.typeof(q.qvalue).sharding))
```

`register_hitype` 호출은 값 클래스를 타입에 연결합니다. 두 번째 인자는 주어진 값의 타입을 계산하는 함수로, `jax.typeof`가 배열을 `ShapedArray` 타입에 매핑하는 것과 비슷합니다. (여기서는 형태와 샤딩을 모두 구성 요소 `qvalue`에서 읽습니다. 모든 배열은 샤딩을 가지며, 메시를 사용하지 않을 때는 자명한 샤딩입니다.) 등록하고 나면 `QArray`에 `jax.typeof`를 사용할 수 있고, JAX 변환은 값이 필요한 곳 어디서든 이를 받아들입니다.

## 프리미티브

pytree를 쓰면 사용자가 값을 자유롭게 만들고 분해합니다. hijax 타입을 쓰면, 선언된 타입에 새 타입을 사용하는 hijax 프리미티브만이 값을 만들고 소비합니다. 불변 조건을 강제하는 곳이 바로 여기입니다. 모든 프리미티브가 불변 조건을 지키면 그 조건은 항상 성립합니다.

우리가 만들 두 프리미티브는 `quantize`와 `dequantize`이며, {ref}`jax-301-custom-derivatives` 문서의 `HiPrim` API로 작성합니다. 각 프리미티브는 입력과 출력 타입을 선언하고, `expand`에 구현을 제공하고, (뒤에서 다룰 자동 미분에 대비해) 스트레이트 스루 추정기(straight-through estimator) VJP 규칙을 가집니다:

```{code-cell}
from jax.experimental.hijax import HiPrim

class Quantize(HiPrim):
  def __init__(self, x_aval):
    if x_aval.dtype != jnp.dtype('float32'): raise TypeError(x_aval.dtype)
    self.in_avals = (x_aval,)
    self.out_aval = QArrayTy(x_aval.shape, x_aval.sharding)
    self.params = {}
    super().__init__()

  def expand(self, x):
    scale = jnp.max(jnp.abs(x), axis=-1) / 127.
    qvalue = jnp.round(x / scale[..., None]).astype(jnp.int8)
    return QArray(qvalue, scale)

  # 스트레이트 스루 추정기: 항등 함수인 것처럼 미분
  def vjp_fwd(self, nzs_in, x):
    return self(x), None

  def vjp_bwd_retval(self, _res, g):
    return (g,)

class Dequantize(HiPrim):
  def __init__(self, q_aval):
    self.in_avals = (q_aval,)
    self.out_aval = ShapedArray(q_aval.shape, jnp.dtype('float32'),
                                sharding=q_aval.sharding)
    self.params = {}
    super().__init__()

  def expand(self, qx):
    return qx.qvalue.astype('float32') * qx.scale[..., None]

  def vjp_fwd(self, nzs_in, qx):
    return self(qx), None

  def vjp_bwd_retval(self, _res, g):
    return (g,)

def quantize(x):
  return Quantize(jax.typeof(x))(x)

def dequantize(qx):
  return Dequantize(jax.typeof(qx))(qx)
```

`Quantize`의 `out_aval`과 `Dequantize`의 `in_avals`가 `QArrayTy`라는 점에 주목하세요. 새 타입은 배열 타입과 똑같이 프리미티브의 타입 시그니처에 나타납니다. 또한 `expand`는 값 클래스 `QArray`를 자유롭게 생성하고 들여다본다는 점도 눈여겨보세요. 프리미티브의 구현은 추상화 경계 안쪽에 있습니다.

즉시 실행에서는 모든 것이 잘 동작합니다:

```{code-cell}
x = jnp.array([[1., 2., 3.],
               [4., -5., 6.]])

qx = quantize(x)
print(qx)
print(jax.typeof(qx))
print(dequantize(qx))
```

### 바깥에서는 프리미티브, 안에서는 컨테이너

위의 `expand` 메서드들은 `QArray` 값을 생성하고 속성을 직접 읽습니다. 이렇게 컨테이너를 직접 조작하는 일은 `expand` 안에서*만*(그리고 `lower_val`이나 `raise_val` 같은 타입 자체의 메서드 안에서만) 해야 합니다. 그 밖의 모든 곳에서는, 특히 `jit`, 미분, `vmap`을 적용할 수 있는 함수 안에서는, 프리미티브를 적용하는 방법으로만 hi 값을 만들고 소비해야 합니다.

그 이유는 트레이싱되는 코드가 실제로 보는 것에 있습니다. 트레이싱 중에 양자화된 배열은 `QArray` 인스턴스가 아니라 `q8[...]` 타입의 `Tracer`입니다. 따라서 트레이싱되는 코드에서 속성을 읽으면 실패합니다:

```{code-cell}
try:
  jax.jit(lambda qx: qx.qvalue)(qx)
except AttributeError as e:
  print('AttributeError:', e)
```

더 나쁜 것은, 트레이싱되는 배열로 생성자를 호출해도 바로 실패하지 않는다는 점입니다. JAX가 하나의 불투명한 구체적인 값으로 취급하는 컨테이너 안에 `Tracer`가 몰래 들어가고, 이 실수는 나중에 원인에서 멀리 떨어진 곳에서 알아보기 어려운 오류로 드러납니다(여기서는 상수 핸들러가 없다는 오류이고, `grad`에서는 트레이서 누출 오류입니다):

```{code-cell}
def bad_quantize(x):
  scale = jnp.max(jnp.abs(x), axis=-1) / 127.
  return QArray(jnp.round(x / scale[..., None]).astype('int8'), scale)

try:
  jax.jit(bad_quantize)(x)
except TypeError as e:
  print('TypeError:', e)
```

`expand` 안에서는 사정이 다릅니다. `expand`가 실행될 때는 JAX가 이미 타입의 lojax 구성 요소로 프리미티브를 구현하기로 확정한 뒤이므로, 인자로 받는 `QArray`는 (lojax 값을 담은, 어쩌면 트레이싱되는 값을 담은) 진짜 `QArray` 인스턴스입니다. 여기서는 값을 평범한 컨테이너로 다루는 것이 정확히 옳은 방법입니다.

(이 문서의 다른 부분에서 최상위 코드가 `qx.qvalue` 같은 속성을 들여다보는 것도 괜찮습니다. 이런 코드는 즉시 실행되므로 `qx`가 구체적인 배열을 담은 진짜 `QArray`입니다. 하지만 트레이싱될 수 있는 함수 안에서는 프리미티브만 사용하세요.)

### 더 현실적인 연산: 밀집 × 양자화 행렬 곱셈

변환 연산만으로는 API가 빈약합니다. 양자화된 배열 타입의 의의는 이 타입을 직접 소비하는 연산에 있습니다. 대표적인 예가 추론에서 쓰는 행렬 곱셈으로, 활성값 `x`는 일반 밀집 `f32` 배열이고 가중치는 양자화되어 있습니다:

```{code-cell}
class MatmulQ(HiPrim):
  def __init__(self, x_aval, q_aval):
    if not (isinstance(q_aval, QArrayTy) and len(x_aval.shape) == 2 and
            len(q_aval.shape) == 2 and x_aval.shape[1] == q_aval.shape[0]):
      raise TypeError(f'bad matmul_q operand types: {x_aval} @ {q_aval}')
    self.in_avals = (x_aval, q_aval)
    x_spec, q_spec = x_aval.sharding.spec, q_aval.sharding.spec
    if x_spec[1] is not None or q_spec[0] is not None:
      raise TypeError('matmul_q requires unsharded contraction axes, got '
                      f'{x_aval} @ {q_aval}')
    out_sharding = x_aval.sharding.update(spec=jax.P(x_spec[0], q_spec[1]))
    self.out_aval = ShapedArray((x_aval.shape[0], q_aval.shape[1]),
                                jnp.dtype('float32'), sharding=out_sharding)
    self.params = {}
    super().__init__()

  def expand(self, x, qw):
    # 행별 스케일을 밀집 피연산자에 합친 다음, int8 페이로드에
    # 직접 행렬 곱셈을 한 번 적용합니다.
    return (x * qw.scale) @ qw.qvalue.astype(jnp.float32)

  def vjp_fwd(self, nzs_in, x, qw):
    return self(x, qw), (x, qw)

  def vjp_bwd_retval(self, res, g):
    x, qw = res
    w = dequantize(qw)   # 규칙은 트레이싱되는 코드이므로 여기서는 프리미티브를 사용
    # 코탄젠트는 프라이멀이 있는 곳에 있으므로, 프라이멀 피연산자의 샤딩으로
    # (샤딩되었을 수 있는) 축약의 모호함을 없앱니다.
    return (jnp.matmul(g, w.T, out_sharding=jax.typeof(x).sharding),
            jnp.matmul(x.T, g, out_sharding=jax.typeof(w).sharding))

def matmul_q(x, qw):
  return MatmulQ(jax.typeof(x), jax.typeof(qw))(x, qw)
```

몇 가지 눈여겨볼 점이 있습니다. 이 타입 시그니처는 배열 타입과 hi 타입을 자유롭게 섞어 씁니다. `in_avals`는 `(ShapedArray, QArrayTy)` 쌍이며, 생성 시점에 검사하므로 형태가 맞지 않으면 두 피연산자의 타입이 보기 좋게 출력된 오류와 함께 즉시 실패합니다. 그리고 `expand`는 표현 방식을 활용합니다. 스케일이 축약 축(contraction axis)을 따라 행별로 적용되므로 이를 밀집 피연산자에 합칠 수 있고, 그 결과 무거운 행렬 곱셈이 역양자화한 사본이 아니라 `int8` 페이로드에 대해 직접 실행됩니다. 이 연산을 단일 프리미티브로 직접 정의하기 때문에, 이런 재작성을 한곳에서 한 번만 표현하면 됩니다.

앞 절에서 설명한 원칙도 확인할 수 있습니다. `expand`는 `qw.scale`과 `qw.qvalue`를 컨테이너 속성으로 읽지만, 평범하게 트레이싱되는 코드인 VJP 규칙은 그 대신 `dequantize` 프리미티브를 거칩니다.

(타입 규칙은 출력 *샤딩*도 계산합니다. 출력의 행은 `x`의 행처럼, 출력의 열은 `qw`의 열처럼 분할되며, 축약되는 축은 샤딩되지 않아야 합니다. 역방향 규칙은 행렬 곱셈에 `out_sharding` 힌트를 전달합니다. 두 가지 모두 아래의 명시적 샤딩 절에서 설명합니다. 명시적 모드가 아닐 때는 이 샤딩이 모두 자명하므로 추가된 코드는 아무 영향도 주지 않습니다.)

```{code-cell}
w = jnp.arange(12., dtype='float32').reshape(3, 4) / 12.
qw = quantize(w)

print(matmul_q(x, qw))
print(x @ dequantize(qw))  # 비교 기준
```

## jaxpr 속의 hi 타입

트레이싱하면 양자화된 배열은 `q8[2,3]` 타입의 단일 값으로 나타나며, 한 방정식이 이 값을 만들고 다른 방정식이 소비합니다:

```{code-cell}
jax.jit(lambda x: dequantize(quantize(x))).trace(x).jaxpr
```

pytree 방식과 비교해 보세요. pytree 방식이라면 jaxpr에 전체 계산이 인라인되고, 양자화된 배열은 서로 무관한 두 중간값 `i8[2,3]`과 `f32[2]`로만 나타나며, 둘이 짝을 이룬다는 표시도 없을 것입니다. hi 타입은 로우어링 시점에야 사라집니다. 이때 `expand`가 트레이싱되고, `q8[...]` 타입의 각 값이 `lo_ty`가 알려 주는 배열 구성 요소로 전개됩니다.

여러 종류의 피연산자를 섞어 쓰는 연산도 `f32[2,3] @ q8[3,4] -> f32[2,4]` 시그니처를 가진 방정식 하나로 똑같이 알아보기 쉽게 나타납니다:

```{code-cell}
jax.jit(matmul_q).trace(x, qw).jaxpr
```

`jit`도 잘 동작하며, 양자화된 배열을 인자, 결과, 중간값으로 모두 쓸 수 있습니다:

```{code-cell}
print(jax.jit(lambda x: dequantize(quantize(x)))(x))   # 중간값이 QArray

qx2 = jax.jit(quantize)(x)                             # 결과가 QArray
print(jax.typeof(qx2))

print(jax.jit(dequantize)(qx2))                        # 인자가 QArray
```

## 자동 미분과 탄젠트 타입

pytree로는 얻을 수 없었던 가장 중요한 기능이 탄젠트 타입입니다. 앞에서 타입에 다음 메서드를 구현했습니다.

```python
  def to_tangent_aval(self):
    return ShapedArray(self.shape, jnp.dtype('float32'),
                       sharding=self.sharding)
```

이 코드는 양자화된 배열의 탄젠트 타입이 일반 `f32` 배열이라는 뜻입니다. pytree로는 이를 표현할 수 없습니다. pytree의 탄젠트 타입은 항상 리프들의 탄젠트 타입으로 이루어진 pytree이고, `int8` 리프 `qvalue`의 경우 이는 자명한 `float0` 탄젠트를 뜻합니다.

프리미티브의 스트레이트 스루 VJP 규칙과 함께 쓰면, 양자화가 항등 함수인 것처럼 기울기가 통과합니다:

```{code-cell}
def f(x):
  return jnp.sum(dequantize(quantize(x)))
```

```{code-cell}
print(jax.grad(f)(x))
```

그리고 양자화된 배열 입력에 대해 미분하면, 탄젠트 타입이 정한 대로 일반 float 배열이 나옵니다:

```{code-cell}
def g(qx):
  return jnp.sum(dequantize(qx) ** 2)

print(jax.grad(g)(qx))
print(jax.typeof(jax.grad(g)(qx)))
```

양자화 행렬 곱셈처럼 여러 종류의 피연산자를 섞어 쓰는 연산도 마찬가지입니다. 손실을 두 피연산자 모두에 대해 미분하면, 밀집 활성값에 대한 `f32` 기울기*와* 양자화된 가중치에 대한 `f32` 기울기가 나옵니다:

```{code-cell}
def loss(x, qw):
  return jnp.sum(matmul_q(x, qw) ** 2)

grad_x, grad_qw = jax.grad(loss, argnums=(0, 1))(x, qw)
print(jax.typeof(grad_x), jax.typeof(grad_qw))
```

탄젠트 타입을 `f32` 배열로 정한 것은 하나의 *선택*이었고, 다른 선택도 가능합니다. 예를 들어 `QArrayTy`의 탄젠트 타입을 `QArrayTy` 자신으로 정해서 탄젠트와 코탄젠트도 양자화할 수 있었습니다(이는 또 다른 절충안으로, 다른 용도에 적합합니다). 그렇게 하면 탄젠트 타입이 hi 타입이 되므로, 자동 미분이 코탄젠트를 생성하고 누적할 수 있도록 `vspace_zero`와 `vspace_add`도 구현해야 합니다. 이런 유연성 때문에 hi 타입은 사용자를 위한 확장 지점이 됩니다. JAX의 각 요소(트레이싱, 로우어링, 자동 미분, 배치 처리)에 타입이 어떻게 참여할지 직접 정하는 것입니다.

## `vmap`과 매핑 스펙

양자화된 배열에 매핑한다는 것은 무슨 뜻일까요? 배열의 경우 `vmap`의 `in_axes`와 `out_axes`는 축 인덱스이고, 매핑되는 축의 크기는 JAX가 인자의 형태에서 추론할 수 있습니다. 일반적인 hi 타입에 대해서는 JAX가 추측하지 않습니다. 이 타입의 값이 어떻게 매핑되는지 알려 주는 "매핑 스펙(mapping spec)" 타입은 *여러분이* 정의합니다. 사용자는 이 스펙의 인스턴스를 `in_axes`/`out_axes` 항목으로 전달하고, 배열 인자에서 `axis_size`를 추론할 수 없으면 명시적으로 전달합니다.

예제의 양자화된 배열에서는 스케일이 행별로 있는 덕분에 `QArray`의 배치도 그저 더 큰 `QArray`입니다. `q8[2,3]` 타입의 양자화된 배열 `n`개를 맨 앞의 새 축을 따라 쌓으면 `q8[n,2,3]`이 되며, `qvalue`의 형태는 `(n, 2, 3)`, `scale`의 형태는 `(n, 2)`입니다. 따라서 필요한 매핑 개념은 "맨 앞의 축"뿐이고, 스펙 타입은 아무 데이터도 담을 필요가 없습니다:

```{code-cell}
from jax.experimental.hijax import MappingSpec

@dataclass(frozen=True)
class QArraySpec(MappingSpec):
  pass  # QArray는 맨 앞의 축을 따라서만 매핑됨
```

(스펙은 타입에 필요한 만큼 얼마든지 풍부하게 만들 수 있습니다. 튜플과 비슷한 hi 타입이라면 구성 요소마다 축을 하나씩 담는 스펙을 사용할 수 있습니다. 이 문서 끝의 튜플 예제를 참고하세요.)

타입에는 `dec_rank`와 `inc_rank`를 구현합니다. 각각 "매핑되는 축 제거하기"와 "매핑되는 축 추가하기"에 해당하는 hi 타입용 메서드입니다. 두 메서드는 축 크기와 스펙을 받아 각각 원소 타입과 배치 처리된 타입을 반환합니다:

```{code-cell}
def qarray_dec_rank(self, size, spec):
  assert isinstance(spec, QArraySpec) and self.shape[0] == size
  return QArrayTy(self.shape[1:],
                  self.sharding.update(spec=jax.P(*self.sharding.spec[1:])))

def qarray_inc_rank(self, size, spec):
  assert isinstance(spec, QArraySpec)
  return QArrayTy((size, *self.shape),
                  self.sharding.update(spec=jax.P(None, *self.sharding.spec)))

QArrayTy.dec_rank = qarray_dec_rank
QArrayTy.inc_rank = qarray_inc_rank
```

(여기서는 노트북 방식으로 진행하면서 클래스에 메서드를 덧붙입니다. 실제 코드라면 이 메서드들도 `class QArrayTy` 정의 안에 넣을 것입니다.)

프리미티브에는 `batch` 규칙을 구현합니다. `batch` 규칙은 배치 처리된 인자와 그 매핑 스펙(배치 처리되지 않은 인자는 `None`, 배치 처리된 배열 인자는 정수 축, 배치 처리된 hi 타입 인자는 스펙 인스턴스)을 받아, 배치 처리된 결과와 그 매핑 스펙을 반환합니다. 배치 처리된 인자와 그렇지 않은 인자가 어떤 조합으로 들어오더라도 규칙이 처리할 수 있어야 합니다:

```{code-cell}
def quantize_batch(self, axis_data, args, in_dims):
  x, = args
  d, = in_dims
  if d is None:
    return quantize(x), None
  x = jnp.moveaxis(x, d, 0)
  return quantize(x), QArraySpec()
Quantize.batch = quantize_batch

def dequantize_batch(self, axis_data, args, in_dims):
  qx, = args
  d, = in_dims
  if d is None:
    return dequantize(qx), None
  assert isinstance(d, QArraySpec)
  return dequantize(qx), 0
Dequantize.batch = dequantize_batch
```

행별 양자화는 어떤 랭크에도 적용할 수 있으므로, 두 규칙 모두 배치 처리되지 않은 연산을 쌓은 값에 그대로 적용하면 됩니다. 배치가 같은 타입 계열의 값이 되는 타입이라면 모두 마찬가지입니다.

이제 `vmap`을 적용할 수 있습니다. 양자화된 배열 *출력으로* 매핑할 때는 평소처럼 배열 인자에서 축 크기를 추론하며, `out_axes`에 스펙을 전달합니다:

```{code-cell}
xs = jnp.arange(24., dtype='float32').reshape(4, 2, 3)

qxs = jax.vmap(quantize, out_axes=QArraySpec())(xs)
print(jax.typeof(qxs))
print(qxs.qvalue.shape, qxs.scale.shape)
```

양자화된 배열 *입력에 대해* 매핑할 때는 `in_axes`에 스펙을 전달합니다. 축 크기를 추론할 배열 인자가 없으므로 `axis_size`도 명시적으로 전달해야 합니다:

```{code-cell}
xs_roundtrip = jax.vmap(dequantize, in_axes=QArraySpec(), axis_size=4)(qxs)
print(jax.typeof(xs_roundtrip))
```

평소에 쓰던 합성도 모두 동작합니다. 다음은 `jit`의 `vmap`이고,

```{code-cell}
print(jax.typeof(jax.vmap(jax.jit(dequantize), in_axes=QArraySpec(),
                          axis_size=4)(qxs)))
```

`grad`의 `vmap` 등도 마찬가지입니다:

```{code-cell}
def norm_quantized(x):
  return jnp.sum(dequantize(quantize(x)) ** 2)

print(jax.vmap(jax.grad(norm_quantized))(xs).shape)
```

## `scan`과 맨 앞의 축

`jax.lax.scan`은 스텝마다 슬라이스를 하나씩 소비하며 쌓은 hi 값에 대해 반복할 수 있고, hi 값을 캐리로 전달하거나 출력으로 만들 수도 있습니다. `vmap`은 *사용자에게* 매핑 스펙을 요구하지만, `scan`은 항상 맨 앞의 축을 따라 진행하므로 *타입에* 요구합니다. 추가로 구현할 메서드는 `leading_axis_spec` 하나이며, 이 메서드는 타입의 맨 앞 축을 기술하는 매핑 스펙을 반환합니다. 나머지 작업은 `vmap` 절에서 구현한 `dec_rank`와 `inc_rank` 메서드가 맡습니다.

```{code-cell}
def qarray_leading_axis_spec(self):
  return QArraySpec()

QArrayTy.leading_axis_spec = qarray_leading_axis_spec
```

앞 절에서 쌓은 양자화된 배열에 대해 스캔하면, 본문은 스텝마다 `q8[2,3]`을 하나씩 받습니다. `vmap`의 `axis_size`와 마찬가지로, 스캔 대상 값이 모두 hi 타입이면 맨 앞 축의 크기를 추론할 곳이 없으므로 `length`를 명시적으로 전달합니다(스캔 대상 값 중에 배열이 하나라도 있으면 `scan`이 거기서 길이를 추론하므로 `length`를 생략할 수 있습니다):

```{code-cell}
def sum_dequantized(total, qx):
  return total + jnp.sum(dequantize(qx)), ()

total, () = jax.lax.scan(sum_dequantized, 0., qxs, length=4)
print(total)
```

hi 값은 쌓인 출력으로도, 루프 캐리로도 쓸 수 있습니다. 다음 코드에서 캐리는 누적 단계마다 다시 양자화되는 양자화된 배열이고, 두 번째 출력은 스텝마다 새 `QArray`를 하나씩 쌓아 `q8[4,2,3]`을 만듭니다:

```{code-cell}
def accum_quantized(qtotal, x):
  return quantize(dequantize(qtotal) + x), quantize(2 * x)

qzero = quantize(jnp.zeros((2, 3), 'float32'))
qtotal, qys = jax.lax.scan(accum_quantized, qzero, xs)
print(jax.typeof(qtotal))
print(jax.typeof(qys))
```

## 타입에 포함된 샤딩: 명시적 모드

마지막 요소는 샤딩입니다. JAX의 명시적 샤딩 모드({ref}`jax-201-sharding` 문서를 참고하세요)에서는 샤딩이 배열 *타입*의 일부입니다. `jax.typeof`는 값이 메시에 어떻게 분할되는지 알려 주고, 샤딩 전파는 트레이싱 중에 일어나며, 불일치는 타입 오류로 드러납니다. hi 타입이 여기에 참여할 수 있는 것은 바로 `QArrayTy`의 `sharding` 필드와 이를 전파하는 프리미티브의 타입 규칙 덕분입니다. 양자화된 배열을 여러 장치에 분할한다는 것은 무슨 뜻일까요? 구성 요소는 함께 움직입니다. 행을 샤딩하면 각 장치는 자신이 맡은 행의 양자화된 값*과* 스케일을 모두 가집니다. 여기에도 설계상의 선택이 필요한데, 이 선택은 앞서 `lo_ty`에서 이미 했습니다. `qvalue`는 타입의 샤딩을 그대로 가지고 `scale`은 거기서 마지막 축을 뺀 샤딩을 가지므로, 모든 행이 자신의 스케일과 함께 움직입니다.

실제로 동작하는 모습을 봅시다. 메시를 만들고(이 문서의 첫 번째 셀에서 요청한 CPU 장치를 여기서 사용합니다), 행 몇 개를 메시에 샤딩한 다음 양자화합니다. 샤딩은 앞에서 작성한 타입 규칙을 거쳐 결과 타입으로 전파되고, `jax.typeof`는 이를 `@` 표시로 보여 줍니다:

```{code-cell}
mesh = jax.make_mesh((4,), ('i',))
jax.set_mesh(mesh)

rows = jax.device_put(jnp.arange(24., dtype='float32').reshape(8, 3),
                      jax.P('i'))

qrows = quantize(rows)
print(jax.typeof(qrows))
print(qrows.qvalue.sharding.spec, qrows.scale.sharding.spec)
print(jax.typeof(dequantize(qrows)))
```

트레이싱 중에도 마찬가지입니다. 이제 jaxpr의 hi 타입에는 `out_aval` 규칙으로 계산한 샤딩이 표시됩니다:

```{code-cell}
jax.jit(lambda x: dequantize(quantize(x))).trace(rows).jaxpr
```

양자화 행렬 곱셈도 샤딩을 전파합니다. 이 연산의 타입 규칙은 출력의 행을 `x`의 행처럼, 출력의 열을 `qw`의 열처럼 분할합니다(샤딩된 축약의 결과를 어떻게 배치할지는 어느 피연산자도 알려 줄 수 없으므로, 축약되는 축은 샤딩되지 않아야 합니다):

```{code-cell}
w2 = jnp.arange(12., dtype='float32').reshape(3, 4) / 12.

print(jax.typeof(matmul_q(rows, quantize(w2))))                # 행이 샤딩됨

qw2 = quantize(jax.device_put(w2, jax.P(None, 'i')))
print(jax.typeof(qw2))                                         # 열이 샤딩됨
print(jax.typeof(matmul_q(jnp.ones((2, 3), 'float32'), qw2)))
```

그리고 축약 검사는 트레이싱 시점에 타입 오류를 발생시킵니다:

```{code-cell}
xk = jax.device_put(jnp.ones((2, 8), 'float32'), jax.P(None, 'i'))
qk = quantize(jax.device_put(jnp.ones((8, 3), 'float32'), jax.P('i')))

try:
  matmul_q(xk, qk)
except TypeError as e:
  print('TypeError:', e)
```

자동 미분은 이 모든 것과 함께 쓸 수 있습니다. `MatmulQ`의 역방향 규칙에서 행렬 곱셈에 `out_sharding` 힌트를 전달했던 것을 떠올려 보세요. `qw`의 코탄젠트는 행 축에 대해 축약하는데, 이 축이 (여기서처럼) 샤딩되어 있을 수 있고, 명시적 모드는 샤딩된 축에 대한 축약의 결과를 어떻게 배치할지 추측하지 않기 때문입니다. 정답은 프라이멀 피연산자의 샤딩입니다. 코탄젠트는 프라이멀이 있는 곳에 있기 때문입니다:

```{code-cell}
def qloss(x, qw):
  return jnp.sum(matmul_q(x, qw) ** 2)

grad_rows, grad_qw2 = jax.grad(qloss, argnums=(0, 1))(rows, quantize(w2))
print(jax.typeof(grad_rows), jax.typeof(grad_qw2))
```

한 가지 주의할 점이 있습니다. JAX는 hi 프리미티브가 선언한 출력 샤딩을 `expand`가 실제로 만드는 샤딩과 대조하지 않습니다. 트레이싱 중에 이후 코드가 보는 것은 선언된 `out_aval`이고, 런타임에 일어나는 일은 `expand`가 결정합니다. 둘을 일관되게 유지하는 것은 타입 규칙이 맡아야 할 일입니다.

## `shard_map`과 파티션 스펙

명시적 모드는 프로그램을 하나의 전역 관점으로 유지하면서 값을 분할합니다. 이를 보완하는 것이 장치별 관점을 제공하는 `shard_map`입니다. 양자화된 배열이 이 경계를 넘으려면 요소가 하나 더 필요합니다. `shard_map`의 `in_specs`/`out_specs`가 양자화된 배열에 어떻게 적용되는지 알려 주는, 직접 정의한 파티션 스펙(partition spec) 타입입니다. 설계는 위와 똑같이 유지합니다. 즉, 양자화된 배열은 앞쪽 축을 따라서만 샤딩됩니다.

`shard_map`에서는 이를 `HiPspec`의 서브클래스로 표현합니다. 위에서 본 `MappingSpec`에 대응하는 파티션 스펙입니다. 사용자는 이 클래스의 인스턴스를 `in_specs`/`out_specs` 항목으로 전달하고, `to_lo` 메서드는 이를 로우어링된 구성 요소마다 하나씩인 `jax.P` 파티션 스펙으로 (`lo_ty`의 순서대로) 변환하는 방법을 알려 줍니다:

```{code-cell}
from jax.experimental.hijax import HiPspec

@dataclass(frozen=True)
class QArrayP(HiPspec):
  spec: jax.P  # 앞쪽 축들의 분할이며, 마지막 축은 나누지 않음

  def to_lo(self):
    return (self.spec, self.spec)  # qvalue와 scale은 함께 샤딩됨
```

(`scale`은 `qvalue`보다 축이 하나 적으므로, 두 구성 요소에 같은 파티션 스펙을 넘기면 앞쪽 축은 함께 샤딩하고 `qvalue`의 마지막 축은 건드리지 않는다는 뜻이 정확히 표현됩니다.)

타입의 `shard`와 `unshard`는 각각 전역 타입에서 장치별 샤드 타입을, 샤드 타입에서 전역 타입을 계산하며, 실제 계산은 구성 요소 타입에 위임합니다:

```{code-cell}
def qarray_shard(self, mesh, manual_axes, check_vma, spec):
  qvalue_ty, _ = self.lo_ty()
  qspec, _ = spec.to_lo()
  shard_ty = qvalue_ty.shard(mesh, manual_axes, check_vma, qspec)
  return QArrayTy(shard_ty.shape, shard_ty.sharding)

def qarray_unshard(self, mesh, check_vma, spec):
  qvalue_ty, _ = self.lo_ty()
  qspec, _ = spec.to_lo()
  full_ty = qvalue_ty.unshard(mesh, check_vma, qspec)
  return QArrayTy(full_ty.shape, full_ty.sharding)

QArrayTy.shard = qarray_shard
QArrayTy.unshard = qarray_unshard
```

이제 양자화된 배열이 `shard_map` 경계를 어느 방향으로든 넘을 수 있습니다. 앞 절의 메시와 `rows`를 계속 사용해, 먼저 샤딩된 양자화 배열을 만들어 봅시다:

```{code-cell}
@jax.jit
@jax.shard_map(in_specs=jax.P('i'), out_specs=QArrayP(jax.P('i')))
def quantize_shards(x):
  assert jax.typeof(x).shape == (2, 3)   # 각 장치는 행 두 개를 봄
  return quantize(x)

qrows = quantize_shards(rows)
print(jax.typeof(qrows))
print(qrows.qvalue.sharding.spec, qrows.scale.sharding.spec)
```

이번에는 샤딩된 양자화 배열을 소비합니다. 각 장치는 자신이 맡은 행으로 이루어진 샤드별 `QArray`를 봅니다:

```{code-cell}
@jax.jit
@jax.shard_map(in_specs=QArrayP(jax.P('i')), out_specs=jax.P('i'))
def dequantize_shards(qx):
  assert jax.typeof(qx).shape == (2, 3)  # 장치별 QArray 샤드
  return dequantize(qx)

print(jnp.max(jnp.abs(dequantize_shards(qrows) - rows)))
```

스케일이 행별로 있으므로, 샤드 단위로 양자화한 결과는 전역으로 양자화한 결과와 정확히 일치합니다. 배치 처리를 간단하게 만들어 준 것과 같은 성질입니다:

```{code-cell}
qrows_global = quantize(rows)
assert (qrows.qvalue == qrows_global.qvalue).all()
assert (qrows.scale == qrows_global.scale).all()
```

(`shard_map`을 *통과하는* 자동 미분을 지원하려면 조금 더 구현해야 합니다. 스펙 타입에는 `to_tangent_spec`과 `to_ct_spec`이, hi 타입에는 자동 미분의 잔차를 샤딩하는 데 쓰이는 `nospec`이 필요합니다.)

## 추가 예제

만드는 방법은 언제나 같습니다. 값 클래스, `lo_ty`/`lower_val`/`raise_val` 로우어링 메서드 세 개를 갖춘 `HiType`, 그리고 타입 시그니처에 새 타입을 사용하는 프리미티브를 준비하면 됩니다. 그러니 나머지 예제는 빠르게 읽어 나갈 수 있습니다.

### 랭크 1 배열

랭크 1 배열은 `m × n` 행렬을 두 벡터 `col : f32[m]`과 `row : f32[n]`의 외적으로 표현합니다. 이 표현의 핵심은 `m × n` 곱을 절대 실제로 만들지 않는 것입니다. 연산은 인수(factor)를 직접 소비합니다. (인수가 `f32[m, r]`과 `f32[r, n]`인 일반적인 저랭크 타입도 크게 다르지 않습니다.)

```{code-cell}
@dataclass(frozen=True)
class Rank1:
  col: jax.Array   # f32[m]
  row: jax.Array   # f32[n]

@dataclass(frozen=True)
class Rank1Ty(HiType):
  shape: tuple[int, int]   # (m, n), 표현하는 밀집 형태
  sharding: NamedSharding  # 밀집 형태의 샤딩이며, 인수의 샤딩은 여기서 유도됨

  def lo_ty(self):
    (m, n), spec = self.shape, self.sharding.spec
    return [ShapedArray((m,), jnp.dtype('float32'),
                        sharding=self.sharding.update(spec=jax.P(spec[0]))),
            ShapedArray((n,), jnp.dtype('float32'),
                        sharding=self.sharding.update(spec=jax.P(spec[1])))]
  def lower_val(self, r1):
    return [r1.col, r1.row]
  def raise_val(self, col, row):
    return Rank1(col, row)

  # 랭크 1 행렬은 덧셈에 대해 닫혀 있지 않으므로 탄젠트는 밀집 배열
  def to_tangent_aval(self):
    return ShapedArray(self.shape, jnp.dtype('float32'),
                       sharding=self.sharding)

  def str_short(self, short_dtypes=False, mesh_axis_types=False):
    dims = [str(d) if p is None else f'{d}@{p}'
            for d, p in zip(self.shape, self.sharding.spec)]
    return f'r1[{",".join(dims)}]'
  __repr__ = str_short

def typeof_rank1(r1):
  col_s, row_s = jax.typeof(r1.col).sharding, jax.typeof(r1.row).sharding
  sharding = col_s.update(spec=jax.P(col_s.spec[0], row_s.spec[0]))
  return Rank1Ty((r1.col.shape[0], r1.row.shape[0]), sharding)

register_hitype(Rank1, typeof_rank1)
```

이 타입은 자신이 표현하는 밀집 형태를 기록하고, 예를 들어 `r1[6,5]`처럼 출력됩니다. 탄젠트 타입의 선택에 주목하세요. `QArrayTy`와는 이유가 다릅니다. 두 랭크 1 행렬의 합은 일반적으로 랭크 2이므로, 랭크 1 행렬은 덧셈에 대해 닫혀 있지 않고 자기 자신의 탄젠트 공간 역할을 할 수 없습니다. 섭동은 다양체를 벗어나므로 탄젠트와 코탄젠트는 밀집 배열이 됩니다. 샤딩은 앞에서와 마찬가지로 `lo_ty`에서 필드를 사용해 처리합니다. 밀집 행 축은 `col`이, 밀집 열 축은 `row`가 담당합니다.

값이 `quantize` 안에서만 만들어졌던 `QArray`와 달리, 여기서는 인수로부터 값을 생성하는 것 자체가 프리미티브입니다. 접근자 프리미티브도 있어서, (평범하게 트레이싱되는 코드인) *규칙*에서 컨테이너 속성을 건드리지 않고 인수를 얻을 수 있습니다:

```{code-cell}
class Outer(HiPrim):
  def __init__(self, col_aval, row_aval):
    if not (len(col_aval.shape) == 1 and len(row_aval.shape) == 1):
      raise TypeError(f'bad outer factor types: {col_aval}, {row_aval}')
    sharding = col_aval.sharding.update(
        spec=jax.P(col_aval.sharding.spec[0], row_aval.sharding.spec[0]))
    self.in_avals = (col_aval, row_aval)
    self.out_aval = Rank1Ty((col_aval.shape[0], row_aval.shape[0]), sharding)
    self.params = {}
    super().__init__()

  def expand(self, col, row):
    return Rank1(col, row)

  def vjp_fwd(self, nzs_in, col, row):
    return self(col, row), (col, row)

  def vjp_bwd_retval(self, res, g):   # g는 밀집 배열, f32[m, n]
    col, row = res
    return g @ row, col @ g

class Factors(HiPrim):
  def __init__(self, r1_aval):
    self.in_avals = (r1_aval,)
    self.out_aval = tuple(r1_aval.lo_ty())  # 인수의 타입은 곧 lo 타입
    self.params = {}
    super().__init__()

  def expand(self, r1):
    return (r1.col, r1.row)

class MatmulR1(HiPrim):
  def __init__(self, x_aval, r1_aval):
    if not (isinstance(r1_aval, Rank1Ty) and len(x_aval.shape) == 2 and
            x_aval.shape[1] == r1_aval.shape[0]):
      raise TypeError(f'bad matmul_r1 operand types: {x_aval} @ {r1_aval}')
    self.in_avals = (x_aval, r1_aval)
    out_sharding = x_aval.sharding.update(
        spec=jax.P(x_aval.sharding.spec[0], r1_aval.sharding.spec[1]))
    self.out_aval = ShapedArray((x_aval.shape[0], r1_aval.shape[1]),
                                jnp.dtype('float32'), sharding=out_sharding)
    self.params = {}
    super().__init__()

  def expand(self, x, r1):
    return jnp.outer(x @ r1.col, r1.row)   # col ⊗ row는 절대 실제로 만들지 않음

  def vjp_fwd(self, nzs_in, x, r1):
    col, row = factors(r1)  # 규칙은 트레이싱되는 코드이므로 속성이 아니라 프리미티브를 사용
    return self(x, r1), (x, col, row)

  def vjp_bwd_retval(self, res, g):
    x, col, row = res
    return jnp.outer(g @ row, col), x.T @ g

def outer(col, row):
  return Outer(jax.typeof(col), jax.typeof(row))(col, row)

def factors(r1):
  return Factors(jax.typeof(r1))(r1)

def matmul_r1(x, r1):
  return MatmulR1(jax.typeof(x), jax.typeof(r1))(x, r1)
```

(`Factors`가 출력 타입을 타입의 *튜플*로 선언한다는 점에 주목하세요. `in_avals`의 항목과 `out_aval`은 타입의 pytree일 수 있습니다. 이 프리미티브는 순방향 패스에서만 적용하므로 자동 미분 규칙이 전혀 없습니다. 규칙은 실제로 사용하는 변환에 대해서만 필요합니다. 또한 `MatmulR1`의 역방향 규칙은 `expand`와 똑같이 표현 방식을 활용해, 밀집 피연산자의 코탄젠트를 외적으로 계산합니다.)

```{code-cell}
col = jnp.arange(6., dtype='float32') / 6.
row = jnp.arange(5., dtype='float32') / 5.
r1 = outer(col, row)
print(jax.typeof(r1))

acts = jnp.ones((3, 6), 'float32')
print(jnp.max(jnp.abs(matmul_r1(acts, r1) - acts @ jnp.outer(col, row))))
```

jaxpr, `jit`, 자동 미분은 모두 앞에서와 똑같이 동작합니다. 랭크 1 피연산자에 대한 기울기는 탄젠트 타입이 정한 대로 밀집 배열이고, 생성자를 거쳐 연쇄된 기울기는 다시 인수로 돌아갑니다:

```{code-cell}
jax.jit(matmul_r1).trace(acts, r1).jaxpr
```

```{code-cell}
def r1_loss(x, r1):
  return jnp.sum(matmul_r1(x, r1) ** 2)

print(jax.typeof(jax.grad(r1_loss, argnums=1)(acts, r1)))

def factor_loss(col, row):
  return jnp.sum(matmul_r1(acts, outer(col, row)) ** 2)

g_col, g_row = jax.grad(factor_loss, argnums=(0, 1))(col, row)
print(jax.typeof(g_col), jax.typeof(g_row))
```

그리고 타입 규칙은 `QArrayTy`와 마찬가지로 샤딩을 전파합니다:

```{code-cell}
print(jax.typeof(outer(jax.device_put(jnp.zeros(8, 'float32'), jax.P('i')),
                       row)))
```

여기서는 이 정도로 마치지만, `vmap`, `scan`, `shard_map` 지원도 위의 절들과 같은 방법으로 추가할 수 있습니다. 각각 `dec_rank`/`inc_rank`와 매핑 스펙, `leading_axis_spec`, 그리고 `shard`/`unshard`와 `HiPspec` 파티션 스펙 타입을 구현하면 됩니다.

### 튜플

마지막 예제는 범용 컨테이너로, 임의의 JAX 값을 원소로 가지는 튜플입니다. `QArrayTy`와 `Rank1Ty`는 구성 요소의 구조가 고정되어 있었지만, `TupTy`는 구성 요소의 *타입*을 매개변수로 받고 모든 메서드를 구성 요소 타입에 위임합니다:

```{code-cell}
import itertools

@dataclass(frozen=True)
class HiTup:
  elts: tuple

@dataclass(frozen=True)
class TupTy(HiType):
  tys: tuple  # 구성 요소 타입: 배열 타입 또는 다른 hi 타입

  # 로우어링은 구성 요소 타입에 위임
  def lo_ty(self):
    return [lo for ty in self.tys for lo in ty.lo_ty()]
  def lower_val(self, tup):
    return [lo for ty, elt in zip(self.tys, tup.elts)
            for lo in ty.lower_val(elt)]
  def raise_val(self, *los):
    los = iter(los)
    return HiTup(tuple(ty.raise_val(*itertools.islice(los, len(ty.lo_ty())))
                       for ty in self.tys))

  # 탄젠트 타입도 마찬가지로 위임
  def to_tangent_aval(self):
    return TupTy(tuple(ty.to_tangent_aval() for ty in self.tys))

  def str_short(self, short_dtypes=False, mesh_axis_types=False):
    return ('Tup{' +
            ','.join(t.str_short(short_dtypes, mesh_axis_types)
                     for t in self.tys) + '}')
  __repr__ = str_short

register_hitype(HiTup, lambda t: TupTy(tuple(map(jax.typeof, t.elts))))
```

이렇게 위임하면 두 가지 결과가 따라옵니다. 첫째, `lo_ty`를 비롯한 메서드들이 재귀적으로 동작하므로 원소 자체가 hi 타입일 수 있습니다(튜플의 튜플이나 `QArray`를 담은 튜플). 둘째, 이번에는 `sharding` 필드가 없습니다. 저장된 구성 요소 타입이 각자의 샤딩을 가지고 있기 때문입니다. 이는 `QArrayTy`의 단일 필드, `Rank1Ty`의 밀집 형태 스펙에 이어 타입에 포함된 샤딩을 다루는 세 번째 방법입니다.

생성자와 접근자 프리미티브는 랭크 1 예제에서 이미 본 것과 같습니다. 새로운 요소가 하나 있는데, 원소 인덱스가 `params`로 전달되고 `self.idx`로 접근할 수 있는 *정적 매개변수*라는 점입니다. 그리고 각 원소는 저마다 다른 축을 따라 배치 처리될 수 있으므로(또는 전혀 배치 처리되지 않을 수도 있으므로), 매핑 스펙에는 구성 요소마다 항목이 하나씩 있습니다:

```{code-cell}
@dataclass(frozen=True)
class TupSpec(MappingSpec):
  val: tuple  # 구성 요소마다 축 항목 하나

def tup_dec_rank(self, size, spec):
  return TupTy(tuple(ty.dec_rank(size, s)
                     for ty, s in zip(self.tys, spec.val)))

def tup_inc_rank(self, size, spec):
  return TupTy(tuple(ty.inc_rank(size, s)
                     for ty, s in zip(self.tys, spec.val)))

TupTy.dec_rank = tup_dec_rank
TupTy.inc_rank = tup_inc_rank

class MakeTup(HiPrim):
  def __init__(self, elt_avals):
    self.in_avals = tuple(elt_avals)
    self.out_aval = TupTy(tuple(elt_avals))
    self.params = {}
    super().__init__()

  def expand(self, *elts):
    return HiTup(elts)

  def batch(self, axis_data, args, in_dims):
    return make_tup(*args), TupSpec(tuple(in_dims))

class GetTupElt(HiPrim):
  def __init__(self, tup_aval, idx):
    self.in_avals = (tup_aval,)
    self.out_aval = tup_aval.tys[idx]
    self.params = dict(idx=idx)
    super().__init__()

  def expand(self, tup):
    return tup.elts[self.idx]

  def batch(self, axis_data, args, in_dims):
    tup, = args
    spec, = in_dims
    if spec is None:
      return get_tuple_element(tup, self.idx), None
    return get_tuple_element(tup, self.idx), spec.val[self.idx]

def make_tup(*elts):
  return MakeTup(map(jax.typeof, elts))(*elts)

def get_tuple_element(tup, idx):
  return GetTupElt(jax.typeof(tup), idx)(tup)
```

(`GetTupElt`의 배치 규칙이 배치 처리되지 않은 입력도 처리한다는 점에 주목하세요. hi 프리미티브의 배치 규칙은 배치 처리된 인자가 하나도 없을 때도 호출되므로 `in_dims`의 항목이 `None`일 수 있습니다.)

튜플은 잘 동작하고, 중첩할 수 있으며, 다른 hi 타입도 담을 수 있습니다:

```{code-cell}
tup = make_tup(jnp.arange(3.), 5.)
print(jax.typeof(tup))
print(get_tuple_element(tup, 1))

nested = make_tup(make_tup(1., 2.), jnp.arange(2.))
print(jax.typeof(nested))
print(jax.jit(lambda t: get_tuple_element(get_tuple_element(t, 0), 1))(nested))

print(jax.typeof(make_tup(qx, 3.)))  # 양자화된 배열 원소
```

`vmap`에서는 구성 요소별 매핑 스펙이 각 원소에 자신만의 `in_axes`/`out_axes` 항목을 부여하며, 이는 타입에서 확인할 수 있습니다. 다음 예제에서는 들어갈 때 첫 번째 원소가 매핑되고, 나올 때는 두 번째 원소만 매핑됩니다:

```{code-cell}
def swap(t):
  a, b = get_tuple_element(t, 0), get_tuple_element(t, 1)
  return make_tup(b, a)

out = jax.vmap(swap, in_axes=TupSpec((0, None)), out_axes=TupSpec((None, 0)),
               axis_size=3)(tup)
print(jax.typeof(tup), '->', jax.typeof(out))
```

그리고 구성 요소 타입이 각자의 샤딩을 가지고 있으므로, 타입에 포함된 샤딩을 위해 추가로 할 일은 없습니다:

```{code-cell}
print(jax.typeof(make_tup(rows, jnp.float32(1.))))
```

이 프리미티브들의 자동 미분 규칙과 (구성 요소별 `HiPspec`을 사용한) `scan` 및 `shard_map` 지원은 `tests/hijax_test.py`의 `TupTy` 예제를 참고하세요.

## 다루지 않은 내용

프리미티브 쪽에는 재계산과 죽은 코드 제거를 커스터마이즈하는 훅도 있습니다.

hijax가 늘 그렇듯 `tests/hijax_test.py`에서 좋은 예제를 찾아볼 수 있고, 프리미티브 쪽 API(JVP 규칙, 심볼릭 영, 커스텀 선형화 포함)는 {ref}`jax-301-custom-derivatives` 문서에서 더 자세히 다룹니다.
