---
jupytext:
  formats: ipynb,md:myst,py
  main_language: python
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3
  name: python3
---

```{raw-cell}

---
Copyright 2021 The JAX Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

---
```

[![Colab에서 열기](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jax-ml/jax/blob/main/docs/autodidax.ipynb)

+++

# Autodidax: 밑바닥부터 만드는 JAX 코어

<!--* freshness: { reviewed: '2024-04-08' } *-->

JAX가 어떻게 동작하는지 배우고 싶었지만 구현이 난공불락처럼 보였나요? 운이 좋으시네요! 이 튜토리얼을 읽으면 JAX 핵심 시스템의 큰 아이디어를 모두 배울 수 있습니다. 저희가 쓰는 괴상한 전문 용어까지 알게 될 겁니다!

**이 문서는 아직 작성 중인 초안입니다.** 몇 가지 중요한 재료가 빠져 있으며, 5부와 6부(그리고 그 이후?)에서 다룰 예정입니다. 또한 여기에는 아직 실제 시스템에 적용하지 않은 단순화가 몇 가지 있지만, 앞으로 적용할 예정입니다.

+++

## 1부: 인터프리터로서의 변환: 표준 평가, `jvp`, `vmap`

다음과 같은 함수를 변환하고 싶습니다:

```python
def f(x):
  y = sin(x) * 2.
  z = - y + x
  return z
```

`sin` 같은 함수와 중위 연산자의 바탕이 되는 산술 연산(`mul`, `add`, `neg`)을 프리미티브(primitive) 연산으로 생각하세요. 즉, 여러 연산을 조합한 것이 아니라 더 쪼갤 수 없는 처리 단위로 보는 것입니다.

"변환한다"는 말은 "다르게 해석한다"는 뜻입니다. 표준 해석에서는 수치 입력에 프리미티브 연산을 적용해 수치 출력을 만듭니다. 여기서는 그 대신 프리미티브 적용을 재정의하여 다른 값이 프로그램을 흐르게 하려고 합니다. 예를 들어 모든 프리미티브의 적용을 [그 프리미티브의 JVP 규칙](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html) 적용으로 바꾸고, 프라이멀-탄젠트 쌍이 프로그램을 흐르게 할 수 있습니다. 나아가 여러 변환을 조합할 수 있어야 하므로 인터프리터의 스택이 필요합니다.

+++

### JAX 코어의 메커니즘

인터프리터 스택을 구현할 수 있고, 심지어 변환할 Python 함수를 실행하면서 모든 인터프리터를 그때그때 처리하게 할 수도 있습니다. 먼저 프리미티브의 적용을 가로챌 수 있도록 다음과 같이 프리미티브를 정의합시다:

```{code-cell}
from typing import NamedTuple

class Primitive(NamedTuple):
  name: str

add_p = Primitive('add')
mul_p = Primitive('mul')
neg_p = Primitive("neg")
sin_p = Primitive("sin")
cos_p = Primitive("cos")
reduce_sum_p = Primitive("reduce_sum")
greater_p = Primitive("greater")
less_p = Primitive("less")
transpose_p = Primitive("transpose")
broadcast_p = Primitive("broadcast")

def add(x, y): return bind1(add_p, x, y)
def mul(x, y): return bind1(mul_p, x, y)
def neg(x): return bind1(neg_p, x)
def sin(x): return bind1(sin_p, x)
def cos(x): return bind1(cos_p, x)
def greater(x, y): return bind1(greater_p, x, y)
def less(x, y): return bind1(less_p, x, y)
def transpose(x, perm): return bind1(transpose_p, x, perm=perm)
def broadcast(x, shape, axes): return bind1(broadcast_p, x, shape=shape, axes=axes)
def reduce_sum(x, axis=None):
  if axis is None:
    axis = tuple(range(np.ndim(x)))
  if type(axis) is int:
    axis = (axis,)
  return bind1(reduce_sum_p, x, axis=axis)

def bind1(prim, *args, **params):
  out, = bind(prim, *args, **params)
  return out
```

배열 데이터 타입과 중위 연산자 메서드는 잠시 뒤에 준비하겠습니다.

`Primitive`는 이름을 가진 객체일 뿐이며, 여기에 (변환마다 하나씩) 해석 규칙을 붙입니다. `bind` 함수는 가로채기 지점입니다. 인자가 어떤 트레이서(tracer)에 박싱되어 있고 어떤 인터프리터가 활성화되어 있는지를 바탕으로, 어떤 변환 규칙을 적용할지 알아냅니다.

`add`나 `sin`처럼 사용자 코드가 호출하는 함수는 `bind` 호출을 감싼 래퍼일 뿐입니다. 이런 래퍼를 통해 인자가 `bind`에 전달되는 방식을 제어할 수 있습니다. 특히 편리한 내부 규칙을 하나 따릅니다. `bind`를 호출할 때 배열 데이터를 나타내는 값은 위치 인자로 전달하고, `reduce_sum_p`의 `axis` 인자 같은 메타데이터는 키워드로 전달합니다. 이 호출 규약 덕분에 일부 핵심 로직이 단순해집니다(예를 들어 아래에서 정의할 `Tracer` 클래스의 인스턴스는 `bind`의 위치 인자에만 나타날 수 있기 때문입니다). 래퍼에 docstring도 넣을 수 있습니다!

활성 인터프리터는 스택으로 나타냅니다. 스택은 단순한 `list`이고, 각 원소는 정수 레벨(스택에서 그 원소의 높이에 해당), 인터프리터 타입(`trace_type`이라고 부릅니다), 인터프리터에 필요한 전역 데이터를 담는 선택적 필드로 이루어진 컨테이너입니다. 각 원소를 `MainTrace`라고 부르지만, 어쩌면 "Interpreter"가 더 잘 설명하는 이름일지도 모릅니다.

```{code-cell}
from collections.abc import Sequence
from contextlib import contextmanager
from typing import Any

class MainTrace(NamedTuple):
  level: int
  trace_type: type['Trace']
  global_data: Any | None

trace_stack: list[MainTrace] = []
dynamic_trace: MainTrace | None = None  # 3부에서 사용

@contextmanager
def new_main(trace_type: type['Trace'], global_data=None):
  level = len(trace_stack)
  main = MainTrace(level, trace_type, global_data)
  trace_stack.append(main)

  try:
    yield main
  finally:
    trace_stack.pop()
```

변환을 적용하려고 할 때 `new_main`을 사용해 스택에 또 다른 인터프리터를 푸시합니다. 그런 다음 함수 안에서 프리미티브를 적용하면, 스택 맨 위의(즉, 레벨이 가장 높은) 트레이스가 먼저 `bind`를 해석한다고 생각할 수 있습니다. 이 첫 번째 인터프리터가 해당 프리미티브의 해석 규칙 안에서 다른 프리미티브를 바인딩하면(예를 들어 `sin_p`의 JVP 규칙이 `cos_p`와 `mul_p`를 바인딩하는 것처럼), 그 `bind` 호출은 한 단계 아래 레벨의 인터프리터가 처리합니다.

인터프리터 스택의 맨 아래에는 무엇이 있을까요? 맨 아래에서는 변환 인터프리터가 모두 끝났음을 알고 있으므로 표준 평가만 하면 됩니다. 그래서 맨 아래에는 평가 인터프리터를 둡니다.

이제 `Trace`와 `Tracer` 기본 클래스를 바탕으로 인터프리터의 인터페이스를 그려 봅시다. `Tracer`는 박싱된 값을 나타내며, 인터프리터가 사용하는 추가 컨텍스트 데이터를 담기도 합니다. `Trace`는 값을 `Tracers`로 박싱하고 프리미티브의 적용도 처리합니다.

```{code-cell}
class Trace:
  main: MainTrace

  def __init__(self, main: MainTrace) -> None:
    self.main = main

  def pure(self, val): assert False  # 반드시 재정의해야 함
  def lift(self, val): assert False  # 반드시 재정의해야 함

  def process_primitive(self, primitive, tracers, params):
    assert False  # 반드시 재정의해야 함
```

처음 두 메서드는 값을 `Tracer`로 박싱하는 것과 관련이 있습니다. 이것이 변환할 Python 프로그램을 흐르는 객체입니다. 마지막 메서드는 프리미티브 적용을 해석하는 데 사용할 콜백입니다.

`Trace` 자체는 대응하는 `MainTrace` 인스턴스에 대한 참조 외에는 아무 데이터도 담지 않습니다. 실제로 변환을 한 번 적용하는 동안 `Trace` 인스턴스는 여러 개 만들어지고 버려질 수 있지만, `MainTrace` 인스턴스는 변환을 적용할 때마다 하나만 만들어집니다.

한편 `Tracer`는 각각 추상 값을 가지고 있고(중위 연산자를 이 추상 값에 전달합니다), 나머지는 변환에 달려 있습니다. (`Tracer`와 `AbstractValue`의 관계를 말하자면, `Tracer`는 변환마다 하나씩 있고, `AbstractValue`는 배열 같은 기본 타입마다 적어도 하나씩 있습니다.)

```{code-cell}
import numpy as np

class Tracer:
  _trace: Trace

  __array_priority__ = 1000

  @property
  def aval(self):
    assert False  # 반드시 재정의해야 함

  def full_lower(self):
    return self  # 기본 구현

  def __neg__(self): return self.aval._neg(self)
  def __add__(self, other): return self.aval._add(self, other)
  def __radd__(self, other): return self.aval._radd(self, other)
  def __mul__(self, other): return self.aval._mul(self, other)
  def __rmul__(self, other): return self.aval._rmul(self, other)
  def __gt__(self, other): return self.aval._gt(self, other)
  def __lt__(self, other): return self.aval._lt(self, other)
  def __bool__(self): return self.aval._bool(self)
  def __nonzero__(self): return self.aval._nonzero(self)

  def __getattr__(self, name):
    try:
      return getattr(self.aval, name)
    except AttributeError:
      raise AttributeError(f"{self.__class__.__name__} has no attribute {name}")

def swap(f): return lambda x, y: f(y, x)
```

```{code-cell}
class ShapedArray:
  array_abstraction_level = 1
  shape: tuple[int, ...]
  dtype: np.dtype
  weak_type: bool = False

  def __init__(self, shape, dtype):
    self.shape = shape
    self.dtype = dtype

  @property
  def ndim(self):
    return len(self.shape)

  _neg = staticmethod(neg)
  _add = staticmethod(add)
  _radd = staticmethod(swap(add))
  _mul = staticmethod(mul)
  _rmul = staticmethod(swap(mul))
  _gt = staticmethod(greater)
  _lt = staticmethod(less)

  @staticmethod
  def _bool(tracer):
    raise Exception("ShapedArray can't be unambiguously converted to bool")

  @staticmethod
  def _nonzero(tracer):
    raise Exception("ShapedArray can't be unambiguously converted to bool")

  def str_short(self):
    return f'{self.dtype.name}[{",".join(str(d) for d in self.shape)}]'

  def __hash__(self):
    return hash((self.shape, self.dtype))

  def __eq__(self, other):
    return (type(self) is type(other) and
            self.shape == other.shape and self.dtype == other.dtype)

  def __repr__(self):
    return f"ShapedArray(shape={self.shape}, dtype={self.dtype})"

class ConcreteArray(ShapedArray):
  array_abstraction_level = 2
  val: np.ndarray

  def __init__(self, val):
    self.val = val
    self.shape = val.shape
    self.dtype = val.dtype

  @staticmethod
  def _bool(tracer):
    return bool(tracer.aval.val)

  @staticmethod
  def _nonzero(tracer):
    return bool(tracer.aval.val)

def get_aval(x):
  if isinstance(x, Tracer):
    return x.aval
  elif type(x) in jax_types:
    return ConcreteArray(np.asarray(x))
  else:
    raise TypeError(x)

jax_types = {bool, int, float,
             np.bool_, np.int32, np.int64, np.float32, np.float64, np.ndarray}
```

실제로는 배열에 대한 `AbstractValue`가 두 개 있고, 서로 다른 추상화 수준을 나타낸다는 점에 주목하세요. `ShapedArray`는 주어진 형태와 dtype을 가질 수 있는 모든 배열의 집합을 나타냅니다. `ConcreteArray`는 배열 값 하나로 이루어진 단원소 집합을 나타냅니다.

이제 인터프리터 스택, 인터프리터를 위한 Trace/Tracer API, 추상 값을 갖추었으니 다시 돌아와 `bind`를 구현할 수 있습니다:

```{code-cell}
def bind(prim, *args, **params):
  top_trace = find_top_trace(args)
  tracers = [full_raise(top_trace, arg) for arg in args]
  outs = top_trace.process_primitive(prim, tracers, params)
  return [full_lower(out) for out in outs]
```

핵심 동작은 `find_top_trace`를 호출해 이 프리미티브 적용을 어떤 인터프리터가 처리해야 하는지 알아내는 것입니다. 그런 다음 트레이스가 자신의 해석 규칙을 적용할 수 있도록 맨 위 트레이스의 `process_primitive`를 호출합니다. `full_raise` 호출은 입력이 맨 위 트레이스의 `Tracer` 인스턴스에 박싱되도록 할 뿐이고, `full_lower` 호출은 가능한 한 값을 `Tracer`에서 언박싱하기 위한 선택적 최적화입니다.

```{code-cell}
import operator as op

def find_top_trace(xs) -> Trace:
  top_main = max((x._trace.main for x in xs if isinstance(x, Tracer)),
                 default=trace_stack[0], key=op.attrgetter('level'))
  if dynamic_trace and dynamic_trace.level > top_main.level:
    top_main = dynamic_trace
  return top_main.trace_type(top_main)
```

`dynamic_trace` 단계는 3부까지 무시하고 말로 설명하면, `find_top_trace`는 입력에 있는 `Tracer`와 연관된 가장 높은 레벨의 인터프리터를 반환하고, 그런 것이 없으면 스택 맨 아래의 인터프리터를 반환합니다(적어도 지금은 항상 평가 트레이스입니다). 이는 위의 설명과 다릅니다. 위에서는 항상 스택 맨 위의 인터프리터부터 실행하고 아래로 내려가면서 스택의 모든 인터프리터를 적용한다고 했습니다. 하지만 실제로는 프리미티브 bind의 입력 인자가 어떤 인터프리터에 대응하는 `Tracer`에 박싱되어 있을 때만 그 인터프리터를 적용합니다. 이 최적화 덕분에 관계없는 변환을 건너뛸 수 있지만, 변환이 대체로 데이터 의존성을 따른다는 가정이 들어가게 됩니다(모든 것을 해석하는 스택 맨 아래의 특별한 인터프리터는 예외입니다).

다른 방법은 스택의 모든 인터프리터가 모든 연산을 해석하게 하는 것입니다. 탐구해 볼 만한 방법입니다! JAX가 데이터 의존성을 중심으로 설계된 것은 이 방식이 자동 미분에 매우 자연스럽고 JAX의 뿌리가 자동 미분에 있기 때문인 면이 큽니다. 하지만 과적합된 것일 수도 있습니다.

```{code-cell}
def full_lower(val: Any):
  if isinstance(val, Tracer):
    return val.full_lower()
  else:
    return val

def full_raise(trace: Trace, val: Any) -> Tracer:
  if not isinstance(val, Tracer):
    assert type(val) in jax_types
    return trace.pure(val)
  level = trace.main.level
  if val._trace.main is trace.main:
    return val
  elif val._trace.main.level < level:
    return trace.lift(val)
  elif val._trace.main.level > level:
    raise Exception(f"Can't lift level {val._trace.main.level} to {level}.")
  else:  # val._trace.level == level
    raise Exception(f"Different traces at same level: {val._trace}, {trace}.")
```

`full_raise`의 로직은 값을 특정 `Trace`의 `Tracer`에 박싱하는 역할을 하며, 상황에 따라 `Trace`의 서로 다른 메서드를 호출합니다. `Trace.pure`는 `Tracer`가 아닌 상수에 대해 호출되고, `Trace.lift`는 이미 더 낮은 레벨 인터프리터의 `Tracer`인 값에 대해 호출됩니다. 두 메서드의 구현이 같을 수도 있지만, 핵심 로직에서 둘을 구분하면 `Trace` 하위 클래스에 더 많은 정보를 제공할 수 있습니다.

JAX 코어는 이것으로 끝입니다! 이제 인터프리터를 추가할 수 있습니다.

+++

### 평가 인터프리터

가장 단순한 인터프리터, 즉 인터프리터 스택 맨 아래에 자리할 평가 인터프리터부터 시작합시다.

```{code-cell}
class EvalTrace(Trace):
  pure = lift = lambda self, x: x  # Tracer에 박싱할 필요 없음

  def process_primitive(self, primitive, tracers, params):
    return impl_rules[primitive](*tracers, **params)

trace_stack.append(MainTrace(0, EvalTrace, None))  # 스택의 특별한 맨 아래

# 참고: JAX에서는 dict 대신 Primitive 인스턴스에 impl 규칙을 붙입니다
impl_rules = {}

impl_rules[add_p] = lambda x, y: [np.add(x, y)]
impl_rules[mul_p] = lambda x, y: [np.multiply(x, y)]
impl_rules[neg_p] = lambda x: [np.negative(x)]
impl_rules[sin_p] = lambda x: [np.sin(x)]
impl_rules[cos_p] = lambda x: [np.cos(x)]
impl_rules[reduce_sum_p] = lambda x, *, axis: [np.sum(x, axis)]
impl_rules[greater_p] = lambda x, y: [np.greater(x, y)]
impl_rules[less_p] = lambda x, y: [np.less(x, y)]
impl_rules[transpose_p] = lambda x, *, perm: [np.transpose(x, perm)]

def broadcast_impl(x, *, shape, axes):
  for axis in sorted(axes):
    x = np.expand_dims(x, axis)
  return [np.broadcast_to(x, shape)]
impl_rules[broadcast_p] = broadcast_impl
```

이 인터프리터로 사용자 함수를 평가할 수 있습니다:

```{code-cell}
def f(x):
  y = sin(x) * 2.
  z = - y + x
  return z

print(f(3.0))
```

야호! 크게 한 바퀴 돌아 제자리로 온 셈입니다. 하지만 이렇게 돌아온 이유는 이제 진짜 변환을 추가할 수 있기 때문입니다.

+++

### `jvp`를 사용한 순방향 모드 자동 미분

먼저 도우미 함수 몇 개를 만듭니다:

```{code-cell}
import builtins

def zeros_like(val):
  aval = get_aval(val)
  return np.zeros(aval.shape, aval.dtype)

def unzip2(pairs):
  lst1, lst2 = [], []
  for x1, x2 in pairs:
    lst1.append(x1)
    lst2.append(x2)
  return lst1, lst2

def map(f, *xs):
  return list(builtins.map(f, *xs))

def zip(*args):
  fst, *rest = args = map(list, args)
  n = len(fst)
  for arg in rest:
    assert len(arg) == n
  return list(builtins.zip(*args))
```

순방향 모드 자동 미분의 `Tracer`는 프라이멀-탄젠트 쌍을 담습니다. `Trace`는 JVP 규칙을 적용합니다.

```{code-cell}
class JVPTracer(Tracer):
  def __init__(self, trace, primal, tangent):
    self._trace = trace
    self.primal = primal
    self.tangent = tangent

  @property
  def aval(self):
    return get_aval(self.primal)

class JVPTrace(Trace):
  pure = lift = lambda self, val: JVPTracer(self, val, zeros_like(val))

  def process_primitive(self, primitive, tracers, params):
    primals_in, tangents_in = unzip2((t.primal, t.tangent) for t in tracers)
    jvp_rule = jvp_rules[primitive]
    primal_outs, tangent_outs = jvp_rule(primals_in, tangents_in, **params)
    return [JVPTracer(self, x, t) for x, t in zip(primal_outs, tangent_outs)]

jvp_rules = {}
```

`pure`와 `lift`는 모두 최소한의 컨텍스트, 즉 0인 탄젠트 값과 함께 값을 `JVPTracer`로 포장한다는 점에 주목하세요.

프리미티브의 JVP 규칙을 몇 가지 추가합시다:

```{code-cell}
def add_jvp(primals, tangents):
  (x, y), (x_dot, y_dot) = primals, tangents
  return [x + y], [x_dot + y_dot]
jvp_rules[add_p] = add_jvp

def mul_jvp(primals, tangents):
  (x, y), (x_dot, y_dot) = primals, tangents
  return [x * y], [x_dot * y + x * y_dot]
jvp_rules[mul_p] = mul_jvp

def sin_jvp(primals, tangents):
  (x,), (x_dot,) = primals, tangents
  return [sin(x)], [cos(x) * x_dot]
jvp_rules[sin_p] = sin_jvp

def cos_jvp(primals, tangents):
  (x,), (x_dot,) = primals, tangents
  return [cos(x)], [-sin(x) * x_dot]
jvp_rules[cos_p] = cos_jvp

def neg_jvp(primals, tangents):
  (x,), (x_dot,) = primals, tangents
  return [neg(x)], [neg(x_dot)]
jvp_rules[neg_p] = neg_jvp

def reduce_sum_jvp(primals, tangents, *, axis):
  (x,), (x_dot,) = primals, tangents
  return [reduce_sum(x, axis)], [reduce_sum(x_dot, axis)]
jvp_rules[reduce_sum_p] = reduce_sum_jvp

def greater_jvp(primals, tangents):
  (x, y), _ = primals, tangents
  out_primal = greater(x, y)
  return [out_primal], [zeros_like(out_primal)]
jvp_rules[greater_p] = greater_jvp

def less_jvp(primals, tangents):
  (x, y), _ = primals, tangents
  out_primal = less(x, y)
  return [out_primal], [zeros_like(out_primal)]
jvp_rules[less_p] = less_jvp
```

마지막으로 트레이스를 시작하는 변환 API를 추가합니다:

```{code-cell}
def jvp_v1(f, primals, tangents):
  with new_main(JVPTrace) as main:
    trace = JVPTrace(main)
    tracers_in = [JVPTracer(trace, x, t) for x, t in zip(primals, tangents)]
    out = f(*tracers_in)
    tracer_out = full_raise(trace, out)
    primal_out, tangent_out = tracer_out.primal, tracer_out.tangent
  return primal_out, tangent_out
```

이것으로 미분을 할 수 있습니다!

```{code-cell}
x = 3.0
y, sin_deriv_at_3 = jvp_v1(sin, (x,), (1.0,))
print(sin_deriv_at_3)
print(cos(3.0))
```

```{code-cell}
def f(x):
  y = sin(x) * 2.
  z = - y + x
  return z

x, xdot = 3., 1.
y, ydot = jvp_v1(f, (x,), (xdot,))
print(y)
print(ydot)
```

```{code-cell}
def deriv(f):
  return lambda x: jvp_v1(f, (x,), (1.,))[1]

print(deriv(sin)(3.))
print(deriv(deriv(sin))(3.))
print(deriv(deriv(deriv(sin)))(3.))
print(deriv(deriv(deriv(deriv(sin))))(3.))
```

```{code-cell}
def f(x):
  if x > 0.:  # Python 제어 흐름
    return 2. * x
  else:
    return x

print(deriv(f)(3.))
print(deriv(f)(-3.))
```

## Pytree와 사용자 함수의 입출력 평탄화

+++

`jvp_v1`의 한계는 사용자 함수가 배열을 위치 인자로 받아 배열 하나를 출력한다고 가정한다는 점입니다. 리스트를 출력하면 어떨까요? 중첩된 컨테이너를 입력으로 받으면요? 스택의 모든 층에서 입출력에 올 수 있는 온갖 컨테이너를 처리하려면 번거로울 것입니다. 대신 사용자 함수를 감싸서, 감싼 버전이 배열을 입력으로 받아 배열의 평탄한 리스트를 출력으로 반환하게 할 수 있습니다. 래퍼는 입력의 평탄화를 되돌리고(unflatten), 사용자 함수를 호출하고, 출력을 평탄화(flatten)하기만 하면 됩니다.

사용자가 항상 배열을 입력으로 받아 배열의 평탄한 리스트를 출력하는 함수를 준다고 가정하면, `jvp`를 다음과 같이 작성하고 싶습니다:

```{code-cell}
def jvp_flat(f, primals, tangents):
  with new_main(JVPTrace) as main:
    trace = JVPTrace(main)
    tracers_in = [JVPTracer(trace, x, t) for x, t in zip(primals, tangents)]
    outs = f(*tracers_in)
    tracers_out = [full_raise(trace, out) for out in outs]
    primals_out, tangents_out = unzip2((t.primal, t.tangent) for t in tracers_out)
  return primals_out, tangents_out
```

입출력에 임의의 컨테이너가 있는 사용자 함수를 지원하려면, 사용자가 직접 쓰는 `jvp` 래퍼를 다음과 같이 작성하면 됩니다:

```{code-cell}
def jvp(f, primals, tangents):
  primals_flat, in_tree = tree_flatten(primals)
  tangents_flat, in_tree2 = tree_flatten(tangents)
  if in_tree != in_tree2: raise TypeError
  f, out_tree = flatten_fun(f, in_tree)
  primals_out_flat, tangents_out_flat = jvp_flat(f, primals_flat, tangents_flat)
  primals_out = tree_unflatten(out_tree(), primals_out_flat)
  tangents_out = tree_unflatten(out_tree(), tangents_out_flat)
  return primals_out, tangents_out
```

사용자 함수 출력의 트리 구조를 `flatten_fun`의 호출자에게 다시 전달해야 했다는 점에 주목하세요. 이 정보는 실제로 사용자 함수를 실행하기 전에는 알 수 없으므로, `flatten_fun`은 썽크(thunk)로 표현된 가변 셀에 대한 참조를 반환하기만 합니다. 사용자 함수를 항상 정확히 한 번만 실행하므로 이런 부수 효과는 안전합니다. (`linear_util.py`라는 이름에 "linear"가 들어간 이유가 이 안전한 방식 때문이며, [선형 타입(linear type)](https://en.wikipedia.org/wiki/Substructural_type_system)에서 말하는 의미입니다.)

이제 `tree_flatten`, `tree_unflatten`, `flatten_fun`만 작성하면 됩니다.

```{code-cell}
:tags: [hide-input]

def flatten_fun(f, in_tree):
  store = Store()

  def flat_fun(*args_flat):
    pytree_args = tree_unflatten(in_tree, args_flat)
    out = f(*pytree_args)
    out_flat, out_tree = tree_flatten(out)
    store.set_value(out_tree)
    return out_flat

  return flat_fun, store

class Empty: pass
empty = Empty()

class Store:
  val = empty

  def set_value(self, val):
    assert self.val is empty
    self.val = val

  def __call__(self):
    return self.val
```

```{code-cell}
:tags: [hide-input]

from collections.abc import Hashable, Iterable, Iterator
import itertools as it
from collections.abc import Callable

class NodeType(NamedTuple):
  name: str
  to_iterable: Callable
  from_iterable: Callable

def register_pytree_node(ty: type, to_iter: Callable, from_iter: Callable
                         ) -> None:
  node_types[ty] = NodeType(str(ty), to_iter, from_iter)

node_types: dict[type, NodeType] = {}
register_pytree_node(tuple, lambda t: (None, t), lambda _, xs: tuple(xs))
register_pytree_node(list,  lambda l: (None, l), lambda _, xs:  list(xs))
register_pytree_node(dict,
                     lambda d: map(tuple, unzip2(sorted(d.items()))),
                     lambda keys, vals: dict(zip(keys, vals)))

class PyTreeDef(NamedTuple):
  node_type: NodeType
  node_metadata: Hashable
  child_treedefs: tuple['PyTreeDef', ...]

class Leaf: pass
leaf = Leaf()

def tree_flatten(x: Any) -> tuple[list[Any], PyTreeDef]:
  children_iter, treedef = _tree_flatten(x)
  return list(children_iter), treedef

def _tree_flatten(x: Any) -> tuple[Iterable, PyTreeDef]:
  node_type = node_types.get(type(x))
  if node_type:
    node_metadata, children = node_type.to_iterable(x)
    children_flat, child_trees = unzip2(map(_tree_flatten, children))
    flattened = it.chain.from_iterable(children_flat)
    return flattened, PyTreeDef(node_type, node_metadata, tuple(child_trees))
  else:
    return [x], leaf

def tree_unflatten(treedef: PyTreeDef, xs: list[Any]) -> Any:
  return _tree_unflatten(treedef, iter(xs))

def _tree_unflatten(treedef: PyTreeDef, xs: Iterator) -> Any:
  if treedef is leaf:
    return next(xs)
  else:
    children = (_tree_unflatten(t, xs) for t in treedef.child_treedefs)
    return treedef.node_type.from_iterable(treedef.node_metadata, children)
```

pytree를 처리하는 이 `jvp` 구현으로 임의의 입출력 컨테이너를 다룰 수 있습니다. 앞으로 나올 변환에서도 유용하게 쓰일 것입니다!

```{code-cell}
def f(x):
  y = sin(x) * 2.
  z = - y + x
  return {'hi': z, 'there': [x, y]}

x, xdot = 3., 1.
y, ydot = jvp(f, (x,), (xdot,))
print(y)
print(ydot)
```

### `vmap`을 사용한 벡터화된 배치 처리

먼저 도우미 함수가 두 개 필요합니다. 하나는 매핑되지 않은 추상 값에서 (축을 제거하여) 매핑된 추상 값을 만드는 함수이고, 다른 하나는 배치 차원을 옮기는 함수입니다:

```{code-cell}
def mapped_aval(batch_dim, aval):
  shape = list(aval.shape)
  del shape[batch_dim]
  return ShapedArray(tuple(shape), aval.dtype)

def move_batch_axis(axis_size, src, dst, x):
  if src is not_mapped:
    target_shape = list(np.shape(x))
    target_shape.insert(dst, axis_size)
    return broadcast(x, target_shape, [dst])
  elif src == dst:
    return x
  else:
    return moveaxis(x, src, dst)

def moveaxis(x, src: int, dst: int):
  perm = [i for i in range(np.ndim(x)) if i != src]
  perm.insert(dst, src)
  return transpose(x, perm)
```

벡터화된 배치 처리의 `Tracer`는 배치 값과, 배치 축이 있다면 어느 축인지를 나타내는 선택적 정수를 담습니다.

```{code-cell}
from typing import Union

class NotMapped: pass
not_mapped = NotMapped()

BatchAxis = Union[NotMapped, int]

class BatchTracer(Tracer):
  def __init__(self, trace, val, batch_dim: BatchAxis):
    self._trace = trace
    self.val = val
    self.batch_dim = batch_dim

  @property
  def aval(self):
    if self.batch_dim is not_mapped:
      return get_aval(self.val)
    else:
      return mapped_aval(self.batch_dim, get_aval(self.val))

  def full_lower(self):
    if self.batch_dim is not_mapped:
      return full_lower(self.val)
    else:
      return self

class BatchTrace(Trace):
  pure = lift = lambda self, val: BatchTracer(self, val, not_mapped)

  def process_primitive(self, primitive, tracers, params):
    vals_in, bdims_in = unzip2((t.val, t.batch_dim) for t in tracers)
    vmap_rule = vmap_rules[primitive]
    val_outs, bdim_outs = vmap_rule(self.axis_size, vals_in, bdims_in, **params)
    return [BatchTracer(self, x, bd) for x, bd in zip(val_outs, bdim_outs)]

  @property
  def axis_size(self):
    return self.main.global_data

vmap_rules = {}
```

여기서는 선택적 메서드인 `Tracer.full_lower`를 구현했습니다. 이 메서드를 사용하면 배치 값을 나타내지 않아 필요 없는 배치 트레이서를 벗겨 낼 수 있습니다.

`JVPTrace`와 마찬가지로 `BatchTrace`에서도 `pure`와 `lift` 메서드는 최소한의 컨텍스트와 함께 값을 `BatchTracer`에 박싱하기만 합니다. 이 경우의 컨텍스트는 센티널 값 `not_mapped`를 갖는 `batch_dim`입니다. 배치 축 크기를 저장하는 데 `MainTrace`의 인터프리터 전역 데이터 필드를 사용한다는 점에 주목하세요.

다음으로 각 프리미티브의 배치 처리 인터프리터 규칙을 정의합니다:

```{code-cell}
from functools import partial

def binop_batching_rule(op, axis_size, vals_in, dims_in):
  (x, y), (x_bdim, y_bdim) = vals_in, dims_in
  if x_bdim != y_bdim:
    if x_bdim is not_mapped:
      x = move_batch_axis(axis_size, x_bdim, y_bdim, x)
      x_bdim = y_bdim
    else:
      y = move_batch_axis(axis_size, y_bdim, x_bdim, y)
  return [op(x, y)], [x_bdim]
vmap_rules[add_p] = partial(binop_batching_rule, add)
vmap_rules[mul_p] = partial(binop_batching_rule, mul)

def vectorized_unop_batching_rule(op, axis_size, vals_in, dims_in):
  (x,), (x_bdim,) = vals_in, dims_in
  return [op(x)], [x_bdim]
vmap_rules[sin_p] = partial(vectorized_unop_batching_rule, sin)
vmap_rules[cos_p] = partial(vectorized_unop_batching_rule, cos)
vmap_rules[neg_p] = partial(vectorized_unop_batching_rule, neg)

def reduce_sum_batching_rule(axis_size, vals_in, dims_in, *, axis):
  (x,), (x_bdim,) = vals_in, dims_in
  new_axis = tuple(ax + (x_bdim <= ax) for ax in axis)
  out_bdim = x_bdim - sum(ax < x_bdim for ax in axis)
  return [reduce_sum(x, new_axis)], [out_bdim]
vmap_rules[reduce_sum_p] = reduce_sum_batching_rule
```

마지막으로 트레이스를 시작하는 변환 API를 추가합니다:

```{code-cell}
def vmap_flat(f, in_axes, *args):
  axis_size, = {x.shape[ax] for x, ax in zip(args, in_axes)
                if ax is not not_mapped}
  with new_main(BatchTrace, axis_size) as main:
    trace = BatchTrace(main)
    tracers_in = [BatchTracer(trace, x, ax) if ax is not None else x
                  for x, ax in zip(args, in_axes)]
    outs = f(*tracers_in)
    tracers_out = [full_raise(trace, out) for out in outs]
    vals_out, bdims_out = unzip2((t.val, t.batch_dim) for t in tracers_out)
  outs_transposed = [move_batch_axis(axis_size, bdim, 0, val_out)
                     for val_out, bdim in zip(vals_out, bdims_out)]
  return outs_transposed

def vmap(f, in_axes):
  def batched_f(*args):
    args_flat, in_tree = tree_flatten(args)
    in_axes_flat, in_tree2 = tree_flatten(in_axes)
    if in_tree != in_tree2: raise TypeError
    f_flat, out_tree = flatten_fun(f, in_tree)
    outs_flat = vmap_flat(f_flat, in_axes_flat, *args_flat)
    return tree_unflatten(out_tree(), outs_flat)
  return batched_f
```

```{code-cell}
def add_one_to_a_scalar(scalar):
  assert np.ndim(scalar) == 0
  return 1 + scalar

vector_in = np.arange(3.)
vector_out = vmap(add_one_to_a_scalar, (0,))(vector_in)

print(vector_in)
print(vector_out)
```

```{code-cell}
def jacfwd(f, x):
  pushfwd = lambda v: jvp(f, (x,), (v,))[1]
  vecs_in = np.eye(np.size(x)).reshape(np.shape(x) * 2)
  return vmap(pushfwd, (0,))(vecs_in)

def f(x):
  return sin(x)

jacfwd(f, np.arange(3.))
```

`jvp`와 `vmap`은 이것으로 끝입니다!

+++

## 2부: Jaxpr

다음으로 다룰 변환은 JIT 컴파일을 위한 `jit`과 역방향 모드 자동 미분을 위한 `vjp`입니다. (`grad`는 `vjp`를 얇게 감싼 래퍼일 뿐입니다.) `jvp`와 `vmap`에서는 각 `Tracer`가 약간의 추가 컨텍스트만 담으면 되었지만, `jit`과 `vjp`에는 훨씬 풍부한 컨텍스트가 필요합니다. 바로 *프로그램*을 표현해야 합니다. 즉, jaxpr이 필요합니다!

Jaxpr은 JAX가 내부적으로 사용하는 프로그램의 중간 표현입니다. 명시적으로 타입이 지정되고, 함수형이며, 1차(first-order)이고, ANF 형식입니다. `jit`의 목적은 계산을 Python 밖으로 스테이징(staging out)하는 것이므로 `jit`에는 프로그램 표현이 필요합니다. 스테이징하려는 계산은 모두 데이터로 표현할 수 있어야 하고, Python 함수를 트레이싱(tracing)하면서 그 표현을 쌓아 갈 수 있어야 합니다. 마찬가지로 `vjp`에도 역방향 모드 자동 미분의 역방향 패스 계산을 표현할 방법이 필요합니다. 두 가지 필요에 모두 같은 jaxpr 프로그램 표현을 사용합니다.

(프로그램 표현을 만드는 것은 트레이스 변환 가운데 가장 [자유로운(free)](https://en.wikipedia.org/wiki/Free_object) 종류입니다. 따라서 Python 네이티브 제어 흐름을 처리하는 문제를 제외하면, 어떤 변환이든 먼저 jaxpr로 트레이싱한 다음 jaxpr을 해석하는 방식으로 구현할 수 있습니다.)

+++

### Jaxpr 자료 구조

jaxpr 항(term)의 문법은 대략 다음과 같습니다:

```
jaxpr ::=
  { lambda <binder> , ... .
    let <eqn>
        ...
    in ( <atom> , ... ) }

binder ::= <var>:<array_type>
var ::= a | b | c | ...
atom ::= <var> | <literal>
literal ::= <int32> | <int64> | <float32> | <float64>

eqn ::= <binder> , ... = <primitive> [ <params> ] <atom> , ...
```

타입의 문법은 다음과 같습니다:

```
jaxpr_type ::= [ <array_type> , ... ] -> [ <array_type> , ... ]
array_type ::= <dtype>[<shape>]
dtype ::= f32 | f64 | i32 | i64
shape ::= <int> , ...
```

이것을 Python 자료 구조로 어떻게 표현할까요? 타입을 표현하는 데는 ShapedArray를 재사용하고, 항의 문법은 Python 구조체 몇 개로 표현할 수 있습니다:

```{code-cell}
class Var:
  aval: ShapedArray
  def __init__(self, aval): self.aval = aval

class Lit:
  val: Any
  aval: ShapedArray

  def __init__(self, val):
    self.aval = aval = raise_to_shaped(get_aval(val))
    self.val = np.array(val, aval.dtype)

Atom = Union[Var, Lit]

class JaxprEqn(NamedTuple):
  primitive: Primitive
  inputs: list[Atom]
  params: dict[str, Any]
  out_binders: list[Var]

class Jaxpr(NamedTuple):
  in_binders: list[Var]
  eqns: list[JaxprEqn]
  outs: list[Atom]

  def __hash__(self): return id(self)
  __eq__ = op.is_

def raise_to_shaped(aval):
  return ShapedArray(aval.shape, aval.dtype)
```

jaxpr의 타입 검사에서는 바인딩되지 않은 변수가 없는지, 변수가 한 번씩만 바인딩되는지, 각 방정식(equation)에서 프리미티브 적용의 타입이 출력 바인더의 타입과 일치하는지 검사합니다.

```{code-cell}
class JaxprType(NamedTuple):
  in_types:  list[ShapedArray]
  out_types: list[ShapedArray]

  def __repr__(self):
    in_types = ', '.join(aval.str_short() for aval in self.in_types)
    out_types = ', '.join(aval.str_short() for aval in self.out_types)
    return f'({in_types}) -> ({out_types})'

def typecheck_jaxpr(jaxpr: Jaxpr) -> JaxprType:
  env: set[Var] = set()

  for v in jaxpr.in_binders:
    if v in env: raise TypeError
    env.add(v)

  for eqn in jaxpr.eqns:
    in_types = [typecheck_atom(env, x) for x in eqn.inputs]
    out_types = abstract_eval_rules[eqn.primitive](*in_types, **eqn.params)
    for out_binder, out_type in zip(eqn.out_binders, out_types):
      if not out_type == out_binder.aval: raise TypeError
    for out_binder in eqn.out_binders:
      if out_binder in env: raise TypeError
      env.add(out_binder)

  in_types = [v.aval for v in jaxpr.in_binders]
  out_types = [typecheck_atom(env, x) for x in jaxpr.outs]
  return JaxprType(in_types, out_types)

def typecheck_atom(env: set[Var], x: Atom) -> ShapedArray:
  if isinstance(x, Var):
    if x not in env: raise TypeError("unbound variable")
    return x.aval
  elif isinstance(x, Lit):
    return raise_to_shaped(get_aval(x.val))
  else:
    assert False
```

간단한 인터프리터를 사용하면 jaxpr이 나타내는 함수를 인자에 적용할 수 있습니다.

```{code-cell}
def eval_jaxpr(jaxpr: Jaxpr, args: list[Any]) -> list[Any]:
  env: dict[Var, Any] = {}

  def read(x: Atom) -> Any:
    return env[x] if type(x) is Var else x.val

  def write(v: Var, val: Any) -> None:
    assert v not in env  # 단일 할당
    env[v] = val

  map(write, jaxpr.in_binders, args)
  for eqn in jaxpr.eqns:
    in_vals = map(read, eqn.inputs)
    outs = bind(eqn.primitive, *in_vals, **eqn.params)
    map(write, eqn.out_binders, outs)
  return map(read, jaxpr.outs)

def jaxpr_as_fun(jaxpr: Jaxpr):
  return lambda *args: eval_jaxpr(jaxpr, args)
```

인터프리터 안에서 `bind`를 사용하므로 이 인터프리터 자체도 트레이싱할 수 있습니다.

+++

### 트레이싱으로 jaxpr 만들기

이제 jaxpr을 자료 구조로 갖추었으니, Python 코드를 트레이싱해서 jaxpr을 만드는 방법이 필요합니다. jaxpr로 트레이싱하는 방식에는 일반적으로 두 가지가 있는데, `jit`이 그중 하나를, `vjp`가 다른 하나를 사용합니다. 먼저 `jit`에서 사용하는 방식부터 살펴봅시다. `lax.cond`, `lax.while_loop`, `lax.scan` 같은 제어 흐름 프리미티브도 이 방식을 사용합니다.

```{code-cell}
def split_list(lst: list[Any], n: int) -> tuple[list[Any], list[Any]]:
  assert 0 <= n <= len(lst)
  return lst[:n], lst[n:]

def partition_list(bs: list[bool], l: list[Any]) -> tuple[list[Any], list[Any]]:
  assert len(bs) == len(l)
  lists = lst1, lst2 = [], []
  for b, x in zip(bs, l):
    lists[b].append(x)
  return lst1, lst2
```

```{code-cell}
# 참고: JAX에서 이에 해당하는 클래스의 이름은 'DynamicJaxprTracer'입니다
class JaxprTracer(Tracer):
  __slots__ = ['aval']
  aval: ShapedArray

  def __init__(self, trace, aval):
    self._trace = trace
    self.aval = aval

# 참고: JAX에서 이에 해당하는 클래스의 이름은 'DynamicJaxprTrace'입니다
class JaxprTrace(Trace):
  def new_arg(self, aval: ShapedArray) -> JaxprTracer:
    aval = raise_to_shaped(aval)
    tracer = self.builder.new_tracer(self, aval)
    self.builder.tracer_to_var[id(tracer)] = Var(aval)
    return tracer

  def get_or_make_const_tracer(self, val: Any) -> JaxprTracer:
    tracer = self.builder.const_tracers.get(id(val))
    if tracer is None:
      tracer = self.builder.new_tracer(self, raise_to_shaped(get_aval(val)))
      self.builder.add_const(tracer, val)
    return tracer
  pure = lift = get_or_make_const_tracer

  def process_primitive(self, primitive, tracers, params):
    avals_in = [t.aval for t in tracers]
    avals_out = abstract_eval_rules[primitive](*avals_in, **params)
    out_tracers = [self.builder.new_tracer(self, a) for a in avals_out]
    inputs = [self.builder.getvar(t) for t in tracers]
    outvars = [self.builder.add_var(t) for t in out_tracers]
    self.builder.add_eqn(JaxprEqn(primitive, inputs, params, outvars))
    return out_tracers

  @property
  def builder(self):
    return self.main.global_data

# 참고: JAX에서는 대신 Primitive 인스턴스에 추상 평가 규칙을 붙입니다
abstract_eval_rules = {}
```

인터프리터 전역 데이터로 빌더 객체를 둔다는 점에 주목하세요. 빌더는 jaxpr을 쌓아 가면서 변수, 상수, eqn을 관리합니다.

```{code-cell}
class JaxprBuilder:
  eqns: list[JaxprEqn]
  tracer_to_var: dict[int, Var]
  const_tracers: dict[int, JaxprTracer]
  constvals: dict[Var, Any]
  tracers: list[JaxprTracer]

  def __init__(self):
    self.eqns = []
    self.tracer_to_var = {}
    self.const_tracers = {}
    self.constvals = {}
    self.tracers = []

  def new_tracer(self, trace: JaxprTrace, aval: ShapedArray) -> JaxprTracer:
    tracer = JaxprTracer(trace, aval)
    self.tracers.append(tracer)
    return tracer

  def add_eqn(self, eqn: JaxprEqn) -> None:
    self.eqns.append(eqn)

  def add_var(self, tracer: JaxprTracer) -> Var:
    assert id(tracer) not in self.tracer_to_var
    var = self.tracer_to_var[id(tracer)] = Var(tracer.aval)
    return var

  def getvar(self, tracer: JaxprTracer) -> Var:
    var = self.tracer_to_var.get(id(tracer))
    assert var is not None
    return var

  def add_const(self, tracer: JaxprTracer, val: Any) -> Var:
    var = self.add_var(tracer)
    self.const_tracers[id(val)] = tracer
    self.constvals[var] = val
    return var

  def build(self, in_tracers: list[JaxprTracer], out_tracers: list[JaxprTracer]
            ) -> tuple[Jaxpr, list[Any]]:
    constvars, constvals = unzip2(self.constvals.items())
    t2v = lambda t: self.tracer_to_var[id(t)]
    in_binders = constvars + [t2v(t) for t in in_tracers]
    out_vars = [t2v(t) for t in out_tracers]
    jaxpr = Jaxpr(in_binders, self.eqns, out_vars)
    typecheck_jaxpr(jaxpr)
    jaxpr, constvals = _inline_literals(jaxpr, constvals)
    return jaxpr, constvals
```

```{code-cell}
def _inline_literals(jaxpr: Jaxpr, consts: list[Any]) -> tuple[Jaxpr, list[Any]]:
  const_binders, other_binders = split_list(jaxpr.in_binders, len(consts))
  scalars = [type(x) in jax_types and not get_aval(x).shape for x in consts]
  new_const_binders, lit_binders = partition_list(scalars, const_binders)
  new_consts, lit_vals = partition_list(scalars, consts)
  literals = dict(zip(lit_binders, map(Lit, lit_vals)))
  new_eqns = [JaxprEqn(eqn.primitive, [literals.get(x, x) for x in eqn.inputs],
                       eqn.params, eqn.out_binders) for eqn in jaxpr.eqns]
  new_outs = [literals.get(x, x) for x in jaxpr.outs]
  new_jaxpr = Jaxpr(new_const_binders + other_binders, new_eqns, new_outs)
  typecheck_jaxpr(new_jaxpr)
  return new_jaxpr, new_consts
```

`JaxprTrace.process_primitive`에 필요한 규칙은 본질적으로 프리미티브 적용에 대한 타입 규칙입니다. 프리미티브, 그 매개변수, 입력의 타입이 주어지면 규칙은 출력의 타입을 만들어야 하고, 이 타입은 출력 `JaxprTracer`에 함께 담깁니다. 추상 평가(abstract evaluation) 규칙은 더 일반적일 수 있지만 같은 목적으로 사용할 수 있습니다(추상 평가 규칙은 ConcreteArray 입력을 받아야 하고, 가능한 출력 집합의 상한만 반환하면 되므로 ConcreteArray 출력을 만들 수도 있습니다). 이 추상 평가 규칙은 jaxpr을 만드는 다른 트레이스 메커니즘에서도 재사용할 것이며, 그곳에서는 이런 추가적인 일반성이 유용할 수 있습니다.

```{code-cell}
def binop_abstract_eval(x: ShapedArray, y: ShapedArray) -> list[ShapedArray]:
  if not isinstance(x, ShapedArray) or not isinstance(y, ShapedArray):
    raise TypeError
  if raise_to_shaped(x) != raise_to_shaped(y): raise TypeError
  return [ShapedArray(x.shape, x.dtype)]

abstract_eval_rules[add_p] = binop_abstract_eval
abstract_eval_rules[mul_p] = binop_abstract_eval

def compare_abstract_eval(x: ShapedArray, y: ShapedArray) -> list[ShapedArray]:
  if not isinstance(x, ShapedArray) or not isinstance(y, ShapedArray):
    raise TypeError
  if x.shape != y.shape: raise TypeError
  return [ShapedArray(x.shape, np.dtype('bool'))]
abstract_eval_rules[greater_p] = compare_abstract_eval
abstract_eval_rules[less_p] = compare_abstract_eval

def vectorized_unop_abstract_eval(x: ShapedArray) -> list[ShapedArray]:
  return [ShapedArray(x.shape, x.dtype)]

abstract_eval_rules[sin_p] = vectorized_unop_abstract_eval
abstract_eval_rules[cos_p] = vectorized_unop_abstract_eval
abstract_eval_rules[neg_p] = vectorized_unop_abstract_eval

def reduce_sum_abstract_eval(x: ShapedArray, *, axis: tuple[int, ...]
                             ) -> list[ShapedArray]:
  axis_ = set(axis)
  new_shape = [d for i, d in enumerate(x.shape) if i not in axis_]
  return [ShapedArray(tuple(new_shape), x.dtype)]
abstract_eval_rules[reduce_sum_p] = reduce_sum_abstract_eval

def broadcast_abstract_eval(x: ShapedArray, *, shape: Sequence[int],
                            axes: Sequence[int]) -> list[ShapedArray]:
  return [ShapedArray(tuple(shape), x.dtype)]
abstract_eval_rules[broadcast_p] = broadcast_abstract_eval
```

jaxpr 구현을 확인하기 위해 `make_jaxpr` 변환과 보기 좋게 출력하는 함수(pretty-printer)를 추가합니다:

```{code-cell}
from functools import lru_cache

@lru_cache  # ShapedArray는 해시 가능
def make_jaxpr_v1(f, *avals_in):
  avals_in, in_tree = tree_flatten(avals_in)
  f, out_tree = flatten_fun(f, in_tree)

  builder = JaxprBuilder()
  with new_main(JaxprTrace, builder) as main:
    trace = JaxprTrace(main)
    tracers_in = [trace.new_arg(aval) for aval in avals_in]
    outs = f(*tracers_in)
    tracers_out = [full_raise(trace, out) for out in outs]
    jaxpr, consts = builder.build(tracers_in, tracers_out)
  return jaxpr, consts, out_tree()
```

```{code-cell}
:tags: [hide-input]

from collections import defaultdict
import string

class PPrint:
  lines: list[tuple[int, str]]

  def __init__(self, lines):
    self.lines = lines

  def indent(self, indent: int) -> 'PPrint':
    return PPrint([(indent + orig_indent, s) for orig_indent, s in self.lines])

  def __add__(self, rhs: 'PPrint') -> 'PPrint':
    return PPrint(self.lines + rhs.lines)

  def __rshift__(self, rhs: 'PPrint') -> 'PPrint':
    if not rhs.lines: return self
    if not self.lines: return rhs
    indent, s = self.lines[-1]
    indented_block = rhs.indent(indent + len(s))
    common_line = s + ' ' * rhs.lines[0][0] + rhs.lines[0][1]
    return PPrint(self.lines[:-1]
                  + [(indent, common_line)]
                  + indented_block.lines[1:])

  def __str__(self) -> str:
    return '\n'.join(' ' * indent + s for indent, s in self.lines)

def pp(s: Any) -> PPrint:
  return PPrint([(0, line) for line in str(s).splitlines()])

def vcat(ps: list[PPrint]) -> PPrint:
  return sum(ps, pp(''))

def pp_jaxpr(jaxpr: Jaxpr) -> PPrint:
  namegen = (''.join(s) for r in it.count(1)
             for s in it.permutations(string.ascii_lowercase, r))
  names = defaultdict(lambda: next(namegen))
  in_binders = ', '.join(var_str(names, x) for x in jaxpr.in_binders)
  eqns = vcat([pp_eqn(names, e) for e in jaxpr.eqns])
  outs = ', '.join(names[v] if isinstance(v, Var) else str(v.val)
                   for v in jaxpr.outs)
  return (pp(f'{{ lambda {in_binders} .') +
          ((pp('let ') >> eqns) + pp(f'in ( {outs} ) }}')).indent(2))

def var_str(names: defaultdict[Var, str], v: Var) -> str:
  return f'{names[v]}:{v.aval.str_short()}'

def pp_eqn(names: defaultdict[Var, str], eqn: JaxprEqn) -> PPrint:
  rule = pp_rules.get(eqn.primitive)
  if rule:
    return rule(names, eqn)
  else:
    lhs = pp(' '.join(var_str(names, v) for v in eqn.out_binders))
    rhs = (pp(eqn.primitive.name) >> pp_params(eqn.params) >>
           pp(' '.join(names[x] if isinstance(x, Var) else str(x.val)
                       for x in eqn.inputs)))
    return lhs >> pp(' = ') >> rhs

def pp_params(params: dict[str, Any]) -> PPrint:
  items = sorted(params.items())
  if items:
    return pp(' [ ') >> vcat([pp(f'{k}={v}') for k, v in items]) >> pp(' ] ')
  else:
    return pp(' ')

Jaxpr.__repr__ = lambda self: str(pp_jaxpr(self))
pp_rules: dict[Primitive, Callable[..., PPrint]] = {}
```

```{code-cell}
jaxpr, consts, _ = make_jaxpr_v1(lambda x: 2. * x, raise_to_shaped(get_aval(3.)))
print(jaxpr)
print(typecheck_jaxpr(jaxpr))
```

하지만 여기에는 한계가 있습니다. `find_top_trace`가 데이터 의존성에 따라 동작하기 때문에, `make_jaxpr_v1`은 주어진 Python 호출 가능 객체가 수행하는 프리미티브 연산을 모두 스테이징하지 못합니다. 예를 들면 다음과 같습니다:

```{code-cell}
jaxpr, consts, _ = make_jaxpr_v1(lambda: mul(2., 2.))
print(jaxpr)
```

이것이 바로 [omnistaging](https://github.com/jax-ml/jax/pull/3370)이 해결한 문제입니다. `bind`의 입력이 대응하는 `JaxprTracer` 인스턴스에 박싱되어 있는지와 관계없이, `make_jaxpr`이 시작한 `JaxprTrace`가 항상 적용되도록 하고 싶습니다. 1부에서 정의한 전역 변수 `dynamic_trace`를 사용하면 됩니다:

```{code-cell}
@contextmanager
def new_dynamic(main: MainTrace):
  global dynamic_trace
  prev_dynamic_trace, dynamic_trace = dynamic_trace, main
  try:
    yield
  finally:
    dynamic_trace = prev_dynamic_trace

@lru_cache
def make_jaxpr(f: Callable, *avals_in: ShapedArray,
               ) -> tuple[Jaxpr, list[Any], PyTreeDef]:
  avals_in, in_tree = tree_flatten(avals_in)
  f, out_tree = flatten_fun(f, in_tree)

  builder = JaxprBuilder()
  with new_main(JaxprTrace, builder) as main:
    with new_dynamic(main):
      trace = JaxprTrace(main)
      tracers_in = [trace.new_arg(aval) for aval in avals_in]
      outs = f(*tracers_in)
      tracers_out = [full_raise(trace, out) for out in outs]
      jaxpr, consts = builder.build(tracers_in, tracers_out)
  return jaxpr, consts, out_tree()

jaxpr, consts, _ = make_jaxpr(lambda: mul(2., 2.))
print(jaxpr)
```

`dynamic_trace`를 이렇게 사용하는 것은 현재 인터프리터 스택을 치워 두고 `JaxprTrace`가 맨 아래에 있는 새 스택을 시작하는 것과 개념적으로 같습니다. 즉, (`JaxprTrace.process_primitive`가 `bind`를 호출하지 않으므로) 스택에서 `dynamic_trace`보다 아래에 있는 인터프리터는 적용되지 않습니다. 다만 jaxpr로 트레이싱되는 Python 호출 가능 객체가 그 안에서 변환을 사용하면, 그 변환은 인터프리터 스택에서 `JaxprTrace` 위에 푸시될 수 있습니다. 하지만 인터프리터 스택을 임시로 치워 두면 시스템 상태가 쪼개집니다. `dynamic_trace` 태그를 사용하면 시스템 상태를 더 단순하게 유지하면서 같은 목표를 달성할 수 있습니다.

+++

Jaxpr은 이것으로 끝입니다! 이제 jaxpr을 손에 넣었으니 JAX의 나머지 주요 기능을 구현할 수 있습니다.

+++

## 3부: 단순화한 `jit`

`jit`은 Python 호출 가능 객체를 인자로 받는다는 점에서 변환과 비슷한 API를 가지고 있지만, 내부적으로는 변환이라기보다 고차 프리미티브(higher-order primitive)입니다. 함수를 매개변수로 받는 프리미티브를 *고차* 프리미티브라고 합니다.

+++

### 즉석("final style") 처리와 스테이징("initial style") 처리

고차 프리미티브를 처리하는 방법은 두 가지입니다. 각각 다른 트레이싱 방식이 필요하고 장단점도 다릅니다:
1. **즉석 처리: `bind`가 Python 호출 가능 객체를 인자로 받습니다.** jaxpr을 만드는 일을 가능한 한 늦게, 즉 인터프리터 스택 맨 아래의 마지막 인터프리터를 실행할 때까지 미룹니다. 그러면 인터프리터 스택의 맨 아래에 `JaxprTrace`를 바꿔 끼워, 모든 프리미티브 연산을 실행하지 않고 스테이징할 수 있습니다. 이 방식에서는 평소처럼 Python 호출 가능 객체를 실행하면서 스택의 변환이 적용됩니다. 구현하기가 매우 까다로울 수 있지만, 고차 프리미티브가 인자의 추상화 수준을 높이지 않아도 되고 따라서 데이터에 의존하는 Python 제어 흐름을 허용하므로 가능한 한 가장 일반적입니다. 이 방식을, 지금까지 사용해 온 트레이싱 시점에 처리하는 "final-style 변환"을 활용하는 "final-style 고차 프리미티브"를 사용한다고 말합니다.
2. **스테이징 처리: `bind`가 jaxpr을 인자로 받습니다.** `bind`를 호출하기 전에 프리미티브 래퍼에서 `make_jaxpr`로 미리 jaxpr을 만들면, Python 호출 가능 객체는 더 이상 신경 쓸 필요가 없습니다. 이 경우 `make_jaxpr`은 자신의 `JaxprTrace`를 인터프리터 스택 맨 위에 놓으며, 클로저로 캡처된 Tracer를 통해 들어올 수 있는 스택 아래쪽의 변환은 Python 호출 가능 객체를 트레이싱하는 동안 적용되지 않습니다. (Python 호출 가능 객체 안에서 적용되는 변환은 평소처럼 적용되며, 스택에서 JaxprTrace 위에 추가됩니다.) 대신 스택 아래쪽의 변환은 나중에 호출 프리미티브에 적용되고, 그러면 호출 프리미티브의 규칙이 jaxpr 자체를 변환해야 합니다. 미리 jaxpr로 트레이싱하므로 이 방식은 데이터에 의존하는 Python 제어 흐름을 지원할 수 없지만, 구현하기는 더 간단합니다. 이런 종류의 고차 프리미티브를 "initial-style 고차 프리미티브"라고 하고, 그 jaxpr을 처리하는 변환 규칙을 "initial-style 변환 규칙"이라고 합니다.

`jit`에는 후자의 방식이 맞습니다. `jit`의 목적은 XLA가 실행하도록 계산을 Python 밖으로 스테이징하는 것이므로, 사용자가 제공한 Python 호출 가능 객체에서 데이터에 의존하는 Python 제어 흐름을 지원할 필요가 없기 때문입니다. (반면 `custom_jvp`는 데이터에 의존하는 Python 제어 흐름을 지원하고 싶은 고차 프리미티브입니다.)

역사적으로 "initial-style"과 "final-style"이라는 용어는 [typed tagless final interpreters](http://okmij.org/ftp/tagless-final/index.html) 논문을 읽고, 농담 삼아 JAX를 "untyped tagful final interpreters"의 구현이라고 부르면서 쓰기 시작했습니다. 이 용어에 담긴 깊은 의미를 이어받았다고 (또는 이해한다고) 주장하지는 않습니다. "initial style"은 "AST를 만든 다음 변환한다"는 뜻으로, "final style"은 "트레이싱하면서 변환한다"는 뜻으로 느슨하게 사용합니다. 부정확하지만 입에 붙어 버린 전문 용어일 뿐입니다.

+++

initial-style 방식을 사용하면 사용자가 직접 쓰는 `jit` 래퍼는 다음과 같습니다:

```{code-cell}
def jit(f):
  def f_jitted(*args):
    avals_in = [raise_to_shaped(get_aval(x)) for x in args]
    jaxpr, consts, out_tree = make_jaxpr(f, *avals_in)
    outs = bind(xla_call_p, *consts, *args, jaxpr=jaxpr, num_consts=len(consts))
    return tree_unflatten(out_tree, outs)
  return f_jitted

xla_call_p = Primitive('xla_call')
```

새 프리미티브를 만들 때마다 평가 규칙을 비롯한 변환 규칙을 부여해야 합니다. `xla_call` 프리미티브의 적용을 평가할 때는 계산을 XLA로 스테이징하고자 합니다. 이를 위해 jaxpr을 XLA HLO 프로그램으로 변환하고, 인자 값을 XLA 장치로 전송하고, XLA 프로그램을 실행하고, 결과를 다시 가져옵니다. XLA HLO 컴파일 결과는 캐시하여, `jit`된 함수마다 인자의 형태와 dtype 시그니처별로 한 번만 컴파일하게 합니다.

먼저 유틸리티가 몇 개 필요합니다.

```{code-cell}
class IDHashable:
  val: Any

  def __init__(self, val):
    self.val = val

  def __hash__(self) -> int:
    return id(self.val)

  def __eq__(self, other):
    return type(other) is IDHashable and id(self.val) == id(other.val)
```

다음으로 `xla_call`의 평가 규칙을 정의합니다:

```{code-cell}
import io
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import func
from jax.extend.mlir.dialects import stablehlo as hlo
from jax._src import xla_bridge as xb
from jax._src.lib import jax_mlir_ext
from jax._src.lib import xla_client as xc

_dialects_registry = ir.DialectRegistry()
jax_mlir_ext.register_dialects(_dialects_registry, register_pipelines=False)

class MlirContext(NamedTuple):
  module: ir.Module
  symbol_table: ir.SymbolTable

def xla_call_impl(*args, jaxpr: Jaxpr, num_consts: int):
  consts, args = args[:num_consts], args[num_consts:]
  hashable_consts = tuple(map(IDHashable, consts))
  execute = xla_callable(IDHashable(jaxpr), hashable_consts)
  return execute(*args)
impl_rules[xla_call_p] = xla_call_impl

@lru_cache
def xla_callable(hashable_jaxpr: IDHashable,
                 hashable_consts: tuple[IDHashable, ...]):
  jaxpr: Jaxpr = hashable_jaxpr.val
  typecheck_jaxpr(jaxpr)
  consts = [x.val for x in hashable_consts]
  in_avals = [v.aval for v in jaxpr.in_binders[len(consts):]]

  with ir.Context() as ctx, ir.Location.unknown(ctx):
    ctx.append_dialect_registry(_dialects_registry)
    ctx.load_all_available_dialects()
    hlo.register_dialect(ctx)
    m = ir.Module.create()
    c = MlirContext(m, ir.SymbolTable(m.operation))

    with ir.InsertionPoint(c.module.body):
      @func.func(*(aval_to_ir_type(aval) for aval in in_avals))
      def main(*params):
        return jaxpr_subcomp(c, jaxpr, _hlo_consts(consts) + params)

  output = io.StringIO()
  c.module.operation.print(file=output)
  backend = xb.get_backend(None)
  compiled = backend.compile_and_load(output.getvalue(), backend.devices()[:1])
  return partial(execute_compiled, compiled, [v.aval for v in jaxpr.outs])

def _mlir_dtype(dtype: np.dtype) -> ir.Type:
  if np.issubdtype(dtype, np.signedinteger):
    return ir.IntegerType.get_signless(np.iinfo(dtype).bits)
  elif dtype == np.float32:
    return ir.F32Type.get()
  elif dtype == np.float64:
    return ir.F64Type.get()
  else:
    raise NotImplementedError("MLIR conversion not implemented for ", dtype)

def aval_to_ir_type(aval: ShapedArray) -> ir.Type:
  return ir.RankedTensorType.get(aval.shape, _mlir_dtype(aval.dtype))

def _hlo_const(x: Any) -> ir.Value:
  a = np.asarray(x)
  if a.dtype == np.bool_:
    return hlo.constant(ir.DenseElementsAttr.get(
      np.array(a, np.bool_), type=ir.IntegerType.get_signless(1),
      shape=a.shape))
  else:
    return hlo.constant(ir.DenseElementsAttr.get(a))

def _hlo_consts(consts: list[Any]) -> list[ir.Value]:
  unique_consts = {id(cnst): cnst for cnst in consts}
  ir_consts = {id_: _hlo_const(cnst) for id_, cnst in unique_consts.items()}
  return tuple(ir_consts[id(cnst)] for cnst in consts)
```

핵심 동작은 `xla_callable`에 있습니다. 이 함수는 `jaxpr_subcomp`를 사용해 jaxpr을 XLA HLO 프로그램으로 컴파일한 다음, 컴파일된 프로그램을 실행하는 호출 가능 객체를 반환합니다:

```{code-cell}
def jaxpr_subcomp(c: MlirContext, jaxpr: Jaxpr, args: list[ir.Value]) -> list[ir.Value]:
  env: dict[Var, ir.Value] = {}

  def read(x: Atom) -> ir.Value:
    return env[x] if type(x) is Var else _hlo_const(np.asarray(x.val))

  def write(v: Var, val: ir.Value) -> None:
    env[v] = val

  map(write, jaxpr.in_binders, args)
  for eqn in jaxpr.eqns:
    in_avals = [x.aval for x in eqn.inputs]
    in_vals = map(read, eqn.inputs)
    out_avals = [x.aval for x in eqn.out_binders]
    rule = hlo_translations[eqn.primitive]
    assert all(isinstance(v, ir.Value) for v in in_vals), in_vals
    out_vals = rule(c, in_avals, out_avals, in_vals, **eqn.params)
    assert all(isinstance(v, ir.Value) for v in out_vals), out_vals
    map(write, eqn.out_binders, out_vals), out_vals
  return map(read, jaxpr.outs)

def execute_compiled(compiled, out_avals, *args):
  input_bufs = [input_handlers[type(x)](x) for x in args]
  out_bufs = compiled.execute(input_bufs)
  return [handle_result(aval, buf) for aval, buf in zip(out_avals, out_bufs)]

def default_input_handler(x):
  device = xb.get_backend(None).devices()[0]
  return xc.batched_device_put(get_aval(x),
                               xc.GSPMDSharding((device,), xc.OpSharding()),
                               [x], [device], True, enable_x64=True)

input_handlers = {ty: default_input_handler for ty in
                  [bool, int, float, np.ndarray, np.float64, np.float32]}

def handle_result(aval: ShapedArray, buf):
  del aval  # 지금은 사용하지 않음
  return np.asarray(buf)

hlo_translations = {}
```

`jaxpr_subcomp`가 단순한 인터프리터의 구조를 갖는다는 점에 주목하세요. 이는 흔한 패턴입니다. jaxpr은 보통 인터프리터로 처리합니다. 그리고 여느 인터프리터처럼 프리미티브마다 해석 규칙이 필요합니다:

```{code-cell}
def direct_translation(op, c, in_avals, out_avals, in_vals):
  del c, in_avals, out_avals
  return [op(*in_vals)]

hlo_translations[add_p] = partial(direct_translation, hlo.add)
hlo_translations[mul_p] = partial(direct_translation, hlo.multiply)
hlo_translations[neg_p] = partial(direct_translation, hlo.negate)
hlo_translations[sin_p] = partial(direct_translation, hlo.sine)
hlo_translations[cos_p] = partial(direct_translation, hlo.cosine)

def compare_translation(op, c, in_avals, out_avals, in_vals):
  del c, out_avals
  return [hlo.compare(*in_vals, hlo.ComparisonDirectionAttr.get(op))]

hlo_translations[greater_p] = partial(compare_translation, "GT")
hlo_translations[less_p] = partial(compare_translation, "LT")

def reduce_sum_translation(c, in_avals, out_avals, in_vals, *, axis):
  del c
  (x_aval,), (out_aval,), (x,) = in_avals, out_avals, in_vals
  op = hlo.ReduceOp(
    [aval_to_ir_type(out_aval)], [x], [_hlo_const(np.array(0, x_aval.dtype))],
    axis)
  scalar_type = aval_to_ir_type(ShapedArray((), x_aval.dtype))
  reducer_region = op.body.blocks.append(scalar_type, scalar_type)
  with ir.InsertionPoint(reducer_region):
    hlo.return_([hlo.add(*reducer_region.arguments)])
  return op.results

hlo_translations[reduce_sum_p] = reduce_sum_translation

def broadcast_translation(c, in_avals, out_avals, in_vals, *, shape, axes):
  del c
  (x,), (out_aval,) = in_vals, out_avals
  dims_complement = [i for i in range(len(shape)) if i not in axes]
  return [hlo.broadcast_in_dim(aval_to_ir_type(out_aval), x, dims_complement)]
hlo_translations[broadcast_p] = broadcast_translation
```

이것으로 이제 `jit`을 사용해 XLA로 프로그램을 스테이징하고, 컴파일하고, 실행할 수 있습니다!

```{code-cell}
@jit
def f(x, y):
  print('tracing!')
  return sin(x) * cos(y)
```

```{code-cell}
z = f(3., 4.)  # 처음에는 'tracing!'이 출력됩니다
print(z)
```

```{code-cell}
z = f(4., 5.)  # 'tracing!'이 출력되지 않습니다. 컴파일 캐시 적중!
print(z)
```

```{code-cell}
@jit
def f(x):
  return reduce_sum(x, axis=0)

print(f(np.array([1., 2., 3.])))
```

```{code-cell}
def f(x):
  y = sin(x) * 2.
  z = - y + x
  return z

def deriv(f):
  return lambda x: jvp(f, (x,), (1.,))[1]

print(    deriv(deriv(f))(3.))
print(jit(deriv(deriv(f)))(3.))
```

먼저 jaxpr로 트레이싱한 다음 jaxpr을 XLA HLO로 로우어링(lowering)하도록 `jit`을 구현하는 대신, jaxpr 단계를 건너뛰고 트레이싱하면서 바로 HLO로 로우어링할 수도 있지 않았을까 싶을 수 있습니다. 즉, 프리미티브를 바인딩할 때마다 XLA HLO 그래프에 점진적으로 추가하는 `Trace`와 `Tracer`로 `jit`을 구현할 수도 있었을 것 같습니다. 지금으로서는 맞는 말이지만, 컴파일된 SPMD 계산을 도입하면 불가능해집니다. 그때는 프로그램을 컴파일하기 전에 필요한 복제본(replica)의 수를 알아야 하기 때문입니다.

+++

아직 `xla_call_p`에는 평가 규칙 외의 변환 규칙을 정의하지 않았습니다. 즉, 아직 `vmap`-of-`jit`이나 `jvp`-of-`jit`은 물론 `jit`-of-`jit`조차 할 수 없습니다. `jit`은 "최상위 수준"에 있어야만 합니다. 이 문제를 해결합시다!

```{code-cell}
def xla_call_jvp_rule(primals, tangents, *, jaxpr, num_consts):
  del num_consts  # 사용하지 않음
  new_jaxpr, new_consts = jvp_jaxpr(jaxpr)
  outs = bind(xla_call_p, *new_consts, *primals, *tangents, jaxpr=new_jaxpr,
              num_consts=len(new_consts))
  n = len(outs) // 2
  primals_out, tangents_out = outs[:n], outs[n:]
  return primals_out, tangents_out
jvp_rules[xla_call_p] = xla_call_jvp_rule

@lru_cache
def jvp_jaxpr(jaxpr: Jaxpr) -> tuple[Jaxpr, list[Any]]:
  def jvp_traceable(*primals_and_tangents):
    n = len(primals_and_tangents) // 2
    primals, tangents = primals_and_tangents[:n], primals_and_tangents[n:]
    return jvp(jaxpr_as_fun(jaxpr), primals, tangents)

  in_avals = [v.aval for v in jaxpr.in_binders]
  new_jaxpr, new_consts, _ = make_jaxpr(jvp_traceable, *in_avals, *in_avals)
  return new_jaxpr, new_consts
```

```{code-cell}
def xla_call_vmap_rule(axis_size, vals_in, dims_in, *, jaxpr, num_consts):
  del num_consts  # 사용하지 않음
  new_jaxpr, new_consts = vmap_jaxpr(jaxpr, axis_size, tuple(dims_in))
  outs = bind(xla_call_p, *new_consts, *vals_in, jaxpr=new_jaxpr,
              num_consts=len(new_consts))
  return outs, [0] * len(outs)
vmap_rules[xla_call_p] = xla_call_vmap_rule

@lru_cache
def vmap_jaxpr(jaxpr: Jaxpr, axis_size: int, bdims_in: tuple[BatchAxis, ...]
               ) -> tuple[Jaxpr, list[Any]]:
  vmap_traceable = vmap(jaxpr_as_fun(jaxpr), tuple(bdims_in))
  in_avals = [unmapped_aval(axis_size, d, v.aval)
              for v, d in zip(jaxpr.in_binders, bdims_in)]
  new_jaxpr, new_consts, _ = make_jaxpr(vmap_traceable, *in_avals)
  return new_jaxpr, new_consts

def unmapped_aval(axis_size: int, batch_dim: BatchAxis, aval: ShapedArray
                  ) -> ShapedArray:
  if batch_dim is not_mapped:
    return aval
  else:
    shape = list(aval.shape)
    shape.insert(batch_dim, axis_size)
    return ShapedArray(tuple(shape), aval.dtype)
```

```{code-cell}
def xla_call_abstract_eval_rule(*in_types, jaxpr, num_consts):
  del num_consts  # 사용하지 않음
  jaxpr_type = typecheck_jaxpr(jaxpr)
  if not all(t1 == t2 for t1, t2 in zip(jaxpr_type.in_types, in_types)):
    raise TypeError
  return jaxpr_type.out_types
abstract_eval_rules[xla_call_p] = xla_call_abstract_eval_rule

def xla_call_translation(c, in_avals, out_avals, in_vals, *, jaxpr, num_consts):
  del num_consts, out_avals
  # jaxpr_subcomp를 직접 호출하면 인라인됩니다. 대신 Call HLO를 생성합니다.
  with ir.InsertionPoint(c.module.body):
    @func.func(*(aval_to_ir_type(aval) for aval in in_avals))
    def inner_xla_call(*params):
      return jaxpr_subcomp(c, jaxpr, params)
    c.symbol_table.insert(inner_xla_call.func_op)
  return func.CallOp(inner_xla_call.func_op, in_vals).results
hlo_translations[xla_call_p] = xla_call_translation
```

```{code-cell}
@jit
def f(x):
  print('tracing!')
  y = sin(x) * 2.
  z = - y + x
  return z

x, xdot = 3., 1.
y, ydot = jvp(f, (x,), (xdot,))
print(y)
print(ydot)
```

```{code-cell}
y, ydot = jvp(f, (x,), (xdot,))  # 'tracing!'이 출력되지 않음
```

```{code-cell}
ys = vmap(f, (0,))(np.arange(3.))
print(ys)
```

한 가지 빠진 것은 배열을 장치 메모리에 계속 두는 기능입니다. 앞에서 정의한 `handle_result`는 결과를 NumPy 배열로 CPU 메모리에 다시 전송합니다. 하지만 다음 연산을 위해 곧바로 다시 보내야 할 결과라면 애초에 전송하지 않는 편이 나을 때가 많습니다. XLA 버퍼를 감싸면서 그 밖에는 `numpy.ndarray`처럼 동작하는(덕 타이핑) `Array` 클래스를 도입하면 됩니다:

```{code-cell}
def handle_result(aval: ShapedArray, buf):  # noqa: F811
  return Array(aval, buf)

class Array:
  buf: Any
  aval: ShapedArray

  def __init__(self, aval, buf):
    self.aval = aval
    self.buf = buf

  dtype = property(lambda self: self.aval.dtype)
  shape = property(lambda self: self.aval.shape)
  ndim  = property(lambda self: self.aval.ndim)

  def __array__(self): return np.asarray(self.buf)
  def __repr__(self):  return repr(np.asarray(self.buf))
  def __str__(self):   return str(np.asarray(self.buf))

  _neg = staticmethod(neg)
  _add = staticmethod(add)
  _radd = staticmethod(add)
  _mul = staticmethod(mul)
  _rmul = staticmethod(mul)
  _gt = staticmethod(greater)
  _lt = staticmethod(less)
input_handlers[Array] = lambda x: x.buf

jax_types.add(Array)
```

```{code-cell}
@jit
def f(x):
  y = sin(x) * 2.
  z = - y + x
  return z

x, xdot = 3., 1.
y, ydot = jvp(f, (x,), (xdot,))
print(y)
print(ydot)
```

```{code-cell}
:tags: [hide-input]

def pprint_xla_call(names: defaultdict[Var, str], eqn: JaxprEqn) -> PPrint:
  lhs = pp(' '.join(var_str(names, v) for v in eqn.out_binders))
  params_without_jaxpr = {k:v for k, v in eqn.params.items() if k != 'jaxpr'}
  rhs = (pp(eqn.primitive.name) >> pp_params(params_without_jaxpr) >>
         pp(' '.join(names[x] if isinstance(x, Var) else str(x.val)
                     for x in eqn.inputs)))
  return vcat([lhs >> pp(' = ') >> rhs,
               pp_jaxpr(eqn.params['jaxpr']).indent(2)])
pp_rules[xla_call_p] = pprint_xla_call
```

## 4부: `linearize`와 `vjp` (그리고 `grad`!)

자동 미분 함수 `linearize`와 `vjp`는 `jvp` 위에 만들어지지만 jaxpr도 사용합니다. 둘 다 계산을 스테이징하거나 미루는 작업이 필요하기 때문입니다.

+++

### `linearize`

`linearize`에서는 `jvp` 계산의 선형 부분을 스테이징하고자 합니다. [Haskell과 비슷한 타입 시그니처](https://wiki.haskell.org/Type_signature)로 나타내면, `jvp : (a -> b) -> (a, T a) -> (b, T b)`일 때 `linearize : (a -> b) -> a -> (b, T a -o T b)`로 씁니다. 여기서 `T a`는 "`a`의 탄젠트 타입"을 뜻하고, 화살표 `->` 대신 쓴 "막대사탕(lollipop)" `-o`는 *선형* 함수를 나타냅니다. `linearize`의 시맨틱도 `jvp`를 사용해 정의합니다. 다음 코드는
```python
y, f_lin = linearize(f, x)
y_dot = f_lin(x_dot)
```
아래 코드와 똑같은 `(y, y_dot)` 결과를 냅니다.
```
y, y_dot = jvp(f, (x,), (x_dot,))
```
이때 `f_lin`을 적용해도 선형화 작업은 전혀 다시 수행하지 않습니다. 미뤄 둔 선형 부분 `f_lin : T a -o T b`는 jaxpr로 표현합니다.

여담이지만(tangentially), 이제 선형 화살표 `-o`가 있으니 `jvp`의 타입을 조금 더 많은 정보를 담아 나타낼 수 있습니다:
```
jvp : (a -> b) -> (UnrestrictedUse a, T a) -o (UnrestrictedUse b, T b)
```
여기서 `UnrestrictedUse`는 첫 번째 원소를 제한 없이(비선형으로) 사용할 수 있는 특별한 쌍임을 나타내기 위해 쓴 것일 뿐입니다. 이 표기는 선형 화살표와 함께, 함수 `jvp f`가 첫 번째 입력은 비선형으로 사용하고 두 번째 입력은 선형으로 사용하여, (비선형으로 사용할 수 있는) 비선형 출력과 선형 출력의 쌍을 만든다는 것을 표현합니다. 이렇게 더 정교한 타입 시그니처에는 `jvp f`의 데이터 의존성이 담겨 있으며, 이는 부분 평가(partial evaluation)에 유용합니다.

JVP에서 `f_lin` jaxpr을 만들려면 부분 평가를 수행해야 합니다. 트레이싱하면서 프라이멀 값은 모두 평가하되 탄젠트 계산은 jaxpr로 스테이징하는 것입니다. 이것이 jaxpr을 만드는 두 번째 방법입니다. `make_jaxpr`과 그 바탕이 되는 `JaxprTrace`/`JaxprTracer` 인터프리터가 모든 프리미티브 bind를 스테이징하려는 것과 달리, 이 두 번째 방법은 탄젠트 입력에 데이터 의존성이 있는 프리미티브 bind만 스테이징합니다.

먼저 유틸리티가 몇 개 필요합니다:

```{code-cell}
def split_half(lst: list[Any]) -> tuple[list[Any], list[Any]]:
  assert not len(lst) % 2
  return split_list(lst, len(lst) // 2)

def merge_lists(which: list[bool], l1: list[Any], l2: list[Any]) -> list[Any]:
  l1, l2 = iter(l1), iter(l2)
  out = [next(l2) if b else next(l1) for b in which]
  assert next(l1, None) is next(l2, None) is None
  return out
```

다음으로 `jvp`와, 곧이어 추가할 일반적인 부분 평가 변환을 결합하여 `linearize`를 작성합니다:

```{code-cell}
def linearize_flat(f, *primals_in):
  pvals_in = ([PartialVal.known(x) for x in primals_in] +
              [PartialVal.unknown(vspace(get_aval(x))) for x in primals_in])
  def f_jvp(*primals_tangents_in):
    primals_out, tangents_out = jvp(f, *split_half(primals_tangents_in))
    return [*primals_out, *tangents_out]
  jaxpr, pvals_out, consts = partial_eval_flat(f_jvp, pvals_in)
  primal_pvals, _ = split_half(pvals_out)
  assert all(pval.is_known for pval in primal_pvals)
  primals_out = [pval.const for pval in primal_pvals]
  f_lin = lambda *tangents: eval_jaxpr(jaxpr, [*consts, *tangents])
  return primals_out, f_lin

def linearize(f, *primals_in):
  primals_in_flat, in_tree = tree_flatten(primals_in)
  f, out_tree = flatten_fun(f, in_tree)
  primals_out_flat, f_lin_flat = linearize_flat(f, *primals_in_flat)
  primals_out = tree_unflatten(out_tree(), primals_out_flat)

  def f_lin(*tangents_in):
    tangents_in_flat, in_tree2 = tree_flatten(tangents_in)
    if in_tree != in_tree2: raise TypeError
    tangents_out_flat = f_lin_flat(*tangents_in_flat)
    return tree_unflatten(out_tree(), tangents_out_flat)

  return primals_out, f_lin

def vspace(aval: ShapedArray) -> ShapedArray:
  return raise_to_shaped(aval)  # TODO 정수를 처리해야 할까?
```

이제 일반적인 부분 평가 변환을 살펴봅시다. 목표는 Python 호출 가능 객체와, 일부는 알려져 있고 일부는 알려지지 않은 입력의 리스트를 받아서 (1) 알려진 입력으로 계산할 수 있는 모든 출력과 (2) Python 호출 가능 객체의 계산 중 나머지 입력을 알아야만 수행할 수 있는 부분을 나타내는 jaxpr을 만드는 것입니다.

이 변환은 타입 시그니처로 요약하기가 까다롭습니다. 입력 함수의 타입 시그니처가 `(a1, a2) -> (b1, b2)`라고 가정합시다. 여기서 `a1`과 `a2`는 각각 알려진 입력과 알려지지 않은 입력을 나타내고, `b1`은 `a1`에만 데이터 의존성이 있는 반면 `b2`는 `a2`에 어느 정도 데이터 의존성이 있습니다. 그러면 다음과 같이 쓸 수 있습니다.

```
partial_eval : ((a1, a2) -> (b1, b2)) -> a1 -> exists r. (b1, r, (r, a2) -> b2)
```

말로 풀어 보면, `a1` 타입인 입력의 값이 주어졌을 때 `partial_eval`은 `b1` 타입의 출력과 함께, 존재 양화된(existentially-quantified) 타입 `r`의 "잔차(residual)" 값을 만듭니다. 잔차는 두 번째 단계에서 계산을 완료하는 데 필요한 중간값을 나타냅니다. 또한 `(r, a2) -> b2` 타입의 함수도 만드는데, 이 함수는 잔차 값과 나머지 입력을 받아 나머지 출력을 만듭니다.

부분 평가는 계산 하나를 두 개로 "분리하는(unzip)" 것이라고 생각하면 좋습니다. 예를 들어 다음 jaxpr을 봅시다:
```
{ lambda a:float64[] .
  let b:float64[] = sin a
      c:float64[] = neg b
  in ( c ) }
```
이 jaxpr의 JVP에 대한 jaxpr은 다음과 같습니다:
```
{ lambda a:float64[] b:float64[] .
  let c:float64[] = sin a
      d:float64[] = cos a
      e:float64[] = mul d b
      f:float64[] = neg c
      g:float64[] = neg e
  in ( f, g ) }
```
첫 번째 입력은 알려져 있고 두 번째 입력은 알려지지 않은 상태에서 이 jaxpr에 부분 평가를 적용한다고 하면, JVP jaxpr이 다음과 같이 프라이멀 jaxpr과 탄젠트 jaxpr로 '분리됩니다':
```
{ lambda a:float64[] .
  let c:float64[] = sin a
      d:float64[] = cos a
      f:float64[] = neg c
  in ( f, d ) }
```
```
{ lambda d:float64[] b:float64[] .
  let e:float64[] = mul d b
      g:float64[] = neg e
  in ( g ) }
```
이 두 번째 jaxpr이 `linearize`에서 원하는 선형 계산을 나타냅니다.

하지만 이 jaxpr 예제와 달리, 알려진 값에 대한 계산은 입력 Python 호출 가능 객체를 평가하는 동안 일어나야 합니다. 즉, 먼저 모든 연산을 Python 밖으로 스테이징하여 함수 `(a1, a2) -> (b1, b2)` 전체의 jaxpr을 만든 다음, 지금 평가할 수 있는 것과 미뤄야 하는 것을 가려내는 방식이 아닙니다. 알려지지 않은 입력에 의존하기 때문에 *반드시* 미뤄야 하는 연산에 대해서만 jaxpr을 만들고 싶습니다. 자동 미분의 맥락에서는 이 특징 덕분에 결국 `grad(lambda x: x**2 if x > 0 else 0.)` 같은 함수를 처리할 수 있게 됩니다. 부분 평가가 프라이멀 계산을 Python 안에 유지하기 때문에 Python 제어 흐름이 동작하는 것입니다. 그 결과 `Trace`와 `Tracer` 하위 클래스는 무엇을 평가할 수 있고 무엇을 jaxpr로 스테이징해야 하는지를 즉석에서 가려내야 합니다.

먼저 알려진 값일 수도 있고 알려지지 않은 값일 수도 있는 값을 나타내는 `PartialVal` 클래스부터 시작합니다:

```{code-cell}
class PartialVal(NamedTuple):
  aval: ShapedArray
  const: Any | None

  @classmethod
  def known(cls, val: Any):
    return PartialVal(get_aval(val), val)

  @classmethod
  def unknown(cls, aval: ShapedArray):
    return PartialVal(aval, None)

  is_known   = property(lambda self: self.const is not None)
  is_unknown = property(lambda self: self.const is     None)
```

부분 평가는 입력을 나타내는 `PartialVal`의 리스트를 받아서, `PartialVal` 출력의 리스트와 미뤄 둔 계산을 나타내는 jaxpr을 반환합니다:

```{code-cell}
def partial_eval_flat(f: Callable, pvals_in: list[PartialVal]
                      ) -> tuple[Jaxpr, list[PartialVal], list[Any]]:
  with new_main(PartialEvalTrace) as main:
    trace = PartialEvalTrace(main)
    tracers_in = [trace.new_arg(pval) for pval in pvals_in]
    outs = f(*tracers_in)
    tracers_out = [full_raise(trace, out) for out in outs]
    pvals_out = [t.pval for t in tracers_out]
    unk_tracers_in  = [t for t in tracers_in  if t.pval.is_unknown]
    unk_tracers_out = [t for t in tracers_out if t.pval.is_unknown]
    jaxpr, consts = tracers_to_jaxpr(unk_tracers_in, unk_tracers_out)
  return jaxpr, pvals_out, consts
```

다음으로 `PartialEvalTrace`와 그 `PartialEvalTracer`를 구현해야 합니다. 이 인터프리터는 데이터 의존성을 추적하면서 즉석에서 jaxpr을 만듭니다. 이를 위해 스테이징된 값을 나타내는 `PartialEvalTracer` 노드와, 어떤 값에서 다른 값을 계산하는 공식을 나타내는 `JaxprRecipe` 노드 사이의 이분 방향 비순환 그래프(bipartite DAG)를 만듭니다. 레시피의 한 종류는 `JaxprEqn`의 프리미티브 적용에 대응하는 `JaxprEqnRecipe`이며, 상수와 람다 바인더를 위한 레시피 타입도 있습니다:

```{code-cell}
from weakref import ref, ReferenceType

class LambdaBindingRecipe(NamedTuple):
  pass

class ConstRecipe(NamedTuple):
  val: Any

class JaxprEqnRecipe(NamedTuple):
  prim: Primitive
  tracers_in: list['PartialEvalTracer']
  params: dict[str, Any]
  avals_out: list[ShapedArray]
  tracer_refs_out: list['ReferenceType[PartialEvalTracer]']

JaxprRecipe = Union[LambdaBindingRecipe, ConstRecipe, JaxprEqnRecipe]
```

```{code-cell}
class PartialEvalTracer(Tracer):
  pval: PartialVal
  recipe: JaxprRecipe | None

  def __init__(self, trace, pval, recipe):
    self._trace = trace
    self.pval = pval
    self.recipe = recipe

  aval = property(lambda self: self.pval.aval)

  def full_lower(self):
    if self.pval.is_known:
      return full_lower(self.pval.const)
    return self
```

`PartialEvalTrace`에는 `JaxprRecipe`와 `PartialEvalTracer`의 그래프를 구성하는 로직이 들어 있습니다. 각 인자는 `LambdaBindingRecipe` 리프 노드에 대응하고, 각 상수는 상수에 대한 참조를 가진 `ConstRecipe` 리프 노드입니다. 그 밖의 트레이서와 레시피는 모두 `process_primitive`에서 나오며, 이 메서드는 `JaxprEqnRecipe`를 가진 트레이서를 만듭니다.

대부분의 프리미티브에서 `process_primitive` 로직은 간단합니다. 모든 입력이 알려져 있으면 알려진 값에 프리미티브를 바인딩하여(Python에서 평가하여) 출력에 대응하는 트레이서를 만들지 않아도 됩니다. 알려지지 않은 입력이 하나라도 있으면 프리미티브 적용을 나타내는 `JaxprEqnRecipe`로 스테이징합니다. 알려지지 않은 출력을 나타내는 트레이서를 만들려면 aval이 필요한데, 이는 추상 평가 규칙에서 얻습니다. (트레이서가 `JaxprEqnRecipe`를 참조하고 `JaxprEqnRecipe`가 트레이서를 참조한다는 점에 주목하세요. `weakref`를 사용해 순환 가비지를 피합니다.)

이 `process_primitive` 로직은 대부분의 프리미티브에 적용되지만, `xla_call_p`는 재귀적으로 처리해야 합니다. 그래서 `partial_eval_rules` 딕셔너리에 특별 규칙을 둡니다.

```{code-cell}
class PartialEvalTrace(Trace):
  def new_arg(self, pval: PartialVal) -> Any:
    return PartialEvalTracer(self, pval, LambdaBindingRecipe())

  def lift(self, val: Any) -> PartialEvalTracer:
    return PartialEvalTracer(self, PartialVal.known(val), None)
  pure = lift

  def instantiate_const(self, tracer: PartialEvalTracer) -> PartialEvalTracer:
    if tracer.pval.is_unknown:
      return tracer
    else:
      pval = PartialVal.unknown(raise_to_shaped(tracer.aval))
      return PartialEvalTracer(self, pval, ConstRecipe(tracer.pval.const))

  def process_primitive(self, primitive, tracers, params):
    if all(t.pval.is_known for t in tracers):
      return bind(primitive, *map(full_lower, tracers), **params)
    rule = partial_eval_rules.get(primitive)
    if rule: return rule(self, tracers, **params)
    tracers_in = [self.instantiate_const(t) for t in tracers]
    avals_in = [t.aval for t in tracers_in]
    avals_out = abstract_eval_rules[primitive](*avals_in, **params)
    tracers_out = [PartialEvalTracer(self, PartialVal.unknown(aval), None)
                   for aval in avals_out]
    eqn = JaxprEqnRecipe(primitive, tracers_in, params, avals_out,
                         map(ref, tracers_out))
    for t in tracers_out: t.recipe = eqn
    return tracers_out

partial_eval_rules = {}
```

이제 `PartialEvalTrace`로 jaxpr의 그래프 표현을 만들 수 있으니, 그래프 표현을 표준 jaxpr로 변환하는 메커니즘이 필요합니다. jaxpr은 그래프의 위상 정렬에 해당합니다.

```{code-cell}
def tracers_to_jaxpr(tracers_in: list[PartialEvalTracer],
                     tracers_out: list[PartialEvalTracer]):
  tracer_to_var: dict[int, Var] = {id(t): Var(raise_to_shaped(t.aval))
                                   for t in tracers_in}
  constvar_to_val: dict[int, Any] = {}
  constid_to_var: dict[int, Var] = {}
  processed_eqns: set[int] = set()
  eqns: list[JaxprEqn] = []
  for t in toposort(tracers_out, tracer_parents):
    if isinstance(t.recipe, LambdaBindingRecipe):
      assert id(t) in set(map(id, tracers_in))
    elif isinstance(t.recipe, ConstRecipe):
      val = t.recipe.val
      var = constid_to_var.get(id(val))
      if var is None:
        aval = raise_to_shaped(get_aval(val))
        var = constid_to_var[id(val)] = Var(aval)
        constvar_to_val[var] = val
      tracer_to_var[id(t)] = var
    elif isinstance(t.recipe, JaxprEqnRecipe):
      if id(t.recipe) not in processed_eqns:
        eqns.append(recipe_to_eqn(tracer_to_var, t.recipe))
        processed_eqns.add(id(t.recipe))
    else:
      raise TypeError(t.recipe)

  constvars, constvals = unzip2(constvar_to_val.items())
  in_binders = constvars + [tracer_to_var[id(t)] for t in tracers_in]
  out_vars = [tracer_to_var[id(t)] for t in tracers_out]
  jaxpr = Jaxpr(in_binders, eqns, out_vars)
  typecheck_jaxpr(jaxpr)
  return jaxpr, constvals

def recipe_to_eqn(tracer_to_var: dict[int, Var], recipe: JaxprEqnRecipe
                  ) -> JaxprEqn:
  inputs = [tracer_to_var[id(t)] for t in recipe.tracers_in]
  out_binders = [Var(aval) for aval in recipe.avals_out]
  for t_ref, var in zip(recipe.tracer_refs_out, out_binders):
    if t_ref() is not None: tracer_to_var[id(t_ref())] = var
  return JaxprEqn(recipe.prim, inputs, recipe.params, out_binders)

def tracer_parents(t: PartialEvalTracer) -> list[PartialEvalTracer]:
  return t.recipe.tracers_in if isinstance(t.recipe, JaxprEqnRecipe) else []
```

```{code-cell}
:tags: [hide-input]

def toposort(out_nodes: list[Any], parents: Callable[[Any], list[Any]]):
  if not out_nodes: return []
  out_nodes = remove_duplicates(out_nodes)

  child_counts = {}
  stack = list(out_nodes)
  while stack:
    node = stack.pop()
    if id(node) in child_counts:
      child_counts[id(node)] += 1
    else:
      child_counts[id(node)] = 1
      stack.extend(parents(node))
  for node in out_nodes:
    child_counts[id(node)] -= 1

  sorted_nodes = []
  childless_nodes = [node for node in out_nodes if not child_counts[id(node)]]
  while childless_nodes:
    node = childless_nodes.pop()
    sorted_nodes.append(node)
    for parent in parents(node):
      if child_counts[id(parent)] == 1:
        childless_nodes.append(parent)
      else:
        child_counts[id(parent)] -= 1

  sorted_nodes = sorted_nodes[::-1]
  check_toposort(sorted_nodes, parents)
  return sorted_nodes

def remove_duplicates(lst):
  seen = set()
  return [x for x in lst if id(x) not in seen and not seen.add(id(x))]

def check_toposort(nodes: list[Any], parents: Callable[[Any], list[Any]]):
  seen = set()
  for node in nodes:
    assert all(id(parent) in seen for parent in parents(node))
    seen.add(id(node))
```

이제 선형화를 할 수 있습니다!

```{code-cell}
y, sin_lin = linearize(sin, 3.)
print(y, sin(3.))
print(sin_lin(1.), cos(3.))
```

`linearize`-of-`jit`을 처리하려면 `xla_call_p`의 부분 평가 규칙도 작성해야 합니다. 트레이서를 관리하는 일을 제외하면, 주된 작업은 jaxpr에 부분 평가를 수행하여 두 개의 jaxpr로 '분리하는' 것입니다.

실제로 작성해야 할 규칙은 두 개입니다. 하나는 트레이싱 시점의 부분 평가를 위한 규칙으로 `xla_call_partial_eval`이라고 부르고, 다른 하나는 jaxpr의 부분 평가를 위한 규칙으로 `xla_call_peval_eqn`이라고 부르겠습니다.

```{code-cell}
def xla_call_partial_eval(trace, tracers, *, jaxpr, num_consts):
  del num_consts  # 사용하지 않음
  in_unknowns = [not t.pval.is_known for t in tracers]
  jaxpr1, jaxpr2, out_unknowns, num_res = partial_eval_jaxpr(jaxpr, in_unknowns)
  known_tracers, unknown_tracers = partition_list(in_unknowns, tracers)
  known_vals = [t.pval.const for t in known_tracers]
  outs1_res = bind(xla_call_p, *known_vals, jaxpr=jaxpr1, num_consts=0)
  outs1, res = split_list(outs1_res, len(jaxpr1.outs) - num_res)
  res_tracers = [trace.instantiate_const(full_raise(trace, x)) for x in res]
  outs2 = [PartialEvalTracer(trace, PartialVal.unknown(v.aval), None)
           for v in jaxpr2.outs]
  eqn = JaxprEqnRecipe(xla_call_p, res_tracers + unknown_tracers,
                       dict(jaxpr=jaxpr2, num_consts=0),
                       [v.aval for v in jaxpr2.outs], map(ref, outs2))
  for t in outs2: t.recipe = eqn
  return merge_lists(out_unknowns, outs1, outs2)
partial_eval_rules[xla_call_p] = xla_call_partial_eval

def partial_eval_jaxpr(jaxpr: Jaxpr, in_unknowns: list[bool],
                       instantiate: list[bool] | None = None,
                       ) -> tuple[Jaxpr, Jaxpr, list[bool], int]:
  env: dict[Var, bool] = {}
  residuals: set[Var] = set()

  def read(x: Atom) -> bool:
    return type(x) is Var and env[x]

  def write(unk: bool, v: Var) -> None:
    env[v] = unk

  def new_res(x: Atom) -> Atom:
    if type(x) is Var: residuals.add(x)
    return x

  eqns1, eqns2 = [], []
  map(write, in_unknowns, jaxpr.in_binders)
  for eqn in jaxpr.eqns:
    unks_in = map(read, eqn.inputs)
    rule = partial_eval_jaxpr_rules.get(eqn.primitive)
    if rule:
      eqn1, eqn2, unks_out, res = rule(unks_in, eqn)
      eqns1.append(eqn1); eqns2.append(eqn2); residuals.update(res)
      map(write, unks_out, eqn.out_binders)
    elif any(unks_in):
      inputs = [v if unk else new_res(v) for unk, v in zip(unks_in, eqn.inputs)]
      eqns2.append(JaxprEqn(eqn.primitive, inputs, eqn.params, eqn.out_binders))
      map(partial(write, True), eqn.out_binders)
    else:
      eqns1.append(eqn)
      map(partial(write, False), eqn.out_binders)
  out_unknowns = map(read, jaxpr.outs)
  if instantiate is not None:
    for v, uk, inst in zip(jaxpr.outs, out_unknowns, instantiate):
      if inst and not uk: new_res(v)
    out_unknowns = map(op.or_, out_unknowns, instantiate)

  residuals, num_res = list(residuals), len(residuals)
  assert all(type(v) is Var for v in residuals), residuals

  ins1, ins2 = partition_list(in_unknowns, jaxpr.in_binders)
  outs1, outs2 = partition_list(out_unknowns, jaxpr.outs)

  jaxpr1 = Jaxpr(ins1, eqns1, outs1 + residuals)
  jaxpr2 = Jaxpr(residuals + ins2, eqns2, outs2)
  typecheck_partial_eval_jaxpr(jaxpr, in_unknowns, out_unknowns, jaxpr1, jaxpr2)

  return jaxpr1, jaxpr2, out_unknowns, num_res

def typecheck_partial_eval_jaxpr(jaxpr, unks_in, unks_out, jaxpr1, jaxpr2):
  jaxprty = typecheck_jaxpr(jaxpr)    # (a1,  a2) -> (b1, b2 )
  jaxpr1ty = typecheck_jaxpr(jaxpr1)  #  a1       -> (b1, res)
  jaxpr2ty = typecheck_jaxpr(jaxpr2)  # (res, a2) -> b2

  a1, a2 = partition_list(unks_in, jaxprty.in_types)
  b1, b2 = partition_list(unks_out, jaxprty.out_types)
  b1_, res = split_list(jaxpr1ty.out_types, len(b1))
  res_, a2_ = split_list(jaxpr2ty.in_types, len(res))
  b2_ = jaxpr2ty.out_types

  if jaxpr1ty.in_types != a1: raise TypeError
  if jaxpr2ty.out_types != b2: raise TypeError
  if b1 != b1_: raise TypeError
  if res != res_: raise TypeError
  if a2 != a2_: raise TypeError
  if b2 != b2_: raise TypeError

partial_eval_jaxpr_rules = {}

def xla_call_peval_eqn(unks_in: list[bool], eqn: JaxprEqn,
                       ) -> tuple[JaxprEqn, JaxprEqn, list[bool], list[Var]]:
  jaxpr = eqn.params['jaxpr']
  jaxpr1, jaxpr2, unks_out, num_res = partial_eval_jaxpr(jaxpr, unks_in)
  ins1, ins2 = partition_list(unks_in, eqn.inputs)
  out_binders1, out_binders2 = partition_list(unks_out, eqn.out_binders)
  residuals = [Var(v.aval) for v in jaxpr2.in_binders[:num_res]]
  eqn1 = JaxprEqn(xla_call_p, ins1, dict(jaxpr=jaxpr1, num_consts=0),
                  out_binders1 + residuals)
  eqn2 = JaxprEqn(xla_call_p, residuals + ins2,
                  dict(jaxpr=jaxpr2, num_consts=0), out_binders2)
  return eqn1, eqn2, unks_out, residuals
partial_eval_jaxpr_rules[xla_call_p] = xla_call_peval_eqn
```

이것으로 `linearize`와 `jit`을 원하는 대로 조합할 수 있습니다:

```{code-cell}
@jit
def f(x):
  y = sin(x) * 2.
  z = - y + x
  return z

y, f_lin = linearize(f, 3.)
y_dot = f_lin(1.)
print(y, y_dot)
```

```{code-cell}
@jit
def f(x):
  y = sin(x) * 2.
  z = g(x, y)
  return z

@jit
def g(x, y):
  return cos(x) + y

y, f_lin = linearize(f, 3.)
y_dot = f_lin(1.)
print(y, y_dot)
```

### `vjp`와 `grad`

`vjp` 변환은 linearize와 매우 비슷하게 동작합니다. 타입 시그니처도 비슷합니다:

```
linearize : (a -> b) -> a -> (b, T a -o T b)
vjp       : (a -> b) -> a -> (b, T b -o T a)
```

유일한 차이는 계산의 선형 부분을 반환하기 전에 전치하여, 타입이 `T a -o T b`에서 `T b -o T a`로 바뀐다는 점입니다. 즉, 본질적으로 `vjp`를 다음과 같이 구현합니다.

```
def vjp(f, x):
  y, f_lin = linearize(f, x)
  f_vjp = lambda y_bar: transpose(f_lin)(y_bar)
  return y, f_vjp
```

선형 계산이 단순한 Python 호출 가능 객체가 아니라 jaxpr로 있으므로, 전치 변환을 jaxpr 인터프리터로 구현할 수 있습니다.

```{code-cell}
def vjp_flat(f, *primals_in):
  pvals_in = ([PartialVal.known(x) for x in primals_in] +
              [PartialVal.unknown(vspace(get_aval(x))) for x in primals_in])
  primal_pvals_in, tangent_pvals_in = split_half(pvals_in)
  def f_jvp(*primals_tangents_in):
    primals_out, tangents_out = jvp(f, *split_half(primals_tangents_in))
    return [*primals_out, *tangents_out]
  jaxpr, pvals_out, consts = partial_eval_flat(f_jvp, pvals_in)  # 선형화
  primal_pvals, _ = split_half(pvals_out)
  assert all(pval.is_known for pval in primal_pvals)
  primals_out = [pval.const for pval in primal_pvals]
  transpose_inputs = consts + [UndefPrimal(p.aval) for p in tangent_pvals_in]
  f_vjp = lambda *cts: eval_jaxpr_transposed(jaxpr, transpose_inputs, cts)
  return primals_out, f_vjp

def vjp(f, *primals_in):
  primals_in_flat, in_tree = tree_flatten(primals_in)
  f, out_tree = flatten_fun(f, in_tree)
  primals_out_flat, f_vjp_flat = vjp_flat(f, *primals_in_flat)
  primals_out = tree_unflatten(out_tree(), primals_out_flat)

  def f_vjp(*cotangents_out):
    cotangents_out_flat, _ = tree_flatten(cotangents_out)
    cotangents_in_flat = f_vjp_flat(*cotangents_out_flat)
    return tree_unflatten(in_tree, cotangents_in_flat)

  return primals_out, f_vjp

class UndefPrimal(NamedTuple):
  aval: ShapedArray

register_pytree_node(UndefPrimal,
                     lambda u: (u.aval, ()),
                     lambda aval, _: UndefPrimal(aval))
```

어떤 인자에 대해 전치할지는 `UndefPrimal` 인스턴스로 나타냅니다. 이런 인스턴스가 필요한 이유는, 클로저로 캡처된 값을 명시적으로 다룰 때 일반적으로 `a -> b -o c` 타입의 함수를 `a -> c -o b` 타입의 함수로 전치하고자 하기 때문입니다. 더 일반적으로는 함수가 선형인 입력이 인자 목록 여기저기에 흩어져 있을 수 있습니다. 그래서 `UndefPrimal`로 선형인 위치를 표시합니다. `UndefPrimal`을 pytree 노드로 등록하는 이유는, pytree 메커니즘을 사용하면 인자 목록에서 이런 플레이스홀더를 손쉽게 제거할 수 있기 때문입니다.

다음으로 `eval_jaxpr_transposed`와, 적어도 하나의 인자에 대해 선형일 수 있는 모든 프리미티브의 전치 규칙을 작성합니다:

```{code-cell}
# 참고: JAX에서 이에 해당하는 함수의 이름은 'backward_pass'입니다
def eval_jaxpr_transposed(jaxpr: Jaxpr, args: list[Any], cotangents: list[Any]
                          ) -> list[Any]:
  primal_env: dict[Var, Any] = {}
  ct_env: dict[Var, Any] = {}

  def read_primal(x: Atom) -> Any:
    return primal_env.get(x, UndefPrimal(x.aval)) if type(x) is Var else x.val

  def write_primal(v: Var, val: Any) -> None:
    if type(val) is not UndefPrimal:
      primal_env[v] = val

  def read_cotangent(v: Var) -> Any:
    return ct_env.pop(v, np.zeros(v.aval.shape, v.aval.dtype))

  def write_cotangent(x: Atom, val: Any):
    if type(x) is Var and val is not None:
      ct_env[x] = add(ct_env[x], val) if x in ct_env else val

  map(write_primal, jaxpr.in_binders, args)
  map(write_cotangent, jaxpr.outs, cotangents)
  for eqn in jaxpr.eqns[::-1]:
    primals_in = map(read_primal, eqn.inputs)
    cts_in = map(read_cotangent, eqn.out_binders)
    rule = transpose_rules[eqn.primitive]
    cts_out = rule(cts_in, *primals_in, **eqn.params)
    map(write_cotangent, eqn.inputs, cts_out)

  return [read_cotangent(v) for v, x in zip(jaxpr.in_binders, args)
          if type(x) is UndefPrimal]

transpose_rules = {}
```

```{code-cell}
def mul_transpose_rule(cts, x, y):
  z_bar, = cts
  assert (type(x) is UndefPrimal) ^ (type(y) is UndefPrimal)
  return [mul(z_bar, y), None] if type(x) is UndefPrimal else [None, mul(x, z_bar)]
transpose_rules[mul_p] = mul_transpose_rule

def neg_transpose_rule(cts, x):
  ybar, = cts
  assert type(x) is UndefPrimal
  return [neg(ybar)]
transpose_rules[neg_p] = neg_transpose_rule

def add_transpose_rule(cts, x, y):
  z_bar, = cts
  return [z_bar, z_bar]
transpose_rules[add_p] = add_transpose_rule

def reduce_sum_transpose_rule(cts, x, *, axis):
  y_bar, = cts
  return [broadcast(y_bar, x.aval.shape, axis)]
transpose_rules[reduce_sum_p] = reduce_sum_transpose_rule

def xla_call_transpose_rule(cts, *invals, jaxpr, num_consts):
  del num_consts  # 사용하지 않음
  undef_primals = [type(x) is UndefPrimal for x in invals]
  transposed_jaxpr, new_consts = transpose_jaxpr(jaxpr, tuple(undef_primals))
  residuals, _ = partition_list(undef_primals, invals)
  outs = bind(xla_call_p, *new_consts, *residuals, *cts,
              jaxpr=transposed_jaxpr, num_consts=len(new_consts))
  outs = iter(outs)
  return [next(outs) if undef else None for undef in undef_primals]
transpose_rules[xla_call_p] = xla_call_transpose_rule

@lru_cache
def transpose_jaxpr(jaxpr: Jaxpr, undef_primals: tuple[bool, ...]
                    ) -> tuple[Jaxpr, list[Any]]:
  avals_in, avals_out = typecheck_jaxpr(jaxpr)
  traceable = partial(eval_jaxpr_transposed, jaxpr)
  args = [UndefPrimal(a) if u else a for a, u in zip(avals_in, undef_primals)]
  trans_jaxpr, consts, _ = make_jaxpr(traceable, tuple(args), tuple(avals_out))
  typecheck_jaxpr(trans_jaxpr)
  return trans_jaxpr, consts
```

이제 선형화와 전치를 할 수 있으니 드디어 `grad`를 작성할 수 있습니다:

```{code-cell}
def grad(f):
  def gradfun(x, *xs):
    y, f_vjp = vjp(f, x, *xs)
    if np.shape(y) != (): raise TypeError
    x_bar, *_ = f_vjp(np.ones(np.shape(y), np.result_type(y)))
    return x_bar
  return gradfun
```

```{code-cell}
y, f_vjp = vjp(sin, 3.)
print(f_vjp(1.), cos(3.))
```

```{code-cell}
def f(x):
  y = sin(x) * 2.
  z = - y + x
  return z

print(grad(f)(3.))
```

```{code-cell}
@jit
def f(x):
  y = x * 2.
  z = g(y)
  return z

@jit
def g(x):
  return cos(x) * 2.

print(grad(f)(3.))
```

다음은 조합 가능성에 대한 일종의 스트레스 테스트입니다:

```{code-cell}
# core_test.py의 fun_with_nested_calls_2에서 가져옴
def foo(x):
  @jit
  def bar(y):
    def baz(w):
      q = jit(lambda x: y)(x)
      q = q + jit(lambda: y)()
      q = q + jit(lambda y: w + y)(y)
      q = jit(lambda w: jit(sin)(x) * y)(1.0) + q
      return q
    p, t = jvp(baz, (x + 1.0,), (y,))
    return t + (x * p)
  return bar(x)

def assert_allclose(*vals):
  for v1, v2 in zip(vals[:-1], vals[1:]):
    np.testing.assert_allclose(v1, v2)

ans1 = f(3.)
ans2 = jit(f)(3.)
ans3, _ = jvp(f, (3.,), (5.,))
ans4, _ = jvp(jit(f), (3.,), (5.,))
assert_allclose(ans1, ans2, ans3, ans4)

deriv1 = grad(f)(3.)
deriv2 = grad(jit(f))(3.)
deriv3 = jit(grad(jit(f)))(3.)
_, deriv4 = jvp(f, (3.,), (1.,))
_, deriv5 = jvp(jit(f), (3.,), (1.,))
assert_allclose(deriv1, deriv2, deriv3, deriv4, deriv5)

hess1 = grad(grad(f))(3.)
hess2 = grad(grad(jit(f)))(3.)
hess3 = grad(jit(grad(f)))(3.)
hess4 = jit(grad(grad(f)))(3.)
_, hess5 = jvp(grad(f), (3.,), (1.,))
_, hess6 = jvp(jit(grad(f)), (3.,), (1.,))
_, hess7 = jvp(jit(grad(f)), (3.,), (1.,))
assert_allclose(hess1, hess2, hess3, hess4, hess5, hess6, hess7)
```

## 5부: 제어 흐름 프리미티브 `cond`

다음으로 스테이징된 제어 흐름을 위한 고차 프리미티브를 추가합니다. 3부의 `jit`도 고차 프리미티브라는 점에서 비슷하지만, 호출 가능 객체를 하나가 아니라 여러 개 매개변수로 받는다는 점이 다릅니다.

+++

### `cond` 추가하기

jaxpr 안에서 두 함수 중 하나를 조건에 따라 적용하는 것을 표현하기 위해 `cond` 프리미티브를 도입합니다. `cond`의 타입은 `Bool -> (a -> b) -> (a -> b) -> a -> b`로 씁니다. 말로 풀어 보면, `cond`는 조건을 나타내는 불리언 값 하나와 타입이 같은 함수 두 개를 받습니다. 그리고 조건 값에 따라 두 함수 중 하나를 마지막 인자에 적용합니다.

Python에서는 두 함수를 인자로 받는 함수로 이를 표현합니다. `jit`과 마찬가지로 첫 단계는 호출 가능 객체 인자에 `make_jaxpr`을 호출하여 jaxpr로 바꾸는 것입니다:

```{code-cell}
def cond(pred, true_fn, false_fn, *operands):
  avals_in = [raise_to_shaped(get_aval(x)) for x in operands]
  true_jaxpr, true_consts, out_tree = make_jaxpr(true_fn, *avals_in)
  false_jaxpr, false_consts, out_tree_ = make_jaxpr(false_fn, *avals_in)
  if out_tree != out_tree_: raise TypeError
  true_jaxpr, false_jaxpr = _join_jaxpr_consts(
      true_jaxpr, false_jaxpr, len(true_consts), len(false_consts))
  if typecheck_jaxpr(true_jaxpr) != typecheck_jaxpr(false_jaxpr):
    raise TypeError
  outs = bind_cond(pred, *true_consts, *false_consts, *operands,
                   true_jaxpr=true_jaxpr, false_jaxpr=false_jaxpr)
  return tree_unflatten(out_tree, outs)
cond_p = Primitive('cond')

def _join_jaxpr_consts(jaxpr1: Jaxpr, jaxpr2: Jaxpr, n1: int, n2: int
                       ) -> tuple[Jaxpr, Jaxpr]:
  jaxpr1_type, jaxpr2_type = typecheck_jaxpr(jaxpr1), typecheck_jaxpr(jaxpr2)
  assert jaxpr1_type.in_types[n1:] == jaxpr2_type.in_types[n2:]
  consts1, rest1 = split_list(jaxpr1.in_binders, n1)
  consts2, rest2 = split_list(jaxpr2.in_binders, n2)
  new_jaxpr1 = Jaxpr(consts1 + consts2 + rest1, jaxpr1.eqns, jaxpr1.outs)
  new_jaxpr2 = Jaxpr(consts1 + consts2 + rest2, jaxpr2.eqns, jaxpr2.outs)
  return new_jaxpr1, new_jaxpr2

def bind_cond(pred, *args, true_jaxpr, false_jaxpr):
  assert len(args) == len(true_jaxpr.in_binders) == len(false_jaxpr.in_binders)
  return bind(cond_p, pred, *args, true_jaxpr=true_jaxpr, false_jaxpr=false_jaxpr)
```

`true_jaxpr`과 `false_jaxpr`은 타입이 같아야 합니다. 하지만 서로 다른 상수를 클로저로 캡처했을 수 있으므로(그리고 jaxpr은 닫힌 항만 나타낼 수 있어서, 자유 변수를 가질 수 없고 대신 클로저 변환되기 때문에) 도우미 함수 `_join_jaxpr_consts`를 사용해 두 jaxpr의 입력 바인더 리스트를 일치시켜야 합니다. (더 절약하려면 형태가 같은 상수 쌍을 찾아볼 수도 있지만, 여기서는 그냥 상수 리스트를 이어 붙입니다.)

다음으로 `cond`의 인터프리터 규칙을 추가합니다. 평가 규칙은 간단합니다:

```{code-cell}
def cond_impl(pred, *operands, true_jaxpr, false_jaxpr):
  if pred:
    return eval_jaxpr(true_jaxpr, operands)
  else:
    return eval_jaxpr(false_jaxpr, operands)
impl_rules[cond_p] = cond_impl
```

```{code-cell}
out = cond(True, lambda: 3, lambda: 4)
print(out)
```

JVP 규칙과 vmap 규칙은 `jit`에서 만든 것과 같은 `jvp_jaxpr`과 `vmap_jaxpr` 유틸리티를 호출한 다음 `_join_jaxpr_consts`를 한 번 더 적용하기만 하면 됩니다:

```{code-cell}
def cond_jvp_rule(primals, tangents, *, true_jaxpr, false_jaxpr):
  pred, *primals = primals
  _   , *tangents = tangents
  true_jaxpr , true_consts  = jvp_jaxpr(true_jaxpr)
  false_jaxpr, false_consts = jvp_jaxpr(false_jaxpr)
  true_jaxpr, false_jaxpr = _join_jaxpr_consts(
      true_jaxpr, false_jaxpr, len(true_consts), len(false_consts))
  assert typecheck_jaxpr(true_jaxpr) == typecheck_jaxpr(false_jaxpr)
  outs = bind_cond(pred, *true_consts, *false_consts, *primals, *tangents,
                   true_jaxpr=true_jaxpr, false_jaxpr=false_jaxpr)
  primals_out, tangents_out = split_half(outs)
  return primals_out, tangents_out
jvp_rules[cond_p] = cond_jvp_rule
```

```{code-cell}
out, out_tan = jvp(lambda x: cond(True, lambda: x * x, lambda: 0.), (1.,), (1.,))
print(out_tan)
```

```{code-cell}
def cond_vmap_rule(axis_size, vals_in, dims_in, *, true_jaxpr, false_jaxpr):
  pred    , *vals_in = vals_in
  pred_dim, *dims_in = dims_in
  if pred_dim is not not_mapped: raise NotImplementedError  # TODO
  true_jaxpr, true_consts = vmap_jaxpr(true_jaxpr, axis_size, tuple(dims_in))
  false_jaxpr, false_consts = vmap_jaxpr(false_jaxpr, axis_size, tuple(dims_in))
  true_jaxpr, false_jaxpr = _join_jaxpr_consts(
      true_jaxpr, false_jaxpr, len(true_consts), len(false_consts))
  assert typecheck_jaxpr(true_jaxpr) == typecheck_jaxpr(false_jaxpr)
  outs = bind_cond(pred, *true_consts, *false_consts, *vals_in,
                   true_jaxpr=true_jaxpr, false_jaxpr=false_jaxpr)
  return outs, [0] * len(outs)
vmap_rules[cond_p] = cond_vmap_rule
```

```{code-cell}
xs = np.array([1., 2., 3])
out = vmap(lambda x: cond(True, lambda: x + 1., lambda: 0.), (0,))(xs)
print(out)
```

현재는 조건 값 자체가 배치인 경우를 지원하지 않는다는 점에 유의하세요. 실제 JAX에서는 조건문을 [select 프리미티브](https://docs.jax.dev/en/latest/_autosummary/jax.lax.select.html)로 변환하여 이 경우를 처리합니다. `true_fun`과 `false_fun`이 부수 효과가 있는 프리미티브를 포함하지 않는 한 이 변환은 의미상 올바릅니다.

여기에는 나타나지 않지만 실제 JAX에 있는 또 다른 점은, 타입이 같은 두 jaxpr에 변환을 적용한 결과가 서로 다른 타입의 jaxpr이 될 수 있다는 것입니다. 예를 들어 실제 JAX 버전의 `vmap_jaxpr`을 다음 항등 함수 jaxpr에 적용하면

```
{ lambda a:float32[] .
  let
  in ( a ) }
```

배치 크기가 10일 때 `[float32[10]] -> [float32[10]]` 타입의, 출력이 배치 처리된 jaxpr이 됩니다. 반면 다음 영함수 jaxpr에 적용하면

```
{ lambda a:float32[] .
  let
  in ( 0. ) }
```

`[float32[10]] -> [float32[]]` 타입의, 출력이 배치 처리되지 않은 jaxpr이 됩니다. 이는 불필요하게 값을 배치 처리하지 않기 위한 최적화입니다. 하지만 그 때문에 `cond`에서는 변환된 두 jaxpr의 출력 타입이 일치하도록 합치는 단계가 추가로 필요합니다. 여기서는 `vmap_jaxpr`이 항상 모든 출력을 선행 축으로 배치 처리하게 했으므로 이 단계가 필요 없습니다.

+++

다음은 추상 평가 규칙과 XLA 로우어링 규칙입니다:

```{code-cell}
def cond_abstract_eval(pred_type, *in_types, true_jaxpr, false_jaxpr):
  if pred_type != ShapedArray((), np.dtype('bool')): raise TypeError
  jaxpr_type = typecheck_jaxpr(true_jaxpr)
  if jaxpr_type != typecheck_jaxpr(false_jaxpr):
    raise TypeError
  if not all(t1 == t2 for t1, t2 in zip(jaxpr_type.in_types, in_types)):
    raise TypeError
  return jaxpr_type.out_types
abstract_eval_rules[cond_p] = cond_abstract_eval

def cond_translation(c, in_avals, out_avals, in_vals, *, true_jaxpr, false_jaxpr):
  del in_avals  # 사용하지 않음
  pred, *in_vals = in_vals

  op = hlo.IfOp([aval_to_ir_type(aval) for aval in out_avals], pred)
  with ir.InsertionPoint(op.true_branch.blocks.append()):
    hlo.return_(jaxpr_subcomp(c, true_jaxpr, in_vals))
  with ir.InsertionPoint(op.false_branch.blocks.append()):
    hlo.return_(jaxpr_subcomp(c, false_jaxpr, in_vals))
  return op.results

hlo_translations[cond_p] = cond_translation
```

```{code-cell}
out = jit(lambda: cond(False, lambda: 1, lambda: 2))()
print(out)
```

마지막으로 역방향 모드 자동 미분을 지원하려면 부분 평가 규칙과 전치 규칙이 필요합니다. 부분 평가를 위해서는 jaxpr을 다루는 유틸리티 `_join_jaxpr_res`를 하나 더 도입해야 합니다. `true_fun`과 `false_fun`에 부분 평가를 적용하면 일반적으로 서로 다른 잔차가 나오기 때문입니다. `_join_jaxpr_res`를 사용해 변환된 jaxpr들의 출력 타입을 일치시킵니다(`_join_jaxpr_consts`는 입력 타입을 다루었습니다).

```{code-cell}
def cond_partial_eval(trace, tracers, *, true_jaxpr, false_jaxpr):
  pred_tracer, *tracers = tracers
  assert pred_tracer.pval.is_known
  pred = pred_tracer.pval.const
  in_uks = [not t.pval.is_known for t in tracers]

  *jaxprs, out_uks, num_res = _cond_partial_eval(true_jaxpr, false_jaxpr, in_uks)
  t_jaxpr1, f_jaxpr1, t_jaxpr2, f_jaxpr2 = jaxprs

  known_tracers, unknown_tracers = partition_list(in_uks, tracers)
  known_vals = [t.pval.const for t in known_tracers]
  outs1_res = bind_cond(pred, *known_vals,
                        true_jaxpr=t_jaxpr1, false_jaxpr=f_jaxpr1)
  outs1, res = split_list(outs1_res, len(outs1_res) - num_res)
  pred_tracer_ = trace.instantiate_const(full_raise(trace, pred_tracer))
  res_tracers = [trace.instantiate_const(full_raise(trace, x)) for x in res]
  outs2 = [PartialEvalTracer(trace, PartialVal.unknown(v.aval), None)
           for v in t_jaxpr2.outs]
  eqn = JaxprEqnRecipe(cond_p, [pred_tracer_, *res_tracers, *unknown_tracers],
                       dict(true_jaxpr=t_jaxpr2, false_jaxpr=f_jaxpr2),
                       [v.aval for v in t_jaxpr2.outs], map(ref, outs2))
  for t in outs2: t.recipe = eqn
  return merge_lists(out_uks, outs1, outs2)
partial_eval_rules[cond_p] = cond_partial_eval

def _cond_partial_eval(true_jaxpr: Jaxpr, false_jaxpr: Jaxpr, in_uks: list[bool]
                       ) -> tuple[Jaxpr, Jaxpr, Jaxpr, Jaxpr, list[bool], int]:
  _, _, t_out_uks, _ = partial_eval_jaxpr(true_jaxpr , in_uks)
  _, _, f_out_uks, _ = partial_eval_jaxpr(false_jaxpr, in_uks)
  out_uks = map(op.or_, t_out_uks, f_out_uks)

  t_jaxpr1, t_jaxpr2, _, t_nres = partial_eval_jaxpr(true_jaxpr , in_uks, out_uks)
  f_jaxpr1, f_jaxpr2, _, f_nres = partial_eval_jaxpr(false_jaxpr, in_uks, out_uks)

  t_jaxpr1, f_jaxpr1 = _join_jaxpr_res(t_jaxpr1, f_jaxpr1, t_nres, f_nres)
  t_jaxpr2, f_jaxpr2 = _join_jaxpr_consts(t_jaxpr2, f_jaxpr2, t_nres, f_nres)
  assert typecheck_jaxpr(t_jaxpr1) == typecheck_jaxpr(f_jaxpr1)
  assert typecheck_jaxpr(t_jaxpr2) == typecheck_jaxpr(f_jaxpr2)
  num_res = t_nres + f_nres

  return t_jaxpr1, f_jaxpr1, t_jaxpr2, f_jaxpr2, out_uks, num_res

def _join_jaxpr_res(jaxpr1: Jaxpr, jaxpr2: Jaxpr, n1: int, n2: int
                    ) -> tuple[Jaxpr, Jaxpr]:
  jaxpr1_type, jaxpr2_type = typecheck_jaxpr(jaxpr1), typecheck_jaxpr(jaxpr2)
  out_types1, _ = split_list(jaxpr1_type.out_types, len(jaxpr1.outs) - n1)
  out_types2, _ = split_list(jaxpr2_type.out_types, len(jaxpr2.outs) - n2)
  assert out_types1 == out_types2
  outs1, res1 = split_list(jaxpr1.outs, len(jaxpr1.outs) - n1)
  outs2, res2 = split_list(jaxpr2.outs, len(jaxpr2.outs) - n2)
  zeros_like1 = [Lit(np.zeros(v.aval.shape, v.aval.dtype)) for v in res1]
  zeros_like2 = [Lit(np.zeros(v.aval.shape, v.aval.dtype)) for v in res2]
  new_jaxpr1 = Jaxpr(jaxpr1.in_binders, jaxpr1.eqns, outs1 + res1 + zeros_like2)
  new_jaxpr2 = Jaxpr(jaxpr2.in_binders, jaxpr2.eqns, outs2 + zeros_like1 + res2)
  return new_jaxpr1, new_jaxpr2
```

```{code-cell}
_, f_lin = linearize(lambda x: cond(True, lambda: x, lambda: 0.), 1.)
out = f_lin(3.14)
print(out)
```

```{code-cell}
def cond_peval_eqn(unks_in: list[bool], eqn: JaxprEqn,
                   ) -> tuple[JaxprEqn, JaxprEqn, list[bool], list[Atom]]:
  pred_unk, *unks_in = unks_in
  assert not pred_unk
  true_jaxpr, false_jaxpr = eqn.params['true_jaxpr'], eqn.params['false_jaxpr']
  *jaxprs, unks_out, num_res = _cond_partial_eval(true_jaxpr, false_jaxpr, unks_in)
  t_jaxpr1, f_jaxpr1, t_jaxpr2, f_jaxpr2 = jaxprs
  ins1, ins2 = partition_list(unks_in, eqn.inputs[1:])
  outs1, outs2 = partition_list(unks_out, eqn.out_binders)
  residuals, _ = split_list(t_jaxpr2.in_binders, num_res)
  eqn1 = JaxprEqn(cond_p, [eqn.inputs[0], *ins1],
                  dict(true_jaxpr=t_jaxpr1, false_jaxpr=f_jaxpr1),
                  outs1 + residuals)
  eqn2 = JaxprEqn(cond_p, [eqn.inputs[0], *residuals, *ins2],
                  dict(true_jaxpr=t_jaxpr2, false_jaxpr=f_jaxpr2),
                  outs2)
  res = [eqn.inputs[0], *residuals] if type(eqn.inputs[0]) is Var else residuals
  return eqn1, eqn2, unks_out, res
partial_eval_jaxpr_rules[cond_p] = cond_peval_eqn
```

```{code-cell}
_, f_lin = linearize(jit(lambda x: cond(True, lambda: x, lambda: 0.)), 1.)
out = f_lin(3.14)
print(out)
```

전치는 `transpose_jaxpr`을 비교적 간단하게 적용하면 됩니다:

```{code-cell}
def cond_transpose_rule(cts, pred, *invals, true_jaxpr, false_jaxpr):
  undef_primals = tuple(type(x) is UndefPrimal for x in invals)
  true_jaxpr, true_consts = transpose_jaxpr(true_jaxpr, undef_primals)
  false_jaxpr, false_consts = transpose_jaxpr(false_jaxpr, undef_primals)
  true_jaxpr, false_jaxpr = _join_jaxpr_consts(
      true_jaxpr, false_jaxpr, len(true_consts), len(false_consts))
  res = [x for x in invals if type(x) is not UndefPrimal]
  outs = bind_cond(pred, *true_consts, *false_consts, *res, *cts,
                   true_jaxpr=true_jaxpr, false_jaxpr=false_jaxpr)
  outs = iter(outs)
  return [None] + [next(outs) if type(x) is UndefPrimal else None for x in invals]
transpose_rules[cond_p] = cond_transpose_rule
```

```{code-cell}
out = grad(lambda x: cond(True, lambda: x * x, lambda: 0.))(1.)
print(out)
```

```{code-cell}
:tags: [hide-input]

def pprint_cond(names: defaultdict[Var, str], eqn: JaxprEqn) -> PPrint:
  true_jaxpr, false_jaxpr = eqn.params['true_jaxpr'], eqn.params['false_jaxpr']
  new_params = {k:v for k, v in eqn.params.items() if not k.endswith('jaxpr')}
  lhs = pp(' '.join(var_str(names, v) for v in eqn.out_binders))
  rhs = (pp(eqn.primitive.name) >> pp_params(new_params) >>
         pp(' '.join(names[x] if isinstance(x, Var) else str(x.val)
                     for x in eqn.inputs)))
  return vcat([lhs >> pp(' = ') >> rhs,
               pp_jaxpr(true_jaxpr).indent(2),
               pp_jaxpr(false_jaxpr).indent(2)])
pp_rules[cond_p] = pprint_cond
```
