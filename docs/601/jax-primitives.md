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

(jax-internals-jax-primitives)=
# 프리미티브

<!--* freshness: { reviewed: '2026-09-22' } *-->

## JAX 프리미티브 소개

JAX 프리미티브는 JAX 프로그램의 기본 계산 단위입니다. 이 문서에서는 JAX가 모든 변환을 수행할 수 있도록 JAX 프리미티브가 지원해야 하는 인터페이스를 설명합니다. 이 문서는 실용 가이드가 아닙니다. 커스텀 변환 규칙을 가진 연산을 직접 추가하려면 hijax 프리미티브({doc}`/301/custom-derivatives`)를 사용하는 것이 권장되는 방법이고, 외부 C++ 또는 CUDA 코드를 호출하려면 {doc}`/401/ffi` 문서를 참고하세요.

예를 들어 곱셈-덧셈(multiply-add) 연산은 아래에서 보여 주듯이 (XLA 연산자의 래퍼와 비슷한) 저수준 `jax.lax.*` 프리미티브나 `jax.extend.core.Primitive("multiply_add")`로 구현할 수 있습니다.

그리고 JAX는 이런 프리미티브 연산의 시퀀스를 {func}`jax.jit`, {func}`jax.grad`, {func}`jax.vmap` 같은, 합성 가능한 Python 함수 변환으로 변환할 수 있습니다. JAX는 이러한 변환을 *JAX로 트레이싱할 수 있는*(JAX-traceable) 방식으로 구현합니다. 즉, Python 함수가 실행될 때 데이터에 적용하는 연산은 다음 두 가지뿐입니다:

- **데이터 속성 검사:** 형태나 타입 같은 데이터 정보를 확인합니다. 또는
- **JAX 프리미티브:** 이 튜토리얼에서 다루는 JAX의 특수 연산입니다.

JAX 프리미티브는 구체적인 데이터 값과 추상적인 JAX 값을 모두 다룰 줄 압니다. *JAX로 트레이싱할 수 있는 함수*는 JAX가 추상 인자로 호출할 수 있습니다. 예를 들어 JAX의 추상 값 `ShapedArray(float32[2,2])`는 값의 타입과 형태를 담지만 구체적인 데이터 값은 담지 않습니다.

*이러한 변환을 합성할 수 있으려면*, 예를 들어 `jax.jit(jax.jacfwd(jax.grad(f)))`처럼 쓸 수 있으려면, JAX로 변환된 함수도 JAX로 트레이싱할 수 있어야 합니다.

JAX는 add, matmul, sin, cos, 인덱싱을 비롯해 대부분의 XLA 연산에 대응하는 미리 정의된 프리미티브를 제공합니다.

또한 JAX는 JAX 프리미티브로 구현한 NumPy 함수들을 제공합니다. 따라서 *JAX의 NumPy 구현을 사용하는 Python 프로그램은 JAX로 트레이싱할 수 있고, 그러므로 변환할 수도 있습니다*. 다른 라이브러리도 JAX 프리미티브로 구현하면 JAX로 트레이싱할 수 있게 만들 수 있습니다.

게다가 JAX 프리미티브 집합은 확장할 수 있으므로, 미리 정의된 JAX 프리미티브로 함수를 다시 구현하는 대신 함수의 동작을 캡슐화하는 새 프리미티브를 정의할 수도 있습니다.

다음 예를 생각해 보세요. 수학적으로 `multiply_add(x, y, z) = x * y + z`로 정의되고 인자가 세 개인 곱셈-덧셈 함수를 JAX에 추가하려 합니다. 이 함수는 형태가 똑같은 부동소수점 배열 세 개를 받아 원소별로 연산합니다. 다음 두 가지 방법이 있습니다:

- {ref}`using-existing-jax-primitives` 또는
- {ref}`defining-new-jax-primitives`

(using-existing-jax-primitives)=
## 기존 JAX 프리미티브 사용하기

새 함수를 정의하는 가장 쉬운 방법은 JAX 프리미티브로 작성하거나, {mod}`jax.lax` 모듈에 정의된 함수처럼 그 자체가 JAX 프리미티브로 작성된 다른 함수로 작성하는 것입니다:

```{code-cell}
import jax
from jax import lax

def multiply_add_lax(x, y, z):
  """Implementation of multiply-add using the `jax.lax` primitives."""
  return lax.add(lax.mul(x, y), z)


def square_add_lax(a, b):
  """A square-add function using the newly defined multiply-add."""
  return multiply_add_lax(a, a, b)

print("square_add_lax = ", square_add_lax(2., 10.))
# 첫 번째 인자에 대해 미분합니다.
print("grad(square_add_lax) = ", jax.grad(square_add_lax, argnums=0)(2.0, 10.))
```

JAX가 내부에서 프리미티브를 어떻게 사용하는지 이해할 수 있도록, 함수 호출을 추적하는 헬퍼를 몇 개 추가합니다:

```{code-cell}
# 함수 호출과 예상되는 오류를 추적하는 헬퍼입니다.
import functools
import traceback

_indentation = 0
def _trace(msg=None):
    """Print a message at current indentation."""
    if msg is not None:
        print("  " * _indentation + msg)

def _trace_indent(msg=None):
    """Print a message and then indent the rest."""
    global _indentation
    _trace(msg)
    _indentation = 1 + _indentation

def _trace_unindent(msg=None):
    """Unindent then print a message."""
    global _indentation
    _indentation = _indentation - 1
    _trace(msg)

def trace(name):
  """A decorator for functions to trace arguments and results."""

  def trace_func(func):
    def pp(v):
        """Print certain values more succinctly"""
        vtype = str(type(v))
        if "LoweringRuleContext" in vtype:
            return "<LoweringRuleContext>"
        elif "jaxlib.mlir" in vtype:
            return "<mlir.ir.Value>"
        elif ("partial_eval.JaxprTracer" in vtype or
              "batching.BatchTracer" in vtype or
              "ad.JVPTracer" in vtype):
            return "Traced<{}>".format(v.aval)
        elif isinstance(v, tuple):
            return "({})".format(pp_values(v))
        elif isinstance(v, list):
            return "[{}]".format(pp_values(v))
        else:
            return str(v)
    def pp_values(args):
        return ", ".join([pp(arg) for arg in args])

    @functools.wraps(func)
    def func_wrapper(*args):
      _trace_indent("call {}({})".format(name, pp_values(args)))
      res = func(*args)
      _trace_unindent("|<- {} = {}".format(name, pp(res)))
      return res

    return func_wrapper

  return trace_func

class expectNotImplementedError(object):
  """Context manager to check for NotImplementedError."""
  def __enter__(self): pass
  def __exit__(self, type, value, tb):
    global _indentation
    _indentation = 0
    if type is NotImplementedError:
      print("\nFound expected exception:")
      traceback.print_exc(limit=3)
      return True
    elif type is None:  # 예외 없음
      assert False, "Expected NotImplementedError"
    else:
      return False
```

{mod}`jax.lax` 프리미티브를 직접 사용하는 대신, `jax.numpy`의 함수처럼 이미 이런 프리미티브로 작성된 다른 함수를 사용할 수도 있습니다:

```{code-cell}
import jax.numpy as jnp
import numpy as np

@trace("multiply_add_numpy")
def multiply_add_numpy(x, y, z):
    return jnp.add(jnp.multiply(x, y), z)

@trace("square_add_numpy")
def square_add_numpy(a, b):
    return multiply_add_numpy(a, a, b)

print("\nNormal evaluation:")
print("square_add_numpy = ", square_add_numpy(2., 10.))
print("\nGradient evaluation:")
print("grad(square_add_numpy) = ", jax.grad(square_add_numpy)(2.0, 10.))
```

{func}`jax.grad`를 계산하는 과정에서 JAX가 `square_add_numpy`와 `multiply_add_numpy`를 특별한 트레이서(tracer) 인자로 호출한다는 점에 주목하세요. 이 인자는 구체적인 프라이멀 값과 함께 도함수 계산에 필요한 정보를 담고 있습니다. JAX로 트레이싱할 수 있는 함수는 구체적인 인자뿐 아니라, JAX가 함수 실행을 추상화하는 데 사용하는 특별한 추상 인자에 대해서도 동작해야 한다는 점을 기억해야 합니다.

함수를 JAX 프리미티브로 작성하기만 하면 JAX 트레이싱 가능성은 충족됩니다.

(defining-new-jax-primitives)=
## 새 JAX 프리미티브 정의하기

곱셈-덧셈을 지원하는 올바른 방법은 위에서 본 것처럼 기존 JAX 프리미티브를 사용하는 것입니다. 하지만 JAX 프리미티브의 동작 방식을 보여 주기 위해, 곱셈-덧셈 기능을 위한 새 프리미티브를 JAX에 추가한다고 가정해 봅시다.

```{code-cell}
from jax.extend import core

multiply_add_p = core.Primitive("multiply_add")  # 프리미티브 생성

@trace("multiply_add_prim")
def multiply_add_prim(x, y, z):
  """The JAX-traceable way to use the JAX primitive.

  Note that the traced arguments must be passed as positional arguments
  to `bind`.
  """
  return multiply_add_p.bind(x, y, z)

@trace("square_add_prim")
def square_add_prim(a, b):
  """A square-add function implemented using the new JAX-primitive."""
  return multiply_add_prim(a, a, b)
```

새로 정의한 함수를 호출하려고 하면 오류가 발생합니다. 새 프리미티브의 의미를 아직 JAX에 전혀 알려 주지 않았기 때문입니다.

```{code-cell}
:tags: [raises-exception]

with expectNotImplementedError():
  square_add_prim(2., 10.)
```

### 프라이멀 평가 규칙

```{code-cell}
@trace("multiply_add_impl")
def multiply_add_impl(x, y, z):
  """Concrete implementation of the primitive.

  This function does not need to be JAX traceable.

  Args:
    x, y, z: The concrete arguments of the primitive. Will only be called with
      concrete values.

  Returns:
    the concrete result of the primitive.
  """
  # 참고: JAX로 트레이싱할 수 없는 일반(JAX가 아닌) NumPy를 사용해도 됩니다.
  return np.add(np.multiply(x, y), z)

# 이제 프라이멀 구현을 JAX에 등록합니다:
multiply_add_p.def_impl(multiply_add_impl)
```

```{code-cell}
assert square_add_prim(2., 10.) == 14.
```

### `jit`을 사용하면 일어나는 일

이제 `jit`을 사용하려고 하면 `NotImplementedError`가 발생합니다:

```{code-cell}
:tags: [raises-exception]

with expectNotImplementedError():
  jax.jit(square_add_prim)(2., 10.)
```

#### 추상 평가 규칙

함수를 JIT 컴파일하려면, 그리고 다른 변환을 적용할 때도 마찬가지로, JAX는 먼저 인자의 형태와 타입만 사용해 함수를 추상적으로 평가합니다. 이 추상 평가에는 여러 가지 목적이 있습니다:

  * 계산에 사용되는 JAX 프리미티브의 시퀀스를 얻습니다. 이 시퀀스가 컴파일됩니다.
  * 계산에 사용되는 모든 배열과 연산의 형태와 타입을 계산합니다.

예를 들어 원소가 3개인 벡터의 추상화는 `ShapedArray(float32[3])`이며, 형태와 dtype은 기록하지만 값은 기록하지 않습니다.

```{code-cell}
from jax.core import ShapedArray

@trace("multiply_add_abstract_eval")
def multiply_add_abstract_eval(xs, ys, zs):
  """Abstract evaluation of the primitive.

  This function does not need to be JAX traceable. It will be invoked with
  abstractions of the actual arguments

  Args:
    xs, ys, zs: Abstractions of the arguments.

  Result:
    a ShapedArray for the result of the primitive.
  """
  assert xs.shape == ys.shape
  assert xs.shape == zs.shape
  return ShapedArray(xs.shape, xs.dtype)

# 이제 추상 평가를 JAX에 등록합니다:
multiply_add_p.def_abstract_eval(multiply_add_abstract_eval)
```

`jit`을 다시 적용해 보면 추상 평가가 어떻게 진행되는지 살펴볼 수 있지만, 이번에는 로우어링 규칙이 없다는 다른 오류가 발생합니다:

```{code-cell}
:tags: [raises-exception]

with expectNotImplementedError():
  jax.jit(square_add_prim)(2., 10.)
```

#### XLA 컴파일 규칙

JAX는 각 프리미티브를 XLA가 소비하는 MLIR 방언(dialect)인 StableHLO의 연산으로 *로우어링*(lowering)해서 프로그램을 컴파일합니다.

이것이 JAX에 새 기능을 추가할 때 가장 큰 장애물입니다. XLA 연산의 집합은 한정되어 있고, 대부분의 연산에 대해 이미 JAX에 미리 정의된 프리미티브가 있기 때문입니다. 하지만 XLA에는 C++로 정의한 임의의 기능을 캡슐화할 수 있는 `CustomCall` 연산이 있습니다({doc}`/401/ffi` 문서를 참고하세요).

```{code-cell}
from jax.extend.mlir.dialects import stablehlo as hlo

@trace("multiply_add_lowering")
def multiply_add_lowering(ctx, xc, yc, zc):
  """The compilation to XLA of the primitive.

  Given an mlir.ir.Value for each argument, return the mlir.ir.Values for
  the results of the function.

  Does not need to be a JAX-traceable function.
  """
  return [hlo.AddOp(hlo.MulOp(xc, yc), zc).result]

# 이제 로우어링 규칙을 JAX에 등록합니다(여기서는 CPU용만).
from jax.interpreters import mlir

mlir.register_lowering(multiply_add_p, multiply_add_lowering, platform='cpu')
```

이제 `jax.jit`이 성공합니다. 아래에서 JAX가 먼저 함수를 추상적으로 평가하면서 `multiply_add_abstract_eval` 함수를 실행하고, 그런 다음 `multiply_add`를 포함해 도중에 만난 프리미티브를 로우어링하는 것을 확인하세요. JAX는 이 시점에 `multiply_add_lowering`을 호출합니다.

```{code-cell}
assert jax.jit(lambda x, y: square_add_prim(x, y))(2., 10.) == 14.
```

다음은 `jit`의 또 다른 사용 예로, 첫 번째 인자에 대해서만 컴파일합니다. `square_add_prim`의 두 번째 인자는 구체적인 값 `10.0`이지만 `multiply_add_abstract_eval`은 여전히 세 인자 모두 추상 값으로 받는다는 점에 주목하세요. 추상 평가 규칙은 타입만 볼 뿐 값은 절대 보지 않습니다.

```{code-cell}
assert jax.jit(lambda x, y: square_add_prim(x, y),
               static_argnums=1)(2., 10.) == 14.
```

### 순방향 미분

JAX는 순방향 미분을 야코비안-벡터 곱(JVP)의 형태로 구현합니다(자세한 내용은 {ref}`jax-301-cookbook` 문서를 참고하세요).

`jvp` 함수를 계산하려고 하면, `multiply_add` 프리미티브를 미분하는 방법을 아직 JAX에 알려 주지 않았으므로 오류가 발생합니다.

```{code-cell}
:tags: [raises-exception]

# 두 번째 인자에는 야코비안을 평가할 지점의 값 `(2., 10.)`을
# 지정하고, 세 번째 인자 `(1., 1.)`에는 인자들의 탄젠트 값을
# 담습니다.
with expectNotImplementedError():
  jax.jvp(square_add_prim, (2., 10.), (1., 1.))
```

```{code-cell}
from jax.interpreters import ad

@trace("multiply_add_value_and_jvp")
def multiply_add_value_and_jvp(arg_values, arg_tangents):
  """Evaluates the primal output and the tangents (Jacobian-vector product).

  Given values of the arguments and perturbation of the arguments (tangents),
  compute the output of the primitive and the perturbation of the output.

  This method must be JAX-traceable. JAX may invoke it with abstract values
  for the arguments and tangents.

  Args:
    arg_values: A tuple of arguments
    arg_tangents: A tuple with the tangents of the arguments. The tuple has
      the same length as the arg_values. Some of the tangents may also be the
      special value `ad.Zero` to specify a zero tangent

  Returns:
     A pair of the primal output and the tangent.
  """
  x, y, z = arg_values
  xt, yt, zt = arg_tangents
  _trace("Primal evaluation:")
  # 이제 JAX로 트레이싱할 수 있는 방식으로 출력을 계산합니다.
  # 보통은 곱셈-덧셈(`ma`) 프리미티브 자체를 사용해 프라이멀 출력을 계산할 수 있습니다.
  primal_out = multiply_add_prim(x, y, z)

  _trace("Tangent evaluation:")
  # 탄젠트는 JAX로 트레이싱할 수 있는 방식으로 계산해야 합니다. 알고 보면
  # 출력 탄젠트는 (xt * y + x * yt + zt)로 계산할 수 있으며,
  # 같은 "multiply_add_prim" 프리미티브를 사용해 JAX로 트레이싱할 수 있게 구현할 수 있습니다.

  # `Zero`는 특별히 처리해야 합니다. 여기서는 그냥 ('x'와 형태가 같은)
  # 0으로 채운 제대로 된 텐서로 바꿉니다.
  # `Zero`인지 확인해서 출력 탄젠트 계산을 대수적으로 단순화하는
  # 방법도 있습니다.
  def make_zero(tan):
    return lax.full_like(x, 0) if type(tan) is ad.Zero else tan

  output_tangent = multiply_add_prim(make_zero(xt), y, multiply_add_prim(x, make_zero(yt), make_zero(zt)))
  return (primal_out, output_tangent)

# 순방향 미분 규칙을 JAX에 등록합니다:
ad.primitive_jvps[multiply_add_p] = multiply_add_value_and_jvp
```

```{code-cell}
# 탄젠트: xt*y + x*yt + zt = 1.*2. + 2.*1. + 1. = 5.
assert jax.jvp(square_add_prim, (2., 10.), (1., 1.)) == (14., 5.)
```

#### 순방향 미분의 JIT 컴파일

순방향 미분 함수에 `jit`을 적용할 수 있습니다:

```{code-cell}
assert jax.jit(lambda arg_values, arg_tangents:
                   jax.jvp(square_add_prim, arg_values, arg_tangents))(
         (2., 10.), (1., 1.)) == (14., 5.)
```

먼저 JAX가 `multiply_add_value_and_jvp`를 추상적으로 평가하고, 그 과정에서 프라이멀 평가와 탄젠트 평가를 모두 추상적으로 평가한다는 점에 주목하세요(`multiply_add` 프리미티브를 총 3번 호출합니다). 그런 다음 JAX는 3번 나타난 프리미티브를 로우어링합니다. (JAX는 인자 타입이 같은 로우어링을 캐시하므로 로우어링 규칙은 두 번만 실행됩니다.)


### 역방향 미분

이제 역방향 미분을 사용하려고 하면, JAX가 먼저 `multiply_add_value_and_jvp`를 사용해 추상 값에 대한 순방향 미분을 계산하지만, 그다음에 `NotImplementedError`가 발생하는 것을 볼 수 있습니다.

역방향 미분을 계산할 때 JAX는 먼저 순방향 미분 코드 `multiply_add_value_and_jvp`를 추상적으로 평가해, 출력 탄젠트를 계산하는 프리미티브의 트레이스(trace)를 얻습니다.

- 이 추상 평가에서 JAX가 미분하는 지점에는 구체적인 값을, 탄젠트에는 추상 값을 사용한다는 점을 살펴보세요.
- JAX가 `multiply_add`의 세 번째 인자에 대응하는 탄젠트로 특별한 추상 탄젠트 값 `Zero`를 사용한다는 점에 주목하세요. 이는 `multiply_add_prim`의 세 번째 인자로 흘러 들어가는 `square_add_prim`의 두 번째 인자에 대해서는 미분하지 않는다는 사실을 반영합니다.
- 탄젠트를 추상적으로 평가하는 동안 세 번째 인자의 탄젠트로 값 `0.0`을 전달한다는 점에도 주목하세요. `multiply_add_value_and_jvp`의 정의에서 `make_zero` 함수를 사용했기 때문입니다.

```{code-cell}
:tags: [raises-exception]

# `square_add_prim`의 첫 번째 인자에 대한 역방향 미분입니다.
with expectNotImplementedError():
  jax.grad(square_add_prim)(2., 10.)
```

위 오류가 발생한 이유는, JAX가 순방향 미분 코드를 사용해 역방향 미분을 계산하는 데 필요한 조각이 하나 빠져 있기 때문입니다.


#### 전치

앞에서 설명했듯이 역방향 미분을 계산할 때 JAX는 순방향 미분을 사용해 탄젠트를 계산하는 프리미티브의 트레이스를 얻습니다. 그런 다음 **JAX는 이 트레이스를 추상적으로 거꾸로 해석하면서**, 각 프리미티브에 **전치 규칙을 적용합니다**.

무슨 일이 일어나는지 이해하기 위해 더 간단한 함수 `f(x, y) = x * y + y`를 예로 들어 봅시다. 점 `(2., 4.)`에서 미분해야 한다고 합시다. JAX는 입력의 탄젠트 `xt`와 `yt`로부터 `ft`를 구하는 다음과 같은 JVP 탄젠트 계산을 만듭니다:

```python
   a = xt * 4.
   b = 2. * yt
   c = a + b
   ft = c + yt
```

탄젠트 계산은 그 구성 방식상 항상 입력 탄젠트에 대해 선형입니다. 탄젠트 계산에 나타날 수 있는 유일한 비선형 연산자는 곱셈이지만, 이때 피연산자 중 하나는 상수입니다.

JAX는 JVP 계산을 거꾸로 처리해서 역방향 미분 계산을 만듭니다. 탄젠트 계산의 각 연산마다, 그 연산 결과의 코탄젠트를 사용해 연산이 사용하는 변수들의 코탄젠트를 누적합니다:

```python
  # 입력과 중간 변수의 코탄젠트를 초기화합니다:
  xct = yct = act = bct = cct = 0.
  # 출력의 코탄젠트를 초기화합니다:
  fct = 1.
  # `ft = c + yt`를 처리합니다:
  cct += fct
  yct += fct
  # `c = a + b`를 처리합니다:
  act += cct
  bct += cct
  # `b = 2. * yt`를 처리합니다:
  yct += 2. * bct
  # `a = xt * 4.`를 처리합니다:
  xct += act * 4.
```

이 계산의 결과가 `xct = 4.`와 `yct = 3.`이며, 이 값이 함수 `f`의 편도함수라는 것을 확인할 수 있습니다.

JAX는 JVP 계산에 나타날 수 있는 각 프리미티브를 전치하는 방법을 알고 있습니다. 개념적으로, 프리미티브 `p(x, y, z)`가 상수 `x` 값에 대해 인자 `y`와 `z`에 선형이면, 예를 들어 `p(x, y, z) = y*cy + z*cz`이면, 이 프리미티브의 전치는 다음과 같습니다:

```python
p_transpose(out_ct, x, _, _) = (None, out_ct*cy, out_ct*cz)
```

`p_transpose`가 프리미티브 출력의 코탄젠트와 프리미티브의 각 인자에 대응하는 값을 받는다는 점에 주목하세요. 전치는 선형 인자에 대해서는 정의되지 않은 `_` 값을 받고, 다른 인자에 대해서는 실제 상수를 받습니다. 전치는 프리미티브의 각 인자에 대한 코탄젠트 값을 반환하며, 상수 인자에 대해서는 `None` 값을 반환합니다.

구체적으로는 다음과 같습니다:

```python
 add_transpose(out_ct, _, _) = (out_ct, out_ct)
 mult_transpose(out_ct, x, _) = (None, x * out_ct)
 mult_transpose(out_ct, _, y) = (out_ct * y, None)
```

```{code-cell}
@trace("multiply_add_transpose")
def multiply_add_transpose(ct, x, y, z):
  """Evaluates the transpose of a linear primitive.

  This method is only used when computing the backward gradient following
  `value_and_jvp`, and is only needed for primitives that are used in the JVP
  calculation for some other primitive. You need a transposition for `multiply_add_prim`,
  because you have used `multiply_add_prim` in the computation of the `output_tangent` in
  `multiply_add_value_and_jvp`.

  In this case, multiply_add is not a linear primitive. However, it is used linearly
  w.r.t. tangents in `multiply_add_value_and_jvp`:
       `output_tangent(xt, yt, zt) = multiply_add_prim(xt, y, multiply_add_prim(x, yt, zt))`.

  Always one of the first two multiplicative arguments is a constant.

  Args:
      ct: The cotangent of the output of the primitive.
      x, y, z: The values of the arguments. The arguments that are used linearly
        get an ad.UndefinedPrimal value. The other arguments get a constant
        value.

  Returns:
      A tuple with the cotangent of the inputs, with the value None
      corresponding to the constant arguments.
  """
  if not ad.is_undefined_primal(x):
    # 여기서는 multiply_add를 상수 "x"와 함께 사용합니다.
    assert ad.is_undefined_primal(y)
    ct_y = ad.Zero(y.aval) if type(ct) is ad.Zero else multiply_add_prim(x, ct, lax.full_like(x, 0))
    res = None, ct_y, ct
  else:
    # 여기서는 multiply_add를 상수 "y"와 함께 사용합니다.
    assert ad.is_undefined_primal(x)
    ct_x = ad.Zero(x.aval) if type(ct) is ad.Zero else multiply_add_prim(ct, y, lax.full_like(y, 0))
    res = ct_x, None, ct
  return res

ad.primitive_transposes[multiply_add_p] = multiply_add_transpose
```

이제 `grad`를 끝까지 실행할 수 있습니다:

```{code-cell}
assert jax.grad(square_add_prim)(2., 10.) == 4.
```

`multiply_add_transpose`가 두 번 호출되는 것에 주목하세요. 이 두 호출은 `multiply_add_value_and_jvp`에서 `output_tangent`를 계산할 때 `multiply_add_prim`을 두 번 사용한 것에 대응합니다. 첫 번째 전치 호출은 `multiply_add_prim`을 마지막으로 사용한 `multiply_add_prim(xt, y, ...)`에 대응하며, 여기서 `y`는 상수 `2.0`입니다.


#### 역방향 미분의 JIT 컴파일

`jit`이 없을 때는 `multiply_add_value_and_jvp`가 프라이멀 인자로 구체적인 값을 받았지만, 이제는 추상 평가에서 추상 값만 사용한다는 점에 주목하세요.

```{code-cell}
assert jax.jit(jax.grad(square_add_prim))(2., 10.) == 4.
```

### 배치 처리

배치 처리 변환은 원소별 계산을 벡터에 대한 계산으로 바꿉니다. 지금 바로 시도하면 `NotImplementedError`가 발생합니다:

```{code-cell}
:tags: [raises-exception]

# 인자가 스칼라 두 개가 아니라 벡터 두 개입니다.
with expectNotImplementedError():
  jax.vmap(square_add_prim, in_axes=0, out_axes=0)(np.array([2., 3.]),
                                               np.array([10., 20.]))
```

프리미티브의 배치 처리된 버전을 평가하는 방법을 JAX에 알려 주어야 합니다. 이 경우에는 `multiply_add_prim`이 이미 입력 벡터의 차원에 관계없이 원소별로 동작하므로, 배치 처리된 버전에서도 같은 `multiply_add_prim` 구현을 사용할 수 있습니다.

```{code-cell}
from jax.interpreters import batching

@trace("multiply_add_batch")
def multiply_add_batch(vector_arg_values, batch_axes):
  """Computes the batched version of the primitive.

  This must be a JAX-traceable function.

  Since the `multiply_add` primitive already operates pointwise on arrays of
  any rank, to batch it you can use the primitive itself. This works as long as
  all the inputs have the same shape and are batched along the same axis. The
  result is batched along the same axis as the inputs.

  Args:
    vector_arg_values: A tuple of three arguments, arrays of matching shape.
    batch_axes: The axes that are being batched. See vmap documentation.

  Returns:
    A tuple of the result, and the result axis that was batched.
  """
  assert batch_axes[0] == batch_axes[1]
  assert batch_axes[0] == batch_axes[2]
  _trace("Using multiply_add to compute the batch:")
  res = multiply_add_prim(*vector_arg_values)
  return res, batch_axes[0]


batching.primitive_batchers[multiply_add_p] = multiply_add_batch
```

```{code-cell}
assert np.allclose(jax.vmap(square_add_prim, in_axes=0, out_axes=0)(
  np.array([2., 3.]),
  np.array([10., 20.])),
  [14., 29.])
```

#### 배치 처리의 JIT 컴파일

다음은 배치 처리에 JIT 컴파일을 적용하는 예제입니다:

```{code-cell}
assert np.allclose(jax.jit(jax.vmap(square_add_prim, in_axes=0, out_axes=0))
                    (np.array([2., 3.]),
                     np.array([10., 20.])),
                    [14., 29.])
```
