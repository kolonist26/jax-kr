---
jupytext:
  formats: ipynb,md:myst,py:light
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

```{raw-cell}

---
Copyright 2025 The JAX Authors.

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

# Autodidax2, 1부: 다시 밑바닥부터 만드는 JAX

+++

JAX가 어떻게 동작하는지 이해하고 싶다면 코드를 읽어 볼 수도 있습니다. 하지만 코드는 복잡하고, 딱히 그럴 만한 이유가 없는 경우도 많습니다. 이 노트북은 군더더기를 걷어 낸 버전을 소개합니다. 기본 원리에서 출발해 만든 최소한의 JAX입니다. 즐겁게 읽어 보세요!

+++

## 핵심 아이디어: 컨텍스트에 따른 해석

+++

JAX는 두 가지로 이루어집니다:
  1. 프리미티브(primitive) 연산의 집합 (대략 NumPy API에 해당)
  2. 그 프리미티브에 대한 인터프리터의 집합 (컴파일, 자동 미분(AD) 등)

이 최소 버전의 JAX에서는 덧셈과 곱셈이라는 두 가지 프리미티브 연산만으로 시작해, 인터프리터를 하나씩 추가하겠습니다. 다음과 같은 사용자 정의 함수가 있다고 합시다:

```{code-cell} ipython3
def foo(x):
  return mul(x, add(x, 3.0))
```

`foo`의 구현을 바꾸지 않고도 여러 가지 방식으로 해석할 수 있으면 좋겠습니다. 구체적인 값으로 평가하고, 미분하고, IR로 스테이징하고, 컴파일하는 등의 일을 하고 싶은 것입니다.

+++

방법은 이렇습니다. 각 해석마다, 프리미티브 연산별 처리 규칙을 갖춘 `Interpreter` 객체를 정의합니다. *현재* 인터프리터는 전역 컨텍스트 변수로 관리합니다. 사용자가 호출하는 함수 `add`와 `mul`은 현재 인터프리터로 디스패치합니다. 프로그램이 시작될 때 현재 인터프리터는 "평가" 인터프리터로, 평범한 구체적 데이터에 대해 연산을 평가하기만 합니다. 지금까지의 내용을 코드로 옮기면 다음과 같습니다.

```{code-cell} ipython3
from enum import Enum, auto
from contextlib import contextmanager
from typing import Any

# 프리미티브 연산의 전체 (닫힌) 집합
class Op(Enum):
  add = auto()  # 부동소수점 덧셈
  mul = auto()  # 부동소수점 곱셈

# 인터프리터에는 각 프리미티브 연산을 처리하는 규칙이 있습니다.
class Interpreter:
  def interpret_op(self, op: Op, args: tuple[Any, ...]):
    assert False, "subclass should implement this"

# 첫 번째 인터프리터는 "평가 인터프리터"로, 평범한 구체적 평가를
# 수행합니다.
class EvalInterpreter:
  def interpret_op(self, op, args):
    assert all(isinstance(arg, float) for arg in args)
    match op:
      case Op.add:
        x, y = args
        return x + y
      case Op.mul:
        x, y = args
        return x * y
      case _:
        raise ValueError(f"Unrecognized primitive op: {op}")

# 처음에 현재 인터프리터는 평가 인터프리터입니다.
current_interpreter = EvalInterpreter()

# 현재 인터프리터를 일시적으로 바꾸는 컨텍스트 매니저
@contextmanager
def set_interpreter(new_interpreter):
  global current_interpreter
  prev_interpreter = current_interpreter
  try:
    current_interpreter = new_interpreter
    yield
  finally:
    current_interpreter = prev_interpreter

# 사용자가 호출하는 함수 `mul`과 `add`는 현재 인터프리터로 디스패치합니다.
def add(x, y): return current_interpreter.interpret_op(Op.add, (x, y))
def mul(x, y): return current_interpreter.interpret_op(Op.mul, (x, y))
```

이제 평범한 구체적 입력으로 `foo`를 호출해 결과를 볼 수 있습니다:

```{code-cell} ipython3
print(foo(2.0))
```

## 여담: 순방향 모드 자동 미분

+++

두 번째 인터프리터로는 순방향 모드 자동 미분(AD)을 만들어 보겠습니다. 순방향 모드 AD를 처음 접하는 분을 위해 간단히 소개합니다. 이미 알고 있다면 "JVP 인터프리터" 절로 건너뛰세요.

+++

`x=2.0`에서 평가한 `foo(x)`의 도함수가 궁금하다고 합시다. 유한 차분으로 근사할 수 있습니다:

```{code-cell} ipython3
print((foo(2.00001) - foo(2.0)) / 0.00001)
```

예상대로 답은 7.0에 가깝습니다. 하지만 이 방식으로 계산하려면 함수를 두 번 평가해야 했습니다(반올림 오차와 절단 오차는 말할 것도 없습니다). 그런데 재미있는 점이 있습니다. 한 번의 평가만으로도 답을 거의 얻을 수 있습니다:

```{code-cell} ipython3
print(foo(2.00001))
```

우리가 찾는 답 7.0이 바로 저 하찮아 보이는 끝자리 숫자들 속에 있습니다!

+++

무슨 일이 일어나고 있는지 이렇게 생각해 볼 수 있습니다. `foo`에 처음 전달한 인자 `2.00001`은 두 가지 데이터, 즉 "프라이멀(primal)" 값 2.0과 "탄젠트(tangent)" 값 `1.0`을 담고 있습니다. 이 프라이멀-탄젠트 쌍의 표현인 `2.00001`은 탄젠트에 고정된 작은 엡실론 `1e-5`를 곱해 프라이멀과 더한 값입니다. `foo(2.00001)`을 평범하게 평가하면 이 프라이멀-탄젠트 쌍이 전파되어 결과로 `10.0000700001`이 나옵니다. 프라이멀 성분과 탄젠트 성분은 크기가 충분히 떨어져 있으므로, 끝에 있는 약 1e-10의 절단 오차를 무시하면 결과를 눈으로 보고 프라이멀-탄젠트 쌍 (10.0, 7.0)으로 해석할 수 있습니다.

+++

순방향 모드 미분의 아이디어는 같은 일을 하되 정확하고 명시적으로 하자는 것입니다(부동소수점 숫자를 눈으로 들여다보는 방법은 규모를 키우기 어렵습니다). 프라이멀-탄젠트 쌍을 부동소수점 숫자 하나에 합쳐 넣는 대신 실제 쌍으로 표현하겠습니다. 그리고 프리미티브 연산마다 이 프라이멀-탄젠트 쌍을 어떻게 전파할지 기술하는 규칙을 둡니다. 두 프리미티브의 규칙을 도출해 봅시다.

+++

덧셈은 쉽습니다. `x = xp + xt * eps`이고 `y = yp + yt * eps`일 때 `x + y`를 생각해 봅시다("p"는 "프라이멀(primal)", "t"는 "탄젠트(tangent)"를 뜻합니다):

     x + y = (xp + xt * eps) + (yp + yt * eps)
           =   (xp + yp)             # 프라이멀 성분
             + (xt + yt) * eps       # 탄젠트 성분

결과는 `eps`에 대한 1차 다항식이며, 여기서 프라이멀-탄젠트 쌍이 (xp + yp, xt + yt)임을 바로 읽어 낼 수 있습니다.

+++

곱셈은 더 흥미롭습니다:

     x * y = (xp + xt * eps) * (yp + yt * eps)
           =    (xp * yp)                        # 프라이멀 성분
              + (xp * yt + xt * yp) * eps        # 탄젠트 성분
              + (xt * yt)           * eps * eps  # 이차 성분, eps->0 극한에서 사라짐

이번에는 2차 다항식이 되었습니다. 하지만 엡실론이 0으로 가면 이차항이 사라지고 프라이멀-탄젠트 쌍은 그냥 `(xp * yp, xp * yt + xt * yp)`가 됩니다(앞에서 유한한 `eps`를 사용한 예제에 1e-10의 "절단 오차"가 있었던 것은 이 항이 사라지지 않았기 때문입니다).

+++

이를 코드로 옮기면, 덧셈과 곱셈에 대한 순방향 AD 규칙을 작성하고 이 규칙으로 `foo`를 표현할 수 있습니다:

```{code-cell} ipython3
from dataclasses import dataclass

# 프라이멀-탄젠트 쌍은 관례적으로 "이원수(dual number)"라고 부릅니다
@dataclass
class DualNumber:
  primal  : float
  tangent : float

def add_dual(x : DualNumber, y: DualNumber) -> DualNumber:
  return DualNumber(x.primal + y.primal, x.tangent + y.tangent)

def mul_dual(x : DualNumber, y: DualNumber) -> DualNumber:
  return DualNumber(x.primal * y.primal, x.primal * y.tangent + x.tangent * y.primal)

def foo_dual(x : DualNumber) -> DualNumber:
  return mul_dual(x, add_dual(x, DualNumber(3.0, 0.0)))

print (foo_dual(DualNumber(2.0, 1.0)))
```

잘 됩니다! 하지만 덧셈과 곱셈의 `_dual` 버전을 사용하도록 `foo`를 다시 작성하는 일은 조금 지루했습니다. 이제 본 프로그램으로 돌아가, 앞에서 만든 해석 장치로 이 재작성을 자동으로 해 봅시다.

+++

## JVP 인터프리터

+++

평범한 값 대신 이 이원수를 전파하는 새 인터프리터 `JVPInterpreter`("JVP"는 "야코비안-벡터 곱(Jacobian-vector product)"의 약자)를 만들겠습니다. `JVPInterpreter`에는 이원수에 대해 동작하는 'add'와 'mul' 메서드가 있습니다. 이 메서드들은 필요에 따라 `JVPInterpreter.lift`를 호출해 상수 인자를 이원수로 변환합니다. 위에서 직접 다시 작성한 버전에서는 리터럴 `3.0`을 `DualNumber(3.0, 0.0)`으로 바꾸는 방식으로 이 일을 했습니다.

```{code-cell} ipython3
# 위의 DualNumber와 비슷하지만, 자신이 속한 인터프리터를 가리키는 포인터도
# 있다는 점이 다릅니다. 이 포인터는 고차 미분에서 "섭동 혼동(perturbation
# confusion)"을 피하는 데 필요합니다.
@dataclass
class TaggedDualNumber:
  interpreter : Interpreter
  primal  : float
  tangent : float

class JVPInterpreter(Interpreter):
  def __init__(self, prev_interpreter: Interpreter):
    # 이 인터프리터가 처음 호출되었을 때 현재 인터프리터였던 것을 가리키는
    # 포인터를 보관합니다. 우리의 규칙은 바로 그 컨텍스트에서
    # 실행되어야 합니다.
    self.prev_interpreter = prev_interpreter

  def interpret_op(self, op, args):
    args = tuple(self.lift(arg) for arg in args)
    with set_interpreter(self.prev_interpreter):
      match op:
        case Op.add:
          # 여기서 `add`와 `mul`을 사용한다는 점에 주목하세요. 앞에서 정의한,
          # 인터프리터로 디스패치하는 함수들입니다.
          x, y = args
          return self.dual_number(
              add(x.primal, y.primal),
              add(x.tangent, y.tangent))

        case Op.mul:
          x, y = args
          x = self.lift(x)
          y = self.lift(y)
          return self.dual_number(
              mul(x.primal, y.primal),
              add(mul(x.primal, y.tangent), mul(x.tangent, y.primal)))

  def dual_number(self, primal, tangent):
    return TaggedDualNumber(self, primal, tangent)

  # 상수 값(이 인터프리터에 대해 상수인 값)을 TaggedDualNumber로
  # 끌어올립니다(lift).
  def lift(self, x):
    if isinstance(x, TaggedDualNumber) and x.interpreter is self:
      return x
    else:
      return self.dual_number(x, 0.0)

def jvp(f, primal, tangent):
  jvp_interpreter = JVPInterpreter(current_interpreter)
  dual_number_in = jvp_interpreter.dual_number(primal, tangent)
  with set_interpreter(jvp_interpreter):
    result = f(dual_number_in)
  dual_number_out = jvp_interpreter.lift(result)
  return dual_number_out.primal, dual_number_out.tangent

# 한번 써 봅시다:
print(jvp(foo, 2.0, 1.0))

# 인터프리터가 중첩되는 경우를 세심하게 고려했기 때문에, 고차 AD가
# 별도 작업 없이 바로 동작합니다:

def derivative(f, x):
  _, tangent = jvp(f, x, 1.0)
  return tangent

def nth_order_derivative(n, f, x):
  if n == 0:
    return f(x)
  else:
    return derivative(lambda x: nth_order_derivative(n-1, f, x), x)
```

```{code-cell} ipython3
print(nth_order_derivative(0, foo, 2.0))
```

```{code-cell} ipython3
print(nth_order_derivative(1, foo, 2.0))
```

```{code-cell} ipython3
print(nth_order_derivative(2, foo, 2.0))
```

```{code-cell} ipython3
# `foo`는 2차 다항식일 뿐이므로 나머지는 모두 0입니다
print(nth_order_derivative(3, foo, 2.0))
```

```{code-cell} ipython3
print(nth_order_derivative(4, foo, 2.0))
```

여기에는 짚어 볼 만한 미묘한 점이 몇 가지 있습니다. 첫째, 어떤 것이 미분에 대해 상수인지 어떻게 알 수 있을까요? "이원수가 아닐 때, 그리고 그럴 때만 상수다"라고 말하고 싶을 수 있습니다. 하지만 실제로는 *다른* JVPInterpreter가 만든 이원수도 지금 처리 중인 JVPInterpreter에 대해서는 상수로 봐야 합니다. `JVPInterpreter.lift`에 `x.interpreter is self` 검사가 필요한 이유가 바로 이것입니다. 이런 상황은 여러 JVPInterpreter가 스코프에 있는 고차 미분에서 발생합니다. 다른 인터프리터의 이원수를 실수로 상수가 아닌 것으로 해석하는 이런 종류의 버그를 문헌에서는 "섭동 혼동(perturbation confusion)"이라고 부르기도 합니다. 다음은 `JVPInterpreter.lift`에 `and x.interpreter is self` 검사가 없었다면 잘못된 답을 냈을 예제 프로그램입니다.

```{code-cell} ipython3
def f(x):
  # g는 (무시되는) 인자 `y`에 대해 상수입니다. 도함수는 0이어야 하지만,
  # 서로 다른 인터프리터에서 온 섭동을 구별하지 않으면
  # AD가 잘못된 결과를 냅니다.
  def g(y):
    return x
  should_be_zero = derivative(g, 0.0)
  return mul(x, should_be_zero)

print(derivative(f, 0.0))
```

미묘한 점이 하나 더 있습니다. `JVPInterpreter.add`와 `JVPInterpreter.mul`은 이원수의 덧셈과 곱셈을 프라이멀 성분과 탄젠트 성분의 덧셈과 곱셈으로 기술합니다. 하지만 여기에 평범한 `+`와 `*`를 쓰지는 않습니다. 대신 현재 인터프리터로 디스패치하는 자체 `add`와 `mul` 함수를 사용합니다. 이 함수들을 호출하기 전에 현재 인터프리터를 *이전* 인터프리터, 즉 `JVPInterpreter`가 처음 호출되었을 때 현재 인터프리터였던 것으로 설정합니다. 이렇게 하지 않으면 `add`와 `mul`이 `JVPInterpreter`로 끝없이 디스패치하면서 무한 재귀에 빠집니다. 평범한 `+`와 `*` 대신 자체 `add`와 `mul`을 사용하면 이런 인터프리터를 중첩해 고차 AD를 할 수 있다는 장점이 있습니다.

+++

이쯤 되면 이런 의문이 들 수 있습니다. 결국 연산자 오버로딩을 다시 발명한 것 아닌가요? Python은 중위 연산자 `+`와 `*`를 오버로딩해 인자의 `__add__`와 `__mul__`로 디스패치합니다. 이렇게 인터프리터를 동원하는 대신 그 메커니즘을 쓸 수는 없었을까요? 사실 쓸 수 있습니다. 실제로 초기 자동 미분(AD) 문헌에서는 이런 방식의 AD 구현을 "연산자 오버로딩"이라는 용어로 설명합니다. 한 가지 짚어 둘 점은 Python의 내장 오버로딩에만 의존할 수는 없다는 것입니다. 내장 오버로딩으로는 몇 안 되는 내장 중위 연산자만 오버로딩할 수 있지만, 궁극적으로는 `sin`과 `cos` 같은 numpy 수준의 연산도 오버로딩하고 싶기 때문입니다. 그래서 자체 메커니즘이 필요합니다.

+++

하지만 더 중요한 차이가 있습니다. 전통적인 Python 방식의 오버로딩은 *데이터*를 기준으로 하지만, 여기서의 디스패치는 *컨텍스트*를 기준으로 합니다. 사실 이는 JAX에서도 최근에 이루어진 변화입니다. 초창기 JAX는 전통적인 데이터 기반 오버로딩에 더 가까웠습니다. 어떤 연산에 대한 인터프리터(JAX 용어로는 "트레이스(trace)")를 그 연산의 인자에 붙어 있는 데이터를 바탕으로 선택했습니다. 이후 인터프리터 디스패치를 결정할 때 데이터보다 컨텍스트에 점점 더 의존하도록 서서히 바꿔 왔습니다(omnistaging [링크], stackless [링크]). 데이터 기반 해석보다 컨텍스트 기반 해석을 선호하는 이유는 구현이 훨씬 단순해지기 때문입니다.

+++

그렇기는 해도 Python의 내장 오버로딩 메커니즘 *역시* 활용하고 싶습니다. 그러면 `add(..)`와 `mul(..)`을 일일이 쓰는 대신 중위 연산자 `+`와 `*`를 사용하는 문법적 편의를 누릴 수 있습니다. 하지만 이 문제는 당분간 미뤄 두겠습니다.

+++

# 3. 타입 없는 IR로 스테이징하기

+++

지금까지 살펴본 두 가지 프로그램 변환, 즉 평가와 JVP는 모두 입력 프로그램을 위에서 아래로 순회합니다. 평범한 평가와 같은 순서로 연산을 하나씩 방문합니다. 위에서 아래로 진행하는 변환은 즉시, 다시 말해 "온라인"으로 구현할 수 있어 편리합니다. 프로그램을 위에서 아래로 평가하면서 필요한 변환을 그때그때 수행할 수 있다는 뜻입니다. 프로그램 전체를 한꺼번에 볼 일은 없습니다.

+++

하지만 모든 변환이 이런 식으로 동작하지는 않습니다. 예를 들어 죽은 코드 제거(dead-code elimination)는 아래에서 위로 순회해야 합니다. 올라가면서 사용 통계를 수집하고, 결과가 쓰이지 않는 순수 연산을 제거합니다. 아래에서 위로 진행하는 또 다른 변환으로는 역방향 모드 AD를 구현하는 데 사용하는 AD 전치가 있습니다. 이런 변환에서는 먼저 프로그램을 IR(내부 표현)로 "스테이징"해야 합니다. IR은 프로그램을 나타내는 데이터 구조이며, 원하는 어떤 순서로든 순회할 수 있습니다. Python 프로그램에서 이 IR을 만드는 것이 세 번째이자 마지막 인터프리터의 목표입니다.

+++

먼저 IR을 정의합시다. 우선은 타입 없는 ANF IR을 만들겠습니다. 함수(JAX에서는 IR 함수를 "jaxpr"이라고 부릅니다)에는 형식 매개변수 목록, 연산 목록, 반환값이 있습니다. 연산의 각 인자는 변수 또는 리터럴인 "원자(atom)"여야 합니다. 함수의 반환값도 원자입니다.

```{code-cell} ipython3
Var = str           # 타입 없는 이 IR에서 변수는 그냥 문자열입니다
Atom = Var | float  # 원자(연산의 인자)는 변수이거나 (float) 리터럴일 수 있습니다

# 방정식 - `z = mul(x, y)` 같은 IR의 한 줄
@dataclass
class Equation:
  var  : Var         # 결과의 변수 이름
  op   : Op          # 적용하는 프리미티브 연산
  args : tuple[Atom] # 프리미티브 연산을 적용할 인자들

# IR 함수는 "JAX 표현식(JAX expression)"을 줄여 "Jaxpr"이라고 부릅니다
@dataclass
class Jaxpr:
  parameters : list[Var]      # 함수의 형식 매개변수(인자)
  equations  : list[Equation] # 함수의 본문, 명령어/방정식의 목록
  return_val : Atom           # 함수의 반환값

  def __str__(self):
    lines = []
    lines.append(', '.join(b for b in self.parameters) + ' ->')
    for eqn in self.equations:
      args_str = ', '.join(str(arg) for arg in eqn.args)
      lines.append(f'  {eqn.var} = {eqn.op}({args_str})')
    lines.append(self.return_val)
    return '\n'.join(lines)
```

Python 함수에서 IR을 만들기 위해 `StagingInterpreter`를 정의합니다. 이 인터프리터는 각 연산을 받아, 지금까지 본 모든 연산을 담아 점점 늘어나는 목록에 추가합니다:

```{code-cell} ipython3
class StagingInterpreter(Interpreter):
  def __init__(self):
    self.equations = []         # 지금까지 본 모든 연산의 가변 목록
    self.name_counter = 0  # 고유한 이름을 생성하기 위한 카운터

  def fresh_var(self):
    self.name_counter += 1
    return "v_" + str(self.name_counter)

  def interpret_op(self, op, args):
    binder = self.fresh_var()
    self.equations.append(Equation(binder, op, args))
    return binder

def build_jaxpr(f, num_args):
  interpreter = StagingInterpreter()
  parameters = tuple(interpreter.fresh_var() for _ in range(num_args))
  with set_interpreter(interpreter):
    result = f(*parameters)
  return Jaxpr(parameters, interpreter.equations, result)
```

이제 Python 프로그램의 IR을 만들어 출력할 수 있습니다:

```{code-cell} ipython3
print(build_jaxpr(foo, 1))
```

연산을 하나씩 순회하는 명시적 인터프리터를 작성해 이 IR을 평가할 수도 있습니다:

```{code-cell} ipython3
def eval_jaxpr(jaxpr, args):
  # 변수를 값에 매핑하는 환경
  env = dict(zip(jaxpr.parameters, args))
  def eval_atom(x): return env[x] if isinstance(x, Var) else x
  for eqn in jaxpr.equations:
    args = tuple(eval_atom(x) for x in eqn.args)
    env[eqn.var] = current_interpreter.interpret_op(eqn.op, args)
  return eval_atom(jaxpr.return_val)

print(eval_jaxpr(build_jaxpr(foo, 1), (2.0,)))
```

이 인터프리터는 `current_interpreter.interpret_op`를 사용해 작성했습니다. 따라서 해석 가능한 Python 프로그램에서 IR로, 다시 해석 가능한 Python 프로그램으로 완전히 한 바퀴를 돈 셈입니다. 결과가 "해석 가능"하므로 다시 미분하거나, 스테이징하거나, 원하는 무엇이든 할 수 있습니다:

```{code-cell} ipython3
print(jvp(lambda x: eval_jaxpr(build_jaxpr(foo, 1), (x,)), 2.0, 1.0))
```

## 다음 편에서는...

+++

이 튜토리얼의 1부는 여기까지입니다. 프리미티브 두 개와 인터프리터 세 개, 그리고 이들을 엮는 트레이싱(tracing) 메커니즘을 만들었습니다. 다음 부에서는 float 이외의 타입, 오류 처리, 컴파일, 역방향 모드 AD, 고차 프리미티브를 추가합니다. 2부는 구성이 다르다는 점에 유의하세요. 코드 의존성(예: 데이터 구조는 사용하기 전에 정의해야 함)과 교육적 의존성(개념은 구현하기 전에 소개해야 함)을 모두 지키는 위에서 아래로의 순서를 고집하는 대신, 어떤 순서로든 읽을 수 있는 단일 파일로 구성합니다.
