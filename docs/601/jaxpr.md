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

(jax-internals-jaxpr)=
# jaxpr 언어

<!--* freshness: { reviewed: '2026-09-22' } *-->

jaxpr은 JAX가 내부에서 프로그램을 나타내는 데 쓰는 중간 표현(IR)입니다. 명시적 타입을 가진 1차(first-order) 함수형 언어이며, 대수적 정규형(ANF)을 따릅니다.

개념적으로 보면 {func}`jax.jit`이나 {func}`jax.grad` 같은 JAX 변환은 먼저 변환할 Python 함수를 트레이싱으로 특수화해 작고 다루기 쉬운 중간 형태로 만든 다음, 이를 변환별 해석 규칙에 따라 해석한다고 생각할 수 있습니다.

JAX가 이렇게 작은 소프트웨어 패키지에 이토록 강력한 기능을 담을 수 있는 이유 중 하나는, 익숙하고 유연한 프로그래밍 인터페이스(NumPy를 쓰는 Python)에서 출발하고, 계산의 본질을 추려 내 고차 기능이 제한된 단순한 정적 타입 표현식 언어로 만드는 힘든 일의 대부분을 실제 Python 인터프리터에 맡기기 때문입니다.

그 언어가 바로 jaxpr 언어입니다. jaxpr 항(term)의 구문은 다음과 같습니다:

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

모든 Python 프로그램을 이런 방식으로 처리할 수 있는 것은 아니지만, 알고 보면 많은 과학 계산 및 머신러닝 프로그램은 이렇게 처리할 수 있습니다.

계속하기 전에, 모든 JAX 변환이 위에서 설명한 대로 jaxpr을 실제로 만들지는 않는다는 점을 기억하세요. 미분이나 배치 처리 같은 일부 변환은 트레이싱 중에 점진적으로 적용됩니다. 그렇더라도 JAX가 내부에서 어떻게 동작하는지 이해하거나 JAX 트레이싱의 결과를 활용하려면 jaxpr을 이해하는 것이 유용합니다.

## `Jaxpr` 클래스

jaxpr은 타입이 지정된 매개변수(입력 변수)와 타입이 지정된 결과를 가진 함수를 나타냅니다. 결과는 입력 변수에만 의존하며, 바깥 스코프에서 캡처한 자유 변수는 없습니다. 입력과 출력에는 타입이 있고, JAX에서는 이를 추상 값(abstract value)으로 나타냅니다.

코드에서 jaxpr은 {class}`jax.extend.core.Jaxpr`의 인스턴스이며, {func}`jax.make_jaxpr`이 반환하는 것이 바로 이 객체입니다. 이 객체는 계산과 함께, 계산에서 사용하는 상수의 값을 `consts` 필드에 담고 있습니다(아래에서 설명합니다).

```{note}
이전 버전의 JAX에는 여기에 해당하는 클래스가 두 개 있었습니다. 상수 값이 없는 `Jaxpr`과, `Jaxpr`을 상수와 짝지은 `ClosedJaxpr`입니다. 둘이 병합되어 이제는 예전의 `ClosedJaxpr`처럼 동작하는 `Jaxpr`이라는 클래스 하나만 있습니다. `ClosedJaxpr`이라는 이름은 별칭으로 남아 있습니다.
```

jaxpr은 다음 문법에 따라 출력됩니다:

```
jaxpr ::= { lambda Var* ; Var*.
            let Eqn*
            in  ( Expr* ) }
```

여기서:

- jaxpr의 매개변수는 `;`으로 구분된 두 개의 변수 목록으로 표시됩니다:
    - 첫 번째 목록은 밖으로 끌어올려진 상수를 나타내기 위해 도입된 변수입니다. 이를 `constvars`라고 하며, 그 값은 jaxpr의 `consts` 필드에 있습니다.
    - 두 번째 목록은 `invars`라고 하는 변수로, 트레이싱된 Python 함수의 입력에 대응합니다.
- `Eqn*`은 방정식(equation)의 목록으로, 중간 표현식을 가리키는 중간 변수를 정의합니다. 각 방정식은 어떤 원자 표현식들에 프리미티브를 적용한 결과로 하나 이상의 변수를 정의합니다. 각 방정식은 입력 변수와 이전 방정식에서 정의한 중간 변수만 사용합니다.
- `Expr*`은 jaxpr의 출력이 되는 원자 표현식(리터럴 또는 변수)의 목록입니다.

방정식은 다음과 같이 출력됩니다:

```
Eqn  ::= Var+ = Primitive [ Param* ] Expr*
```

여기서:

- `Var+`는 프리미티브 호출의 출력으로 정의되는 하나 이상의 중간 변수입니다(일부 프리미티브는 여러 값을 반환할 수 있습니다). 전혀 사용되지 않는 출력은 `_`로 출력됩니다.
- `Expr*`은 0개 이상의 원자 표현식이며, 각각 변수이거나 리터럴 상수입니다. 리터럴은 `3.0:f32[]`처럼 타입과 함께 출력됩니다.
- `Param*`은 프리미티브에 전달되는 0개 이상의 이름 있는 매개변수이며, 대괄호 안에 출력됩니다. 각 매개변수는 `Name=Value` 형식으로 표시됩니다.

대부분의 jaxpr 프리미티브는 1차입니다(하나 이상의 Expr만 인자로 받습니다):

```
Primitive := add | sub | sin | mul | ...
```

가장 흔히 쓰이는 jaxpr 프리미티브는 {mod}`jax.lax` 모듈에 문서화되어 있습니다.

예를 들어, 다음은 아래의 `func1` 함수에서 만들어지는 jaxpr입니다:

```{code-cell}
from jax import make_jaxpr
import jax.numpy as jnp

def func1(first, second):
   temp = first + jnp.sin(second) * 3.
   return jnp.sum(temp)

print(make_jaxpr(func1)(jnp.zeros(8), jnp.ones(8)))
```

여기에는 constvars가 없고, `a`와 `b`는 입력 변수로서 각각 함수 매개변수 `first`와 `second`에 대응합니다. 스칼라 리터럴 `3.0`은 인라인으로 유지됩니다. `reduce_sum` 프리미티브에는 피연산자 `e` 외에 이름 있는 매개변수 `axes`와 `out_sharding`이 있습니다.

JAX를 호출하는 프로그램을 실행하면 jaxpr이 만들어지지만, Python 수준의 제어 흐름과 Python 수준의 함수는 평소처럼 실행된다는 점에 유의하세요. 따라서 Python 프로그램에 함수와 제어 흐름이 있다고 해서 결과로 나온 jaxpr에 제어 흐름이나 고차 기능이 반드시 들어 있는 것은 아닙니다.

예를 들어 `func3` 함수를 트레이싱할 때 JAX는 `inner` 호출과 조건문 `if second.shape[0] > 4`를 인라인하므로, 앞에서와 똑같은 jaxpr이 만들어집니다:

```{code-cell}
def func2(inner, first, second):
  temp = first + inner(second) * 3.
  return jnp.sum(temp)

def inner(second):
  if second.shape[0] > 4:
    return jnp.sin(second)
  else:
    assert False

def func3(first, second):
  return func2(inner, first, second)

print(make_jaxpr(func3)(jnp.zeros(8), jnp.ones(8)))
```

## pytree 처리하기

jaxpr에는 튜플 타입이 없고, 그 대신 프리미티브가 여러 입력을 받고 여러 출력을 만듭니다. 입력이나 출력이 구조화된 함수를 처리할 때 JAX는 이를 평탄화하며, jaxpr에는 입력의 목록과 출력의 목록으로 나타납니다. 자세한 내용은 {ref}`jax-101-pytrees` 문서를 참고하세요.

예를 들어 다음 코드는 앞에서 본 것과 똑같은 jaxpr을 만듭니다(입력 튜플의 원소마다 하나씩, 입력 변수가 두 개 있습니다):

```{code-cell}
def func4(arg):  # `arg`는 쌍입니다.
  temp = arg[0] + jnp.sin(arg[1]) * 3.
  return jnp.sum(temp)

print(make_jaxpr(func4)((jnp.zeros(8), jnp.ones(8))))
```

## 상수 변수

jaxpr의 일부 값은 상수입니다. 즉, 그 값이 jaxpr의 인자에 의존하지 않습니다. 이런 값이 스칼라이면 jaxpr 방정식에 직접 표시됩니다. 스칼라가 아닌 배열 상수는 최상위 jaxpr로 끌어올려지며, 거기서 상수 변수("constvars")에 대응합니다. 이 constvars가 jaxpr의 다른 매개변수("invars")와 다른 점은 관리상의 규약뿐입니다.


## 고차 JAX 프리미티브

jaxpr에는 고차 JAX 프리미티브가 몇 가지 있습니다. 이런 프리미티브는 하위 jaxpr을 포함하기 때문에 더 복잡합니다.


### `cond` 프리미티브(조건문)

JAX는 일반적인 Python 조건문을 트레이싱하면서 통과합니다. 조건식을 캡처해 동적으로 실행하려면 {func}`jax.lax.switch`와 {func}`jax.lax.cond` 생성자를 사용해야 하며, 시그니처는 다음과 같습니다:

```
lax.switch(index: int, branches: Sequence[A -> B], operand: A) -> B

lax.cond(pred: bool, true_body: A -> B, false_body: A -> B, operand: A) -> B
```

둘 다 내부에서 `cond`라는 프리미티브를 바인딩합니다. jaxpr의 `cond` 프리미티브는 더 일반적인 {func}`jax.lax.switch`의 시그니처를 따릅니다. 실행할 분기의 인덱스를 나타내는 정수를 받으며, 이 정수는 앞서 나오는 `clamp`를 통해 유효한 인덱스 범위로 제한됩니다.

예를 들면 다음과 같습니다:

```{code-cell}
from jax import lax

def one_of_three(index, arg):
  return lax.switch(index, [lambda x: x + 1.,
                            lambda x: x - 2.,
                            lambda x: x + 3.],
                    arg)

print(make_jaxpr(one_of_three)(1, 5.))
```

`cond` 프리미티브에는 매개변수가 하나 있습니다. 분기 함수에 대응하는 jaxpr들인 `branches`입니다. 이 예제에서 각 분기 함수는 `x`에 대응하는 입력 변수를 하나씩 받습니다.

위의 cond 프리미티브는 피연산자를 두 개 받습니다. 첫 번째(`d`)는 분기 인덱스이고, 다음의 `b`는 분기 인덱스로 선택된 `branches`의 jaxpr에 전달할 피연산자(`arg`)입니다.

다음은 {func}`jax.lax.cond`를 사용한 또 다른 예제입니다:

```{code-cell}
from jax import lax

def func7(arg):
  return lax.cond(arg >= 0.,
                  lambda xtrue: xtrue + 3.,
                  lambda xfalse: xfalse - 3.,
                  arg)

print(make_jaxpr(func7)(5.))
```

이 경우 불리언 조건은 정수 인덱스(0 또는 1)로 변환되고, `branches`는 거짓 분기 함수와 참 분기 함수에 이 순서대로 대응하는 jaxpr입니다. 여기서도 각 함수는 입력 변수를 하나씩 받으며, 각각 `xfalse`와 `xtrue`에 대응합니다.

다음 예제는 더 복잡한 상황을 보여 줍니다. 분기 함수의 입력이 튜플이고, `false` 분기 함수에 `constvar`로 끌어올려지는 상수 `jnp.array([1])`이 들어 있습니다.

```{code-cell}
def func8(arg1, arg2):  # `arg2`는 쌍입니다.
  return lax.cond(arg1 >= 0.,
                  lambda xtrue: xtrue[0],
                  lambda xfalse: jnp.array([1]) + xfalse[1],
                  arg2)

print(make_jaxpr(func8)(5., (jnp.zeros(1), 2.)))
```

### `while` 프리미티브

조건문과 마찬가지로 Python 반복문도 트레이싱 중에 인라인됩니다. 반복문을 캡처해 동적으로 실행하려면 여러 특수 연산 중 하나를 사용해야 합니다. {func}`jax.lax.while_loop`(프리미티브)와 {func}`jax.lax.fori_loop`(`while` 프리미티브를, 반복 횟수가 정적이면 `scan`을 생성하는 헬퍼)입니다:

```
lax.while_loop(cond_fun: (C -> bool), body_fun: (C -> C), init: C) -> C
lax.fori_loop(start: int, end: int, body: (int -> C -> C), init: C) -> C
```

위 시그니처에서 `C`는 루프의 "캐리" 값의 타입을 나타냅니다. 예를 들어 다음은 반복 횟수 `n`이 인자여서 정적이지 않은 `fori_loop`입니다:

```{code-cell}
import numpy as np

def func10(arg, n):
  ones = jnp.ones(arg.shape)  # 상수입니다.
  return lax.fori_loop(0, n,
                       lambda i, carry: carry + ones * 3. + arg,
                       arg + ones)

print(make_jaxpr(func10)(np.ones(16), 5))
```

`while` 프리미티브는 다음과 같이 5개의 인자 `c a 0 b d`를 받습니다:

- `cond_jaxpr`의 상수 0개(`cond_nconsts`가 0이므로)
- `body_jaxpr`의 상수 2개(`c`와 `a`)
- 캐리의 초깃값을 위한 매개변수 3개


### `scan` 프리미티브

JAX는 (형태가 정적으로 알려진) 배열의 원소에 대해 도는 특별한 형태의 루프를 지원합니다. 반복 횟수가 고정되어 있어서 이런 루프는 역방향으로 쉽게 미분할 수 있습니다. 이 루프는 {func}`jax.lax.scan` 함수로 만듭니다:

```
lax.scan(body_fun: (C -> A -> (C, B)), init_carry: C, in_arr: Array[A]) -> (C, Array[B])
```

이는 [Haskell 타입 시그니처](https://wiki.haskell.org/Type_signature)로 표기한 것입니다. `C`는 `scan` 캐리의 타입, `A`는 입력 배열의 원소 타입, `B`는 출력 배열의 원소 타입입니다.

예를 들어 아래의 `func11` 함수를 생각해 봅시다:

```{code-cell}
def func11(arr, extra):
  ones = jnp.ones(arr.shape)  #  상수
  def body(carry, aelems):
    # carry: 두 배열의 누적 내적
    # aelems: 두 배열에서 서로 대응하는 원소의 쌍
    ae1, ae2 = aelems
    return (carry + ae1 * ae2 + extra, carry)
  return lax.scan(body, 0., (arr, ones))

print(make_jaxpr(func11)(np.ones(16), 5.))
```

`jaxpr` 매개변수는 루프 본문이고, `length`는 반복 횟수이며, `reverse`는 끝에서부터 스캔할지 여부를 나타내고, `unroll`은 컴파일된 코드의 루프 펼치기(unrolling)를 제어합니다. `ft_in`과 `ft_out` 매개변수는 피연산자와 결과가 어떻게 묶이는지 기록합니다. `ft_in`은 피연산자를 상수, 캐리의 초깃값, 스캔 대상 배열로 나누고, `ft_out`은 결과를 캐리의 최종값과 쌓인 출력으로 나눕니다.

`scan` 프리미티브는 4개의 인자 `b 0.0 a c`를 받으며, 그중:

- 하나는 본문의 자유 변수입니다.
- 하나는 캐리의 초깃값입니다.
- 나머지 2개는 scan이 처리하는 배열입니다.


### `jit` 프리미티브

`jit` 프리미티브는 트레이싱되는 코드 안에서 {func}`jax.jit`을 적용한 함수를 호출할 때 생깁니다. 이 프리미티브는 하위 jaxpr을, 함수의 `name`과 입력 및 출력 샤딩 같은 매개변수와 함께 캡슐화합니다. (여기의 샤딩처럼 기본값을 가진 매개변수는 출력되지 않습니다.) 예를 들면 다음과 같습니다:

```{code-cell}
from jax import jit

def func12(arg):
  @jit
  def inner(x):
    return x + arg * jnp.ones(1)  # 안쪽 함수에 상수를 포함합니다.
  return arg + inner(arg - 2.)

print(make_jaxpr(func12)(1.))
```
