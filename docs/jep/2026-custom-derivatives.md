# JAX로 변환 가능한 함수를 위한 커스텀 JVP/VJP 규칙

이 문서는 `jax.custom_jvp`와 `jax.custom_vjp`의 설계와 구현에 담긴 생각을 설명하는 설계 문서입니다. 사용자를 위한 문서는 [튜토리얼 노트북](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html)을 참고하세요.

JAX에서 미분 규칙을 정의하는 방법은 두 가지입니다:
1. `jax.custom_jvp`와 `jax.custom_vjp`를 사용해, 이미 JAX로 변환할 수 있는 Python 함수에 커스텀 미분 규칙을 정의합니다.
2. 새로운 `core.Primitive` 인스턴스와 그에 대한 모든 변환 규칙을 정의합니다. 예를 들어 솔버, 시뮬레이터, 범용 수치 계산 시스템 같은 다른 시스템의 함수를 호출할 때 사용합니다.

이 문서는 #1만 다룹니다.

## 목차

* [목표](#목표)
* [목표가 아닌 것](#목표가-아닌-것)
* [주요 문제 설명](#주요-문제-설명)
  * [vmap이 커스텀 JVP를 제거하는 의미론 문제](#vmap이-커스텀-jvp를-제거하는-의미론-문제)
  * [Python 유연성 문제](#python-유연성-문제)
* [해결 아이디어](#해결-아이디어)
* [구현 참고 사항](#구현-참고-사항)

## 목표

우리는 **사용자가** 자신의 코드에서 순방향 모드 미분과 역방향 모드 미분 중 하나 또는 둘 다의 동작을 원하는 대로 정의할 수 있기를 바랍니다. 이 기능은 다음 조건을 만족해야 합니다.
1. 동작 방식과 다른 JAX 변환과의 조합 방식에 *명확하고 일관된 의미론이* 있어야 합니다.
2. [Autograd](https://github.com/hips/autograd)와 [PyTorch](https://pytorch.org)에서와 같은 사용 사례와 워크플로를 *유연하게* 지원해야 합니다. 여기에는 Python 제어 흐름의 미분과 NaN 디버깅 워크플로도 포함됩니다.

**JAX 개발자로서** 우리는 [`logit`](https://github.com/jax-ml/jax/blob/01039299304b148b405ef9b9fa5e82bbb527471d/jax/scipy/special.py#L83)이나 [`expit`](https://github.com/jax-ml/jax/blob/01039299304b148b405ef9b9fa5e82bbb527471d/jax/scipy/special.py#L91) 같은 라이브러리 함수를 작성하고 싶습니다. 이런 함수는 다른 프리미티브로 정의되지만 미분에서는 프리미티브처럼 동작합니다. 즉, 수치적으로 더 안정적이거나 성능이 더 좋을 수 있는 커스텀 미분 규칙을 따로 정의하고 싶은 함수입니다. 특히 `logit`이나 `expit` 같은 함수에 `vmap`이나 `jit` 규칙까지 지정해야 하는 상황은 피하고 싶습니다.

더 나아간 목표로, `fixed_point`, `odeint` 같은 고차 함수에 커스텀 미분 규칙을 추가하려는 고급 사용자에게도 JAX가 훌륭한 환경이 되기를 바랍니다. 이 설계 문서가 그 문제를 해결하지는 않지만, 좋은 해결책의 가능성을 막지는 않는다는 확신은 얻고자 합니다.

즉, 주요 목표는 다음과 같습니다.
1. vmap이 커스텀 JVP를 제거하는 의미론 문제를 해결합니다([#1249](https://github.com/jax-ml/jax/issues/1249)).
2. 커스텀 VJP에서 Python을 사용할 수 있게 합니다. 예를 들어 NaN을 디버깅할 때 필요합니다([#1275](https://github.com/jax-ml/jax/issues/1275)).

부차적인 목표는 다음과 같습니다.

3. 사용자 경험을 정리하고 단순화합니다(심볼릭 영, kwargs 등).
4. 사용자가 `fixed_point`, `odeint`, `root` 등을 쉽게 추가할 수 있는 환경에 한 걸음 다가갑니다.

전체적으로는 [#116](https://github.com/jax-ml/jax/issues/116), [#1097](https://github.com/jax-ml/jax/issues/1097), [#1249](https://github.com/jax-ml/jax/issues/1249), [#1275](https://github.com/jax-ml/jax/issues/1275), [#1366](https://github.com/jax-ml/jax/issues/1366), [#1723](https://github.com/jax-ml/jax/issues/1723), [#1670](https://github.com/jax-ml/jax/issues/1670), [#1875](https://github.com/jax-ml/jax/issues/1875), [#1938](https://github.com/jax-ml/jax/issues/1938)을 종료하고, ([#636](https://github.com/jax-ml/jax/issues/636), [#818](https://github.com/jax-ml/jax/issues/818) 등에서 만들어진) custom_transforms 메커니즘을 대체하고자 합니다.

## 목표가 아닌 것

다음은 우리가 달성하려는 목표가 **아닙니다**:
1. `custom_transforms` 메커니즘은 변환 종류에 상관없이 동작을 커스터마이즈하는 방법을 제공하고자 했습니다. 원칙적으로는(실제로 쓰인 적은 거의 없지만) 사용자가 어떤 변환이든 규칙을 원하는 대로 정의하고, 나머지 변환에서는 "투명한" 동작을 어떻게든 물려받게 하려는 것이었습니다. **우리는 그 대신 미분(JVP와 VJP 각각)에 대한 커스터마이즈 문제만 해결할 것입니다.** 실제로 요청이 있었던 것은 미분뿐이며, 미분에 특화하면 복잡성을 줄이고 유연성을 높일 수 있습니다. 모든 규칙을 제어하려면 프리미티브를 작성하면 됩니다.
2. 사용자 측면의 유연성과 명확성, 구현 측면의 단순성보다 **수학적 아름다움을 우선하지 않습니다.** 특히 커스텀 VJP 시그니처 `a -> (b, CT b --o CT a)`는 수학적으로 보기 좋지만, 반환 타입에 클로저가 있어서 Python 메커니즘으로 구현하기 어렵다면 잔차(residual)를 좀 더 명시적으로 다루는 방식을 택해도 괜찮습니다.
3. **직렬화 지원**, 즉 스테이징되어 직렬화된 프로그램 표현을 불러와 단순히 평가하는 데 그치지 않고 JAX 변환까지 추가로 적용할 수 있게 하는 일은 현재 이 커스텀 JVP/VJP 변환 규칙의 범위 밖입니다. 직렬화는 계산의 표현을 저장해 두려는(그리고 불러온 뒤 변환하려는) 연구자뿐 아니라, jaxpr 변환을 Python 밖에서 구현하거나 jaxpr을 MLIR 방언(dialect)으로 만드는 것 같은 향후 고려 사항에도 유용할 수 있습니다. 이 설계에서는 직렬화를 목표에서 제외하므로, Python 호출 가능 객체를 어디에 담아 둘 수 있는지에 대한 제약이 줄어듭니다.

## 주요 문제 설명

### vmap이 커스텀 JVP를 제거하는 의미론 문제

vmap이 커스텀 JVP를 제거하는 의미론 문제란, `custom_transforms` 규칙이 있는 함수의 미분과 vmap이 제대로 조합되지 않는 문제입니다:

```python
# 대체될 기존 custom_transforms API
@jax.custom_transforms
def f(x):
  return 2. * x

# f_vjp :: a -> (b, CT b --o CT a)
def f_vjp(x):
  return f(x), lambda g: 3. * x  # 2가 아니라 3

jax.defvjp_all(f, f_vjp)

grad(f)(1.)  # 3.
vmap(grad(f))(np.ones(4))  # [3., 3., 3., 3.]
grad(lambda x: vmap(f)(x).sum())(np.ones(4))  # [2., 2., 2., 2.]
```

vmap의 grad를 구하는 마지막 줄에서 예상과 다른 결과가 나옵니다! 일반적으로 `vmap`을 비롯해 미분이 아닌 변환을 적용하면 커스텀 미분 규칙이 제거되는 효과가 있습니다. (커스텀 VJP 규칙이 정의되어 있을 때 `jvp`를 적용하면 실패합니다.)

이 문제가 생기는 이유는 변환이 재작성(rewrite)과 비슷하기 때문입니다. `vmap` 변환은 커스텀 규칙이 있는 새로 도입된 프리미티브를 더 이상 호출하지 않도록 사실상 함수를 재작성합니다(그래서 `grad`가 커스텀 규칙의 결과를 내놓지 않습니다). 좀 더 자세히 설명하면, `custom_transforms` 메커니즘은 `f(x)`를 평가할 때 다음 함수가 적용되도록 설정합니다.

```
{ lambda  ; ; a.
  let b = f_primitive a
  in [b] }
```

여기서 `f_primitive`는 커스텀 VJP 규칙이 연결된 새로운 프리미티브입니다(모든 `custom_transforms` 함수마다, 실제로는 함수를 호출할 때마다 도입됩니다). `grad(f)(x)`를 평가하면 미분 메커니즘이 `f_primitive`를 만나 커스텀 규칙으로 처리합니다.

하지만 `f_primitive`는 `vmap`에 대해 *투명합니다*. 즉 `vmap`은 `f_primitive`의 정의에 대해 (사실상 인라인하여) 동작하므로, 함수 `vmap(f)`는 사실상 다음과 같습니다.

```
{ lambda  ; ; a.
  let b = mul 2. a
  in [b] }
```

말로 풀면, `vmap`은 함수를 그 바탕이 되는 프리미티브와 이들의 변환 규칙으로 재작성하면서 `f_primitive`를 완전히 제거합니다.


더 일반적으로 말하면, **`vmap(f)`의 의미론은 f를 호출하는 것으로 정의되므로, 커스텀 미분 규칙을 제거하는 것은 의미론적으로 일관되지 않습니다**. 즉, 다음과 같이 정의하므로

```python
vmap(f)(xs) == np.stack([f(x) for x in xs])
```

다음이 성립해야 합니다.

```python
jvp(vmap(f))(xs) == jvp(lambda xs: np.stack([f(x) for x in xs]))
```

하지만 `f`에 커스텀 미분 규칙이 정의되어 있으면 이 성질이 지켜지지 않습니다. 오른쪽 식에서는 커스텀 미분 규칙이 사용되지만 왼쪽 식에서는 사용되지 않기 때문입니다.

이 문제는 `vmap`에만 국한되지 않습니다. 함수 `f`를 변환하는 의미론이 원래 함수를 다른 함수로 재작성하는 것이 아니라 함수 `f`를 호출하는 것으로 정의되는 모든 변환에 적용됩니다. `mask` 변환도 이 부류에 속합니다. 미분 변환과, 모든 단항 함수를 코사인으로 바꾸는 가상의 변환은 이 부류에 속하지 않습니다.

(커스텀 `vmap` 규칙 같은 다른 커스텀 규칙과의 상호작용은 더욱 복잡해질 가능성이 높습니다. 이는 `custom_transforms`의 문제 설정이 지나치게 넓다는 점을 시사합니다.)

### Python 유연성 문제

[Autograd](https://github.com/hips/autograd)나 [PyTorch](https://pytorch.org)와 마찬가지로, 그리고 TF1과는 달리, JAX에서 Python 함수의 미분은 함수가 실행되고 트레이싱되는 동안 수행됩니다. 사용자들은 몇 가지 이유로 이 동작을 무척 좋아합니다.

**첫 번째이자 가장 중요한 이유는 수치를 검사하거나 NaN을 잡아내는 것 같은 pdb 기반 워크플로가 가능하다는 점입니다.** 즉, 표준 Python 디버거와 그 밖의 Python 네이티브 도구로 코드를 디버깅할 수 있으며, 런타임 값까지 검사해 예제에서의 수치적 동작을 이해하고 NaN처럼 본질적으로 런타임에 발생하는 오류를 잡아낼 수 있습니다. 실제로 이 설계에 해당하는 PR을 작업하는 동안, 특히 `odeint` 프리미티브를 작업하면서 저는 런타임 값 검사를 여러 차례 사용해 문제를 디버깅했고, 이것이 Python에서 핵심적인 사용자 워크플로라는 확신이 더 커졌습니다. JAX와 Autograd 모두에서 제가 여러 번 사용한 특히 편리한 요령은, 커스텀 VJP 규칙에 디버거 중단점을 넣어 역방향 패스의 특정 지점에서 디버거로 들어가는 것입니다.

**두 번째로, Python 네이티브 제어 흐름을 미분할 수 있습니다.** 완성된 소프트웨어에서 이 기능이 실제로 얼마나 자주 쓰이는지는 확실하지 않지만, 처음 JAX나 Autograd를 이리저리 써 보는 사용자는 이 자유로움에 깊은 인상을 받곤 합니다. JAX와 Autograd의 README, 발표 자료, 데모 맨 앞에 이 기능을 넣는 데에는 이유가 있습니다. 이 기능을 포기하는 것은 Autograd보다 후퇴하는 일입니다. 우리는 JAX가 최고의 자동 미분을 갖추기를 바랍니다.

하지만 `custom_transforms` 메커니즘은 이러한 Python 지원의 유연성을 제공하지 않습니다. 이 메커니즘은 사용자 함수와 커스텀 미분 규칙 모두에 대해 Python 코드에서 jaxpr을 미리 만드는 방식으로 구현되어 있어서, 다음과 같은 코드는 추상 값 트레이싱 오류를 일으킵니다:

```python
# 대체될 기존 custom_transforms API
@jax.custom_transforms
def f(x):
  if x > 0:
    return x
  else:
    return 0.

def f_vjp(x):
  return ...

jax.defvjp_all(f, f_vjp)

grad(f)(1.)  # 오류!
```

## 해결 아이디어

핵심 아이디어는 **[dougalm@](https://github.com/dougalm)이 `core.call`로 이미 이 문제들을 해결했다는** 것입니다. 즉, 사용자 함수에 커스텀 JVP 규칙을 지정하는 일을 새로운 Python 수준 호출 프리미티브(jaxpr 언어에는 추가하지 않습니다. 아래를 참고하세요)로 표현할 수 있습니다. 이 새로운 호출 프리미티브에는 `core.call`처럼 사용자 Python 함수가 연결되지만, JVP 규칙을 나타내는 두 번째 Python 호출 가능 객체도 함께 연결됩니다. 이 새로운 호출 프리미티브를 `custom_jvp_call`이라고 부르겠습니다.

`vmap` 같은 변환은 `core.call`과 상호작용하는 것과 같은 방식으로 `custom_jvp_call`과 상호작용합니다. 사실상 이를 그대로 통과해 그 안에 있는 Python 호출 가능 객체에 적용됩니다. 편의상 커링된 버전의 프리미티브로 도식적으로 나타내면, `vmap`이 `core.call`과 상호작용할 때 호출될 함수에 적용되는 것처럼

```python
vmap(call(f)) == call(vmap(f))
```

새 프리미티브 `custom_jvp_call`에서도 여기에 딸린 두 함수에 `vmap`을 적용하기만 하면 됩니다:

```python
vmap(custom_jvp_call(f, f_jvp)) == custom_jvp_call(vmap(f), vmap(f_jvp))
```

이 동작으로 [vmap이 커스텀 JVP를 제거하는 의미론 문제](#vmap이-커스텀-jvp를-제거하는-의미론-문제)가 해결됩니다.

`jvp` 변환은 예상대로 상호작용합니다. 그냥 `f_jvp`를 호출합니다.


```python
jvp(call(f)) == call(jvp(f))

jvp(custom_jvp_call(f, f_jvp)) == f_jvp
```

`custom_jvp_call`은 (`xla.xla_call`이 아니라) `core.call`처럼 동작하므로 입력의 추상화 수준을 높이지 않습니다(아무것도 미루거나 스테이징하지 않기 때문입니다). 따라서 [Python 유연성 문제](#python-유연성-문제)도 해결됩니다. 사용자 Python 함수에는 (`jvp`나 `vjp`가 요구하는 일반적인 함수형 프로그래밍 제약 외에) 아무런 제약이 없습니다.

평가와 컴파일은 어떨까요? 이 두 가지는 그 이후로는 추가 변환을 적용할 수 없다는 점에서 JAX 시스템을 "빠져나가는" 방법입니다. 따라서 규칙은 간단합니다:

```python
eval(call(f)) == eval(f)
jit(call(f)) == hlo_call(jit(f))

eval(custom_jvp_call(f, f_jvp)) == eval(f)
jit(custom_jvp_call(f, f_jvp)) == hlo_call(jit(f))
```

말로 풀면, JVP 규칙이 `custom_jvp_call(f, f_jvp)`를 `f_jvp`로 아직 재작성하지 않은 상태에서 `eval`로 평가하거나 `jit`으로 XLA에 스테이징하는 시점에 이르면, 미분은 앞으로도 적용될 일이 없으므로 `f_jvp`를 무시하고 `core.call`과 똑같이 동작하면 됩니다. 다만 다음에 설명할 까다로운 점 때문에 `custom_jvp_call`의 부분 평가 규칙은 조금 더 복잡해야 합니다. 부분 평가는 `jit`으로 XLA에 스테이징할 때만 쓰이는 것이 아니기 때문입니다.

남은 까다로운 점은 `lax.scan`처럼 jaxpr을 만드는 "initial-style" 프리미티브와 그 변환 규칙에 관한 것입니다. 이는 컴파일을 위한 스테이징과는 다른 종류의 "jaxpr로의 스테이징"입니다. 스테이징된 jaxpr에 변환을 추가로 적용할 수 있기 때문입니다. 즉, `lax.scan`이 jaxpr을 만들 때는 변환 시스템을 빠져나가지 않습니다. `lax.scan`에 jvp나 vmap을 적용하면 jaxpr이 나타내는 함수에도 이를 적용해야 하기 때문입니다.

이 까다로운 점을 달리 표현하면, `lax.scan` 같은 initial-style 프리미티브는 의미론을 보존하면서 jaxpr로 갔다가 다시 Python 호출 가능 객체로 돌아올 수 있다는 점에 의존합니다. 그렇다면 커스텀 미분 규칙의 의미론도 보존되어야 합니다.

해결책은 약간의 동적 스코핑을 사용하는 것입니다. lax_control_flow.py에 있는 것과 같은 initial-style 프리미티브를 위해 jaxpr로 스테이징할 때는 전역 트레이스 상태에 비트를 하나 설정합니다. 이 비트가 설정되어 있으면 final-style인 `custom_jvp_call` 프리미티브 대신 initial-style인 `custom_jvp_call_jaxpr` 프리미티브를 사용하고, initial-style 처리가 쉽도록 함수 `f`와 `f_jvp`를 미리 jaxpr로 트레이싱합니다. 그 외의 점에서 `custom_jvp_call_jaxpr` 프리미티브는 final-style 버전과 비슷합니다.

(각주: 원칙적으로는 `custom_jvp_call_jaxpr`을 바인딩하기 전에 `f`와 `f_jvp` 둘 다의 jaxpr을 만들지만, `f_jvp`의 jaxpr은 만드는 시점을 미뤄야 합니다. 이 함수가 커스텀 JVP 함수를 호출할 수 있어서 즉시 처리하면 무한 재귀에 빠지기 때문입니다. 그래서 이 jaxpr을 만드는 일을 썽크(thunk)에 담아 미룹니다.)

[Python 유연성 문제](#python-유연성-문제)를 포기한다면, 별도의 Python 수준 프리미티브인 `custom_jvp_call` 없이 `custom_jvp_call_jaxpr`만으로도 충분할 것입니다.


## API

`a -> b` 함수의 커스텀 JVP는 `(a, Ta) -> (b, T b)` 함수로 지정합니다:

```python
# f :: a -> b
@jax.custom_jvp
def f(x):
  return np.sin(x)

# f_jvp :: (a, T a) -> (b, T b)
def f_jvp(primals, tangents):
  x, = primals
  t, = tangents
  return f(x), np.cos(x) * t

f.defjvp(f_jvp)
```

(자동 미분에 관한 흥미로운 여담: 이 규칙이 고차 미분에도 적용되려면 `f_jvp`의 본문에서 `f`를 호출해야 합니다. 이 때문에 `f`의 내부 계산과 탄젠트 계산 사이에서 작업을 공유하는 일부 방식은 쓸 수 없습니다.)

`a -> b` 함수의 커스텀 VJP는 `a -> (b, c)` 순방향 패스 함수와 `(c, CT b) -> CT` 역방향 패스 함수의 쌍으로 지정합니다:

```python
# f :: a -> b
@jax.custom_vjp
def f(x):
  return np.sin(x)

# f_fwd :: a -> (b, c)
def f_fwd(x):
  return f(x), np.cos(x)

# f_bwd :: (c, CT b) -> CT a
def f_bwd(cos_x, g):
  return (cos_x * g,)

f.defvjp(f_fwd, f_bwd)
```

시그니처 `a -> (b, CT b --o CT a)`가 미적으로는 더 보기 좋지만, 이를 지원하면 구현이 더 복잡해지고 표현력에 관한 요건을 일부 타협해야 할 수도 있습니다. 기본적인 이유는 Python 호출 가능 객체가 불투명하기 때문입니다(jaxpr로 즉시 트레이싱하면 다르지만, 그러면 표현력에 제약이 생깁니다). 이 경우 순방향 패스 중에 알아야 하는 `vmap` 트레이서가 클로저 안에 들어 있는 호출 가능 객체를 반환할 수도 있습니다.

편의를 위한 래퍼를 추가할 수도 있습니다. 예를 들어 (프리미티브에 대해 내부적으로 하는 것처럼) JVP 규칙을 한 번에 인자 하나씩 정의하게 할 수 있습니다. 하지만 이 제안은 그 자체로도 충분히 복잡하므로 편의 계층은 두지 않기로 했습니다. 지금은 최소한으로 유지하겠습니다.

이 API에는 몇 가지 부가 기능도 있습니다:
* 입력 및 출력 타입 `a`, `b`, `c`는 jaxtype으로 이루어진 임의의 pytree일 수 있습니다.
* `inspect` 모듈을 사용해 위치로 해석할 수 있는 경우에는 인자를 이름으로 전달할 수 있습니다(키워드 인자). 이는 인자 시그니처를 프로그램으로 검사하는 Python 3의 향상된 기능을 활용한 일종의 실험입니다. 저는 이 방식이 건전(sound)하지만 완전(complete)하지는 않다고 보며, 그 정도면 괜찮은 상태입니다. ([#2069](https://github.com/jax-ml/jax/issues/2069)도 참고하세요.)
* `nondiff_argnums`를 사용해 인자를 미분 불가능으로 표시할 수 있으며, `jit`의 `static_argnums`와 마찬가지로 이런 인자는 JAX 타입이 아니어도 됩니다. 이 인자를 규칙에 전달하는 방식에 대한 규약을 정해야 합니다. 타입 시그니처가 `(d, a) -> b`이고 `d`가 미분 불가능한 타입을 나타내는 프라이멀 함수의 경우, JVP 규칙의 시그니처는 `(a, T a, d) -> T b`이고 VJP 규칙의 역방향 부분 시그니처는 `(d, c, CT b) -> CT a`입니다. 즉, 미분 불가능한 인자는 커스텀 JVP 규칙에서는 `primals`와 `tangents` 다음에 순서대로 전달되고, 커스텀 VJP 규칙의 역방향 함수에서는 잔차 앞에 순서대로 전달됩니다.

## 구현 참고 사항

* `jax.experimental.odeint`를 업데이트했습니다.
  * `odeint`는 커스텀 VJP 규칙을 꽤 복잡하게 사용하는 코드이므로, 단순히 동작하도록 업데이트하는 데 그치지 않고 새로운 커스텀 VJP API의 표준적인 사용 예가 되도록 고쳐서 API가 잘 설계되었는지 시험해 보고자 했습니다.
  * 그 과정에서 `odeint` 구현도 다음과 같이 개선했습니다:
    * raveling/unraveling 상용구 코드를 제거했습니다.
    * `lax.scan`을 활용해 인덱스 갱신 로직을 제거했습니다.
    * 단진자 벤치마크에서 속도를 20% 이상 높였습니다.
* 커스텀 도함수 호출 프리미티브인 `custom_jvp_call`과 `custom_vjp_call`을 위해 각 변환에 전용 bind 메서드를 추가했습니다. `core.call_bind`와 비슷하지만 env 트레이스는 처리하지 않습니다. 이런 트레이스는 그냥 오류입니다.
* `custom_lin` 프리미티브를 추가했습니다. 이 프리미티브는 커스텀 VJP 규칙을 사용할 때 전치할 선형 jaxpr로 스테이징됩니다.
  * JAX의 역방향 모드 자동 미분은 선형화, 부분 평가, 전치로 분해되므로, 커스텀 VJP 규칙은 별개의 두 단계로 처리됩니다. 하나는 선형화 중에, 다른 하나는 전치 중에 처리됩니다.
  * 선형화 단계, 즉 `custom_vjp_call`의 JVP 규칙은 탄젠트 값에 `custom_lin`을 적용합니다. `custom_lin`은 사용자가 정의한 역방향 패스 함수를 지니고 있으며, 프리미티브로서 전치 규칙만 갖습니다.
  * 이 메커니즘은 [#636](https://github.com/jax-ml/jax/issues/636)에 더 자세히 설명되어 있습니다.
* 다음을 방지하기 위해
