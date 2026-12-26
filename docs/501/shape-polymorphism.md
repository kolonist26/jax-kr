(jax-501-shape-poly)=
# 형태 다형성

JAX를 JIT 모드로 사용하면 함수는 입력 타입과 형태의 조합마다 트레이싱(tracing)되고, StableHLO로 로우어링(lowering)되고, 컴파일됩니다. 함수를 내보낸 뒤 다른 시스템에서 역직렬화하면 더 이상 Python 소스가 없으므로 다시 트레이싱하거나 로우어링할 수 없습니다. **형태 다형성(shape polymorphism)은** 내보낸 함수 하나를 여러 입력 형태에 두루 사용할 수 있게 해 주는 JAX 내보내기의 기능입니다(일부 함수에서 사용할 수 있습니다). 이런 함수는 내보낼 때 한 번만 트레이싱되고 로우어링되며, `Exported` 객체에는 여러 구체적인 입력 형태에 대해 함수를 컴파일하고 실행하는 데 필요한 정보가 들어 있습니다. 이를 위해서는 다음 예제처럼 내보낼 때 차원 변수(dimension variable)가 포함된 형태, 즉 심볼릭 형태(symbolic shape)를 지정합니다:

```python
>>> import jax
>>> from jax import export
>>> from jax import numpy as jnp
>>> def f(x):  # f: f32[a, b]
...   return jnp.concatenate([x, x], axis=1)

>>> # 심볼릭 차원 변수를 만듭니다.
>>> a, b = export.symbolic_shape("a, b")

>>> # 심볼릭 차원으로 형태를 만들 수 있습니다.
>>> x_shape = (a, b)
>>> x_shape
(a, b)

>>> # 그런 다음 심볼릭 형태로 내보냅니다:
>>> exp: export.Exported = export.export(jax.jit(f))(
...     jax.ShapeDtypeStruct(x_shape, jnp.int32))
>>> exp.in_avals
(ShapedArray(int32[a,b]),)
>>> exp.out_avals
(ShapedArray(int32[a,2*b]),)

>>> # 나중에 `f`를 다시 트레이싱하지 않고 구체적인 형태(a=3, b=4)로 호출할 수 있습니다.
>>> res = exp.call(np.ones((3, 4), dtype=np.int32))
>>> res.shape
(3, 8)

```

이런 함수도 호출에 사용되는 구체적인 입력 형태마다 필요할 때 다시 컴파일됩니다. 절약되는 것은 트레이싱과 로우어링뿐입니다.

위 예제에서 {func}`jax.export.symbolic_shape`은 심볼릭 형태의 문자열 표현을 파싱하여, 형태를 만들 때 정수 상수 대신 쓸 수 있는 차원 표현식 객체(`_DimExpr` 타입)로 바꿉니다. 차원 표현식 객체는 정수 연산자를 대부분 오버로딩하므로, 대부분의 경우 정수 상수처럼 사용할 수 있습니다. 자세한 내용은 {ref}`jax-501-computing-with-dimension-variables`를 참고하세요.

또한 {func}`jax.export.symbolic_args_specs`는 다형적 형태 명세를 바탕으로 `jax.ShapeDtypeStruct` 객체의 pytree를 만듭니다:

```python
>>> def f1(x, y): # x: f32[a, 1], y : f32[a, 4]
...  return x + y

>>> # 구체적인 형태를 가진 실제 인자가 있다고 가정합니다
>>> x = np.ones((3, 1), dtype=np.int32)
>>> y = np.ones((3, 4), dtype=np.int32)
>>> args_specs = export.symbolic_args_specs((x, y), "a, ...")
>>> exp = export.export(jax.jit(f1))(*args_specs)
>>> exp.in_avals
(ShapedArray(int32[a,1]), ShapedArray(int32[a,4]))

```

다형적 형태 명세 `"a, ..."`에 있는 플레이스홀더 `...`은 인자 `(x, y)`의 구체적인 형태에서 채워진다는 점에 주목하세요. 플레이스홀더 `...`은 0개 이상의 차원을 나타내고, 플레이스홀더 `_`는 차원 하나를 나타냅니다. {func}`jax.export.symbolic_args_specs`는 인자로 pytree도 지원하며, 이 인자를 사용해 dtype과 플레이스홀더를 채웁니다. 이 함수는 전달받은 인자의 구조와 일치하는 인자 명세({class}`jax.ShapeDtypeStruct`)의 pytree를 만듭니다. 위 예제처럼 명세 하나를 여러 인자에 적용해야 한다면 다형적 형태 명세로 pytree 접두사(prefix)를 쓸 수 있습니다. pytree 접두사에 대한 배경 설명은 {ref}`jax-101-pytrees`를 참고하세요.


형태 명세의 예를 몇 가지 들면 다음과 같습니다:

  * `("(b, _, _)", None)`은 인자가 두 개인 함수에 사용할 수 있습니다. 첫 번째 인자는 3차원 배열이고, 선행 차원인 배치 차원이 심볼릭이어야 합니다. 첫 번째 인자의 나머지 차원과 두 번째 인자의 형태는 실제 인자에 맞춰 특수화됩니다. 첫 번째 인자가 3차원 배열의 pytree이고, 모든 배열의 선행 차원은 같지만 후행 차원은 서로 다를 수 있는 경우에도 같은 명세를 쓸 수 있습니다. 두 번째 인자의 값 `None`은 그 인자가 심볼릭이 아니라는 뜻입니다. `...`을 사용해도 같습니다.

  * `("(batch, ...)", "(batch,)")`은 두 인자의 선행 차원이 서로 같고, 첫 번째 인자의 랭크가 1 이상이며, 두 번째 인자의 랭크가 1임을 나타냅니다.

## 형태 다형성의 정확성

적용 가능한 어떤 구체적인 형태에 대해 컴파일하고 실행하더라도, 내보낸 프로그램이 원래 JAX 프로그램과 같은 결과를 낸다고 믿을 수 있어야 합니다. 더 정확히 말하면 다음과 같습니다:

모든 JAX 함수 `f`, 심볼릭 형태가 포함된 모든 인자 명세 `arg_spec`, 그리고 형태가 `arg_spec`과 일치하는 모든 구체적인 인자 `arg`에 대해 다음이 성립합니다:

 * 구체적인 인자에 대한 JAX 네이티브 실행 `res = f(arg)`가 성공하고,
 * 심볼릭 형태로 내보내기 `exp = export.export(f)(arg_spec)`이 성공하면,
 * 내보낸 결과를 컴파일하고 실행하는 것도 성공하며 결과가 같습니다: `res == exp.call(arg)`

`f(arg)`는 JAX 트레이싱 메커니즘을 자유롭게 다시 호출할 수 있고, 실제로 구체적인 `arg`의 형태가 달라질 때마다 그렇게 합니다. 반면 `exp.call(arg)`를 실행할 때는 더 이상 JAX 트레이싱을 사용할 수 없습니다(`f`의 소스 코드가 없는 환경에서 실행될 수도 있기 때문입니다).

이런 형태의 정확성을 보장하기란 어려우며, 가장 어려운 경우에는 내보내기가 실패합니다. 이 페이지의 나머지 부분에서는 이런 실패를 처리하는 방법을 설명합니다.

(jax-501-computing-with-dimension-variables)=

## 차원 변수로 계산하기

JAX는 모든 중간 결과의 형태를 추적합니다. 형태가 차원 변수에 의존하면 JAX는 이를 차원 변수가 포함된 심볼릭 차원 표현식으로 계산합니다. 차원 변수는 1 이상의 정수 값을 나타냅니다. 심볼릭 표현식은 **차원 표현식과 정수에**(`int`, NumPy 정수 스칼라, `operator.index`로 변환할 수 있는 모든 값) 산술 연산자(add, sub, mul, floordiv, mod, 그리고 `np.sum`, `np.prod` 등의 NumPy 변형 포함)를 적용한 결과를 나타낼 수 있습니다. 이렇게 얻은 심볼릭 차원은 `jnp.reshape`, `jnp.arange`, 슬라이싱 인덱스 등 JAX 프리미티브(primitive)와 API의 형태 매개변수에 사용할 수 있습니다.

예를 들어 2차원 배열을 평탄화하는 다음 코드에서 `x.shape[0] * x.shape[1]` 계산은 새 형태로 심볼릭 차원 `4 * b`를 구합니다:

```python
>>> f = lambda x: jnp.reshape(x, (x.shape[0] * x.shape[1],))
>>> arg_spec = jax.ShapeDtypeStruct(export.symbolic_shape("b, 4"), jnp.int32)
>>> exp = export.export(jax.jit(f))(arg_spec)
>>> exp.out_avals
(ShapedArray(int32[4*b]),)

```

`jnp.array(x.shape[0])`이나 심지어 `jnp.array(x.shape)`로 차원 표현식을 JAX 배열로 명시적으로 변환할 수도 있습니다. 이 연산의 결과는 일반 JAX 배열로 사용할 수 있지만, `reshape` 같은 곳에서 형태의 차원으로는 더 이상 사용할 수 없습니다:

```python
>>> exp = export.export(jax.jit(lambda x: jnp.array(x.shape[0]) + x))(
...     jax.ShapeDtypeStruct(export.symbolic_shape("b"), np.int32))
>>> exp.call(jnp.arange(3, dtype=np.int32))
Array([3, 4, 5], dtype=int32)

>>> exp = export.export(jax.jit(lambda x: x.reshape(jnp.array(x.shape[0]) + 2)))(
...     jax.ShapeDtypeStruct(export.symbolic_shape("b"), np.int32))  # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
TypeError: Shapes must be 1D sequences of concrete values of integer type, got [JitTracer(~int32[])].

```

심볼릭 차원을 `float`, NumPy 부동소수점 수, `np.ndarray`, JAX 배열 같은 **정수가 아닌 값과** 함께 산술 연산에 사용하면 `jnp.array`를 통해 자동으로 JAX 배열로 변환됩니다. 예를 들어 아래 함수에서 `x.shape[0]`은 모두 정수가 아닌 스칼라나 JAX 배열과의 연산에 쓰이므로 `jnp.array(x.shape[0])`으로 암묵적으로 변환됩니다:

```python
>>> exp = export.export(jax.jit(
...     lambda x: (5. + x.shape[0],
...                x.shape[0] - np.arange(5, dtype=jnp.int32),
...                x + x.shape[0] + jnp.sin(x.shape[0]))))(
...     jax.ShapeDtypeStruct(export.symbolic_shape("b"), jnp.int32))
>>> exp.out_avals
(ShapedArray(float32[], weak_type=True),
 ShapedArray(int32[5]),
 ShapedArray(float32[b], weak_type=True))

>>> exp.call(jnp.ones((3,), jnp.int32))
 (Array(8., dtype=float32, weak_type=True),
  Array([ 3, 2, 1, 0, -1], dtype=int32),
  Array([4.14112, 4.14112, 4.14112], dtype=float32, weak_type=True))

```

평균을 계산하는 경우도 전형적인 예입니다(`x.shape[0]`이 자동으로 JAX 배열로 바뀌는 것을 확인하세요):

```python
>>> exp = export.export(jax.jit(
...     lambda x: jnp.sum(x, axis=0) / x.shape[0]))(
...     jax.ShapeDtypeStruct(export.symbolic_shape("b, c"), jnp.int32))
>>> exp.call(jnp.arange(12, dtype=jnp.int32).reshape((3, 4)))
Array([4., 5., 6., 7.], dtype=float32)

```

### 형태 다형성 사용 시의 오류

대부분의 JAX 코드는 JAX 배열의 형태가 정수로 이루어진 튜플이라고 가정하지만, 형태 다형성을 사용하면 일부 차원이 심볼릭 표현식일 수 있습니다. 이 때문에 여러 가지 오류가 발생할 수 있습니다. 예를 들어 다음과 같이 흔히 보는 JAX 형태 검사 오류가 발생할 수 있습니다:

```python
>>> v, = export.symbolic_shape("v,")
>>> export.export(jax.jit(lambda x, y: x + y))(      # doctest: +IGNORE_EXCEPTION_DETAIL
...     jax.ShapeDtypeStruct((v,), dtype=np.int32),  # doctest: +IGNORE_EXCEPTION_DETAIL
...     jax.ShapeDtypeStruct((4,), dtype=np.int32))  # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
TypeError: add got incompatible shapes for broadcasting: (v,), (4,).

>>> export.export(jax.jit(lambda x: jnp.matmul(x, x)))(  # doctest: +IGNORE_EXCEPTION_DETAIL
...     jax.ShapeDtypeStruct((v, 4), dtype=np.int32))    # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
TypeError: dot_general requires contracting dimensions to have the same shape, got (4,) and (v,).

```

위 matmul 예제는 인자의 형태를 `(v, v)`로 지정하면 해결됩니다.

### 심볼릭 차원의 비교는 일부만 지원됩니다

JAX 내부에는 형태 검사나 일부 프리미티브의 구현 선택 등, 형태가 관련된 등호 비교와 부등호 비교가 많이 있습니다. 비교는 다음과 같이 지원됩니다:

  * 등호 비교는 단서가 하나 붙은 채로 지원됩니다. `b + b == 2*b`처럼 차원 변수에 어떤 값을 대입하더라도 두 심볼릭 차원이 같은 값을 나타내면 등호 비교는 `True`로 평가되고, 그렇지 않으면 `False`로 평가됩니다. 이 동작에서 비롯되는 중요한 결과는 [아래](#등호-비교의-주의-사항)에서 설명합니다.
  * '같지 않음' 비교는 항상 등호 비교의 부정입니다.
  * 부등호 비교는 등호 비교와 비슷하게 부분적으로 지원됩니다. 다만 이 경우에는 차원 변수가 양의 정수 범위의 값을 갖는다는 점을 고려합니다. 예를 들어 `b >= 1`, `b >= 0`, `2 * a + b >= 3`은 `True`이지만 `b >= 2`, `a >= b`, `a - b >= 0`은 결론을 내릴 수 없으므로 예외가 발생합니다.

비교 연산의 결과를 불리언 값으로 결정할 수 없으면 {class}`~jax.errors.InconclusiveDimensionOperation`이 발생합니다. 예를 들면 다음과 같습니다.

```python
>>> import jax
>>> export.export(jax.jit(lambda x: 0 if x.shape[0] + 1 >= x.shape[1] else 1))(
...     jax.ShapeDtypeStruct(export.symbolic_shape("a, b"), dtype=np.int32))  # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
jax._src.export.shape_poly.InconclusiveDimensionOperation: Symbolic dimension comparison 'a + 1' >= 'b' is inconclusive.
This error arises for comparison operations with shapes that
are non-constant, and the result of the operation cannot be represented as
a boolean value for all values of the symbolic dimensions involved.

```

`InconclusiveDimensionOperation`이 발생하면 다음과 같은 여러 방법을 시도해 볼 수 있습니다:

 * 코드에서 내장 함수 `max`나 `min`, 또는 `np.max`나 `np.min`을 사용한다면 `jax.core.max_dim`과 `jax.core.min_dim`으로 바꿀 수 있습니다. 이렇게 하면 부등호 비교가 형태를 알 수 있는 컴파일 시점까지 미뤄집니다.
 * `jax.core.max_dim`과 `jax.core.min_dim`을 사용해 조건문을 다시 작성해 보세요. 예를 들어 `d if d > 0 else 0` 대신 `jax.core.max_dim(d, 0)`으로 쓸 수 있습니다.
 * 차원이 정수여야 한다는 사실에 덜 의존하도록 코드를 다시 작성하고, 심볼릭 차원이 대부분의 산술 연산에서 정수처럼 동작한다는(덕 타이핑) 점을 활용하세요. 예를 들어 `int(d) + 5` 대신 `d + 5`로 쓰세요.
 * 아래에서 설명하는 대로 심볼릭 제약 조건을 지정하세요.

#### 사용자가 지정하는 심볼릭 제약 조건

기본적으로 JAX는 모든 차원 변수가 1 이상의 값을 갖는다고 가정하고, 여기서 다음과 같은 간단한 부등식을 이끌어 내려고 합니다:

  * `a + 2 >= 3`,
  * `a * 2 >= 1`,
  * `a + b + c >= 3`,
  * `a // 4 >= 0`, `a**2 >= 1` 등.

심볼릭 형태 명세를 바꿔 차원 크기에 **암묵적인** 제약 조건을 추가하면 일부 부등호 비교 실패를 피할 수 있습니다. 예를 들면 다음과 같습니다.

  * 차원에 `2*b`를 사용하면 그 차원을 2 이상의 짝수로 제한할 수 있습니다.
  * 차원에 `b + 15`를 사용하면 그 차원을 16 이상으로 제한할 수 있습니다. 예를 들어 다음 코드에서 `+ 15` 부분이 없으면 실패합니다. JAX가 슬라이스 크기가 축 크기 이하인지 확인하려 하기 때문입니다.

```python
>>> _ = export.export(jax.jit(lambda x: x[0:16]))(
...    jax.ShapeDtypeStruct(export.symbolic_shape("b + 15"), dtype=np.int32))

```

이러한 암묵적 심볼릭 제약 조건은 비교 결과를 결정하는 데 사용되며, [아래](#형태-단언-오류)에서 설명하는 것처럼 컴파일 시점에 검사됩니다.

**명시적인** 심볼릭 제약 조건을 지정할 수도 있습니다:

```python
>>> # 제약 조건이 있는 차원 변수를 도입합니다.
>>> a, b = export.symbolic_shape("a, b",
...                              constraints=("a >= b", "b >= 16"))
>>> _ = export.export(jax.jit(lambda x: x[:x.shape[1], :16]))(
...    jax.ShapeDtypeStruct((a, b), dtype=np.int32))

```

명시적 제약 조건은 암묵적 제약 조건과 함께 논리곱을 이룹니다. `>=`, `<=`, `==` 제약 조건을 지정할 수 있습니다. 현재 JAX가 심볼릭 제약 조건으로 추론하는 능력은 제한적입니다:

  * 변수가 어떤 상수보다 크거나 같다, 또는 작거나 같다는 형태의 제약 조건이 가장 효과적입니다. 예를 들어 `a >= 16`과 `b >= 8`이라는 제약 조건에서 `a + 2*b >= 32`를 추론할 수 있습니다.
  * 더 복잡한 표현식이 포함된 제약 조건은 효과가 제한적입니다. 예를 들어 `a >= b + 8`에서 `a - b >= 8`은 추론할 수 있지만 `a >= 9`는 추론하지 못합니다. 이 부분은 앞으로 다소 개선될 수도 있습니다.
  * 등호 제약 조건은 재작성 규칙으로 취급합니다. `==` 왼쪽의 심볼릭 표현식이 나올 때마다 오른쪽 표현식으로 바꿔 씁니다. 예를 들어 `floordiv(a, b) == c`는 모든 `floordiv(a, b)`를 `c`로 바꾸는 방식으로 동작합니다. 등호 제약 조건의 좌변은 최상위 수준에 덧셈이나 뺄셈이 있으면 안 됩니다. 올바른 좌변의 예로는 `a * b`, `4 * a`, `floordiv(a + c, b)`가 있습니다.

```python
>>> # 등호 제약 조건이 있는 차원 변수를 도입합니다.
>>> a, b, c, d = export.symbolic_shape("a, b, c, d",
...                                    constraints=("a * b == c + d",))
>>> 2 * b * a
2*d + 2*c

>>> a * b * b
b*d + b*c

```

심볼릭 제약 조건은 JAX 추론 메커니즘의 한계를 우회하는 데도 도움이 됩니다. 예를 들어 아래 코드에서 JAX는 심볼릭 표현식 `mod(b, 3)`인 슬라이스 크기 `x.shape[0] % 3`이 축 크기인 `b` 이하임을 증명하려고 합니다. 이는 모든 양수 `b`에 대해 참이지만, JAX의 심볼릭 비교 규칙으로는 증명할 수 없습니다. 따라서 다음 코드는 오류를 발생시킵니다:

```python
>>> from jax import lax
>>> b, = export.symbolic_shape("b")
>>> f = lambda x: lax.slice_in_dim(x, 0, x.shape[0] % 3)
>>> export.export(jax.jit(f))(
...     jax.ShapeDtypeStruct((b,), dtype=np.int32))  # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
jax._src.export.shape_poly.InconclusiveDimensionOperation: Symbolic dimension comparison 'b' >= 'mod(b, 3)' is inconclusive.
This error arises for comparison operations with shapes that
are non-constant, and the result of the operation cannot be represented as
a boolean value for all values of the symbolic dimensions involved.

```

여기서 한 가지 방법은 (형태에서 `b`를 `3*b`로 바꿔) 축 크기가 `3`의 배수일 때만 동작하도록 코드를 제한하는 것입니다. 그러면 JAX가 나머지 연산 `mod(3*b, 3)`을 `0`으로 단순화할 수 있습니다. 다른 방법은 JAX가 증명하려다 결론을 내리지 못한 바로 그 부등식을 심볼릭 제약 조건으로 추가하는 것입니다:

```python
>>> b, = export.symbolic_shape("b",
...                            constraints=["b >= mod(b, 3)"])
>>> f = lambda x: lax.slice_in_dim(x, 0, x.shape[0] % 3)
>>> _ = export.export(jax.jit(f))(
...     jax.ShapeDtypeStruct((b,), dtype=np.int32))

```

암묵적 제약 조건과 마찬가지로 명시적 심볼릭 제약 조건도 [아래](#형태-단언-오류)에서 설명하는 것과 같은 메커니즘으로 컴파일 시점에 검사됩니다.

#### 심볼릭 차원의 경계 확인하기

심볼릭 차원이나 심볼릭 차원에서 파생된 표현식에 대해 JAX가 증명할 수 있는 경계(양 끝값 포함)를 확인할 수 있습니다. 이 경계는 보수적이어서 실제 범위에 딱 맞지 않을 수 있습니다. 경계가 무한대라는 것은 JAX가 유한한 경계를 찾지 못했다는 뜻이며, 그 차원이 수학적으로 유계가 아님을 증명하는 것은 아닙니다.

```python
>>> batch, free = export.symbolic_shape(
...     "batch, free", constraints=("batch >= 128", "batch <= 1024"))
>>> export.symbolic_dim_bounds(batch)
(128, 1024)
>>> export.symbolic_dim_bounds(2 * batch + 1)
(257, 2049)
>>> export.symbolic_dim_bounds(free)
(1, inf)

```

#### 심볼릭 차원의 스코프

심볼릭 제약 조건은 {class}`jax.export.SymbolicScope` 객체에 저장되며, 이 객체는 {func}`jax.export.symbolic_shape`을 호출할 때마다 암묵적으로 만들어집니다. 서로 다른 스코프를 사용하는 심볼릭 표현식을 섞지 않도록 주의해야 합니다. 예를 들어 다음 코드는 `a1`과 `a2`가 ({func}`jax.export.symbolic_shape`을 따로 호출해 만들어진) 서로 다른 스코프를 사용하므로 실패합니다:

```python
>>> a1, = export.symbolic_shape("a,")
>>> a2, = export.symbolic_shape("a,", constraints=("a >= 8",))

>>> a1 + a2  # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
ValueError: Invalid mixing of symbolic scopes for linear combination.
Expected  scope 4776451856 created at <doctest shape_poly.md[31]>:1:6 (<module>)
and found for 'a' (unknown) scope 4776979920 created at <doctest shape_poly.md[32]>:1:6 (<module>) with constraints:
  a >= 8

```

{func}`jax.export.symbolic_shape`을 한 번 호출해서 얻은 심볼릭 표현식들은 같은 스코프를 공유하며, 산술 연산에서 섞어 쓸 수 있습니다. 결과도 같은 스코프를 공유합니다.

스코프는 재사용할 수 있습니다:

```python
>>> a, = export.symbolic_shape("a,", constraints=("a >= 8",))
>>> b, = export.symbolic_shape("b,", scope=a.scope)  # `a`의 스코프를 재사용

>>> a + b  # 허용됨
b + a

```

스코프를 명시적으로 만들 수도 있습니다:

```python
>>> my_scope = export.SymbolicScope()
>>> c, = export.symbolic_shape("c", scope=my_scope)
>>> d, = export.symbolic_shape("d", scope=my_scope)
>>> c + d  # 허용됨
d + c

```

JAX 트레이싱은 형태를 키의 일부로 사용하는 캐시를 사용합니다. 출력했을 때 똑같아 보이는 심볼릭 형태라도 서로 다른 스코프를 사용하면 다른 것으로 간주됩니다.

### 등호 비교의 주의 사항

등호 비교는 `b + 1 == b`나 `b == 0`에 대해 `False`를 반환합니다(이 경우 차원 변수의 값이 무엇이든 두 차원이 다르다는 것이 확실합니다). 하지만 `b == 1`과 `a == b`에 대해서도 마찬가지입니다. 이는 건전(sound)하지 않으며, 차원 변수에 어떤 값을 대입하느냐에 따라 결과가 `True`여야 할 때도 있고 `False`여야 할 때도 있으므로 원래는 `core.InconclusiveDimensionOperation`을 발생시켜야 합니다. 그럼에도 건전성을 포기하고 등호 비교가 항상 값을 반환하도록 한 이유는, 그렇지 않으면 차원 표현식이나 차원 표현식을 포함하는 객체(형태, `core.AbstractValue`, `core.Jaxpr`)를 해싱할 때 해시 충돌이 일어나면 엉뚱한 오류가 발생할 수 있기 때문입니다. 해싱 오류 외에도, 등호 비교의 의미가 부분적으로만 정의되면 `b == a or b == b`나 `b in [a, b]` 같은 표현식에서 오류가 발생합니다. 비교 순서를 바꾸면 피할 수 있는 오류인데도 그렇습니다.

`if x.shape[0] != 1: raise NiceErrorMessage` 형태의 코드는 등호 비교를 이렇게 처리해도 건전하지만, `if x.shape[0] != 1: return 1` 형태의 코드는 건전하지 않습니다.

### 차원 변수는 입력 형태에서 구할 수 있어야 합니다

현재 내보낸 객체를 호출할 때 차원 변수의 값을 전달하는 유일한 방법은 배열 인자의 형태를 통해 간접적으로 전달하는 것입니다. 예를 들어 `b`의 값은 호출하는 쪽에서 `f32[b]` 타입인 첫 번째 인자의 형태로부터 추론할 수 있습니다. 이 방식은 대부분의 경우에 잘 동작하며, JIT 컴파일된 함수의 호출 규약과도 같습니다.

때로는 프로그램 안의 일부 형태를 결정하는 정수 값을 매개변수로 받는 함수를 내보내고 싶을 수 있습니다. 예를 들어 아래에 정의된 `my_top_k` 함수를, 결과의 형태를 결정하는 `k` 값을 매개변수로 하여 내보내고 싶다고 해 봅시다. 다음과 같이 시도하면 입력 `x: i32[4, 10]`의 형태에서 차원 변수 `k`를 구할 수 없으므로 오류가 발생합니다:

```python
>>> def my_top_k(k, x):  # x: i32[4, 10], k <= 10
...   return lax.top_k(x, k)[0]  # : i32[4, 3]
>>> x = np.arange(40, dtype=np.int32).reshape((4, 10))

>>> # 정적인 `k=3`으로 내보냅니다. `k`가 형태에 나타나므로 `static_argnums`에 있어야 합니다.
>>> exp_static_k = export.export(jax.jit(my_top_k, static_argnums=0))(3, x)
>>> exp_static_k.in_avals[0]
ShapedArray(int32[4,10])

>>> exp_static_k.out_avals[0]
ShapedArray(int32[4,3])

>>> # 내보낸 함수를 호출할 때는 정적이 아닌 인자만 전달합니다
>>> exp_static_k.call(x)
Array([[ 9,  8,  7],
       [19, 18, 17],
       [29, 28, 27],
       [39, 38, 37]], dtype=int32)

>>> # 이제 내보낸 뒤에 `k`를 정할 수 있도록 심볼릭 `k`로 내보내기를 시도합니다.
>>> k, = export.symbolic_shape("k", constraints=["k <= 10"])
>>> export.export(jax.jit(my_top_k, static_argnums=0))(k, x)  # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
UnexpectedDimVar: Encountered dimension variable 'k' that is not appearing in the shapes of the function arguments.

```

앞으로는 입력 형태를 통해 암묵적으로 전달하는 방법 외에 차원 변수의 값을 전달하는 메커니즘을 추가할 수도 있습니다. 그때까지 위와 같은 경우의 우회 방법은 함수 매개변수 `k`를 형태가 `(0, k)`인 배열로 바꿔서, 배열의 입력 형태로부터 `k`를 구할 수 있게 하는 것입니다. 첫 번째 차원을 0으로 하는 이유는 배열 전체를 비워 두어, 내보낸 함수를 호출할 때 성능 손해가 없도록 하기 위해서입니다.

```python
>>> def my_top_k_with_dimensions(dimensions, x):  # dimensions: i32[0, k], x: i32[4, 10]
...   return my_top_k(dimensions.shape[1], x)
>>> exp = export.export(jax.jit(my_top_k_with_dimensions))(
...     jax.ShapeDtypeStruct((0, k), dtype=np.int32),
...     x)
>>> exp.in_avals
(ShapedArray(int32[0,k]), ShapedArray(int32[4,10]))

>>> exp.out_avals[0]
ShapedArray(int32[4,k])

>>> # `exp`를 호출할 때는 형태가 (0, k)인 배열을 만들어 전달해야 합니다
>>> exp.call(np.zeros((0, 3), dtype=np.int32), x)
Array([[ 9,  8,  7],
       [19, 18, 17],
       [29, 28, 27],
       [39, 38, 37]], dtype=int32)

```

일부 차원 변수가 입력 형태에 나타나기는 하지만, JAX가 현재 풀 수 없는 비선형 표현식 안에 있을 때도 오류가 발생할 수 있습니다:

```python
>>> a, = export.symbolic_shape("a")
>>> export.export(jax.jit(lambda x: x.shape[0]))(
...    jax.ShapeDtypeStruct((a * a,), dtype=np.int32))  # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
ValueError: Cannot solve for values of dimension variables {'a'}.
We can only solve linear uni-variate constraints.
Using the following polymorphic shapes specifications: args[0].shape = (a^2,).
Unprocessed specifications: 'a^2' for dimension size args[0].shape[0].

```

### 형태 단언 오류

JAX는 차원 변수가 양의 정수 값을 갖는다고 가정하며, 구체적인 입력 형태에 대해 코드를 컴파일할 때 이 가정을 검사합니다.

예를 들어 심볼릭 입력 형태가 `(b, b, 2*d)`로 주어지면, JAX는 실제 인자 `arg`로 호출될 때 다음 단언(assertion)을 검사하는 코드를 생성합니다:

  * `arg.shape[0] >= 1`
  * `arg.shape[1] == arg.shape[0]`
  * `arg.shape[2] % 2 == 0`
  * `arg.shape[2] // 2 >= 1`

예를 들어 형태가 `(3, 3, 5)`인 인자로 내보낸 함수를 호출하면 다음과 같은 오류가 발생합니다:

```python
>>> def f(x):  # x: f32[b, b, 2*d]
...   return x
>>> exp = export.export(jax.jit(f))(
...     jax.ShapeDtypeStruct(export.symbolic_shape("b, b, 2*d"), dtype=np.int32))
>>> exp.call(np.ones((3, 3, 5), dtype=np.int32))  # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
ValueError: Input shapes do not match the polymorphic shapes specification.
Division had remainder 1 when computing the value of 'd'.
Using the following polymorphic shapes specifications:
  args[0].shape = (b, b, 2*d).
Obtained dimension variables: 'b' = 3 from specification 'b' for dimension args[0].shape[0] (= 3), .
Please see https://docs.jax.dev/en/latest/export/shape_poly.html#shape-assertion-errors for more details.

```

이런 오류는 컴파일 전의 전처리 단계에서 발생합니다.

(jax-501-shape-poly-debugging)=
## 디버깅

먼저 {ref}`jax-501-export-debugging` 문서를 참고하세요. 이에 더해, 차원 변수가 있거나 멀티 플랫폼을 지원하는 모듈을 컴파일할 때 실행되는 형태 정제(shape refinement) 과정을 디버깅할 수 있습니다.

형태 정제 중에 오류가 발생하면 `JAX_DUMP_IR_TO` 환경 변수를 설정하여 형태 정제 전의 HLO 모듈 덤프(이름이 `..._before_refine_polymorphic_shapes.mlir`)를 확인할 수 있습니다. 이 모듈에서는 입력 형태가 이미 정적이어야 합니다.

형태 정제의 모든 단계를 로그로 남기려면 OSS에서는 환경 변수 `TF_CPP_VMODULE=refine_polymorphic_shapes=3`을 설정하세요(Google 내부에서는 `--vmodule=refine_polymorphic_shapes=3`을 전달합니다):

```shell
# python에서 로그 출력
JAX_DUMP_IR_TO=/tmp/export.dumps/ TF_CPP_VMODULE=refine_polymorphic_shapes=3 python tests/shape_poly_test.py ShapePolyTest.test_simple_unary -v=3
```
