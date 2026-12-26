(jax-201-aot)=

# 사전(ahead-of-time) 로우어링과 컴파일

<!--* freshness: { reviewed: '2026-07-09' } *-->

JAX의 `jax.jit` 변환({doc}`jit`)은 호출하면 계산을 컴파일해 가속기(또는 CPU)에서 실행하는 함수를 반환합니다. JIT라는 약자가 말해 주듯이 모든 컴파일은 실행 시점에 맞춰 *그때그때(just-in-time)* 일어납니다.

상황에 따라서는 *사전(ahead-of-time, AOT)* 컴파일이 필요할 때도 있습니다. 실행 전에 컴파일을 완전히 끝내고 싶거나 컴파일 과정의 각 부분이 일어나는 시점을 제어하고 싶을 때 쓸 수 있는 방법이 JAX에 마련되어 있습니다.

먼저 컴파일 단계를 정리해 봅시다. Python 호출 가능 객체 `F`에 대해 `f = jax.jit(F)`라고 합시다. `x`와 `y`가 배열일 때 `f(x, y)`처럼 인자를 주어 `f`를 호출하면, JAX는 다음 작업을 순서대로 수행합니다:

1. 원래 Python 호출 가능 객체 `F`를 인자 `x`와 `y`의 JAX 타입(보통 형태와 dtype)에 맞게 특수화한 버전을 jaxpr, 즉 JAX 중간 언어로 된 함수로 **스테이징(stage out)합니다**. 이것이 {ref}`jax-101-tracing`에서 설명한 *트레이싱* 단계입니다.

2. 특수화되어 스테이징된 이 계산을 XLA 컴파일러의 입력 언어인 StableHLO로 **로우어링(lowering)합니다**.

3. 로우어링된 HLO 프로그램을 **컴파일해** 대상 장치(CPU, GPU, TPU)에 최적화된 실행 파일을 만듭니다.

4. 배열 `x`와 `y`를 인자로 삼아 컴파일된 실행 파일을 **실행합니다**.

JAX의 AOT API를 사용하면 이 단계들을 하나하나 직접 제어할 수 있으며, 그 과정에서 몇 가지 추가 기능도 활용할 수 있습니다. 예를 들면 다음과 같습니다:

```python
>>> import jax
>>> import jax.numpy as jnp
>>> import numpy as np

>>> def f(x, y): return 2 * x + y
>>> x, y = 3, 4

>>> traced = jax.jit(f).trace(x, y)

>>> # 특수화되어 스테이징된 표현을 (Jaxpr IR로) 출력합니다
>>> print(traced.jaxpr)
{ lambda ; a:i32[] b:i32[]. let
    c:i32[] = mul 2:i32[] a
    d:i32[] = add c b
  in (d,) }

>>> lowered = traced.lower()

>>> # 로우어링된 HLO를 출력합니다
>>> print(lowered.as_text())
module @jit_f attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<i32>, %arg1: tensor<i32>) -> (tensor<i32> {jax.result_info = "result"}) {
    %c = stablehlo.constant dense<2> : tensor<i32>
    %0 = stablehlo.multiply %c, %arg0 : tensor<i32>
    %1 = stablehlo.add %0, %arg1 : tensor<i32>
    return %1 : tensor<i32>
  }
}

>>> compiled = lowered.compile()

>>> # 비용 분석을 조회하고 FLOP 추정치를 출력합니다
>>> compiled.cost_analysis()['flops']
2.0

>>> # 컴파일된 함수를 실행합니다!
>>> compiled(x, y)
Array(10, dtype=int32, weak_type=True)

```

로우어링된 객체와 컴파일된 객체가 제공하는 기능은 {mod}`jax.stages` 문서에서 자세히 설명합니다.

`compile` 단계는 {func}`jax.jit`과 마찬가지로 컴파일 단위로 XLA 플래그를 설정하는 `compiler_options` 딕셔너리를 받습니다. {ref}`jax-201-compiler-flags`를 참고하세요.

컴파일된 실행 파일은 `cost_analysis` 외에도 실행하기 전에 메모리 사용 내역을 보고할 수 있습니다. 프로그램이 장치 메모리에 들어가는지 확인할 때 유용합니다:

```python
>>> stats = compiled.memory_analysis()
>>> stats.argument_size_in_bytes, stats.output_size_in_bytes, stats.temp_size_in_bytes
(8, 4, 0)

```

로우어링, 컴파일, 실행은 전혀 필요 없고 함수의 *출력 타입*만 알고 싶다면 `eval_shape`를 사용하세요. 특수화 단계만 실행합니다:

```python
>>> jax.jit(f).eval_shape(jax.ShapeDtypeStruct((), 'int32'),
...                       jax.ShapeDtypeStruct((), 'int32'))
ShapeDtypeStruct(shape=(), dtype=int32)

```

(`jit`을 적용하지 않은 함수에는 같은 기능을 하는 {func}`jax.eval_shape`를 사용할 수 있습니다.)

`static_argnums`처럼 `jit`에 전달하는 선택적 인자는 모두 해당 트레이싱, 로우어링, 컴파일, 실행에 그대로 반영됩니다.

위 예제에서 `trace`에 넘기는 인자는 `shape`와 `dtype` 속성을 가진 어떤 객체로든 바꿀 수 있습니다:

```python
>>> i32_scalar = jax.ShapeDtypeStruct((), jnp.dtype('int32'))
>>> jax.jit(f).trace(i32_scalar, i32_scalar).lower().compile()(x, y)
Array(10, dtype=int32)

```

더 일반적으로 말하면, `trace`의 인자는 JAX가 특수화와 로우어링에 필요로 하는 정보를 구조적으로 제공하기만 하면 됩니다. 위와 같은 일반적인 배열 인자라면 `shape`와 `dtype` 필드가 이에 해당합니다. 반면 정적 인자에는 실제 값이 필요합니다(자세한 내용은 [아래](#정적-인자로-트레이싱하기)를 참고하세요).

사전 컴파일된 함수를 트레이싱과 맞지 않는 인자로 호출하면 오류가 발생합니다:

```python
>>> x_1d = y_1d = jnp.arange(3)
>>> jax.jit(f).trace(i32_scalar, i32_scalar).lower().compile()(x_1d, y_1d)  # doctest: +IGNORE_EXCEPTION_DETAIL
...
Traceback (most recent call last):
TypeError: Argument types differ from the types for which this computation was compiled. The mismatches are:
Argument 'x' compiled with int32[] and called with int32[3]
Argument 'y' compiled with int32[] and called with int32[3]

>>> x_f = y_f = jnp.float32(72.)
>>> jax.jit(f).trace(i32_scalar, i32_scalar).lower().compile()(x_f, y_f)  # doctest: +IGNORE_EXCEPTION_DETAIL
...
Traceback (most recent call last):
TypeError: Argument types differ from the types for which this computation was compiled. The mismatches are:
Argument 'x' compiled with int32[] and called with float32[]
Argument 'y' compiled with int32[] and called with float32[]

```

이와 관련하여, 사전 컴파일된 함수는 `jax.jit`, {func}`jax.grad`, {func}`jax.vmap` 같은 [JAX 변환을 적용할 수 없습니다](#사전-컴파일된-함수는-변환할-수-없습니다).


## 정적 인자로 트레이싱하기

정적 인자로 트레이싱해 보면 `jax.jit`에 전달하는 옵션, `trace`에 전달하는 인자, 그리고 컴파일된 함수를 호출하는 데 필요한 인자가 서로 어떻게 맞물리는지 잘 드러납니다. 위 예제를 이어서 살펴보겠습니다:

```python
>>> lowered_with_x = jax.jit(f, static_argnums=0).trace(7, 8).lower()

>>> # 첫 번째 인자의 *값*(7)에 맞게 특수화되어 로우어링된 HLO
>>> print(lowered_with_x.as_text())
module @jit_f attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<i32>) -> (tensor<i32> {jax.result_info = "result"}) {
    %c = stablehlo.constant dense<14> : tensor<i32>
    %0 = stablehlo.add %c, %arg0 : tensor<i32>
    return %0 : tensor<i32>
  }
}

>>> lowered_with_x.compile()(5)
Array(19, dtype=int32, weak_type=True)

```

여기서 `trace`는 평소처럼 인자 두 개를 받지만, 이후 컴파일된 함수는 정적이 아닌 나머지 두 번째 인자만 받습니다. 정적인 첫 번째 인자(값 7)는 로우어링 시점에 상수로 취급되어 로우어링된 계산 안에 내장되며, 다른 상수와 함께 접힐(folding) 수도 있습니다. 이 예에서는 2를 곱하는 연산이 단순화되어 상수 14가 되었습니다.

위에서 `trace`의 두 번째 인자는 값이 없는 형태/dtype 구조로 바꿀 수 있지만, 정적인 첫 번째 인자는 반드시 구체적인 값이어야 합니다. 그렇지 않으면 트레이싱에서 오류가 발생합니다:

```python
>>> jax.jit(f, static_argnums=0).trace(i32_scalar, i32_scalar)  # doctest: +SKIP
Traceback (most recent call last):
TypeError: unsupported operand type(s) for *: 'int' and 'ShapeDtypeStruct'

>>> jax.jit(f, static_argnums=0).trace(10, i32_scalar).lower().compile()(5)
Array(25, dtype=int32)

```

`trace`와 `lower`의 결과를 다른 프로세스에서 쓰려고 직접 직렬화하는 것은 안전하지 않습니다. 이런 용도로 제공되는 별도의 API는 {ref}`jax-501-export`를 참고하세요.

## 사전 컴파일된 함수는 변환할 수 없습니다

컴파일된 함수는 특정한 인자 JAX 타입의 조합에 특수화됩니다. 계속 다뤄 온 예제에서는 특정한 형태와 dtype을 가진 배열이 그에 해당합니다. JAX 내부의 관점에서 보면 {func}`jax.vmap` 같은 변환은 함수의 타입 시그니처를 바꾸며, 그 결과 컴파일할 때 기준으로 삼은 타입 시그니처가 무효가 됩니다. 그래서 JAX는 방침상 컴파일된 함수의 변환을 아예 허용하지 않습니다. 예를 들면 다음과 같습니다:

```python
>>> def g(x):
...   assert x.shape == (3, 2)
...   return x @ jnp.ones(2)

>>> def make_z(*shape):
...   return jnp.arange(np.prod(shape)).reshape(shape)

>>> z, zs = make_z(3, 2), make_z(4, 3, 2)

>>> g_jit = jax.jit(g)
>>> g_aot = jax.jit(g).trace(z).lower().compile()

>>> jax.vmap(g_jit)(zs)
Array([[ 1.,  5.,  9.],
       [13., 17., 21.],
       [25., 29., 33.],
       [37., 41., 45.]], dtype=float32)

>>> jax.vmap(g_aot)(zs)  # doctest: +SKIP
Traceback (most recent call last):
TypeError: Cannot apply JAX transformations to a function lowered and compiled for a particular signature. Detected argument of Tracer type <class 'jax._src.interpreters.batching.BatchTracer'>

```

`g_aot`가 자동 미분(예: {func}`jax.grad`)에 쓰일 때도 비슷한 오류가 발생합니다. `jit`이 인자의 타입 시그니처를 의미 있게 바꾸지는 않지만, 일관성을 위해 `jax.jit`을 통한 변환 역시 허용하지 않습니다.


## 디버그 정보와 분석(제공되는 경우)

JAX의 AOT 단계들은 주된 기능(로우어링, 컴파일, 실행을 분리해 명시적으로 수행하는 기능) 외에도 디버깅과 컴파일러 피드백 수집을 돕는 몇 가지 추가 기능을 제공합니다.

예를 들어 맨 처음 예제에서 보았듯이, 로우어링된 함수는 대개 텍스트 표현을 제공합니다. 컴파일된 함수도 마찬가지이며, 여기에 더해 컴파일러의 비용 분석과 메모리 분석도 제공합니다. 이 기능들은 모두 {class}`jax.stages.Lowered` 객체와 {class}`jax.stages.Compiled` 객체의 메서드로 제공됩니다(위의 `lowered.as_text()`와 `compiled.cost_analysis()`가 그 예입니다). `lowered.as_text()`의 `debug_info` 매개변수를 사용하면 소스 위치 같은 디버깅 정보를 더 얻을 수 있습니다.

이 메서드들은 직접 살펴보고 디버깅하는 데 도움을 주려는 것이지, 프로그램에서 안정적으로 쓸 수 있는 API가 아닙니다. 제공 여부와 출력은 컴파일러, 플랫폼, 런타임에 따라 다릅니다. 따라서 두 가지를 꼭 유의해야 합니다:

1. 현재 JAX 백엔드에서 어떤 기능을 쓸 수 없다면 해당 메서드는 의미 없는 값(`False`에 준하는 값)을 반환합니다. 예를 들어 JAX가 사용하는 컴파일러가 비용 분석을 제공하지 않으면 `compiled.cost_analysis()`는 `None`이 됩니다.

2. 어떤 기능을 쓸 수 있더라도, 해당 메서드가 무엇을 제공하는지에 대한 보장은 매우 제한적입니다. 반환값의 타입, 구조, 값은 JAX 설정, 백엔드/플랫폼, 버전에 따라, 심지어는 메서드를 호출할 때마다 달라질 수 있습니다. 어느 날 `compiled.cost_analysis()`가 낸 출력이 다음 날에도 같으리라고 JAX는 보장할 수 없습니다.

확실하지 않을 때는 {mod}`jax.stages`의 패키지 API 문서를 참고하세요.

## 다음 단계

이 문서에서는 `jax.jit`을 이루는 단계들을 다뤘습니다. 성능 문서의 본 흐름은 컴파일된 코드 *안에서* 동작하는 조건문과 반복문을 표현하는 방법을 다루는 {doc}`control-flow`로 이어집니다. 로우어링하거나 컴파일한 결과를 직렬화해 다른 프로세스에서 사용하려면 {ref}`jax-501-export`를 참고하세요.
