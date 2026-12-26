(jax-501-export)=
# 스테이징된 계산의 내보내기와 직렬화

<!--* freshness: { owner: "necula" reviewed: "2026-09-22" } *-->

{ref}`jax-201-aot` API가 만들어 내는 객체는 디버깅에 쓰거나, 같은 프로세스 안에서 컴파일하고 실행하는 데 쓸 수 있습니다. 하지만 로우어링(lowering)된 JAX 함수를 직렬화해 두었다가 별도의 프로세스에서, 어쩌면 한참 뒤에 컴파일하고 실행하고 싶을 때도 있습니다. 직렬화를 사용하면 다음과 같은 일이 가능합니다:

  * 다른 프로세스나 다른 머신에서 함수를 컴파일하고 실행합니다. 이때 JAX 프로그램이 없어도 되고, 스테이징(staging-out)과 로우어링을 반복할 필요도 없습니다. 추론 시스템이 그 예입니다.
  * 나중에 함수를 컴파일하고 실행할 가속기가 없는 머신에서 함수를 트레이싱(tracing)하고 로우어링합니다.
  * JAX 함수의 스냅샷을 보관합니다. 예를 들어 나중에 결과를 재현하기 위해서입니다. **참고:** 이런 용도라면 [호환성 보장](#호환성-보장)을 확인하세요.

자세한 내용은 {mod}`jax.export` API 레퍼런스를 참고하세요.

다음은 예제입니다:

```python
>>> import re
>>> import numpy as np
>>> import jax
>>> import jax.numpy as jnp
>>> from jax import export

>>> def f(x): return 2 * x * x


>>> exported: export.Exported = export.export(jax.jit(f))(
...    jax.ShapeDtypeStruct((), np.float32))

>>> # Exported 객체의 내용을 살펴볼 수 있습니다
>>> print(re.search(r".*@main.*", exported.mlir_module()).group(0))
  func.func public @main(%arg0: tensor<f32> loc("x")) -> (tensor<f32> {jax.result_info = "result"}) {

>>> # Exported를 bytearray로 직렬화할 수도 있습니다.
>>> serialized: bytearray = exported.serialize()

>>> # 직렬화된 함수는 나중에 복원하여 다른 JAX 계산에서 호출할 수 있습니다.
>>> # 다른 프로세스에서도 가능합니다.
>>> rehydrated_exp: export.Exported = export.deserialize(serialized)

>>> def callee(y):
...  return 3. * rehydrated_exp.call(y * 4.)

>>> callee(1.)
Array(96., dtype=float32)

```

직렬화는 두 단계로 나뉩니다:
   1. 내보내기: {class}`jax.export.Exported` 객체를 만듭니다. 이 객체에는 로우어링된 함수의 StableHLO와, 다른 JAX 함수에서 이 함수를 호출하는 데 필요한 메타데이터가 들어 있습니다.
   2. flatbuffers 형식을 사용해 바이트 배열로 만드는 실제 직렬화. TensorFlow와의 상호 운용에 쓸 수 있는 TensorFlow 그래프로 직렬화하는 다른 방법은 [jax2tf](https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/README.md)를 참고하세요.

**주의**: 직렬화된 bytearray는 신뢰할 수 있는 입력이어야 합니다. 역직렬화한 뒤 실행하면 jaxlib에 등록된 어떤 커스텀 호출(custom call)이든 실행될 수 있습니다.

## 역방향 모드 자동 미분 지원

직렬화는 선택적으로 고차 역방향 모드 자동 미분을 지원합니다. 프라이멀(primal) 함수와 함께 그 함수의 {func}`jax.vjp`를 사용자가 지정한 차수까지 직렬화하는 방식입니다(기본값은 0이며, 이 경우 복원된 함수는 미분할 수 없습니다):

```python
>>> import jax
>>> from jax import export
>>> from typing import Callable

>>> def f(x): return 7 * x * x * x

>>> # 프라이멀 함수와 함께 VJP를 3단계까지 직렬화합니다
>>> blob: bytearray = export.export(jax.jit(f))(1.).serialize(vjp_order=3)
>>> rehydrated_f: Callable = export.deserialize(blob).call

>>> rehydrated_f(0.1)  # 7 * 0.1^3
Array(0.007, dtype=float32, weak_type=True)

>>> jax.grad(rehydrated_f)(0.1)  # 7*3 * 0.1^2
Array(0.21000001, dtype=float32, weak_type=True)

>>> jax.grad(jax.grad(rehydrated_f))(0.1)  # 7*3*2 * 0.1
Array(4.2, dtype=float32, weak_type=True)

>>> jax.grad(jax.grad(jax.grad(rehydrated_f)))(0.1)  # 7*3*2
Array(42., dtype=float32, weak_type=True)

>>> jax.grad(jax.grad(jax.grad(jax.grad(rehydrated_f))))(0.1)  # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
ValueError: No VJP is available

```

VJP 함수는 직렬화하는 동안, 즉 JAX 프로그램을 아직 사용할 수 있을 때 지연 방식으로 계산됩니다. 따라서 {func}`jax.custom_vjp`나 {func}`jax.remat`처럼 JAX VJP의 모든 기능이 그대로 반영됩니다.

복원된 함수는 순방향 모드 자동 미분(jvp)이나 {func}`jax.vmap` 같은 다른 변환은 지원하지 않습니다.

## 호환성 보장

{mod}`jax.export` 모듈을 사용하면 다음과 같은 내보내기 호환성이 보장됩니다. JAX에서 내보내고 직렬화한 산출물은 다음 조건에 맞는 컴파일러와 JAX 런타임 시스템에서 `.deserialize`와 `.call`(즉, 컴파일과 실행)을 지원합니다:

  * 내보낼 때 사용한 JAX 버전보다 **최대 6개월 더 최신인** 경우(JAX 내보내기가 **6개월의 하위 호환성(backward compatibility)을** 제공한다고 말합니다). 내보낸 산출물을 보관해 두었다가 나중에 컴파일하고 실행하려는 경우에 유용합니다.
  * 내보낼 때 사용한 JAX 버전보다 **최대 3주 더 오래된** 경우(JAX 내보내기가 **3주의 상위 호환성(forward compatibility)을** 제공한다고 말합니다). 내보내기 전에 이미 빌드되고 배포된 소비자에서 산출물을 컴파일하고 실행하려는 경우에 유용합니다. 내보내는 시점에 이미 배포되어 있는 추론 시스템이 그 예입니다.

(구체적인 호환 기간은 JAX가 [jax2tf에 대해 약속한 것](https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/README.md#usage-saved-model)과 같으며, [TensorFlow 호환성](https://www.tensorflow.org/guide/versions#graph_and_checkpoint_compatibility_when_extending_tensorflow)을 바탕으로 합니다. "하위 호환성"이라는 용어는 추론 시스템 같은 소비자의 관점에서 쓴 것입니다.)

**중요한 것은 내보내는 쪽과 소비하는 쪽의 구성 요소가 언제 빌드되었는지이며**, 내보내기와 컴파일이 일어나는 시점이 아닙니다. 호환되지 않을 가능성을 줄이려면, JAX를 소스에서 빌드하는 경우 **소비자 시스템을 가능한 한 자주 다시 빌드하고 배포하세요**.

릴리스된 JAX 버전을 사용한다면, 보관용 산출물은 **가장 최근에 릴리스된 jaxlib 버전으로** 내보내세요.

`jax.export` API를 우회해서 StableHLO 코드를 얻은 뒤(예: `jax.jit(f).lower(1.).compiler_ir()`) 이를 다른 빌드의 JAX나 jaxlib에서 사용하려는 경우에는 호환성 보장이 적용되지 않습니다. 직접 로우어링하는 것과 달리, {mod}`jax.export` 모듈은 [StableHLO의 이식 가능한 산출물(portable artifact) 기능](https://github.com/openxla/stablehlo/blob/main/docs/compatibility.md)을 사용해 StableHLO 연산 집합(opset)이 바뀔 가능성에 대처합니다.

하위 호환 기간보다 오래된 모델을 역직렬화하려고 하면 JAX 역직렬화기에서 오류가 발생하거나, JAX나 XLA에서 이해하기 어려운 오류 또는 크래시가 발생할 수 있습니다. 역직렬화 오류가 발생하면 `--jax_export_deserialize_expired_versions=1` 플래그(또는 `JAX_EXPORT_DESERIALIZE_EXPIRED_VERSIONS=1` 환경 변수)를 시도해 볼 수 있습니다. 이렇게 하면 오래된 직렬화 산출물을 새로 만드는 동안 작업을 계속할 약간의 시간을 벌 수도 있습니다.

**주의**: `--jax_export_deserialize_expired_versions=1`을 활성화하면 역직렬화 동작이 언제든지 바뀔 수 있음을 받아들이는 것입니다. 오래된 직렬화 산출물을 최대한 빨리 새로 만드는 것은 사용자의 책임입니다.

### 커스텀 호출의 호환성 보장

한편 원시 StableHLO에는 C++ 함수를 참조하는 커스텀 호출이 들어 있을 수 있습니다. JAX는 선형대수 프리미티브(primitive), 샤딩 애너테이션, Pallas 커널 등 소수의 프리미티브를 로우어링할 때 커스텀 호출을 사용합니다. 이런 커스텀 호출은 StableHLO의 호환성 보장 대상이 아닙니다. 이 함수들의 C++ 구현은 거의 바뀌지 않지만, 바뀔 수도 있습니다.

상위 호환성을 보장하기 위해, JAX 로우어링 규칙이 새로운 커스텀 호출 대상을 사용하도록 바뀌면 JAX는 3주 동안 새 대상을 사용하지 않습니다. 최신 로우어링 규칙을 사용하려면 `--jax_export_ignore_forward_compatibility=1` 설정 플래그나 `JAX_EXPORT_IGNORE_FORWARD_COMPATIBILITY=1` 환경 변수를 지정하세요.

커스텀 호출 중 일부만 안정성이 보장되며 호환성 보장을 받습니다([목록 보기](https://github.com/search?q=repo%3Ajax-ml%2Fjax++%22_CUSTOM_CALL_TARGETS_GUARANTEED_STABLE+%3D%22+path%3A_export.py&amp%3Btype=code&type=code)). 허용 목록에는 하위 호환성 테스트와 함께 커스텀 호출 대상을 계속 추가하고 있습니다. 그 밖의 커스텀 호출 대상을 호출하는 코드를 직렬화하려고 하면 내보내는 도중에 오류가 발생합니다.

특정 커스텀 호출, 예를 들어 대상이 `my_target`인 커스텀 호출에 대해 이 안전 검사를 비활성화하려면 `export` 메서드의 `disabled_checks` 매개변수에 `export.DisabledSafetyCheck.custom_call("my_target")`을 추가하면 됩니다.

또는 `export.DisabledSafetyCheck.custom_call("ALL")`로 모든 커스텀 호출에 대한 검사를 비활성화할 수도 있습니다. 이 방법은 내보내기 호환성이 필요 없을 때만 사용해야 합니다.

다음 예제는 특정 커스텀 호출에 대한 검사를 비활성화하는 방법을 보여 줍니다:

```python
>>> import jax
>>> from jax import export
>>> from jax import lax
>>> from jax._src import core
>>> from jax._src.interpreters import mlir
>>> # 커스텀 호출을 기반으로 하는 새 프리미티브를 정의합니다
>>> new_prim = core.Primitive("new_prim")
>>> _ = new_prim.def_abstract_eval(lambda x: x)
>>> _ = mlir.register_lowering(new_prim, lambda ctx, o: mlir.custom_call("my_new_prim", operands=[o], result_types=[o.type]).results)
>>> print(jax.jit(new_prim.bind).lower(1.).compiler_ir())
module @jit_bind attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<f32>) -> (tensor<f32> {jax.result_info = "result"}) {
    %0 = stablehlo.custom_call @my_new_prim(%arg0) {api_version = 2 : i32, backend_config = ""} : (tensor<f32>) -> tensor<f32>
    return %0 : tensor<f32>
  }
}

>>> # 내보내려고 하면 오류가 발생합니다
>>> export.export(jax.jit(new_prim.bind))(1.)  # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
ValueError: Cannot serialize code with custom calls whose targets have no compatibility guarantees. [...] stablehlo.custom_call @my_new_prim(%arg0) [...]

>>> # `DisabledSafetyCheck.custom_call`을 전달하면 오류를 피할 수 있습니다
>>> exp = export.export(
...    jax.jit(new_prim.bind),
...    disabled_checks=[export.DisabledSafetyCheck.custom_call("my_new_prim")])(1.)

```

호환성 보장에 관한 개발자용 정보는 {ref}`jax-501-export-ensuring-compat`을 참고하세요.

## 크로스 플랫폼 및 멀티 플랫폼 내보내기

소수의 JAX 프리미티브는 플랫폼에 따라 로우어링 방식이 다릅니다. 기본적으로 코드는 내보내기를 수행하는 머신에 있는 가속기에 맞춰 로우어링되고 내보내집니다:

```python
>>> from jax import export
>>> export.default_export_platform()
'cpu'

```

코드를 내보낼 때 대상으로 삼은 가속기가 없는 머신에서 `Exported` 객체를 컴파일하려고 하면 안전 검사에 걸려 오류가 발생합니다.

어떤 플랫폼용으로 코드를 내보낼지 명시적으로 지정할 수도 있습니다. 따라서 내보내는 시점에 사용할 수 있는 가속기와 다른 가속기를 지정할 수 있고, 나아가 멀티 플랫폼 내보내기를 지정해 여러 플랫폼에서 컴파일하고 실행할 수 있는 `Exported` 객체를 얻을 수도 있습니다.

```python
>>> import jax
>>> from jax import export
>>> from jax import lax

>>> # `tpu`, `cpu`, `cuda`, `rocm`처럼 내보낼 플랫폼을 지정할 수 있습니다.
>>> # 현재 머신에 해당 가속기가 없어도 됩니다.
>>> exp = export.export(jax.jit(lax.cos), platforms=['tpu'])(1.)

>>> # 하지만 TPU가 없는 머신에서 `exp`를 컴파일하려고 하면
>>> # 오류가 발생합니다.
>>> exp.call(1.)  # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
ValueError: Function 'cos' was exported for platforms '('tpu',)' but it is used on '('cpu',)'.

>>> # `export`에 `DisabledSafetyCheck.platform` 매개변수를 전달하면
>>> # 오류를 피할 수 있습니다. 로우어링된 코드가 현재 컴파일 플랫폼에서도
>>> # 문제없이 실행되리라고 믿을 만한 이유가 있을 때 쓸 수 있습니다
>>> # (이 예제의 `cos`가 그런 경우입니다):
>>> exp_unsafe = export.export(jax.jit(lax.cos),
...    platforms=['tpu'],
...    disabled_checks=[export.DisabledSafetyCheck.platform()])(1.)

>>> exp_unsafe.call(1.)
Array(0.5403023, dtype=float32, weak_type=True)

>>> # 멀티 플랫폼 로우어링도 비슷합니다
>>> exp_multi = export.export(jax.jit(lax.cos),
...    platforms=['tpu', 'cpu', 'cuda'])(1.)
>>> exp_multi.call(1.)
Array(0.5403023, dtype=float32, weak_type=True)

```

멀티 플랫폼으로 내보내면 StableHLO에 여러 개의 로우어링이 들어가지만, 이를 필요로 하는 프리미티브에 대해서만 그렇습니다. 따라서 결과 모듈의 크기는 기본 내보내기로 만든 모듈보다 아주 조금만 클 것입니다. 극단적인 예로, 플랫폼별 로우어링이 필요한 프리미티브가 전혀 없는 모듈을 직렬화하면 단일 플랫폼 내보내기와 똑같은 StableHLO를 얻습니다.

```python
>>> import jax
>>> from jax import export
>>> from jax import lax
>>> # 꽤 큰 함수
>>> def f(x):
...   for i in range(1000):
...     x = jnp.cos(x)
...   return x

>>> exp_single = export.export(jax.jit(f))(1.)
>>> len(exp_single.mlir_module_serialized)  # doctest: +SKIP
9220

>>> exp_multi = export.export(jax.jit(f),
...                           platforms=["cpu", "tpu", "cuda"])(1.)
>>> len(exp_multi.mlir_module_serialized)  # doctest: +SKIP
9282

```

## 형태 다형적 내보내기

JIT 모드에서 JAX는 입력 형태의 조합마다 함수를 따로 트레이싱하고 로우어링합니다. 내보내기에서는 경우에 따라 일부 입력 차원에 차원 변수(dimension variable)를 사용하여, 여러 입력 형태 조합에 쓸 수 있는 산출물을 만들 수 있습니다.

{ref}`jax-501-shape-poly` 문서를 참고하세요.

## 장치 다형적 내보내기

내보낸 산출물에는 입력, 출력, 일부 중간값에 대한 샤딩 애너테이션이 들어 있을 수 있지만, 이 애너테이션은 내보내는 시점에 존재하던 실제 물리 장치를 직접 가리키지 않습니다. 대신 논리 장치를 가리킵니다. 따라서 내보낼 때 사용한 것과 다른 물리 장치에서 산출물을 컴파일하고 실행할 수 있습니다.

장치 다형적으로 내보내는 가장 깔끔한 방법은 메시 형태와 축 이름만 담고 있는 `jax.sharding.AbstractMesh`로 만든 샤딩을 사용하는 것입니다. 하지만 구체적인 장치로 이루어진 메시로 만든 샤딩을 사용해도 같은 결과를 얻을 수 있습니다. 메시에 있는 실제 장치는 트레이싱과 로우어링에서 무시되기 때문입니다:

```python
>>> import jax
>>> from jax import export
>>> from jax.sharding import AbstractMesh, Mesh, NamedSharding
>>> from jax.sharding import PartitionSpec as P
>>>
>>> # 내보내기에 AbstractMesh를 사용합니다
>>> export_mesh = AbstractMesh((4,), ("a",))

>>> def f(x):
...   return x.T

>>> exp = export.export(jax.jit(f))(
...    jax.ShapeDtypeStruct((32,), dtype=np.int32,
...                         sharding=NamedSharding(export_mesh, P("a"))))

>>> # `exp`는 몇 개의 장치용으로 내보냈는지 알고 있습니다.
>>> exp.nr_devices
4

>>> # 입력의 샤딩도 알고 있습니다. 이 샤딩은 `exp`를 호출할 때
>>> # 적용됩니다.
>>> exp.in_shardings_jax(export_mesh)
(NamedSharding(mesh=AbstractMesh('a': 4, axis_types=(Explicit,)), spec=P('a',)),)

>>> # 구체적인 장치 집합을 사용해서 내보낼 수도 있습니다
>>> concrete_devices = jax.local_devices()[:4]
>>> concrete_mesh = Mesh(concrete_devices, ("a",))
>>> exp2 = export.export(jax.jit(f))(
...    jax.ShapeDtypeStruct((32,), dtype=np.int32,
...                         sharding=NamedSharding(concrete_mesh, P("a"))))

>>> # Exported를 호출할 때는 구체적인 장치 집합을 사용해야 합니다
>>> arg = jax.device_put(jnp.arange(8 * 4),
...                      NamedSharding(concrete_mesh, P("a")))

>>> res1 = exp.call(arg)
>>> # 결과의 처음 두 샤드를 확인합니다
>>> [f"device={s.device} index={s.index}" for s in res1.addressable_shards[:2]]
['device=cpu:0 index=(slice(0, 8, None),)', 'device=cpu:1 index=(slice(8, 16, None),)']

>>> # 장치 개수만 같다면, 다른 장치 4개와 형태가 다른 메시로도
>>> # `exp`를 호출할 수 있습니다.
>>> other_mesh = Mesh(np.array(jax.local_devices()[2:6]).reshape((2, 2)), ("b", "c"))
>>> res2 = exp.call(jax.device_put(arg,
...                                NamedSharding(other_mesh, P("b"))))

>>> # 결과의 처음 두 샤드를 확인합니다. 출력이 비슷하게 샤딩된 점에
>>> # 주목하세요. 즉, 입력이 exp.in_shardings에 따라
>>> # 다시 샤딩되었다는 뜻입니다.
>>> [f"device={s.device} index={s.index}" for s in res2.addressable_shards[:2]]
['device=cpu:2 index=(slice(0, 8, None),)', 'device=cpu:3 index=(slice(8, 16, None),)']

```

내보낼 때와 다른 개수의 장치로 산출물을 호출하려고 하면 오류가 발생합니다:

```python
>>> import jax
>>> from jax import export
>>> from jax.sharding import Mesh, NamedSharding
>>> from jax.sharding import PartitionSpec as P

>>> export_devices = jax.local_devices()
>>> export_mesh = Mesh(np.array(export_devices), ("a",))
>>> def f(x):
...   return x.T

>>> exp = export.export(jax.jit(f))(
...    jax.ShapeDtypeStruct((4 * len(export_devices),), dtype=np.int32,
...                         sharding=NamedSharding(export_mesh, P("a"))))

>>> arg = jnp.arange(4 * len(export_devices))
>>> exp.call(arg)  # doctest: +IGNORE_EXCEPTION_DETAIL
Traceback (most recent call last):
ValueError: Function f was exported for 8 devices and is called in a context with 1 devices, which is not allowed.

```

호출하는 쪽에서 새로 만든 메시를 사용해 산출물을 호출할 수 있도록, 입력을 샤딩해 주는 도우미 함수가 있습니다:

```python
>>> import jax
>>> from jax import export
>>> from jax.sharding import Mesh, NamedSharding
>>> from jax.sharding import PartitionSpec as P

>>> export_devices = jax.local_devices()
>>> export_mesh = Mesh(np.array(export_devices), ("a",))
>>> def f(x):
...   return x.T


>>> exp = export.export(jax.jit(f))(
...    jax.ShapeDtypeStruct((4 * len(export_devices),), dtype=np.int32,
...                         sharding=NamedSharding(export_mesh, P("a"))))

>>> # `exp`를 호출할 메시를 준비합니다.
>>> calling_mesh = Mesh(np.array(export_devices[::-1]), ("a",))

>>> # `exp`가 기대하는 방식대로 인자를 샤딩합니다.
>>> arg = jnp.arange(4 * len(export_devices))
>>> sharded_arg = jax.device_put(arg, exp.in_shardings_jax(calling_mesh)[0])
>>> res = exp.call(sharded_arg)

```

특별한 기능이 하나 더 있습니다. 함수를 장치 1개용으로 내보냈고 샤딩 애너테이션이 들어 있지 않다면, 형태는 같지만 여러 장치에 샤딩된 인자로 호출할 수 있습니다. 이때 컴파일러가 함수를 알맞게 샤딩합니다:

```python
>>> import jax
>>> from jax import export
>>> from jax.sharding import Mesh, NamedSharding
>>> from jax.sharding import PartitionSpec as P

>>> def f(x):
...   return jnp.cos(x)

>>> arg = jnp.arange(4)
>>> exp = export.export(jax.jit(f))(arg)
>>> exp.in_avals
(ShapedArray(int32[4]),)

>>> exp.nr_devices
1

>>> # `exp`를 호출할 메시를 준비합니다.
>>> calling_mesh = Mesh(jax.local_devices()[:4], ("b",))

>>> # `exp`가 기대하는 방식대로 인자를 샤딩합니다.
>>> sharded_arg = jax.device_put(arg,
...                              NamedSharding(calling_mesh, P("b")))
>>> res = exp.call(sharded_arg)

```

## 호출 규약 버전

JAX의 내보내기 지원은 효과(effect)를 지원하는 등 시간이 지나면서 발전해 왔습니다. 호환성을 지원하기 위해([호환성 보장](#호환성-보장) 참고) 각 `Exported`에 호출 규약(calling convention) 버전을 기록해 둡니다. 2025년 7월(JAX 0.7.0)부터 함수는 기본적으로 버전 10으로 내보내집니다({ref}`전체 호출 규약 버전 <jax-501-export-calling-convention-version>` 참고):

```python
>>> from jax import export
>>> exp: export.Exported = export.export(jnp.cos)(1.)
>>> exp.calling_convention_version
10

```

내보내기 API는 시점에 따라 일정 범위의 호출 규약 버전을 지원할 수 있습니다. 사용할 호출 규약 버전은 `--jax_export_calling_convention_version` 플래그나 `JAX_EXPORT_CALLING_CONVENTION_VERSION` 환경 변수로 제어합니다:

```python
>>> from jax import export
>>> (export.minimum_supported_calling_convention_version, export.maximum_supported_calling_convention_version)
(9, 10)

>>> from jax._src import config
>>> with config.jax_export_calling_convention_version(10):
...  exp = export.export(jnp.cos)(1.)
...  exp.calling_convention_version
10

```

6개월이 지난 호출 규약 버전을 생성하거나 소비하는 기능은 지원을 중단할 수 있습니다.

### 모듈 호출 규약

`Exported.mlir_module`에는 `main` 함수가 있습니다. 이 함수는 모듈이 여러 플랫폼을 지원하면(`len(platforms) > 1`) 선택적인 첫 번째 인자로 플랫폼 인덱스를 받고, 이어서 순서가 있는 효과(ordered effect)에 대응하는 토큰 인자를, 그다음에 남겨진 배열 인자(`module_kept_var_idx`와 `in_avals`에 대응)를 받습니다. 플랫폼 인덱스는 현재 컴파일 플랫폼이 `platforms` 시퀀스에서 몇 번째인지를 나타내는 i32 또는 i64 스칼라입니다.

내부 함수는 다른 호출 규약을 사용합니다. 선택적인 플랫폼 인덱스 인자, 선택적인 차원 변수 인자(i32 또는 i64 타입의 스칼라 텐서), (순서가 있는 효과가 있을 때) 선택적인 토큰 인자, 일반 배열 인자의 순서입니다. 차원 인자는 `args_avals`에 나타나는 차원 변수에 대응하며, 이름순으로 정렬됩니다.

타입이 `f32[w, 2 * h]`인 배열 인자 하나를 받는 함수를 로우어링한다고 해 봅시다. 여기서 `w`와 `h`는 차원 변수입니다. 멀티 플랫폼 로우어링을 사용하고, 순서가 있는 효과가 하나 있다고 가정합니다. 그러면 `main` 함수는 다음과 같습니다:

```
      func public main(
            platform_index: i32 {jax.global_constant="_platform_index"},
            token_in: token,
            arg: f32[?, ?]) {
         arg_w = hlo.get_dimension_size(arg, 0)
         dim1 = hlo.get_dimension_size(arg, 1)
         arg_h = hlo.floordiv(dim1, 2)
         call _check_shape_assertions(arg)  # 아래 참고
         token = new_token()
         token_out, res = call _wrapped_jax_export_main(platform_index,
                                                        arg_h,
                                                        arg_w,
                                                        token_in,
                                                        arg)
         return token_out, res
      }
```

실제 계산은 `_wrapped_jax_export_main`에 있으며, 이 함수는 차원 변수 `h`와 `w`의 값도 받습니다.

`_wrapped_jax_export_main`의 시그니처는 다음과 같습니다:

```
      func private _wrapped_jax_export_main(
          platform_index: i32 {jax.global_constant="_platform_index"},
          arg_h: i32 {jax.global_constant="h"},
          arg_w: i32 {jax.global_constant="w"},
          arg_token: stablehlo.token {jax.token=True},
          arg: f32[?, ?]) -> (stablehlo.token, ...)
```

호출 규약 버전 9 이전에는 효과에 대한 호출 규약이 달랐습니다. `main` 함수는 토큰을 받거나 반환하지 않았습니다. 대신 `i1[0]` 타입의 더미 토큰을 만들어 `_wrapped_jax_export_main`에 전달했고, 이 함수는 `i1[0]` 타입의 더미 토큰을 받아 내부에서 실제 토큰을 만든 다음 내부 함수에 전달했습니다. 내부 함수는 (호출 규약 버전 9 전후 모두) 실제 토큰을 사용합니다.

또한 호출 규약 버전 9부터는 플랫폼 인덱스나 차원 변수 값을 담는 함수 인자에 `jax.global_constant` 문자열 속성이 붙습니다. 이 속성의 값은 전역 상수의 이름으로, `_platform_index`이거나 차원 변수 이름입니다. 알 수 없는 경우에는 전역 상수 이름이 비어 있을 수 있습니다. 일부 전역 상수 계산은 `floor_divide`의 경우처럼 내부 함수를 사용합니다. 이런 함수는 모든 인자에 `jax.global_constant` 속성이 붙으며, 이는 함수의 결과도 전역 상수라는 뜻입니다.

`main`에는 `_check_shape_assertions` 호출이 들어 있습니다. JAX 트레이싱은 `arg.shape[1]`이 짝수이고 `w`와 `h`가 모두 1 이상이라고 가정합니다. 모듈을 호출할 때 이 제약 조건을 검사해야 합니다. 이를 위해 특수한 커스텀 호출 `@shape_assertion`을 사용합니다. 이 커스텀 호출은 첫 번째 피연산자로 불리언 값을 받고, 형식 지정자 `{0}`, `{1}` 등을 포함할 수 있는 문자열 속성 `error_message`와, 형식 지정자에 대응하는 가변 개수의 정수 스칼라 피연산자를 받습니다.

```
       func private _check_shape_assertions(arg: f32[?, ?]) {
         # w가 1 이상인지 검사합니다
         arg_w = hlo.get_dimension_size(arg, 0)
         custom_call @shape_assertion(arg_w >= 1, arg_w,
            error_message="Dimension variable 'w' must have integer value >= 1. Found {0}")
         # dim1이 짝수인지 검사합니다
         dim1 = hlo.get_dimension_size(arg, 1)
         custom_call @shape_assertion(dim1 % 2 == 0, dim1 % 2,
            error_message="Division had remainder {0} when computing the value of 'h'")
         # h가 1 이상인지 검사합니다
         arg_h = hlo.floordiv(dim1, 2)
         custom_call @shape_assertion(arg_h >= 1, arg_h,
            error_message="Dimension variable 'h' must have integer value >= 1. Found {0}")
```

(jax-501-export-calling-convention-version)=

### 호출 규약 버전 목록

호출 규약 버전 번호의 이력은 다음과 같습니다:

  * 버전 1은 MHLO와 CHLO를 사용해 코드를 직렬화했습니다. 더 이상 지원하지 않습니다.
  * 버전 2는 StableHLO와 CHLO를 지원합니다. 2022년 10월부터 사용했습니다. 더 이상 지원하지 않습니다.
  * 버전 3은 플랫폼 검사와 여러 플랫폼을 지원합니다. 2023년 2월부터 사용했습니다. 더 이상 지원하지 않습니다.
  * 버전 4는 호환성이 보장되는 StableHLO를 지원합니다. JAX 네이티브 직렬화가 출시된 시점에서 가장 이른 버전입니다. JAX에서 2023년 3월 15일부터 사용했습니다(cl/516885716). 2023년 3월 28일부터는 `dim_args_spec`을 사용하지 않습니다(cl/520033493). 이 버전에 대한 지원은 2023년 10월 17일에 중단되었습니다(cl/573858283).
  * 버전 5는 `call_tf_graph` 지원을 추가합니다. 현재 일부 특수한 용도에 사용됩니다. JAX에서 2023년 5월 3일부터 사용했습니다(cl/529106145).
  * 버전 6은 `disabled_checks` 속성 지원을 추가합니다. 이 버전에서는 `platforms` 속성이 비어 있으면 안 됩니다. XlaCallModule에서 2023년 6월 7일부터 지원하며, JAX에서는 2023년 6월 13일(JAX 0.4.13)부터 사용할 수 있습니다.
  * 버전 7은 `stablehlo.shape_assertion` 연산과 `disabled_checks`에 지정하는 `shape_assertions` 지원을 추가합니다. [형태 다형성 사용 시의 오류](https://github.com/jax-ml/jax/blob/main/jax/experimental/jax2tf/README.md#errors-in-presence-of-shape-polymorphism)를 참고하세요. XlaCallModule에서 2023년 7월 12일부터 지원하고(cl/547482522), JAX 직렬화에서는 2023년 7월 20일(JAX 0.4.14)부터 사용할 수 있으며, 2023년 8월 12일(JAX 0.4.15)부터 기본값이 되었습니다.
  * 버전 8은 `jax.uses_shape_polymorphism` 모듈 속성 지원을 추가하고, 이 속성이 있을 때만 형태 정제(shape refinement) 패스를 활성화합니다. XlaCallModule에서 2023년 7월 21일부터 지원하고(cl/549973693), JAX에서는 2023년 7월 26일(JAX 0.4.14)부터 사용할 수 있으며, 2023년 10월 21일(JAX 0.4.20)부터 기본값이 되었습니다.
  * 버전 9는 효과 지원을 추가합니다. 정확한 호출 규약은 `export.Exported`의 docstring을 참고하세요. 이 호출 규약 버전에서는 플랫폼 인덱스와 차원 변수 인자에 `jax.global_constant` 속성도 붙입니다. XlaCallModule에서 2023년 10월 27일부터 지원하고, JAX에서는 2023년 10월 20일(JAX 0.4.20)부터 사용할 수 있으며, 2024년 2월 1일(JAX 0.4.24)부터 기본값이 되었습니다. 2024년 3월 27일부터 버전 10이 추가될 때까지 지원되는 유일한 버전이었습니다.
  * 버전 10은 `jax.config.use_shardy_partitioner` 값을 XlaCallModule로 전파합니다. XlaCallModule에서 2025년 5월 20일부터 지원하며, JAX에서는 2025년 7월 14일(JAX 0.7.0)부터 기본값이 되었습니다.

## 개발자 문서

(jax-501-export-debugging)=
### 디버깅

내보낸 모듈을 로그로 남길 수 있습니다. 사용하는 플래그는 OSS와 Google 내부에서 조금 다릅니다. OSS에서는 다음과 같이 합니다:

```shell
# python에서 로그 출력
python tests/export_test.py JaxExportTest.test_basic -v=3
# 또는 pytest에서 /tmp/mylog.txt로 로그 출력
pytest tests/export_test.py -k test_basic --log-level=3 --log-file=/tmp/mylog.txt
```

다음과 같은 형식의 로그 줄이 표시됩니다:
```shell
I0619 10:54:18.978733 8299482112 _export.py:606] Exported JAX function: fun_name=sin version=9 lowering_platforms=('cpu',) disabled_checks=()
I0619 10:54:18.978767 8299482112 _export.py:607] Define JAX_DUMP_IR_TO to dump the module.
```

환경 변수 `JAX_DUMP_IR_TO`를 디렉터리로 설정하면 내보낸 HLO 모듈과 JIT 컴파일된 HLO 모듈이 그곳에 저장됩니다.

```shell
JAX_DUMP_IR_TO=/tmp/export.dumps pytest tests/export_test.py -k test_basic --log-level=3 --log-file=/tmp/mylog.txt
INFO     absl:_export.py:606 Exported JAX function: fun_name=sin version=9 lowering_platforms=('cpu',) disabled_checks=()
INFO     absl:_export.py:607 The module was dumped to jax_ir0_jit_sin_export.mlir.
```

내보낸 모듈(이름이 `..._export.mlir`)과 JIT 컴파일된 모듈(이름이 `..._compile.mlir`)이 모두 표시됩니다:
```shell
$ ls -l /tmp/export.dumps/
total 32
-rw-rw-r--@ 1 necula  wheel  2316 Jun 19 11:04 jax_ir0_jit_sin_export.mlir
-rw-rw-r--@ 1 necula  wheel  2279 Jun 19 11:04 jax_ir1_jit_sin_compile.mlir
-rw-rw-r--@ 1 necula  wheel  3377 Jun 19 11:04 jax_ir2_jit_call_exported_compile.mlir
-rw-rw-r--@ 1 necula  wheel  2333 Jun 19 11:04 jax_ir3_jit_my_fun_export.mlir
```

디버깅 로그를 추가로 활성화하려면 `JAX_DEBUG_LOG_MODULES=jax._src.export`로 설정하세요.

(jax-501-export-ensuring-compat)=
### 상위 및 하위 호환성 보장하기

이 섹션에서는 JAX 개발자가 [호환성 보장](#호환성-보장)을 지키기 위해 따라야 하는 절차를 설명합니다.

한 가지 까다로운 점은 외부 사용자가 JAX와 jaxlib을 별도의 패키지로 설치하며, 결국 JAX보다 오래된 jaxlib을 쓰게 되는 경우가 많다는 것입니다. 커스텀 호출은 jaxlib에 있고, 내보낸 산출물을 소비하는 쪽에는 jaxlib만 관련이 있습니다. 절차를 단순하게 하기 위해, 외부 사용자에게는 호환 기간이 jaxlib 릴리스를 기준으로 정의되며, 더 오래된 버전으로 JAX가 동작하더라도 반드시 새 jaxlib으로 내보내는 것은 사용자의 책임이라고 안내하고 있습니다.

따라서 jaxlib 릴리스만 신경 쓰면 됩니다. jaxlib을 릴리스하면, 그 버전을 최소 허용 버전으로 강제하지 않더라도 하위 호환성 지원 중단까지의 기간을 세기 시작할 수 있습니다.

JAX 로우어링 규칙에서 사용하는 커스텀 호출 대상 `T`를 추가하거나 삭제하거나 그 의미를 바꿔야 한다고 해 봅시다. 다음은 (jaxlib에 있는 커스텀 호출 대상을 변경할 때) 가능한 일정입니다:

  1. "D - 1"일, 변경 전입니다. 현재 내부에서 사용 중인 JAX 버전이 `0.4.31`(다음 JAX 및 jaxlib 릴리스의 버전)이라고 합시다. JAX 로우어링 규칙은 커스텀 호출 `T`를 사용합니다.
  2. "D"일, 새 커스텀 호출 대상 `T_NEW`를 추가합니다. `T`를 그 자리에서 수정하지 말고 새 커스텀 호출 대상을 만든 다음, 약 6개월 뒤에 이전 대상을 정리해야 합니다:
       * 아래 단계를 구현한 예제 [PR #20997](https://github.com/jax-ml/jax/pull/20997)을 참고하세요.
       * 커스텀 호출 대상 `T_NEW`를 추가합니다.
       * 기존에 `T`를 사용하던 JAX 로우어링 규칙이 다음과 같이 조건에 따라 `T_NEW`를 사용하도록 바꿉니다:

        ```python
        from jax._src import config
        from jax._src.lib import version as jaxlib_version

        def my_lowering_rule(ctx: LoweringRuleContext, ...):
          if ctx.is_forward_compat() or jaxlib_version < (0, 4, 31):
            # 대상 T를 사용하는 이전 로우어링입니다. T에 대해
            # 상위 호환성 모드이거나, OSS에서 오래된 jaxlib을
            # 사용하고 있을 때 쓰입니다.
            return hlo.custom_call("T", ...)
          else:
            # 대상 T_NEW를 사용하는 새 로우어링입니다. 버전이
            # `>= (0, 4, 31)`인 jaxlib을 사용하고 있고(또는
            # 내부에서 사용하는 경우이고), 동시에 JIT 모드일 때
            # 쓰입니다.
            return hlo.custom_call("T_NEW", ...)
        ```
       * JIT 모드이거나 사용자가 `--jax_export_ignore_forward_compatibility=true`를 전달한 경우에는 상위 호환성 모드가 항상 false입니다.
       * 이 시점에는 내보내기가 아직 `T_NEW`를 사용하지 않습니다.
  3. 이전 단계 이후부터 다음 단계 전까지 아무 때나 할 수 있습니다. `T_NEW`에 대한 하위 호환성 테스트를 추가하고, `_export.py`의 [`_CUSTOM_CALL_TARGETS_GUARANTEED_STABLE`](https://github.com/search?q=repo%3Ajax-ml%2Fjax++%22_CUSTOM_CALL_TARGETS_GUARANTEED_STABLE+%3D%22+path%3A_export.py&amp%3Btype=code&type=code) 목록에 `T_NEW`를 추가합니다.
       * 하위 호환성 테스트를 추가하는 방법은 [export_back_compat_test_util.py](https://github.com/search?q=repo%3Ajax-ml%2Fjax+++path%3Aexport_back_compat_test_util.py&amp%3Btype=code&type=code)의 맨 위에 있습니다.
       * [PR #29488](https://github.com/jax-ml/jax/pull/29488)에 예가 있습니다.
       * 다음 단계 전에 이 작업을 하면 내보내기는 아직 `T_NEW` 로우어링을 사용하지 않으므로, `self.run_one_test` 호출을 `with config.export_ignore_forward_compatibility(True):`로 감싸야 합니다. 이 코드는 실제로 4단계에 이르면 제거할 수 있습니다.
       * 새 jaxlib 버전에서만 테스트를 활성화해야 할 수도 있습니다.
  4. "D + 21"일(상위 호환 기간의 끝, 21일보다 더 늦어도 됩니다): 로우어링 코드에서 `forward_compat_mode`를 제거합니다. 이제부터 새 `jaxlib`을 사용하는 한 내보내기에서 새 커스텀 호출 대상 `T_NEW`를 사용하기 시작합니다.
  5. "RELEASE > D"일(`D` 이후 첫 JAX 릴리스 날짜, 버전 `0.4.31`을 릴리스하는 날): 6개월의 하위 호환 기간을 세기 시작합니다. 이는 `T`가 이미 안정성을 보장하고 있는 커스텀 호출 대상, 즉 [`_CUSTOM_CALL_TARGETS_GUARANTEED_STABLE`](https://github.com/search?q=repo%3Ajax-ml%2Fjax++%22_CUSTOM_CALL_TARGETS_GUARANTEED_STABLE+%3D%22+path%3A_export.py&amp%3Btype=code&type=code)에 있는 대상일 때만 의미가 있습니다.
      * `RELEASE`가 상위 호환 기간 `[D, D + 21]` 안에 있고 `RELEASE`를 최소 허용 jaxlib 버전으로 정한다면, JIT 분기에서 `jaxlib_version < (0, 4, 31)` 조건을 제거할 수 있습니다.
  6. "RELEASE + 180"일(하위 호환 기간의 끝, 180일보다 더 늦어도 됩니다): 이 시점에는 최소 jaxlib 버전을 이미 올렸어야 하므로, 로우어링 조건 `jaxlib_version < (0, 4, 31)`은 이미 제거되었고 JAX 로우어링은 `T`에 대한 커스텀 호출을 생성할 수 없습니다.
      * 이전 커스텀 호출 대상 `T`의 C++ 구현을 제거합니다.
      * `T`에 대한 하위 호환성 테스트도 제거합니다.

## 컴파일된 실행 파일 직렬화하기

`jax.export`는 StableHLO 수준에서 계산을 직렬화합니다. 머신 간에, 그리고 (위에서 보장하는 범위 안에서) 버전 간에 이식할 수 있지만, 불러올 때 여전히 컴파일이 필요합니다. 컴파일을 아예 건너뛰고 싶다면 실험적 모듈인 {mod}`jax.experimental.serialize_executable`이 있습니다. 이 모듈은 사전 컴파일(AOT, {ref}`jax-201-aot`)로 만든 *컴파일된* 실행 파일을 pickle로 저장하는 `serialize`와 `deserialize_and_load`를 제공합니다. 컴파일된 실행 파일은 내보낸 모듈보다 훨씬 깨지기 쉽습니다. 컴파일할 때의 정확한 가속기 종류, 런타임 버전, 장치 토폴로지에 종속되며, 호환성은 전혀 보장되지 않습니다. 같은 머신에서 재시작할 때 재컴파일을 피하려는 흔한 목적이라면, 보통 영구 컴파일 캐시({ref}`jax-501-compilation-cache`)가 더 나은 도구입니다.

## jax.experimental.export에서 마이그레이션하기

2024년 6월 18일(JAX 버전 0.4.30)에 `jax.experimental.export` API를 지원 중단 예정(deprecated)으로 지정하고 `jax.export` API로 대체했습니다. 몇 가지 사소한 변경 사항이 있습니다:

  * `jax.experimental.export.export`:
    * 이전 함수는 임의의 Python 호출 가능 객체나 `jax.jit`의 결과를 모두 받았습니다. 이제는 후자만 받습니다. `export`를 호출하기 전에, 내보낼 함수에 직접 `jax.jit`을 적용해야 합니다.
    * 이전의 `lowering_parameters` 키워드 인자는 이제 이름이 `platforms`입니다.
  * `jax.experimental.export.default_lowering_platform()`은 이제 {func}`jax.export.default_export_platform`에 있습니다.
  * `jax.experimental.export.call`은 이제 {class}`jax.export.Exported` 객체의 메서드입니다. `export.call(exp)` 대신 `exp.call`을 사용하세요.
  * `jax.experimental.export.serialize`는 이제 {class}`jax.export.Exported` 객체의 메서드입니다. `export.serialize(exp)` 대신 `exp.serialize()`를 사용하세요.
  * 설정 플래그 `--jax_serialization_version`은 지원 중단 예정입니다. `--jax_export_calling_convention_version`을 사용하세요.
  * `jax.experimental.export.minimum_supported_serialization_version` 값은 이제 `jax.export.minimum_supported_calling_convention_version`에 있습니다.
  * {class}`jax.export.Exported`의 다음 필드는 이름이 바뀌었습니다.
     * `uses_shape_polymorphism`은 이제 `uses_global_constants`입니다.
     * `mlir_module_serialization_version`은 이제 `calling_convention_version`입니다.
     * `lowering_platforms`는 이제 `platforms`입니다.
