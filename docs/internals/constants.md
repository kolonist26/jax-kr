(constants-note)=

# 클로저로 캡처된 상수 처리

"클로저로 캡처된 상수(closed-over constants)"란 JIT 컴파일되는 함수 밖에서 계산된 `jax.Array`이거나 `np.ndarray` 상수인, 스칼라가 아닌 상수 배열을 말합니다.

JIT 컴파일되는 함수를 트레이싱(tracing)하는 동안 만나는 `jax.numpy`와 `lax` 같은 JAX 연산은 스테이징되며, 클로저로 캡처된 상수를 만들지 않습니다.

다음 예제에서 배열 `a_jax_array`와 `np.full`은 클로저로 캡처된 상수이지만 `jnp.full`은 그렇지 않습니다. 아래에서는 클로저로 캡처된 상수를 간단히 상수라고 부르겠습니다.

```python
import numpy as np
from jax import jit
from jax import numpy as jnp

a_jax_array = jnp.ones((16,), dtype=np.float32)

@jit
def f(x):
  return x + a_jax_array + np.full((16,), 42.) + jnp.full((16,), 142.)
```

의도치 않게 상수를 클로저로 캡처하기는 쉽습니다. 설정 환경 변수 `JAX_CAPTURED_CONSTANTS_WARN_BYTES`를 0 이상의 값으로 설정하면, 함수를 로우어링(lowering)하는 동안 크기가 그 값 이상인 캡처된 상수를 로그로 남길 수 있습니다.

아래에서는 상수에 대한 내부 구현 세부 사항을 설명합니다. 단점을 포함한 이전 구현의 자세한 내용은 [아래](#이전-구현과-마이그레이션-힌트)를 참고하세요.

## 트레이싱

JAX가 트레이싱 중에 클로저로 캡처된 비스칼라 상수(예: `np.ndarray` 또는 `jax.Array`)를 만나면, 이를 `Jaxpr.consts`에 캡처하고 `Jaxpr.constvars`에 있는 대응하는 `core.Var`와 짝짓습니다. `core.is_literalable` 함수는 0차원 스칼라 상수만 `core.Literal`로 바꿉니다.

## 로우어링

코드를 HLO로 로우어링할 때 `Jaxpr.consts`에 있는 상수마다 `stablehlo.constant` 연산을 그냥 내보낼 수도 있지만, 여기에는 몇 가지 단점이 있습니다:

 * 상수가 `jax.Array`(예: 위의 `a_jax_array`)이면 로우어링 중에 장치에서 호스트로 가져오고, 나중에 로우어링된 모듈이 실행될 때 장치에 다시 만들어집니다. 이 때문에 호스트 메모리 사용량이 늘어날 수 있으며, 때로는 극적으로 늘어납니다. 게다가 상수가 여러 장치에 샤딩되어 있었다면 그 샤딩이 사라집니다.
 * 큰 상수는 HLO의 크기를 키우며, 같은 상수를 여러 번 사용하면 더욱 그렇습니다. 또한 XLA 컴파일러가 이를 상수 폴딩(constant folding)하려고 시도하므로 경고가 발생하고 컴파일이 느려집니다. 더구나 XLA의 상수 폴딩이 컴파일된 코드와 조금 다른 수치 결과를 내는 경우도 관찰되었습니다. [Large closed-over constants are inlined in the HLO code #29684](https://github.com/jax-ml/jax/issues/29684)도 참고하세요.

그 대신 로우어링 중에 `core.jaxpr_const_args` 함수를 사용해, 끌어올릴 수 있는 비스칼라 상수를 `Jaxpr.consts`에서, 그리고 재귀적으로 방정식 매개변수에 있는 모든 하위 `Jaxpr`(예: `cond` 분기, `while_loop` 본문, `scan`)에서 모두 수집합니다. 이 상수들은 `id`를 기준으로 중복을 제거합니다. `core.jaxpr_const_args` 함수는 호출 대상이 되는 `Jaxpr`마다 메모이제이션됩니다.

클로저로 캡처된 상수는 크기와 두 설정 플래그 `jax_embedded_constants_max_bytes`와 `jax_allowed_constants_max_bytes`의 값에 따라 처리됩니다:
1. `jax_allowed_constants_max_bytes >= 0`이고 상수의 바이트 크기가 이 한도를 넘으면, 로우어링은 즉시 오류를 발생시키고 상수가 처음 사용된 소스 위치를 알려 줍니다.
2. 그렇지 않고 상수의 바이트 크기가 `jax_embedded_constants_max_bytes` 이하이면(또는 `jax_embedded_constants_max_bytes < 0`, 예를 들어 `-1`이면 크기와 관계없이 캡처된 모든 상수를 내장합니다), 상수를 로우어링된 HLO 코드에 내장합니다(상수가 `jax.Array`이면 먼저 호스트로 가져옵니다). 이렇게 하면 작은 상수를 많이 인자로 전달하는 오버헤드를 피할 수 있습니다. 실험에 따르면 최적의 임계값은 1024바이트 정도입니다. 아주 작은 상수는 상수 폴딩이 가능하도록 내장하는 것이 가장 좋고, 더 큰 상수는 끌어올리는 것이 가장 좋습니다.
3. 그렇지 않으면 상수를 실행 파일(executable)의 인자로 끌어올립니다. 로우어링된 HLO 진입 함수는 대응하는 `Jaxpr`(또는 하위 `Jaxpr`)에 나타나는 고유한 상수마다 인자를 하나씩 추가로 받습니다. 이 인자들을 `const_args`라고 부릅니다.

`const_args`는 차원 변수 인자와 토큰 인자 다음, 실제 배열 인자 바로 앞에 옵니다. 로우어링하는 동안에는 상수의 `id(c)`를 대응하는 상수 인자의 HLO SSA 값에 매핑하는 `const_lowering: dict[int, mlir.IrValues]`를 유지합니다. 이 매핑은 `mlir.LoweringRuleContext`에 저장됩니다. `Jaxpr.constvars`(또는 `mlir.ir_consts`를 통해 하위 `Jaxpr.constvars`)를 로우어링할 때 `_ir_constant`는 `const_lowering`에서 `id(c)`를 찾습니다. 즉 상수를 만나면 `stablehlo.constant`를 내보내는 대신 `const_lowering`에 있는 진입 블록 인자를 재사용합니다.

HLO 내부 함수(즉 `main` 함수가 아닌 함수)를 로우어링할 때는 `core.jaxpr_const_args`를 다시 호출해 대응하는 `Jaxpr`의 실제 상수를 얻습니다. 이 상수들은 이미 `const_lowering`이 있는 상수들 중에 있어야 합니다. 내부 함수는 더 작은 자체 `const_args` 집합과, 본문을 로우어링할 때 사용할 자체 `const_lowering` 매핑을 갖습니다. 예를 들어 `mlir.lower_jaxpr_as_fun` 함수가 이런 일이 일부 이루어지는 곳입니다.

`mlir.jaxpr_subcomp` 함수는 새 HLO 함수를 만들지 않고 현재 함수 안에 블록을 만듭니다. 이때는 바깥 함수의 `const_lowering`을 사용합니다.

로우어링된 코드에도 `stablehlo.constant`가 여전히 나타날 수 있다는 점에 유의하세요:
  * 상수가 스칼라인 경우. 이런 상수는 XLA가 상수 폴딩에 사용할 수 있는 편이 좋습니다.
  * 위에서 설명한 것처럼 상수의 크기가 `jax_embedded_constants_max_bytes` 이하로 작은 경우.
  * 상수가 트레이싱된 프로그램에 나타나지 않아 `Jaxpr`에 없는 경우. 로우어링 중에 생기는 상수가 여기에 해당합니다. 예를 들어 일부 PRNG 함수의 로우어링에는 상수가 포함됩니다.
  * 내보내기(export)를 하는 경우. 현재 내보내기 직렬화는 배열의 직렬화를 지원하지 않으므로, 내보낼 때는 상수 인자를 끌어올리지 않습니다. 이 동작은 `mlir.LoweringParameters.hoist_constants_as_args` 매개변수로 제어합니다.

한 가지 더 복잡한 점은 일부 내부 로우어링 함수가 인자의 추상 값(aval)을, 때로는 인자의 샤딩과 레이아웃까지 받아야 한다는 것입니다. 게다가 상수 인자를 포함한 모든 인자의 추상 값, 샤딩, 레이아웃은 로우어링이 끝난 뒤에도 사용됩니다. 따라서 호출 스택의 꽤 높은 곳(예: `pxla.lower_sharding_computations`)에서 이들을 계산해 아래로 전달하는 것이 편리합니다.

예를 들어 `mlir.lower_jaxpr_to_module`, `pjit._pjit_cached_lower_jaxpr_to_fun`, `mlir.lower_jaxpr_to_fun` 함수는 const_args와 일반 인자(`Jaxpr.invars`에 대응하는 인자)의 정보를 모두 포함하는 `in_avals`, `in_shardings`, `in_layouts`를 받습니다. 또한 `num_const_args` 인자도 받습니다.

## 컴파일과 실행

로우어링된 MLIR 모듈에는 상수 인자를 위한 인자가 있으므로, 컴파일된 실행 파일에 상수 인자를 전달해야 합니다. 상수 인자를 앞에 덧붙이는 위치를 올바르게 선택하는 것이 중요합니다. 예를 들어 다음 코드에서 JIT 컴파일된 함수 `f`의 두 번째 호출은 Python 코드를 전혀 실행하지 않고 C++ jit 캐시에 적중해야 합니다.

```python
const = jnp.array([42.])
f = jax.jit(lambda: const)

f()
f()
```

즉, `const`는 C++에서 실행 파일로 전달되어야 하므로(따라서 `pxla.MeshExecutableFastpathData`에 저장됩니다), C++ 캐시 미스 함수(예: `pjit._cpp_pjit.cache_miss` 또는 `pxla.MeshExecutable.create_cpp_call`의 `aot_cache_miss`)는 상수 인자를 인자로 받지 않습니다. 대신 이 캐시 미스 함수들이 상수 인자를 앞에 덧붙여야 합니다.

C++ 빠른 경로(fast path)는 jaxlib 0.7.1부터 상수 인자를 지원합니다. 이전 버전에서는 상수 인자가 있으면 빠른 경로가 비활성화됩니다.

이 방식을 구현하기 위해 `stages.Lowering`, `stages.Lowered`, `stages.CompiledCallParams`, `pxla.MeshExecutable`에 `const_args`를 보관합니다. `stages.Compiled`에서 `in_avals` 같은 필드에는 `const_args`가 포함되지 않습니다.

흥미롭게도 (예를 들어 컴파일 캐시를 위해) 실행 파일을 직렬화할 때는 클로저로 캡처된 상수를 직렬화할 필요가 없습니다. 실행 파일 자체에는 이 상수가 들어 있지 않으며, 상수 인자로 받아야 합니다. 캐시된 실행 파일을 역직렬화하는 쪽에서 상수 인자를 전달해야 합니다.

AOT 모드에서는 로우어링과 실행이 서로 다른 `jax_enable_x64` 설정값을 사용할 수 있습니다. 상수가 64비트 `ndarray`이면 로우어링과 실행에 같은 `jax_enable_x64` 값을 사용해야 합니다.

## 이전 구현과 마이그레이션 힌트

2026년 11월 이전에는 모든 상수가 `stablehlo.constant` 연산으로 HLO 코드에 직접 인라인되었습니다. 단점은 [위](#로우어링)에 나열되어 있습니다. 이 동작은 `jax.config.embedded_constants_max_bytes = -1`로 설정해 되돌릴 수 있습니다.

`jax_embedded_constants_max_bytes`에 양수 값을 사용하면(현재 기본값은 1024입니다) 코드의 동작에 눈에 띄는 영향을 줄 수 있습니다. 로우어링과 실행 경로에 JAX 내부 함수를 사용하는 코드라면, 위의 [로우어링](#로우어링)과 [컴파일과 실행](#컴파일과-실행)에서 설명한 대로 코드를 업데이트해야 합니다.

상수를 클로저로 캡처하는 코드라면, 이제 실행 파일은 더 작아졌지만 인자를 추가로 받는다는 점을 알아차릴 수 있습니다. `jax.Array` 상수를 캡처하는 코드라면, 로우어링 중에 그 상수를 호스트로 가져오기 위한 복사가 줄어든 것을 알 수 있습니다.

장치에 커밋된(committed) `jax.Array` 상수를 클로저로 캡처하는 코드에서는 "Received incompatible devices for jitted computation" 오류가 발생할 수 있습니다. 이제 이 상수들이 인자가 되고, JAX는 모든 인자의 장치 할당이 일관되는지 검사하기 때문입니다. 해결책은 이런 상수를 캡처하지 않거나, 캡처하기 전에 명시적으로 호스트로 가져오거나 호환되는 장치 할당으로 다시 샤딩하는 것입니다.

로우어링 결과를 실행하지 않고 가공하며 상수가 HLO에 인라인되어 있기를 기대하는 코드라면, 로우어링을 호출할 때 `mlir.LoweringParameters.hoist_constants_as_args=True`를 설정해야 합니다.

컴파일러가 클로저로 캡처된 일부 상수를 상수 폴딩해 주는 데 의존하는 코드라면, `jax.config.update("jax_embedded_constants_max_bytes", ...)`로 `jax_embedded_constants_max_bytes` 플래그를 더 큰 값으로 조정하거나, `-1`로 설정해 모든 상수를 내장할 수 있습니다.

코드가 큰 상수를(또는 어떤 상수도) 클로저로 캡처하지 않도록 강제하려면, `jax.config.update("jax_allowed_constants_max_bytes", ...)` 또는 환경 변수 `JAX_ALLOWED_CONSTANTS_MAX_BYTES`로 `jax_allowed_constants_max_bytes`를 정수 바이트 한도로 설정하면 됩니다(예: 모든 비스칼라 상수를 금지하려면 `0`, 또는 특정 바이트 예산). 이 한도를 넘는 상수가 있으면 상수의 크기, 한도, 처음 사용된 소스 위치를 알려 주는 `ValueError`가 발생합니다.

최후의 수단으로 `jax.config.embedded_constants_max_bytes = -1`로 설정해 모든 상수를 내장하는 이전 동작으로 되돌릴 수 있습니다.
