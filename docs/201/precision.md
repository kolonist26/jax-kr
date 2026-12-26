(jax-201-precision)=
# 행렬 곱셈의 정밀도

<!--* freshness: { reviewed: '2026-07-09' } *-->

가속기 하드웨어는 정확도와 속도를 맞바꾸는 여러 가지 행렬 곱셈 방법을 제공합니다. 진정한 `float32` 연산, NVIDIA 텐서 코어의 TensorFloat32, TPU에서 한 번 또는 여러 번 수행하는 `bfloat16` 패스, 다양한 `float8` 모드 등이 있습니다.

기본적으로 JAX는 속도를 우선합니다. `float32` 내적은 내부적으로 정밀도를 낮춘 연산(TPU에서는 `bfloat16`, 최신 GPU에서는 TF32)으로 계산될 수 있습니다. 하지만 이는 기본값일 뿐이며, 연산별로 또는 전역으로 직접 제어할 수 있습니다.

이를 제어하는 수단은 `precision` 인자입니다. {func}`jax.lax.dot_general`과 {func}`jax.lax.dot`, 그리고 이들을 바탕으로 만든 `jax.numpy` 함수들(`jnp.dot`, `jnp.matmul`, `@`, `jnp.einsum`, 합성곱)이 이 인자를 받습니다. 값으로는 두 종류를 쓸 수 있습니다. 하나는 계산 방식을 정확히 지정하는 *내적 알고리즘*(dot algorithm)이고, 다른 하나는 더 오래된 인터페이스인 대략적인 {class}`~jax.lax.Precision` 수준입니다.

## 내적 알고리즘

내적을 제어하는 가장 직접적인 방법은 {class}`jax.lax.DotAlgorithmPreset`(또는 그 이름을 나타내는 문자열)을 `precision`으로 전달해 계산에 쓸 알고리즘을 지정하는 것입니다:

```python
import jax.numpy as jnp
from jax import lax

y = jnp.dot(x, x, precision="F32_F32_F32")                        # 진정한 float32
y = jnp.dot(x, x, precision="BF16_BF16_F32")                      # bf16 입력, f32 누적
y = jnp.dot(x, x, precision=lax.DotAlgorithmPreset.TF32_TF32_F32) # TF32 텐서 코어
```

프리셋 이름은 `LHS_RHS_ACCUM` 패턴을 따릅니다. 순서대로 왼쪽과 오른쪽 피연산자를 반올림할 원소 타입과 누적에 사용할 타입을 나타냅니다. 사용할 수 있는 프리셋은 다음과 같습니다:

- `DEFAULT`: 입력과 출력 타입에 따라 알고리즘이 선택됩니다.
- `F32_F32_F32`, `F64_F64_F64`: 일반적인 전체 정밀도 연산입니다.
- `F16_F16_F16`, `F16_F16_F32`: 반정밀도 입력을 사용하고 반정밀도 또는 단정밀도로 누적합니다.
- `BF16_BF16_BF16`, `BF16_BF16_F32`: `bfloat16`에 대해 위와 같습니다.
- `BF16_BF16_F32_X3`, `_X6`, `_X9`: 접미사 `_X`는 알고리즘이 그 수만큼의 `bfloat16` 연산을 사용해 더 높은 정밀도를 *에뮬레이션*한다는 뜻입니다. `_X3`은 `float32`의 정확도에 근접하고 `_X6`과 `_X9`는 이를 넘어서지만, 비용도 그에 비례해 커집니다.
- `F8E4M3FN_F8E4M3FN_F32_X3`, `F8E4M3FN_F8E4M3FN_F32_X4`: `float8_e4m3fn` 연산 3개 또는 4개를 `float32`로 누적해, `bfloat16` 또는 `float32` 입력에 대해 `bfloat16` 정밀도를 에뮬레이션합니다. `BF16_BF16_F32_X3`과 달리 `float8_e4m3fn`은 `bfloat16`과 `float32`보다 지수 비트가 적습니다. 따라서 입력을 `float8_e4m3fn` 범위로 스케일링한 다음, 각 피연산자를 초기 `float8_e4m3fn` 항과 잔차 항으로 분해합니다(`_X3`은 잔차끼리의 곱을 생략합니다).
- `TF32_TF32_F32`, `TF32_TF32_F32_X3`: TensorFloat32와, 연산 3개로 더 높은 정밀도를 에뮬레이션하는 방식입니다.
- `ANY_F8_ANY_F8_F32`, `ANY_F8_ANY_F8_F32_FAST_ACCUM`: 임의의 `float8` 입력 타입을 사용하고 `float32`로 누적합니다. `FAST_ACCUM` 변형은 더 빠르지만 덜 정확한 누적(예: cuBLASLt의 빠른 누적 모드)을 사용합니다.
- `ANY_F8_ANY_F8_ANY`, `ANY_F8_ANY_F8_ANY_FAST_ACCUM`: 위와 같지만 누적 타입을 `preferred_element_type`으로 제어합니다.

이 인터페이스의 몇 가지 특성은 다음과 같습니다:

- **어떤 입력 dtype이든 받습니다.** JAX는 피연산자가 알고리즘의 저장 타입으로 하드웨어에 전달되도록 캐스트를 삽입합니다. 예를 들어 `precision="BF16_BF16_F32"`를 지정하고 `float32` 배열을 전달하면 반올림은 알아서 처리됩니다.
- **출력 타입은 입력과 일치합니다**(일반적인 승격 규칙에 따름). 알고리즘의 내부 누적 타입과는 무관하므로, 알고리즘을 바꿔도 타입 변화가 프로그램 전체로 번지지 않습니다. 대신 누적 변수의 타입을 유지하려면 `preferred_element_type`을 사용하세요:

  ```python
  x16 = jnp.ones((4, 4), jnp.float16)
  jnp.dot(x16, x16, precision="F16_F16_F32")                # f16 결과
  jnp.dot(x16, x16, precision="F16_F16_F32",
          preferred_element_type=jnp.float32)               # f32 누적 변수의 타입을 유지
  ```

- **자동 미분은 같은 알고리즘을 역방향 패스까지 그대로 적용합니다.** 기울기 계산에서 전치된 내적은 프라이멀과 같은 `precision` 인자를 갖습니다. 기울기의 jaxpr에서 이를 확인할 수 있습니다:

  ```python
  def loss(x, w):
    return jnp.sum(jnp.dot(x, w, precision='BF16_BF16_F32'))

  x, w = jnp.ones((4, 8)), jnp.ones((8, 2))
  print(jax.jit(jax.grad(loss, argnums=1)).trace(x, w).jaxpr)
  ```

  ```
  { lambda ; a:f32[4,8] b:f32[8,2]. let
      c:f32[4,2] = dot_general[
        dimension_numbers=(([1], [0]), ([], []))
        precision=BF16_BF16_F32
        preferred_element_type=float32
      ] a b
      _:f32[] = reduce_sum[axes=(0, 1) out_sharding=None] c
      d:f32[4,2] = broadcast_in_dim 1.0:f32[]
      e:f32[2,8] = dot_general[
        dimension_numbers=(([0], [0]), ([], []))
        precision=BF16_BF16_F32
        preferred_element_type=float32
      ] d a
      f:f32[8,2] = transpose[permutation=(1, 0)] e
    in (f,) }
  ```

  두 `dot_general`, 즉 순방향 연산과 기울기를 계산하는 전치된 연산이 모두 `precision=BF16_BF16_F32`를 갖습니다. (역방향 패스에 *다른* 알고리즘이 필요하다면 {func}`jax.custom_vjp`로 표현하세요.)
- **지원 여부는 플랫폼에 따라 다르며 컴파일 시점에 검사합니다.** 백엔드가 제공할 수 없는 알고리즘을 요청하면 컴파일 시점에 오류가 발생합니다. 예를 들어 CPU에서 `precision="F16_F16_F32"`를 사용하면 `The precision 'F16_F16_F32' is not supported by dot_general on CPU`라는 오류와 함께 실패합니다.

알맞은 프리셋이 없다면 {class}`jax.lax.DotAlgorithm`으로 피연산자의 정밀도 타입, 누적 타입, 분해 연산의 개수를 직접 골라 완전히 새로운 알고리즘을 지정할 수 있습니다.

## `Precision`: 기존의 세 가지 수준

`precision` 인자는 더 오래되고 대략적인 {class}`jax.lax.Precision` 수준도 받습니다. 이는 *어떤 알고리즘*이 아니라 *얼마나 정밀한지*를 나타내며, 그 의미는 장치에 따라 다릅니다. `float32` 계산에만 영향을 주고 CPU에서는 아무 효과가 없습니다:

- `Precision.DEFAULT`(별칭 `'default'`, `'fastest'`, `None`): 가장 빠르고 가장 덜 정확합니다. TPU에서는 `bfloat16`으로 계산하고, GPU에서는 가능한 경우 TF32를 사용합니다.
- `Precision.HIGH`(별칭 `'high'`, `'bfloat16_3x'`, `'tensorfloat32'`): 더 느리고 더 정확합니다. TPU에서는 `bfloat16` 패스를 세 번 수행하고, GPU에서는 TF32를 사용합니다.
- `Precision.HIGHEST`(별칭 `'highest'`, `'float32'`): 가장 느리고 가장 정확합니다. TPU에서는 `bfloat16` 패스를 여섯 번 수행하고, GPU에서는 진정한 `float32`를 사용합니다.

```python
jnp.dot(x, x, precision='highest')   # 비용이 얼마가 들든 진짜 float32로 계산합니다
```

이 수준들은 여전히 널리 쓰입니다. 하지만 (재현성, 플랫폼 간 일치, f8/f16 처리량 때문에) 정확한 수치 특성이 중요하다면, 장치에 따라 달라지는 정확도 수준 대신 계산 방식을 확정하는 내적 알고리즘을 지정하세요.

## 기본값을 전역으로 설정하기

`precision`을 따로 지정하지 않은 모든 내적 계열 연산의 기본값을 바꾸려면 `jax_default_matmul_precision` 설정을 사용하세요. 컨텍스트 매니저, 설정 업데이트, 환경 변수로 지정할 수 있으며, 내적 알고리즘 프리셋 이름을 포함해 `precision` 인자와 같은 값을 받습니다:

```python
# 특정 범위에만 적용:
with jax.default_matmul_precision('highest'):
  result = f(x)

# 프로세스 전체에 적용:
jax.config.update('jax_default_matmul_precision', 'BF16_BF16_F32_X3')
```

```bash
JAX_DEFAULT_MATMUL_PRECISION=highest python train.py
```

수치 특성 문제가 의심될 때 흔히 쓰는 디버깅 방법은 `jax.default_matmul_precision('highest')`를 적용해 한 번 실행해 보는 것입니다. 차이가 사라진다면 버그가 아니라 정밀도를 낮춘 행렬 곱셈의 누적이 원인입니다.

## 정밀도는 dtype과 다릅니다

마지막으로 구분해 둘 점이 있습니다. 이 문서의 내용은 모두 주어진 입력에 대해 내적을 *계산*하는 방식을 제어하는 것입니다. 이는 데이터를 *저장*할 dtype을 선택하는 일과는 별개입니다(기본값은 {ref}`default-dtypes`에서, 승격 규칙은 {doc}`/101/type_promotion`에서 다룹니다). 모델 파라미터나 활성값을 `bfloat16`으로 저장하면 모든 곳에서 메모리 사용량과 대역폭이 달라지고, `precision`은 개별 연산 내부의 산술 방식을 바꿉니다. 가속기에서 성능을 다룰 때는 대개 두 가지를 모두 결정해야 합니다.
