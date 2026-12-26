(jax-201-controlling-xla)=
# JAX에서 XLA 제어하기

<!--* freshness: { reviewed: '2026-07-15' } *-->

JAX 프로그램은 [XLA](https://openxla.org/xla)가 컴파일하며, 대부분은 컴파일러에 신경 쓰지 않아도 됩니다. 그럴 수 없을 때를 위해 JAX는 두 가지 수준의 제어 수단을 제공합니다. **컴파일러 플래그**는 XLA의 컴파일 방식을 (전역으로 또는 함수별로) 조정하고, **XLA 메타데이터**는 디버거나 스케줄링 힌트 같은 컴파일러 수준 도구를 위해 컴파일된 프로그램의 개별 연산에 주석을 답니다.

(jax-201-compiler-flags)=
## XLA 컴파일러 플래그

[XLA](https://openxla.org/xla) 컴파일러의 동작은 *플래그*로 제어합니다. 설정 방법은 두 가지입니다. `jax.jit`의 `compiler_options` 매개변수로 컴파일된 함수별로 설정하거나(보통은 이 방법이 알맞습니다), 환경 변수 `XLA_FLAGS`로 프로세스 전체에 설정합니다.

### 함수별 설정: `jit`의 `compiler_options`

{func}`jax.jit`은 해당 함수의 컴파일에만 적용되는 `compiler_options` 딕셔너리를 받습니다. 프로그램의 나머지 부분에는 영향을 주지 않습니다. 키는 접두사 `--`를 뺀 XLA 플래그 이름이고, 값은 일반적인 Python 불리언, 숫자, 문자열입니다:

```python
def f(x):
  return jnp.sqrt(x ** 2) + 1.

f_opt = jax.jit(f, compiler_options={
    "xla_embed_ir_in_executable": True,
    "xla_gpu_auto_spmd_partitioning_memory_budget_ratio": 0.5,
})

f_opt(1.0)
```

`compiler_options`는 최상위 `jit`, 즉 이 옵션으로 컴파일을 설정하는 바로 그 `jit`에서만 효과가 있다는 점에 유의하세요. `compiler_options`를 지정한 `jit` 함수를 다른 `jit` 안에서 호출하면 그 함수의 `compiler_options`는 무시됩니다(`jax_log_compiles`를 켜면 `WARNING` 수준으로, 그렇지 않으면 `DEBUG` 수준으로 로그에 기록됩니다).

`compiler_options`는 XLA의 디버그 옵션 플래그 외에 XLA의 [컴파일 노력 수준 옵션](https://openxla.org/xla/effort_levels)인 `optimization_level`과 `memory_fitting_level`도 받습니다. 값으로는 {class}`jax.CompilerEffortLevel` 멤버 또는 `"O0"`부터 `"O3"`까지의 문자열 이름을 사용합니다:

```python
g = jax.jit(f, compiler_options={"optimization_level": jax.CompilerEffortLevel.O3})
```

인식할 수 없는 키나 유효하지 않은 값은 컴파일 시점에 오류를 일으키므로 오타가 곧바로 드러납니다:

```python
jax.jit(f, compiler_options={"not_a_real_flag": 1})(1.0)
# ==> JaxRuntimeError: INVALID_ARGUMENT: No such compile option: 'not_a_real_flag'
```

사전 컴파일 API({doc}`aot`)를 사용할 때는 컴파일 단계에서 같은 딕셔너리를 전달할 수 있습니다:

```python
compiled = jax.jit(f).lower(1.0).compile(
    compiler_options={"xla_embed_ir_in_executable": True})
```

### 프로세스 전체 설정: 환경 변수 `XLA_FLAGS`

직접 제어하지 않는 컴파일까지 포함해 프로세스 전체의 XLA를 설정하려면, 플래그를 공백으로 구분해 환경 변수 `XLA_FLAGS`에 지정하세요:

```bash
XLA_FLAGS='--flag1=value1 --flag2=value2' python3 source.py
```

`XLA_FLAGS`는 JAX가 백엔드를 초기화할 때 읽으므로 반드시 그 전에(실제로는 JAX를 임포트하기 전에) 설정해야 합니다. 이후에 바꿔도 효과가 없습니다.

플래그 자체에 관한 정보는 다음에서 찾을 수 있습니다. XLA의 플래그와 기본값은 [xla/debug_options_flags.cc](https://github.com/openxla/xla/blob/main/xla/debug_options_flags.cc)에 정의되어 있고, 전체 목록은 [xla.proto](https://github.com/openxla/xla/blob/main/xla/xla.proto)에 있으며, XLA는 [주요 플래그 가이드](https://openxla.org/xla/flags_guidance)도 제공합니다.

(jax-201-xla-metadata)=
## 연산에 메타데이터 붙이기: `xla_metadata_call`

컴파일된 XLA 프로그램의 각 연산은 *메타데이터*를 가질 수 있습니다. 메타데이터는 문자열 값을 갖는 `frontend_attributes`로, 연산이 계산하는 내용은 바꾸지 않지만 컴파일러 수준 도구(XLA-TPU 디버거, 퓨전 제어, 스케줄링 힌트)가 읽을 수 있습니다. 메타데이터를 붙이는 JAX의 인터페이스는 `jax.experimental.xla_metadata`이며, `xla_metadata_call`로 시작하는 것을 권장합니다.

이 API들은 실험적이며 바뀔 수 있습니다.

### 함수에 태그 달기: `xla_metadata_call`

`xla_metadata_call`은 함수를 감싸, 함수가 수행하는 연산에 키워드 인자로 전달한 메타데이터가 붙게 합니다:

```python
import jax
import jax.numpy as jnp
from jax.experimental.xla_metadata import xla_metadata_call

@xla_metadata_call(tag="my_block")
def block(x):
  y = jnp.sin(x)
  return y * jnp.cos(x)

@jax.jit
def f(x):
  return block(x) + 1.

print(f.lower(1.0).as_text("hlo"))
```

감싼 함수는 별도의 하위 계산으로 스테이징되고, 이 하위 계산을 호출하는 연산에 메타데이터가 붙습니다:

```
xla_metadata_call.1 {
  Arg_0.1 = f32[] parameter(0)
  sin.1 = f32[] sine(Arg_0.1)
  cos.1 = f32[] cosine(Arg_0.1)
  ROOT mul.1 = f32[] multiply(sin.1, cos.1)
}

ENTRY main.2 {
  x.1 = f32[] parameter(0)
  xla_metadata_call.1 = f32[] call(x.1), to_apply=xla_metadata_call.1, frontend_attributes={tag="my_block"}
  constant.1 = f32[] constant(1)
  ROOT add.1 = f32[] add(xla_metadata_call.1, constant.1)
}
```

XLA는 최적화 중에 이 호출을 인라인하면서 인라인된 연산으로 속성을 전파합니다. 따라서 감싼 함수에서 나온 각 연산에 메타데이터가 붙게 됩니다.

메타데이터 값으로는 문자열, 불리언, 정수, 부동소수점 수를 쓸 수 있습니다. 모두 문자열로 붙으며, 불리언은 `"true"`/`"false"`로 표시됩니다.

### 변환 후에도 유지되는 메타데이터

메타데이터는 주변(ambient) 트레이싱 상태가 아니라 함수에 붙으므로 JAX 변환을 거쳐도 유지됩니다. `jax.vmap`에서는 배치 처리된 연산에 메타데이터가 붙고, `jax.grad`에서는 순방향 패스와 역방향 패스를 가리지 않고 함수에서 파생된 모든 계산에 메타데이터가 붙습니다:

```python
@xla_metadata_call(tag="my_block")
def block(x):
  return jnp.sin(x)

print(jax.jit(jax.grad(block)).lower(1.0).as_text("hlo"))
```

```
xla_metadata_call.1 {
  Arg_0.1 = f32[] parameter(0)
  ROOT cos.1 = f32[] cosine(Arg_0.1)
}

xla_metadata_call_0.2 {
  Arg_1.1 = f32[] parameter(1)
  Arg_0.3 = f32[] parameter(0)
  ROOT mul.1 = f32[] multiply(Arg_1.1, Arg_0.3)
}

ENTRY main.3 {
  x.1 = f32[] parameter(0)
  xla_metadata_call.2 = f32[] call(x.1), to_apply=xla_metadata_call.1, frontend_attributes={tag="my_block"}
  constant.1 = f32[] constant(1)
  ROOT xla_metadata_call.3 = f32[] call(xla_metadata_call.2, constant.1), to_apply=xla_metadata_call_0.2, frontend_attributes={tag="my_block"}
}
```

순방향 패스 계산(여기서는 역방향 패스를 위해 저장한 `cosine` 잔차(residual)뿐입니다)과 역방향 패스 계산이 각각 스테이징되고 태그가 달립니다.

역방향 패스에는 태그를 달지 않거나 다른 태그(예: 별도의 스케줄링 그룹)를 달려면, 메타데이터를 딕셔너리로 받고 `ad_metadata` 옵션도 받는 `xla_metadata_call2`를 사용하세요:

```python
from jax.experimental.xla_metadata import xla_metadata_call2

f = xla_metadata_call2(jnp.sin, {"tag": "x"})                             # 순방향 + 역방향에 태그 달기(기본값)
f = xla_metadata_call2(jnp.sin, {"tag": "x"}, ad_metadata='drop')         # 순방향에만 태그 달기
f = xla_metadata_call2(jnp.sin, {"tag": "x"}, ad_metadata={"tag": "y"})   # 역방향에 다른 태그 달기
```

`ad_metadata`는 순방향 패스를 넘어 자동 미분이 파생시키는 계산, 즉 선형화된 (탄젠트) 계산과 전치된 (역방향 패스) 계산에 적용됩니다. 한 가지 주의할 점이 있습니다. 순방향 모드 `jax.jvp`에서는 프라이멀 연산과 탄젠트 연산이 하나로 융합된 계산으로 스테이징되므로, `ad_metadata`와 관계없이 순방향 메타데이터를 유지합니다.

이를 바탕으로 만든 응용 기능 중 하나가 `jax.experimental.xla_metadata`의 `must_fuse_call`입니다. 이 함수는 XLA가 감싼 함수의 모든 연산을 반드시 하나의 퓨전에 넣도록 하며, 융합된 계산에 대한 선택적 로우어링(lowering) 설정 매개변수(`buffering_level`, `kernel_window_bounds`, `output_window_bounds`, `scoped_vmem_limit_kib`, `integer_config`)를 받습니다. 반대로 `jax.experimental.xla_metadata`의 `fuse_limit`은 퓨전 경계(`FUSE_LIMIT="true"`)를 설정하는 컨텍스트 매니저로 동작합니다.

### 연산 하나에 바로 태그 달기: `set_xla_metadata`

두 가지 모드를 가진 `set_xla_metadata`도 있습니다. *값*을 감싸면 그 값을 생성한 연산에만 태그가 달립니다:

```python
from jax.experimental.xla_metadata import set_xla_metadata

def g(x):
  y = jnp.sin(x)
  z = jnp.cos(x)
  return set_xla_metadata(y * z, breakpoint=True)

print(jax.jit(g).lower(1.0).as_text("hlo"))
```

```
ENTRY main.1 {
  x.1 = f32[] parameter(0)
  sin.1 = f32[] sine(x.1)
  cos.1 = f32[] cosine(x.1)
  ROOT mul.1 = f32[] multiply(sin.1, cos.1), frontend_attributes={breakpoint="true"}
}
```

값 없이 `set_xla_metadata(k="v")`처럼 호출하면 컨텍스트 매니저(또는 데코레이터)로 동작하며, 그 안에서 트레이싱되는 모든 연산에 태그를 답니다.

두 모드에는 `xla_metadata_call`에서는 생기지 않는 주의점이 있습니다:

- 컨텍스트 매니저는 주변 트레이싱 상태를 설정하는 방식으로 동작하는데, 이 상태는 `jit`의 캐시 키에 포함됩니다. 따라서 그 안에서 호출되는 모든 `jit` 함수는(내부적으로 `jit`을 사용하는 라이브러리 코드도 포함해) 기존 캐시 항목을 재사용하지 못하고, 서로 다른 메타데이터 컨텍스트마다 다시 트레이싱되고 다시 컴파일됩니다.
- 값에 단 태그는 자동 미분을 거쳐 전파되지 않습니다. 위의 `g`를 미분하면 역방향 패스 연산에는 태그가 달리지 않습니다.

정확히 연산 하나에만 바로 태그를 달아야 하는 경우가 아니라면 `xla_metadata_call`을 사용하세요.

마지막으로 이 API 모두에 해당하는 주의점이 있습니다. XLA는 최적화 패스를 거치는 동안 `frontend_attributes`를 유지하려 하지만, 예외적인 경우에는 사라질 수 있습니다. 메타데이터가 남아 있어야 하는 도구를 사용한다면 최적화된 HLO를 직접 확인하세요.

