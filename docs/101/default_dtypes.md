(default-dtypes)=
# 기본 dtype과 X64 플래그
JAX는 다양한 수치 계산 분야의 사용자를 지원하며, 이들의 선호는 때때로 충돌합니다. 기본 dtype에 관해서는 두 진영이 있습니다:

- 전통적인 과학 계산 사용자(예: {mod}`numpy`나 {mod}`scipy` 같은 도구의 사용자)는 정확도를 가장 중시하는 경향이 있어, 계산의 기본값이 **사용할 수 있는 가장 넓은 표현**이기를 선호합니다. 부동소수점 값은 `float64`, 정수는 `int64`가 기본인 식입니다.
- AI 연구자(예: 신경망을 구현하고 학습시키는 사람)는 정확도보다 속도를 중시하는 경향이 있습니다. 계산 속도를 높이려고 최하위 비트를 일부러 버리는 [bfloat16](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format) 같은 특수한 데이터 타입을 개발했을 정도입니다. 이런 사용자에게는 계산에 `float64` 값이 하나만 있어도 잘해야 프로그램이 느려지고, 최악의 경우 하드웨어와 호환되지 않게 됩니다. 이들은 계산의 기본값이 `float32`나 `int32`이기를 선호합니다.

이 둘 중 하나를 선택하기 위해 JAX가 제공하는 주된 메커니즘은 64비트 값을 만들 수 있는지를 제어하는 `jax_enable_x64` 플래그입니다. 기본값은 `False`로 AI 연구자와 실무자에게 맞춰져 있지만, 속도보다 정확도를 중시하는 사용자는 `True`로 설정할 수 있습니다.

## 기본 설정: 모든 곳에서 32비트
기본적으로 `jax_enable_x64`는 `False`이므로 {mod}`jax.numpy`의 배열 생성 함수는 32비트 값을 반환합니다.

예를 들면 다음과 같습니다:
```python
>>> import jax.numpy as jnp

>>> jnp.arange(5)
Array([0, 1, 2, 3, 4], dtype=int32)

>>> jnp.zeros(5)
Array([0., 0., 0., 0., 0.], dtype=float32)

>>> jnp.ones(5, dtype=int)
Array([1, 1, 1, 1, 1], dtype=int32)

```

64비트 값은 AI 워크플로에 매우 해로울 수 있으므로, 플래그가 `False`이면 기본값이 달라지는 데 그치지 않고 64비트 배열을 아예 만들 수 없습니다. 64비트 배열을 요청하면 경고와 함께 32비트 배열이 만들어집니다:
```
>>> jnp.arange(5, dtype='float64')  # doctest: +SKIP
UserWarning: Explicitly requested dtype float64 requested in arange is not available, and will be 
truncated to dtype float32. To enable more dtypes, set the jax_enable_x64 configuration option or the 
JAX_ENABLE_X64 shell environment variable. See https://github.com/jax-ml/jax#current-gotchas for more.
Array([0., 1., 2., 3., 4.], dtype=float32)
```

## X64 플래그: 64비트 값 활성화하기
함수가 기본적으로 64비트 값을 만드는 다른 모드에서 작업하려면 `jax_enable_x64` 플래그를 `True`로 설정하세요:
```python
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)

print(repr(jnp.arange(5)))
print(repr(jnp.zeros(5)))
print(repr(jnp.ones(5, dtype=int)))
```
```
Array([0, 1, 2, 3, 4], dtype=int64)
Array([0., 0., 0., 0., 0.], dtype=float64)
Array([1, 1, 1, 1, 1], dtype=int64)
```

셸 환경 변수 `JAX_ENABLE_X64`로 플래그를 설정할 수도 있습니다:
```bash
$ JAX_ENABLE_X64=1 python main.py
```

X64 플래그는 메인 파일의 맨 위에서 설정해 프로그램 전체에 하나의 값을 적용하는 **전역 설정**으로 쓸 때 가장 잘 동작합니다. 프로그램의 한 부분에서만 64비트 값이 필요하다면 {func}`jax.enable_x64`를 컨텍스트 매니저로 사용할 수도 있습니다:
```python
with jax.enable_x64(True):
  x = jnp.arange(5)  # int64
```
이 방법은 아껴서 사용하세요. 컨텍스트 안에서 만든 배열은 컨텍스트를 벗어난 뒤에도 64비트 dtype을 유지하지만, 컨텍스트 밖에서 이 배열에 연산을 적용하면 결과가 다시 32비트로 잘립니다.

## TPU에서의 `float64`

`jax_enable_x64`를 활성화하면 `float64` dtype을 사용할 수 있습니다. TPU에서 float64는 진정한 IEEE 64비트 부동소수점 형식이 아니라 float32 값 한 쌍으로 에뮬레이션됩니다. 자세한 내용은 {ref}`tpu-float64`를 참고하세요.
