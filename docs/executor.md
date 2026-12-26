---
orphan: true
---
# Executor 사용자 가이드

`executor`는 **GPU 런타임 명령 스케줄**을 Python에서 직접 프로그래밍하기 위한 JAX 실행 모드입니다.

JAX로 GPU를 프로그래밍할 때는 서로 조합할 수 있는 세 가지 수준의 제어 방식을 사용할 수 있습니다:

1. **선언적 모드(`@jax.jit`)**: 순수하게 선언적인 배열 수학입니다. 배열 연산(`jnp.dot`, `jnp.sin`)을 작성하면 컴파일러가 실행 방법(커널 퓨전, 메모리 할당, 스트림 스케줄링, 집합 연산 겹치기)을 결정합니다.
2. **커널 모드(`Pallas` / `Mosaic GPU` / `Triton`)**: GPU 스트리밍 멀티프로세서에서 실행되는 장치 코드(워프, 레지스터, 공유 메모리, 텐서 코어, TMA)를 직접 작성합니다.
3. **스케줄 모드(`executor` / `@executor.jit`)**: 선언적 배열 수학과 개별 GPU 커널 사이에는 **런타임 스케줄**이 있습니다. 런타임 스케줄은 GPU로 디스패치되는 커널 실행, cuBLAS/cuDNN 호출, 비동기 메모리 복사, 다중 스트림 동기화 이벤트, 장치 제어 흐름, NCCL 집합 연산의 순서열입니다.

XLA:GPU에서는 이 런타임 스케줄을 **썽크(thunk)** 시퀀스로 표현합니다. 각 썽크는 런타임이 실행하는 원자적인 GPU 명령입니다. 예를 들면 *"이 커널을 스트림 0에서 실행하라"*, *"스트림 1에서 NCCL AllGather를 시작하라"*, *"스트림 0에서 스트림 1을 기다려라"*, *"cuBLAS GEMM을 호출하라"* 같은 명령입니다.

`executor` 모드에서는 가변 버퍼 참조(`Ref`), 이름이 있는 GPU 스트림, 명시적인 집합 연산 프리미티브를 사용해 이 GPU 명령 스케줄을 점진적이고 조합 가능한 방식으로 직접 제어할 수 있습니다. `executor` 함수는 XLA의 GPU 실행 그래프로 사전 컴파일되며, 선언적 모드(`@jax.jit`)와도, 커스텀 Pallas Mosaic GPU / PTX 커널과도 매끄럽게 조합됩니다.

| 모드 | 진입점 | 추상화 | 제어하는 대상 |
| :--- | :--- | :--- | :--- |
| **선언적** | `@jax.jit` / `@shard_map` | 선언적 배열 수학 | 배열 연산(`jnp.dot`, `lax.psum`). 실행 방법(퓨전, 메모리 할당, 스트림 순서)은 컴파일러가 결정합니다 |
| **스케줄(`executor`)** | `@executor.jit` | GPU 런타임 명령 시퀀스 | 버퍼 수명(`Ref`), 커널 및 라이브러리 호출 순서(`call_jax`), CUDA 스트림(`async_start`/`async_done`), 장치 제어 흐름, NCCL 집합 연산 |
| **커널** | `Pallas` / `Mosaic GPU` | 커널 내부의 SM 실행 | 단일 GPU 커널 안의 스레드/워프 스케줄링, 공유 메모리, 레지스터, TMA 전송, 텐서 코어 명령어 |

---

## Hello World: 가변 버퍼(`Ref`)와 기본 명령

불변 `jax.Array`를 받아 새 배열을 반환하는 선언적 모드(`@jax.jit`)와 달리, `executor` 모드(`@executor.jit`)는 `Ref`로 표현되는 **가변 장치 버퍼**에 대해 명령형으로 동작합니다. `@executor.jit` 함수는 버퍼 인자를 제자리에서 변경하고 `None`을 반환합니다.

버퍼를 0으로 채우고, 슬라이스를 32비트 패턴으로 채우고, 버퍼 사이에 데이터를 복사하는 간단한 `executor` 프로그램을 작성해 봅시다:

```python
import jax
import jax.numpy as jnp
from jax import executor
import numpy as np

@executor.jit
def init_and_copy(src_ref, dst_ref):
  # 대상 버퍼 전체를 0으로 채웁니다(cudaMemsetAsync)
  executor.memzero(dst_ref)
  # src_ref의 처음 4개 원소를 dst_ref로 복사합니다(cudaMemcpyAsync)
  executor.copy(src_ref.at[:4], dst_ref.at[:4])
  # 마지막 4개 원소를 float32 1.0으로 채웁니다
  executor.memset(dst_ref.at[4:], np.float32(1.0))
```

### 선언적 모드(`@jax.jit`)에서 `executor` 모드로 들어가기

선언적 모드(`@jax.jit`)에서 `@executor.jit` 함수를 호출할 때는 다음과 같이 동작합니다:

- **`@executor.jit` 함수 안에서는** 모든 매개변수가 `Ref`로 들어오고(`scratch_shapes`로 인해 맨 뒤에 추가되는 `Ref` 매개변수도 포함), 함수는 `None`을 반환합니다.
- **변경되는 인자**(출력 또는 제자리 업데이트)는 호출하는 쪽에서 반드시 `Ref`로 전달해야 합니다. `jax.new_ref(...)`로 만든 `Ref`(예: `jax.new_ref(jnp.empty(...))` 또는 `jax.new_ref(x)`)나 `Ref`의 `.at[...]` 뷰를 사용합니다. `@executor.jit` 호출이 반환된 뒤에는 `out_ref[...]`를 사용해 결과를 `jax.Array`로 다시 읽습니다. 제자리에서 변경되는 인자에 일반 `jax.Array`를 전달하면 트레이싱 시점에 `TypeError`가 발생합니다.
- **읽기 전용 인자**는 `Ref`로 전달해도 되고 일반 `jax.Array`를 그대로 전달해도 됩니다(이 경우 `executor`가 `@executor.jit` 함수 본문에서 사용할 수 있도록 자동으로 `Ref`로 감쌉니다).

```python
@jax.jit
def run(x):
  # 출력 버퍼를 Ref로 할당합니다:
  out_ref = jax.new_ref(jnp.empty_like(x))
  # `x`는 읽기 전용이므로 jax.Array로 전달할 수 있습니다.
  # `out_ref`는 제자리에서 변경되므로 반드시 Ref로 전달해야 합니다.
  init_and_copy(x, out_ref)
  # `out_ref`를 역참조해 다시 jax.Array로 만듭니다:
  return out_ref[...]

x = jnp.arange(8, dtype=jnp.float32)
print(run(x))
# [0. 1. 2. 3. 1. 1. 1. 1.]
```

### 임시 작업 버퍼(`scratch_shapes`)

많은 GPU 프로그램에는 임시 스크래치 버퍼가 필요합니다(예: 이중 버퍼링 통신에 사용하는 스테이징 버퍼). `@executor.jit`의 `scratch_shapes`로 임시 버퍼를 요청할 수 있습니다. 스크래치 버퍼는 함수의 맨 뒤에 추가되는 `Ref` 인자로 전달됩니다:

```python
@executor.jit(scratch_shapes=[jax.ShapeDtypeStruct((4,), jnp.float32)])
def swap_halves(buf_ref, scratch_ref):
  executor.copy(buf_ref.at[:4], scratch_ref)
  executor.copy(buf_ref.at[4:], buf_ref.at[:4])
  executor.copy(scratch_ref, buf_ref.at[4:])
```

---

## `executor` 모드와 선언적 모드 섞어 쓰기: `executor.call_jax`

`executor` 모드와 선언적 모드는 어떤 조합으로든 함께 쓸 수 있습니다:

- **선언적 모드에서 `executor` 모드로 들어가기**: `@jax.jit` 안에서 `@executor.jit` 함수를 호출합니다. 제자리에서 변경되는 인자에는 `jax.new_ref(...)` 버퍼를 전달하고 출력은 `ref[...]`로 다시 읽습니다(읽기 전용 입력은 `Ref`로도 `jax.Array`로도 전달할 수 있습니다).
- **`executor` 모드에서 선언적 모드로 들어가기**: `@executor.jit` 함수 안에서 `executor.call_jax(fn, *args)`를 사용해 선언적 JAX 함수를 호출합니다.
- **`@executor.jit` 함수 중첩하기**: `@executor.jit` 함수를 다른 `@executor.jit` 함수 안에서 직접 호출합니다.

### `executor` 모드에서 선언적 모드로 들어가기(`executor.call_jax`)

`executor.call_jax(fn, *args)`는 선언적 JAX 함수 `fn`을 GPU 연산으로 컴파일해, 자신을 감싸는 `executor` 스케줄에 직접 끼워 넣습니다. 가변 `Ref`와 `jax.Array` 값을 모두 받습니다:

- `Ref`(또는 `.at[...]` 뷰)로 전달한 인자는 `fn` 안에서 가변 `Ref`로 들어옵니다. `ref[...]`로 읽고 `ref[...] = value`로 제자리에 쓸 수 있습니다.
- `jax.Array`(예: `ref[:]`)로 전달한 인자는 `fn` 안에서 일반 `jax.Array` 값으로 들어옵니다.
- `fn`이 하나 이상의 `jax.Array` 값을 반환하면, `executor.call_jax`가 출력 버퍼를 할당하고 그에 해당하는 `Ref`를 바깥의 `executor` 함수에 반환합니다.

**`Ref` 인자를 제자리에서 변경하기:**

```python
def scale_and_add(x_ref, y_ref, out_ref):
  out_ref[...] = jnp.sin(x_ref[...]) * 2.0 + y_ref[...]

@executor.jit
def pipeline(x_ref, y_ref, out_ref):
  executor.memzero(out_ref)
  executor.call_jax(scale_and_add, x_ref, y_ref, out_ref)
```

**`jax.Array` 값을 전달하고 새 `Ref` 반환받기:**

```python
@executor.jit
def matmul_and_bias(a_ref, b_ref, out_ref):
  # a_ref[:]와 b_ref[:]는 람다에 일반 jax.Array로 전달되고,
  # 반환된 jax.Array는 새로 할당된 Ref `c_ref`로 감싸집니다.
  c_ref = executor.call_jax(lambda a, b: a @ b, a_ref[:], b_ref[:])

  # 값 입력(c_ref[:])과 제자리 Ref 출력(out_ref)을 섞어 씁니다:
  def add_bias(c_val, out_r):
    out_r[...] = c_val + 5.0

  executor.call_jax(add_bias, c_ref[:], out_ref)
```

### 중첩된 `@executor.jit` 함수

`@executor.jit` 함수를 다른 `@executor.jit` 함수 안에서 직접 호출할 수 있습니다. 안쪽 함수의 명령 시퀀스는 바깥 함수에 끼워 넣어지고, 안쪽 함수가 선언한 `scratch_shapes`는 자동으로 바깥쪽 할당 계획으로 끌어올려집니다:

```python
def double_from_scratch(tmp_ref, x_ref):
  x_ref[...] = tmp_ref[...] * 2.0

@executor.jit(scratch_shapes=[jax.ShapeDtypeStruct((4,), jnp.float32)])
def helper_step(x_ref, tmp_ref):
  executor.copy(x_ref, tmp_ref)
  executor.call_jax(double_from_scratch, tmp_ref, x_ref)

@executor.jit
def outer_fn(x_ref):
  helper_step(x_ref.at[:4])
  helper_step(x_ref.at[4:])
```

---

## 제로 카피 버퍼 뷰와 슬라이싱

`executor`에서 `Ref`에 `.at[slice]`를 호출하면 **제로 카피 버퍼 뷰**(`TransformedRef`)가 만들어집니다. 이 뷰는 원래 할당 안에서의 바이트 오프셋과 부분 형태를 나타냅니다. 뷰를 만들거나 전달할 때 메모리는 복사되지 않습니다:

```python
def matmul_chunk(a_ref, b_ref, out_ref):
  out_ref[...] = a_ref[...] @ b_ref[...]

@executor.jit
def tiled_gemm(a_ref, b_ref, out_ref):
  # 위쪽 절반을 계산합니다: out[:4, :] = a[:4, :] @ b
  executor.call_jax(matmul_chunk, a_ref.at[:4, :], b_ref, out_ref.at[:4, :])
  # 아래쪽 절반을 계산합니다: out[4:, :] = a[4:, :] @ b
  executor.call_jax(matmul_chunk, a_ref.at[4:, :], b_ref, out_ref.at[4:, :])
```

XLA:GPU의 버퍼 할당은 스트라이드가 없는 평평한 바이트 범위(`offset_bytes`, `size_bytes`)이므로, `.at[...]`은 행 우선 메모리에서 **연속된 바이트 범위**를 이루는 슬라이스만 지원합니다:

- **지원됨**: 단위 스트라이드로 맨 앞 차원을 슬라이싱하거나 정수로 인덱싱하는 경우(`ref.at[start:stop]`, `ref.at[start:stop, :]`, `ref.at[i]`). 앞쪽 차원을 정수 인덱싱으로 고정한 다음 그 뒤 차원으로 이어 가는 것도 지원합니다(`ref.at[i].at[start:stop]`).
- **지원되지 않음**: 뒤쪽 차원을 슬라이싱하거나(`ref.at[:, 2:4]`) 단위가 아닌 스트라이드를 사용하면(`ref.at[::2]`) 트레이싱 시점에 `ValueError`가 발생합니다.

슬라이스 사이의 연속 메모리 복사에는 `@executor.jit` 안에서 `Ref`에 대한 Python 슬라이스 대입을 직접 사용할 수도 있습니다:

```python
@executor.jit
def copy_slices(src_ref, dst_ref):
  dst_ref[:4] = src_ref[4:8]  # 제로 카피 슬라이스 + executor.copy로 로우어링됩니다
```

---

## 런타임 제어 흐름

### 조건부 실행(`executor.cond`와 `executor.switch`)

`executor.cond`와 `executor.switch`는 장치 쪽에서 조건문을 실행합니다(CUDA Graph 안의 조건 노드로 캡처됩니다). GPU는 스칼라 조건값을 장치 메모리에서 직접 평가하고, Python 호스트로 제어를 돌려주지 않은 채 분기합니다. 두 분기 함수는 모두 필요한 버퍼 `Ref`를 캡처하는 인자 없는 클로저입니다:

```python
def negate_in_place(x_ref):
  x_ref[...] = -x_ref[...]

@executor.jit
def maybe_negate(pred_ref, data_ref):
  executor.cond(
      pred_ref,
      lambda: executor.call_jax(negate_in_place, data_ref),
      lambda: None,  # 아무 일도 하지 않는 거짓 분기
  )

@jax.jit
def run_cond(pred, x):
  data_ref = jax.new_ref(x)
  maybe_negate(pred, data_ref)
  return data_ref[...]
```

`int32` 스칼라 버퍼를 인덱스로 사용하는 다중 분기에는 `executor.switch(index_ref, [branch0, branch1, ...])`를 사용하세요.

### 장치 반복문(`executor.while_loop`)

`executor.while_loop(cond_buf, cond_fn, body_fn)`는 호스트와 동기화하지 않고 장치가 주도하는 반복문을 실행합니다(CUDA Graph 안의 반복 노드로 캡처됩니다):

- `cond_buf`는 GPU 메모리에 있는 스칼라 `bool` 버퍼 `Ref`입니다(보통 `scratch_shapes`로 할당합니다).
- `cond_fn()`은 `cond_buf`를 업데이트하는 인자 없는 클로저입니다.
- `body_fn()`은 `cond_buf`가 참인 동안 반복문 본문을 한 번씩 실행하는 인자 없는 클로저입니다.

```python
def check_positive(i_ref, cond_out_ref):
  cond_out_ref[...] = i_ref[...] > 0

def decrement_and_double(i_ref, v_ref):
  i_ref[...] = i_ref[...] - 1
  v_ref[...] = v_ref[...] * 2.0

@executor.jit(scratch_shapes=jax.ShapeDtypeStruct((), jnp.bool_))
def power_of_two_loop(iters_ref, val_ref, cond_buf):
  executor.while_loop(
      cond_buf,
      lambda: executor.call_jax(check_positive, iters_ref, cond_buf),
      lambda: executor.call_jax(decrement_and_double, iters_ref, val_ref),
  )

@jax.jit
def run_loop(iters, val):
  iters_ref = jax.new_ref(iters)
  val_ref = jax.new_ref(val)
  power_of_two_loop(iters_ref, val_ref)
  return val_ref[...]
```

### 중첩된 제어 흐름: `while_loop`와 `cond` 섞어 쓰기

`executor.cond`와 `executor.while_loop`는 얼마든지 중첩할 수 있습니다. 예를 들어 `executor.while_loop` 본문 안에 `executor.cond`를 넣어 콜라츠(Collatz) 정지 시간을 계산할 수 있습니다. 콜라츠 정지 시간이란 `n`이 짝수이면 `n // 2`를, 홀수이면 `3 * n + 1`을 적용할 때 `n`이 `1`에 도달하기까지 걸리는 단계 수입니다:

```python
def check_gt_one(n_ref, cond_ref):
  cond_ref[...] = n_ref[...] > jnp.int32(1)

def check_is_even(n_ref, even_ref):
  even_ref[...] = (n_ref[...] % jnp.int32(2)) == jnp.int32(0)

def collatz_even(n_ref):
  n_ref[...] = n_ref[...] // jnp.int32(2)

def collatz_odd(n_ref):
  n_ref[...] = jnp.int32(3) * n_ref[...] + jnp.int32(1)

def increment_steps(steps_ref):
  steps_ref[...] = steps_ref[...] + jnp.int32(1)

@executor.jit(
    scratch_shapes=(
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.bool_),
        jax.ShapeDtypeStruct((), jnp.bool_),
    )
)
def collatz_length(n_in_buf, steps_out_buf, n_buf, loop_cond_buf, is_even_buf):
  executor.copy(n_in_buf, n_buf)
  executor.memzero(steps_out_buf)

  def loop_body():
    executor.call_jax(check_is_even, n_buf, is_even_buf)
    executor.cond(
        is_even_buf,
        lambda: executor.call_jax(collatz_even, n_buf),
        lambda: executor.call_jax(collatz_odd, n_buf),
    )
    executor.call_jax(increment_steps, steps_out_buf)

  executor.while_loop(
      loop_cond_buf,
      lambda: executor.call_jax(check_gt_one, n_buf, loop_cond_buf),
      loop_body,
  )

@jax.jit
def run_collatz(n):
  steps_ref = jax.new_ref(jnp.int32(0))
  collatz_length(n, steps_ref)
  return steps_ref[...]

print(run_collatz(jnp.int32(27)))
# 111
```

---

## 다중 스트림 동시 실행(`async_start`와 `async_done`)

서로 독립적인 연산은 동시에 실행되는 여러 CUDA 스트림에 겹쳐 실행할 수 있습니다. 가장 흔한 방식은 스트림 간 CUDA 이벤트(`cudaEventRecord` / `cudaStreamWaitEvent`)를 사용해 **통신**(전용 통신 스트림의 NCCL 집합 연산)과 **계산**(계산 스트림의 GEMM)을 겹치는 것입니다.

`executor`에서는 정수 `stream_id`와 `stream_kind`(`"computation"` 또는 `"communication"`)로 스트림을 선택합니다:

- `token = executor.async_start(fn, *, stream_id=0, stream_kind="computation")`은 현재 스트림에 이벤트를 기록하고, 대상 스트림에서 그 이벤트를 기다린 다음, 대상 스트림에서 `fn()`을 실행합니다. 그리고 해당 스트림에서 `fn()`이 완료되었음을 나타내는 동기화 토큰을 반환합니다.
- `executor.async_done(token)`은 `token`의 스트림에 CUDA 이벤트를 기록하고, 현재 스트림이 이후 작업을 실행하기 전에 그 이벤트를 기다리게 합니다(`cudaStreamWaitEvent`).

```python
def compute_exp(x_ref, out_ref):
  out_ref[...] = jnp.exp(x_ref[...])

def compute_cos(y_ref, out_ref):
  out_ref[...] = jnp.cos(y_ref[...])

@executor.jit
def concurrent_branches(a_ref, b_ref, out_a_ref, out_b_ref):
  # 작업을 계산 스트림 0과 계산 스트림 1로 나눕니다
  tok_a = executor.async_start(
      lambda: executor.call_jax(compute_exp, a_ref, out_a_ref),
      stream_id=0,
  )
  tok_b = executor.async_start(
      lambda: executor.call_jax(compute_cos, b_ref, out_b_ref),
      stream_id=1,
  )

  # 두 스트림을 다시 메인 스트림으로 합칩니다
  executor.async_done(tok_a)
  executor.async_done(tok_b)
```

---

## 커스텀 GPU 커널과 FFI(`ptx_kernel`, Pallas GPU, `custom_call`)

`executor` 모드에서는 `executor.call_jax`로 선언적 JAX 계산을 끼워 넣는 것 외에도 커스텀 저수준 GPU 커널과 XLA FFI 커스텀 호출 핸들러를 호출할 수 있습니다. 원시 PTX 어셈블리(`executor.ptx_kernel`), **Pallas Mosaic GPU** 커널(`executor.call_jax`를 통한 `plgpu.kernel`), 등록된 XLA FFI 핸들러(`executor.custom_call`)를 사용할 수 있습니다.

### 원시 PTX 커널 실행하기(`executor.ptx_kernel`)

`executor.ptx_kernel`은 활성 CUDA 스트림에서 PTX 커널을 직접 실행합니다. 버퍼 `Ref` 인자, 어떤 버퍼가 제자리에서 변경되는지 나타내는 불리언 리스트 `written`, 커널 심볼 이름, PTX 소스 문자열, 실행 그리드/블록 차원을 제공해야 하며, 선택적으로 동적 공유 메모리 크기(`shmem_bytes`)도 지정할 수 있습니다:

```python
ADD_ONE_PTX = """
.version 7.0
.target sm_80
.address_size 64

.visible .entry add_one_kernel(
    .param .u64 in_ptr,
    .param .u64 out_ptr
) {
    .reg .pred %p0;
    .reg .f32 %f<2>;
    .reg .b32 %r<2>;
    .reg .b64 %rd<4>;

    ld.param.u64 %rd1, [in_ptr];
    ld.param.u64 %rd2, [out_ptr];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd0, %r1, 4;
    add.u64 %rd1, %rd1, %rd0;
    add.u64 %rd2, %rd2, %rd0;

    ld.global.f32 %f0, [%rd1];
    add.f32 %f1, %f0, 0f3F800000;  // + 1.0f
    st.global.f32 [%rd2], %f1;
    ret;
}
"""

@executor.jit
def run_ptx_add_one(in_ref, out_ref):
  executor.ptx_kernel(
      in_ref,
      out_ref,
      written=[False, True],
      kernel_name="add_one_kernel",
      ptx=ADD_ONE_PTX,
      grid_dim=(1, 1, 1),
      block_dim=(4, 1, 1),
  )
```

### Pallas Mosaic GPU 커널 실행하기(`executor.call_jax`를 통한 `plgpu.kernel`)

Pallas Mosaic GPU 커널(`jax.pallas.mosaic_gpu.kernel`)은 가변 `Ref` 인자를 직접 받고 JAX의 상태 해소(state discharge)와 통합되어 있으므로, `@plgpu.kernel`로 데코레이트한 함수를 `executor.call_jax`에 직접 전달할 수 있습니다(TMA(Tensor Memory Accelerator) 비동기 복사, 공유 메모리 배리어, WGMMA 명령어를 지원합니다):

```python
from jax.pallas import mosaic_gpu as plgpu

shape = (128, 128)
dtype = jnp.float32

@plgpu.kernel(
    scratch_types=[
        plgpu.SMEM(shape, dtype),
        plgpu.Barrier(),
    ],
)
def tma_copy_kernel(src_ref, dst_ref, smem_ref, barrier_ref):
  # 전역 메모리(src_ref)에서 공유 메모리(smem_ref)로 비동기 TMA 복사
  plgpu.copy_gmem_to_smem(src_ref, smem_ref, barrier_ref)
  plgpu.barrier_wait(barrier_ref)
  # 공유 메모리(smem_ref)에서 다시 전역 메모리(dst_ref)로 비동기 TMA 복사
  plgpu.copy_smem_to_gmem(smem_ref, dst_ref)
  plgpu.wait_smem_to_gmem(0)

def scale_and_shift(a_ref, out_ref):
  out_ref[...] = a_ref[...] * 3.0 + 1.0

@executor.jit(scratch_shapes=jax.ShapeDtypeStruct(shape, dtype))
def pallas_and_jax_pipeline(in_ref, out_ref, intermediate_ref):
  # 1단계: 커스텀 Pallas Mosaic GPU TMA 커널을 실행해 intermediate_ref에 씁니다
  executor.call_jax(tma_copy_kernel, in_ref, intermediate_ref)
  # 2단계: 선언적 모드에서 intermediate_ref를 후처리합니다
  executor.call_jax(scale_and_shift, intermediate_ref, out_ref)
```

### XLA FFI 핸들러 호출하기(`executor.custom_call`)

`executor.custom_call`은 등록된 XLA FFI 커스텀 호출 핸들러를 입력(`operands`) `Ref`와 출력(`results`) `Ref`에 대해 호출하고, 타입이 있는 속성을 `backend_config`로 전달합니다.

예를 들어 JAX에 등록된 cuSOLVER 촐레스키 분해 핸들러(`"cusolver_potrf_ffi"`)를 대칭 행렬 버퍼에 직접 호출할 수 있습니다:

```python
# JAX의 cuSOLVER FFI 핸들러가 등록되도록 합니다:
_ = jnp.linalg.cholesky

@executor.jit(scratch_shapes=jax.ShapeDtypeStruct((), jnp.int32))
def cholesky_in_place(a_ref, info_ref):
  # 완전히 제자리에서 분해하도록 `a_ref`를 피연산자와 결과 양쪽에 전달합니다.
  # `a_ref`는 대칭이고 cuSOLVER는 열 우선 레이아웃을 사용하므로,
  # lower=False는 열 우선 기준의 상삼각 부분을 씁니다. 이는 행 우선 기준으로
  # A = L @ L.T를 만족하는 하삼각 인수 L입니다.
  executor.custom_call(
      "cusolver_potrf_ffi",
      operands=[a_ref],
      results=[a_ref, info_ref],
      backend_config={"lower": False},
  )

@jax.jit
def run_cholesky(a):
  a_ref = jax.new_ref(a)
  cholesky_in_place(a_ref)
  return jnp.tril(a_ref[...])

m = jnp.array([[4.0, 12.0, -16.0],
               [12.0, 37.0, -43.0],
               [-16.0, -43.0, 98.0]], dtype=jnp.float32)
print(run_cholesky(m))
# [[ 2.  0.  0.]
#  [ 6.  1.  0.]
#  [-8.  5.  3.]]
```

---

## 다중 GPU 프로그래밍: 수동 모드(`shard_map`)와 집합 연산

### GPU별 코드라는 사고 모델

`@executor.jit` 함수를 작성할 때는 MPI + CUDA/NCCL에서 랭크 하나의 함수를 작성할 때처럼 **항상 GPU별 코드를 작성합니다**. `executor` 안의 버퍼 형태는 GPU별 로컬 샤드의 형태이고, 내보내는 모든 명령은 메시의 각 GPU에서 실행됩니다.

`executor`는 GPU별 버퍼에 대해 동작하므로, 다중 GPU `executor` 함수는 반드시 `@jax.shard_map`(JAX의 장치별 SPMD(single-program multiple-data) 실행 모드) 안에서 호출해야 합니다. 자동 샤딩 컨텍스트(`shard_map` 없이 `with jax.set_mesh(mesh):`만 사용) 안에서 `executor`를 호출하면 `ValueError`가 발생합니다.

### 명시적인 `executor` 집합 연산 프리미티브

`executor`는 NCCL 집합 연산과 점대점(point-to-point) 연산에 대한 직접 바인딩을 제공합니다:

| 프리미티브 | 시그니처 | 설명 |
| :--- | :--- | :--- |
| **`all_reduce`** | `executor.all_reduce(src_ref, dst_ref, axis_name, *, reduction="sum", axis_index_groups=None)` | `src_ref`를 `axis_name`에 걸쳐 리듀스해(`"sum"`, `"prod"`, `"min"`, `"max"`) `dst_ref`에 씁니다(`ncclAllReduce`) |
| **`all_gather`** | `executor.all_gather(src_ref, dst_ref, axis_name, *, axis_index_groups=None)` | `axis_name`에 걸쳐 `src_ref`의 샤드를 `dst_ref`로 모읍니다(`ncclAllGather`) |
| **`reduce_scatter`** | `executor.reduce_scatter(src_ref, dst_ref, axis_name, *, reduction="sum", axis_index_groups=None)` | `src_ref`를 `axis_name`에 걸쳐 리듀스하고 그 슬라이스를 `dst_ref`로 흩뿌립니다(`ncclReduceScatter`) |
| **`all_to_all`** | `executor.all_to_all(src_ref, dst_ref, axis_name, *, axis_index_groups=None, has_split_dimension=True)` | `src_ref`를 나누고 `axis_name`에 걸쳐 조각을 교환해 `dst_ref`에 씁니다 |
| **`collective_permute`** | `executor.collective_permute(src_ref, dst_ref, axis_name, source_target_pairs=[(0, 1), (1, 0)], *, axis_index_groups=None)` | `axis_name`을 따라 `(source_rank, target_rank)` 쌍 사이에서 점대점 송수신을 수행합니다(`ncclSend` / `ncclRecv`) |
| **`collective_group`** | `executor.collective_group(fn)` | 인자 없는 클로저 `fn` 안의 집합 연산을 `ncclGroupStart()` / `ncclGroupEnd()`로 묶어 NCCL이 단일 실행으로 융합하게 합니다 |

```python
from jax.sharding import Mesh, PartitionSpec as P
from jax import shard_map

mesh = Mesh(jax.devices()[:2], ("x",))

@executor.jit
def sum_across_gpus(x_ref, out_ref):
  executor.all_reduce(x_ref, out_ref, "x", reduction="sum")

@jax.jit
@shard_map(mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False)
def run_all_reduce(x_local):
  out_ref = jax.new_ref(jnp.zeros_like(x_local))
  sum_across_gpus(x_local, out_ref)
  return out_ref[...]
```

### 집합 연산 묶기(`executor.collective_group`)

CUDA/NCCL에서는 서로 독립적인 여러 `ncclSend`/`ncclRecv`나 집합 연산 호출을 `ncclGroupStart()`와 `ncclGroupEnd()` 안에서 수행하면 하나의 NCCL 커널 실행으로 합쳐집니다. 그러면 NCCL이 여러 NVLink 링크를 동시에 사용할 수 있습니다.

`executor`에서는 여러 집합 연산 호출을 `executor.collective_group(fn)`으로 감싸면 하나의 `ncclGroupStart()` / `ncclGroupEnd()` 범위로 묶입니다:

```python
@executor.jit
def grouped_exchange_and_reduce(a_ref, b_ref, out_a_ref, out_b_ref):
  executor.collective_group(
      lambda: (
          executor.all_reduce(a_ref, out_a_ref, "x", reduction="sum"),
          executor.collective_permute(
              b_ref, out_b_ref, "x", source_target_pairs=((0, 1), (1, 0))
          ),
      )
  )
```

### `executor.call_jax` 안에서 선언적 집합 연산 사용하기

`executor` 모드는 `@shard_map` 안에서 실행되므로, `executor.call_jax`에 전달한 함수는 장치별 SPMD 컨텍스트를 자동으로 물려받습니다. 헬퍼 함수에 `@shard_map` 데코레이터를 중복해서 붙이지 않아도 `jax.lax.psum`이나 `jax.lax.all_gather` 같은 선언적 집합 연산을 자유롭게 사용할 수 있습니다(`@jax.jit`으로 데코레이트한 헬퍼 안에서도 가능합니다):

```python
@jax.jit
def jax_collective_helper(a_ref, out_ref):
  out_ref[...] = jax.lax.psum(a_ref[...], "x") * 2.0

@executor.jit
def splice_jax_collective(x_ref, out_ref):
  executor.call_jax(jax_collective_helper, x_ref, out_ref)
```

---

## 종합 예제: 링 집합 행렬 곱셈

이 예제에서는 링을 이루는 $$N$$개의 GPU에서 **AllGather + 행렬 곱셈**($$C = \text{AllGather}(A) \times B$$)을 구현하면서 점대점 통신과 GEMM 계산을 겹칩니다.

### 문제 설정

메시 축 `"x"`를 따라 $$N$$개의 GPU가 있다고 합시다:

- 전역 형태가 $$(N \cdot M_{\text{block}}, K)$$인 행렬 $$A$$는 행을 기준으로 GPU에 분할됩니다(`P("x", None)`). 각 GPU 랭크 $$d \in \{0, \dots, N-1\}$$는 형태가 $$(M_{\text{block}}, K)$$인 행 블록 $$A_d$$를 가지고 시작합니다.
- 전역 형태가 $$(K, N \cdot N_{\text{block}})$$인 행렬 $$B$$는 열을 기준으로 GPU에 분할됩니다(`P(None, "x")`). 각 GPU 랭크 $$d$$는 형태가 $$(K, N_{\text{block}})$$인 열 슬라이스 $$B_d$$를 보유합니다.
- 각 GPU 랭크 $$d$$는 형태가 $$(N \cdot M_{\text{block}}, N_{\text{block}})$$인 출력 열 슬라이스 $$C_d = A \times B_d$$를 계산합니다. 여기서 $$C_d$$의 행 블록 $$r$$은 $$A_r \times B_d$$입니다.

$$A$$에 `ncclAllGather`를 실행한 다음 cuBLAS GEMM을 한 번 실행하면 네트워크 전송 중에 GPU 계산 유닛이 놀게 됩니다. 그 대신 두 CUDA 스트림에 걸쳐 전송과 계산을 파이프라인으로 구성합니다. **통신 스트림**(`stream_kind="communication"`)은 NCCL 점대점 시프트(`executor.collective_permute`)를, **계산 스트림**(`stream_kind="computation"`)은 cuBLAS GEMM(`executor.call_jax`)을 맡습니다.

### 1단계: 단방향 링 집합 행렬 곱셈

단방향 링에서는 각 단계마다 랭크 $$i$$가 현재 가지고 있는 $$A$$의 $$(M_{\text{block}}, K)$$ 조각을 랭크 $$(i + 1) \bmod N$$으로 보냅니다(`source_target_pairs = [(i, (i + 1) % N) ...]`). $$s$$번 시프트한 뒤 랭크 $$d$$는 조각 $$A_{(d - s) \bmod N}$$을 보유하며, 여기에 $$B_d$$를 곱해 결과를 `c_out_buf`의 행 블록 $$(d - s) \bmod N$$에 씁니다.

임시 버퍼를 $$N - 1$$개 할당하는 대신, 고정된 작업 공간인 **핑퐁 버퍼 2개**(`ring_bufs[0]`과 `ring_bufs[1]`)를 사용해 이중 버퍼링을 합니다:

1. **프롤로그**: 통신 스트림 0에 초기 시프트를 최대 2개(`shift 1`은 `ring_bufs[0]`으로, `shift 2`는 `ring_bufs[1]`로) 큐에 넣고, 동시에 계산 스트림 0에서 로컬 `GEMM 0`($$A_d \times B_d$$)을 실행합니다.
2. **정상 상태 파이프라인**: 각 단계 $$s = 1 \dots N - 1$$에서 다음을 수행합니다:
   - 계산 스트림 0은 `shift s`가 끝나기를 기다린 다음(`executor.async_done(tok_comm[s])`) `ring_bufs[(s - 1) % 2]`를 읽어 `GEMM s`를 실행합니다.
   - `GEMM s`가 `ring_bufs[(s - 1) % 2]`를 다 읽은 뒤 `shift s + 2`에 대해 `executor.async_start`를 호출하면 스트림 간 이벤트 대기(`cudaStreamWaitEvent`)가 기록됩니다. 덕분에 계산 스트림 0이 `ring_bufs[s % 2]`를 사용하는 `GEMM s + 1`로 넘어가는 동안 통신 스트림 0은 `ring_bufs[(s - 1) % 2]`를 안전하게 재사용할 수 있습니다.

```python
import functools
import jax
from jax import shard_map
from jax import executor
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P

def make_ring_collective_matmul(mesh, m_block, k_dim, n_block, dtype):
  num_devices = mesh.size
  # 단방향 링: 랭크 i가 랭크 (i + 1) % N으로 보냅니다
  cw_pairs = tuple((i, (i + 1) % num_devices) for i in range(num_devices))

  # 이중 버퍼링 핑퐁 작업 공간: 형태가 (m_block, k_dim)인 버퍼 최대 2개
  num_bufs = min(2, num_devices - 1)
  scratch_specs = tuple(
      jax.ShapeDtypeStruct((m_block, k_dim), dtype) for _ in range(num_bufs)
  )

  def matmul_scatter(lhs_ref, rhs_ref, dev_id_ref, c_out_ref, *, step):
    c_block = jnp.matmul(lhs_ref[...], rhs_ref[...])
    row_offset = ((dev_id_ref[...] - step) % num_devices) * m_block
    c_out_ref[jax.ds(row_offset, m_block), :] = c_block

  @executor.jit(scratch_shapes=scratch_specs)
  def ring_collective_matmul_prog(
      a_local_buf,
      b_local_buf,
      dev_id_buf,
      c_out_buf,
      *ring_bufs,
  ):
    tok_comm = {}

    def launch_shift(step):
      src = a_local_buf if step == 1 else ring_bufs[(step - 2) % num_bufs]
      dst = ring_bufs[(step - 1) % num_bufs]
      tok_comm[step] = executor.async_start(
          lambda s_buf=src, d_buf=dst: executor.collective_permute(
              s_buf, d_buf, "x", source_target_pairs=cw_pairs
          ),
          stream_id=0,
          stream_kind="communication",
      )

    # 프롤로그: 통신 스트림 0에 초기 시프트를 최대 2개 큐에 넣습니다
    for s in range(1, min(3, num_devices)):
      launch_shift(s)

    # 0단계: 초기 링 전송과 동시에 계산 스트림 0에서 로컬 GEMM 0(A_d @ B_d)을
    # 계산합니다.
    executor.call_jax(
        functools.partial(matmul_scatter, step=0),
        a_local_buf,
        b_local_buf,
        dev_id_buf,
        c_out_buf,
    )

    # 정상 상태: 시프트 s를 기다리고, buf[(s - 1) % 2]에서 GEMM s를 계산하고,
    # 새로 비워진 버퍼로 시프트 s + 2를 큐에 넣습니다.
    for s in range(1, num_devices):
      executor.async_done(tok_comm[s])
      executor.call_jax(
          functools.partial(matmul_scatter, step=s),
          ring_bufs[(s - 1) % num_bufs],
          b_local_buf,
          dev_id_buf,
          c_out_buf,
      )
      if s + 2 < num_devices:
        launch_shift(s + 2)

  @jax.jit
  @shard_map(
      mesh=mesh,
      in_specs=(P("x", None), P(None, "x")),
      out_specs=P(None, "x"),
      check_vma=False,
  )
  def ring_collective_matmul_fn(a_local, b_local):
    dev_id = jnp.int32(jax.lax.axis_index("x"))
    c_out_ref = jax.new_ref(
        jax.lax.empty((m_block * num_devices, n_block), dtype=dtype)
    )
    ring_collective_matmul_prog(a_local, b_local, dev_id, c_out_ref)
    return c_out_ref[...]

  return ring_collective_matmul_fn
```

### 2단계: 집합 연산 묶기와 융합된 GEMM을 사용하는 양방향 링

작업 공간을 **핑퐁 버퍼 2개**로 제한하면서 단방향 스케줄을 두 가지 방식으로 확장할 수 있습니다:

1. **양방향 전송**: 시계 방향 시프트($$i \to (i + 1) \bmod N$$)와 반시계 방향 시프트($$i \to (i - 1) \bmod N$$)를 `executor.collective_group`(`ncclGroupStart()` / `ncclGroupEnd()`) 안에 묶으면 링의 양방향을 동시에 사용하게 되어, 통신 스케줄이 쌍으로 묶인 $$\lfloor (N - 1) / 2 \rfloor$$단계로 줄어듭니다($$N$$이 짝수이면 단일 단계가 하나 추가됩니다).
2. **쌍마다 융합된 GEMM**: 쌍으로 묶인 각 단계 $$s$$에서 랭크 $$d$$는 $$A$$의 조각 두 개, 즉 $$A_{(d - s) \bmod N}$$(시계 방향)과 $$A_{(d + s) \bmod N}$$(반시계 방향)을 받습니다. 형태가 $$(2 \cdot M_{\text{block}}, K)$$인 핑퐁 버퍼 2개(`pair_bufs[0]`과 `pair_bufs[1]`)를 할당하고 위쪽 절반(`.at[:m_block]`)과 아래쪽 절반(`.at[m_block:]`)의 하위 버퍼 뷰를 `collective_permute`에 전달하면, 두 전송 결과가 메모리에서 서로 이웃하게 됩니다. 따라서 cuBLAS가 GEMM 호출 한 번으로 $$(2 \cdot M_{\text{block}}, K)$$ 버퍼에 $$B_d$$를 곱할 수 있습니다.

```python
def make_bidirectional_ring_collective_matmul(
    mesh, m_block, k_dim, n_block, dtype
):
  num_devices = mesh.size
  num_pairs = (num_devices - 1) // 2
  has_mid = (num_devices % 2) == 0

  cw_pairs = tuple((i, (i + 1) % num_devices) for i in range(num_devices))
  ccw_pairs = tuple((i, (i - 1) % num_devices) for i in range(num_devices))

  # 이중 버퍼링 핑퐁 작업 공간: 형태가 (2 * m_block, k_dim)인 버퍼 최대 2개
  if num_pairs > 0:
    num_bufs = min(2, num_pairs)
    scratch_specs = tuple(
        jax.ShapeDtypeStruct((2 * m_block, k_dim), dtype)
        for _ in range(num_bufs)
    )
  else:
    num_bufs = 1
    scratch_specs = (jax.ShapeDtypeStruct((m_block, k_dim), dtype),)

  def single_matmul_scatter(lhs_ref, rhs_ref, dev_id_ref, c_out_ref, *, step):
    c_block = jnp.matmul(lhs_ref[...], rhs_ref[...])
    row_offset = ((dev_id_ref[...] - step) % num_devices) * m_block
    c_out_ref[jax.ds(row_offset, m_block), :] = c_block

  def pair_matmul_scatter(
      pair_lhs_ref, rhs_ref, dev_id_ref, c_out_ref, *, step
  ):
    # 형태가 (2 * m_block, k_dim) @ (k_dim, n_block)인 단일 cuBLAS GEMM
    c_pair = jnp.matmul(pair_lhs_ref[...], rhs_ref[...])
    row_cw = ((dev_id_ref[...] - step) % num_devices) * m_block
    row_ccw = ((dev_id_ref[...] + step) % num_devices) * m_block
    c_out_ref[jax.ds(row_cw, m_block), :] = c_pair[:m_block]
    c_out_ref[jax.ds(row_ccw, m_block), :] = c_pair[m_block:]

  @executor.jit(scratch_shapes=scratch_specs)
  def bidir_ring_collective_matmul_prog(
      a_local_buf,
      b_local_buf,
      dev_id_buf,
      c_out_buf,
      *pair_bufs,
  ):
    tok_comm = {}
    total_comm_steps = num_pairs + (1 if has_mid else 0)

    def launch_comm_step(step):
      if step <= num_pairs:
        src_cw = (
            a_local_buf
            if step == 1
            else pair_bufs[(step - 2) % num_bufs].at[:m_block]
        )
        dst_cw = pair_bufs[(step - 1) % num_bufs].at[:m_block]
        src_ccw = (
            a_local_buf
            if step == 1
            else pair_bufs[(step - 2) % num_bufs].at[m_block:]
        )
        dst_ccw = pair_bufs[(step - 1) % num_bufs].at[m_block:]

        def comm_pair(scw=src_cw, dcw=dst_cw, sccw=src_ccw, dccw=dst_ccw):
          executor.collective_group(
              lambda: (
                  executor.collective_permute(
                      scw, dcw, "x", source_target_pairs=cw_pairs
                  ),
                  executor.collective_permute(
                      sccw, dccw, "x", source_target_pairs=ccw_pairs
                  ),
              )
          )

        tok_comm[step] = executor.async_start(
            comm_pair,
            stream_id=0,
            stream_kind="communication",
        )
      else:
        # 중간 단계(N이 짝수일 때): 핑퐁 버퍼의 위쪽 절반으로 시계 방향 전송을 한 번 수행합니다
        src_mid = (
            pair_bufs[(num_pairs - 1) % num_bufs].at[:m_block]
            if num_pairs > 0
            else a_local_buf
        )
        dst_mid = (
            pair_bufs[(step - 1) % num_bufs].at[:m_block]
            if num_pairs > 0
            else pair_bufs[0]
        )
        tok_comm[step] = executor.async_start(
            lambda s_buf=src_mid, d_buf=dst_mid: executor.collective_permute(
                s_buf, d_buf, "x", source_target_pairs=cw_pairs
            ),
            stream_id=0,
            stream_kind="communication",
        )

    # 프롤로그: 초기 통신 단계를 최대 2개 큐에 넣습니다
    for s in range(1, min(3, total_comm_steps + 1)):
      launch_comm_step(s)

    # 0단계: 계산 스트림 0에서 로컬 GEMM 0을 계산합니다
    executor.call_jax(
        functools.partial(single_matmul_scatter, step=0),
        a_local_buf,
        b_local_buf,
        dev_id_buf,
        c_out_buf,
    )

    # 정상 상태: 단계 s를 기다리고, GEMM s를 실행하고, 단계 s + 2를 큐에 넣습니다
    for s in range(1, total_comm_steps + 1):
      executor.async_done(tok_comm[s])
      if s <= num_pairs:
        executor.call_jax(
            functools.partial(pair_matmul_scatter, step=s),
            pair_bufs[(s - 1) % num_bufs],
            b_local_buf,
            dev_id_buf,
            c_out_buf,
        )
      else:
        mid_buf = (
            pair_bufs[(s - 1) % num_bufs].at[:m_block]
            if num_pairs > 0
            else pair_bufs[0]
        )
        executor.call_jax(
            functools.partial(single_matmul_scatter, step=s),
            mid_buf,
            b_local_buf,
            dev_id_buf,
            c_out_buf,
        )
      if s + 2 <= total_comm_steps:
        launch_comm_step(s + 2)

  @jax.jit
  @shard_map(
      mesh=mesh,
      in_specs=(P("x", None), P(None, "x")),
      out_specs=P(None, "x"),
      check_vma=False,
  )
  def bidir_ring_collective_matmul_fn(a_local, b_local):
    dev_id = jnp.int32(jax.lax.axis_index("x"))
    c_out_ref = jax.new_ref(
        jax.lax.empty((m_block * num_devices, n_block), dtype=dtype)
    )
    bidir_ring_collective_matmul_prog(a_local, b_local, dev_id, c_out_ref)
    return c_out_ref[...]

  return bidir_ring_collective_matmul_fn
```

XLA의 명령 버퍼 패스를 활성화하면(`--xla_gpu_enable_command_buffer=+COLLECTIVES`) 묶인 NCCL 송수신, 스트림 간 CUDA 이벤트 대기, cuBLAS GEMM 호출을 포함한 이 다중 스트림 스케줄 전체가 하나의 **CUDA Graph**로 캡처됩니다.
