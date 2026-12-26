(pallas_async)=
# Pallas 비동기 연산

## 배경과 동기

Pallas에 *여러 커널에 걸쳐* 계산과 통신을 명시적으로 겹칠 수 있는 API를 제공하려고 합니다.

### XLA의 비동기 분해

동기를 설명하기 위해 다음 JAX 의사 코드를 생각해 봅시다:

```py
def f(x):
  y = ppermute(x)
  z = x + 1
  return y, z
```

이 함수에서는 `ppermute`를 `x + 1`과 동시에 수행할 수 있습니다. XLA는 다음과 같은 방식으로 이 최적화를 자동으로 수행합니다:

1. `ppermute`를 퓨처(future)로 연결된 `ppermute_start`와 `ppermute_done` 연산으로 분해합니다.
2. `ppermute_start`와 `ppermute_done` 사이에 `x + 1`을 스케줄링합니다.

그 결과 다음과 같은 프로그램이 됩니다:

```py
def f(x):
  fut = ppermute_start(x)
  z = x + 1  # ppermute와 동시에 일어납니다
  y = ppermute_done(fut)
  return y, z
```

### 커널 안의 비동기 연산

이제 XLA의 `ppermute`를 사용하지 않고 직접 만든 커스텀 Pallas `ppermute`가 있다고 상상해 봅시다.

```py
def ppermute_kernel(x_ref, y_ref, send_sem, recv_sem):
  right_neighbor = ...
  descriptor = pltpu.make_async_remote_copy(x_ref, y_ref, send_sem, recv_sem, device_id=right_neighbor)
  descriptor.start()
  descriptor.wait_send()
  descriptor.wait_recv()

def ppermute(x):
  return pl.pallas_call(ppermute_kernel, out_shape=x, ...)(x)
```

현재는 XLA처럼 `ppermute`를 `start/done` 쌍으로 분해할 수 없으므로, 대신 `x + 1`을 커널에 명시적으로 **융합**합니다.

```py
def add_one(x_ref, z_ref):
  z_ref[...] = x_ref[...] + 1

def ppermute_add_one_kernel(x_ref, y_ref, z_ref, send_sem, recv_sem):
  right_neighbor = ...
  descriptor = pltpu.make_async_remote_copy(x_ref, y_ref, send_sem, recv_sem, device_id=right_neighbor)
  descriptor.start()

  # start와 wait 사이에 내부 커널을 명시적으로 스케줄링합니다
  pltpu.emit_pipeline(add_one)(x_ref, z_ref)

  descriptor.wait_send()
  descriptor.wait_recv()

def ppermute_and_add_one(x):
  return pl.pallas_call(ppermute_add_one_kernel, out_shape=(x, x), ...)(x)

```

목표는 `ppermute`를 시작하는 커널과 완료를 기다리는 커널을 따로 작성할 수 있게 해서, 그 사이에 평범한 `x + 1`(또는 원하는 어떤 계산이든)을 사용할 수 있게 하는 것입니다. 그러면 코드를 읽고 유지보수하기가 더 쉬워지고 버그도 덜 생깁니다.

## (TPU에서) 분해된 Pallas 비동기 연산을 어떻게 구현할까요?

Pallas에서 분해된 비동기 연산을 구현할 때 가장 먼저 풀어야 할 문제는 두 연산 사이에 전달되는 `future`에 무엇이 들어 있느냐는 것입니다. 구체적으로 여기에는 백그라운드에서 진행 중인 연산에 관한 중요한 상태가 들어 있어야 합니다.

Pallas 코드를 보면 원격 복사를 시작할 때와 기다릴 때 모두 “디스크립터(descriptor)”가 필요하다는 것을 알 수 있습니다. 이 디스크립터를 Pallas 커널 밖으로 꺼내 다른 커널에 전달할 수 있을까요? 어느 정도는 가능합니다. TPU 하드웨어는 비동기 연산의 진행 상황을 한 쌍의 세마포어(semaphore)로 추적합니다. `send_sem`을 사용하면 장치가 이웃 장치로 데이터를 다 보낼 때까지 기다릴 수 있고, `recv_sem`은 이웃 장치가 이 장치로 보내는 데이터 전송을 추적합니다. 시작 커널과 완료 커널을 작성한다고 상상해 보면, 시작 커널에서 완료 커널로 전달해야 하는 것은 세마포어와 그 세마포어를 얼마나 기다려야 하는지에 대한 정보뿐입니다.

커널에서 세마포어를 반환할 수 있도록 Pallas를 확장하면 이를 구현할 수 있습니다.

```py
def ppermute_start_kernel(
    in_ref, send_sem, recv_sem, out_ref, *, axis_name,
):
  axis_size = jax.lax.psum(1, axis_name)
  left_neighbor = jax.lax.rem(
      jax.lax.axis_index(axis_name) - 1 + axis_size, axis_size
  )
  right_neighbor = jax.lax.rem(jax.lax.axis_index(axis_name) + 1, axis_size)
  barrier_sem = pltpu.get_barrier_semaphore()
  pltpu.semaphore_signal(barrier_sem, device_id={axis_name: left_neighbor})
  pltpu.semaphore_wait(barrier_sem, 1)
  pltpu.make_async_remote_copy(
      in_ref, out_ref, send_sem, recv_sem, device_id={axis_name: right_neighbor}
  ).start()

def ppermute_start(x, *, axis_name) -> tuple[Semaphore, Semaphore, Array]:
  send_sem, recv_sem, out = pl.pallas_call(
      functools.partial(ppermute_start_kernel, axis_name=axis_name),
      out_shape=(
          pltpu.SemaphoreType.DMA(()),
          pltpu.SemaphoreType.DMA(()),
          jax.ShapeDtypeStruct(
              x.shape,
              dtype=x.dtype,
          ),
      ),
      in_specs=[
          pl.BlockSpec(memory_space=pl.ANY),
      ],
      out_specs=(
          pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
          pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
          pl.BlockSpec(memory_space=pl.ANY),
      ),
  )(x)
  return send_sem, recv_sem, out
```

여기서는 미묘한 일이 벌어집니다. Pallas는 일부 출력이 세마포어(싱크 플래그(sync flag)라고도 합니다)이기를 원한다고 XLA에 알리고, XLA는 이를 “예약된” 것으로 취급합니다(예를 들어 XLA 프로그램에서 이들이 살아 있는 동안에는 다른 커널이 해당 싱크 플래그를 할당받을 수 없습니다). 이들은 XLA가 관리하는 예약된 세마포어인 배리어 세마포어와 비슷하게 동작합니다.

또 하나 눈여겨볼 점은 시작 커널이 출력 버퍼 `out`을 *아직 복사가 한창 진행 중일 때* 반환한다는 것입니다.

이제 블로킹 연산을 수행하는 `done` 커널을 작성합니다. 세마포어를 기다리는 데 필요한 형태를 계산하기 위해 `out`을 커널에 전달합니다.

```py
def ppermute_done_kernel(ref, send_sem, recv_sem, _):
  pltpu.make_async_copy(ref, ref, send_sem).wait()
  pltpu.make_async_copy(ref, ref, recv_sem).wait()

def ppermute_done(send_sem, recv_sem, out) ->Array:
  out = pl.pallas_call(
      ppermute_done_kernel,
      out_shape=(
          jax.ShapeDtypeStruct(
              out.shape,
              dtype=out.dtype,
          ),
      ),
      in_specs=[
          pl.BlockSpec(memory_space=pl.ANY),
          pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
          pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
      ],
      out_specs=pl.BlockSpec(memory_space=pl.ANY),
      input_output_aliases={0:0}
  )(out, send_sem, recv_sem)
  return out
```

참고: 출력 버퍼를 소비하는 연산이 반드시 `ppermute_done` 이후에 오도록 보장하기 위해 여기서 출력 버퍼에 입출력 앨리어싱을 적용합니다.

이제 분해된 집합 순열(collective permute)을 구현할 수 있습니다.

```py
def f(x):
  fut = ppermute_start(x)
  z = x + 1  # ppermute와 동시에 일어납니다
  y = ppermute_done(fut)
  return y, z
```

***과연 그럴까요?***

## 왜 동작하지 *않을까요*?

여기에는 세 가지 문제가 남아 있으며, 모두 어느 정도는 Pallas 바깥에도 존재하는 문제입니다. 개략적으로는 다음과 같습니다.

1. 스케줄링: `ppermute_start`, `x + 1`, `ppermute_done` 순으로 작성했다고 해서 이 순서로 실행된다는 보장은 없습니다. 스케줄링은 XLA의 책임입니다. JAX 프로그램을 작성하면 데이터 의존성이 만들어지고 XLA는 이를 지키지만, JAX에 작성된 연산의 구체적인 순서까지 지키지는 않습니다.
2. 수명: XLA는 의존성 그래프에서 값이 범위를 벗어나면 그 메모리를 해제해 다른 값에 사용할 수 있다고 가정합니다. x를 y로 비동기 복사하는 연산이 있다면 복사가 끝날 때까지 x가 살아 있도록 보장해야 합니다. 그러지 않으면 쓰레기 메모리에서 복사하게 됩니다.
3. 방어적 복사: XLA는 값의 복사본을 만들 권한을 갖습니다. a) 불필요한 실행 시간 오버헤드를 피하고 b) 정확성을 보장하려면 불필요한 복사가 생기지 않도록 해야 합니다.

이 문제들을 하나씩 살펴보고 해결책을 제안하겠습니다.

### 스케줄링

JAX에서 연산이 특정 순서로 실행되도록 명시적으로 강제하려면 어떻게 해야 할까요? 이는 Pallas만의 문제가 아니며, 다른 방법으로 비동기 연산을 구현했더라도 마찬가지로 부딪히는 문제입니다.

한 가지 방법은 XLA 프로그램에 최적화 배리어(optimization barrier)를 넣는 것입니다. 최적화 배리어는 XLA가 배리어를 넘어 연산을 옮기지 못하게 합니다.

원래 코드는 다음과 같습니다:

```py
def f(x):
  fut = ppermute_start(x)
  z = x + 1
  y = ppermute_done(fut)
  return y, z
```

XLA는 `x + 1`을 다음 세 위치 중 어디에서든 실행할 수 있습니다:

```py
def f(x):
  z = x + 1
  fut = ppermute_start(x)
  y = ppermute_done(fut)
  return y, z

# 또는

def f(x):
  fut = ppermute_start(x)
  z = x + 1
  y = ppermute_done(fut)
  return y, z

# 또는

def f(x):
  fut = ppermute_start(x)
  y = ppermute_done(fut)
  z = x + 1
  return y, z
```

`x + 1`이 `ppermute` 연산들 사이에서 일어나도록 강제하려면 `optimization_barrier`를 사용할 수 있습니다. 이는 의미상 항등 함수(즉 `lambda x: x`)이지만 값 사이에 명시적인 데이터 의존성을 추가합니다. 구체적으로 `x + 1`에 사용되는 `x`를 `ppermute_start`가 반환한 `fut`에 의존하게 만들면, 이 연산은 반드시 `ppermute_start` 이후에 일어나야 합니다.

출력 값 `y`가 `z`에 의존하도록 강제하는 의존성도 추가합니다.

```py
def f(x):
  fut = ppermute_start(x)
  x, fut = optimization_barrier((x, fut))  # 이제 x는 fut에 의존합니다
  z = x + 1
  z, fut = optimization_barrier((z, fut)) # 이제 fut은 z에 의존합니다
  y = ppermute_done(fut)
  return y, z
```

`optimization_barrier`는 스케줄을 명시적으로 작성하는 데 충분히 쓸 만한 망치입니다.

### 수명

원래 코드를 다시 보고, 연산이 올바른 순서로 일어난다고 가정해 봅시다.

```py
def f(x):
  fut = ppermute_start(x)
  z = x + 1
  y = ppermute_done(fut)
  return y, z
```

XLA가 프로그램의 어느 지점에서 `x`의 버퍼를 해제해도 된다고 판단하는지 살펴봅시다. 바로 `x`가 더 이상 사용되지 않는 지점, 구체적으로는 `z = x + 1` 다음입니다.

```py
def f(x):
  fut = ppermute_start(x)
  z = x + 1
  # XLA는 여기서 x를 해제할 수 있습니다!
  y = ppermute_done(fut)
  return y, z
```

`z = x + 1`이 끝난 뒤 XLA가 `x`를 해제하면 매우 심각한 문제가 생깁니다. `z = x + 1` 이후에도 `ppermute`가 여전히 `x`를 이웃 장치로 복사하고 있을 수 있으므로, `x`가 해제되면 `ppermute`는 쓰레기 메모리를 읽게 됩니다!

`x`의 수명을 `ppermute_done`까지 늘리려면 어떻게 해야 할까요? 데이터 의존성을 추가하면 됩니다! 이를 위해 커널을 조금 수정해야 합니다.

먼저 `ppermute_start`가 커널을 통해 앨리어싱한 `x`를 반환하도록 다시 작성합니다.

```py
def ppermute_start_kernel(
    in_ref, send_sem, recv_sem, out_ref, _, *, axis_name,
):
  axis_size = jax.lax.psum(1, axis_name)
  left_neighbor = jax.lax.rem(
      jax.lax.axis_index(axis_name) - 1 + axis_size, axis_size
  )
  right_neighbor = jax.lax.rem(jax.lax.axis_index(axis_name) + 1, axis_size)
  barrier_sem = pltpu.get_barrier_semaphore()
  pltpu.semaphore_signal(barrier_sem, device_id={axis_name: left_neighbor})
  pltpu.semaphore_wait(barrier_sem, 1)
  pltpu.make_async_remote_copy(
      in_ref, out_ref, send_sem, recv_sem, device_id={axis_name: right_neighbor}
  ).start()

def ppermute_start(x, *, axis_name) -> tuple[Semaphore, Semaphore, Array, Array]:
  send_sem, recv_sem, x, out = pl.pallas_call(
      functools.partial(ppermute_start_kernel, axis_name=axis_name),
      out_shape=(
          pltpu.SemaphoreType.DMA(()),
          pltpu.SemaphoreType.DMA(()),
          jax.ShapeDtypeStruct(
              x.shape,
              dtype=x.dtype,
          ),
	   jax.ShapeDtypeStruct(
              x.shape,
              dtype=x.dtype,
          ),
      ),
      in_specs=[
          pl.BlockSpec(memory_space=pl.ANY),
      ],
      out_specs=(
          pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
          pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
          pl.BlockSpec(memory_space=pl.ANY),
          pl.BlockSpec(memory_space=pl.ANY),
      ),
      input_output_aliases={0:2}
  )(x)
  return send_sem, recv_sem, x, out
```

그런 다음 `ppermute_done`이 `x`를 받되 아무것도 하지 않게 합니다.

```py
def ppermute_done_kernel(_, ref, send_sem, recv_sem, _):
  pltpu.make_async_copy(ref, ref, send_sem).wait()
  pltpu.make_async_copy(ref, ref, recv_sem).wait()

def ppermute_done(send_sem, recv_sem, x, out) ->Array:
  out = pl.pallas_call(
      ppermute_done_kernel,
      out_shape=(
          jax.ShapeDtypeStruct(
              out.shape,
              dtype=out.dtype,
          ),
      ),
      in_specs=[
          pl.BlockSpec(memory_space=pl.ANY),
          pl.BlockSpec(memory_space=pl.ANY),
          pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
          pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
      ],
      out_specs=pl.BlockSpec(memory_space=pl.ANY),
      input_output_aliases={1:0}
  )(x, out, send_sem, recv_sem)
  return out

```

이제 다음과 같이 작성하면

```py
def f(x):
  *sems, x ,out = ppermute_start(x)
  z = x + 1
  y = ppermute_done(*sems, x, out)
  return y, z
```

XLA는 더 이상 `x`를 해제할 수 없습니다. `ppermute_done`의 입력이기 때문입니다! 즉 `x`의 수명이 `ppermute`에 묶이며, 이제 이 코드는 올바릅니다.

### 방어적 복사

XLA는 버퍼 할당 패스에서 어떤 버퍼들이 서로 앨리어싱되는지 분석하고, 입력 중 하나를 앨리어싱하는 연산이 그 입력의 마지막 소비자가 아닐 때마다 복사를 삽입합니다.

#### 배경

간단한 예를 들어 보겠습니다. 배열을 받아 1을 더하되, 이를 제자리에서 수행하겠다고 약속하는 연산 `add_one_inplace`가 있다고 합시다.

다음 코드는 문제가 없습니다.

```py
def f():
  x = jnp.arange(...)
  y = add_one_inplace(x)  return y
```

하지만 `x`를 소비하는 곳이 따로 또 있다면 프로그램이 올바르게 실행되지 않을 수 있습니다.

```py
def f():
  x = jnp.arange(...)
  y = add_one_inplace(x)
  return y, x * 2 # x의 또 다른 소비자!
```

`x * 2`는 원래의 `x`에 대해 동작하지만 `add_one_inplace`는 `x`의 값을 덮어쓰기 때문입니다. `x * 2`는 1만큼 증가한 뒤의 값이 아니라 `x`의 원래 값을 읽어야 합니다. XLA는 이를 알아차리고 `copy` 연산을 삽입합니다(의미상으로는 항등 연산이지만 입력 버퍼와 출력 버퍼가 서로 다릅니다).

```py
def f(x):
  x2 = copy(x)
  y = add_one_inplace(x2)
  return y, x * 2
```

XLA의 이 패스는 제자리 업데이트를 수행하는 연산을 `copy` 연산으로 사실상 제자리가 아닌(out-of-place) 연산으로 만들어, 그런 연산이 있어도 정확성을 보장합니다.

#### 뒤따르는 연산이 있을 때의 복사

`ppermute`를 하는 동안 1을 더하는 예제를 다시 살펴봅시다.

```py
def f(x):
  fut = ppermute_start(x)
  z = x + 1
  y = ppermute_done(fut)
  return y, z
```

퓨처를 구성 요소로 풀어 보면 앨리어싱 패턴이 드러납니다:

```py
def f(x):
  *sems, x2, y = ppermute_start(x)
  z = x + 1
  y = ppermute_done((*sems, x2, y))
  return y, z
```

`ppermute_start`가 `x`를 변경하지 않는다는(즉 `x`가 `x2`와 같다는) 사실을 작성자는 알지만 XLA는 모릅니다. 사실 XLA에게는 이것이 `add_one_inplace` 예제처럼 보입니다. 그래서 `ppermute_start`가 `x`를 변경했고 `x2`가 앨리어싱된 새 결과라고 보수적으로 가정합니다. 따라서 `z = x + 1`을 수행하면 원래 버퍼의 소비자가 생기는 셈이고, XLA는 복사를 추가합니다!

```py
def f(x):
  x2 = copy(x)
  *sems, x2, y = ppermute_start(x2)
  z = x + 1
  y = ppermute_done((*sems, x2, y))
  return y, z
```

`x2`가 `x`에서 바뀌지 않았다는 것을 알고 있으므로 이 복사는 불필요합니다. 이 복사를 제거하려면 값을 그대로 전달할 뿐이라는 사실을 XLA에 알리는 메커니즘이 필요합니다. 하지만 그런 메커니즘이 없으므로, `x` 대신 `x2`를 명시적으로 사용하도록 프로그램을 조금 고쳐 쓸 수 있습니다.

```py
def f(x):
  *sems, x2, y = ppermute_start(x)
  z = x2 + 1
  y = ppermute_done((*sems, x2, y))
  return y, z
```

이제 XLA가 보기에 `x`의 별도 소비자가 없으므로 더 이상 복사가 추가되지 않습니다. 하지만 `ppermute_start`에서 나온 퓨처를 풀어야만 한다는 큰 단점이 있습니다. 수명 문제가 복사 문제와 얽히게 되는 것입니다.

#### 루프 앨리어싱

조금 더 복잡한 예제를 생각해 봅시다. `ppermute`와 함께 `while_loop`를 사용해 값을 링을 따라 보내는 함수를 구현해 보겠습니다.

```py
def f(x):
  def body(i, x):
    fut = ppermute_start(x)
    y = ppermute_done(fut)
    return y
  return fori_loop(0, 8, body, x)
```

`fori_loop`의 구현 세부 사항 하나는 입력 버퍼와 출력 버퍼가 자동으로 서로 앨리어싱된다는 것입니다. `ppermute_start`와 `ppermute_done` 연산에서도 추가적인 앨리어싱이 설정됩니다. 프로그램의 각 값에 색을 칠해 고유한 버퍼가 몇 개 필요한지 알아내는 방식으로 직접 “버퍼 할당”을 실행해 봅시다.

먼저 앨리어싱된 `x`와 `out` 버퍼가 들어 있는 `fut` 튜플을 풉니다.

```py
def f(x):
  def body(i, x):
    *sems, x, y = ppermute_start(x)
    y = ppermute_done(*sems, x, y)
    return y
  return fori_loop(0, 8, body, x)
```

이제 각 값에 할당된 고유한 버퍼에 따라 색을 칠해 봅시다. `fori_loop`에서 오는 입출력 앨리어싱, `ppermute_start`에서 오는 `x` 앨리어싱, `ppermute_done`에서 오는 `y` 앨리어싱이 있습니다.

```py
def f(x):
  def body(i, x):
    *sems, x, y = ppermute_start(x)
    y = ppermute_done((*sems, x, y))
    return y
  return fori_loop(0, 8, body, x)
```

앨리어스 분석을 실행하면 모든 버퍼가 같은 색으로 칠해진다는 것을 알 수 있습니다! 직관적으로 이는 문제입니다. `ppermute`를 반복해서 수행할 때는 보내고 있는 버퍼에 그대로 쓸 수 없기 때문입니다. 일반적으로 데이터를 받을 추가 버퍼(즉 “이중” 버퍼)가 필요하고, 보통은 다음 반복에서 송신/수신 버퍼를 서로 바꿉니다. 실제로 XLA는 버퍼가 재사용되는 것을 발견하고 방어적으로 복사를 삽입합니다.

```py
def f(x):
  def body(i, x):
    x = copy(x)
    *sems, x, y = ppermute_start(x)
    y = ppermute_done((*sems, x, y))
    return y
  return fori_loop(0, 8, body, x)
```

이 복사 덕분에 `x`와 `y`는 더 이상 서로 앨리어싱되지 않으며 프로그램은 올바르게 동작합니다. 하지만 이 복사가 꼭 필요할까요? 반복마다 비용이 큰 복사를 피하도록 이중 버퍼를 도입하려면 어떻게 해야 할까요? 답은 루프 펼치기(unrolling)입니다!

코드를 직접 펼쳐 봅시다.

```py
def f(x):
  def body(i, x):
    *sems, x, x2 = ppermute_start(x)
    x2 = ppermute_done((*sems, x, x2))

    *sems, x2, y = ppermute_start(x2)
    y = ppermute_done((*sems, x2, y))
    return y
  return fori_loop(0, 4, body, x)
```

이제 같은 앨리어스 분석을 실행하면 모든 버퍼가 더 이상 서로 앨리어싱되지 않으며, 정확성을 위해 방어적 복사를 삽입할 필요도 없다는 것을 알 수 있습니다.

따라서 이런 복사를 제거하는 간단한 해결책은 `unroll >= 2`로 `fori_loop`를 사용하는 것입니다.

```py
def f(x):
  def body(i, x):
    fut = ppermute_start(x)
    y = ppermute_done(fut)
    return y
  return fori_loop(0, 8, body, x, unroll=2)
```

이것으로 추가 복사 없이 이 루프를 구현할 수 있습니다!

#### 루프 경계를 넘어 퓨처 전달하기

이제 더 복잡한 예제를 살펴봅시다. 앞에서와 같은 프로그램을 구현하되 루프를 엇갈리게 배치해, 루프 앞의 프롤로그에서 `ppermute`를 시작하고 루프의 시작 부분에서 `ppermute`를 기다리겠습니다.

```py
def f(x):
  fut = ppermute_start(x)
  def body(i, fut):
    x = ppermute_done(fut)
    fut = ppermute_start(x)
    return fut
  fut = fori_loop(0, 7, body, fut)
  return ppermute_done(fut)
```

이 예제에서는 한 반복에서 다음 반복으로 값 `x`를 전달하는 대신 퓨처 값을 전달합니다.

무슨 일이 일어나는지 보기 위해 퓨처를 다시 풀어 봅시다.

```py
def f(x):
  fut = ppermute_start(x)
  def body(i, fut):
    *sems, x, out = fut
    x = ppermute_done((*sems, x, out))
    (*sems, x, out) = ppermute_start(x)
    return (*sems, x, out)
  (*sems, x, out) = fori_loop(0, 7, body, x)
  return ppermute_done((*sems, x, out))
```

즉 세마포어, 입력 버퍼, 대상 출력 버퍼를 루프 캐리(carry)로 명시적으로 이어서 전달하고 있습니다. 지금 앨리어스 분석을 실행하면 어떻게 될까요? 이전 섹션과 똑같이 `x`와 `out`이 서로 앨리어싱되는 문제에 부딪힙니다. XLA는 복사를 추가합니다.

```py
def f(x):
  fut = ppermute_start(x)
  def body(i, fut):
    *sems, x, out = fut
    out = copy(out)
    x = ppermute_done((*sems, x, out))
    (*sems, x, out) = ppermute_start(x)
    return (*sems, x, out)
  (*sems, x, out) = fori_loop(0, 7, body, x)
  return ppermute_done((*sems, x, out))
```

이 경우에는 `out`에 복사가 삽입되었습니다. 하지만 `out`에는 지금도 데이터가 복사되고 있으므로 이는 정말 나쁜 상황입니다! `x`에 복사를 삽입하더라도 `x`의 수명이 `ppermute_done`까지 이어지지 않게 되므로 역시 문제가 생깁니다. 이는 아주아주 나쁩니다! 복사가 생길 뿐 아니라 결과까지 틀리게 됩니다!

앞에서 보았듯이 해결책은 루프를 펼쳐서 모든 버퍼가 앨리어싱되지 않게 하고, 그렇게 해서 복사를 피하는 것입니다. 따라서 다음과 같이 하면

```py
def f(x):
  fut = ppermute_start(x)
  def body(i, fut):
    x = ppermute_done(fut)
    fut = ppermute_start(x)
    return fut
  fut = fori_loop(0, 7, body, x, unroll=2)
  return ppermute_done(fut)
```

이제 프로그램이 올바르게 동작해야 합니다.

### 모두 합치기

지금까지 몇 가지 경험칙을 얻었습니다:

1. `ppermute`의 입력 값에 의존하는 연산이 있으면 퓨처를 풀어서 원래 값 대신 앨리어싱된 값을 사용합니다.
2. 루프 본문에서 `ppermute`를 수행할 때는 `unroll >= 2`를 사용합니다.

모든 것을 합쳐, 루프에서 `ppermute`를 수행하고 결과를 누적하는 함수 하나로 만들어 봅시다.

```py
def f(x):
  out = jnp.zeros_like(x)
  fut = (*sems, x, out) = ppermute_start(x)
  out = out + x
  def body(i, carry):
    out, fut = carry
    x = ppermute_done(fut)
    fut = (*sems, x, out) = ppermute_start(x)
    out = out + x
    return out, fut
  out, fut = fori_loop(0, 7, body, (out, fut), unroll=2)
  return out, ppermute_done(fut)
```

이 예제에서는 루프 경계가 스케줄링 배리어 역할을 해서 `start`와 `done`을 나누므로 `optimization_barrier`가 필요 없습니다.

이것으로 끝입니다! 이것이 Pallas에서 비동기 연산을 수행하는 공식 API가 될 것입니다. 모두 감사합니다! 임무 완료!

***과연 끝일까요?***

## 상태의 복수

몇 가지 교묘한 요령으로 복사와 정확성 문제를 우회한 것처럼 보이지만, 상황은 여전히 어정쩡합니다. 이 API는 강력하지만 제 발등을 찍기 쉬운 함정과 주의 사항이 아주 많습니다. XLA에 대한 깊은 지식이 있어야만 예측하거나 이해할 수 있는, 앞으로 처리해야 할 예외적인 경우도 훨씬 더 많을 것입니다. 이런 API를 공개해야 할까요? 아니면 다른 대안이 있을까요?

어쩌면 답은 내내 눈앞에 있었는지도 모릅니다.

이 과정을 처음부터 한 번 더 따라가 보되, *이번에는* 상태를 가진 버전을 작성해 봅시다. 즉 커스텀 비동기 연산들이 이제 값 대신 `Ref`를 다룹니다.

```py
def ppermute_start_stateful(x_ref, y_ref) -> tuple[Semaphore, Semaphore]:
  ...

def ppermute_done_stateful(send_sem, recv_sem, x_ref, y_ref) -> None:
  ...
```

Pallas에서 이들을 구현할 수 있다고 가정하고 새 프로그램이 어떤 모습일지 살펴봅시다. 기본적인 집합 순열부터 시작하겠습니다:

```py
def f(x):
  x_ref = make_ref(x)
  y_ref = make_ref(zeros_like(x))
  fut = ppermute_start_stateful(x_ref, y_ref)
  ppermute_done_stateful(*fut, x_ref, y_ref)
  return y_ref[...]
```

원래의 값 기반 버전보다 조금 더 장황하지만 몇 가지 중요한 차이가 있습니다. 첫 번째는 값을 만들어 주는 값 기반 버전과 달리, `ppermute`의 결과를 받을 “빈” `Ref`를 직접 만든다는 것입니다. 한 가지 멋진 점은 여기서 `x_ref`의 수명이 명확하다는 것입니다. 바로 `ppermute_done_stateful`까지 살아 있습니다. 앞에서처럼 `x` 값을 연산에 “몰래 끼워 넣을” 필요가 없습니다.

`start/done` 사이에 연산을 추가해 보면 또 다른 차이가 더 분명해집니다.

```py
def f(x):
  x_ref = make_ref(x)
  y_ref = make_ref(zeros_like(x))
  fut = ppermute_start_stateful(x_ref, y_ref)
  x_ref[...] += 1
  ppermute_done_stateful(*fut, x_ref, y_ref)
  return y_ref[...]
```

앞에서는 XLA가 `ppermute`를 기준으로 덧셈의 순서를 바꿀 수 있어 스케줄링이 모호했습니다. 상태를 가진 의미론에서는 순서 제약이 실제로 추가됩니다! `x_ref[...] += 1`은 `x_ref`를 변경하므로 `ppermute_done_stateful`을 기준으로 위치를 옮길 수 없습니다. JAX는 HLO로 로우어링하는 과정에서 이런 스케줄링 제약을 넣을 수 있습니다.

마지막 핵심 차이는 루프 예제를 시도해 보면 분명해집니다.

```py
def f(x):
  x_ref = make_ref(x)
  y_ref = make_ref(zeros_like(x))
  def body(i, _):
    fut = ppermute_start_stateful(x_ref, y_ref)
    ppermute_done_stateful(*fut, x_ref, y_ref)
    # 이제 y_ref -> x_ref로 바꿉니다
    fut = ppermute_start_stateful(y_ref, x_ref)
    ppermute_done_stateful(*fut, y_ref, x_ref)
  fori_loop(0, 8 // 2, body, None)
  return x_ref[...]
```

`ppermute`를 받을 별도의 버퍼가 준비되어 있어야 한다는 요구 사항 때문에, 코드를 루프를 펼치는 형태로 작성할 수밖에 없었습니다! 복사가 필요한 XLA 버전은 애초에 작성할 방법이 없습니다. 그러려면 한 `Ref`에서 자기 자신으로 보내는 `ppermute`가 있어야 하는데, 이는 말이 되지 않기 때문입니다.

수동으로 펼치지 않고 이를 처리하려면, 맨 앞에 `2` 차원을 추가한 스크래치 버퍼를 만들어 반복마다 번갈아 가며 송신/수신 대상으로 사용합니다. 이는 Pallas 커널 내부에서 수동으로 작업을 겹치는 커널을 작성할 때 사용하는 것과 같은 패턴입니다.

여기서 깨달을 수 있는 것은 상태를 가지면 앞서 값 의미론에서 불쑥불쑥 나타났던 많은 문제를 처음부터 다룰 수밖에 없다는 점입니다. 문제를 정의 단계에서 없애 버리는 것입니다!

1. 스케줄링: `Ref`를 입력으로 받는 상태를 가진 연산은 프로그램의 순서를 강제합니다. 이때 순서가 정해지는 것은 같은 `Ref`에 대한 연산들 사이입니다. 순서 제약을 더 강제하려면 `opt_barrier_stateful`도 필요할 수 있습니다.
2. 수명: `Ref`의 수명은 `run_state`로 범위를 지정하거나, 상태를 가진 연산의 입력으로 만들어 정할 수 있습니다.
3. 방어적 복사: `Ref`를 사용하면 버퍼 할당을 “수동으로” 처리할 수밖에 없으며, 로우어링은 앨리어싱이 잘 맞아떨어져 복사가 전혀 생기지 않도록 보장할 수 있습니다.

또 하나의 중요한 근본적 한계는, 결국 살아 있는 버퍼와 세마포어가 배열 값 타입으로 표현되는 HLO 프로그램을 만들어 내게 된다는 점입니다. XLA는 이런 중간 값의 버퍼 수명이나 위치하는 메모리 공간에 대해 아무것도 보장하지 않습니다. *따라서 Pallas 커널이 배열 값에 한창 데이터를 복사하고 있는 중에도 XLA가 그 배열 값을 복사할 가능성이 있습니다.* HLO에서 쉽게 확인할 수 있지만, 이는 HLO에서 비동기 연산을 표현하는 데 커스텀 호출을 사용할 때의 날카로운 모서리입니다.

## 결론

지금까지 Pallas와 JAX의 비동기 연산과 관련된 몇 가지 까다로운 문제를 살펴보았습니다. `Ref`는 값 의미론에서 생기는 문제 일부를 피해 가면서 이런 연산을 표현할 수 있는 유망한 방법으로 보입니다. 하지만 상태를 가진 JAX를 전면에 내세우게 된다는 단점이 있으며, 이는 아직 Pallas 밖에서는 해 본 적이 없는 일입니다. 사용자에게 상태를 가진 연산을 교육해야 할지, 아니면 더 위험한 API를 제공해야 할지 생각해 볼 가치가 있습니다. 또한 원하는 모든 것을 `Ref`로 표현할 수 있는지도 아직 모릅니다. 설계 공간을 구체화하기 위해 상태가 아닌 다른 대안도 브레인스토밍해 보아야 합니다. 예를 들어 XLA가 수명을 지키는 일급(first-class) 퓨처 API를 제공하고, 퓨처가 들어 있는 루프를 이중 버퍼링하는 일 같은 것을 자동으로 할 수 있다면 어떨까요? 이는 현실적인 대안일 수 있지만, 사용자가 명시적으로 제어하는 대신 컴파일러에 더 많은 제어권을 넘겨야 한다는 대가가 따릅니다.
