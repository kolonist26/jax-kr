---
jupytext:
  formats: ipynb,md:myst
  main_language: python
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
---

+++ {"id": "WKchP4VBBRgq"}

# Colocated Python

참고: Colocated Python은 현재 실험적 API입니다. 기능과 인터페이스는 표준 JAX 호환성 정책을 따르지 않고 변경될 수 있습니다.

Colocated Python은 일련의 JAX 장치와 연결된 호스트에서 Python 코드를 실행하는 통일된 방법을 제공합니다. JAX 장치가 로컬 장치라면 Python 코드는 로컬 호스트에서 실행됩니다. JAX 장치가 원격 장치라면 Python 코드는 해당 원격 장치의 호스트로 전송되어 실행됩니다. 이 기능은 JAX 위에 멀티 호스트 ML 시스템을 구축할 때 유용합니다. 멀티 컨트롤러 JAX 환경(가속기가 있는 각 호스트에서 JAX 코드를 실행)은 물론, 단일 컨트롤러 JAX 환경(단일 호스트에서 JAX 코드를 실행하면서 가속기가 있는 다른 호스트들을 조율)으로도 이식할 수 있기 때문입니다.

+++ {"id": "B38uuH1ZBZmd"}

## 같은 호스트에 있는(colocated) CPU 장치

Colocated Python을 사용하려면 먼저 대상 가속기 장치와 같은 호스트에 있는 CPU 장치를 얻어야 합니다. `jax.experimental.colocated_python.colocated_cpu_devices`가 이를 위한 표준 방법을 제공합니다.

```{code-cell}
:id: d7FHtd4wCYEf

import jax
import jax.experimental.colocated_python as colocated_python

devices = jax.devices()
cpu_devices = colocated_python.colocated_cpu_devices(devices)
print(cpu_devices)
```

+++ {"id": "Grfb7H4FCVsE"}

이 CPU 장치는 평소처럼 JAX API와 함께 사용할 수 있습니다.

```{code-cell}
:id: 5RmWK-s4DQsl

cpu_mesh = jax.sharding.Mesh(cpu_devices, ["x"])
cpu_sharding = jax.sharding.NamedSharding(cpu_mesh, jax.P())
x = jax.device_put(1, cpu_sharding)
y = jax.jit(lambda x: x + 1)(x)
print(y)
```

+++ {"id": "7U1OScHaCjSC"}

## Colocated Python 함수

CPU 장치에서는 Colocated Python으로 Python 코드를 실행할 수도 있습니다.

```{code-cell}
:id: PJbdHF8mDZNT

def f(x):
  return x + 1


f = colocated_python.colocated_python(f)
y = f(x)
assert y.sharding == x.sharding
print(y)
```

+++ {"id": "tpGdXqG9C5X3"}

Colocated Python은 일반 Python 코드를 실행하므로 I/O도 수행할 수 있습니다:

```{code-cell}
:id: MeWnKNlHDgs3

def f(x):
  with open('/tmp/foo', 'w') as f:
    f.write(str(x))
  return x


f = colocated_python.colocated_python(f)
jax.block_until_ready(f(x))
```

+++ {"id": "HOGQQ5IUC7Pe"}

Python 코드가 완료되었음을 보장하기 위해 `jax.block_until_ready`를 사용한 점에 주목하세요. 원칙적으로 Colocated Python 호출은 JIT 컴파일된 함수 호출과 비슷하게 비동기로 실행될 수 있습니다. 이런 호출은 JAX 배열을 반환하며, 출력이 만들어질 때까지 블로킹하지 않습니다. 따라서 실행이 완료되는 것이 중요하다면 Colocated Python 호출의 출력을 기다려야 합니다.

Colocated Python 호출이 동기적으로 실행되는 경우도 있습니다.

* Colocated Python 함수를 "특수화"(아래 참고) 없이 호출하면 맨 첫 번째 호출은 동기적으로 실행됩니다. 비동기로 실행하려면 출력의 형태와 샤딩을 알아야 하는데, Colocated Python이 이 정보를 알아내려면 Python 코드를 한 번 실행해야 하기 때문입니다.

* 일부 JAX 백엔드는 아직 비동기 실행을 완전히 지원하지 않으며, 이 경우 동기 실행으로 대체됩니다.

래핑된 Python 코드는 입력과 출력에서 정확히 같은 장치 집합을 사용해야 합니다. 이는 SPMD 실행을 나타내는 JIT 컴파일된 함수에 적용되는 것과 비슷한 요구 사항입니다.

+++ {"id": "uX8q-42tC8ia"}

## 특수화

Colocated Python의 특수화(specialization)는 Colocated Python 함수의 입력, 출력, 실행에 대한 추가 정보를 제공하는 메커니즘입니다. 정보를 미리 추론할 수 없거나, Colocated Python 실행이 정확히 지정한 대로 이루어지도록 보장하고 싶을 때 사용합니다.

먼저, Colocated Python으로 래핑된 함수에는 `specialize` 메서드가 있습니다. 이 메서드는 제공된 정보로 특수화된 또 다른 Colocated Python 래핑 함수를 만드는 데 사용합니다.

`out_specs_fn`은 호출 입력에 대한 `jax.ShapeDtypeStruct`의 pytree를 받아, 출력에 기대하는 `jax.ShapeDtypeStruct`의 pytree를 반환하는 함수입니다. 이 함수를 호출하는 것은 JIT 컴파일된 함수의 트레이싱(tracing)과 비슷하지만, 이 함수는 원래 Python 코드와는 별개입니다. 이 함수는 호출자 쪽에서 실행되며 장치에서는 실행되지 않습니다.

```{code-cell}
:id: SWEuz68nDtXE

def f(x):
  return x + 1


f = colocated_python.colocated_python(f)
f = f.specialize(out_specs_fn=lambda x: x)
y = f(x)
assert y.sharding == x.sharding
```

+++ {"id": "HkQZwqUBC-QV"}

`in_specs`는 Colocated Python 함수 호출의 입력에 기대하는 `jax.sharding.ShapeDtypeStruct`의 구체적인 pytree(최상위는 튜플)를 받습니다. 특정 입력 명세를 반드시 사용해야 하거나, 구체적인 입력 명세에 대해서만 출력 명세 함수를 계산할 수 있을 때 사용합니다.

```{code-cell}
:id: E0SQPPHID1WU

import jax.numpy as jnp


def f(x):
  return x + 1


f = colocated_python.colocated_python(f)
f = f.specialize(
    in_specs=(
        # args
        (
            jax.ShapeDtypeStruct(
                shape=(), dtype=jnp.int32, sharding=cpu_sharding
            ),
        ),
        # kwargs
        {},
    ),
    out_specs_fn=lambda x: jax.ShapeDtypeStruct(
        shape=(), dtype=jnp.int32, sharding=cpu_sharding
    ),
)
f(x)  # `x`는 입력 명세와 일치해야 합니다.
```

+++ {"id": "2L7aUBvsC_4m"}

`devices`는 Colocated Python 함수를 실행할 장치 목록을 지정합니다. `devices`를 특수화하면 입력 인자가 없는 Colocated Python 함수도 실행할 수 있습니다.

```{code-cell}
:id: ZwWQRm_PDAll

def f():
  with open('/tmp/foo', 'w') as f:
    f.write('foo')
  return


f = colocated_python.colocated_python(f)
f = f.specialize(devices=cpu_devices)
f()  # `f`를 ``devices``로 특수화하지 않으면 오류가 발생합니다.
```

+++ {"id": "xIjM-au9DBQL"}

## Colocated Python 클래스

Colocated Python은 Python 클래스를 래핑하는 것도 지원합니다. 실제 인스턴스는 장치와 연결된 호스트에 생성되고, 호출자 쪽은 모든 메서드 호출을 Colocated Python으로 실제 인스턴스에 전달하는 래퍼 클래스를 받습니다.

```{code-cell}
:id: Ikb4Hh5iDB7Z

class Adder:

  def __init__(self, increment):
    print('Adder created')
    self.increment = increment

  def __del__(self):
    print('Adder destroyed')

  def add(self, x):
    return x + self.increment


Adder = colocated_python.colocated_python_class(Adder)
adder = Adder(1)
x = jax.device_put(1, cpu_sharding)
y = adder.add(x)
print(y)
```

+++ {"id": "t4i192BGDCw8"}

래퍼 클래스 인스턴스가 소멸되면 실제 인스턴스도 소멸됩니다. 이 소멸은 비동기로 이루어진다는 점에 유의하세요.

```{code-cell}
:id: j5g-NNYFDDln

del adder
```

+++ {"id": "UfQTjAu9DEV-"}

Colocated Python과 일반 Python 사이에는 의미론상 몇 가지 중요한 차이가 있습니다.

* Colocated Python 클래스 인스턴스는 생성자가 아닌 메서드가 처음 호출될 때 비로소 장치와 연결된 호스트에 생성됩니다. 위 예제에서 `Adder(1)`은 생성자 인자 `1`을 캡처하지만, 호스트에서 실제 생성자 호출 `Adder(1)`은 첫 번째 `adder.add(x)` 호출이 이루어질 때에야 일어납니다. 메서드가 호출되기 전에는 `Adder` 인스턴스를 어느 호스트에 생성해야 하는지 알 수 없기 때문입니다.

* 같은 래퍼 클래스의 메서드를 서로 다른 장치에 있는 입력으로 호출하면, 실제 인스턴스가 호스트마다 다른 시점에 생성될 수 있습니다. 첫 번째 메서드 호출이 호스트 A의 CPU 장치를 사용하고 두 번째 메서드 호출이 호스트 B의 CPU 장치를 사용했다면, 실제 인스턴스는 첫 번째 메서드 호출 중에 호스트 A에, 두 번째 메서드 호출 중에 호스트 B에 생성됩니다.

* Colocated Python 클래스의 메서드는 아직 특수화할 수 없습니다. 이 기능은 앞으로 추가될 예정입니다.

+++ {"id": "YOsb92ChDFQd"}

## 실행 순서와 동시성

Colocated Python은 "프로그램 순서"대로 실행합니다. Colocated Python 호출이 비동기(블로킹하지 않고 출력 JAX 배열을 반환)일 수 있더라도, 호출은 사용자 프로그램에서 이루어진 순서 그대로 실행됩니다. 따라서 기본적으로 Colocated Python 호출은 순차적으로 실행됩니다.

Colocated Python의 몇몇 사용 사례에서는 동시 실행이 유리합니다. 예를 들어 어떤 Colocated Python 호출은 비용이 큰 파일 읽기를 수행하느라 반환되는 데 오래 걸리는 반면, 다른 Colocated Python 호출은 첫 번째 호출과 무관한 파일 쓰기를 해야 할 수 있습니다. 이런 상황에서는 두 호출이 서로를 블로킹하지 않고 동시에 실행되기를 기대할 수 있습니다.

Colocated Python은 서로 다른 스레드에서 호출하면 동시 실행을 제공합니다. 예를 들어 아래 예제는 두 Colocated Python 호출을 동시에 실행합니다.

```{code-cell}
:id: l0L1-HaGDGHo

import concurrent.futures
import time


def f(x):
  time.sleep(1)
  return x + 1


f = colocated_python.colocated_python(f)
f = f.specialize(out_specs_fn=lambda x: x)  # 호출이 비동기로 실행됩니다.

with concurrent.futures.ThreadPoolExecutor(2) as executor:
  fut1 = executor.submit(f, x)
  fut2 = executor.submit(f, x)
  # 2초가 아니라 약 1초 만에 끝납니다.
  jax.block_until_ready([fut1.result(), fut2.result()])
```

+++ {"id": "lRYja4_pDHFm"}

서로 다른 스레드에서 한 호출은 동시에 실행되지만, 각 스레드 안에서는 프로그램 순서가 계속 적용됩니다.
