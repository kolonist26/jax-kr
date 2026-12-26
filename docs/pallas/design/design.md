# Pallas 설계

<!--* freshness: { reviewed: '2024-04-15' } *-->

이 문서에서는 Pallas의 초기 설계를 설명합니다. 초기에 내린 설계 결정 일부를 당시 모습 그대로 담은 문서이므로, 이후 Pallas의 구체적인 API는 바뀌었을 수 있습니다.

## 소개

JAX는 대규모 머신러닝부터 과학 계산까지 다양한 워크로드에 쓰입니다. JAX의 성공은 JAX가 대상으로 삼는 주 컴파일러인 XLA의 성공이기도 합니다. XLA는 JAX 프로그램을 가속기용으로 컴파일하며, 덕분에 JAX는 가장 큰 ML 모델까지 확장할 수 있었습니다. JAX는 논리적 계산을 XLA의 표현인 HLO로 기술합니다. HLO는 계산이 물리적으로가 아니라 논리적으로 어떻게 이루어지는지를 기술합니다. 논리적인 HLO 계산이 주어지면 그 계산을 물리적으로 어떻게 실행할지는 XLA가 결정합니다. 매우 다양한 ML 애플리케이션에서 XLA는 사용자 프로그램을 잘 컴파일하지만, 일부 사용자는 결국 XLA의 한계에 부딪힙니다. 이런 경우에는 전문가가 그 시점의 XLA보다 뛰어난 커널을 손수 튜닝해 작성할 수 있도록 “탈출구(escape hatch)”를 제공해야 합니다. 게다가 ML 시스템 연구의 발전이 XLA에 반영되기까지는 시간이 걸리는데, 사용자는 이를 먼저 활용하고 싶어 하는 경우가 많습니다. 시간이 지나면 손수 튜닝한 커널로 실험적으로 입증된 최적화를 컴파일러가 흡수할 수 있습니다.

XLA는 탈출구로 `CustomCall` 메커니즘을 제공하지만, 이를 사용하려면 C++를 작성해야 하고 GPU에서는 CUDA 프로그래밍 모델까지 배워야 합니다. CUDA 프로그래밍 모델은 행렬 곱셈 같은 많은 머신러닝 GPU 커널에는 지나치게 저수준이라고 할 수 있으며, 전문가조차 CUDA로 효율적인 행렬 곱셈이나 멀티 헤드 어텐션을 구현하는 데 어려움을 겪습니다. 이뿐 아니라 JAX 사용자는 보통 Python과 NumPy 방식의 배열 프로그래밍에 익숙한데, 여기에는 C++를 작성하거나 GPU 병렬성을 고민하는 일이 없습니다. 널리 쓰이는 머신러닝 프레임워크는 모두 이 아이디어를 공유합니다. 즉 `matmul`이나 `convolution` 같은 고수준 연산으로 (보통) 배열을 조작합니다. 안타깝게도 이는 `CustomCall`로 커스텀 연산을 구현하는 일이 C++나 GPU 프로그래밍을 새로 배워야 할 수도 있는 큰 투자라는 뜻입니다.

OpenAI가 만들고 유지보수하는 GPU 컴파일러인 [Triton](https://triton-lang.org/main/index.html)은 ML 컴파일러 세계에 돌풍을 일으켰습니다. Triton은 GPU 커널을 위한 배열 기반 프로그래밍 모델로 두 세계의 장점을 모두 제공합니다. Triton은 PyTorch 2.0의 `torch.compile`에서 Torch Inductor 라이브러리를 통해 사용되는 주된 코드 생성 경로입니다. Triton은 Python에서 사용할 수 있고 더 고수준의 표현으로 최적화된 코드를 생성할 수 있는, 접근하기 쉬운 프로그래밍 모델을 위해 GPU 프로그래밍의 일부 측면을 적극적으로 감춥니다. GPU는 Triton이 제공하는 것보다 더 유연하지만, ML 분야에서는 Triton의 표현력으로도 많은 애플리케이션에 충분해 보입니다.

이 문서에서는 Triton과 비슷한 모델로 GPU와 TPU 모두의 커널 프로그래밍을 가능하게 하는 JAX의 확장인 Pallas를 설명합니다. JAX 기반 커널 언어에는 몇 가지 장점이 있습니다:
* Triton은 TPU와 비슷한 프로그래밍 모델, 즉 L1 캐시에 있는 배열의 타일을 다루는 프로그램을 작성하는 모델을 사용자에게 제공하지만, GPU에 상당히 특화되어 있어 Triton을 TPU용으로 직접 컴파일할 수는 없습니다. 예를 들어 Triton은 병렬 쓰기를 처리하기 위한 원자적(atomic) 연산을 제공하는데, 이는 TPU에서는 의미가 없을 수도 있습니다. 더 고수준의 프런트엔드는 타일 기반 프로그래밍 모델만 드러내면서 플랫폼의 세부 사항은 추상화할 수 있습니다. 그러면 커널을 서로 다른 하드웨어 플랫폼에서 이식해 쓸 수 있습니다.
* 수치 계산을 위한 트레이싱 기반 프런트엔드로서 JAX는 성숙하고 널리 쓰입니다. 커널 프로그래밍 언어를 JAX 자체에 내장하면 JAX의 트레이싱 인프라를 재사용하고, 사용자에게 이미 익숙한 NumPy와 비슷한 프런트엔드를 제공할 수 있습니다.
* JAX 변환은 JAX가 성공한 핵심 요인으로, 사용자가 단순한 프로그램을 표현한 다음 이를 변환해 복잡한 기능을 구현할 수 있게 해 줍니다. 사용자가 작성한 커널을 변환하는 데도 같은 변환(vmap, jvp 등)을 활용할 수 있습니다.

아직 열려 있는 질문은 이것입니다. JAX는 애초에 커널 언어로 적합할까요? 그렇다고 생각합니다. Triton은 배열 프로그래밍 언어가 GPU 커널을 작성하는 데 실용적일 수 있음을 보여 주었고, JAX가 바로 그런 언어입니다. JAX는 컴파일러와 프로그램 변환을 위한 유연한 프런트엔드라는 점도 입증되었습니다.

Pallas는 다음 순서로 설명합니다. 먼저 커스텀 커널 작성을 지원하기 위해 JAX를 어떻게 확장하는지 설명합니다. 그런 다음 Pallas를 Triton과 Mosaic으로 로우어링(lowering)하는 방법을 보여 줍니다. 마지막으로 JAX 변환을 통해 Pallas 커널을 변환하는 기존 방법과 앞으로 가능한 방법을 설명합니다.

<center>

![Pallas 로우어링 경로](../../_static/pallas/pallas_flow.png)
Pallas 로우어링 경로 시각화

</center>

## Pallas: 커널을 위해 JAX 확장하기

여기서 강조하고 싶은 핵심은 Pallas가 몇 가지 확장을 더한 JAX일 뿐이라는 점입니다:
1. 사용자는 이제 JAX 코드에서 `Ref`라는 참조 타입을 사용합니다. 이를 통해 메모리 접근을 더 정밀하게 제어할 수 있고, JAX의 레이아웃은 물리적 레이아웃과 더 비슷해집니다.
2. 사용자는 JAX 프리미티브의 일부와 Pallas 전용 프리미티브를 사용해 JAX 프로그램을 작성합니다.
3. 사용자는 커널을 맵(map) 방식으로 실행하는 특별한 고차 함수 `pallas_call`을 통해 Pallas 커널을 바깥쪽 JAX 프로그램에 포함시킵니다. 공유 메모리에 대한 참조를 사용한다는 점을 빼면 `pmap`이나 `shard_map`과 비슷합니다.

이 세 가지 확장을 예제와 함께 하나씩 살펴보겠습니다.

이 API들은 아직 실험적이며 바뀔 수 있습니다.

### 참조 타입

두 벡터를 더하는 Pallas 프로그램 예제를 살펴봅시다:

```python
import jax
import jax.numpy as jnp
from jax import pallas as pl

def add_kernel(x_ref, y_ref, o_ref):
  # 이 코드에서 `x_ref`, `y_ref`, `o_ref`는 형태가 (8,)인 `Ref`입니다
  x = x_ref[:]
  y = y_ref[:]
  o_ref[:] = x + y
x, y = jnp.arange(8), jnp.arange(8, 16)
add = pl.pallas_call(add_kernel, out_shape=jax.ShapeDtypeStruct((8,), jnp.int32))
add(x, y)
```

일반적인 JAX 프로그램과 달리 `add_kernel`은 불변 배열 인자를 받지 않습니다. 대신 NumPy와 비슷한 문법으로 읽고 제자리에서 업데이트할 수 있는 참조를 받습니다. `Ref`는 Pallas만의 개념이 아니라, 상태를 가진 계산을 나타내기 위해 JAX에 도입된 것입니다. 하지만 가변 메모리를 다루는 커널을 작성할 때도 이를 활용할 수 있습니다.

Pallas 커널은 커널의 입력에 해당하는 `Ref`뿐 아니라, (`pallas_call`에서 `out_shape`로 지정한) 출력에 대한 `Ref`도 받습니다. `Ref`는 먼저 값을 읽지 않고는 일반적인 JAX 프리미티브에 전달할 수 없는 특별한 타입입니다. `Ref`에서 읽으면 JAX `Array` 타입이 나오며, `Ref`에는 `Array`를 써야 합니다.

#### Ref에서 읽기와 Ref에 쓰기

`Ref`에서 읽는 것은 배열을 메모리 계층의 가장 낮은 수준(GPU에서는 L1 캐시, TPU에서는 벡터 레지스터)으로 로드하는 것에 해당합니다. `Ref`에 쓰는 것도 이와 비슷합니다.

```python
def f(x_ref, o_ref):
  # 일반적인 Python 인덱싱을 사용합니다
  x = x_ref[0, 2:5, :]
  # 또는 NumPy의 고급 정수 인덱싱을 사용합니다
  o_ref[jnp.arange(3), :] = x

# NumPy의 고급 정수 인덱싱을 사용하려면 인덱스들을 서로 브로드캐스팅해 원하는 다차원 형태로 만들어야 합니다:
def f(x_ref):
  # x_ref의 형태가 (8, 4)이고 (2, 3) 슬라이스를 읽는다고 가정합니다
  x = x_ref[jnp.arange(2)[..., None], jnp.arange(3)[None, ...]]
```

`Ref`에 쓸 때도 마찬가지로 `__setitem__` 방식의 인덱싱을 사용할 수 있습니다.

다른 형태의 인덱싱(예: 동적 슬라이싱)은 메모리 로드와 저장을 더 쉽게 하도록 설계된 새로운 JAX 프리미티브인 `pallas.load`와 `pallas.store`로 할 수 있습니다. 이 새 프리미티브들은 뒤에서 설명합니다.

### 새로운 Pallas 프리미티브로 JAX 확장하기

JAX는 HLO를 염두에 두고 설계되었기 때문에 JAX 프리미티브 집합은 HLO 연산 집합과 매우 비슷합니다. 새로운 컴파일러(예: Triton이나 Mosaic)를 대상으로 하려면 해당 컴파일러에 특화된 새 프리미티브로 JAX의 프리미티브를 보완해야 할 수도 있습니다. 동시에 모든 JAX 프리미티브를 로우어링하지는 못할 수도 있으므로 일부로 제한해야 합니다.

Pallas는 처음에 Triton을 염두에 두고 설계되었기 때문에 Triton 프로그래밍 모델을 대상으로 하는 새 프리미티브들을 제공합니다. 뒤에서 보겠지만 이 프리미티브들은 Mosaic으로도 로우어링할 수 있습니다.

#### `pallas.load`와 `pallas.store`

`pallas.load`와 `pallas.store`는 메모리에서 로드하고 메모리에 저장하는 프리미티브입니다. `__getitem__`과 `__setitem__`보다 코드가 장황해지는 대신 더 유연합니다. 구체적으로는 `pallas.dynamic_slice`(줄여서 `pallas.ds`) 구문을 사용할 수 있습니다(이 구문은 Ref의 `__getitem__`과 `__setitem__`에서도 쓸 수 있도록 JAX 업스트림에 넣는 편이 좋을 수도 있습니다).

```python
def f(x_ref, o_ref):
  # pallas.load로 메모리에서 읽습니다
  x = pl.load(x_ref, (0, slice(2, 5), slice(None)))
  # 정수 인덱싱을 사용하면 자동으로 브로드캐스팅됩니다
  x = pl.load(x_ref, (0, 2 + jnp.arange(3), slice(None)))
  # `pl.dynamic_slice`(줄여서 `pl.ds`) 객체를 사용할 수도 있습니다
  pl.store(o_ref, (0, pl.ds(start=2, size=3), slice(None)), x)
```


`pallas.load`와 `pallas.store`는 mask 인자를 통한 마스킹도 지원합니다.

```python
def f(x_ref, o_ref):
  # pallas.load로 메모리에서 읽습니다
  idx = jnp.arange(8)
  mask = idx < 5
  x = pl.load(x_ref, (idx,), mask=mask, other=float('-inf'))
```

마스킹은 경계를 벗어난 로드/스토어를 할 때 중요합니다. 마스킹의 구체적인 동작 의미는 컴파일러가 정할 수 있습니다(문서를 제대로 이해했다면, Triton은 마스킹된 메모리 읽기/쓰기를 하지 않습니다).

#### `pallas.program_id`와 `pallas.num_programs`

곧 보겠지만 같은 Pallas 커널을 여러 번 실행하게 됩니다(백엔드에 따라 병렬로 또는 파이프라인으로 실행합니다). 다음 새 프리미티브들은 커널 실행에서 현재 “어디에” 있는지 알려 줍니다.

`pallas.program_id`는 축(axis) 인자를 받아, 다차원 그리드의 해당 축에서 이 커널이 현재 어떤 인덱스를 실행 중인지 알려 줍니다(CUDA 프로그래밍의 `threadId`나 `jax.pmap`의 `lax.axis_index`와 비슷합니다). 현재는 Triton의 “프로그램(program)”이라는 용어를 빌려 쓰고 있으며, 앞으로 JAX 사용자에게 더 친숙한 용어로 바꿀 수도 있습니다.

```python
def f(x_ref, o_ref):
  i = pl.program_id(axis=0)  # 그리드의 첫 번째 축에서의 실행 인덱스
  o_ref[i] = jnp.exp(x_ref[i])
```

`pallas.num_programs`도 축을 받아 해당 축의 그리드 크기를 반환합니다.

`program_id`와 `num_programs`는 Triton 고유의 용어이지만, TPU에서도 의미가 통하도록 쉽게 일반화할 수 있습니다.

#### Pallas에서 JAX 프리미티브의 일부 사용하기

작성하는 것이 고수준 HLO 프로그램이 아니라 커널이므로, 일부 JAX 프리미티브는 밑바탕이 되는 기반에서 효율적으로 표현하지 못할 수도 있습니다. 하지만 대부분의 원소별 연산, 단순한 내적, JAX 제어 흐름은 지원할 수 있습니다.

Pallas 커널에서 지원할 수 있는 JAX 프리미티브를 아직 모두 정확히 정리하지는 못했지만, 로우어링하기 어렵거나 유용할 것 같지 않은 몇 가지는 확실히 꼽을 수 있습니다:
* `conv_general`: 합성곱은 보통 하드웨어에서 프리미티브로 제공되지 않습니다.
* `gather/scatter`: 하위 컴파일러가 불연속적인 메모리 읽기와 쓰기를 지원하지 않을 수 있습니다.

### `pallas_call`로 Pallas 커널 실행하기

이제 Pallas 커널(다시 말해 `Ref`와 추가 Pallas 프리미티브를 사용하는 JAX)을 작성했으니, 이를 GPU나 TPU에서 어떻게 실행할까요? 커널을 실행하는 고차 함수 `pallas_call`을 사용합니다(`jax.jit`이나 `jax.pmap`과 비슷합니다).

`pallas_call`의 시그니처는 다음과 같습니다:

```python
def pallas_call(
    kernel: Callable,
    out_shape: Sequence[jax.ShapeDtypeStruct],
    *,
    in_specs: Sequence[Spec],
    out_specs: Sequence[Spec],
    grid: Optional[Tuple[int, ...]] = None) -> Callable:
  ...
```

`pallas_call`에 커널을 제공할 때는 추가 정보도 함께 제공합니다. 첫 번째는 출력이 어떤 모습인지 커널에 알려 주는 `out_shape`입니다(`pallas_call`은 여기에 대응하는 `Ref`를 커널에 전달해 커널이 그곳에 쓰게 합니다). 나머지 정보(`in_specs`, `out_specs`, `grid`)는 커널을 가속기에서 어떻게 스케줄링할지에 관한 것입니다.

`pallas_call`의 (대략적인) 의미는 다음과 같습니다:

```python
def pallas_call(kernel, out_shape, *, in_specs, out_specs, grid):
  def execute(*args):
    outputs = map(empty_ref, out_shape)
    grid_indices = map(range, grid)
    for indices in itertools.product(*grid_indices): # 병렬로 실행될 수도 있습니다!
      local_inputs = [in_spec.transform(arg, indices) for arg, in_spec in
                      zip(args, in_specs)]
      local_outputs = [out_spec.transform(arg, indices) for arg, out_spec  in
                       zip(outputs, out_specs)]
      kernel(*local_inputs, *local_outputs) # 출력에 씁니다
  return execute
```

구체적으로 `pallas_call`은 그리드 반복 공간을 “순회하면서” `in_specs`와 `out_specs`로 지정한 변환을 입력과 출력에 적용합니다. 각 반복에서는 변환된 입력과 출력으로 커널을 호출합니다. 반복 공간의 “순회”는 병렬로 실행될 수도 있습니다(예: GPU). 또한 `pallas_call`은 반복 공간을 순회하는 순서를 보장하지 않으며, 반복 공간의 모든 원소를 순회한다는 것만 보장합니다. Triton이나 Mosaic 같은 컴파일러에서는 그리드와 관련된 동작 의미가 더 구체적으로 정해집니다.

#### 변환 함수

`pallas_call`의 `in_specs`와 `out_specs` 인자를 사용하면 입력과 출력을 특정 방식으로 변환할 수 있습니다. 현재 Pallas가 제공하는 옵션은 두 가지입니다. 하나는 (입력과 출력을 그대로 두는) 항등 변환이고, 다른 하나는 루프 인덱스에 따라 정해지는 `Ref`의 고정 크기 슬라이스를 취하는 `BlockSpec`입니다.

`BlockSpec`은 `index_map` 함수와 `block_shape`를 받습니다. 논리적으로는 배열을 받아 각 축을 따라 `block_shape` 크기의 블록으로 슬라이스합니다. `index_map` 함수는 (그리드 인덱스 집합의) 루프 인덱스를 받아 블록 인덱스로 대응시킵니다. 변환 함수는 `Ref`를 해당 블록에 대한 `Ref`의 논리적 뷰로 바꿉니다. block_shape의 항목에 `None`을 지정하면 그 차원을 “매핑”하는 것이 되어, 커널 안의 블록에서 해당 차원이 제거됩니다.

```python
class BlockSpec:
  index_map: Callable[[Tuple[Int, ...]], Tuple[Int, ...]]
  block_shape: Tuple[Optional[int], ...]

  def transform(self, ref, *loop_indices):
    block_indices = self.transform_function(loop_indices)
    # `block_indices`에서 시작하고 형태가 self.block_shape인 `ref`의 뷰를 반환합니다
    ...
```

`pallas_call`과 함께 사용할 다른 `Spec`도 생각해 볼 수 있습니다. 예를 들어 합성곱을 구현하기 위해 서로 겹치는 윈도우에 대응하는 `Spec`이 있을 수 있습니다.

### 프런트엔드로서 Pallas의 직접적인 이점
커널을 작성하는 데 JAX 프런트엔드를 제공하면 몇 가지 이점을 바로 얻을 수 있습니다.

#### 더 유연한 프런트엔드

첫 번째 이점은 JAX 사용자가 이미 JAX와 트레이싱 기반 변환을 사용하는 프로그래밍의 장점(과 한계)에 익숙하다는 것입니다. 즉 Pallas 커널을 작성할 때 클로저나 다른 익숙한 Python 구문을 사용할 수 있습니다. 이는 AST를 파싱하는 기존 Triton 프런트엔드나 Mosaic용 MLIR 빌더와 다른 점입니다. 예를 들어 Pallas는 덕분에 Triton보다 템플릿화하기가 훨씬 쉽습니다.

다음은 Python의 고차 함수로 커널을 템플릿화하는 예제입니다.

```python
def make_kernel(eltwise_kernel):
  def add(x_ref, y_ref, o_ref):
    x = pl.load(x_ref, ())
    y = pl.load(y_ref, ())
    pl.store(o_ref, (), eltwise_kernel(x + y))
  return add

kernel1 = make_kernel(lambda x: x * 2)
kernel2 = make_kernel(jnp.exp)

pl.pallas_call(kernel1, out_shape=x, grid=1)(1., 1.)
pl.pallas_call(kernel2, out_shape=x, grid=1)(1., 1.)
```

#### 에뮬레이션 모드

커널을 JAX 프리미티브와 몇 가지 새로운 Pallas 프리미티브를 사용하는 프로그램으로 표현하면, Pallas 프로그램을 StableHLO로 직접 로우어링해 XLA로 컴파일하고 실행할 수도 있습니다. 구체적으로 `pallas_call`은 그리드에 대한 `lax.scan`으로 구현할 수 있습니다. 덕분에 XLA가 지원하는 어떤 플랫폼에서든(심지어 CPU에서도!) GPU나 TPU 커널을 개발하고, (`jax.debug.print` 같은) JAX/XLA 디버깅 도구로 디버깅할 수 있습니다. 또한 더 안정적이고 더 잘 테스트된 XLA의 수치 특성을 이용해 Triton 및 Mosaic 컴파일러가 올바른지 검증할 수도 있습니다. `scan`의 순서를 섞어서 GPU에서 일어나는 병렬 읽기와 쓰기를 시뮬레이션하는 것도 생각해 볼 수 있습니다.

### GPU 예제

다음 예제는 모두 GPU 전용입니다. TPU에서 동작하게 하려면 블록 크기를 조정해야 합니다.

#### `add`

앞의 `add_kernel` 예제를 `BlockSpec`을 사용해 크기가 (2,)인 블록을 다루도록 수정합니다.

```python
def add_kernel(x_ref, y_ref, o_ref):
  # 이 코드에서 `x_ref`, `y_ref`, `o_ref`는 형태가 (2,)인 `Ref`입니다
  x = x_ref[:]
  y = y_ref[:]
  o_ref[:] = x + y
x, y = jnp.arange(8), jnp.arange(8, 16)
add = pl.pallas_call(
    add_kernel,
    out_shape=jax.ShapeDtypeStruct((8,), jnp.int32),
    in_specs=[
        pl.BlockSpec((2,), lambda i: i),
        pl.BlockSpec((2,), lambda i: i)
    ],
    out_specs=pl.BlockSpec((2,), lambda i: i),
    grid=(4,))
add(x, y)
```

#### 템플릿화된 matmul

이 예제에서는 입력 배열의 행과 열 블록에 대해 루프를 펼친 누적을 수행해 출력의 타일을 계산합니다. 고차 함수를 사용해 활성화 함수를 커널 본문에 인라인하므로 융합된 커널을 생성할 수 있습니다.

```python
def matmul_kernel(x_ref, y_ref, o_ref, *, activation, block_k):
  acc = jnp.zeros((x_ref.shape[0], y_ref.shape[1]), jnp.float32)
  for k in range(x_ref.shape[1] // block_k):
    x = x_ref[:, k*block_k:(k+1)*block_k]
    y = y_ref[k*block_k:(k+1)*block_k, :]
    acc += x @ y
  o_ref[:, :] = activation(acc).astype(o_ref.dtype)

x, y = jnp.ones((512, 256)), jnp.ones((256, 1024))
block_shape = 128, 256, 128

@jax.jit(static_argnames=["block_shape", "activation"])
def matmul(x, y, *, block_shape, activation):
  block_m, block_n, block_k = block_shape
  fused_matmul = pl.pallas_call(
      partial(matmul_kernel, block_k=block_k, activation=activation),
      out_shape=jax.ShapeDtypeStruct((x.shape[0], y.shape[1],), jnp.float32),
      in_specs=[
          pl.BlockSpec((block_m, x.shape[1]), lambda i, j: (i, 0)),
          pl.BlockSpec((y.shape[0], block_n), lambda i, j: (0, j))
      ],
      out_specs=pl.BlockSpec((block_m, block_n), lambda i, j: (i, j)),
      grid=(4, 4),
  )
  return fused_matmul(x, y)

z = matmul(x, y, block_shape=block_shape, activation=jax.nn.gelu)
```
### Pallas 로우어링

사용자가 Pallas 커널을 표현하고 나면 대상 백엔드에 따라 서로 다른 표현으로 로우어링합니다. GPU에서는 Pallas를 Mosaic GPU(이전에는 Triton[^1])로, TPU에서는 Mosaic으로 로우어링합니다.

[^1]: Pallas를 Triton으로 로우어링하는 경로는 제거되었습니다. 여기서는 역사적인 이유로만 설명합니다.

#### GPU용으로 Pallas를 Triton으로 로우어링하기

Pallas는 Triton을 대상 언어로 염두에 두고 설계되었으므로 Triton으로 로우어링하기는 쉽습니다. Pallas와 Triton의 주요 차이점은, Triton에는 `BlockSpec`이라는 개념이 없고 메모리를 로드하고 저장할 때 인덱스 대신 포인터를 사용한다는 것입니다.

Triton 언어는 배열의 원소 타입으로 포인터를 지원하며, Triton에서는 포인터 배열이 가리키는 곳에서 로드하고 그곳에 저장할 수 있습니다. Pallas에서 형태가 `(4, 5)`인 `Ref` `x_ref`가 주어지고 `x_ref[3, 2]`와 같이 인덱싱하면, 이를 `x_ref`에서 해당하는 행 우선(row-major) 위치에 대한 Triton 포인터를 계산하도록(즉 5 * 3 + 2 * 1을 계산하도록) 로우어링해야 합니다. 마찬가지로 `x_ref[4, :]` 같은 슬라이스를 Triton으로 로우어링할 때는 포인터 배열 `5 * 4 + jnp.arange(3)`을 만들어야 합니다.

그 외에는 Triton으로 로우어링하는 과정이 꽤 단순합니다. JAX의 내적은 Triton의 내적으로 로우어링할 수 있고, JAX의 단항 프리미티브는 대응하는 Triton 연산으로 로우어링됩니다. Triton의 원자적 연산은 새로운 Pallas 원자적 프리미티브를 통해 로우어링됩니다.

#### TPU용으로 Pallas를 Mosaic으로 로우어링하기

Mosaic은 (대부분) 표준 다이얼렉트의 MLIR을 입력으로 받아 TPU용으로 컴파일할 LLO를 생성합니다. Pallas는 JAX 프리미티브를 MLIR(대부분 `vector`와 `arith` 다이얼렉트)로 변환해 Mosaic으로 로우어링할 수 있습니다. `BlockSpec`은 파이프라인 스케줄(Mosaic의 `transform_func`)로 변환할 수 있습니다.

### Pallas 변환하기

JAX 변환이 Pallas 커널과 어떻게 상호작용하는지 궁금해지는 것은 자연스러운 일입니다. 크게 두 가지 방식이 있습니다. Pallas 커널 안에서의 변환과 Pallas 커널 밖에서의 변환입니다.

Pallas 커널 안에서의 변환은 변환된 코드를 로우어링할 수 있는 한 실제로 “그냥 동작”해야 합니다. 예를 들어 `cos`는 Triton과 Mosaic 모두로 로우어링할 수 있으므로 JAX 커널 안에서 `jax.grad(jnp.sin)(...)`을 사용할 수 있습니다. 하지만 `jax.vmap(lax.dynamic_slice)`는 로우어링할 수 없는 gather로 바뀔 수도 있어서 로우어링하지 못할 수 있습니다.

바깥쪽 JAX 프로그램에서 Pallas 커널을 변환하는 것이 아마 더 흥미로운 경우일 것입니다. `vmap(pallas_call)`이나 `grad(pallas_call)` 같은 것은 어떻게 처리할까요?

#### `vmap-of-pallas_call`

vmap은 JAX 프로그램을 자동으로 벡터화합니다. 커널 작성자는 배치 처리된 커널이 배치 처리되지 않은 커널과 어떻게 다르게 동작할지 정밀하게 제어하고 싶을 수 있습니다. 하지만 `pallas_call`에 합리적인 기본 `vmap` 규칙을 제공하면서 커스터마이즈 메커니즘인 `jax.custom_vmap`도 함께 제공할 수 있습니다. `pallas_call`에 `vmap`을 적용하면, 새 배치 차원에 해당하는 추가 그리드 차원을 갖도록 `pallas_call`을 확장하고, 그 차원의 인덱싱을 처리하도록 `BlockSpec`을 변환합니다.

#### `grad-of-pallas_call`

`pallas_call`에 `grad`를 적용하면 커널을 자동 미분할 수 있습니다. `jax.grad`는 서로 다른 세 변환인 `jvp`, `partial_eval`, `transpose`의 적용으로 분해됩니다. 원칙적으로 이 규칙들을 `pallas_call`에 대해 구현할 때 JAX 인프라의 대부분을 재사용할 수 있습니다(기존 JAX 고차 프리미티브와 매우 비슷하게 동작하기 때문입니다).

하지만 커널을 자동 미분하면 메모리 접근이 전치되는 방식 때문에 성능이 떨어질 수 있습니다. 읽기는 겹치면서 병렬로 이루어지고 쓰기는 겹치지 않고 병렬로 이루어지는 GPU 커널을 작성하면, 자동 전치를 거쳐 쓰기는 겹치면서 병렬로 이루어지고(원자적으로 수행하면 느립니다) 읽기는 겹치지 않고 병렬로 이루어지는 커널이 됩니다. 공유 메모리로 병렬성을 더 잘 활용하는 커널을 생성하려면 루프의 순서를 바꾸고 커널의 벡터화 방식을 변경해야 합니다. 안타깝게도 Pallas에는 이에 적합한 프로그램 표현이 없습니다. 커널을 효율적으로 자동 미분하기 위한 한 가지 방향은 다른 표현, 예를 들면 Dex와 비슷한 표현을 탐구하는 것입니다. Enzyme이 이 문제에 어떻게 접근하는지 살펴볼 수도 있습니다. 그렇더라도 효율적으로 전치되는 부류의 커널(예: 원소별 커널)에서는 Pallas 커널의 자동 미분이 여전히 유용할 수 있습니다.

다만 일반적으로는 `jax.custom_vjp`가 `jax.grad`와 함께 동작하는 Pallas 커널을 표현하기 위한 현실적인 탈출구입니다.

#### 그 밖의 변환

Pallas 커널에 적용할 수 있지만 아직 본격적으로 탐구하지 않은 다른 JAX 변환도 생각해 볼 수 있습니다. 예를 들어 `checkify`는 함수형 오류 처리를 수행하는 JAX 변환입니다. pallas_call에 `checkify`를 사용하면 경계를 벗어난(OOB) 접근이나 NaN이 발생했는지를 나타내는 오류 코드를 GPU 커널에서 꺼내 전달하게 할 수 있을 것입니다.

통합해 볼 만한 또 다른 변환은 custom_partitioning으로, 자동으로 분할할 수 있는 커널을 pjit과 함께 사용할 수 있게 해 줍니다.
