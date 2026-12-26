# Pallas로 Mosaic GPU 커널 작성하기

이 페이지는 Pallas:MGPU 백엔드의 가장 중요한 기능을 정리한 레퍼런스입니다. 튜토리얼이 아니므로 모두가 처음부터 끝까지 읽으리라고 기대하지는 않습니다. 그래도 다른 튜토리얼에서 접할 수 있는 몇 가지 패턴에 익숙해지기 위해 한번 훑어볼 만한 가치는 있습니다.

이어지는 예제에서는 다음 import가 되어 있다고 가정합니다:
```python
import jax.pallas as pl
import jax.pallas.mosaic_gpu as plgpu
```

## GPU란 무엇인가?

기술적으로 NVIDIA GPU 아키텍처는 다음과 같은 모습입니다. GPU는 *스트리밍 멀티프로세서*(streaming multiprocessor, SM)들로 분할되어 있습니다. 이 구조는 CUDA 프로그래밍 모델에서 각 *CUDA 스레드 블록*(CTA라고도 합니다)이 정확히 하나의 SM에 스케줄링되고, 한 SM에는 여러 블록이 동시에 스케줄링될 수 있는 형태로 나타납니다.

각 SM에는 *공유 메모리*(shared memory, SMEM)라고 하는 빠른 메모리와 4개의 하위 구획이 있으며, 각 구획에는 *워프 스케줄러*(warp scheduler)와 계산 유닛(ALU, 텐서 코어(TensorCore) 등)이 들어 있습니다. 이 구조는 CUDA 프로그램에도 반영됩니다. 각 *워프*(warp, 블록 안에서 연속된 CUDA 스레드 32개의 묶음)는 라운드 로빈(round-robin) 방식으로 이 구획 중 하나에 배정됩니다. 블록과 마찬가지로 각 워프는 정확히 하나의 구획에 배정되지만(다른 곳으로 옮겨 가는 일은 없습니다), 같은 SM 구획에 여러 워프가 배정될 수 있습니다. 매 클럭 사이클마다 각 구획의 워프 스케줄러는 자신에게 속한 워프 중 하나를 골라 다음 명령어를 실행하려고 시도합니다.

<center><img alt="NVIDIA SM 하나를 나타낸 다이어그램" src="../../_static/pallas/gpu/nvidia_sm.svg" style="width:60%; min-width: 400px;"></center>

더 나아가 최근 CUDA 버전에는 연속된 워프 4개를 가리키는 *워프그룹*(warpgroup) 개념도 있습니다. 하드웨어의 모습을 알고 나면 이 개념이 어디서 왔는지 알 수 있습니다. 연속된 워프 4개는 SM의 네 구획을 하나씩 차지하므로, SM 전체를 활용하는 명령어를 발행할 수 있습니다.

```{note}
GPU를 바라보는 방식은 여러 가지이며, 여기서는 텐서 코어를 중심에 둔 다소 단순화된 모델에 집중합니다. 이 모델은 텐서 코어를 사용하는 커널을 작성할 때의 복잡함을 헤쳐 나가는 데 도움이 되겠지만, 실제 모습은 더 복잡하다는 점을 기억하세요.
```

이 문서의 목적에 비추어 보면, 텐서 코어 연산은 이제 CUDA 모델을 따르는 것이 별 의미가 없을 만큼 커졌습니다. 따라서 여기서 GPU는 단일 스레드 코어(SM)들의 모음이고, Pallas:MGPU 스레드 하나는 CUDA 워프그룹 하나에 해당합니다. 이 모델에서 커널 안에서 수행하는 각 연산은 CUDA 워프그룹 전체를 차지합니다. 워프그룹을 구성하는 워프들은 (하드웨어 스케줄링에 따른 지터(jitter)를 제외하면) 항상 락스텝(lockstep)으로 실행되며, 제어 흐름에서 서로 다른 경로로 갈라지지 않습니다(나중에 다룰 {py:func}`pl.core_map <jax.experimental.pallas.core_map>`이라는 작은 예외가 있습니다). 한 가지 눈에 띄는 추가 사항은, 이런 Pallas 수준의 스레드 여러 개를 같은 SM에 함께 스케줄링하여 공유 메모리로 협력하고 통신하게 할 수 있다는 점입니다(이들을 같은 CUDA 블록에 넣는 방식으로 구현합니다).

```{note}
지금부터 "스레드"라고 하면 CUDA 스레드/레인이 아니라 Pallas 스레드를 가리킵니다.
```

```{note}
이 모델은 [Triton](https://triton-lang.org/)이 널리 알린 프로그래밍 모델과 매우 비슷하지만, 앞으로 보게 되듯이 몇 가지 차이가 있습니다. Mosaic GPU는 더 저수준인 경향이 있습니다. 그래서 대체로 손이 더 많이 가지만, 그만큼 더 많은 것을 직접 제어할 수 있습니다.
```

### 순차(in-order) 실행과 여러 하드웨어 유닛의 활용

더 복잡한 CPU 아키텍처와 달리 GPU는 순차 실행만 지원합니다. 하지만 그렇다고 해서 어느 시점에나 명령어가 하나만 실행된다는 뜻은 아닙니다! SM의 각 구획에는 독립적인 기능 유닛이 여러 개 있습니다: 텐서 코어, 산술 논리 유닛(ALU), 로드/스토어 유닛(LSU), 특수 함수 유닛(SFU). 첫 번째 명령어가 이 유닛 중 하나를 사용하고 그 뒤에 (첫 번째 명령어의 결과를 사용하지 않는) 다른 명령어가 이어지면, 워프 스케줄러는 첫 번째가 완료되기 전에 두 번째 명령어를 발행할 수 있습니다. 이를 흔히 명령어 수준 병렬성(instruction-level parallelism, ILP)이라고 하며, 최신 텐서 코어 커널에서 자주 등장하는 주제입니다. 텐서 코어 연산은 매우 크고 완료하는 데 많은 사이클이 걸리므로, 그동안 다른 유닛을 쓰려고 하지 않으면 낭비입니다.

여기서 더 나아가 여러 Pallas 스레드를 동시에 실행하면 이 하드웨어 유닛 수준의 병렬성을 활용할 수 있습니다. 한 스레드가 주로 ALU를 차지하고 다른 스레드가 주로 텐서 코어 관련 명령어를 발행한다면, 워프 스케줄러에 내장된 효율적인 컨텍스트 전환을 이용해 두 유닛을 모두 바쁘게 유지할 수 있습니다. 이는 [FlashAttention 3](https://arxiv.org/abs/2407.08608)나 [CUTLASS 핑퐁 matmul 커널](https://pytorch.org/blog/cutlass-ping-pong-gemm-kernel/) 같은 알고리즘의 핵심 아이디어 중 하나입니다.

워프 스케줄링과 명령어 발행의 동작 방식을 더 알고 싶다면 [Analyzing Modern NVIDIA GPU cores](https://arxiv.org/abs/2503.20481)를 읽어 보기를 권장합니다.

### 메모리 공간

GPU에는 몇 가지 메모리 공간(memory space)이 있으며, (용량 면에서) 가장 크고 (총 대역폭과 단일 접근의 지연 시간 양쪽에서) 가장 느린 것부터 순서대로 줄 세울 수 있습니다.

<center><img alt="NVIDIA GPU의 메모리 공간을 나타낸 다이어그램" src="../../_static/pallas/gpu/memory_spaces.svg" style="width: 90%; min-width: 450px;"></center>

가장 큰 메모리 공간은 *전역 메모리*(global memory)를 뜻하는 {py:obj}`plgpu.GMEM <jax.pallas.mosaic_gpu.GMEM>`입니다. 최근의 데이터 센터급 GPU에서 이 메모리 공간은 흔히 수십, 심지어 수백 기가바이트에 이르지만, 가장 느리기도 합니다.

그다음 메모리 공간은 L2 캐시에 사용됩니다. GPU 전체가 공유한다는 점에서 이 공간도 어느 정도 전역적이지만, 그 사용에는 캐시 힌트를 통해 간접적으로만 영향을 줄 수 있습니다. 따라서 값을 직접 배치할 방법이 없으며, 이 메모리 공간은 Pallas:MGPU에 노출되지 않습니다. 크기는 약 100MB에 불과하지만 GMEM보다 대역폭이 상당히 높으므로, 고성능 커널을 작성할 때는 이를 활용하기를 권장하는 경우가 많습니다.

그다음은 *공유 메모리*, 즉 {py:obj}`plgpu.SMEM <jax.pallas.mosaic_gpu.SMEM>`입니다. 이 메모리는 각 SM 안에 직접 위치하므로 분할되어 있습니다. 블록 클러스터를 사용하지 않는 한(아래 클러스터 섹션을 참고하세요), 각 블록은 자신에게 할당된 SMEM에만 접근할 수 있습니다.

마지막으로 가장 낮은 수준의 메모리 공간은 *레지스터 메모리*(register memory)입니다. Pallas 커널의 모든 값(즉 JAX 배열)은 여기에 위치합니다. 컴파일러가 이런 배열을 저장할 레지스터를 다 써 버리면 *스필*(spill)을 삽입합니다. 즉, 값을 주기적으로 메모리에 저장했다가 다시 로드합니다. 스필은 다른 심각한 성능 저하를 일으키는 경우가 많으므로 피하기를 권장합니다. 스필에 대한 경고 메시지는 커널을 컴파일하는 동안 `ptxas` 메시지에서 분명히 확인할 수 있습니다. 이 메시지를 보려면 환경 변수에 `MOSAIC_GPU_DUMP_PTXAS=1`을 설정하고 실행하세요.

Blackwell 세대 GPU에는 *텐서 메모리*(tensor memory), 즉 {py:obj}`plgpu.TMEM <jax.pallas.mosaic_gpu.TMEM>`이라는 메모리 공간이 하나 더 있습니다. TMEM은 레지스터 메모리와 매우 비슷하지만, 사용자가 명시적으로 할당하고 관리한다는 점이 다릅니다. TMEM은 MMA 누적기(accumulator)와 (희소성이나 스케일링을 위한) 피연산자 메타데이터를 저장하는 데 사용하며, 선택적으로 MMA의 왼쪽 피연산자를 저장하는 데도 사용합니다. TMEM에 대한 자세한 내용은 Blackwell MMA 섹션을 참고하세요.

#### 특정 메모리 공간에 메모리 요청/할당하기

커널의 입력과 출력은 기본적으로 SMEM에 배치됩니다. GMEM 참조로 접근하려면 해당 {py:class}`pl.BlockSpec <jax.pallas.BlockSpec>`에 `memory_space=plgpu.GMEM`을 추가하세요. 입력 또는 출력 배열 전체를 GMEM에 둔 채로 커널이 호출되게 하려면 `BlockSpec(memory_space=plgpu.GMEM)`만 지정하면 됩니다.

`SMEM`과 `TMEM`은 {py:func}`pl.pallas_call <jax.pallas.pallas_call>`의 `scratch_shapes` 인자나 {py:func}`pl.run_scoped <jax.pallas.run_scoped>`로 명시적으로 할당할 수 있습니다. 참조를 할당하려면 원하는 형태(shape)와 dtype으로 메모리 공간 객체를 호출하면 됩니다. 예를 들어 `plgpu.SMEM((128, 128), jnp.float16)`은 공유 메모리에 float16 원소로 이루어진 128x128 배열을 할당합니다.

#### L2 캐시 활용하기

L2 캐시는 직접 관리할 수 없지만, 전역 메모리에 비해 대역폭이 눈에 띄게 높으므로 고려해 볼 가치가 있습니다. 이를 활용하는 가장 간단한 방법은 비슷한 시기에 스케줄링되는 호출들이 같은 입력 데이터에 접근하도록 병렬 그리드 차원의 순서를 바꾸는 것입니다.

CUDA 프로그래밍 모델은 블록이 SM에 배정되는 순서에 대해 아무것도 보장하지 않습니다. 다만 최근 세대에서는 `(x, y, z)` CUDA 그리드를 단순히 열 우선(column-major) 순서로 순회하는 휴리스틱을 쓰는 것으로 보입니다(즉, `x`가 가장 빠르게 변하는 차원이고 `z`가 가장 느립니다). 마찬가지로 Pallas:MGPU도 사용자가 지정한 그리드가 CUDA 그리드에 어떻게 매핑되는지 보장하지 않습니다(Pallas는 3D까지만이 아니라 임의 랭크의 그리드를 지원합니다). 하지만 순회가 *행 우선*(row-major) 순서로 일어난다고 가정해도 됩니다. 즉, 그리드의 차원이 `(a, b)`라면 `b`가 가장 빠르게 변하는 차원이고 `a`가 더 느린 차원입니다.

실제 예로 평범한 행렬 곱셈 커널을 생각해 보겠습니다. 여기서는 보통 축약(contraction)되지 않는 두 차원의 타일링에 대응하는 두 병렬 그리드 차원 `(m, n)`을 사용합니다. 이 단순한 방식을 쓰면 Pallas:MGPU에서는 id가 `(0, ...)`인 모든 프로그램이 id가 `(1, ...)`인 어떤 블록보다도 먼저 스케줄링됩니다. 그리고 `m=0`인 프로그램들은 모두 합쳐 `B` 피연산자 전체를 읽어야 합니다! `n`이나 `k` 차원이 매우 크다면, `(0, ...)` 프로그램들이 접근한 데이터를 `(1, ...)` 프로그램들이 캐시 적중으로 얻을 가능성은 없습니다. 단순하게 한 번에 블록 16개만 실행할 수 있다고 가정하면, 처음 스케줄링된 묶음의 접근 패턴은 다음과 같습니다:

<center>
<object type="image/svg+xml" data="../../_static/pallas/gpu/grid_tiling_off.svg" style="padding-bottom: 10px;">
    브라우저가 SVG를 지원하지 않거나 스크립트가 비활성화되어 있습니다.
    이 자리에는 그리드 타일링이 없을 때 처음 16개 블록의 접근 패턴을 보여 주는 이미지가 표시됩니다.
</object>
</center>

하지만 그리드를 `(m // mt, n, mt)`로 재배열하기만 하면(그리고 커널에서 `pl.program_id(0)`을 `pl.program_id(0) * mt + pl.program_id(2)`로 바꾸면), 한 행이 아니라 두 차원에 걸친 띠 모양의 프로그램들이 동시에 스케줄링된다는 것을 쉽게 알 수 있습니다. 이렇게 하면 비슷한 데이터 슬라이스를 로드하는 동시 실행 프로그램의 수가 크게 늘어나 보통 L2 활용도가 상당히 개선되고, 그에 따라 (커널이 메모리 바운드였다면) 커널의 전체 성능도 개선됩니다. 블록 16개를 쓰는 예제를 이어서 `mt=4`를 사용하면 다음과 같은 접근 패턴을 얻습니다:

<center>
<object type="image/svg+xml" data="../../_static/pallas/gpu/grid_tiling_on.svg" style="padding-bottom: 10px;">
    브라우저가 SVG를 지원하지 않거나 스크립트가 비활성화되어 있습니다.
    이 자리에는 그리드 타일링을 적용했을 때 처음 16개 블록의 접근 패턴을 보여 주는 이미지가 표시됩니다.
</object>
</center>

활성 블록 수는 그대로인데 접근하는 데이터의 총량은 절반으로 줄었다는 점에 주목하세요! 이제 L2 적중 가능성이 훨씬 높아집니다.

## 배열 레이아웃과 메모리 참조 변환

Pallas에서 다루는 데이터 구조(배열과 참조)에는 **논리적 형태**(예: 128x128 행렬)가 있습니다. 이 논리적 형태는 **물리적 표현**(데이터가 GPU 메모리에 실제로 표현되는 방식)으로 매핑되어야 합니다. 구체적인 매핑은 데이터가 어디에 있는지에 따라 달라집니다:

1.  **배열 레이아웃:** 배열은 레지스터 메모리에 저장되며, 이때의 매핑을 *레이아웃*(layout)이라고 합니다. 레이아웃은 Pallas 스레드를 이루는 CUDA 레인들이 사용할 수 있는 레지스터에 배열의 원소가 어떻게 분배되는지 정의합니다.
2.  **메모리 참조 변환:** `SMEM`을 가리키는 가변 참조의 경우 이 매핑을 *변환*(transform)이라고 합니다. 변환은 논리적 데이터 구조가 해당 메모리 블록 안에 어떻게 배치되는지 기술합니다.

이 개념들은 성능에 결정적이며, 특히 텐서 코어 같은 특수 하드웨어 유닛과 상호작용하거나 메모리 접근 패턴을 최적화할 때 중요합니다.

```{note}
레이아웃과 변환을 완전히 자동으로 지정해 주는 모드를 개발하고 있습니다(힌트를 주거나 더 세밀하게 제어하는 방법도 제공할 예정입니다). 아래에 나열된 API는 앞으로도 계속 동작하겠지만, 선택 사항이 될 것입니다.
```

### 메모리 참조 변환

변환은 메모리 참조가 처음 할당될 때 적용됩니다. 이런 참조를 다루는 Pallas 프리미티브는 해당 참조에 연결된 변환을 자동으로 반영합니다.

```
def body(..., scratch_ref):
  # 비동기 복사는 SMEM 변환에 맞게 GMEM 데이터의 형식을 바꿉니다
  plgpu.copy_gmem_to_smem(..., scratch_ref, barrier)
  plgpu.barrier_wait(barrier)
  plgpu.wgmma(..., scratch_ref)  # wgmma는 올바르게 변환된 참조만 받습니다
  ...
```

참조를 할당하는 방법은 두 가지이며, 각각 원하는 변환을 선택하는 방법이 있습니다:

**1. {py:class}`plgpu.BlockSpec <jax.pallas.mosaic_gpu.BlockSpec>` 사용하기**

```python
transforms = (plgpu.TilingTransform((8, 64)), plgpu.SwizzleTransform(128))
f = pl.pallas_call(
  in_specs=plgpu.BlockSpec(in_block_shape, in_index_map, transforms=transforms),
  out_specs=plgpu.BlockSpec(out_block_shape, out_index_map, transforms=transforms),
  ...
)
```

{py:class}`plgpu.BlockSpec <jax.pallas.mosaic_gpu.BlockSpec>`과 달리 {py:class}`pl.BlockSpec <jax.pallas.BlockSpec>`에서는 변환을 지정할 수 *없다*는 점에 유의하세요.

**2. 할당하는 `SMEM`에 `transforms` 인자 지정하기**

```python
transforms = (plgpu.TilingTransform((8, 64)), plgpu.SwizzleTransform(128))
f = pl.pallas_call(
  scratch_shapes=plgpu.SMEM((128, 128), jnp.float16, transforms=transforms),
  ...
)
```

사용할 수 있는 변환은 다음과 같습니다:
* `plgpu.TileTransform(tile_shape)`: 데이터를 형태가 `tile_shape`인 연속적이고 겹치지 않는 타일로 구성합니다. 한 타일의 데이터는 항상 다음 타일이 시작되기 전에 완전히 선형화됩니다(행 우선). 타일도 행 우선 순서로 순회합니다. 예를 들어 `(128, 128)` 참조에 `TileTransform((8, 64))`를 적용하면 논리적 슬라이스 `[0:8, 0:64]`에 해당하는 데이터가 먼저 (행 우선으로) 저장되고, 이어서 `[0:8, 64:128], [8:16, 0:64], [8:16, 64:128]` 등이 저장됩니다. 입력 배열 `x`에 대해 `x.reshape(128 // 8, 128 // 64, 8, 64).transpose(0, 2, 1, 3)`을 행 우선 순서로 순회하는 방법으로도 같은 결과를 얻을 수 있습니다.
* `plgpu.SwizzleTransform(swizzle_in_bytes)`: [PTX 문서](https://docs.nvidia.com/cuda/parallel-thread-execution/#tensor-swizzling-modes)와 [CUDA 문서](https://docs.nvidia.com/cuda/cuda-programming-guide/)에 설명된 대로 데이터를 변환합니다. 스위즐링(swizzling)을 사용하면 MMA 관련 레이아웃의 데이터를 뱅크 충돌 없이 레지스터와 공유 메모리 사이에서 옮길 수 있어 유용합니다. 모든 프리미티브가 스위즐링을 자동으로 반영하므로, 스위즐링 후 메모리가 정확히 어떤 모습인지는 *그다지 중요하지 않습니다*. 스위즐 크기는 바이트 단위로 지정하며(128, 64, 32, 16만 지원됩니다), 보통 (형태에 원소 단위를 사용하는!) {py:class}`plgpu.TilingTransform <jax.pallas.mosaic_gpu.TilingTransform>`과 함께 사용한다는 점에 유의하세요.

```{note}
GMEM-SMEM 또는 SMEM-GMEM 복사를 수행할 때 SMEM 참조에 {py:class}`plgpu.TilingTransform <jax.pallas.mosaic_gpu.TilingTransform>`이 적용되어 있다면, GMEM 참조의 오프셋이 타일 크기에 맞게 정렬되어 있어야 합니다. 그렇지 않으면 전송이 잘못된 결과를 만들 수 있습니다.
```

### 배열 레이아웃

지금까지 정의되어 있는 유용한 레이아웃은 다음과 같습니다:
* {py:obj}`plgpu.Layout.WGMMA <jax.pallas.mosaic_gpu.Layout.WGMMA>`: Hopper 세대 텐서 코어가 MMA 누적기나 16비트 입력 피연산자를 레지스터에서 받을 때 요구하는 레이아웃입니다. `plgpu.Layout.WGMMA.reduce(axes)`를 호출하면 지정한 축에 대해 리듀스(reduce)된 값에 적합한 레이아웃을 얻습니다. 예를 들어 행 결과에는 `reduce(1)`을, 열 결과에는 `reduce(0)`을 사용합니다. 리듀스된 차원을 다시 브로드캐스팅하는 데는 비용이 들지 않으며, 그 결과는 `WGMMA` 레이아웃을 가진 값이 됩니다.
* {py:obj}`plgpu.Layout.WG_STRIDED <jax.pallas.mosaic_gpu.Layout.WG_STRIDED>`: 값이 Pallas 스레드를 이루는 CUDA 레인 128개에 균등하게 분할되는 레이아웃입니다. (벡터화 후) 연속된 원소들은 라운드 로빈 방식으로 레인에 배정됩니다. 텐서 코어와 상호작용할 필요가 없을 때 아주 간단하고 효과적입니다.
* {py:obj}`plgpu.Layout.WG_SPLAT <jax.pallas.mosaic_gpu.Layout.WG_SPLAT>`: 값이 상수임을 나타내는 레이아웃입니다. 각 CUDA 레인은 그 값을 담은 레지스터 하나를 가집니다. 이 레이아웃은 상수 값을 생성할 때 암묵적으로 사용되고 언제나 다른 레이아웃으로 암묵적으로 변환될 수 있으므로, 보통은 직접 다룰 일이 없습니다.

현재 기본 동작 모드에서는 배열 레이아웃 전파가 순방향으로만 일어나며, 레이아웃 충돌을 암묵적으로 조정하는 기능은 거의 없습니다. 스플랫(splat) 레이아웃만 다른 레이아웃으로 암묵적으로 변환될 수 있습니다. 예를 들어 레이아웃이 서로 다른 두 배열을 더하려고 하면 로우어링(lowering)이 불평하며 실패합니다. 레이아웃 간에 변환하는 기능은 매우 제한적이므로, 보통은 값을 SMEM에 저장했다가 원하는 레이아웃으로 다시 읽어 오기를 권장합니다.

## MMA (텐서 코어)

이 섹션에서는 Pallas:MGPU 커널에서 텐서 코어 유닛을 활용하는 방법을 집중적으로 다룹니다. 텐서 코어의 프로그래밍 인터페이스는 NVIDIA GPU 세대에 따라 크게 달라지며, 그래서 Pallas:MGPU의 가장 낮은 수준의 인터페이스도 서로 다릅니다.

각 MMA 연산에는 세 개의 피연산자가 있습니다:
* 형태가 `(M, N)`인 누적기 `D`
* 형태가 `(M, K)`인 왼쪽 입력 `A`
* 형태가 `(K, N)`인 오른쪽 입력 `B`
모든 피연산자는 원소 타입이 같아야 합니다.

MMA를 사용할 때는 매번 다음 단계를 거칩니다:
1. 누적기 공간 할당하기(MMA는 암묵적으로 `D += A @ B`를 수행합니다)
2. `A`와 `B` 피연산자 준비하기
3. 연산 발행하기
4. 연산이 완료되기를 기다리기
5. 결과 읽어 오기

2~4단계는 보통 축약 차원(`K`)에 대한 루프 안에서 수행합니다.

(memory-space-a-b-mma)=
### `A`와 `B` 피연산자의 메모리 공간

`A`와 `B` 피연산자는 일반적으로 SMEM으로 전달하는 것이 가장 좋으며, `plgpu.copy_gmem_to_smem`을 사용하면 편리하게 SMEM에 로드할 수 있습니다. 이 피연산자들이 MMA 연산과 호환되려면 할당할 때 적절한 타일링 변환과 스위즐링 변환을 지정해야 합니다. 현재 지원되는 모든 세대에서 텐서 코어는 데이터가 형태가 `(8, swizzle_elems)`인 행 우선 2D 타일로 배치되어 있기를 요구합니다. 여기서 `swizzle_elems`는 스위즐을 원소 타입의 바이트 폭으로 나눈 값입니다. 현재 지원되는 스위즐은 128, 64, 32입니다. 스위즐이 클수록 GMEM에서 SMEM으로의 복사 성능이 좋아지므로 큰 값이 더 바람직합니다.

```python
def mma_transforms(shape_dtype: jax.ShapeDtypeStruct):
  assert len(shape_dtype.shape) == 2
  if shape_dtype.shape[0] % 8:
    raise ValueError("Number of rows must be divisible by 8")
  for swizzle_bytes in (128, 64, 32):
    swizzle_elems = swizzle_bytes // shape_dtype.dtype.itemsize
    if shape_dtype.shape[-1] % swizzle_elems == 0:
      return (plgpu.TilingTransform((8, swizzle_elems)),
              plgpu.SwizzleTransform(swizzle_bytes))
  raise ValueError("Failed to find transforms for the specified window type")
```

피연산자를 변환해야 하는 경우, `A` 피연산자는 다른 메모리 공간을 통해 전달할 수 있습니다(아키텍처에 따라 다르며 아래를 참고하세요). `B` 피연산자는 *반드시* SMEM에 있어야 합니다.

### 전치된 피연산자

16비트 피연산자로 MMA를 수행할 때 텐서 코어는 입력 데이터를 자동으로 전치할 수 있습니다. 예를 들어 `A` 참조의 형태는 `(K, M)`이어도 되지만, mma 함수에 전달하기 전에 전치해야 합니다. 예를 들면 다음과 같습니다:
```python
assert acc_ref.shape == (M, N) and a_ref.shape == (K, M) and b_ref.shape == (K, N)
a_ref_t = a_ref.transpose((1, 0))
assert a_ref_t.shape == (M, K)  # plgpu.wgmma가 요구하는 형태
plgpu.wgmma(acc, a_ref_t, b_ref)
```
이 경우 `B` 참조에도 같은 방식의 연산을 사용할 수 있습니다.

### Hopper (`wgmma`)

이 섹션에서는 PTX에서 [`wgmma.mma_async` 명령어](https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-instructions-wgmma-mma)로 제공되는 Hopper 세대 텐서 코어의 기본 사용법을 다룹니다.

#### 누적기 할당하기

Hopper 하드웨어 아키텍처에서 누적기는 레지스터에 할당되지만, 각 MMA 연산이 제자리(in-place)에서 누적하므로 Pallas에서는 이를 가변 참조로 모델링합니다. 누적기를 할당하는 방법은 두 가지입니다.

0으로 초기화된 누적기를 만들려면 `plgpu.ACC((m, n), dtype)` 타입으로 {py:func}`pl.run_scoped <jax.pallas.run_scoped>`를 사용합니다.
```python
def compute(acc_ref):
  ...
  return acc_ref[...]
output = pl.run_scoped(compute, plgpu.ACC((m, n), jnp.float32))
```
`compute` 함수의 끝부분에서처럼 누적기 참조를 역참조하면, 아직 끝나지 않은 모든 WGMMA 연산을 암묵적으로 기다립니다.

기존 배열로 초기화하려면 `plgpu.ACC.init(init_array)`로 {py:func}`pl.run_state <jax.pallas.run_state>`를 사용합니다:
```python
def compute(acc_ref):
  ...
  return # pl.run_state는 누적기의 최종 값만 반환합니다
output = pl.run_state(compute)(plgpu.ACC.init(init_array))
```
{py:func}`pl.run_state <jax.pallas.run_state>`에 누적기 피연산자가 있으면, 최종 값을 반환하기 전에 아직 끝나지 않은 모든 WGMMA 연산을 암묵적으로 기다립니다.

#### `A`와 `B` 피연산자 준비하기

앞서 설명했듯이 `A`와 `B`는 공유 메모리로 전달하기를 권장합니다. 이 경우 올바른 타일링 변환과 스위즐링 변환을 지정해야 합니다.

`plgpu.wgmma`에서는 `A`를 레지스터로 전달할 수도 있습니다(즉, SMEM 참조가 아니라 일반 JAX 배열로 전달합니다). 하지만 이 모드에는 여러 가지 큰 단점이 있으며, 이를 안전하게 만들 만큼 충분한 동기화를 보장하기가 매우 어렵습니다.

TODO: 어떤 조건에서 이 방식을 써도 되는지 설명하기.

#### 연산 발행하기

지원되는 MMA 형태의 조건은 다음과 같습니다:
* `M`은 64로 나누어떨어져야 합니다
* `N`은 8로 나누어떨어지고 256보다 크지 않아야 합니다
* `K`는 `swizzle`을 피연산자 원소 타입의 바이트 폭으로 나눈 값의 배수여야 합니다

현재 지원되는 데이터 타입은 `jnp.float32`, `jnp.bfloat16`, `jnp.float16`과 FP8 타입인 `jnp.float8_e4m3fn`, `jnp.float8_e5m2`입니다(FP8 타입은 두 피연산자에 섞어 쓸 수 있습니다). 누적기 `D`는 `jnp.float32`여야 합니다. 단, 입력이 `jnp.float16`이면 `jnp.float16`도 허용됩니다.

#### 연산이 완료되기를 기다리기

각 `plgpu.wgmma` 호출은 이전의 모든 `plgpu.wgmma` 호출과 암묵적으로 동기화하므로, 호출이 반환된 시점에는 마지막으로 발행한 WGMMA를 제외하면 실행 중인 WGMMA가 없다고 보장됩니다. 따라서 이전에 발행한 WGMMA 명령어들이 읽은 SMEM 영역은 재사용할 수 있습니다. 이는 WGMMA를 비동기 메모리 복사와 함께 파이프라이닝할 때 특히 중요합니다:
```python
buffers = 3  # 실제로는 더 많이 필요할 수도 있습니다
assert a_smem.shape == (buffers, m, k)
assert b_smem.shape == (buffers, k, n)
assert acc_ref.shape == (m, n)

def fetch_a_b(ki, slot):
  a_slice = ... # 올바른 M/K 슬라이스로 바꾸세요
  b_slice = ... # 올바른 K/N 슬라이스로 바꾸세요
  plgpu.copy_gmem_to_smem(a_gmem.at[a_slice], a_smem.at[slot], a_loaded.at[slot])
  plgpu.copy_gmem_to_smem(b_gmem.at[b_slice], b_smem.at[slot], b_loaded.at[slot])

def loop_body(i, _):
  slot = jax.lax.rem(i, buffers)
  plgpu.barrier_wait(a_loaded.at[slot])
  plgpu.barrier_wait(b_loaded.at[slot])
  plgpu.wgmma(acc_ref, a_smem.at[slot], b_smem.at[slot])
  # 마지막으로 발행한 WGMMA만 실행 중임을 알고 있으므로,
  # 다른 버퍼로 비동기 로드를 발행할 수 있습니다
  load_i = i + buffers - 1
  load_slot = jax.lax.rem(load_i, buffers)
  @pl.when(jnp.logical_and(load_i >= buffers, load_i < num_steps))
  def _do_fetch():
    fetch_a_b(load_i, slot)
for slot in range(buffers):
  fetch_a_b(slot, slot)
jax.lax.fori_loop(0, num_steps, loop_body, None)
```

### Blackwell (`tcgen05`)

Blackwell 세대에서는 텐서 코어 하위 유닛이 크게 재설계되었습니다. 이제 일반 워프 스케줄러로부터 훨씬 더 독립적이며, 더 이상 레지스터를 피연산자로 사용하지 않고 지원하지도 않습니다. 그 대신 *텐서 메모리*(tensor memory, TMEM)라는 새로운 메모리 공간이 도입되었습니다. 또한 이제 SM 한 쌍의 텐서 코어가 자원을 모아, 두 SM에 걸친 더 큰 MMA 연산을 계산할 수 있습니다. 이를 ["집합 MMA 연산(collective MMA operation)"](#collective-mma)이라고 합니다.

#### 누적기 할당하기 / TMEM 사용하기

TMEM 참조는 다른 모든 참조와 마찬가지로 {py:func}`pl.run_scoped <jax.pallas.run_scoped>`를 사용해 할당할 수 있습니다:

```python
@functools.partial(pl.run_scoped, tmem_ref=plgpu.TMEM((128, 128), jnp.float32))
def barrier_scope(tmem_ref):
  ...
```

모든 형태를 TMEM에 할당할 수 있는 것은 아닙니다. 2D 참조만 지원되며, 현재 행 수(첫 번째 차원의 크기)는 128 또는 64여야 합니다.

또한 데이터 타입의 비트 폭이 32비트보다 작으면, 할당을 패킹(packing)할지(예: 16비트 원소 두 개를 TMEM의 32비트 셀 하나에 넣기) 아니면 패킹하지 않을지(각 원소를 32비트로 패딩) 선언해야 합니다. MMA 누적기(fp32 또는 fp16)는 절대 패킹하지 않지만, 왼쪽 피연산자를 TMEM으로 전달할 때는 항상 패킹해야 합니다:

```python
@functools.partial(pl.run_scoped,
                   acc_ref=plgpu.TMEM((128, 128), jnp.float16, packed=False),
                   lhs_ref=plgpu.TMEM((128, 128), jnp.float16, packed=True))
def barrier_scope(acc_ref, lhs_ref):
  plgpu.tcgen05_mma(acc_ref, lhs_ref, rhs_smem_ref, ...)
  ...
```

TMEM에는 흥미로운 까다로움이 하나 더 있는데, TMEM에 대한 모든 연산이 비동기적이라는 점입니다. 이 때문에 SMEM 등에 일반적으로 사용하는 Python 첨자 문법을 통한 읽기와 쓰기는 TMEM에 허용되지 않습니다.

(tmem-loads)=
##### 로드

로드는 {py:func}`plgpu.async_load_tmem <jax.pallas.mosaic_gpu.async_load_tmem>`으로 수행하고 {py:func}`plgpu.wait_load_tmem <jax.pallas.mosaic_gpu.wait_load_tmem>`으로 완료를 기다릴 수 있습니다:

```python
smem_ref[...] = plgpu.async_load_tmem(tmem_ref)
plgpu.commit_smem()
plgpu.copy_smem_to_gmem(smem_ref, gmem_ref)
plgpu.wait_smem_to_gmem(0)
plgpu.wait_load_tmem()  # tmem_ref를 다시 덮어쓰기 전에 읽기가 완전히 끝나기를 기다립니다.
```

로드의 의미론은 꽤 혼란스럽습니다. 로드가 반환한 배열은 추가 동기화 없이 안전하게 사용할 수 있습니다. 하지만 읽은 TMEM 영역을 (예를 들어 저장이나 MMA 연산으로) 다시 덮어쓰게 된다면, 로드를 발행한 스레드가 먼저 `plgpu.wait_load_tmem()`을 호출해야 프로그램에 경쟁 상태가 없음을 보장할 수 있습니다.

```{note}
인과율을 깨뜨리는 듯한 이 동작(TMEM에서 다 읽기도 전에 데이터가 레지스터에 도착하는 것)을 받아들이는 한 가지 방법은, PTX 컴파일러의 한 가지 제약과 한 가지 편의 기능이 상호작용한 결과일 수 있다고 생각하는 것입니다. 이것이 사실인지는 모르지만, 적어도 앞뒤는 맞습니다.

편의 기능은 컴파일러가 TMEM 로드로 채워지는 레지스터의 사용을 안정적으로 파악하여, 데이터를 사용하기 전에 TMEM에서 도착하도록 보장하는 데 필요한 최소한의 지연만 삽입한다는 것입니다. 읽기 연산은 많은 명령어로 펼쳐지므로, 첫 번째 로드가 채운 레지스터를 소비하기 시작하기 전에 모든 명령어를 기다릴 필요가 없습니다. 결과를 사용할 때 별도의 보호가 필요 없는 이유가 이것입니다.

제약은 컴파일러가 TMEM 로드와 저장에 대해 별칭 분석(alias analysis)을 안정적으로 수행할 수 없다는 것입니다. 그래서 명시적인 대기로 분리되지 않은 로드와 저장은 모두 동시에 실행해도 안전한 것으로 간주합니다. 그렇게 하지 않으면 실제로 서로 무관한 로드와 저장의 성능까지 불필요하게 떨어뜨리게 됩니다. TMEM을 다시 사용하기 전에 명시적으로 기다려야 하는 이유가 이것입니다.
```

##### 저장

반대로 저장은 {py:func}`plgpu.async_store_tmem <jax.pallas.mosaic_gpu.async_store_tmem>`으로 수행하고 {py:func}`plgpu.commit_tmem <jax.pallas.mosaic_gpu.commit_tmem>`으로 완료를 기다립니다:

```python
plgpu.async_store_tmem(tmem_ref, smem_ref[...])
plgpu.commit_tmem()
smem_ref2[...] = plgpu.async_load_tmem(tmem_ref)  # 이제 tmem_ref에서 안전하게 읽을 수 있습니다
```

#### `A`와 `B` 피연산자 준비하기

`A`와 `B`는 공유 메모리로 전달하기를 권장합니다. 이 경우 [올바른 타일링 변환과 스위즐링 변환을 지정해야 합니다](#memory-space-a-b-mma). `A` 피연산자는 TMEM 참조로도 전달할 수 있지만, 반드시 패킹되어 있어야 합니다.

#### 연산 발행하기

지원되는 **비집합**(non-collective) MMA 형태의 조건은 다음과 같습니다:
* `M`은 64 또는 128이어야 합니다
* `N`은 8로 나누어떨어지고 512보다 크지 않아야 합니다
* `K`는 `8 * swizzle`을 원소 타입의 비트 폭으로 나눈 값의 배수여야 합니다

지원되는 [**집합** MMA](#collective-mma) 형태의 조건은 다음과 같습니다:
* `M`은 128 또는 256이어야 합니다(블록당 그 절반)
* `N`은 8로 나누어떨어지고 256보다 크지 않아야 합니다(각 블록에서는 128보다 크지 않아야 합니다)
* `K`는 `8 * swizzle`을 원소 타입의 비트 폭으로 나눈 값의 배수여야 합니다

현재 지원되는 부동소수점 데이터 타입은 `jnp.bfloat16`, `jnp.float16`, `jnp.float8_e5m2`, `jnp.float8_e4m3fn`입니다. 누적기는 `jnp.float32` 또는 `jnp.float16`일 수 있습니다. 단, `jnp.bfloat16`의 경우에는 `jnp.float32`여야 합니다.

현재 지원되는 정수 데이터 타입은 `jnp.int32` 누적기를 사용하는 `jnp.int8`뿐입니다.

```{note}
자체 벤치마크에 따른 경험적인 성능 지침은 다음과 같습니다:

* 비집합 MMA에는 항상 M=128, N >= 128을 사용해야 합니다.
  - M=64는 성능을 크게 떨어뜨립니다.
  - N=64는 성능을 눈에 띄게 떨어뜨리지만, M=64만큼 크지는 않습니다.
* 집합 MMA는 언제나 꽤 빠르지만, 비집합 MMA보다 빠르지는 않습니다.
  - 집합 MMA의 가장 큰 이점은 텐서 코어 처리량이 높아지는 데 있지 않고, SM 간에 데이터를 공유하여 커널의 산술 집약도(arithmetic intensity)를 높일 수 있다는 데 있습니다.
* 스위즐과 전치는 성능에 큰 영향을 주지 않는 것으로 보입니다.
```

#### 연산이 완료되기를 기다리기

{py:func}`plgpu.tcgen05_mma <jax.pallas.mosaic_gpu.tcgen05_mma>` 호출의 결과를 기다리려면 `Barrier`를 사용해야 합니다. 자세한 내용은 [`Barrier`](#barrier)에 대한 레퍼런스 문서, 특히 [Blackwell 관련 하위 섹션](#awaiting-tcgen05-instructions)을 읽어 보기를 권장합니다.

배리어(barrier)를 {py:func}`plgpu.tcgen05_mma <jax.pallas.mosaic_gpu.tcgen05_mma>`에 직접 전달한 경우, 그 배리어에 대한 대기가 끝나면 최종 누적기가 TMEM에 기록되었다는 뜻입니다. 예를 들면 다음과 같습니다:

```python
@functools.partial(pl.run_scoped, barrier_ref=plgpu.Barrier(orders_tensor_core=True))
def barrier_scope(barrier_ref):
  plgpu.tcgen05_mma(acc_tmem, lhs_ref, rhs_ref, barrier_ref, accumulate=False)
  plgpu.barrier_wait(barrier_ref)
  # 이제 결과를 읽을 수 있습니다.
  result = plgpu.async_load_tmem(acc_tmem)
  ...
```

{py:func}`plgpu.tcgen05_mma <jax.pallas.mosaic_gpu.tcgen05_mma>`에 배리어를 전달하지 않으면, {py:func}`plgpu.tcgen05_commit_arrive <jax.pallas.mosaic_gpu.tcgen05_commit_arrive>`를 호출해야 비로소 완료 여부가 추적됩니다:

```python
@functools.partial(pl.run_scoped, barrier_ref=plgpu.Barrier(orders_tensor_core=True))
def barrier_scope(barrier_ref):
  plgpu.tcgen05_mma(acc_tmem, lhs_ref, rhs_ref, accumulate=False)
  plgpu.tcgen05_mma(acc_tmem, lhs_ref2, rhs_ref2)
  plgpu.tcgen05_commit_arrive(barrier_ref)
  plgpu.barrier_wait(barrier_ref)
  # 이제 결과를 읽을 수 있습니다. 두 MMA가 모두 완료되었습니다.
  result = plgpu.async_load_tmem(acc_tmem)
  ...
```

(collective-mma)=
#### 집합 MMA

Blackwell 세대에는 클러스터에 속한 두 SM의 텐서 코어가 하나의 MMA 연산에 협력하는 새로운 MMA 수행 방식이 추가되었습니다. 각 SM의 `B` 피연산자는 상대 SM과 공유됩니다. `D`와 `A` 피연산자는 각 SM에 로컬이며 공유되지 않습니다.

<center><img alt="집합 MMA에서 피연산자가 분할되는 방식을 나타낸 다이어그램" src="../../_static/pallas/gpu/collective_mma.svg" style="width:60%; min-width: 600px;"></center>

즉, 형태가 M, N, K인 집합 MMA를 수행하려면 두 Pallas 스레드 각각에서 피연산자의 크기가 `A`는 `(M // 2, K)`, `B`는 `(K, N // 2)`, `D`(누적기)는 `(M // 2, N)`이어야 합니다. 두 누적기를 위아래로 쌓으면 MxNxK 행렬 곱셈을 수행한 결과가 됩니다.

`B` 피연산자를 더 쉽게 로드하려면 {py:func}`plgpu.copy_gmem_to_smem <jax.pallas.mosaic_gpu.copy_gmem_to_smem>`을 `collective_axes` 및 `leader_tracked=plgpu.CopyPartition.PARTITIONED(axis)`와 함께 사용하면 됩니다. 이렇게 하면 집합 축을 따라 있는 두 Pallas 스레드가 같은 슬라이스를 로드하되 각각 그 절반만 받는다는 것을 나타냅니다. `collective_axes`만 사용하는 복사와 달리 (각 스레드가 서로 다른 데이터 슬라이스를 로드하므로) TMA 멀티캐스트를 활용하지는 않지만, 인덱싱 로직을 조금 단순하게 만들 수 있습니다.

```python
plgpu.copy_gmem_to_smem(
    b_gmem,  # [K, N]
    b_smem,  # [K, N // 2]
    b_tma_barrier,
    collective_axes="x",
    leader_tracked=plgpu.CopyPartition.PARTITIONED(1),
)
```

## `core_map` 사용하기

{py:func}`pl.pallas_call <jax.pallas.pallas_call>`은 Pallas 스레드 하나가 CUDA 블록 전체의 계산을 모두 수행할 수 있는 커널에 적합합니다. {py:func}`pl.core_map <jax.experimental.pallas.core_map>` 함수는 이 제약을 완화하여, 한 블록 안에서(예: 워프 특수화) 또는 블록 클러스터의 여러 블록에 걸쳐(예: 멀티캐스트 TMA 활용) 여러 스레드를 사용할 수 있게 합니다.

### {py:func}`pl.pallas_call <jax.pallas.pallas_call>`을 {py:func}`pl.core_map <jax.experimental.pallas.core_map>` 또는 {py:func}`plgpu.kernel <jax.pallas.mosaic_gpu.kernel>`로 대체하기

배열을 1씩 증가시키는 간단한 Pallas 커널부터 시작하겠습니다:

```python
@functools.partial(
  pl.pallas_call,
  grid=(2,),
  in_specs=[pl.BlockSpec(block_shape=(128,), index_map=lambda i: (i,))],
  out_specs=pl.BlockSpec(block_shape=(128,), index_map=lambda i: (i,)),
  out_shape=jax.ShapeDtypeStruct((256,), jnp.float32), # 전체 출력 형태
)
def run_kernel(x_ref, y_ref):
  # x_ref와 y_ref는 SMEM에 있습니다!
  y_ref[...] = x_ref[...] + 1

x = jnp.arange(256, dtype=jnp.float32)
y = run_kernel(x)
np.testing.assert_array_equal(y, x + 1)
```

{py:func}`pl.core_map <jax.experimental.pallas.core_map>`을 사용해 비슷한 커널을 작성할 수 있습니다. 한 가지 큰 차이는 {py:func}`pl.pallas_call <jax.pallas.pallas_call>`과 달리 GMEM<->SMEM 복사가 자동으로 삽입되지 않는다는 점입니다. 복사가 필요하면 직접 삽입하거나 {py:func}`plgpu.emit_pipeline <jax.pallas.mosaic_gpu.emit_pipeline>` 헬퍼를 사용하면 됩니다. [소프트웨어 파이프라이닝 가이드](./pipelining.md)를 읽어 보기를 권장합니다.

```python
@pl.run_state
def run_kernel(refs):
  x_ref, y_ref = refs
  # 여기는 아직 커널 안이 아닙니다! pl.run_state는 단지 JAX의 불변
  # 배열을 가변 GMEM(SMEM이 아닙니다!) 참조로 바꿀 뿐입니다.

  # 메시를 정의합니다: "x"라는 축 하나에 CUDA 블록 2개
  mesh = plgpu.Mesh(grid=(2,), grid_names=("x",))

  @pl.core_map(mesh)  # core_map이 본문을 실행합니다
  def kernel_body():
    # pl.core_map 스코프에 들어오면 커널 본문 안에 있게 됩니다.
    block_slice = pl.ds(jax.lax.axis_index("x") * 128, 128)
    y_ref[block_slice] = x_ref[block_slice] + 1

x = jnp.arange(256, dtype=jnp.float32)
y_init = jnp.zeros_like(x)
_, y = run_kernel((x, y_init))
np.testing.assert_array_equal(y, x + 1)
```

{py:func}`pl.core_map <jax.experimental.pallas.core_map>`은 강력한 API이지만 상당히 저수준이기도 하며, 거의 항상 {py:func}`pl.run_state <jax.pallas.run_state>`(JAX 배열을 ref로 만들기 위해) 또는 {py:func}`pl.run_scoped <jax.pallas.run_scoped>`(스크래치 ref를 할당하기 위해) 아래에서 사용합니다. 그래서 편의 API인 {py:func}`plgpu.kernel <jax.pallas.mosaic_gpu.kernel>`도 제공합니다:

```python
@functools.partial(
    plgpu.kernel,
    out_shape=jax.ShapeDtypeStruct((256,), jnp.float32),
    grid=(2,),
    grid_names=("x",),
)
def run_kernel(x_ref, y_ref):
  # x_ref와 y_ref는 GMEM에 있습니다!
  block_slice = pl.ds(jax.lax.axis_index("x") * 128, 128)
  y_ref[block_slice] = x_ref[block_slice] + 1

x = jnp.arange(256, dtype=jnp.float32)
y = run_kernel(x)  # pl.core_map에서처럼 출력을 미리 할당할 필요가 없습니다.
np.testing.assert_array_equal(y, x + 1)
```

```{note}
{py:func}`pl.core_map <jax.experimental.pallas.core_map>`과 함께 사용하는 {py:class}`plgpu.Mesh <jax.pallas.mosaic_gpu.Mesh>`는 *단일 GPU 안에서* 계산의 토폴로지를 정의하며, CUDA 블록들(`grid`), 블록 안의 Pallas 스레드들(`num_threads`), 그리고 필요하면 CUDA 블록 클러스터들(`cluster`)에 작업을 어떻게 분배할지 지정합니다. 이는 {py:class}`jax.sharding.Mesh <jax.sharding.Mesh>`가 JAX에서 *여러 장치에 걸친* 분산 계산의 토폴로지를 정의하는 것과 비슷합니다. 둘 다 정의된 토폴로지에 걸쳐 실행되는 SPMD 프로그램을 다룹니다. 또한 JAX의 집합 연산(`psum`, `all_gather` 등)이 JAX `Mesh`의 장치들에 걸쳐 동작하는 것과 비슷하게, Pallas 스레드와 클러스터에 걸쳐 "집합 연산(collective)"을 실행할 수 있습니다(예: {py:class}`plgpu.ClusterBarrier <jax.pallas.mosaic_gpu.ClusterBarrier>`나 집합 비동기 복사 사용). 둘 다 이름 있는 축을 사용하며, `jax.lax.axis_index(axis_name)`으로 스레드나 블록의 좌표를 얻을 수 있습니다.
```

### CUDA 블록마다 여러 Pallas 스레드 사용하기

아래는 한 블록 안의 두 Pallas 스레드가 배리어로 동기화하고 SMEM을 통해 데이터까지 교환하는 예제입니다.

```python
x = jnp.arange(128, dtype=jnp.float32)

@functools.partial(
    plgpu.kernel,
    out_shape=x,
    scratch_shapes=dict(
        smem_ref=plgpu.SMEM(x.shape, x.dtype),
        barrier_ref=plgpu.Barrier(),
    ),
    num_threads=2,
    thread_name="pallas_thread",
)
def run_kernel(x_ref, y_ref, smem_ref, barrier_ref):
  thread_id = jax.lax.axis_index("pallas_thread")

  @pl.when(thread_id == 0)
  def producer_thread():
    smem_ref[...] = x_ref[...] + 1
    plgpu.barrier_arrive(barrier_ref)  # 소비자 스레드에 신호를 보냅니다

  @pl.when(thread_id == 1)
  def consumer_thread():
    plgpu.barrier_wait(barrier_ref)  # 생산자 스레드를 기다립니다
    out_ref[...] = smem_ref[...] + 1

y = run_kernel(x)  # 이제 입력을 미리 할당할 필요가 없습니다.
np.testing.assert_array_equal(y, x + 2)
```

이 예제는 단순하지만, 더 복잡한 예제는 [동기화 섹션](#cross-thread-synchronization)에서 볼 수 있습니다.

최신 플래시 어텐션 변형이나 핑퐁 행렬 곱셈 같은 고성능 커널에서는 여러 스레드를 자주 사용합니다. 두 경우 모두 프로그램에 계산 스레드가 2개 있으며, 실행 충돌이 없도록 SM의 ALU와 텐서 코어를 번갈아 사용합니다.

또 다른 일반적인 기법은 Pallas 스레드 하나를 할당하여, 다른 스레드가 소비할 데이터의 비동기 복사를 스케줄링하는 일만 전담시키는 것입니다. 이 방식을 처음부터 구현하기는 복잡할 수 있으므로 편리한 헬퍼 API인 {py:func}`plgpu.emit_pipeline_warp_specialized <jax.pallas.mosaic_gpu.emit_pipeline_warp_specialized>`를 제공합니다.

### CUDA 블록 클러스터 사용하기

아래 커널은 CUDA 블록 2개로 이루어진 클러스터 하나를 실행하고, TMA 멀티캐스트 기능을 사용해 GMEM에서 두 블록의 SMEM으로 집합 복사를 수행합니다. 프로그램이 유효하려면 집합 복사에 참여하는 모든 블록이 정확히 같은 복사를 스케줄링해야 합니다.

```python
@functools.partial(
    plgpu.kernel,
    out_shape=jax.ShapeDtypeStruct((2, 128), jnp.float32),
    scratch_shapes=dict(
        smem_ref=plgpu.SMEM((128,), jnp.float32),
        barrier_ref=plgpu.Barrier(),
    ),
    cluster=(2,),
    cluster_names=("cluster",),
)
def run_kernel(x_ref, y_ref, smem_ref, barrier_ref):
  # collective_axes를 지정하면 TMA 멀티캐스트가 자동으로 활성화됩니다.
  plgpu.copy_gmem_to_smem(x_ref, smem_ref, barrier_ref, collective_axes="cluster")
  plgpu.barrier_wait(barrier_ref)
  plgpu.copy_smem_to_gmem(smem_ref, o_ref.at[jax.lax.axis_index("cluster")])
  plgpu.wait_smem_to_gmem(0)

x = jnp.arange(128, dtype=jnp.float32)
y = run_kernel(x)
# 각 블록은 같은 데이터를 받아 기록합니다.
np.testing.assert_array_equal(y, jnp.stack([x, x], axis=0))
```

### {py:func}`pl.run_scoped <jax.pallas.run_scoped>`에서의 집합 할당

여러 Pallas 스레드(즉, {py:class}`plgpu.Mesh <jax.pallas.mosaic_gpu.Mesh>`에서 `num_threads > 1`)로 {py:func}`pl.core_map <jax.experimental.pallas.core_map>`을 사용할 때, {py:func}`pl.run_scoped <jax.pallas.run_scoped>`를 통한 할당(SMEM 또는 Barrier)은 *모든 스레드가 집합적으로* 수행해야 합니다. 이는 {py:func}`pl.run_scoped <jax.pallas.run_scoped>`에 `collective_axis` 인자를 지정하여 나타내며, 두 가지 효과가 있습니다:
1. 모든 스레드가 같은 할당을 호출한다고 약속합니다.
2. 모든 스레드가 정확히 같은 할당을 받습니다.

collective_axes를 지정하지 않거나 여기에 Pallas 스레드 축이 포함되지 않으면, 각 스레드가 스크래치 변수의 전용 사본을 갖게 됩니다. 이는 보통 원하는 동작이 아니며 현재 지원되지 않습니다.

### {py:func}`pl.get_global <jax.pallas.get_global>`을 사용한 전역(그리드 전체) 할당

때로는 모든 병렬 프로그램 인스턴스가 공유할 수 있도록 [세마포어(semaphore)](#semaphore)를 할당하는 것이 유용합니다. 예를 들어 병렬 인스턴스의 수가 충분히 적어서 커널이 지속형(persistent)인 경우가 그렇습니다. 이런 할당은 {py:func}`pl.get_global <jax.pallas.get_global>`로 할 수 있습니다:

```python
def body(out_ref):
  sem_ref = pl.get_global(plgpu.SemaphoreType.REGULAR)
  block_id = lax.axis_index("x")
  @pl.when(block_id == 0)
  def _():
    pl.semaphore_signal(sem_ref)  # 블록 0이 신호를 보냅니다
  @pl.when(block_id == 1)
  def _():
    pl.semaphore_wait(sem_ref)  # 블록 1이 기다립니다
    out_ref[...] = jnp.ones_like(out_ref)

out_shape = jax.ShapeDtypeStruct((128,), jnp.float32)
plgpu.kernel(body, out_shape=out_shape, grid=(2,), grid_names=("x",))()
```

## 동기화 구조와 프리미티브

이 섹션에서는 스레드 간 동기화에 사용하는 가장 중요한 함수와 데이터 구조, 그리고 일부 비동기 연산을 살펴봅니다.

(commit-smem)=
### `commit_smem`

참조에 대한 일반적인 읽기/쓰기는 순차적인 프로그램 순서와 일관된 값을 만든다고 보장됩니다. 예를 들어 다음 프로그램에서 `value`는 `value2`와 같다고 보장됩니다.
```python
ref[...] = value
value2 = ref[...]
```

하지만 이 보장은 비동기 복사나 MMA 연산 같은 비동기 프리미티브에는 적용되지 않습니다. SMEM에 쓴 내용이 이런 프리미티브에 보이게 하려면 {py:func}`plgpu.commit_smem <jax.pallas.mosaic_gpu.commit_smem>` 함수를 사용해 명시적으로 동기화해야 합니다.

예를 들면 다음과 같습니다:
```python
smem_ref[...] = value
plgpu.commit_smem()
plgpu.copy_smem_to_gmem(smem_ref, ...)
```
또는:
```python
smem_ref[...] = value
plgpu.commit_smem()
plgpu.wgmma(smem_ref, ...)
```

반대 방향에도 이 명시적 동기화가 필요합니다. 예를 들면 다음과 같습니다:
```python
v = plgpu.load(smem_ref)
plgpu.commit_smem()
plgpu.copy_gmem_to_smem(..., smem_ref, ...)
```

이 함수를 호출하지 않으면 비동기 하드웨어 유닛이 SMEM에서 오래된 데이터를 읽어 미묘한 데이터 경쟁이 발생할 가능성이 큽니다. 아쉽게도 이 함수는 비용이 비교적 크므로, 꼭 필요한 최소한의 위치에만 삽입하는 일은 사용자인 여러분에게 맡깁니다.

(barrier)=
### `Barrier`

이것은 본질적으로 PTX `mbarrier` 타입의 배열을 얇게 감싼 래퍼이며, 참조로 전달됩니다. 배리어를 다루는 모든 함수는 배리어 인자를 하나만 받으므로, 참조에 배리어가 여러 개 들어 있으면 `barriers.at[index]`로 그중 하나를 명시적으로 꺼내야 합니다. `Barrier`는 항상 SMEM에 할당되므로 오버헤드가 비교적 낮습니다. 각 {py:class}`plgpu.Barrier <jax.pallas.mosaic_gpu.Barrier>`는 정해진 횟수의 "도착(arrival)"(기본값 1) 후에 완료되도록 설정할 수 있습니다.

배리어가 완료될 때까지 스레드를 블록하려면 다음 함수를 사용합니다:
```python
plgpu.barrier_wait(barrier)
```

```{warning}
중간에 {py:func}`plgpu.barrier_wait <jax.pallas.mosaic_gpu.barrier_wait>` 호출 없이 배리어 완료가 두 번 일어나는 일이 불가능하도록 동기화 방식을 설계하는 것이 매우 중요합니다. 예를 들어 {py:class}`plgpu.Barrier <jax.pallas.mosaic_gpu.Barrier>`로 생산자/소비자 스레드 두 개를 동기화한다면, 양방향으로 배리어 동기화를 수행하여 "백프레셔(backpressure)"를 도입해야 합니다. 그래야 다른 스레드가 기다릴 기회를 얻기 전에 한 스레드가 두 번 도착하는 일을 막을 수 있습니다. 이를 지키지 않으면 데이터 구조가 손상되고 (CUDA 런타임 오류를 포함한) 뜻밖의 실패가 발생할 수 있습니다. 스레드 두 개를 사용하는 유효한 프로그램의 예는 아래를 참고하세요.
```

```{warning}
또 하나의 중요한 제약은 배리어의 수명 전체에 걸쳐 배리어 완료 횟수와 배리어 대기 횟수가 같아야 한다는 것입니다. 기다리지 않은 완료가 남아 있는 상태에서 배리어의 스코프 할당을 끝내는 것은 허용되지 않습니다. 그런 상태로 남겨 두면 컴파일러가 배리어를 재사용할 때 이후 단계에서 문제가 생길 수 있습니다.
```

```{warning}
마지막으로, {py:class}`plgpu.Barrier <jax.pallas.mosaic_gpu.Barrier>`를 한 번이라도 기다리는 스레드는 그 배리어에 대한 모든 `wait` 연산에 참여하도록 하는 것이 매우 중요합니다. 예를 들어 한 스레드는 배리어의 완료를 하나 걸러 하나씩 기다리고 다른 스레드는 나머지 완료를 기다리는 방식은 허용되지 않습니다. 그렇게 하면 교착 상태(deadlock)에 빠집니다. 정리하면, 어떤 스레드에서 {py:class}`plgpu.Barrier <jax.pallas.mosaic_gpu.Barrier>`를 사용해 기다린다면 그 스레드는 해당 배리어의 모든 완료를 (대기를 통해) 빠짐없이 관찰해야 합니다.

`Barrier`에 대한 도착은 제한 없이 어디에서든 발생할 수 있다는 점에 유의하세요.
```

배리어를 완료할 수 있는 연산은 세 가지입니다:

#### 비동기 GMEM-SMEM 복사

TMA 엔진이 비동기 GMEM-SMEM 복사를 실행하는 동안에는 {py:func}`plgpu.copy_gmem_to_smem <jax.pallas.mosaic_gpu.copy_gmem_to_smem>`에 전달된 배리어에 진행 상황을 알립니다. 복사가 완료되면 배리어에서도 도착 하나가 완료됩니다.

(cross-thread-synchronization)=
#### 명시적 도착(스레드 간 동기화)

모든 스레드는 {py:func}`plgpu.barrier_arrive <jax.pallas.mosaic_gpu.barrier_arrive>`를 사용하여 배리어에 명시적으로 도착할 수 있습니다:
```python
plgpu.barrier_arrive(barrier)
```

이는 생산자/소비자 역할을 하는 두 스레드를 동기화할 때 특히 유용합니다. 이 경우 두 스레드 사이에 데이터를 전달하는 데 쓰는 "큐"의 크기와 같은 크기의 `Barrier` 배열 두 개를 할당하기를 권장합니다. 예를 들어 한 스레드가 배열의 타일을 SMEM에 계속 쓰고 다른 스레드가 이를 읽는다고 가정해 보겠습니다. 두 스레드가 더 비동기적으로 움직일 수 있도록 SMEM 영역을 삼중 버퍼링합니다:

```python
tid = jax.lax.axis_index("thread")
assert queue.shape == (buffering, *item_shape)
assert produced.shape == consumed.shape == (buffering,)

def thread0_body(i, _):
  slot = jax.lax.rem(i, buffering)
  @pl.when(i >= buffering)
  def _await_consumed():
    plgpu.barrier_wait(consumed.at[slot])  # 값을 덮어쓰기 전에 소비되기를 기다립니다
  # 방법 1: 다음 값을 계산합니다
  queue[slot] = produce()
  plgpu.barrier_arrive(produced.at[slot])  # 값이 준비되었다는 신호를 보냅니다
  # 방법 2: async_copy로 값을 생산합니다
  # plgpu.copy_gmem_to_smem(..., queue.at[slot], barrier=produced.at[slot])
pl.when(tid == 0)(lambda: jax.lax.fori_loop(0, steps, thread0_body, None))

def thread1_body(i, _):
  slot = jax.lax.rem(i, buffering)
  plgpu.barrier_wait(produced.at[slot])  # 값이 준비되기를 기다립니다
  consume(queue[slot])  # 로드하고 계산합니다
  plgpu.barrier_arrive(consumed.at[slot])  # 값을 소비했다는 신호를 보냅니다
pl.when(tid == 1)(lambda: jax.lax.fori_loop(0, steps, thread1_body, None))
```

(awaiting-tcgen05-instructions)=
#### `tcgen05` 텐서 코어 명령어 기다리기

시작하기 전에 중요한 주의 사항이 있습니다:

```{warning}
Blackwell 세대 GPU에서 {py:class}`plgpu.Barrier <jax.pallas.mosaic_gpu.Barrier>` 연산은 기본적으로 텐서 코어 연산에 대해 완화된(relaxed) 의미론을 가집니다. 즉, 기본적으로 컴파일러는 텐서 코어와 관련된 모든 연산(TMEM 연산 포함)을 *배리어 신호 뒤로* 옮길 수 있습니다. 마찬가지로 텐서 코어와 관련된 모든 연산을 *배리어 대기 앞으로* 옮길 수도 있습니다.

텐서 코어 연산이 완료되었음을 다른 스레드에 알리는 데 {py:class}`plgpu.Barrier <jax.pallas.mosaic_gpu.Barrier>`를 사용하려면 `orders_tensor_core=True`로 배리어를 할당하세요. 이 인자를 지정하면 위에서 언급한 문제가 되는 재정렬을 막는 데 필요한 명령어가 삽입됩니다.
```

이전 GPU와 달리, Blackwell 세대 텐서 코어 명령어의 완료를 관찰하는 유일한 방법은 {py:func}`plgpu.tcgen05_mma <jax.pallas.mosaic_gpu.tcgen05_mma>` 함수에 {py:class}`plgpu.Barrier <jax.pallas.mosaic_gpu.Barrier>` 참조를 전달하는 것입니다. MMA가 완료되면 텐서 코어가 배리어에 도착합니다.

이렇게 사용하는 {py:class}`plgpu.Barrier <jax.pallas.mosaic_gpu.Barrier>`는 텐서 코어 연산과 동기화하는 데 쓰이므로, `orders_tensor_core=True`로 생성해야 한다는 점에 유의하세요.

```python
@functools.partial(pl.run_scoped, barrier_ref=plgpu.Barrier(orders_tensor_core=True))
def barrier_scope(barrier_ref):
  plgpu.tcgen05_mma(acc_tmem, lhs_ref, rhs_ref, barrier_ref, accumulate=False)
  plgpu.barrier_wait(barrier_ref)
  # 이제 결과를 읽을 수 있습니다
  result = plgpu.async_load_tmem(acc_tmem)
  ...
```

### `ClusterBarrier`

{py:class}`plgpu.ClusterBarrier <jax.pallas.mosaic_gpu.ClusterBarrier>`는 {py:class}`plgpu.Barrier <jax.pallas.mosaic_gpu.Barrier>`와 매우 비슷하지만, 한 블록 안의 스레드들이 아니라 블록 클러스터에 걸쳐 동기화하는 데 사용합니다. 클러스터의 블록들이 공유 자원을 함께 사용할 때는 항상 필요합니다. 아래에서는 정확성을 보장하기 위해 {py:class}`plgpu.ClusterBarrier <jax.pallas.mosaic_gpu.ClusterBarrier>`가 필요한 비교적 흔한 경우를 몇 가지 설명합니다.

#### 집합 비동기 복사에 SMEM 재사용하기

다음 예제에서 {py:class}`plgpu.ClusterBarrier <jax.pallas.mosaic_gpu.ClusterBarrier>`는 `x_smem`을 덮어쓰기 전에 두 블록 모두 그 사용을 마쳤음을 보장합니다. 이 배리어가 없으면 한 블록이 앞서 나가, 다른 블록이 다 읽기도 전에 집합 복사에 들어가 `x_smem`을 덮어쓰기 시작할 수 있습니다.

```python
def collective_smem_reuse(x_gmem, x_gmem2, y_gmem, x_smem, local_barrier, cluster_barrier):
  plgpu.copy_gmem_to_smem(x_gmem, x_smem, local_barrier, collective_axes="cluster")
  plgpu.barrier_wait(local_barrier)  # 로컬 대기가 끝나면 x_smem을 사용할 수 있습니다
  y_gmem[0] = x_smem[...]
  plgpu.barrier_arrive(cluster_barrier)
  plgpu.barrier_wait(cluster_barrier)  # x_smem은 클러스터 배리어가 완료된 후에만 재사용할 수 있습니다
  plgpu.copy_gmem_to_smem(x_gmem2, x_smem, local_barrier, collective_axes="cluster")
  plgpu.barrier_wait(local_barrier)  # 로컬 대기가 끝나면 x_smem을 사용할 수 있습니다
  y_gmem[1] = x_smem[...]
```

#### Blackwell에서 집합 MMA에 TMEM 재사용하기

이 예제는 앞의 예제와 매우 비슷하게 동작하지만, 이번에는 TMEM이 공유 자원입니다. 한 블록이 두 블록 모두를 위해 집합 MMA를 발행하지만, 다른 집합 MMA에 TMEM을 재사용하려면 그 전에 두 블록 모두 TMEM 읽기를 안전하게 완료해야 합니다.

```python
def collective_tmem_reuse(acc_tmem, lhs_ref, rhs_ref, mma_barrier, cluster_barrier):
  leader_block = lax.axis_index("cluster") == 0
  @pl.when(leader_block)
  def _do_mma():
    plgpu.tcgen05_mma(
        acc_tmem, lhs_ref.at[0], rhs_ref.at[0], mma_barrier,
        accumulate=False, collective_axis="x",
    )
  plgpu.barrier_wait(mma_barrier)
  do_something(plgpu.async_load_tmem(acc_tmem))
  plgpu.wait_load_tmem()  # 로드가 완료되었는지 확인합니다.
  plgpu.barrier_arrive(cluster_barrier)
  plgpu.barrier_wait(cluster_barrier)  # acc_tmem은 클러스터 배리어가 완료된 후에만 재사용할 수 있습니다
  @pl.when(leader_block)
  def _do_mma():
    plgpu.tcgen05_mma(
        acc_tmem, lhs_ref.at[1], rhs_ref.at[1], mma_barrier,
        accumulate=False, collective_axis="x",
    )
  ...
```

### `Semaphore`

{py:class}`plgpu.SemaphoreType <jax.pallas.mosaic_gpu.SemaphoreType>`(세마포어라고도 부릅니다)은 강력한 동기화 구조로, 주로 서로 다른 장치에서 실행 중일 수도 있는 여러 블록에 걸쳐 동기화할 때 사용합니다. 한 블록 안의 스레드 간 동기화에는 {py:class}`plgpu.Barrier <jax.pallas.mosaic_gpu.Barrier>`를, 클러스터 동기화에는 {py:class}`plgpu.ClusterBarrier <jax.pallas.mosaic_gpu.ClusterBarrier>`를 사용하는 편이 좋습니다. {py:class}`plgpu.SemaphoreType <jax.pallas.mosaic_gpu.SemaphoreType>`은 GMEM에 위치한 32비트 원자적 카운터로 구현되며 다음 연산을 지원합니다:

* {py:func}`pl.semaphore_signal <jax.pallas.semaphore_signal>`: 세마포어를 원자적으로 증가시킵니다. 신호를 보내기 전에 스레드가 수행한 모든 효과(NVLINK를 통한 원격 메모리 읽기나 쓰기 포함)는 신호가 대상 장치에 보이기 전에 완료된다고 보장됩니다.
* {py:func}`pl.semaphore_wait <jax.pallas.semaphore_wait>`: 세마포어가 *적어도* 원하는 값에 도달할 때까지 스레드를 블록합니다. 그 값에 도달하면 세마포어 값을 원자적으로 감소시키고 스레드를 깨웁니다. 선택적으로 `decrement=False`로 호출할 수 있는데, 이 경우 값이 요청한 값 이상이 되는 즉시 스레드를 깨우지만 세마포어의 값은 감소시키지 않습니다. 감소시키지 않는 버전이 조금 더 효율적입니다.

다음은 두 장치 사이에서 작은 샤드 두 개를 교환하는 간단한 예제 커널입니다:

```python
def exchange_shards(x_ref, y_ref, done_sem):
  other_dev_id = 1 - lax.axis_index("x")  # 장치가 두 개라고 가정합니다
  neighbor_ref = plgpu.remote_ref(y_ref, other_dev_id)
  neighbor_ref[...] = x_ref[...]  # NVLINK를 통해 씁니다
  pl.semaphore_signal(done_sem, device_id=other_dev_id)  # 쓰기가 완료되었다는 신호를 보냅니다
  pl.semaphore_wait(done_sem)  # 다른 장치가 이쪽 메모리에 쓰기를 마칠 때까지 기다립니다

mesh = jax.make_mesh((2,), ("x",))
y = jax.jit(
    jax.shard_map(
      lambda x: plgpu.kernel(exchange_shards, out_shape=x,
                             scratch_shapes=[plgpu.SemaphoreType.REGULAR])(x),
      mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False,
    )
)(x)
```

## 클러스터 실행 제어(cluster launch control)

[클러스터 실행 제어](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_cluster_launch_control.html#blackwell-cluster-launch-control)는 Blackwell GPU(SM100A+)에 도입된 기능으로, CUDA 그리드의 작업 훔치기(work stealing), 즉 동적 스케줄링을 가능하게 합니다. 이 기능을 사용하면 자신의 작업을 마친 SM(또는 SM 클러스터)이 다른 SM에서 실행될 예정이던 블록의 실행을 취소하고 그 작업을 직접 수행할 수 있습니다. 결과적으로 SM 간의 부하 분산이 개선되며, 커널이 끝나 가는 시점에서 GPU 활용도가 더 좋아집니다. Mosaic GPU는 저수준 클러스터 실행 제어 명령과, 구현 세부 사항 대부분을 추상화하는 헬퍼 API를 모두 제공합니다.

### 클러스터 실행 제어 API 직접 사용하기

Mosaic GPU는 저수준 클러스터 실행 제어 API를 두 함수로 직접 제공합니다: {py:func}`plgpu.try_cluster_cancel <jax.pallas.mosaic_gpu.try_cluster_cancel>`과 {py:func}`plgpu.query_cluster_cancel <jax.pallas.mosaic_gpu.query_cluster_cancel>`. `try_cluster_cancel`은 비동기 연산으로, 사용 가능한 블록의 실행 취소를 원자적으로 시도하고 그 결과를 Ref에 저장합니다. 결과 Ref는 `plgpu.TryClusterCancelResult()`로 할당한 스크래치 Ref여야 합니다(내부적으로는 16바이트 SMEM Ref입니다). `query_cluster_cancel`은 이 결과를 읽어 두 값을 반환합니다. 하나는 요청한 그리드 축들의 인덱스를 담은 튜플이고, 다른 하나는 취소가 성공했는지 나타내는 불리언입니다. `query_cluster_cancel`이 성공하지 않았다면 그리드 인덱스 결과는 정의되지 않은 값이므로 사용하면 안 됩니다.

클러스터와 함께 사용하면 같은 클러스터의 모든 블록이 `query_cluster_cancel`에서 같은 결과를 받습니다.

다음 예제는 커널에서 이 함수들을 호출하는 방법을 보여 줍니다:
```python
@functools.partial(
    plgpu.kernel,
    grid=grid,
    grid_names=grid_names,
    scratch_shapes=dict(
        result_ref=plgpu.TryCancelResultRef(),
        barrier_ref=plgpu.Barrier()
    )
)
def kernel(result_ref, barrier_ref):
  plgpu.try_cluster_cancel(result_ref, barrier_ref)
  # ... 작업 수행
  plgpu.barrier_wait(barrier_ref)
  grid_idxs, success = plgpu.query_cluster_cancel(result_ref, grid_names)
```
```{warning}
클러스터 전체의 모든 스레드에서 올바르게 동기화하는 것이 중요합니다. 여러 블록을 취소하는 대부분의 경우, 경쟁 상태가 발생하지 않도록 결과와 배리어를 이중 버퍼링해야 할 수 있습니다. 이런 이유로 {py:func}`plgpu.dynamic_scheduling_loop <jax.pallas.mosaic_gpu.dynamic_scheduling_loop>` 헬퍼 함수를 사용하기를 권장합니다.
```

### `plgpu.dynamic_scheduling_loop` 헬퍼 사용하기

동적 작업 스케줄링을 사용할 때의 일반적인 패턴은 남은 작업이 없을 때까지 커널 본문 안에서 작업을 계속 폴링(polling)하며 실행한 다음 커널을 종료하는 것입니다. {py:func}`plgpu.dynamic_scheduling_loop <jax.pallas.mosaic_gpu.dynamic_scheduling_loop>` 헬퍼 함수는 정확히 이 패턴을 구현합니다.

```python
@plgpu.dynamic_scheduling_loop(
  grid_names=grid_names,
  thread_axis=thread_name  # 커널에서 여러 스레드를 사용할 때 필요합니다.
)
def body(loop_info):
  grid_indices = loop_info.index
  # ... 작업 수행
```

이 패턴을 사용할 때는 수행할 논리적 작업량과 같은 크기의 그리드로 커널을 인스턴스화해야 합니다(그리드를 코어 수로 설정하는 지속형 커널과는 다릅니다). 이 루프를 실행하는 각 코어는 사용 가능한 다음 작업 블록을 계속 조회하며, 전체 그리드가 스케줄링되면 루프가 종료됩니다. 본문 함수의 시그니처는 (일반적인 지속형 커널에 사용하는) {py:func}`plgpu.nd_loop <jax.pallas.mosaic_gpu.nd_loop>`에서 쓰는 것과 같습니다. 반복 정보를 담은 `loop_info` 데이터클래스를 받으며, 선택적으로 캐리(carry) 값도 지원합니다.

## 비동기 복사

최신 GPU는 레지스터를 거치지 않고 GMEM과 SMEM 사이에서 데이터를 직접, 비동기적으로 복사할 수 있습니다. Hopper 세대부터는 Tensor Memory Accelerator(TMA)라는 특수 하드웨어 유닛에 복사를 맡길 수도 있으며, Mosaic은 이 유닛을 사용해 비동기 복사를 구현합니다.

### GMEM에서 SMEM으로의 복사

GMEM에서 SMEM으로의 비동기 복사를 스케줄링하려면 {py:func}`plgpu.copy_gmem_to_smem <jax.pallas.mosaic_gpu.copy_gmem_to_smem>`을 사용합니다. 이 함수는 원본 ref, 대상 ref, `Barrier`의 세 피연산자를 받습니다. 복사가 완료되면 마치 백그라운드 스레드가 `plgpu.barrier_arrive(barrier)`를 호출한 것처럼 배리어에서 도착 하나가 관찰됩니다:

```python
def body(in_gmem_ref, out_gmem_ref, smem_ref, barrier):
  plgpu.copy_gmem_to_smem(in_gmem_ref, smem_ref, barrier)
  plgpu.barrier_wait(barrier)
  ...

plgpu.kernel(
  body,
  out_shape=...,
  scratch_shapes=[plgpu.SMEM(x.shape, x.dtype), plgpu.Barrier()],
)
```

배리어 하나로 여러 복사를 동기화할 수도 있지만, 이때는 더 큰 `arrival_count`로 배리어를 할당해야 합니다:

```python
def body(in_gmem_ref, in_gmem_ref2, out_gmem_ref, smem_ref, smem_ref2, barrier):
  plgpu.copy_gmem_to_smem(in_gmem_ref, smem_ref, barrier)
  plgpu.copy_gmem_to_smem(in_gmem_ref2, smem_ref2, barrier)
  plgpu.barrier_wait(barrier)  # 두 복사를 모두 기다립니다
  ...

plgpu.kernel(
  body,
  out_shape=...,
  # 도착 횟수를 2로 하여 배리어를 할당합니다.
  scratch_shapes=[plgpu.SMEM(x.shape, x.dtype), plgpu.Barrier(num_arrivals=2)],
)
```

#### 집합 복사

블록 클러스터를 사용할 때는 비동기 전송에 *멀티캐스트*(multicast) 옵션이 제공됩니다. 즉, 클러스터의 여러 블록이 같은 입력을 집합적으로 로드할 수 있습니다. 이 옵션은 제한된 HBM 대역폭을 더 잘 공유하게 해 주므로, 어떤 의미에서는 참여하는 모든 블록에 L2 적중이 보장되는 것으로 볼 수 있습니다.

```{warning}
집합 복사를 사용할 때 프로그램이 유효하려면, 지정한 클러스터 축에 있는 모든 블록이 같은 집합 복사를 발행해야 합니다. 일부 블록에서만 발행하고 나머지에서는 발행하지 않는 것은 허용되지 않으며, 그렇게 하면 정의되지 않은 동작(대부분 교착 상태)이 발생합니다.
```

```{warning}
집합 복사를 사용할 때는 SMEM 버퍼 재사용에 각별히 주의해야 합니다. 클러스터의 블록들이 버퍼 사용을 마치는 시점은 서로 다를 수 있지만, 다음 집합 복사를 가장 먼저 발행한 블록이 다른 블록이 아직 사용 중인 데이터를 덮어쓸 수 있기 때문입니다. 이를 안전하게 처리하는 예제는 [`ClusterBarrier` 섹션](#clusterbarrier)을 참고하세요.
```

```python
def body(in_gmem_ref, in_gmem_ref2, out_gmem_ref, smem_ref, smem_ref2, barrier):
  block_id = lax.axis_index("cluster")
  # 클러스터의 두 블록이 같은 데이터를 smem_ref에 로드하므로
  # 여기서는 집합 복사를 사용할 수 있습니다.
  plgpu.copy_gmem_to_smem(in_gmem_ref, smem_ref, barrier, collective_axes="cluster")
  # 클러스터의 각 블록이 in_gmem_ref2의 서로 다른 슬라이스를 로드하므로
  # 집합 복사를 사용할 수 없습니다.
  plgpu.copy_gmem_to_smem(in_gmem_ref2.at[block_id], smem_ref2, barrier)
  plgpu.barrier_wait(barrier)  # 두 복사를 모두 기다립니다
  ...

plgpu.kernel(
  body,
  out_shape=...,
  # 도착 횟수를 2로 하여 배리어를 할당합니다.
  scratch_shapes=[plgpu.SMEM(x.shape, x.dtype), plgpu.Barrier(num_arrivals=2)],
)
```

#### 리더 추적 집합 복사(Blackwell 전용)

Blackwell 세대에서 블록 두 개로 이루어진 클러스터의 집합 복사는 `leader_tracked` 인자를 지원합니다. 이 인자를 지정하면 복사가 완료되었을 때 첫 번째 블록("리더")의 배리어만 도착을 받습니다. 두 번째 블록의 배리어 인자는 무시되며, 두 번째 블록은 이 배리어로 전송 완료를 기다릴 수 없습니다.

다소 의외의 기능이라고 할 수 있지만, Blackwell의 집합 MMA라는 맥락에서는 납득이 됩니다. 이때 각 블록은 피연산자를 SMEM에 로드할 책임이 있지만, 전송 완료를 기다리고 MMA 명령어를 발행하는 것은 첫 번째 블록뿐입니다. 두 번째 블록은 보통 MMA의 완료를 기다리며, 이를 통해 전송이 끝나고 SMEM 데이터를 다 읽었으므로 안전하게 덮어쓸 수 있다는 사실을 알게 됩니다.

`leader_tracked` 모드는 두 가지입니다:

##### `CopyPartition.PARTITIONED(axis)`

`leader_tracked=plgpu.CopyPartition.PARTITIONED(axis)`를 지정하면, GMEM 참조는 지정한 차원에서 대상 SMEM 참조의 두 배 크기여야 합니다. 첫 번째 블록의 대상은 GMEM ref의 앞쪽 절반으로 덮어써지고, 두 번째 블록은 뒤쪽 절반을 받습니다.

그 자체만 보면 서로 다른 입력 슬라이스에 대해 비집합 복사를 두 번 수행하는 것과 같지만, 핵심적인 차이는 위에서 설명한 배리어 추적 동작에 있습니다.

```python
plgpu.copy_gmem_to_smem(
    b_gmem,  # [K, N]
    b_smem,  # [K, N // 2]
    b_tma_barrier,
    collective_axes="x",
    leader_tracked=plgpu.CopyPartition.PARTITIONED(1),
)
```

##### `CopyPartition.REPLICATED`

`leader_tracked=plgpu.CopyPartition.REPLICATED`를 지정하면 (일반 집합 복사와 마찬가지로) 두 블록이 같은 데이터를 로드하지만, 배리어 추적은 여전히 리더에서만 이루어집니다. 이는 두 블록에 복제되어야 하는 집합 MMA의 스케일(scales) 피연산자에 특히 유용합니다.

```python
plgpu.copy_gmem_to_smem(
    x_gmem,  # [K, N]
    x_smem,  # [K, N]
    tma_barrier,
    collective_axes="x",
    leader_tracked=plgpu.CopyPartition.REPLICATED,
)
```

### SMEM에서 GMEM으로의 복사

SMEM에서 GMEM으로의 비동기 복사를 스케줄링하려면 {py:func}`plgpu.copy_smem_to_gmem <jax.pallas.mosaic_gpu.copy_smem_to_gmem>`을 사용합니다. 반대 방향과 달리 이 프리미티브는 원본 참조와 대상 참조만 받습니다. 복사가 완료되기를 기다리려면 {py:func}`plgpu.wait_smem_to_gmem <jax.pallas.mosaic_gpu.wait_smem_to_gmem>`을 사용합니다.

SMEM에서 GMEM으로의 복사는 임의의 순서로 기다릴 수 없다는 점에서 동기화 방식이 조금 의외일 수 있습니다. {py:func}`plgpu.wait_smem_to_gmem <jax.pallas.mosaic_gpu.wait_smem_to_gmem>`은 가장 최근 복사 중 **기다리지 않을** 복사의 개수를 인자로 받습니다. 다시 말해, 계속 실행 중이어도 되는 SMEM에서 GMEM으로의 비동기 복사 개수입니다:

```python
def copy_out(x_smem, y_smem, x_gmem, y_gmem):
  plgpu.copy_smem_to_gmem(x_smem, x_gmem)
  plgpu.copy_smem_to_gmem(y_smem, y_gmem)
  plgpu.wait_smem_to_gmem(1, wait_read_only=True)
  # 이 시점에는 x_smem의 데이터를 다 읽었다는 것은 알지만,
  # x_gmem에 업데이트된 데이터가 들어 있는지는 아직 알 수 없습니다.
  plgpu.wait_smem_to_gmem(1)
  # 이 시점에는 x_smem -> x_gmem 복사가 끝났다는 것은 알지만,
  # y_smem -> y_gmem 복사에 대해서는 아무것도 알 수 없습니다.
  plgpu.wait_smem_to_gmem(0)
  # 이 시점에는 두 복사가 모두 완료되었음을 알 수 있습니다.
```

SMEM에서 GMEM으로의 복사는 그 복사를 발행한 스레드에서만 기다릴 수 있다는 점에 유의하세요. 발행한 복사가 없거나 모두 완료되었다면 {py:func}`plgpu.wait_smem_to_gmem <jax.pallas.mosaic_gpu.wait_smem_to_gmem>`은 즉시 반환됩니다.

#### SMEM에서 읽기만 기다리기

기다리는 방식도 선택할 수 있습니다. 복사가 GMEM에 완전히 기록될 때까지(이후의 읽기에 보이는 방식으로) 기다릴 수도 있고, 대기 함수에 `wait_read_only`를 지정하여 SMEM에서 데이터를 읽는 것만 기다릴 수도 있습니다. GMEM으로 보낸 데이터를 당장 다시 읽을 계획이 없다면, 이 방법으로 SMEM 버퍼를 더 빨리 재사용할 수 있습니다.

#### 여러 복사를 그룹으로 묶기

{py:func}`plgpu.copy_smem_to_gmem <jax.pallas.mosaic_gpu.copy_smem_to_gmem>`에 `commit_group=False`를 인자로 전달하면, {py:func}`plgpu.commit_smem_to_gmem_group <jax.pallas.mosaic_gpu.commit_smem_to_gmem_group>`을 명시적으로 호출하거나 이 인자 없이 또 다른 {py:func}`plgpu.copy_smem_to_gmem <jax.pallas.mosaic_gpu.copy_smem_to_gmem>`을 발행할 때까지 그 복사를 기다릴 수 없습니다. 마지막 커밋 이후의 모든 SMEM에서 GMEM으로의 복사는 한꺼번에 기다릴 수 있는 하나의 단위로 묶입니다:

```python
def copy_out(x_smem, y_smem, x_gmem, y_gmem):
  plgpu.copy_smem_to_gmem(x_smem, x_gmem, commit_group=False)
  plgpu.copy_smem_to_gmem(y_smem, y_gmem)  # 두 복사를 암묵적으로 커밋합니다
  plgpu.wait_smem_to_gmem(1)
  # 이 시점에는 위의 두 복사 외에 진행 중인 SMEM에서 GMEM으로의
  # 복사가 없다는 것만 알 수 있습니다.
  plgpu.wait_smem_to_gmem(0)
  # 이제야 위의 두 복사가 모두 완료되었음을 알 수 있습니다.
```

### 비동기 gather

Blackwell GPU의 TMA 엔진에는 2D 행렬의 첫 번째 차원에 대한 gather를 효율적으로 구현할 수 있는 추가 모드가 있습니다. 이 모드를 사용하는 방법은 사실 매우 간단합니다. 인덱스의 1D 배열을 {py:obj}`plgpu.Layout.TMA_INDICES <jax.pallas.mosaic_gpu.Layout.TMA_INDICES>` 레이아웃으로 로드하고, `.at` 연산자를 사용해 그 배열로 원본 GMEM 참조를 인덱싱하면 됩니다:

```python
@functools.partial(
    self.pallas_call,
    out_shape=jax.ShapeDtypeStruct(out_shape, dtype),
    out_specs=plgpu.BlockSpec(memory_space=plgpu.SMEM, transforms=transforms),
    in_specs=(
        pl.BlockSpec(memory_space=plgpu.GMEM),
        pl.BlockSpec(memory_space=plgpu.SMEM),
    ),
    scratch_shapes=[plgpu.Barrier()],
)
def kernel(x_ref_gmem, idx_ref, o_ref, barrier_ref):
  idxs = plgpu.load(idx_ref, layout=plgpu.Layout.TMA_INDICES)
  plgpu.copy_gmem_to_smem(x_ref_gmem.at[idxs], o_ref, barrier_ref)
  plgpu.barrier_wait(barrier_ref)
```

{py:func}`plgpu.copy_gmem_to_smem <jax.pallas.mosaic_gpu.copy_gmem_to_smem>`은 참조가 배열로 슬라이싱되었음을 자동으로 인식하고, gather TMA 명령어를 사용해 복사를 구현합니다.

### NVLINK 전송

양방향의 비동기 복사는 모두 {py:func}`plgpu.remote_ref <jax.pallas.mosaic_gpu.remote_ref>`가 반환한 GMEM 참조를 지원하므로, NVLINK 전송을 비동기적으로 수행할 수 있습니다.

```python
def exchange_shards(x_ref, y_ref, smem_ref, local_barrier, done_sem):
  plgpu.copy_gmem_to_smem(x_ref, smem_ref, local_barrier)  # 로컬 복사
  plgpu.barrier_wait(local_barrier)
  other_dev_id = {"x": 1 - lax.axis_index("x")}  # 장치가 두 개라고 가정합니다
  neighbor_ref = plgpu.remote_ref(y_ref, other_dev_id)
  plgpu.copy_smem_to_gmem(smem_ref, neighbor_ref)
  plgpu.wait_smem_to_gmem(0)  # 비동기 쓰기가 완료되기를 기다립니다
  pl.semaphore_signal(done_sem, device_id=other_dev_id)  # 쓰기가 완료되었다는 신호를 보냅니다
  pl.semaphore_wait(done_sem)  # 다른 장치가 이쪽 메모리에 쓰기를 마칠 때까지 기다립니다

mesh = jax.make_mesh((2,), ("x",))
y = jax.jit(
    jax.shard_map(
      lambda x: plgpu.kernel(
          exchange_shards,
          out_shape=x,
          scratch_shapes=[x, plgpu.Barrier(), plgpu.Semaphore.REGULAR]
      )(x),
      mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False,
    )
)(x)
```

## 인라인 Mosaic GPU

TODO

## 컴파일러 매개변수

TODO

### 프로파일링

Mosaic GPU 커널을 개발하다 보면 하드웨어에서 무슨 일이 일어나는지 더 잘 이해하기 위해 커널을 프로파일링하고 싶을 때가 있습니다. Mosaic GPU에는 이를 위한 프로파일러가 내장되어 있습니다. 다음 예제를 살펴보세요:

```python
import os
from jax import lax
import jax.pallas as pl
import jax.pallas.mosaic_gpu as plgpu
import jax
import jax.numpy as jnp


m, n = 1024, 1024
tile_m, tile_n = 64, 64
m_iters = m // tile_m
n_iters = n // tile_n
dtype = jnp.float32


@plgpu.kernel(
    out_type=jax.ShapeDtypeStruct((m, n), dtype),
    grid=(m_iters, n_iters),
    grid_names=("m", "n"),
    scratch_types=dict(
        a_smem=plgpu.SMEM((tile_m, tile_n), dtype),
        b_smem=plgpu.SMEM((tile_m, tile_n), dtype),
        out_smem=plgpu.SMEM((tile_m, tile_n), dtype),
        load_barrier=plgpu.Barrier(num_arrivals=2),
    ),
    compiler_params=plgpu.CompilerParams(
        profile_space=50,
        profile_dir="./addition_kernel_profile",
    )
)
def addition_kernel(
    a_gmem,
    b_gmem,
    out_gmem,
    a_smem,
    b_smem,
    out_smem,
    load_barrier,
):
  mi = lax.axis_index("m")
  ni = lax.axis_index("n")
  m_slice = pl.ds(mi * tile_m, tile_m)
  n_slice = pl.ds(ni * tile_n, tile_n)

  # 프로파일링 트레이스에 이름이 붙은 스코프로 나타나도록 이 블록을 표시합니다.
  with jax.named_scope("Copy GMEM to SMEM"):
    plgpu.copy_gmem_to_smem(
        a_gmem.at[m_slice, n_slice], a_smem, load_barrier, oob_mode=plgpu.OOBFillMode.PROMISE_IN_BOUNDS
    )
    plgpu.copy_gmem_to_smem(
        b_gmem.at[m_slice, n_slice], b_smem, load_barrier, oob_mode=plgpu.OOBFillMode.PROMISE_IN_BOUNDS
    )

  with jax.named_scope("Wait for copy"):
    plgpu.barrier_wait(load_barrier)

  with jax.named_scope("Computation"):
    out_smem[...] = a_smem[...] + b_smem[...]

  with jax.named_scope("Copy SMEM to GMEM"):
    plgpu.commit_smem()
    plgpu.copy_smem_to_gmem(out_smem, out_gmem.at[m_slice, n_slice])
    plgpu.wait_smem_to_gmem(0)  # 모든 복사가 끝날 때까지 기다립니다.

os.makedirs("./addition_kernel_profile", exist_ok=True)
k1, k2, = jax.random.split(jax.random.key(42), 2)
a = jax.random.normal(k1, (m, n), dtype)
b = jax.random.normal(k2, (m, n), dtype)
c = addition_kernel(a, b)
```

이 예제를 실행하면 addition_kernel_profile 폴더에 JSON 파일로 저장된 트레이스가 생성됩니다. 이 트레이스는 [https://ui.perfetto.dev](https://ui.perfetto.dev)에서 시각화할 수 있습니다.


<center><img alt="Perfetto에서 본 프로파일링 트레이스" src="../../_static/pallas/gpu/perfetto-profiling.png" style="width: 90%; min-width: 450px;"></center>

트레이스의 각 "Process"는 SM 하나에 해당하고, 각 "Thread"는 기본적으로 워프그룹 하나에 해당합니다.


프로파일링 매개변수를 자세히 살펴보겠습니다:
- ``profile_space``는 수집할 프로파일링 이벤트의 수를 정의합니다. 프로파일링 이벤트 하나마다 SMEM 16바이트가 소요되며, ``named_scope`` 안에 들어갈 때마다 프로파일링 이벤트 하나로 계산됩니다.

- ``profile_bounds_check``는 사용 가능한 ``profile_space``를 넘어 프로파일링 이벤트를 저장하려고 할 때 프로파일러의 동작을 제어합니다. True이면 트레이스가 잘리고(대신 프로파일링 오버헤드가 커집니다), False이면 정의되지 않은 동작이 됩니다. 실제 실행에 최대한 충실하도록 이 플래그의 기본값은 False입니다.


- ``profile_trace_scope``는 수집하는 트레이스의 범위를 워프 또는 워프그룹으로 정의합니다. 범위가 ``plgpu.TraceScope.WARP``이면 트레이스 파일에 SM에서 실행된 블록과 그 블록을 실행하는 워프가 표시됩니다. 이는 워프 특수화를 사용하는 커널을 조사할 때 유용합니다. ``plgpu.TraceScope.WARP``는 ``plgpu.TraceScope.WARPGROUP``보다 프로파일링 이벤트를 4배 많이 생성하므로 ``profile_space``를 훨씬 빨리 소진합니다. 기본값은 ``plgpu.TraceScope.WARPGROUP``입니다.

- ``profile_dir``은 트레이스 파일을 쓸 출력 폴더를 정의하며, 이 폴더는 미리 존재해야 합니다.


프로파일링할 때는 오해를 부르는 트레이스를 피하기 위해 몇 가지 주의할 점을 알아 두세요. 프로파일링은 공짜가 아닙니다. 코드에 ``jax.named_scope``를 넣으면 명령어 스케줄링이 달라지고 컴파일러가 최적화를 놓칠 수 있습니다. 예를 들어 계산 연산 주위에 이름 있는 스코프를 두면 파이프라이닝을 방해하고 레지스터 스필을 일으킬 수 있습니다.

모범 사례는 대신 배리어 대기 주위에 ``jax.named_scope``를 두는 것입니다. 이렇게 하면 계산 최적화를 방해하지 않으면서 커널이 유휴 상태인 시점을 드러낼 수 있습니다.


## 디버깅

Mosaic GPU는 생성된 저수준 코드의 문제를 진단하기 위한 여러 환경 변수를 제공합니다:

* `MOSAIC_GPU_DUMP_PTXAS`를 설정하면 `ptxas`의 컴파일 로그를 표준 출력으로 덤프합니다.
* `MOSAIC_GPU_DUMP_PTX`를 설정하면 컴파일 중에 생성된 PTX 코드를 표준 출력으로 덤프합니다.
* `MOSAIC_GPU_DUMP_MLIR_PASSES`는 컴파일 파이프라인의 모든 MLIR 패스 이후의 IR을 표준 출력으로 덤프합니다.
* `MOSAIC_GPU_DUMP_SASS`는 컴파일이 끝날 때 생성되는 SASS 코드를 표준 출력으로 덤프합니다.
* `MOSAIC_GPU_DUMP_SASS_CTRL`은 [NervanaSystems/maxas](https://github.com/NervanaSystems/maxas)를 따르는 SASS 제어 코드를 표준 출력으로 덤프합니다.
* `MOSAIC_GPU_DUMP_CONSTRAINT_SYSTEM`은 레이아웃 추론 중에 구성된 제약 조건 시스템을 표준 출력으로 덤프하며, 레이아웃 추론 실패를 디버깅할 때 유용합니다.
* `MOSAIC_GPU_DUMP_RESOURCES`는 추정된 자원(TMEM 열 수, SMEM 바이트 수 등)을 표준 출력으로 덤프합니다.
* `MOSAIC_GPU_DUMP_TO`는 위의 모든 항목을 파일로 덤프할 디렉터리 경로(반드시 존재해야 합니다)를 지정합니다.
* `MOSAIC_GPU_LLVM_DEBUG_ONLY`는 관련 LLVM 디버깅 로그를 생성하기 위해 쉼표로 구분된 [LLVM 디버그 타입](https://llvm.org/docs/ProgrammersManual.html#fine-grained-debug-info-with-debug-type-and-the-debug-only-option) 목록을 지정합니다. 이 환경 변수는 디버그 빌드(즉, `NDEBUG` 없이 빌드한 경우)에서만 사용할 수 있습니다.
* `MOSAIC_GPU_DUMP_LLVM`을 설정하면 LLVM IR을 덤프합니다. `MOSAIC_GPU_LLVM_DEBUG_ONLY=serialize-to-llvm`을 설정하는 것과 같으며, 두 환경 변수는 함께 사용할 수 있습니다. `MOSAIC_GPU_LLVM_DEBUG_ONLY`와 마찬가지로 이 환경 변수도 디버그 빌드에서만 사용할 수 있습니다.

## PyTorch에서 커널 호출하기

{py:func}`plgpu.as_torch_kernel <jax.pallas.mosaic_gpu.as_torch_kernel>` 데코레이터는 Pallas:MGPU 커널을 감싸 PyTorch 텐서로 호출할 수 있게 합니다. CUDA 텐서를 입력으로 받고, 같은 장치에 새로 할당한 CUDA 텐서를 반환합니다.

예제:

```python
import functools
import jax
import jax.numpy as jnp
import torch

@functools.partial(
    pl.pallas_call, out_shape=jax.ShapeDtypeStruct([128], jnp.int32)
)
def add_kernel(x_ref, y_ref, o_ref):
  o_ref[...] = x_ref[...] + y_ref[...]

x = torch.arange(128, dtype=torch.int32, device="cuda")
y = x * x
out = plgpu.as_torch_kernel(add_kernel)(x, y)
```

{py:func}`plgpu.as_torch_kernel <jax.pallas.mosaic_gpu.as_torch_kernel>`은 커널 호출을 하나만 포함하고(예: `pl.pallas_call` 또는 `plgpu.kernel` 사용) {mod}`jax.numpy` 등의 다른 JAX 연산을 호출하지 않는 함수만 지원합니다.
