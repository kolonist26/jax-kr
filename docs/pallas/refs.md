(pallas_refs)=

# Ref 다루기

<!--* freshness: { reviewed: '2026-10-27' } *-->

불변 `jax.Array` 값을 받아 불변 값을 반환하는 일반적인 JAX 함수와 달리, Pallas 커널은 장치 메모리의 가변 버퍼를 나타내는 *`Ref`* 객체를 다룹니다. 커널은 출력을 값으로 반환하지 않고, 입력과 출력 `Ref`를 받아 출력 `Ref`를 제자리에서(in-place) 변경합니다:

```python
def add_kernel(x_ref, y_ref, o_ref):
  x, y = x_ref[...], y_ref[...]
  o_ref[...] = x + y
```

`Ref`는 `x_ref.shape`, `x_ref.dtype`, `x_ref.ndim`, `x_ref.size`, `x_ref.memory_space`처럼 배열과 비슷한 메타데이터 속성을 제공하지만, `Ref`를 `jax.numpy`나 `jax.lax`의 수학 연산에 직접 전달할 수는 없습니다. 대신 입력 `Ref`에서 값을 명시적으로 읽어 불변 `jax.Array`(Pallas에서는 레지스터를 나타냅니다)로 만들고, 이 `jax.Array`로 계산한 다음, 결과를 출력 `Ref`에 다시 씁니다(또는 `old_val = o_ref.swap(new_val)`로 값을 교환합니다. 이는 원자적이지 않은 일반 로드와 그 뒤의 스토어로 로우어링됩니다).

`Ref`는 JAX의 범용 기능입니다. 커널 밖에서 `Ref`가 동작하는 방식은 다음 문서를 참고하세요:
* {ref}`Ref: 가변 배열 <jax-101-refs>`: `Ref` 생성(`jax.new_ref`, `jax.freeze`), NumPy 방식의 인덱스 읽기와 쓰기({func}`jax.ds`를 사용한 동적 슬라이싱 포함), 순수성 규칙, 앨리어싱 제약을 다룹니다.
* {ref}`ref를 이용한 제자리 업데이트 <jax-201-jit-refs>`: `jax.jit` 경계를 넘어 버퍼를 제자리에서 변경하는 방법을 다룹니다.
* {ref}`ref를 사용하는 자동 미분 <jax-301-refs>`: `Ref`를 사용하는 함수를 미분하는 방법을 다룹니다.

이 가이드의 나머지 부분에서는 Pallas 커널에만 해당하는 `Ref` 기능을 다룹니다.

## 메모리 공간

일반적인 JAX `Ref`와 달리 모든 Pallas `Ref`는 하드웨어 **메모리 공간**(`ref.memory_space`)에 위치합니다. 메모리 공간은 용량과 대역폭은 물론 어떤 연산이 허용되는지도 결정합니다:

* **TPU(`jax.pallas.tpu`, `pltpu`로 임포트):**
  * `pltpu.HBM`: 고대역폭 장치 메모리입니다. 커널의 입력과 출력은 기본적으로 여기에 위치합니다. TensorCore의 계산은 `HBM`을 직접 읽거나 쓸 수 없으므로, `pltpu.sync_copy` / `pltpu.async_copy` 또는 `pltpu.emit_pipeline`으로 데이터를 옮깁니다.
  * `pltpu.VMEM`: 벡터 및 행렬 계산이 이루어지는 빠른 온칩 벡터 스크래치패드 SRAM입니다.
  * `pltpu.SMEM`: 스칼라 메타데이터, 동적 루프 경계, 간접 인덱스를 위한 빠른 온칩 스칼라 SRAM입니다.
* **Mosaic GPU(`jax.pallas.mosaic_gpu`, `plgpu`로 임포트):**
  * `plgpu.GMEM`: 커널의 입력과 출력을 위한 전역 GPU 메모리(HBM)입니다.
  * `plgpu.SMEM`: SM마다 있는 공유 메모리입니다. 한 블록 안의 스레드들이 함께 쓸 타일을 준비해 두고 Hopper의 `wgmma` 텐서 코어(Tensor Core) 연산에 데이터를 공급하는 데 사용합니다.
  * `plgpu.TMEM`: MMA 누적기와 피연산자를 위한 Blackwell GPU의 텐서 메모리입니다.

각 백엔드에서 메모리 공간 사이로 데이터를 옮기는 전체 예제는 {ref}`pallas-tpu-quickstart`와 {ref}`pallas-gpu-quickstart`를 참고하세요.

## 스크래치 `Ref` 할당하기

커널에 임시 온칩 버퍼(`VMEM`/`SMEM` 스테이징 버퍼, 누적기, 배리어, 세마포어 등)가 필요하면 두 가지 방법으로 할당할 수 있습니다:

1. **커널 수준의 `scratch_types`:** 메모리 공간 타입의 딕셔너리(키워드 인자용) 또는 시퀀스(출력 뒤에 오는 위치 인자용)를 {func}`@pl.kernel <jax.pallas.kernel>`이나 `@plgpu.kernel`에 전달합니다:

`````{tab-set}
````{tab-item} TPU
:sync: tpu

```python
import jax
import jax.numpy as jnp
from jax import pallas as pl
from jax.pallas import tpu as pltpu

@pl.kernel(
    out_type=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=1),
    scratch_types=dict(buf_vmem=pltpu.VMEM((8, 128), jnp.float32)),
)
def scale_kernel(x_ref, o_ref, buf_vmem):
  pltpu.sync_copy(x_ref, buf_vmem)
  buf_vmem[...] = buf_vmem[...] * 2.0
  pltpu.sync_copy(buf_vmem, o_ref)
```
````
````{tab-item} GPU
:sync: gpu

```python
import jax
import jax.numpy as jnp
from jax import pallas as pl
from jax.pallas import mosaic_gpu as plgpu

@plgpu.kernel(
    out_type=jax.ShapeDtypeStruct((128,), jnp.float32),
    scratch_types=dict(
        buf_smem=plgpu.SMEM((128,), jnp.float32),
        bar=plgpu.Barrier(),
    ),
)
def scale_kernel(x_gmem, o_gmem, buf_smem, bar):
  plgpu.copy_gmem_to_smem(x_gmem, buf_smem, bar)
  plgpu.barrier_wait(bar)
  buf_smem[...] = buf_smem[...] * 2.0
  plgpu.commit_smem()
  plgpu.copy_smem_to_gmem(buf_smem, o_gmem)
  plgpu.wait_smem_to_gmem(0)
```
````
`````

2. **범위가 지정된 할당(`pl.run_scoped` / `@pl.with_scoped`):** 수명이 커널 본문 안쪽의 특정 범위로 제한되는 임시 `Ref`를 할당합니다:

`````{tab-set}
````{tab-item} TPU
:sync: tpu

```python
@pl.with_scoped(tmp_vmem=pltpu.VMEM((8, 128), jnp.float32))
def stage_scale(x_ref, o_ref, tmp_vmem):
  pltpu.sync_copy(x_ref, tmp_vmem)
  tmp_vmem[...] = tmp_vmem[...] * 2.0
  pltpu.sync_copy(tmp_vmem, o_ref)
```
````
````{tab-item} GPU
:sync: gpu

```python
@pl.with_scoped(
    tmp_smem=plgpu.SMEM((128,), jnp.float32),
    bar=plgpu.Barrier(),
)
def stage_scale(x_gmem, o_gmem, tmp_smem, bar):
  plgpu.copy_gmem_to_smem(x_gmem, tmp_smem, bar)
  plgpu.barrier_wait(bar)
  tmp_smem[...] = tmp_smem[...] * 2.0
  plgpu.commit_smem()
  plgpu.copy_smem_to_gmem(tmp_smem, o_gmem)
  plgpu.wait_smem_to_gmem(0)
```
````
`````

## 제로 카피 뷰와 `Ref` 변환

Pallas에서는 메모리를 바로 읽거나 쓰는 대신, 같은 원본 버퍼를 가리키는 제로 카피(zero-copy) **`TransformedRef` 뷰**를 만들 수 있습니다.

### `.at`으로 슬라이스 뷰 만들기

`x_ref.at[slice]` 인덱싱은 데이터를 읽거나 복사하지 않습니다. 원본 버퍼의 슬라이스를 가리키는 새로운 `Ref` 뷰를 반환할 뿐입니다(예를 들어 `x_ref.at[:128]`은 처음 128개 원소를, `x_ref.at[pl.ds(i * 128, 128)]`은 `i * 128`에서 시작하는 128개 원소를 가리킵니다).

슬라이스된 `Ref`가 있으면 표준 인덱싱으로 읽거나 쓸 수 있고, 여러 슬라이스를 조합할 수도 있으며, `Ref`를 받는 헬퍼 함수나 DMA 복사에 뷰를 전달할 수도 있습니다:

```python
def add_sliced_kernel(x_ref, y_ref, o_ref):
  small_mid = x_ref.shape[0] // 2

  x_left = x_ref.at[:small_mid]
  x_right = x_ref.at[small_mid:]
  y_left = y_ref.at[:small_mid]
  y_right = y_ref.at[small_mid:]

  # 출력의 형태는 (4 * small_mid,)입니다.
  large_mid = 2 * small_mid
  o_ref.at[:large_mid][:small_mid] = x_left[...] + y_left[...]
  o_ref.at[:large_mid][small_mid:] = x_left[...] + y_right[...]
  o_ref.at[large_mid:][:small_mid] = x_right[...] + y_left[...]
  o_ref.at[large_mid:][small_mid:] = x_right[...] + y_right[...]
```

`x_ref.at[slice][...]`은 `x_ref[slice]`와 동등합니다.

실행 시점에 정해지는 그리드, 코어, 루프 인덱스로 타일을 슬라이스할 때는(이 경우 Python의 `start : start + tile`은 트레이싱에서 실패합니다) {func}`pl.ds(start, size) <jax.pallas.ds>`를 사용하세요(`pl.dslice`라고도 하며, {ref}`jax-101-refs`에서 다룬 {func}`jax.ds`를 다시 내보낸 것입니다). `pltpu.HBM`과 `plgpu.GMEM`의 `Ref`는 `[...]`로 직접 역참조할 수 없으므로, `.at[pl.ds(...)]` 뷰를 DMA 복사 프리미티브에 전달하는 것이 개별 타일을 옮겨 오는 표준적인 방법입니다:

`````{tab-set}
````{tab-item} TPU
:sync: tpu

```python
@pl.kernel(
    out_type=jax.ShapeDtypeStruct((16, 128), jnp.float32),
    mesh=pltpu.TensorCoreMesh(axis_name='core', num_cores=2),
    scratch_types=dict(buf_vmem=pltpu.VMEM((8, 128), jnp.float32)),
)
def scale_tiles_kernel(x_hbm, o_hbm, buf_vmem):
  core_idx = jax.lax.axis_index('core')
  tile = pl.ds(core_idx * 8, 8)
  pltpu.sync_copy(x_hbm.at[tile], buf_vmem)
  buf_vmem[...] = buf_vmem[...] * 2.0
  pltpu.sync_copy(buf_vmem, o_hbm.at[tile])
```
````
````{tab-item} GPU
:sync: gpu

```python
@plgpu.kernel(
    out_type=jax.ShapeDtypeStruct((256,), jnp.float32),
    grid=(2,),
    grid_names=('x',),
    scratch_types=dict(
        buf_smem=plgpu.SMEM((128,), jnp.float32),
        bar=plgpu.Barrier(),
    ),
)
def scale_tiles_kernel(x_gmem, o_gmem, buf_smem, bar):
  pid = jax.lax.axis_index('x')
  tile = pl.ds(pid * 128, 128)
  plgpu.copy_gmem_to_smem(x_gmem.at[tile], buf_smem, bar)
  plgpu.barrier_wait(bar)
  buf_smem[...] = buf_smem[...] * 2.0
  plgpu.commit_smem()
  plgpu.copy_smem_to_gmem(buf_smem, o_gmem.at[tile])
  plgpu.wait_smem_to_gmem(0)
```
````
`````

동적인 `start` 오프셋과 `size` 길이는 백엔드의 타일 및 DMA 정렬 규칙을 만족해야 합니다(예: TPU의 `(8, 128)` 레지스터/DMA 정렬, Mosaic GPU의 타일/스위즐(swizzle) 경계. 나누어떨어진다는 사실을 컴파일러가 정적으로 증명할 수 없으면 동적 오프셋을 {func}`pl.multiple_of(start, tile) <jax.pallas.multiple_of>`로 감싸세요). 또한 `.at` 뷰는 스트라이드가 1인(`stride=1`) 슬라이스만 지원합니다.

### 형태, 전치, 비트캐스트 뷰

`Ref`는 데이터를 옮기지 않고 새로운 `TransformedRef` 뷰를 반환하는 제로 카피 형태, 축, dtype 변환도 지원합니다:

* **`ref.reshape(*shape)`:** 원소 수가 같은 범위에서 버퍼의 정적 차원을 재해석합니다(예: `x_ref.reshape(4, 32, 128)`).
* **`ref.transpose(permutation)` / `ref.T`:** 축을 뷰로서 지연 방식으로 치환합니다(예: `a_ref.transpose((1, 0))`, 또는 행렬 곱셈 명령어에 `b_smem.T` 전달).
* **`ref.bitcast(dtype)`:** 수치 변환 없이 원소의 dtype을 제자리에서 재해석합니다. 비트 폭이 같은 비트캐스트(예: `jnp.float32`에서 `jnp.int32`로)는 형태를 유지합니다. 2차원 이상의 버퍼에서 비트 폭을 바꾸면 `shape[-2]`가 비례해서 조정됩니다(예: TPU의 `(8, 128)` `int32` 버퍼를 `jnp.bfloat16`으로 비트캐스트하면 `(16, 128)` 뷰가 만들어집니다).

```{note}
`Ref` 변환에 대한 지원은 백엔드마다 다릅니다. Mosaic GPU에서는 `ref.bitcast`가 지원되지 않으며, Blackwell의 `TMEM` 버퍼에서는 `ref.reshape` / `ref.transpose`가 지원되지 않습니다. TPU에서는 `ref.transpose` / `ref.T`가 지원되지 않습니다.
```
