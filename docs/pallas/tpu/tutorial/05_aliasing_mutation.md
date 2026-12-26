---
jupytext:
  formats: ipynb,md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

(pallas-tpu-tutorial-05-aliasing-mutation)=
# 5장: 앨리어싱과 변경

<!--* freshness: { reviewed: '2026-11-11' } *-->

일반적인 JAX에서 함수는 순수하고 배열은 불변입니다. 하지만 커널은 가변 참조(`Ref`)로 표현된 데이터를 다루므로 버퍼를 제자리에서(in-place) 변경할 수 있습니다. 변경이 허용되는 곳에서는 **앨리어싱(aliasing)**, 즉 두 `Ref`가 같은 메모리 버퍼를 가리키는 상황이 핵심적인 문제가 됩니다. 한 `Ref`를 통한 쓰기가 다른 쪽을 통한 읽기에 영향을 줄 수 있기 때문입니다.

TPU에서 `Ref`를 다룰 때는 중요한 제약도 하나 있습니다. **HBM에 있는 `Ref`는 직접 읽거나 쓸 수 없습니다**. HBM 참조에 `x = x_ref[...]`나 `o_ref[...] = x`를 시도하는 것은 지원되지 않습니다. 대신 `pltpu.sync_copy` 같은 메모리 연산을 사용해 HBM과 VMEM(또는 SMEM) 사이에서 데이터를 옮겨야 합니다. 데이터가 VMEM에 들어오면 직접 읽고 쓸 수 있습니다.

{func}`pl.kernel <jax.pallas.kernel>`은 가변 참조를 다루는 두 가지 주요 방법을 지원합니다:

1.  **전달된 Ref:** 커널에 명시적 인자로 전달된 참조입니다.
2.  **클로저로 캡처한 Ref:** 커널 바깥 스코프에서 정의되고 커널 함수가 클로저로 캡처하는 참조입니다.

`pl.kernel` 경계에서 Pallas는 여러 입력에 걸쳐 `Ref`를 앨리어싱하는 것을 금지합니다. 같은 `Ref`를 인자로 두 번 이상 전달하거나, 인자로도 전달한 `Ref`를 클로저로 캡처하면 `NotImplementedError`가 발생합니다. (이 장의 뒷부분에서 이를 `emit_pipeline`과 비교합니다. 이 함수는 같은 HBM `Ref`를 두 번 전달하는 것을 *허용하며*, 그만큼 각별한 주의가 필요합니다.)

## 전달된 Ref 변경하기

가변 `Ref`를 커널에 전달해 제자리에서 변경할 수 있습니다:

* **읽기 전용 입력(`jax.Array`)과 새 출력(`out_type`):** 커널이 읽기만 하는 입력(아래의 `x` 등)의 경우, `pl.kernel`은 일반 `jax.Array`를 받아 커널 안에서 읽기 전용 HBM `Ref`로 자동으로 노출합니다. 새 출력 배열이 필요하면 보통 `out_type`을 통해 `pl.kernel`이 할당하게 합니다.
* **제자리 변경(`jax.Ref`):** 커널이 **기존 버퍼를 제자리에서 변경**하게 하려면 명시적인 `jax.Ref`(`o_ref` 등)를 만들어 전달하세요. 슬라이스를 업데이트하거나, 여러 커널 호출에 걸쳐 누적하거나, 미리 할당한 메모리를 재사용하는 경우가 그 예입니다.

아래 예제에서 `jax.empty_ref`는 초기화되지 않은 가변 `Ref`를 할당하고, 커널은 HBM에서 HBM으로 `pltpu.sync_copy`를 수행합니다(HBM `Ref`에서는 직접 계산할 수 없기 때문입니다). 마지막으로 `jax.freeze`는 `Ref`를 무효화하고 최종 값을 불변 `jax.Array`로 반환합니다:

```{code-cell}
import jax
from jax import pallas as pl
from jax.pallas import tpu as pltpu


@jax.jit
def fn(x: jax.Array) -> jax.Array:
  # 읽기 전용 입력은 일반 배열로 두어도 됩니다. 제자리에서 업데이트할
  # 버퍼에는 명시적으로 가변 Ref를 할당합니다.
  o_ref = jax.empty_ref(jax.typeof(x))

  def run(x_ref: jax.Ref, o_ref: jax.Ref):
    pltpu.sync_copy(x_ref, o_ref)

  mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
  # pl.kernel은 `x`를 읽기 전용 Ref로 감싸고 `o_ref`를 제자리에서 변경합니다.
  pl.kernel(run, mesh=mesh)(x, o_ref)
  return jax.freeze(o_ref)
```

## `Ref`를 클로저로 캡처하기

`pl.kernel`을 사용하는 또 다른 방법은 커널 함수 밖에서 정의한 `Ref`를 클로저로 캡처하는 것입니다. 인자로 전달했든 클로저로 캡처했든 `Ref`의 의미론은 같으므로, 둘 중 무엇을 고를지는 대체로 스타일의 문제입니다. 클로저로 캡처하면 인라인 커널이나 다중 메시 커널에 추가 인자를 일일이 넘기지 않아도 되고, `Ref`를 인자로 전달하면 커널 시그니처가 명시적이고 재사용하기 좋게 유지됩니다.

표준 TPU 배열의 경우, `memory_space`를 명시하지 않고 만든 `Ref`(`jax.new_ref` 또는 `jax.empty_ref`)는 HBM에 있습니다. 이를 가지고 계산하려면 먼저 데이터를 VMEM으로 복사해야 합니다. 예를 들어 아래에서는 `scratch_types`로 할당한 `x_vmem`과 `o_vmem` 스크래치 버퍼를 사용합니다:

```{code-cell}
@jax.jit
def fn_closing_over(x: jax.Array) -> jax.Array:
  # 커널 밖에서 Ref를 만듭니다
  x_ref = jax.new_ref(x)
  o_ref = jax.empty_ref(jax.typeof(x))

  def kernel(x_vmem: jax.Ref, o_vmem: jax.Ref):
    # 바깥 스코프의 x_ref와 o_ref를 클로저로 캡처합니다
    pltpu.sync_copy(x_ref, x_vmem)
    o_vmem[...] = x_vmem[...] + 1
    pltpu.sync_copy(o_vmem, o_ref)

  tc_mesh = pltpu.TensorCoreMesh(axis_name='core', num_cores=1)
  pl.kernel(
      kernel,
      mesh=tc_mesh,
      scratch_types=[pltpu.VMEM.like(x), pltpu.VMEM.like(x)],
  )()  # o_ref를 변경합니다!

  return jax.freeze(o_ref)
```

## `emit_pipeline`에서의 앨리어싱

{func}`pltpu.emit_pipeline <jax.pallas.tpu.emit_pipeline>`은 반복 그리드에 걸쳐 파이프라인 방식의 HBM↔VMEM 블록 전송을 스케줄링합니다({ref}`TPU 파이프라이닝 가이드 <pallas_tpu_pipelining>` 참고). `pl.kernel`과 달리 여기에는 같은 HBM `Ref`를 두 번 이상 전달할 수 있습니다. 예를 들어 제자리 업데이트를 위해 한 버퍼를 입력과 출력으로 함께 사용하는 경우가 그렇습니다.

여러 피연산자에 *같은* HBM `Ref`를 전달하더라도, `emit_pipeline`은 두 피연산자가 같은 HBM `Ref`를 공유하는지 확인하지 않고 HBM 피연산자 스펙마다 독립적으로 VMEM 스테이징 버퍼를 할당합니다. 그 결과 본문 함수는 **VMEM에서 서로 구별되는 별개의 버퍼**를 받습니다. 즉, VMEM에서는 앨리어싱되지 *않습니다*.

행렬에 제자리에서 1을 더하는 경우를 생각해 봅시다:

```{code-cell}
def add_one_body(step: pltpu.PipelineStep, x_vmem: jax.Ref, o_vmem: jax.Ref):
  del step
  # 본문 안에서 x_vmem과 o_vmem은 같은 HBM Ref를 바탕으로 하지만,
  # VMEM에서는 서로 다른 버퍼입니다.
  o_vmem[...] = x_vmem[...] + 1


def inplace_add_kernel(x_hbm: jax.Ref):
  pltpu.emit_pipeline(
      add_one_body,
      grid=(x_hbm.shape[0] // 128, x_hbm.shape[1] // 128),
      in_specs=[pl.BlockSpec((128, 128), lambda i, j: (i, j))],
      out_specs=pl.BlockSpec((128, 128), lambda i, j: (i, j)),
      _explicit_indices=True,
  )(x_hbm, x_hbm)  # x_hbm을 두 번 전달합니다!
```

이 예제는 **제대로 동작합니다**. 각 `(128, 128)` 블록을 한 번씩만 방문하기 때문입니다. 블록을 HBM에서 `x_vmem`으로 가져오고, 1을 더한 값을 `o_vmem`에 쓴 다음, `o_vmem`에서 HBM으로 다시 씁니다. 하지만 `x_vmem`과 `o_vmem`은 별개의 버퍼이므로 다음과 같은 점을 알아 두어야 합니다:

1.  `x_vmem`은 현재 반복을 위해 HBM에서 복사해 온 블록을 담습니다.
2.  `o_vmem`은 별개의 버퍼로, 반복이 끝난 뒤 HBM으로 *다시* 복사됩니다.
3.  반복 도중 어느 시점에서든 둘은 서로 다른 값을 담고 있을 수 있습니다.

둘은 같은 HBM 데이터에 대한 서로 독립적인 스테이징 버퍼입니다. 따라서 `o_vmem`에 쓴 내용이 같은 반복 안에서 `x_vmem`을 통해 곧바로 보이기를 기대하는 코드(예: `o_vmem[...] = ...`를 쓴 다음 `x_vmem[...]`를 읽는 코드)는 업데이트된 값이 아니라 오래된 데이터를 읽게 됩니다.

또한 파이프라인이 서로 다른 반복에서 같은 HBM 블록을 **다시 방문하는** 경우에도 주의하세요. **연속된** 반복에서 같은 출력 블록을 대상으로 삼는 것(리덕션 축을 따라 누적하는 행렬 곱셈처럼)은 지원됩니다. `emit_pipeline`은 블록 인덱스가 바뀔 때까지 해당 출력 윈도를 VMEM에 유지합니다. 반면 **연속되지 않은 나중의** 반복에서 같은 HBM 블록으로 돌아오거나, 앨리어싱된 출력 `Ref`를 통해 해당 HBM 영역이 이미 쓰인 입력 블록을 읽는 것은 일반적으로 안전하지 않습니다. 다시 쓰기(write-back)는 이후 반복과 겹쳐서 진행되는 비동기 복사이고(나중 스텝이 되어서야 완료를 기다립니다), 앞으로 쓸 입력 블록은 미리 프리페치됩니다. 따라서 재방문 사이의 간격이 그리드 스텝 수로 충분히 떨어져 있어서 다시 가져오기가 시작되기 전에 다시 쓰기가 끝나는 경우가 아니라면, 나중의 읽기가 앞선 쓰기를 관찰한다고 보장할 수 없습니다. 필요한 간격은 최소한 입력 버퍼 수와 출력 버퍼 수의 합에서 1을 뺀 값이며, 룩어헤드(lookahead)가 없다고 가정할 때 기본 이중 버퍼링에서는 3입니다.

```{seealso}
* {ref}`Ref 다루기 <pallas_refs>`: Pallas `Ref` 뷰(`.at`, `reshape`, `transpose`, `bitcast`), 메모리 공간, `scratch_types`.
* {ref}`JAX에서 상태를 가진 계산 <jax-101-refs>`: `Ref`의 생성, 변경, 동결(`jax.new_ref`, `jax.empty_ref`, `jax.freeze`).
* {ref}`Pallas 비동기 연산 <pallas_async>`: 비동기 커널에서의 버퍼 수명, 앨리어싱 규칙, 방어적 복사.
```
