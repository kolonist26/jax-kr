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

(pallas-tpu-tutorial-01-tpus)=
# 1장: TPU

<!--* freshness: { reviewed: '2026-11-08' } *-->

고성능 커스텀 커널을 작성하려면 먼저 프로그래밍할 하드웨어를 이해해야 합니다. TPU(Tensor Processing Unit)는 Google이 머신러닝 워크로드에 특화해 설계한 전용 가속기입니다.

## TPU 칩에는 무엇이 들어 있나요?

흔히 TPU를 하나의 연산 유닛처럼 편하게 부르지만, **TPU 칩은 실제로는 하나 이상의 코어가 모인 집합체입니다**. 전통적으로 TPU 칩은 칩의 주된 행렬 및 벡터 연산 유닛인 **TensorCore**를 중심으로 구성되었습니다. 최근 세대(TPU v5p, v7 등)의 TPU 칩은 여러 개의 TensorCore와 함께 **SparseCore**라는 특수한 유형의 코어를 결합합니다.

예를 들어 최신 TPU v7 칩에는 TensorCore 2개와 SparseCore 4개가 있습니다(각 TensorCore 가까이에 SparseCore가 2개씩 있습니다).

![TPU 칩 아키텍처](../../../_static/pallas/tpu_chip.svg)

*(참고: 이 그림은 칩의 논리적 연산 유닛을 나타냅니다. 메모리가 이 그림에서 어떤 자리를 차지하는지는 곧 살펴봅니다.)*

현재 코드가 실행 중인 TPU 칩의 정보는 `pltpu.get_tpu_info()` API로 조회할 수 있습니다:

```{code-cell}
from jax.pallas import tpu as pltpu

tpu_info = pltpu.get_tpu_info()
print(f"TPU Chip Version: {tpu_info.chip_version}")
print(f"TensorCores per logical device: {tpu_info.num_cores}")
```

## TensorCore 아키텍처

TPU에서 커널을 작성할 때는 대부분 TensorCore에 초점을 맞춥니다. FLOP의 압도적인 대부분이 여기에서 나오기 때문입니다. 그래서 먼저 TensorCore의 아키텍처와 메모리 계층 구조를 자세히 살펴보겠습니다.

![TensorCore 아키텍처](../../../_static/pallas/tpu_architecture.svg)

TPU를 그저 "Google판 GPU" 정도로 생각하는 경우가 많지만, TensorCore의 아키텍처는 GPU와 크게 다릅니다. GPU는 수천 개의 가벼운 스레드를 동시에 실행하는 SIMT(Single Instruction, Multiple Threads) 개념을 중심으로 만들어졌습니다. 반면 **TensorCore는 매우 넓은 벡터 레지스터를 갖춘, 고도로 순차적인 기계입니다**. 개념적으로는 GPU보다 고도로 특화된 CPU에 더 가깝습니다.

표준적인 TensorCore 안에는 세 가지 주요 연산 유닛이 있습니다:

1.  **행렬 곱셈 유닛(MXU):** TPU의 핵심 동력으로, 행렬 곱셈이라는 단 한 가지 일을 엄청나게 빠르게 하도록 설계되었습니다.
2.  **벡터 처리 유닛(VPU):** 원소별 연산, 리덕션, 활성화 함수처럼 행렬 곱셈이 아닌 모든 수학 연산을 처리합니다.
3.  **스칼라 유닛:** 제어 흐름, 반복문 카운팅, 주소 계산을 처리합니다.

### TensorCore의 메모리 계층 구조

이 빠른 연산 유닛들에 데이터를 끊임없이 공급하기 위해 TensorCore는 특화된 메모리 계층 구조를 사용합니다. Pallas 커널을 작성한다는 것은 다음 계층 사이의 데이터 이동을 명시적으로 관리한다는 뜻입니다:

*   **HBM(High Bandwidth Memory):** TPU의 주 메모리입니다(GPU의 GMEM/HBM에 해당합니다). 용량은 크지만(수십 기가바이트) 지연 시간이 깁니다. Pallas에서 커널에 전달하는 전역 배열은 여기에 있습니다.
*   **VMEM(벡터 메모리):** 스테이징 영역 역할을 하는 빠른 온칩 SRAM(정적 RAM)입니다. VMEM은 이렇게 저수준인 메모리치고는 꽤 큽니다(16 MiB 이상인 경우가 많습니다). 커널의 주된 임무는 비동기 DMA(Direct Memory Access) 연산으로 타일 단위의 데이터 블록을 HBM에서 VMEM으로 가져오는 것입니다(타일링과 정렬 규칙은 {doc}`Pallas로 TPU 커널 작성하기 </pallas/tpu/details>`를 참고하세요).
*   **VReg(벡터 레지스터):** VPU와 MXU에 직접 데이터를 공급하는 실제 레지스터입니다. 벡터나 행렬 연산을 수행하려면 먼저 데이터를 VMEM에서 VReg로 로드해야 합니다.
*   **SMEM(스칼라 메모리)과 SReg(스칼라 레지스터):** SMEM은 스칼라 유닛에 연결된 더 작고 지연 시간이 짧은 메모리로, 스칼라 유닛에 직접 데이터를 공급하는 스칼라 레지스터인 **SReg**와 짝을 이룹니다. 32비트 값에 빠르게 임의 접근할 수 있으며, 제어 흐름, 동적 인덱싱, 스칼라 상태 관리에 사용합니다.

TPU 정보 API를 사용하면 현재 하드웨어에서 사용할 수 있는 정확한 메모리 용량을 확인할 수 있습니다:

```{code-cell}
# 용량은 TensorCore당 값으로 보고됩니다.
print(f"HBM Capacity: {tpu_info.hbm_capacity_bytes / (1024**3):.1f} GiB")
print(f"VMEM Capacity: {tpu_info.vmem_capacity_bytes / (1024**2):.0f} MiB")
print(f"SMEM Capacity: {tpu_info.smem_capacity_bytes / 1024:.0f} KiB")
```

중요한 점은 TPU에서는 소프트웨어가 메모리 연산을 백그라운드에서 스케줄링할 수 있다는 것입니다. 연산 유닛이 HBM 접근을 직접 요청할 수는 없습니다. 대신 비동기 DMA 연산으로 데이터를 VMEM이나 SMEM으로 가져와야 하며, 덕분에 TPU는 계산과 메모리 이동을 동시에 수행할 수 있습니다.

## SparseCore 아키텍처 (개요)

머신러닝 모델이 발전하면서, 특히 거대한 추천 시스템과 언어 모델이 등장하면서, 밀집 행렬 곱셈은 더 이상 유일한 병목이 아니게 되었습니다. 불규칙한 gather/scatter 워크로드(예: HBM 곳곳에 흩어진 슬라이스를 가져오는 임베딩 조회)와 집합 통신(collective communication) 같은 연산은 TensorCore에 잘 맞지 않습니다.

이를 해결하기 위해 비교적 최근의 TPU 아키텍처(v5p, v6e 등)에는 두 번째 유형의 코어인 **SparseCore**가 들어 있습니다.

*   **밀집과 희소:** TensorCore가 밀집되고 예측 가능하며 매우 규칙적인 계산에 최적화되어 있다면, SparseCore는 불규칙하고 희소한 메모리 접근 패턴과 집합 연산(collective)에 최적화되어 있습니다.
*   **서브코어:** SparseCore는 하나의 덩어리가 아니라 서로 독립적인 여러 **서브코어**(subcore)로 이루어져 있습니다(예: TPU v5p에서는 SparseCore당 벡터 서브코어 16개). 서브코어들은 작은 메모리 요청을 HBM에 동시에 많이 보낼 수 있어, 주된 밀집 계산을 지연시키지 않고 임베딩을 효율적으로 모을 수 있습니다.

현재 TPU가 SparseCore를 지원하는지 확인하고 아키텍처 세부 정보를 조회할 수도 있습니다:

```{code-cell}
if tpu_info.sparse_core is not None:
  sc_info = tpu_info.sparse_core
  print(f"SparseCores per logical device: {sc_info.num_cores}")
  print(f"Subcores per SparseCore: {sc_info.num_subcores}")
else:
  print("SparseCore is not available on this TPU version.")
```

## `pl.kernel`로 TPU 프로그래밍하기

최신 TPU는 이종(heterogeneous) 아키텍처이므로 연산 하나에 여러 유형의 코어를 활용해야 할 수도 있습니다. Pallas의 {func}`pl.kernel <jax.pallas.kernel>` API를 사용하면 TensorCore만, 또는 SparseCore만 대상으로 하는 커스텀 커널은 물론, 하나의 논리적 커널 안에서 둘을 병렬로 함께 사용하는 커스텀 커널도 작성할 수 있습니다.

이어지는 장들에서는 이러한 코어용 프로그램을 작성하는 방법과, 코어가 최고 성능으로 계속 동작하도록 메모리 이동을 명시적으로 조율하는 방법을 살펴봅니다.

```{seealso}
* {doc}`Pallas로 TPU 커널 작성하기 </pallas/tpu/details>`: TPU의 `8×128` 벡터 레지스터 타일링, 정렬 규칙, 지원되는 연산을 찾아볼 수 있는 레퍼런스입니다.
* {ref}`TPU 하드웨어 레퍼런스 <pallas_tpu_hardware_reference>`: TPU 세대별 MXU, VMEM, HBM, ICI, SparseCore 사양을 나란히 비교합니다.
* {doc}`SparseCore 커널 작성하기 </pallas/tpu/sparsecore>`: SparseCore의 스칼라 및 벡터 서브코어 프로그래밍을 깊이 있게 다루는 가이드입니다.
```
