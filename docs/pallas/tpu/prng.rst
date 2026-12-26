의사 난수 생성
==============

Pallas TPU는 커널 안에서 의사 난수를 생성하는 여러 API를 구현하고 있으며, API마다 이식성과 효율성의 균형점이 다릅니다. 이식성을 최대한 확보하려면 ``jax.random`` 함수를 직접 사용하는 방법을 고려하세요. Pallas는 TPU에 내장된 하드웨어 PRNG도 제공합니다. 계산 속도는 이쪽이 가장 빠르지만, 내부 구현은 하드웨어 세대마다 다를 수 있습니다.

``jax.random`` API 사용하기
---------------------------

Pallas는 ``jax.random`` API의 연산 중 일부를 지원합니다. 이 함수들은 같은 키를 사용하면 Pallas 밖의 JAX에서 호출했을 때와 비트 단위로 같은 결과를 낸다고 보장됩니다. ``threefry2x32`` 키만 지원됩니다.

현재 지원하는 난수 샘플링 함수는 다음과 같습니다:

* :func:`jax.random.bits`
* :func:`jax.random.uniform`
* :func:`jax.random.bernoulli`
* :func:`jax.random.normal`

다음 유틸리티 함수도 지원합니다:

* :func:`jax.random.key`
* :func:`jax.random.fold_in`
* :func:`jax.random.wrap_key_data`

PRNG 키는 :func:`jax.random.key`\ 를 사용해 커널 안에서 생성할 수 있습니다. 하지만 호출하는 쪽에서 커널로 키를 전달하는 경우가 더 많을 것입니다. ``pl.kernel``\ 에서는 키가 HBM으로 들어오며, 다음과 같이 ``scratch_types``\ 와 ``pltpu.sync_copy``\ 를 사용해 VMEM으로 옮겨 올 수 있습니다:

.. code-block:: python

  import jax
  from jax import random as jax_random
  from jax import pallas as pl
  from jax.pallas import tpu as pltpu
  import jax.numpy as jnp

  threefry_key = jax_random.key(0, impl="threefry2x32")
  out_type = jax.ShapeDtypeStruct((256, 256), jnp.float32)
  mesh = pltpu.TensorCoreMesh(axis_name="core", num_cores=1)

  @pl.kernel(
      out_type=out_type,
      mesh=mesh,
      scratch_types=[
          pltpu.VMEM.like(threefry_key),
          pltpu.VMEM(out_type.shape, out_type.dtype),
      ],
  )
  def body(key_hbm_ref, o_hbm_ref, key_vmem_ref, o_vmem_ref):
    pltpu.sync_copy(key_hbm_ref, key_vmem_ref)
    key = key_vmem_ref[...]
    o_vmem_ref[...] = jax_random.uniform(
        key, shape=o_vmem_ref.shape, minval=0.0, maxval=1.0
    )
    pltpu.sync_copy(o_vmem_ref, o_hbm_ref)

  result = body(threefry_key)

.. note::

  성능 측면에서 보면, 큰 난수 배열을 전달하는 것보다 키를 전달하는 편이 비용이 적으므로 커널 안에서 난수를 생성하면 메모리 대역폭 사용량을 줄이는 데 도움이 됩니다. 하지만 ``threefry2x32``\ 는 수십 개의 연쇄된 비트 연산으로 이루어진, 벡터 연산을 많이 쓰는 알고리즘입니다. 이 알고리즘은 FLOP/s의 대부분을 담당하는 행렬 곱셈 유닛(MXU)을 활용하지 않으므로 병목이 되어 가속기 활용률이 낮아질 수 있습니다.

하드웨어 PRNG 사용하기
----------------------

TPU는 (카운터 기반이 아닌) 순차적 PRNG를 하드웨어에 네이티브로 구현하고 있으며, 이는 ``threefry2x32``\ 처럼 소프트웨어로 구현된 PRNG보다 훨씬 빠르게 계산됩니다. 하지만 JAX 난수 API는 상태가 없는 카운터 기반 PRNG를 가정하므로, Pallas는 동등한 기능을 제공하기 위해 상태를 가진 자체 PRNG API를 도입했습니다.

.. warning::

  하드웨어 PRNG의 내부 구현은 TPU 세대마다 다르므로 정확한 동작에 의존하지 않는 것이 가장 좋습니다. 소프트웨어로 구현된 더 안정적인 PRNG가 필요하다면 ``threefry2x32`` 구현을 사용하기를 권합니다.


상태를 가진 난수 생성
^^^^^^^^^^^^^^^^^^^^^

Pallas PRNG를 상태를 가진 모드로 사용하는 것은 난수를 생성하는 가장 네이티브에 가깝고 효율적인 방법입니다. 먼저 ``pltpu.prng_seed(N)``\ 을 사용해 PRNG 시드를 설정해야 합니다. 여기서 ``N``\ 은 정수 시드입니다.

그런 다음에는 상태를 가진 샘플링 함수를 몇 번이든 호출할 수 있습니다. 이 함수들은 대응하는 JAX 버전과 동등하지만 ``key`` 인자가 없습니다:

* ``pltpu.stateful_uniform``: :func:`jax.random.uniform`\ 에 대응하는, 상태를 가진 함수
* ``pltpu.stateful_normal``: :func:`jax.random.normal`\ 에 대응하는, 상태를 가진 함수
* ``pltpu.stateful_bernoulli``: :func:`jax.random.bernoulli`\ 에 대응하는, 상태를 가진 함수

난수를 생성할 때마다 PRNG의 내부 상태가 업데이트되므로 이후 호출에서는 다른 숫자가 생성됩니다. JAX에서와 달리 키를 ``split``\ 하거나 ``fold_in``\ 해서 샘플링 함수에 전달할 필요가 없습니다.

예를 들어 다음 파이프라인 커널은 첫 번째 파이프라인 스텝에서 PRNG 시드를 한 번 설정하고, 블록에 걸쳐 0과 1 사이의 균등 분포 난수를 생성합니다:

.. code-block:: python

  out_type = jax.ShapeDtypeStruct((256, 256), jnp.float32)
  mesh = pltpu.TensorCoreMesh(axis_name="core", num_cores=1)

  @pl.kernel(out_type=out_type, mesh=mesh)
  def sample_uniform(o_hbm_ref):
    def step_body(step: pltpu.PipelineStep, o_vmem_ref):
      i, j = step.index

      @pl.when((i == 0) & (j == 0))
      def _():
        pltpu.prng_seed(0)

      o_vmem_ref[...] = pltpu.stateful_uniform(
          shape=o_vmem_ref.shape, minval=0.0, maxval=1.0
      )

    pltpu.emit_pipeline(
        step_body,
        grid=(2, 2),
        out_specs=pl.BlockSpec((128, 128), lambda i, j: (i, j)),
        _explicit_indices=True,
    )(o_hbm_ref)

  result = sample_uniform()

그리드가 있는 파이프라인 커널에서는 첫 번째 반복에서만 시드를 설정해야 합니다. 그러지 않으면 시드가 매번 재설정되어 각 프로그램 인스턴스에서 생성되는 난수가 모두 똑같아집니다.

상태가 없는 난수 생성
^^^^^^^^^^^^^^^^^^^^^

Pallas는 앞에서 설명한 상태를 가진 API와 상태가 없는 ``jax.random`` API의 중간에 해당하는 API를 제공하며, 이를 통해 하드웨어 PRNG를 상태가 없는 방식으로 사용할 수 있습니다. ``pltpu.to_pallas_key(key)``\ 로 JAX 키를 특별한 Pallas 타입의 키로 변환하고, ``pl.kernel`` 안에서 이 키를 HBM에서 SMEM으로 복사하세요. SMEM에서 키를 역참조하고 나면 ``jax.random``\ 의 지원되는 샘플링 함수에 전달해 난수를 생성할 수 있습니다. 상태를 가진 API와 비교하면, 난수 생성기를 호출할 때마다 시드를 계산하고 설정하는 작은 오버헤드가 있습니다.

예를 들어 다음 커널은 하드웨어 PRNG를 사용해 균등 분포 난수를 뽑습니다:

.. code-block:: python

  rbg_key = jax_random.key(0, impl="rbg")
  key = pltpu.to_pallas_key(rbg_key)
  out_type = jax.ShapeDtypeStruct((8, 128), jnp.float32)
  mesh = pltpu.TensorCoreMesh(axis_name="core", num_cores=1)

  @pl.kernel(
      out_type=out_type,
      mesh=mesh,
      scratch_types=[
          pltpu.SMEM.like(key),
          pltpu.VMEM(out_type.shape, out_type.dtype),
      ],
  )
  def body(key_hbm_ref, o_hbm_ref, key_smem_ref, o_vmem_ref):
    pltpu.sync_copy(key_hbm_ref, key_smem_ref)
    o_vmem_ref[...] = jax.random.uniform(
        key_smem_ref[...], shape=o_vmem_ref.shape
    )
    pltpu.sync_copy(o_vmem_ref, o_hbm_ref)

  result = body(key)

그리드가 있는 더 큰 파이프라인 커널에서는 파이프라인 루프 인덱스(:func:`pltpu.emit_pipeline <jax.pallas.tpu.emit_pipeline>`\ 에 ``_explicit_indices=True``\ 를 전달할 때 ``pltpu.PipelineStep``\ 에서 얻는 ``step.index``)에 :func:`jax.random.fold_in`\ 을 사용해 파이프라인 스텝마다 고유한 키를 생성할 수 있습니다.


블록 불변 샘플링
----------------

블록 불변(block-invariant) 샘플링은 블록 크기와 반복 순서에 상관없이 같은 결과가 나오도록 블록 단위로 난수를 생성하는 방법입니다. 예를 들어 (순방향 패스와 역방향 패스처럼) 두 커널에서 똑같은 난수 집합을 생성하고 싶지만, 튜닝을 거쳐 두 커널의 블록 크기가 서로 다르게 정해졌을 수 있습니다.

Pallas는 블록과 그리드 설정이 달라도 똑같은 난수를 뽑도록 보장하는 헬퍼 함수(:func:`pltpu.sample_block <jax.pallas.tpu.sample_block>`)를 제공합니다. 첫 단계는 ``tile_size``\ 를 선택하는 것입니다. 결과가 똑같기를 원하는 모든 블록 크기가 이 타일 크기로 나누어떨어져야 합니다. 예를 들어 ``tile_size=(16, 128)``\ 은 ``(32, 128)``\ 과 ``(16, 256)`` 블록 크기에 사용할 수 있습니다. 타일 크기가 클수록 샘플링 과정이 더 효율적이므로, 사용할 가능성이 있는 모든 블록 크기의 최대공약수가 최선의 선택입니다.

다음으로 아래 인자를 사용해 ``pltpu.sample_block``\ 을 호출합니다:

.. code-block:: python

  pltpu.sample_block(
    sampler_function,  # JAX 난수 함수, 예: `jax.random.uniform`.
    global_key,  # 모든 블록이 공유하는 전역 키.
    block_size,  # 생성할 로컬 블록 크기.
    tile_size,  # 타일 크기.
    total_size,  # 모든 블록에 걸쳐 생성되는 배열의 전체 형태.
    block_index,  # total_size에 대한 블록 인덱스(예: `step.index`에서 도출).
    **sampler_kwargs  # sampler_function에 전달할 키워드 인자
  )

예를 들어 다음 코드는 블록 형태가 ``(16, 128)``\ 인 경우와, 블록 형태가 ``(32, 256)``\ 이고 그리드 반복 순서가 전치된 경우에 똑같은 숫자를 생성합니다:

.. code-block:: python

  def run_block_invariant_sample(global_key, block_shape, grid, index_map):
    out_type = jax.ShapeDtypeStruct((64, 512), jnp.float32)
    mesh = pltpu.TensorCoreMesh(axis_name="core", num_cores=1)

    @pl.kernel(
        out_type=out_type,
        mesh=mesh,
        scratch_types=[pltpu.SMEM.like(global_key)],
    )
    def kernel(key_hbm_ref, o_hbm_ref, key_smem_ref):
      pltpu.sync_copy(key_hbm_ref, key_smem_ref)

      def step_body(step: pltpu.PipelineStep, o_vmem_ref):
        o_vmem_ref[...] = pltpu.sample_block(
            jax.random.uniform,
            key_smem_ref[...],
            block_size=o_vmem_ref.shape,
            tile_size=(16, 128),
            total_size=(64, 512),
            block_index=index_map(*step.index),
            minval=0.0,
            maxval=1.0,
        )

      pltpu.emit_pipeline(
          step_body,
          grid=grid,
          out_specs=pl.BlockSpec(block_shape, index_map),
          _explicit_indices=True,
      )(o_hbm_ref)

    return kernel(global_key)

  global_key = pltpu.to_pallas_key(jax_random.key(0, impl="rbg"))
  result_16x128 = run_block_invariant_sample(
      global_key, (16, 128), grid=(4, 4), index_map=lambda i, j: (i, j)
  )
  result_32x256_transposed = run_block_invariant_sample(
      global_key, (32, 256), grid=(2, 2), index_map=lambda i, j: (j, i)
  )
