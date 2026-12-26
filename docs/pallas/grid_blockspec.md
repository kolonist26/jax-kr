(pallas_grids_and_blockspecs)=

# 그리드와 BlockSpec

<!--* freshness: { reviewed: '2026-10-22' } *-->

(pallas_grid)=
## `grid`, 다시 말해 반복문 속의 커널

{func}`jax.pallas.pallas_call`을 사용하면 커널 함수는 `pallas_call`의 `grid` 인자에 지정한 대로 서로 다른 입력에 대해 여러 번 실행됩니다. 개념적으로 다음 코드는
```python
pl.pallas_call(some_kernel, grid=(n,))(...)
```
아래와 같은 반복문에 대응합니다.
```python
for i in range(n):
  some_kernel(...)
```
그리드는 다차원으로 일반화할 수 있으며, 이는 중첩 반복문에 대응합니다. 예를 들어 다음 코드는

```python
pl.pallas_call(some_kernel, grid=(n, m))(...)
```
아래 코드와 동등합니다.
```python
for i in range(n):
  for j in range(m):
    some_kernel(...)
```
이는 임의의 정수 튜플로 일반화됩니다(길이가 `d`인 그리드는 `d`중 중첩 반복문에 대응합니다). 커널은 `prod(grid)`번 실행됩니다. 기본 그리드 값인 `()`를 사용하면 커널이 한 번 호출됩니다. 이러한 각각의 호출을 "프로그램"이라고 부릅니다. 커널이 현재 어떤 프로그램(즉 그리드의 어떤 원소)을 실행 중인지 알아내려면 {func}`jax.pallas.program_id`를 사용합니다. 예를 들어 호출 `(1, 2)`에서 `program_id(axis=0)`은 `1`을, `program_id(axis=1)`은 `2`를 반환합니다. {func}`jax.pallas.num_programs`를 사용하면 주어진 축의 그리드 크기를 얻을 수 있습니다.

<center>

![2차원 그리드 시각화](../_static/pallas/grid.png)

2차원 그리드
</center>

(pallas_blockspec)=

## `BlockSpec`, 다시 말해 입력을 나누는 방법

`grid` 인자와 함께, 각 호출에서 입력을 어떻게 슬라이스할지에 대한 정보도 Pallas에 제공해야 합니다. 구체적으로는 *반복문의 각 반복*을 *연산 대상이 되는 입력과 출력의 블록*에 대응시키는 매핑이 필요합니다. 이 매핑은 {class}`jax.pallas.BlockSpec` 객체로 제공합니다.

<center>

![BlockSpec 시각화](../_static/pallas/BlockSpec.png)

`BlockSpec` 시각화
</center>

`BlockSpec`은 `pallas_call`의 `in_specs`와 `out_specs`를 통해 각각 입력과 출력마다 하나씩 제공합니다.

먼저 `indexing_mode == pl.Blocked()`일 때 `BlockSpec`의 의미를 살펴보겠습니다.

간단히 말하면 `BlockSpec`의 `index_map`은 (`grid` 튜플의 길이만큼의) 호출 인덱스를 인자로 받아 **블록 인덱스**를 반환합니다(전체 배열의 축마다 블록 인덱스 하나). 그런 다음 각 블록 인덱스에 `block_shape`의 해당 축 크기를 곱하면, 대응하는 배열 축에서의 실제 원소 인덱스가 됩니다.

```{note}
모든 블록 형태가 지원되는 것은 아닙니다.
  * TPU에서는 랭크가 1 이상인 블록만 지원합니다. 또한 블록 형태의 마지막 두 차원은 전체 배열의 해당 차원과 같거나, 각각 8과 128로 나누어떨어져야 합니다. 랭크가 1인 블록의 경우 블록 차원은 배열 차원과 같거나, 1024의 배수이거나, `128 * (32 / bitwidth(dtype))` 이상인 2의 거듭제곱이어야 합니다.

  * GPU에서 Mosaic GPU 백엔드를 사용할 때는 블록 크기에 제한이 없습니다. 다만 하드웨어 제약 때문에 배열의 가장 안쪽(minormost) 차원의 크기는 16바이트의 배수가 되어야 합니다. 예를 들어 입력이 `jnp.float16`이면 8의 배수여야 합니다.
```

전체 형태가 블록 형태로 나누어떨어지지 않는 경우에도 각 축의 마지막 반복은 여전히 `block_shape` 크기의 블록에 대한 참조를 받지만, 경계를 벗어난 원소는 입력에서는 패딩되고 출력에서는 버려집니다. 패딩 값은 정해져 있지 않으므로 쓰레기 값이라고 가정해야 합니다. `interpret=True` 모드에서는 경계를 벗어난 원소에 접근하는 것을 사용자가 알아챌 수 있도록 부동소수점 값을 NaN으로 패딩하지만, 이 동작에 의존해서는 안 됩니다. 각 블록에서 적어도 한 원소는 경계 안에 있어야 한다는 점에 유의하세요.

더 정확히 말하면, 형태가 `x_shape`인 입력 `x`의 각 축에 대한 슬라이스는 아래 `slice_for_invocation` 함수와 같이 계산됩니다:

```python
>>> import jax
>>> from jax import pallas as pl
>>> def slices_for_invocation(x_shape: tuple[int, ...],
...                           x_spec: pl.BlockSpec,
...                           grid: tuple[int, ...],
...                           invocation_indices: tuple[int, ...]) -> tuple[slice, ...]:
...   assert len(invocation_indices) == len(grid)
...   assert all(0 <= i < grid_size for i, grid_size in zip(invocation_indices, grid))
...   block_indices = x_spec.index_map(*invocation_indices)
...   assert len(x_shape) == len(x_spec.block_shape) == len(block_indices)
...   elem_indices = []
...   for x_size, block_size, block_idx in zip(x_shape, x_spec.block_shape, block_indices):
...     start_idx = block_idx * block_size
...     # 블록에서 적어도 한 원소는 경계 안에 있어야 합니다
...     assert start_idx < x_size
...     elem_indices.append(slice(start_idx, start_idx + block_size))
...   return elem_indices

```

예를 들면 다음과 같습니다:
```python
>>> slices_for_invocation(x_shape=(100, 100),
...                       x_spec = pl.BlockSpec((10, 20), lambda i, j: (i, j)),
...                       grid = (10, 5),
...                       invocation_indices = (2, 4))
[slice(20, 30, None), slice(80, 100, None)]

>>> # 배열과 블록의 형태는 같지만 각 블록을 4번씩 반복합니다
>>> slices_for_invocation(x_shape=(100, 100),
...                       x_spec = pl.BlockSpec((10, 20), lambda i, j, k: (i, j)),
...                       grid = (10, 5, 4),
...                       invocation_indices = (2, 4, 0))
[slice(20, 30, None), slice(80, 100, None)]

>>> # 블록이 두 번째 축에서 경계를 일부 벗어나는 예입니다.
>>> slices_for_invocation(x_shape=(100, 90),
...                       x_spec = pl.BlockSpec((10, 20), lambda i, j: (i, j)),
...                       grid = (10, 5),
...                       invocation_indices = (2, 4))
[slice(20, 30, None), slice(80, 100, None)]

```

아래에 정의한 `show_program_ids` 함수는 Pallas를 사용해 호출 인덱스를 보여 줍니다. `iota_2D_kernel`은 각 출력 블록을 십진수로 채우는데, 첫 번째 자리는 첫 번째 축의 호출 인덱스를, 두 번째 자리는 두 번째 축의 호출 인덱스를 나타냅니다:

```python
>>> def show_program_ids(x_shape, block_shape, grid,
...                      index_map=lambda i, j: (i, j)):
...   def program_ids_kernel(o_ref):  # 출력 블록을 10*program_id(1) + program_id(0)으로 채웁니다
...     axes = 0
...     for axis in range(len(grid)):
...       axes += pl.program_id(axis) * 10**(len(grid) - 1 - axis)
...     o_ref[...] = jnp.full(o_ref.shape, axes)
...   res = pl.pallas_call(program_ids_kernel,
...                        out_shape=jax.ShapeDtypeStruct(x_shape, dtype=np.int32),
...                        grid=grid,
...                        in_specs=[],
...                        out_specs=pl.BlockSpec(block_shape, index_map),
...                        interpret=True)()
...   print(res)

```

예를 들면 다음과 같습니다:
```python
>>> show_program_ids(x_shape=(8, 6), block_shape=(2, 3), grid=(4, 2),
...                  index_map=lambda i, j: (i, j))
[[ 0  0  0  1  1  1]
 [ 0  0  0  1  1  1]
 [10 10 10 11 11 11]
 [10 10 10 11 11 11]
 [20 20 20 21 21 21]
 [20 20 20 21 21 21]
 [30 30 30 31 31 31]
 [30 30 30 31 31 31]]

>>> # 경계를 벗어난 접근이 있는 예
>>> show_program_ids(x_shape=(7, 5), block_shape=(2, 3), grid=(4, 2),
...                  index_map=lambda i, j: (i, j))
[[ 0  0  0  1  1]
 [ 0  0  0  1  1]
 [10 10 10 11 11]
 [10 10 10 11 11]
 [20 20 20 21 21]
 [20 20 20 21 21]
 [30 30 30 31 31]]

>>> # 형태가 block_shape보다 작아도 됩니다
>>> show_program_ids(x_shape=(1, 2), block_shape=(2, 3), grid=(1, 1),
...                  index_map=lambda i, j: (i, j))
[[0 0]]

```

여러 호출이 출력 배열의 같은 원소에 쓰는 경우 결과는 플랫폼에 따라 다릅니다.

아래 예제에는 3차원 그리드가 있으며, 마지막 그리드 차원은 블록 선택에 사용되지 않습니다(`index_map=lambda i, j, k: (i, j)`). 따라서 같은 출력 블록을 10번 반복합니다. 아래 출력은 CPU에서 `interpret=True` 모드로 생성한 것으로, 이 모드는 현재 호출을 순차적으로 실행합니다. TPU에서는 프로그램이 병렬과 순차를 조합해 실행되며, 이 함수는 아래에 보이는 출력을 생성합니다. {ref}`pallas_tpu_noteworthy_properties`를 참고하세요.

```python
>>> show_program_ids(x_shape=(8, 6), block_shape=(2, 3), grid=(4, 2, 10),
...                  index_map=lambda i, j, k: (i, j))
[[  9   9   9  19  19  19]
 [  9   9   9  19  19  19]
 [109 109 109 119 119 119]
 [109 109 109 119 119 119]
 [209 209 209 219 219 219]
 [209 209 209 219 219 219]
 [309 309 309 319 319 319]
 [309 309 309 319 319 319]]

```

`block_shape`의 차원 값으로 `None`을 사용하면 해당 블록 축이 제거(squeeze)된다는 점만 빼고 값 `1`과 똑같이 동작합니다(`None` 대신 `pl.Squeezed()`를 전달해도 됩니다). 아래 예제에서 블록 형태를 `(None, 2)`로 지정했을 때 `o_ref`의 형태가 (2,)가 되는 것을 확인하세요(맨 앞 차원이 제거되었습니다).

```python
>>> def kernel(o_ref):
...   assert o_ref.shape == (2,)
...   o_ref[...] = jnp.full((2,), 10 * pl.program_id(1) + pl.program_id(0))
>>> pl.pallas_call(kernel,
...                jax.ShapeDtypeStruct((3, 4), dtype=np.int32),
...                out_specs=pl.BlockSpec((None, 2), lambda i, j: (i, j)),
...                grid=(3, 2), interpret=True)()
Array([[ 0,  0, 10, 10],
       [ 1,  1, 11, 11],
       [ 2,  2, 12, 12]], dtype=int32)

```

`BlockSpec`을 만들 때 `block_shape` 매개변수에 `None`을 사용할 수 있으며, 이 경우 전체 배열의 형태가 `block_shape`로 사용됩니다. `index_map` 매개변수에 `None`을 사용하면 0으로 채워진 튜플을 반환하는 기본 인덱스 맵 함수 `index_map=lambda *invocation_indices: (0,) * len(block_shape)`가 사용됩니다.

```python
>>> show_program_ids(x_shape=(4, 4), block_shape=None, grid=(2, 3),
...                  index_map=None)
[[12 12 12 12]
 [12 12 12 12]
 [12 12 12 12]
 [12 12 12 12]]

>>> show_program_ids(x_shape=(4, 4), block_shape=(4, 4), grid=(2, 3),
...                  index_map=None)
[[12 12 12 12]
 [12 12 12 12]
 [12 12 12 12]
 [12 12 12 12]]

```

### "element" 인덱싱 모드

위에서 설명한 동작은 기본값인 "blocked" 인덱싱 모드에 적용됩니다. `block_shape` 튜플에 `(4, 8)`처럼 정수를 사용하면 `pl.Blocked(block_size)` 객체를 전달한 것, 즉 `(pl.Blocked(4), pl.Blocked(8))`과 동등합니다. blocked 인덱싱 모드에서는 `index_map`이 반환하는 인덱스가 *블록 인덱스*입니다. `pl.Blocked`가 아닌 다른 객체를 전달하면 `index_map`의 의미를 바꿀 수 있으며, 대표적인 것이 `pl.Element(block_size)`입니다. `pl.Element` 인덱싱 모드를 사용하면 인덱스 맵 함수가 반환한 값이 블록 크기를 곱하는 과정 없이 배열 인덱스로 직접 사용됩니다. `pl.Element` 모드에서는 차원별 앞뒤(low-high) 패딩의 튜플로 배열의 가상 패딩을 지정할 수 있습니다. 이때 동작은 입력에서 전체 배열이 패딩된 것과 같습니다. element 모드의 패딩 값에 대해서는 아무것도 보장되지 않으며, 이는 전체 배열 형태가 블록 형태로 나누어떨어지지 않을 때 blocked 인덱싱 모드의 패딩 값과 마찬가지입니다.

`Element` 모드는 현재 TPU에서만 지원됩니다.

```python
>>> # 패딩이 없는 element
>>> show_program_ids(x_shape=(8, 6), block_shape=(pl.Element(2), pl.Element(3)),
...                  grid=(4, 2),
...                  index_map=lambda i, j: (2*i, 3*j))
    [[ 0  0  0  1  1  1]
     [ 0  0  0  1  1  1]
     [10 10 10 11 11 11]
     [10 10 10 11 11 11]
     [20 20 20 21 21 21]
     [20 20 20 21 21 21]
     [30 30 30 31 31 31]
     [30 30 30 31 31 31]]

>>> # element, 먼저 배열에 1행과 2열을 패딩합니다.
>>> show_program_ids(x_shape=(7, 7),
...                  block_shape=(pl.Element(2, (1, 0)),
...                               pl.Element(3, (2, 0))),
...                  grid=(4, 3),
...                  index_map=lambda i, j: (2*i, 3*j))
    [[ 0  1  1  1  2  2  2]
     [10 11 11 11 12 12 12]
     [10 11 11 11 12 12 12]
     [20 21 21 21 22 22 22]
     [20 21 21 21 22 22 22]
     [30 31 31 31 32 32 32]
     [30 31 31 31 32 32 32]]

```
