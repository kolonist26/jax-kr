(jax-201-memory-spaces)=
# 메모리 공간과 호스트 오프로딩

<!--* freshness: { reviewed: '2026-08-27' } *-->

가속기의 장치 메모리는 빠르지만 작고, 호스트의 메모리는 느리지만 큽니다. JAX에서는 배열을 둘 중 어느 곳에든 둘 수 있습니다. 모든 샤딩은 **메모리 종류(memory kind)**, 즉 `"device"`(기본값)나 `"pinned_host"`를 가지며, 두 공간 사이에서 데이터를 옮기려면 다른 종류의 샤딩으로 {func}`jax.device_put`을 호출하기만 하면 됩니다. *호스트 오프로딩*은 이를 이용해 전송 시간을 들이는 대신 장치 메모리 용량을 확보합니다. 모델 파라미터, 활성값, 옵티마이저 상태를 호스트 메모리에 두었다가 계산에 필요할 때만 장치로 가져오는 방식입니다.

```{note}
이 문서의 예제는 가속기 플랫폼에서 얻은 출력과 함께 제시합니다. 메모리 종류의 지원 여부는 플랫폼에 따라 다르므로, 이 코드들은 이 문서에서 직접 실행한 것이 아니라 설명을 위한 것입니다. 오프로딩에는 호스트와 장치 사이의 전송 시간도 들기 때문에, 본격적으로 적용하기 전에 먼저 측정해 보세요.
```

## 기본 구성 요소

샤딩의 `memory_kind`는 배열이 어느 공간에 있는지 나타내고, `with_memory_kind`는 다른 공간의 샤딩을 만들어 냅니다:

```python
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

mesh = Mesh(jax.devices()[:1], 'x')
s_dev = NamedSharding(mesh, P('x'), memory_kind="device")
s_host = s_dev.with_memory_kind('pinned_host')
print(s_dev)   # NamedSharding(..., memory_kind=device)
print(s_host)  # NamedSharding(..., memory_kind=pinned_host)
```

{func}`jax.device_put`은 샤딩이 지정한 공간에 배열을 배치하거나 그곳으로 옮깁니다:

```python
arr = jnp.arange(8.0).reshape(2, 4)
arr_host = jax.device_put(arr, s_host)
arr_dev = jax.device_put(arr, s_dev)
print(arr_host.sharding.memory_kind)  # pinned_host
print(arr_dev.sharding.memory_kind)   # device
```

컴파일된 함수는 어느 공간에 있는 배열이든 입력으로 받고 출력으로 낼 수 있습니다. `jit`의 `out_shardings`는 메모리 종류를 받으므로, `jit`이 적용된 함수는 출력을 호스트 메모리로 바로 반환하거나(장치에서 호스트로), 호스트에 있는 입력을 받아 장치에 출력을 만들 수 있습니다(호스트에서 장치로):

```python
f = jax.jit(lambda x: x, out_shardings=s_host)
out_host = f(arr_dev)   # 입력은 장치에 있고, 출력은 호스트 메모리에 놓입니다

g = jax.jit(lambda x: x + 1, out_shardings=s_dev)
out_dev = g(arr_host)   # 입력은 호스트에 있고, 결과는 장치에 놓입니다
```

`jit`이 적용된 함수 안에서 {func}`jax.device_put`을 사용하면 계산 도중에 공간 사이에서 값을 옮길 수 있습니다. 아래의 오프로딩 패턴은 이를 바탕으로 합니다.

## 활성값 오프로딩

역방향 패스를 위해 저장하는 잔차(residual)는 학습에서 메모리를 가장 많이 차지하는 경우가 많습니다. 자동 미분은 잔차를 장치 메모리에 보관하거나 다시 계산하는 대신 *오프로드*할 수 있습니다. {func}`jax.checkpoint`를 `jax.checkpoint_policies.save_and_offload_only_these_names` 정책과 함께 사용하면, 이름을 지정한 잔차를 순방향 패스 후에 호스트 메모리로 옮겼다가 역방향 패스 때 다시 가져옵니다. 이 기능은 재계산(rematerialization)에 속하며, 재계산의 다른 내용과 함께 {ref}`jax-301-remat-offload`에서 다룹니다. 효과를 가늠할 수 있도록 예를 들면, 아래에서 계속 사용할 예제인 `scan` 기반 10층 MLP에서 층의 활성값을 오프로드하면 임시 메모리가 17.25 MB에서 6.50 MB로 줄어듭니다.

## 파라미터 오프로딩

모델 파라미터를 호스트 메모리에 두고, 각 층이 필요한 시점에 맞춰 가중치를 장치로 가져오게 할 수 있습니다. 방법은 파라미터를 호스트 메모리에 초기화하거나 로드한 다음, 층 함수 안에서 가중치를 사용하기 전에 {func}`jax.device_put`을 적용하는 것입니다:

```python
from jax.ad_checkpoint import checkpoint_name
from jax import checkpoint_policies as cp

policy = cp.save_and_offload_only_these_names(
    names_which_can_be_saved=[],
    names_which_can_be_offloaded=["x"],
    offload_src="device",
    offload_dst="pinned_host",
)

def hybrid_layer(x, w):
  # 이 층의 파라미터를 필요한 시점에 맞춰 장치 메모리로 옮깁니다.
  w1, w2 = jax.tree.map(lambda w: jax.device_put(w, s_dev), w)
  x = checkpoint_name(x, "x")   # 이 활성값을 오프로드합니다(재계산 문서 참고)
  y = x @ w1
  return y @ w2, None

def hybrid_scanned(w, x):
  remat_layer = jax.remat(hybrid_layer, policy=policy, prevent_cse=False)
  result = jax.lax.scan(remat_layer, x, w)[0]
  return jnp.sum(result)

inputs = jnp.ones((256, 256), dtype=jnp.float32) * 0.001
w1 = jnp.ones((10, 256, 1024), dtype=jnp.float32) * 0.001
w2 = jnp.ones((10, 1024, 256), dtype=jnp.float32) * 0.001

# 파라미터는 호스트 메모리에 있고...
wh1 = jax.device_put(w1, s_host)
wh2 = jax.device_put(w2, s_host)

# ...입력은 장치에 그대로 있습니다.
f = jax.jit(jax.grad(hybrid_scanned))
result = f((wh1, wh2), inputs)
```

이 예제에서 {func}`jax.stages.Compiled.memory_analysis`는 (TPU에서) 다음과 같이 보고합니다:

```text
Temp size: 4.75 MB
Argument size: 0.25 MB
Total size: 25.00 MB
```

오프로딩을 하지 않은 기준값은 임시 메모리 17.25 MB, 인자 메모리 20.25 MB입니다. 세 가지 효과가 함께 작용합니다:

1. **파라미터 오프로딩**은 장치 인자 메모리에서 가중치를 없앱니다(20.25 MB → 0.25 MB, 입력만 남습니다).
2. **활성값 오프로딩**은 임시 메모리를 줄입니다(17.25 MB → 6.50 MB).
3. **두 방법의 상호작용**으로 조금 더 절약됩니다(6.50 MB → 4.75 MB). 재계산 덕분에 JAX가 역방향 패스를 위해 장치에 가중치 사본을 유지하지 않아도 됩니다.

이 패턴에는 두 가지 한계가 있습니다. 첫째, {func}`jax.lax.scan`에 의존합니다. 명시적인 Python 루프를 사용하면 파라미터가 장치 메모리를 계속 차지하므로 절약 효과가 없습니다. 둘째, 현재 파라미터 오프로딩은 축 0을 따라 스캔할 때만 동작합니다. 다른 축을 사용하면 파라미터를 장치로 되돌릴 때 비용이 큰 `transpose`가 삽입되며, 모든 플랫폼에서 지원되지도 않습니다.

## 옵티마이저 상태 오프로딩

(Adam의 모멘트 같은) 옵티마이저 상태는 각 스텝에서 잠깐만 쓰이는 값인데도 장치 메모리를 차지합니다. 여기에도 같은 패턴을 적용할 수 있습니다. 스텝 사이에는 상태를 호스트 메모리에 두고, 스텝 안에서 장치로 옮긴 다음, `out_shardings`를 통해 업데이트된 상태를 호스트 메모리로 돌려보냅니다:

```python
import optax

s_dev = jax.sharding.SingleDeviceSharding(jax.devices()[0], memory_kind="device")
s_host = jax.sharding.SingleDeviceSharding(jax.devices()[0], memory_kind="pinned_host")

optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate=0.1))

# (네트워크와 손실 함수의 정의는 생략)
def step(params, opt_state, inputs):
  grads = jax.grad(lambda p: compute_loss(p, inputs))(params)
  opt_state = jax.device_put(opt_state, s_dev)   # 상태를 장치로 가져옵니다
  updates, new_opt_state = optimizer.update(grads, opt_state, params)
  new_params = optax.apply_updates(params, updates)
  return new_params, new_opt_state

params = init_params()                          # 장치에 있음
opt_state = optimizer.init(params)
opt_state = jax.device_put(opt_state, s_host)   # 상태는 호스트에 있습니다

step = jax.jit(
    step,
    donate_argnums=(0,),
    out_shardings=(s_dev, s_host),   # 파라미터는 장치로, 상태는 다시 호스트로
)
new_params, new_opt_state = step(params, opt_state, inputs)
```

Adam을 사용하는 4층 7168×7168 MLP의 경우, 메모리 분석에 따르면 총 사용량은 오프로딩하지 않을 때 4.59 GB, 오프로딩할 때 2.87 GB입니다. 1.72 GB가 절약되는데, 거의 전부 옵티마이저 상태가 장치 인자 메모리에서 빠진 덕분입니다. 오프로딩하면 임시 메모리가 *늘어날* 수도 있습니다(업데이트된 상태를 호스트로 복사하기 전에 장치 버퍼가 필요하고, XLA의 지연 시간 숨김(latency-hiding) 스케줄링은 전송이 계산과 겹치도록 버퍼의 수명 구간을 늘립니다). 하지만 대개는 인자 메모리 절약 효과가 더 큽니다.

## 측정하기

이 문서 전체에서 사용한 {func}`jax.stages.Compiled.memory_analysis`는 컴파일된 함수를 실행하기 전에 메모리 사용 내역을 보고합니다. 총 사용량은 임시, 인자, 출력 크기를 더한 다음 별칭(alias) 크기를 빼서 구합니다. 전송이 계산과 겹치는지 확인하는 것을 포함한 런타임 측정에는 {doc}`profiling`의 장치 메모리 프로파일링과 트레이싱 도구를 참고하세요.
