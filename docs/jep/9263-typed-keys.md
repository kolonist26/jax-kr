(jep-9263)=
# JEP 9263: 타입이 있는 키와 교체 가능한 RNG

<!--* freshness: { reviewed: '2025-01-13' } *-->

*Jake VanderPlas, Roy Frostig*

*2023년 8월*

## 개요
앞으로 JAX의 RNG 키는 타입 안전성이 높아지고 더 쉽게 사용자 정의할 수 있게 됩니다. PRNG 키 하나를 길이 2의 `uint32` 배열로 나타내는 대신, `jnp.issubdtype(key.dtype, jax.dtypes.prng_key)`를 만족하는 특별한 RNG dtype을 가진 스칼라 배열로 나타냅니다.

당분간은 {func}`jax.random.PRNGKey`로 이전 방식의 RNG 키를 계속 만들 수 있습니다:
```python
>>> key = jax.random.PRNGKey(0)
>>> key
Array([0, 0], dtype=uint32)
>>> key.shape
(2,)
>>> key.dtype
dtype('uint32')

```
이제부터 새로운 방식의 RNG 키를 {func}`jax.random.key`로 만들 수 있습니다:
```
>>> key = jax.random.key(0)
>>> key
Array((), dtype=key<fry>) overlaying:
[0 0]
>>> key.shape
()
>>> key.dtype
key<fry>

```
이 (스칼라 형태의) 배열은 원소 타입이 키(및 관련 메타데이터)라는 점을 제외하면 다른 JAX 배열과 똑같이 동작합니다. 예를 들어 {func}`jax.random.key`에 {func}`jax.vmap`을 적용해 스칼라가 아닌 키 배열도 만들 수 있습니다:
```python
>>> key_arr = jax.vmap(jax.random.key)(jnp.arange(4))
>>> key_arr
Array((4,), dtype=key<fry>) overlaying:
[[0 0]
 [0 1]
 [0 2]
 [0 3]]
>>> key_arr.shape
(4,)

```
새로운 생성자로 바꾸는 것 외에는 대부분의 PRNG 관련 코드가 예상대로 계속 동작할 것입니다. {mod}`jax.random` API에서 이전처럼 키를 계속 사용할 수 있습니다. 예를 들면 다음과 같습니다:
```python
# 분할
new_key, subkey = jax.random.split(key)

# 난수 생성
data = jax.random.uniform(key, shape=(5,))
```
하지만 모든 수치 연산이 키 배열에서 동작하는 것은 아닙니다. 이제 이런 연산은 의도적으로 오류를 일으킵니다:
```python
>>> key = key + 1  # doctest: +SKIP
Traceback (most recent call last):
TypeError: add does not accept dtypes key<fry>, int32.

```
어떤 이유로든 밑에 있는 버퍼(이전 방식의 키)를 되찾아야 한다면 {func}`jax.random.key_data`를 사용하면 됩니다:
```python
>>> jax.random.key_data(key)
Array([0, 0], dtype=uint32)

```
이전 방식의 키에 대해서는 {func}`~jax.random.key_data`가 항등 연산입니다.

## 사용자에게는 어떤 의미가 있나요?
JAX 사용자가 이 변경 때문에 지금 당장 코드를 바꿀 필요는 없습니다. 하지만 업그레이드의 가치를 느끼고 타입이 있는 키로 전환하시기를 바랍니다. 사용해 보려면 jax.random.PRNGKey()를 jax.random.key()로 바꾸세요. 이렇게 하면 코드가 깨질 수 있으며, 그 원인은 다음 몇 가지 범주 중 하나에 속합니다:

- 코드가 키에 대해 안전하지 않거나 지원되지 않는 연산(인덱싱, 산술, 전치 등. 아래의 타입 안전성 절을 참고하세요)을 수행한다면, 이 변경이 이를 잡아냅니다. 지원되지 않는 연산을 피하도록 코드를 업데이트하거나, {func}`jax.random.key_data`와 {func}`jax.random.wrap_key_data`를 사용해 원시 키 버퍼를 안전하지 않은 방식으로 조작할 수 있습니다.
- 코드에 `key.shape`에 관한 명시적인 로직이 있다면, 마지막의 키 버퍼 차원이 더 이상 형태에 명시적으로 포함되지 않는다는 점을 반영하도록 로직을 업데이트해야 할 수 있습니다.
- 코드에 `key.dtype`에 관한 명시적인 로직이 있다면, `dtypes.issubdtype(dtype, dtypes.prng_key)`처럼 RNG dtype을 다루는 새로운 공개 API를 사용하도록 업그레이드해야 합니다.
- 타입이 있는 PRNG 키를 아직 처리하지 못하는 JAX 기반 라이브러리를 호출한다면, 당분간은 `raw_key = jax.random.key_data(key)`로 원시 버퍼를 되찾을 수 있습니다. 다만 해당 라이브러리가 타입이 있는 RNG 키를 지원하게 되면 이 코드를 제거하도록 TODO를 남겨 두세요.

앞으로 언젠가는 {func}`jax.random.PRNGKey`를 지원 중단 예정(deprecated)으로 지정하고 {func}`jax.random.key`를 사용하도록 요구할 계획입니다.

### 새로운 방식의 타입이 있는 키 감지하기
객체가 새로운 방식의 타입이 있는 PRNG 키인지 확인하려면 `jax.dtypes.issubdtype` 또는 `jax.numpy.issubdtype`을 사용하면 됩니다:
```python
>>> typed_key = jax.random.key(0)
>>> jax.dtypes.issubdtype(typed_key.dtype, jax.dtypes.prng_key)
True
>>> raw_key = jax.random.PRNGKey(0)
>>> jax.dtypes.issubdtype(raw_key.dtype, jax.dtypes.prng_key)
False

```

### PRNG 키의 타입 어노테이션
이전 방식과 새로운 방식의 PRNG 키 모두에 권장하는 타입 어노테이션은 `jax.Array`입니다. PRNG 키는 `dtype`으로 다른 배열과 구별되는데, 현재는 타입 어노테이션에 JAX 배열의 dtype을 지정할 수 없습니다. 이전에는 `jax.random.KeyArray`나 `jax.random.PRNGKeyArray`를 타입 어노테이션으로 사용할 수 있었지만, 이들은 타입 검사에서 항상 `Any`의 별칭이었으므로 `jax.Array`가 훨씬 더 구체적입니다.

*참고: `jax.random.KeyArray`와 `jax.random.PRNGKeyArray`는 JAX 버전 0.4.16에서 지원 중단 예정으로 지정되었고, JAX 버전 0.4.24에서 제거되었습니다*.

### JAX 라이브러리 작성자를 위한 참고 사항
JAX 기반 라이브러리를 관리하고 있다면, 그 라이브러리의 사용자는 JAX 사용자이기도 합니다. 당분간 JAX는 {mod}`jax.random`에서 이전 방식의 "원시" 키를 계속 지원하므로, 호출하는 쪽에서는 어디에서나 이런 키가 계속 받아들여지리라 기대할 수 있다는 점을 알아 두세요. 라이브러리에서 새로운 방식의 타입이 있는 키를 요구하고 싶다면, 다음과 같은 검사로 이를 강제할 수 있습니다:
```python
from jax import dtypes

def ensure_typed_key_array(key: Array) -> Array:
  if dtypes.issubdtype(key.dtype, dtypes.prng_key):
    return key
  else:
    raise TypeError("New-style typed JAX PRNG keys required")
```

## 동기
이 변경의 두 가지 주요 동기는 사용자 정의 가능성과 안전성입니다.

### PRNG 구현 사용자 정의하기
현재 JAX는 전역으로 설정된 PRNG 알고리즘 하나로 동작합니다. PRNG 키는 부호 없는 32비트 정수의 벡터이며, jax.random API는 이를 소비해 의사 난수 스트림을 만들어 냅니다. 랭크가 더 높은 uint32 배열은 이런 키 버퍼의 배열로 해석되며, 마지막 차원이 키를 나타냅니다.

이 설계의 단점은 전역 또는 지역 설정 플래그로 선택해야 하는 대체 PRNG 구현을 도입하면서 더 분명해졌습니다. PRNG 구현마다 키 버퍼의 크기와 난수 비트를 생성하는 알고리즘이 다릅니다. 이 동작을 전역 플래그로 결정하면 오류가 발생하기 쉬우며, 프로세스 전체에서 키 구현을 둘 이상 사용할 때는 특히 그렇습니다.

새로운 방식에서는 구현을 PRNG 키 타입의 일부로, 즉 키 배열의 원소 타입에 담습니다. 다음은 새로운 키 API를 사용해, 기본 구현인 threefry2x32(순수 Python으로 구현되어 JAX로 컴파일됩니다)와 기본값이 아닌 rbg 구현(XLA의 난수 비트 생성 연산 하나에 대응합니다)으로 의사 난수 값을 생성하는 예입니다:
```python
>>> key = jax.random.key(0, impl='threefry2x32')  # 기본 구현입니다
>>> key
Array((), dtype=key<fry>) overlaying:
[0 0]
>>> jax.random.uniform(key, shape=(3,))
Array([0.947667  , 0.9785799 , 0.33229148], dtype=float32)

>>> key = jax.random.key(0, impl='rbg')
>>> key
Array((), dtype=key<rbg>) overlaying:
[0 0 0 0]
>>> jax.random.uniform(key, shape=(3,))
Array([0.39904642, 0.8805201 , 0.73571277], dtype=float32)

```

### 안전한 PRNG 키 사용
PRNG 키는 원칙적으로 키 파생(예: 분할)과 난수 생성이라는 몇 가지 연산만 지원하도록 만들어졌습니다. PRNG는 키를 올바르게 분할하고 모든 키를 한 번씩만 소비한다는 조건에서 독립적인 의사 난수를 생성하도록 설계되었습니다.

이와 다른 방식으로 키 데이터를 조작하거나 소비하는 코드는 실수로 생긴 버그인 경우가 많으며, 키 배열을 원시 uint32 버퍼로 나타내다 보니 이런 식으로 잘못 사용하기 쉬웠습니다. 다음은 실제로 마주친 잘못된 사용 사례 몇 가지입니다:

#### 키 버퍼 인덱싱
밑에 있는 정수 버퍼에 접근할 수 있으면 표준적이지 않은 방식으로 키를 파생시키려고 시도하기 쉽고, 때로는 예상치 못한 나쁜 결과를 낳습니다:

```{code-block} python
:class: red-background
# 잘못된 예
key = random.PRNGKey(999)
new_key = random.PRNGKey(key[1])  # 원래 키와 똑같습니다!
```
```{code-block} python
:class: green-background
# 올바른 예
key = random.PRNGKey(999)
key, new_key = random.split(key)
```
이 키가 `random.key(999)`로 만든 새로운 방식의 타입이 있는 키였다면, 키 버퍼를 인덱싱할 때 오류가 발생했을 것입니다.

#### 키 산술 연산

키 산술 연산도 마찬가지로 다른 키에서 키를 파생시키는 위험한 방법입니다. {func}`jax.random.split`이나 {func}`jax.random.fold_in`을 거치지 않고 키 데이터를 직접 조작해 키를 파생시키면, PRNG 구현에 따라서는 배치 안에서 서로 상관된 난수를 생성할 수도 있는 키 배치가 만들어집니다:
```{code-block} python
:class: red-background
# 잘못된 예
key = random.PRNGKey(0)
batched_keys = key + jnp.arange(10, dtype=key.dtype)[:, None]
```
```{code-block} python
:class: green-background
# 올바른 예
key = random.PRNGKey(0)
batched_keys = random.split(key, 10)
```
`random.key(0)`으로 만든 새로운 방식의 타입이 있는 키는 키에 대한 산술 연산을 금지해 이 문제를 해결합니다.

#### 의도치 않은 키 버퍼 전치

이전 방식의 "원시" 키 배열에서는 배치(앞쪽) 차원과 키 버퍼(마지막) 차원을 실수로 뒤바꾸기 쉽습니다. 이 경우에도 서로 상관된 의사 난수를 만드는 키가 나올 수 있습니다. 그동안 보아 온 패턴을 간추리면 다음과 같습니다:
```{code-block} python
:class: red-background
# 잘못된 예
keys = random.split(random.PRNGKey(0))
data = jax.vmap(random.uniform, in_axes=1)(keys)
```
```{code-block} python
:class: green-background
# 올바른 예
keys = random.split(random.PRNGKey(0))
data = jax.vmap(random.uniform, in_axes=0)(keys)
```
여기 있는 버그는 알아채기 어렵습니다. 이 코드는 `in_axes=1`에 대해 매핑하므로 배치에 있는 각 키 버퍼에서 원소를 하나씩 가져와 조합해 새로운 키를 만듭니다. 이렇게 만들어진 키는 서로 다르지만, 사실상 표준적이지 않은 방식으로 "파생된" 것입니다. 앞에서와 마찬가지로 PRNG는 이런 키 배치에서 독립적인 난수 스트림을 만들도록 설계되거나 테스트되지 않았습니다.

`random.key(0)`으로 만든 새로운 방식의 타입이 있는 키는 개별 키의 버퍼 표현을 숨기고 키를 키 배열의 불투명한 원소로 다루어 이 문제를 해결합니다. 키 배열에는 인덱싱하거나 전치하거나 매핑할 마지막 "버퍼" 차원이 없습니다.

#### 키 재사용
{mod}`numpy.random` 같은 상태 기반 PRNG API와 달리, JAX의 함수형 PRNG는 키가 사용되었을 때 이를 암묵적으로 갱신하지 않습니다.
```{code-block} python
:class: red-background
# 잘못된 예
key = random.PRNGKey(0)
x = random.uniform(key, (100,))
y = random.uniform(key, (100,))  # 똑같은 값이 나옵니다!
```
```{code-block} python
:class: green-background
# 올바른 예
key = random.PRNGKey(0)
key1, key2 = random.split(random.key(0))
x = random.uniform(key1, (100,))
y = random.uniform(key2, (100,))
```
의도하지 않은 키 재사용을 감지하고 막는 도구를 활발히 개발하고 있습니다. 아직 진행 중인 작업이지만, 이 도구는 타입이 있는 키 배열에 의존합니다. 지금 타입이 있는 키로 업그레이드해 두면 앞으로 이런 안전 기능이 만들어지는 대로 도입할 수 있습니다.

## 타입이 있는 PRNG 키의 설계
타입이 있는 PRNG 키는 JAX 안에서 확장 dtype(extended dtype)의 인스턴스로 구현되며, 새로운 PRNG dtype은 확장 dtype의 하위 dtype입니다.

### 확장 dtype
사용자 관점에서 확장 dtype dt는 다음과 같은 속성을 드러냅니다:

- `jax.dtypes.issubdtype(dt, jax.dtypes.extended)`가 `True`를 반환합니다. 어떤 dtype이 확장 dtype인지 감지할 때 사용해야 하는 공개 API입니다.
- 클래스 수준 속성 `dt.type`이 있으며, 이 속성은 `numpy.generic` 계층에 속하는 타입 클래스를 반환합니다. 이는 `np.dtype('int32').type`이 `numpy.int32`를 반환하는 것과 비슷합니다. 이 값은 dtype이 아니라 스칼라 타입이며 `numpy.generic`의 서브클래스입니다.
- NumPy 스칼라 타입과 달리 `dt.type` 스칼라 객체의 인스턴스화는 허용하지 않습니다. 이는 스칼라 값을 0차원 배열로 나타내기로 한 JAX의 결정에 따른 것입니다.

비공개 구현 관점에서 확장 dtype은 다음과 같은 속성을 가집니다:

- 그 타입은 확장 dtype에 사용되는 비공개 기반 클래스 `jax._src.dtypes.ExtendedDtype`의 서브클래스입니다. `ExtendedDtype`의 인스턴스는 `np.dtype('int32')` 같은 `np.dtype`의 인스턴스에 대응합니다.
- 비공개 속성 `_rules`가 있어서 특정 연산에서 dtype이 어떻게 동작할지 정의할 수 있습니다. 예를 들어 `dtype`이 확장 dtype이면 `jax.lax.full(shape, fill_value, dtype)`은 `dtype._rules.full(shape, fill_value, dtype)`에 처리를 위임합니다.

PRNG에 그치지 않고 일반적인 확장 dtype을 도입하는 이유는 무엇일까요? 내부의 다른 곳에서도 같은 확장 dtype 메커니즘을 재사용하기 때문입니다. 예를 들어 동적 형태에 관한 실험적 작업에 사용되는 유계 정수 타입인 `jax._src.core.bint` 객체도 확장 dtype입니다. 최근 JAX 버전에서는 이 객체가 위의 속성을 만족합니다([jax/_src/core.py#L1789-L1802](https://github.com/jax-ml/jax/blob/jax-v0.4.14/jax/_src/core.py#L1789-L1802)를 참고하세요).

### PRNG dtype
PRNG dtype은 확장 dtype의 특수한 경우로 정의됩니다. 구체적으로 이 변경에서는 다음과 같은 속성을 가진 새로운 공개 스칼라 타입 클래스 jax.dtypes.prng_key를 도입합니다:
```python
>>> jax.dtypes.issubdtype(jax.dtypes.prng_key, jax.dtypes.extended)
True

```
따라서 PRNG 키 배열은 다음과 같은 속성을 가진 dtype을 갖습니다:
```python
>>> key = jax.random.key(0)
>>> jax.dtypes.issubdtype(key.dtype, jax.dtypes.extended)
True
>>> jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key)
True

```
또한 확장 dtype 전반에 대해 설명한 `key.dtype._rules` 외에도, PRNG dtype은 PRNG 구현을 정의하는 메타데이터가 담긴 `key.dtype._impl`을 정의합니다. PRNG 구현은 현재 비공개 클래스인 `jax._src.prng.PRNGImpl`로 정의됩니다. 지금은 `PRNGImpl`을 공개 API로 의도하지 않지만, 완전한 사용자 정의 PRNG 구현을 허용하기 위해 조만간 이를 재검토할 수도 있습니다.

## 진행 상황
다음은 위 설계를 구현하는 주요 풀 리퀘스트의 일부 목록입니다. 주 추적 이슈는 {jax-issue}`9263`입니다.

- `PRNGImpl`을 통한 교체 가능한 PRNG 구현: {jax-issue}`#6899`
- dtype 없이 `PRNGKeyArray` 구현: {jax-issue}`#11952`
- `PRNGKeyArray`에 `_rules` 속성을 가진 "사용자 정의 원소" dtype 속성 추가: {jax-issue}`#12167`
- "사용자 정의 원소 타입"의 이름을 "불투명 dtype"으로 변경: {jax-issue}`#12170`
- 불투명 dtype 인프라를 사용하도록 `bint` 리팩터링: {jax-issue}`#12707`
- 타입이 있는 키를 직접 만드는 `jax.random.key` 추가: {jax-issue}`#16086`
- `key`와 `PRNGKey`에 `impl` 인자 추가: {jax-issue}`#16589`
- "불투명 dtype"의 이름을 "확장 dtype"으로 변경하고 `jax.dtypes.extended` 정의: {jax-issue}`#16824`
- `jax.dtypes.prng_key`를 도입하고 PRNG dtype을 확장 dtype으로 통합: {jax-issue}`#16781`
- 레거시(원시) PRNG 키를 사용할 때 경고나 오류를 발생시키는 `jax_legacy_prng_key` 플래그 추가: {jax-issue}`#17225`
