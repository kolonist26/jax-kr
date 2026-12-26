---
jupytext:
  formats: md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

```{code-cell}
:tags: [remove-cell]

# 아래 코드 셀에 나타나는 트레이스백을 간결하게 만듭니다.
%xmode minimal
```

(jax-101-pytrees)=
# Pytree

<!--* freshness: { reviewed: '2026-09-14' } *-->

JAX의 함수와 변환은 배열을 대상으로 동작하지만, 프로그램은 더 풍부한 구조를 주고받습니다. 신경망의 파라미터는 의미 있는 이름이 붙은 배열의 딕셔너리일 수 있고, 데이터셋은 딕셔너리의 리스트일 수 있습니다. JAX는 이런 중첩 구조를 기본으로 지원하며, 이를 **pytree**라고 부릅니다. 이 페이지에서는 pytree라는 추상화와 pytree를 다루는 유틸리티, 그리고 자주 만나는 함정과 패턴을 설명합니다.

## Pytree란?

Pytree는 재귀적인 구조입니다. *리프*(leaf)이거나, 자식이 pytree인 컨테이너, 즉 *노드*(node)입니다. 컨테이너는 리스트, 튜플, 딕셔너리일 수 있고 얼마든지 중첩할 수 있습니다. 배열처럼 컨테이너가 아닌 것은 모두 리프입니다.

다음은 몇 가지 pytree의 예입니다. {func}`jax.tree.leaves`를 사용해 각 pytree를 평탄화한 리프를 추출합니다:

```{code-cell}
import jax
import jax.numpy as jnp

example_trees = [
    [1, 'a', object()],
    (1, (2, 3), ()),
    [1, {'k1': 2, 'k2': (3, 4)}, 5],
    {'a': 2, 'b': (2, 3)},
    jnp.array([1, 2, 3]),
]

# 각 pytree의 리프 개수를 출력합니다.
for pytree in example_trees:
  leaves = jax.tree.leaves(pytree)
  print(f"{repr(pytree):<45} has {len(leaves)} leaves: {leaves}")
```

어떤 타입이 컨테이너로 취급되는지는 *pytree 레지스트리*가 결정합니다. 레지스트리에는 기본적으로 리스트, 튜플, 딕셔너리(그리고 `namedtuple`이나 `OrderedDict` 같은 몇몇 친척)가 들어 있습니다. 레지스트리에 없는 타입의 객체는 모두 리프로 취급됩니다. 레지스트리는 사용자 정의 클래스로 확장할 수 있으며, Flax와 Equinox 같은 라이브러리는 이 방법으로 모델 전체를 pytree로 만듭니다({ref}`jax-101-custom-pytrees`).

개념적으로 모든 pytree는 **리프**(데이터)와 **treedef**(구조)라는 두 부분으로 나눌 수 있습니다. {func}`jax.tree.flatten`은 둘로 나누고, {func}`jax.tree.unflatten`은 다시 조립합니다:

```{code-cell}
params = {'W': jnp.zeros((2, 3)), 'b': jnp.zeros(3)}

leaves, treedef = jax.tree.flatten(params)
print(leaves)
print(treedef)
print(jax.tree.unflatten(treedef, leaves))
```

JAX 변환은 이러한 평탄화와 복원을 통해 pytree를 지원합니다. 내부적으로는 배열의 평평한 리스트를 대상으로 동작한 다음, 그 결과를 원래 구조로 다시 조립합니다. Pytree는 DAG나 일반 그래프가 아니라 진짜 트리입니다. 같은 객체가 두 곳에 나타나면 JAX는 둘을 서로 독립적인 것으로 취급하며, pytree에는 순환 참조가 있을 수 없습니다.

## 자주 쓰는 pytree 함수

Pytree 유틸리티는 {mod}`jax.tree`에 있습니다(더 저수준인 버전은 {mod}`jax.tree_util`에 있습니다). 가장 많이 쓰게 될 함수는 {func}`jax.tree.map`으로, Python의 `map`처럼 동작하지만 pytree 전체를 대상으로 합니다:

```{code-cell}
list_of_lists = [
    [1, 2, 3],
    [1, 2],
    [1, 2, 3, 4]
]

jax.tree.map(lambda x: x * 2, list_of_lists)
```

{func}`jax.tree.map`으로 여러 pytree에 함수를 한꺼번에 매핑할 수도 있습니다. 이때 구조가 정확히 일치해야 합니다. 즉 리스트는 길이가 같아야 하고, 딕셔너리는 키가 같아야 합니다:

```{code-cell}
another_list_of_lists = list_of_lists
jax.tree.map(lambda x, y: x + y, list_of_lists, another_list_of_lists)
```

그 밖에 유용한 함수로는 리프에 대해 리덕션(reduction)를 수행하는 {func}`jax.tree.reduce`와 treedef를 추출하는 {func}`jax.tree.structure`가 있습니다. 전체 목록은 {mod}`jax.tree` 문서를 참고하세요.

## Pytree와 JAX 변환

모든 JAX 변환은 입력과 출력이 배열의 pytree인 함수를 받습니다. 파라미터 딕셔너리에 대한 미분도 그대로 동작하며, 기울기는 같은 구조의 딕셔너리로 반환됩니다:

```{code-cell}
def loss(params, x):
  pred = jnp.dot(x, params['W']) + params['b']
  return jnp.sum(pred ** 2)

params = {'W': jnp.ones(3), 'b': 0.5}
x = jnp.array([[1., 2., 3.],
               [4., 5., 6.]])

jax.grad(loss)(params, x)
```

이 패턴 덕분에 JAX를 머신러닝에 실용적으로 쓸 수 있습니다. 파라미터를 pytree에 넣으면 `jax.grad`가 그에 대응하는 기울기 pytree를 만들고, `jax.tree.map`이 업데이트를 적용합니다. 다음은 작은 다층 퍼셉트론을 학습시키는 완전한 예제입니다:

```{code-cell}
import numpy as np

def init_mlp_params(layer_widths):
  params = []
  for n_in, n_out in zip(layer_widths[:-1], layer_widths[1:]):
    params.append(
        dict(weights=np.random.normal(size=(n_in, n_out)) * np.sqrt(2/n_in),
             biases=np.ones(shape=(n_out,)))
    )
  return params

params = init_mlp_params([1, 128, 128, 1])
```

`jax.tree.map`을 사용해 만든 파라미터의 형태(shape)를 확인할 수 있습니다:

```{code-cell}
jax.tree.map(lambda x: x.shape, params)
```

이제 순방향 패스, 손실, 업데이트 스텝을 정의합니다:

```{code-cell}
def forward(params, x):
  *hidden, last = params
  for layer in hidden:
    x = jax.nn.relu(x @ layer['weights'] + layer['biases'])
  return x @ last['weights'] + last['biases']

def loss_fn(params, x, y):
  return jnp.mean((forward(params, x) - y) ** 2)

LEARNING_RATE = 0.0001

def update(params, x, y):
  # `grads`는 `params`와 구조가 같은 pytree입니다.
  grads = jax.grad(loss_fn)(params, x, y)
  # SGD 업데이트는 대응하는 두 pytree에 대한 tree.map 한 번입니다.
  return jax.tree.map(
      lambda p, g: p - LEARNING_RATE * g, params, grads
  )
```

```{code-cell}
x = np.random.normal(size=(128, 1))
y = x ** 2

for _ in range(100):
  params = update(params, x, y)

print(loss_fn(params, x, y))
```

(실제 학습 루프에서는 `update`를 `jax.jit`으로 감싸 빠르게 만듭니다. {ref}`jax-201-jit`을 참고하세요.)

### 변환의 매개변수도 pytree일 수 있습니다

{func}`jax.vmap`의 `in_axes`와 `out_axes`처럼 입력을 가리키는 일부 변환 매개변수는 그 자체가 pytree일 수 있으며, 인자의 구조와 대응됩니다. 예를 들어 두 번째 인자가 딕셔너리인 함수에 다음과 같이 쓰면:

```python
vmap(f, in_axes=(0, {"k1": 0, "k2": None}))
```

첫 번째 인자와 `k1`은 맨 앞 축에 대해 매핑하고 `k2`는 브로드캐스팅합니다. 이러한 매개변수 pytree는 인자 구조의 *접두부*(prefix)일 수도 있습니다. 이 경우 값 하나가 하위 트리 전체에 적용됩니다:

```python
vmap(f, in_axes=(0, 0))   # 다음과 같음: (0, {"k1": 0, "k2": 0})
vmap(f, in_axes=0)        # 이것도 같음: (0, {"k1": 0, "k2": 0})
```

리프 하나로 된 지정인 `in_axes=0`이 바로 익숙한 기본값으로, 모든 것을 맨 앞 축에 대해 매핑하라는 뜻입니다.

## 명시적인 키 경로

Pytree의 각 리프에는 *키 경로*(key path)가 있습니다. 루트에서 그 리프에 도달하기까지 따라가는 키의 시퀀스입니다. 디버깅을 하거나, 파라미터별 로깅처럼 리프의 이름이 필요한 작업을 할 때 유용합니다. 키 경로 유틸리티는 {mod}`jax.tree_util`에 있습니다:

```{code-cell}
import collections

ATuple = collections.namedtuple("ATuple", ('name',))

tree = [1, {'k1': 2, 'k2': (3, 4)}, ATuple('foo')]
flattened, _ = jax.tree_util.tree_flatten_with_path(tree)

for key_path, value in flattened:
  print(f'Value of tree{jax.tree_util.keystr(key_path)}: {value}')
```

마찬가지로 {func}`jax.tree_util.tree_map_with_path`는 {func}`jax.tree.map`처럼 동작하면서 키 경로를 추가 인자로 전달합니다.

(jax-101-custom-pytrees)=
## 커스텀 pytree 노드

기본적으로 pytree 레지스트리에 없는 타입은, 내부에 배열을 담고 있는 컨테이너 같은 클래스라 하더라도 모두 리프로 취급됩니다:

```{code-cell}
class Special:
  def __init__(self, name, x, y):
    self.name = name
    self.x = x
    self.y = y

jax.tree.leaves([Special('a', 0, 1), Special('b', 2, 4)])
```

두 `Special` 객체 자체가 리프입니다. 따라서 *의도했던* 내용물에 매핑하려고 하면 실패합니다:

```{code-cell}
:tags: [raises-exception]

jax.tree.map(lambda x: x + 1, [Special('a', 0, 1), Special('b', 2, 4)])
```

직접 만든 클래스가 컨테이너로 동작하게 하려면 {func}`jax.tree_util.register_pytree_node`로 등록하면서 함수 한 쌍을 제공하세요. 하나는 인스턴스를 `(children, aux_data)`로 *평탄화*하는 함수이고, 다른 하나는 그 조각들을 다시 인스턴스로 *복원*하는 함수입니다. `name`은 배열 데이터가 아니라 정적 메타데이터이므로 `aux_data`에 넣습니다:

```{code-cell}
from jax.tree_util import register_pytree_node

class RegisteredSpecial(Special):
  def __repr__(self):
    return f"RegisteredSpecial({self.name!r}, x={self.x}, y={self.y})"

def special_flatten(v):
  children = (v.x, v.y)  # 재귀적으로 순회하는 동적 내용물
  aux_data = v.name      # treedef에 저장되는 정적 메타데이터
  return children, aux_data

def special_unflatten(aux_data, children):
  return RegisteredSpecial(aux_data, *children)

register_pytree_node(RegisteredSpecial, special_flatten, special_unflatten)

jax.tree.map(lambda x: x + 1,
             [RegisteredSpecial('a', 0, 1), RegisteredSpecial('b', 2, 4)])
```

이 역할 분담은 중요합니다. `children`에는 *동적* 값(배열과 하위 pytree)을, `aux_data`에는 *정적* 메타데이터를 담아야 합니다. 보조 데이터는 treedef의 일부가 되고, JAX는 (예를 들어 두 pytree의 구조가 같은지 판단할 때) treedef를 비교하고 해시합니다. 따라서 보조 데이터는 의미 있는 동등 비교와 해싱을 지원해야 합니다.

일단 등록하고 나면, 변환을 포함해 pytree를 지원하는 모든 기능에서 이 타입을 쓸 수 있습니다. 다음은 `jax.grad`로 `RegisteredSpecial` 입력에 대해 미분하고, 그에 대응하는 `RegisteredSpecial` 형태로 기울기를 반환받는 예입니다:

```{code-cell}
jax.grad(lambda s: s.x ** 2 + s.y)(RegisteredSpecial('a', 3.0, 4.0))
```

다른 방법으로, 클래스에 적절한 `tree_flatten`과 `tree_unflatten` 메서드를 정의하고 {func}`~jax.tree_util.register_pytree_node_class`로 데코레이트할 수도 있습니다:

```{code-cell}
from jax.tree_util import register_pytree_node_class

@register_pytree_node_class
class RegisteredSpecial2(Special):
  def __repr__(self):
    return f"RegisteredSpecial2({self.name!r}, x={self.x}, y={self.y})"

  def tree_flatten(self):
    children = (self.x, self.y)
    aux_data = self.name
    return (children, aux_data)

  @classmethod
  def tree_unflatten(cls, aux_data, children):
    return cls(aux_data, *children)

jax.tree.map(lambda x: x + 1,
             [RegisteredSpecial2('a', 0, 1), RegisteredSpecial2('b', 2, 4)])
```

일부 표준 Python 컨테이너는 미리 등록되어 있습니다. 예를 들어 `NamedTuple` 하위 클래스는 등록하지 않아도 동작합니다. 하지만 메타데이터로 의도했던 필드까지 포함해 *모든* 필드가 자식이 됩니다:

```{code-cell}
from typing import NamedTuple, Any

class MyOtherContainer(NamedTuple):
  name: str
  a: Any
  b: Any

jax.tree.leaves([MyOtherContainer('Alice', 1, 2),
                 MyOtherContainer('Bob', 4, 5)])
```

이름인 `'Alice'`와 `'Bob'`이 리프로 나타납니다. 변환이 이를 배열 데이터로 다루려고 하는 순간 문제가 됩니다.

### 데이터클래스 등록하기

`NamedTuple` 하위 클래스와 달리 `@dataclass`로 데코레이트한 클래스는 자동으로 pytree 노드가 되지 *않습니다*. 하지만 {func}`jax.tree_util.register_dataclass`로 쉽게 등록할 수 있습니다. 이 함수는 어떤 필드가 데이터이고 어떤 필드가 정적 메타데이터인지 명시적으로 지정할 수 있게 해 주므로, 앞서 본 메타데이터 문제도 해결합니다:

```{code-cell}
from dataclasses import dataclass
import functools

@functools.partial(jax.tree_util.register_dataclass,
                   data_fields=['a', 'b'],
                   meta_fields=['name'])
@dataclass
class MyDataclassContainer:
  name: str
  a: Any
  b: Any

jax.tree.leaves([
    MyDataclassContainer('apple', 5.3, 1.2),
    MyDataclassContainer('banana', jnp.zeros(4), -1.0),
])
```

`name` 필드는 리프에 나타나지 않습니다. `meta_field`이므로 앞의 `aux_data`처럼 treedef에 담깁니다(따라서 해시 가능해야 합니다). 이 구분은 메타 필드를 정적 인자처럼 다루는 `jax.jit`에서 다시 중요해집니다({ref}`jax-201-jit-static-arguments`). 그래서 `MyDataclassContainer`는 JIT 컴파일된 함수에 바로 전달할 수 있습니다:

```{code-cell}
@jax.jit
def f(x: MyDataclassContainer | MyOtherContainer):
  return x.a + x.b

# 잘 동작합니다! `mdc.name`은 정적입니다.
mdc = MyDataclassContainer('mdc', 1, 2)
y = f(mdc)
```

이를 `NamedTuple` 하위 클래스인 `MyOtherContainer`와 비교해 보세요. `name` 필드가 pytree 리프이므로 `jit`은 이를 {class}`jax.Array`로 변환할 수 있다고 기대하고, 다음 코드는 오류를 일으킵니다:

```{code-cell}
:tags: [raises-exception]

moc = MyOtherContainer('moc', 1, 2)
y = f(moc)
```

### 예상치 못한 값으로 초기화되는 경우

커스텀 pytree 노드를 작성할 때 주의할 점이 하나 있습니다. JAX 변환은 때때로 실제 내용물 대신 자리 표시자 객체를 넣어 여러분이 만든 타입의 인스턴스를 생성합니다. 따라서 `__init__`과 복원 함수에서는 입력 검증이나 배열 변환을 피해야 합니다. 예를 들면 다음과 같습니다:

```{code-cell}
:tags: [raises-exception]

class MyTree:
  def __init__(self, a):
    self.a = jnp.asarray(a)

register_pytree_node(MyTree, lambda tree: ((tree.a,), None),
    lambda _, args: MyTree(*args))

tree = MyTree(jnp.arange(5.0))

jax.jacobian(lambda x: x)(tree)  # 오류: `MyTree`에 자리 표시자가 전달됩니다.
```

여기서 트리를 트리로 매핑하는 함수의 야코비안은 트리의 트리로 정의됩니다. JAX 내부에서는 자리 표시자 값으로 복원 함수를 호출해 이 구조를 만드는데, 이 값이 `MyTree.__init__`에 전달됩니다.

이를 피하는 방법은 두 가지입니다. 첫째, 커스텀 pytree 클래스의 `__init__`과 `__new__` 메서드에서 배열 변환과 그 밖의 입력 검증을 생략하거나, 자리 표시자 값을 예상하고 처리하도록 합니다:

```{code-cell}
class MyTree:
  def __init__(self, a):
    if not (type(a) is object or a is None or isinstance(a, MyTree)):
      a = jnp.asarray(a)
    self.a = a
```

둘째, `tree_unflatten` 함수에서 `__init__`을 아예 호출하지 않는 방법이 있습니다. 이 방법을 택한다면 코드가 바뀔 때 `tree_unflatten`이 `__init__`과 계속 일치하도록 관리하세요:

```{code-cell}
def tree_unflatten(aux_data, children):
  del aux_data  # 이 클래스에서는 사용하지 않습니다.
  obj = object.__new__(MyTree)
  obj.a = children[0]
  return obj
```

## 자주 만나는 pytree 함정

### pytree 노드를 리프로 착각하기

실수로 *노드*를 *리프*처럼 다루지 않도록 조심하세요. 예를 들어 배열의 `.shape`는 튜플이며, 튜플은 리프가 아니라 pytree 노드입니다:

```{code-cell}
a_tree = [jnp.zeros((2, 3)), jnp.zeros((3, 4))]

# 0 대신 1로 채운 pytree를 새로 만들어 봅니다.
shapes = jax.tree.map(lambda x: x.shape, a_tree)
jax.tree.map(jnp.ones, shapes)
```

이 코드는 `jnp.ones`를 `(2, 3)`에 호출하지 않고 `2`와 `3`에 따로 호출했습니다. 튜플이 트리 구조의 일부가 되었기 때문입니다. 해결 방법은 목적에 따라 다릅니다. 중간의 `tree.map`을 피하거나, `is_leaf` 인자로 `tree.map`에 튜플을 리프로 다루도록 알려 주세요:

```{code-cell}
jax.tree.map(jnp.ones, shapes, is_leaf=lambda x: isinstance(x, tuple))
```

### `None`은 리프가 아니라 빈 노드입니다

`jax.tree` 함수는 `None`을 빈 노드로 취급합니다. 즉 리프가 없습니다:

```{code-cell}
jax.tree.leaves([None, None, None])
```

`None` 값을 리프로 다루려면 이번에도 `is_leaf`를 사용하세요:

```{code-cell}
jax.tree.leaves([None, None, None], is_leaf=lambda x: x is None)
```

### 딕셔너리 키는 정렬할 수 있어야 합니다

딕셔너리는 키를 *정렬한* 순서로 평탄화됩니다. 따라서 pytree 구조는 삽입 순서가 아니라 키의 집합에만 의존합니다. 그러므로 `int`와 `str`처럼 서로 순서를 비교할 수 없는 키 타입을 섞으면 오류가 발생합니다:

```{code-cell}
:tags: [raises-exception]

jax.tree.map(lambda x: x + 1, {1: 7, "y": 42})
```

키를 정렬할 수 없다면 삽입 순서대로 평탄화되는 `collections.OrderedDict`를 사용하거나 커스텀 노드 타입을 등록하세요.

## 자주 쓰는 pytree 패턴

### 트리의 리스트를 리스트의 트리로 전치하기

트리의 리스트를 리스트의 트리로 바꾸는 관용적인 방법은 가변 인자 함수와 함께 `jax.tree.map`을 사용하는 것입니다:

```{code-cell}
def tree_transpose(list_of_trees):
  """Converts a list of trees of identical structure into a single tree of lists."""
  return jax.tree.map(lambda *xs: list(xs), *list_of_trees)

# 데이터셋을 행 우선에서 열 우선으로 변환합니다.
episode_steps = [dict(t=1, obs=3), dict(t=2, obs=4)]
tree_transpose(episode_steps)
```

더 복잡한 전치에는 안쪽과 바깥쪽 구조를 명시적으로 지정할 수 있는 {func}`jax.tree.transpose`를 사용하세요.

## 다음 단계

배열, 변환, pytree만으로도 JAX에서 대부분의 순수 계산을 표현할 수 있습니다. 남은 주제는 두 가지, 의사 난수({ref}`jax-101-random`)와 상태를 가진 계산({ref}`jax-101-state`)입니다.
