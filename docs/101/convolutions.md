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

(jax-101-convolutions)=
# 합성곱

<!--* freshness: { reviewed: '2026-08-26' } *-->

기본적인 합성곱 연산을 위해 JAX는 NumPy 및 SciPy 방식의 인터페이스를 제공합니다. {func}`jax.numpy.convolve`({func}`jax.numpy.correlate`도 함께)와 {func}`jax.scipy.signal.convolve`(2D 및 상관(correlation) 변형도 함께)입니다. 이 함수들은 NumPy와 SciPy의 대응 함수와 똑같이 동작하며, 설명은 각 API 문서에 있습니다.

이 페이지에서는 일반적인 경우, 즉 심층 신경망에 쓰이는 배치 N차원 합성곱을 다룹니다. 이 합성곱은 {func}`jax.lax.conv_general_dilated`로 계산합니다. 매우 일반적인 함수이고 사용법이 바로 와닿지는 않으므로, 자주 쓰는 사례를 하나씩 살펴보겠습니다.

여러 합성곱 연산자를 두루 살펴보려면 [딥러닝을 위한 합성곱 산술 가이드(A guide to convolution arithmetic for deep learning)](https://arxiv.org/abs/1603.07285)를 읽어 보기를 적극 권합니다.

## 준비: 커널과 이미지

간단한 대각선 엣지 커널과, 이 커널로 합성곱할 색색의 사각형이 있는 합성 이미지를 정의해 봅시다:

```{code-cell}
import matplotlib.pyplot as plt
import numpy as np

import jax.numpy as jnp
from jax import lax

# 2D 커널 - HWIO 레이아웃
kernel = jnp.zeros((3, 3, 3, 3), dtype=jnp.float32)
kernel += jnp.array([[1, 1, 0],
                     [1, 0,-1],
                     [0,-1,-1]])[:, :, jnp.newaxis, jnp.newaxis]

# NHWC 레이아웃
img = jnp.zeros((1, 200, 198, 3), dtype=jnp.float32)
for k in range(3):
  x = 30 + 60*k
  y = 20 + 60*k
  img = img.at[0, x:x+10, y:y+10, k].set(1.0)

fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(kernel[:, :, 0, 0])
ax[0].set_title('edge conv kernel')
ax[1].imshow(img[0])
ax[1].set_title('original image');
```

## 차원 번호가 차원 레이아웃을 정의합니다

{func}`~jax.lax.conv_general_dilated`에서 중요한 인자는 축 레이아웃을 지정하는 3-튜플 (입력 레이아웃, 커널 레이아웃, 출력 레이아웃)입니다. 각 문자의 의미는 다음과 같습니다

 - **N** - 배치 차원
 - **H** - 공간 높이
 - **W** - 공간 너비
 - **C** - 채널 차원
 - **I** - 커널의 *입력* 채널 차원
 - **O** - 커널의 *출력* 채널 차원

여기서는 위의 배열에 맞춰 **NHWC** 이미지와 **HWIO** 커널 규칙을 사용합니다:

```{code-cell}
dn = lax.conv_dimension_numbers(img.shape,     # 형태가 아니라 ndim만 중요함
                                kernel.shape,  # 형태가 아니라 ndim만 중요함
                                ('NHWC', 'HWIO', 'NHWC'))  # 중요한 부분
print(dn)
```

차원 번호를 준비했으니 기본적인 합성곱을 해 봅시다. `'SAME'` 패딩은 공간 형태를 유지합니다:

```{code-cell}
out = lax.conv_general_dilated(img,    # lhs = 이미지 텐서
                               kernel, # rhs = 합성곱 커널 텐서
                               (1,1),  # 윈도 스트라이드
                               'SAME', # 패딩 모드
                               (1,1),  # lhs/이미지 팽창
                               (1,1),  # rhs/커널 팽창
                               dn)     # 차원 번호
print("out shape: ", out.shape)
plt.imshow(np.array(out)[0,:,:,0]);
```

스트라이드는 출력을 다운샘플링합니다. 윈도 스트라이드가 `(2,2)`이면 출력의 공간 크기가 절반이 됩니다(패딩을 전혀 적용하지 않는 `'VALID'` 패딩을 쓰면 더 작아집니다):

```{code-cell}
out = lax.conv_general_dilated(img, kernel,
                               (2,2),  # 윈도 스트라이드
                               'SAME', (1,1), (1,1), dn)
print("out shape: ", out.shape, " <-- half the size")
plt.imshow(np.array(out)[0,:,:,0]);
```

커널(rhs) 팽창(dilation)은 커널 원소 사이의 간격을 벌려 *아트루스*(atrous) 또는 *팽창* 합성곱을 만듭니다. 여기서는 효과가 뚜렷이 보이도록 팽창을 지나치게 크게 했습니다:

```{code-cell}
out = lax.conv_general_dilated(img, kernel,
                               (1,1), 'VALID',
                               (1,1),
                               (12,12),  # rhs/커널 팽창
                               dn)
print("out shape: ", out.shape)
plt.imshow(np.array(out)[0,:,:,0]);
```

```{note}
JAX는 차원 번호를 받는 대신 레이아웃 규칙을 고정한 편의 함수 `lax.conv`와 `lax.conv_with_general_padding`도 제공합니다. 이 함수들은 **NCHW** 이미지와 **OIHW** 커널을 가정합니다.
```

## 전치 합성곱

전치 합성곱(디컨볼루션 또는 분수 스트라이드 합성곱이라고도 합니다)은 다운샘플링이 아니라 업샘플링을 합니다. 스트라이드를 적용한 합성곱의 전치이며, 스트라이드 합성곱의 역방향 패스가 계산하는 것이 바로 이 연산입니다. JAX에서는 {func}`jax.lax.conv_transpose`로 직접 사용할 수 있습니다:

```{code-cell}
out = lax.conv_transpose(img, kernel,
                         (2,2),   # 전치할 합성곱의 스트라이드
                         'SAME',
                         dimension_numbers=dn,
                         transpose_kernel=True)
print("out shape: ", out.shape, "<-- larger than the input")
plt.imshow(np.array(out)[0,:,:,0]);
```

내부적으로 이것은 또 하나의 `conv_general_dilated`입니다. 전치 합성곱은 커널을 180° 회전하고 *lhs*(입력) 팽창을 더한 것으로, lhs 팽창은 입력 값 사이의 간격을 벌립니다:

```{code-cell}
# 전치 합성곱 = 커널 180도 회전 + LHS 팽창
kernel_rot = jnp.rot90(jnp.rot90(kernel, axes=(0,1)), axes=(0,1))
manual = lax.conv_general_dilated(img, kernel_rot,
                                  (1,1),
                                  ((2, 1), (2, 1)),  # 사용자 지정 출력 패딩
                                  (2,2),             # lhs/이미지 팽창
                                  (1,1), dn)
print("same as conv_transpose:", jnp.allclose(out, manual))
```

## 1D 합성곱

2D 합성곱만 할 수 있는 것은 아닙니다. 같은 차원 번호 메커니즘으로 어떤 공간 랭크든 다룰 수 있습니다. 간단한 1D 예제입니다:

```{code-cell}
# 1D 커널 - WIO 레이아웃
kernel = jnp.array([[[1, 0, -1], [-1,  0,  1]],
                    [[1, 1,  1], [-1, -1, -1]]],
                    dtype=jnp.float32).transpose([2,1,0])
# 1D 데이터 - NWC 레이아웃
data = np.zeros((1, 200, 2), dtype=jnp.float32)
for i in range(2):
  for k in range(2):
      x = 35*i + 30 + 60*k
      data[0, x:x+30, k] = 1.0

print("in shapes:", data.shape, kernel.shape)

plt.figure(figsize=(10,5))
plt.plot(data[0]);
dn = lax.conv_dimension_numbers(data.shape, kernel.shape,
                                ('NWC', 'WIO', 'NWC'))
print(dn)

out = lax.conv_general_dilated(data, kernel,
                               (1,),   # 1D 윈도 스트라이드
                               'SAME', (1,), (1,), dn)
print("out shape: ", out.shape)
plt.figure(figsize=(10,5))
plt.plot(out[0]);
```

## 3D 합성곱

같은 패턴을 공간 차원 세 개로 확장할 수 있습니다:

```{code-cell}
import matplotlib as mpl

# 3D 커널 - HWDIO 레이아웃
kernel = jnp.array([
  [[0, 0,  0], [0,  1,  0], [0,  0,   0]],
  [[0, -1, 0], [-1, 0, -1], [0,  -1,  0]],
  [[0, 0,  0], [0,  1,  0], [0,  0,   0]]],
  dtype=jnp.float32)[:, :, :, jnp.newaxis, jnp.newaxis]

# 3D 데이터 - NHWDC 레이아웃
data = jnp.zeros((1, 30, 30, 30, 1), dtype=jnp.float32)
x, y, z = np.mgrid[0:1:30j, 0:1:30j, 0:1:30j]
data += (jnp.sin(2*x*jnp.pi)*jnp.cos(2*y*jnp.pi)*jnp.cos(2*z*jnp.pi))[None,:,:,:,None]

print("in shapes:", data.shape, kernel.shape)
dn = lax.conv_dimension_numbers(data.shape, kernel.shape,
                                ('NHWDC', 'HWDIO', 'NHWDC'))
print(dn)

out = lax.conv_general_dilated(data, kernel,
                               (1,1,1), 'SAME', (1,1,1), (1,1,1), dn)
print("out shape: ", out.shape)

# 간단한 3D 밀도 그림을 그립니다:
def make_alpha(cmap):
  my_cmap = cmap(jnp.arange(cmap.N))
  my_cmap[:,-1] = jnp.linspace(0, 1, cmap.N)**3
  return mpl.colors.ListedColormap(my_cmap)
my_cmap = make_alpha(plt.cm.viridis)
fig = plt.figure()
ax = fig.add_subplot(projection='3d')
ax.scatter(x.ravel(), y.ravel(), z.ravel(), c=data.ravel(), cmap=my_cmap)
ax.axis('off')
ax.set_title('input')
fig = plt.figure()
ax = fig.add_subplot(projection='3d')
ax.scatter(x.ravel(), y.ravel(), z.ravel(), c=out.ravel(), cmap=my_cmap)
ax.axis('off')
ax.set_title('3D conv output');
```
