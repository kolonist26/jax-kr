# JEP 18137: JAX NumPy 및 SciPy 래퍼의 범위

*Jake VanderPlas*

*2023년 10월*

지금까지 {mod}`jax.numpy`와 {mod}`jax.scipy`가 의도하는 범위는 비교적 불분명했습니다. 이 문서에서는 향후 기여를 더 잘 안내하고 평가하기 위해, 그리고 범위를 벗어난 일부 코드를 제거하는 근거를 마련하기 위해 이 패키지들의 범위를 명확히 정의할 것을 제안합니다.

## 배경
JAX는 처음부터 XLA에서 코드를 실행하기 위한 NumPy와 유사한 API를 제공하는 것을 목표로 했으며, 프로젝트 개발의 큰 부분은 {mod}`jax.numpy`와 {mod}`jax.scipy` 네임스페이스를 NumPy와 SciPy API의 JAX 기반 구현으로 채워 나가는 일이었습니다. {mod}`numpy`와 {mod}`scipy`의 일부가 JAX의 범위를 벗어난다는 암묵적인 이해는 늘 있었지만, 그 범위가 명확히 정의된 적은 없습니다. {mod}`jax.numpy`와 {mod}`jax.scipy`에 대한 기여가 JAX에 받아들여질지에 대한 분명한 답이 없으므로, 기여자들은 혼란과 답답함을 느낄 수 있습니다.

## 왜 범위를 제한할까요?
말하지 않고 넘어가는 일이 없도록 분명히 밝혀 두겠습니다. JAX 같은 프로젝트에 포함되는 모든 코드는 작지만 0은 아닌 지속적인 유지보수 부담을 개발자에게 지웁니다. 장기적으로 프로젝트의 성공은 유지보수 담당자가 프로젝트의 모든 부분에 대해 이러한 유지보수(기능 문서화, 질문에 대한 응답, 버그 수정 등)를 계속할 수 있는지와 직결됩니다. 어떤 소프트웨어 도구든 장기적으로 성공하고 지속되려면, 프로젝트의 목표와 자원을 고려할 때 특정 기여가 프로젝트에 순이익이 될지를 유지보수 담당자가 신중하게 따져 보는 것이 필수적입니다.

## 평가 기준
이 문서에서는 특정 {mod}`numpy` 또는 {mod}`scipy` API를 JAX에 포함할지 판단하는 데 쓸 수 있는 여섯 개의 축으로 이루어진 평가 기준을 제안합니다. 모든 축에서 강점을 보이는 API는 JAX 패키지에 포함하기에 아주 좋은 후보입니다. 여섯 축 중 *어느* 하나에서라도 큰 약점이 있다면 JAX에 포함하지 말아야 할 타당한 이유가 됩니다.

### 축 1: XLA와의 부합성
첫 번째로 고려하는 축은 제안된 API가 네이티브 XLA 연산과 얼마나 부합하는지입니다. 예를 들어 {func}`jax.numpy.exp`는 `jax.lax.exp`를 거의 그대로 반영하는 함수입니다. {mod}`numpy`, {mod}`scipy.special`, {mod}`numpy.linalg`, `scipy.linalg` 등에 있는 많은 함수가 이 기준을 충족합니다. 이런 함수는 JAX에 포함할지 검토할 때 XLA 부합성 검사를 통과합니다.

반대쪽 끝에는 {func}`numpy.unique` 같은 함수가 있습니다. 이런 함수는 어떤 XLA 연산과도 직접 대응하지 않으며, 정적 형태(shape)의 배열을 요구하는 JAX의 현재 계산 모델과 근본적으로 호환되지 않는 경우도 있습니다(예를 들어 `unique`는 값에 따라 달라지는 동적 형태의 배열을 반환합니다). 이런 함수는 JAX에 포함할지 검토할 때 XLA 부합성 검사를 통과하지 못합니다.

순수 함수 의미론이 필요한지도 이 축의 일부로 고려합니다. 예를 들어 {mod}`numpy.random`은 암묵적으로 갱신되는 상태 기반 RNG를 바탕으로 만들어졌으며, 이는 XLA 위에 구축된 JAX의 계산 모델과 근본적으로 호환되지 않습니다.

### 축 2: Array API와의 부합성
두 번째로 고려하는 축은 [Python Array API 표준](https://data-apis.org/array-api/2022.12/)에 초점을 맞춥니다. 이 표준은 어떤 의미에서는 다양한 사용자 커뮤니티에 걸쳐 배열 지향 프로그래밍의 중심이 되는 배열 연산이 무엇인지를 커뮤니티 주도로 정리한 것입니다. {mod}`numpy`나 {mod}`scipy`의 API가 Array API 표준에 들어 있다면, 이는 JAX가 그 API를 포함해야 한다는 강력한 신호입니다. 위의 예를 다시 들면, Array API 표준에는 {func}`numpy.unique`의 여러 변형(`unique_all`, `unique_counts`, `unique_inverse`, `unique_values`)이 들어 있습니다. 이는 해당 함수가 XLA와 정확히 부합하지는 않더라도, JAX가 구현해야 할 수도 있을 만큼 Python 사용자 커뮤니티에 중요하다는 것을 시사합니다.

### 축 3: 다운스트림 구현의 존재 여부
축 1이나 축 2에 부합하지 않는 기능의 경우, 해당 기능을 제공하면서 잘 지원되는 다운스트림 패키지가 있는지가 JAX에 포함할지를 정하는 중요한 고려 사항입니다. 좋은 예가 {mod}`scipy.optimize`입니다. JAX에도 {mod}`scipy.optimize` 기능에 대한 최소한의 래퍼가 있지만, JAX 협력자들이 활발하게 유지보수하는 [JAXopt](https://jaxopt.github.io/) 패키지가 이를 훨씬 더 완전하게 다룹니다. 이런 경우에는 JAX 자체에 API를 다시 구현하기보다, 사용자와 기여자에게 이러한 전문 패키지를 안내하는 쪽을 택해야 합니다.

### 축 4: 구현의 복잡성과 견고성
XLA와 부합하지 않는 기능의 경우, 제안된 구현이 얼마나 복잡한지도 고려 사항입니다. 이는 어느 정도 축 1과 겹치지만, 그래도 따로 짚고 넘어갈 만큼 중요합니다. 지금까지 JAX에 기여된 함수 가운데는 구현이 비교적 복잡해서 검증하기 어렵고 유지보수 부담이 지나치게 큰 것이 여럿 있습니다. 한 예가 {func}`jax.scipy.special.bessel_jn`입니다. 이 JEP를 작성하는 시점에 이 함수의 구현은 단순하지 않은 반복 근사로, [일부 영역에서 수렴 문제](https://github.com/jax-ml/jax/issues/12402#issuecomment-1384828637)가 있으며, [제안된 수정 사항](https://github.com/jax-ml/jax/pull/17038/files)은 복잡성을 더욱 키웁니다. 기여를 받아들일 때 구현의 복잡성과 견고성을 더 신중하게 따졌더라면, 이 기여를 패키지에 받아들이지 않았을지도 모릅니다.

### 축 5: 함수형 API와 객체 지향 API
JAX는 객체 지향 API보다 함수형 API와 가장 잘 맞습니다. 객체 지향 API는 순수하지 않은 의미론을 숨기고 있는 경우가 많아 제대로 구현하기 어려울 때가 많습니다. NumPy와 SciPy는 대체로 함수형 API를 고수하지만, 때로는 편의를 위한 객체 지향 래퍼를 제공합니다.

{func}`numpy.polyadd`, {func}`numpy.polydiv` 등의 저수준 연산을 감싸는 {class}`numpy.polynomial.Polynomial`이 그 예입니다. 일반적으로 함수형 API와 객체 지향 API가 모두 있을 때, JAX는 객체 지향 API에 대한 래퍼를 제공하지 말고 함수형 API에 대한 래퍼를 제공해야 합니다.

객체 지향 API만 있는 경우에는 다른 축에서 강점을 보이지 않는 한 래퍼를 제공하지 말아야 합니다.

### 축 6: JAX 사용자와 이해관계자에 대한 일반적인 "중요성"
NumPy/SciPy API를 JAX에 포함할지 결정할 때는 해당 알고리즘이 일반 사용자 커뮤니티에 얼마나 중요한지도 고려해야 합니다. 누가 "이해관계자"이고 이 중요성을 어떻게 측정해야 하는지를 정량화하기 어렵다는 점은 인정합니다. 그럼에도 이를 포함한 것은, JAX의 NumPy 및 SciPy 래퍼에 무엇을 포함할지에 대한 모든 결정에는 쉽게 정량화할 수 없는 재량이 어느 정도 개입한다는 점을 분명히 하기 위해서입니다.

기존 API의 경우, github에서 사용 사례를 검색해 보면 중요한지 아닌지를 판단하는 데 도움이 될 수 있습니다. 위에서 논의한 {func}`jax.scipy.special.bessel_jn`을 다시 예로 들면, 검색 결과 github에서 이 함수의 사용 사례는 [몇 건](https://github.com/search?q=jax+AND+%22bessel_jn%28%22+NOT+MathJax&type=code)뿐이며, 이는 아마 앞서 언급한 정확도 문제와도 관련이 있을 것입니다.

## 평가: 무엇이 범위에 들어갈까요?
이 섹션에서는 위의 기준에 비추어 NumPy와 SciPy API를 평가하며, 현재 JAX API에 있는 몇 가지 예도 함께 살펴봅니다. 기존의 모든 함수와 클래스를 빠짐없이 나열하지는 않고, 관련 예와 함께 하위 모듈과 주제별로 더 일반적인 논의를 진행합니다.

### NumPy API

#### ✅ `numpy` 네임스페이스
기본 {mod}`numpy` 네임스페이스에 있는 함수는 본질적으로 모두 JAX의 범위에 들어간다고 봅니다. 전반적으로 XLA(축 1) 및 Python Array API(축 2)와 부합하고, JAX 사용자 커뮤니티에도 두루 중요하기 때문입니다(축 6). 일부 함수는 경계선에 있을 수도 있지만({func}`numpy.intersect1d`, {func}`np.setdiff1d`, {func}`np.union1d` 같은 함수는 기준의 일부를 충족하지 못한다고 볼 수도 있습니다), 단순하게 기본 numpy 네임스페이스에 있는 모든 배열 함수가 JAX의 범위에 들어간다고 선언합니다.

#### ✅ `numpy.linalg` 및 `numpy.fft`
{mod}`numpy.linalg`와 {mod}`numpy.fft` 하위 모듈에는 XLA가 제공하는 기능과 대체로 부합하는 함수가 많습니다. 나머지는 장치별로 복잡한 로우어링(lowering)이 필요하지만, 이해관계자에 대한 중요성(축 6)이 복잡성보다 더 큰 경우에 해당합니다. 이런 이유로 두 하위 모듈 모두 JAX의 범위에 들어간다고 봅니다.

#### ❌ `numpy.random`
상태 기반 RNG는 JAX의 계산 모델과 근본적으로 호환되지 않으므로 {mod}`numpy.random`은 JAX의 범위를 벗어납니다. 대신 카운터 기반 PRNG를 사용해 비슷한 기능을 제공하는 {mod}`jax.random`에 집중합니다.

#### ❌ `numpy.ma` 및 `numpy.polynomial`
{mod}`numpy.ma`와 {mod}`numpy.polynomial` 하위 모듈은 다른 함수형 수단으로 표현할 수 있는 계산에 객체 지향 인터페이스를 제공하는 데 주로 초점을 둡니다(축 5). 이런 이유로 JAX의 범위를 벗어난다고 봅니다.

#### ❌ `numpy.testing`
NumPy의 테스트 기능은 사실상 호스트 측 계산에서만 의미가 있으므로 JAX에는 이에 대한 래퍼를 포함하지 않습니다. 다만 JAX 배열은 {mod}`numpy.testing`과 호환되며, JAX도 자체 테스트 모음 전반에서 이를 자주 사용합니다.

### SciPy API
SciPy에는 최상위 네임스페이스에 함수가 없지만 여러 하위 모듈이 있습니다. 지원이 중단된 모듈은 제외하고 아래에서 하나씩 살펴봅니다.

#### ❌ `scipy.cluster`
{mod}`scipy.cluster` 모듈에는 계층적 군집화, k-평균 및 관련 알고리즘을 위한 도구가 있습니다. 이들은 여러 축에서 약하며, 다운스트림 패키지에서 제공하는 편이 더 나을 것입니다. JAX에 이미 함수 하나({func}`jax.scipy.cluster.vq.vq`)가 있지만, github에서 [뚜렷한 사용 사례가 없습니다](https://github.com/search?q=%22jax.scipy.cluster%22+AND+vq&type=code&p=5). 이는 군집화가 JAX 사용자에게 폭넓게 중요하지는 않다는 것을 시사합니다.

*권장 사항: {func}`jax.scipy.cluster.vq`를 지원 중단하고 제거합니다.*

#### ❌ `scipy.constants`
{mod}`scipy.constants` 모듈에는 수학 상수와 물리 상수가 있습니다. 이 상수들은 JAX에서 바로 사용할 수 있으므로 JAX에 다시 구현할 이유가 없습니다.

#### ❌ `scipy.datasets`
{mod}`scipy.datasets` 모듈에는 데이터셋을 가져오고 불러오는 도구가 있습니다. 이렇게 가져온 데이터셋은 JAX에서 바로 사용할 수 있으므로 JAX에 다시 구현할 이유가 없습니다.

#### ✅ `scipy.fft`
{mod}`scipy.fft` 모듈에는 XLA가 제공하는 기능과 대체로 부합하는 함수가 있으며, 다른 축에서도 좋은 평가를 받습니다. 이런 이유로 JAX의 범위에 들어간다고 봅니다.

#### ❌ `scipy.integrate`
{mod}`scipy.integrate` 모듈에는 수치 적분을 위한 함수가 있습니다. 이 가운데 더 정교한 함수들(`quad`, `dblquad`, `ode`)은 동적인 횟수의 평가에 기반한 반복문 중심의 알고리즘인 경우가 많으므로 축 1과 축 4에 따라 JAX의 범위를 벗어납니다. {func}`jax.experimental.ode.odeint`가 이와 관련이 있지만, 상당히 제한적이며 활발하게 개발되고 있지도 않습니다.

현재 JAX에는 {func}`jax.scipy.integrate.trapezoid`가 있지만, 이는 단지 최근 {func}`numpy.trapz`가 지원 중단 예정이 되면서 이 함수로 대체되었기 때문입니다. 어떤 입력이든 이 함수의 구현은 {mod}`jax.numpy` 표현식 한 줄로 대체할 수 있으므로, 제공할 가치가 특별히 큰 API는 아닙니다.

축 1, 2, 4, 6에 따라 {mod}`scipy.integrate`는 JAX의 범위를 벗어난다고 보아야 합니다.

*권장 사항: JAX 0.4.14에서 추가된 {func}`jax.scipy.integrate.trapezoid`를 제거합니다.*

#### ❌ `scipy.interpolate`
{mod}`scipy.interpolate` 모듈은 1차원 이상에서 보간하기 위한 저수준 루틴과 객체 지향 루틴을 모두 제공합니다. 이 API들은 위의 여러 축에서 낮은 평가를 받습니다. 저수준이 아니라 클래스 기반이며, 가장 단순한 방법을 제외하면 XLA 연산으로 효율적으로 표현할 수 없습니다.

현재 JAX에는 {class}`scipy.interpolate.RegularGridInterpolator`에 대한 래퍼가 있습니다. 만약 오늘 이 기여를 검토한다면 위의 기준에 따라 아마 거절할 것입니다. 하지만 이 코드는 상당히 안정적이었으므로 계속 유지한다고 해서 단점이 크지는 않습니다.

앞으로 {mod}`scipy.interpolate`의 다른 구성 요소는 JAX의 범위를 벗어난다고 보아야 합니다.

#### ❌ `scipy.io`
{mod}`scipy.io` 하위 모듈은 파일 입출력과 관련이 있습니다. 이를 JAX에 다시 구현할 이유는 없습니다.

#### ✅ `scipy.linalg`
{mod}`scipy.linalg` 하위 모듈에는 XLA가 제공하는 기능과 대체로 부합하는 함수가 있으며, 빠른 선형대수는 JAX 사용자 커뮤니티에 폭넓게 중요합니다. 이런 이유로 JAX의 범위에 들어간다고 봅니다.

#### ❌ `scipy.ndimage`
{mod}`scipy.ndimage` 하위 모듈에는 이미지 데이터를 다루는 도구 모음이 있습니다. 이 가운데 상당수는 {mod}`scipy.signal`의 도구(예: 합성곱과 필터링)와 겹칩니다. JAX는 현재 {mod}`scipy.ndimage` API 중 하나를 {func}`jax.scipy.ndimage.map_coordinates`로 제공합니다. 또한 `jax.image` 모듈에서 이미지 관련 도구를 몇 가지 제공합니다. deepmind 생태계에는 JAX에서 이미지를 조작하기 위한, 기능이 더 완전한 도구 모음인 [dm-pix](https://github.com/google-deepmind/dm_pix)가 있습니다. 이 모든 요소를 고려하면 {mod}`scipy.ndimage`는 JAX 코어의 범위를 벗어난다고 보는 것이 좋겠습니다. 관심 있는 사용자와 기여자에게는 dm-pix를 안내하면 됩니다. `map_coordinates`를 `dm-pix`나 다른 적절한 패키지로 옮기는 것도 고려할 수 있습니다.

#### ❌ `scipy.odr`
{mod}`scipy.odr` 모듈은 직교 거리 회귀를 수행하는 `ODRPACK`의 객체 지향 래퍼를 제공합니다. 기존 JAX 프리미티브로 이를 깔끔하게 표현할 수 있을지 분명하지 않으므로, JAX 자체의 범위를 벗어난다고 봅니다.

#### ❌ `scipy.optimize`
{mod}`scipy.optimize` 모듈은 최적화를 위한 고수준 및 저수준 인터페이스를 제공합니다. 이런 기능은 많은 JAX 사용자에게 중요하며, JAX는 아주 초기에 {mod}`jax.scipy.optimize` 래퍼를 만들었습니다. 하지만 이 루틴의 개발자들은 {mod}`scipy.optimize` API의 제약이 너무 크다는 사실을 곧 깨달았고, 여러 팀이 [JAXopt](https://jaxopt.github.io/) 패키지와 [Optimistix](https://github.com/patrick-kidger/optimistix) 패키지를 개발하기 시작했습니다. 두 패키지 모두 JAX로 작성된 훨씬 더 포괄적이고 더 잘 테스트된 최적화 루틴 모음을 담고 있습니다.

이렇게 잘 지원되는 외부 패키지가 있으므로, 이제 {mod}`scipy.optimize`는 JAX의 범위를 벗어난다고 봅니다.

*권장 사항: {mod}`jax.scipy.optimize`를 지원 중단하거나, 선택적 의존성인 JAXopt 또는 Optimistix를 감싸는 가벼운 래퍼로 만듭니다(둘 다 할 수도 있습니다).*

#### 🟡 `scipy.signal`
{mod}`scipy.signal` 모듈에는 여러 성격의 함수가 섞여 있습니다. 일부 함수는 확실히 JAX의 범위에 들어가지만(예: `lax.conv_general_dilated`를 사용자에게 더 친숙하게 감싼 `correlate`와 `convolve`), 확실히 범위를 벗어나는 함수도 많습니다(XLA로 로우어링할 현실적인 방법이 없는 특정 도메인용 도구). {mod}`jax.scipy.signal`에 대한 기여는 사례별로 검토해야 합니다.

#### 🟡 `scipy.sparse`
{mod}`scipy.sparse` 하위 모듈에는 주로 희소 행렬과 희소 배열을 다양한 형식으로 저장하고 연산하기 위한 자료 구조가 있습니다. 또한 {mod}`scipy.sparse.linalg`에는 희소 행렬, 밀집 행렬, 선형 연산자와 함께 사용하기에 적합한 행렬 없는(matrix-free) 솔버가 여럿 있습니다.

{mod}`scipy.sparse`의 배열 및 행렬 자료 구조는 JAX의 계산 모델과 부합하지 않으므로(예를 들어 많은 연산이 동적 크기의 버퍼에 의존합니다) JAX의 범위를 벗어납니다. JAX는 그 대안으로, JAX의 계산 제약에 더 잘 맞는 자료 구조 모음인 `jax.experimental.sparse` 모듈을 개발했습니다. 이런 이유로 {mod}`scipy.sparse`의 자료 구조는 JAX의 범위를 벗어난다고 봅니다.

반면 {mod}`scipy.sparse.linalg`는 흥미로운 영역으로 드러났으며, {mod}`jax.scipy.sparse.linalg`에는 `bicgstab`, `cg`, `gmres` 솔버가 있습니다. 이들은 JAX 사용자 커뮤니티에 유용하지만(축 6), 이를 제외한 다른 축에서는 좋은 평가를 받지 못합니다. 다운스트림 라이브러리로 옮기기에 매우 적합하며, 한 가지 후보는 JAX로 만든 여러 선형 솔버를 제공하는 [Lineax](https://github.com/google/lineax)입니다.

*권장 사항: 희소 솔버를 Lineax로 옮기는 방안을 살펴보고, 그 외에는 `scipy.sparse`를 JAX의 범위를 벗어난 것으로 취급합니다.*

#### ❌ `scipy.spatial`
{mod}`scipy.spatial` 모듈에는 주로 공간/거리 계산과 최근접 이웃 검색을 위한 객체 지향 인터페이스가 있습니다. 대부분 JAX의 범위를 벗어납니다.

{mod}`scipy.spatial.transform` 하위 모듈은 3차원 공간 회전을 조작하는 도구를 제공합니다. 비교적 복잡한 객체 지향 인터페이스이며, 다운스트림 프로젝트에서 제공하는 편이 더 나을 수 있습니다. 현재 JAX의 {mod}`jax.scipy.spatial.transform`에는 {class}`~jax.scipy.spatial.transform.Rotation`과 {class}`~jax.scipy.spatial.transform.Slerp`가 부분적으로 구현되어 있습니다. 이들은 원래 기본적인 함수들을 객체 지향으로 감싼 래퍼로, API 표면을 매우 크게 넓히지만 사용자는 아주 적습니다. 이들은 JAX 자체의 범위를 벗어나며, 가상의 다운스트림 프로젝트에서 제공하는 편이 사용자에게 더 낫다고 판단합니다.

{mod}`scipy.spatial.distance` 하위 모듈에는 유용한 거리 척도 모음이 있어, 이에 대한 JAX 래퍼를 제공하고 싶은 마음이 들 수 있습니다. 하지만 jit과 vmap을 사용하면 필요할 때 사용자가 이들 대부분의 효율적인 버전을 처음부터 손쉽게 정의할 수 있으므로, JAX에 추가한다고 해서 특별히 이득이 되지는 않습니다.

*권장 사항: {class}`Rotation`과 `Slerp` API의 지원 중단과 제거를 고려하고, 향후 기여에 대해서는 {mod}`scipy.spatial` 전체를 범위 밖으로 볼 것을 고려합니다.*

#### ✅ `scipy.special`
{mod}`scipy.special` 모듈에는 더 특수한 여러 함수의 구현이 있습니다. 많은 경우 이런 함수는 확실히 범위에 들어갑니다. 예를 들어 `gammaln`, `betainc`, `digamma`를 비롯한 많은 함수는 사용 가능한 XLA 프리미티브에 직접 대응하며, 축 1과 다른 축에 따라 분명히 범위에 들어갑니다.

더 복잡한 구현이 필요한 함수도 있습니다. 위에서 언급한 `bessel_jn`이 한 예입니다. 이런 함수는 축 1과 2에는 부합하지 않지만 축 6에서는 매우 강한 경향이 있습니다. {mod}`scipy.special`은 다양한 분야의 계산에 필요한 기본 함수를 제공하므로, 구현이 복잡한 함수라도 잘 설계되고 견고하게 구현되어 있다면 범위에 들어가는 쪽으로 보아야 합니다.

기존 함수 래퍼 가운데 더 자세히 살펴봐야 할 것이 몇 가지 있습니다. 예를 들면 다음과 같습니다:
- {func}`jax.scipy.special.lpmn`: 복잡한 fori_loop를 통해 르장드르 다항식을 생성하며, 그 방식이 scipy API와 일치하지 않습니다(예를 들어 `scipy`에서는 `z`가 스칼라여야 하지만 JAX에서는 `z`가 1차원 배열이어야 합니다). 찾아볼 수 있는 사용 사례가 거의 없어 축 1, 2, 4, 6에서 약한 후보입니다.
- {func}`jax.scipy.special.lpmn_values`: 위의 `lmpn`과 비슷한 약점이 있습니다.
- {func}`jax.scipy.special.sph_harm`: lpmn을 바탕으로 만들어졌으며, 마찬가지로 API가 대응하는 `scipy` 함수와 다릅니다.
- {func}`jax.scipy.special.bessel_jn`: 위의 축 4에서 논의했듯이 구현의 견고성 면에서 약점이 있고 거의 사용되지 않습니다. 더 견고한 새 구현(예: {jax-issue}`#17038`)으로 교체하는 것을 고려할 수 있습니다.

*권장 사항: `bessel_jn`을 리팩터링하고 견고성과 테스트 커버리지를 개선합니다. `lpmn`, `lpmn_values`, `sph_harm`을 `scipy` API와 더 가깝게 수정할 수 없다면 지원 중단을 고려합니다.*

#### ✅ `scipy.stats`
{mod}`scipy.stats` 모듈에는 이산 분포와 연속 분포, 요약 통계, 가설 검정을 비롯한 광범위한 통계 함수가 있습니다. JAX는 현재 {mod}`jax.scipy.stats`에서 이 가운데 여럿을 감싸고 있으며, 주로 20개 남짓한 통계 분포와 몇 가지 다른 함수(`mode`, `rankdata`, `gaussian_kde`)입니다. 이들은 일반적으로 JAX와 잘 부합합니다. 분포는 대개 효율적인 XLA 연산으로 표현할 수 있고, API도 깔끔하고 함수형입니다.

현재 가설 검정 함수에 대한 래퍼는 없는데, 아마도 JAX의 주된 사용자층에게는 덜 유용하기 때문일 것입니다.

분포의 경우 `tensorflow_probability`가 비슷한 기능을 제공하기도 하므로, 앞으로 scipy.stats 분포를 지원 중단하고 그 구현으로 대체할지 고려할 수 있습니다.

*권장 사항: 앞으로 통계 분포와 요약 통계는 범위에 들어가는 것으로 취급하고, 가설 검정과 관련 기능은 일반적으로 범위를 벗어난 것으로 봅니다.*
