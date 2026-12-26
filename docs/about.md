(about-the-project)=

# 프로젝트 소개

JAX 프로젝트는 JAX 코어 팀이 이끌고 있습니다. 개발은 공개적으로 진행하며, 커뮤니티 전반의 오픈소스 기여를 환영합니다. [Google DeepMind](https://deepmind.google/)와 Alphabet 전반, [NVIDIA](https://docs.nvidia.com/deeplearning/frameworks/jax-release-notes/overview.html) 등 여러 곳에서 꾸준히 기여하고 있습니다.

프로젝트의 중심에는 [JAX 코어](https://github.com/jax-ml/jax) 라이브러리가 있습니다. JAX 코어는 머신러닝과 수치 계산의 기본 요소를 대규모로 다루는 데 집중합니다.

코어를 [개발](#development)할 때는 민첩함과 명확한 범위를 유지하고자 하므로, 이를 둘러싼 [모듈식 기술 스택](#components)에 크게 의존합니다. 첫째, `jax` 모듈은 [조합 가능](https://github.com/jax-ml/jax?tab=readme-ov-file#transformations)하고 [확장 가능](https://docs.jax.dev/en/latest/jax.extend.html)하도록 설계합니다. 그래야 다양한 도메인 특화 라이브러리가 JAX 바깥에서 분산된 방식으로 성장할 수 있습니다. 둘째, 여러 가속기를 지원하기 위해 모듈식 백엔드 스택(컴파일러와 런타임)에 크게 의존합니다. [JAX 기반의 새로운 도메인 특화 라이브러리를 작성](#upstack)하든 [새로운 하드웨어를 지원](#downstack)하든, 대개 JAX 코어 코드베이스를 *최소한으로만 수정하거나 전혀 수정하지 않고* 기여할 수 있습니다.

JAX의 핵심 기여자 중 상당수는 오픈소스 소프트웨어와 연구에 뿌리를 두고 있으며, 그 분야는 컴퓨터 과학에서 자연과학까지 폭넓습니다. JAX 팀은 모든 컴퓨팅 플랫폼과 가속기에서 머신러닝과 수치 계산의 최전선을 계속 뒷받침하고, 대규모 배열 프로그래밍의 진리를 발견하기 위해 노력합니다.

(development)=
## 공개 개발

JAX의 일상적인 개발은 GitHub에서 풀 리퀘스트, 이슈 트래커, 토론, [JAX 개선 제안(JEP)](https://docs.jax.dev/en/latest/jep/index.html)을 통해 공개적으로 이루어집니다. 이를 읽고 참여하는 것은 프로젝트에 발을 들이는 좋은 방법입니다. JAX의 내부 설계를 다루는 [개발자 노트](https://docs.jax.dev/en/latest/contributor_guide.html)도 관리하고 있습니다.

변경과 개선의 수용 여부는 JAX 코어 팀이 결정합니다. 의사 결정 구조를 단순하게 유지하는 것은 현재 연구 최전선의 속도로 개발하는 데 도움이 됩니다. 공개 개발은 핵심 가치이며, 필요해지면 시간이 지남에 따라 (예를 들어 영역별 담당자를 지정하는 등) 더 정교한 의사 결정 구조로 바꿔 나갈 수 있습니다.

자세한 내용은 [JAX에 기여하기](https://docs.jax.dev/en/latest/contributing.html)를 참고하세요.

(components)=
## 모듈식 스택

(a) 여러 수치 계산 분야에서 늘어나는 사용자 커뮤니티와 (b) 발전하는 하드웨어 환경을 모두 뒷받침하기 위해 **모듈성**에 크게 의존합니다.

(upstack)=
### JAX 기반 라이브러리

JAX 코어 라이브러리는 기본 요소에 집중하는 한편, 도메인 특화 라이브러리와 도구가 JAX 위에 만들어지기를 장려합니다. 실제로 더 높은 수준의 기능과 확장을 제공하는 [많은 라이브러리](https://docs.jax.dev/en/latest/#ecosystem)가 JAX를 중심으로 등장했습니다.

이러한 분산 개발은 어떻게 장려할까요? 몇 가지 기술적 선택으로 방향을 잡습니다. 첫째, JAX의 주요 API는 기본 구성 요소(예: 수치 프리미티브, NumPy 연산, 배열, 변환)에 집중하고, 각 분야에 필요한 유틸리티는 보조 라이브러리가 개발하도록 장려합니다. 또한 JAX는 [맞춤화](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html)와 [확장성](https://docs.jax.dev/en/latest/jax.extend.html)을 위한 몇 가지 고급 API를 제공합니다. 라이브러리는 [이러한 API를 활용](https://docs.jax.dev/en/latest/building_on_jax.html)해 JAX를 내부 구현 수단으로 사용하거나, 자동 미분 같은 JAX 변환과 더 긴밀하게 통합할 수 있습니다.

JAX 생태계의 프로젝트는 분산된 방식으로, 그리고 대개 공개적으로 개발됩니다. JAX 코어 팀원이 기여하거나 개발자와 연락을 주고받기도 하지만, 이러한 프로젝트를 JAX 코어 팀이 관할하지는 않습니다.

(downstack)=
### 플러그인 방식의 백엔드

JAX는 CPU, GPU, TPU는 물론 앞으로 등장할 다른 하드웨어 플랫폼에서도 실행되는 것을 목표로 합니다. 새로운 플랫폼에서 JAX를 막힘없이 지원할 수 있도록, JAX 코어는 백엔드에서도 모듈성을 중시합니다.

하드웨어 장치와 메모리를 관리하고 해당 장치용으로 컴파일하기 위해, JAX는 공개된 [XLA 컴파일러](https://openxla.org/)와 [PJRT 런타임](https://github.com/openxla/xla/tree/main/xla/pjrt/c#pjrt---uniform-device-api)을 호출합니다. 둘 다 JAX 코어 외부의 프로젝트로, OpenXLA가 관할하고 유지보수합니다(역시 JAX 코어 개발자들이 자주 기여하고 논의에 참여합니다).

XLA는 가속기 간의 상호 운용성을 지향하고(예: [StableHLO](https://openxla.org/stablehlo)를 입력으로 받음), PJRT는 플러그인 장치 API를 통해 확장성을 제공합니다. 새로운 장치에 대한 지원은 XLA용 백엔드 로우어링을 구현하고 PJRT가 정의한 플러그인 장치 API를 구현해 추가합니다. 컴파일이나 새로운 하드웨어 지원에 기여하고 싶다면 XLA와 PJRT 계층에서 기여하기를 권장합니다.

이러한 공개 시스템 구성 요소 덕분에 제3자는 *JAX 코어를 변경하지 않고도* 새로운 가속기 플랫폼에서 JAX를 지원할 수 있습니다. 현재 여러 플러그인이 개발되고 있습니다. 예를 들어 Apple의 한 팀은 [Apple Metal에서 JAX를 실행](https://developer.apple.com/metal/jax/)하기 위한 PJRT 플러그인을 개발하고 있습니다.
