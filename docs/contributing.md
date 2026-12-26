# JAX에 기여하기

<!--* freshness: { reviewed: '2023-11-16' } *-->

누구나 JAX에 기여할 수 있으며, 우리는 모든 분의 기여를 소중하게 생각합니다. 기여하는 방법은 다음과 같이 여러 가지입니다:

- JAX [토론 페이지](https://github.com/jax-ml/jax/discussions)에서 질문에 답하기
- JAX [문서](https://docs.jax.dev)를 개선하거나 확충하기
- JAX [코드베이스](https://github.com/jax-ml/jax)에 기여하기
- [JAX를 기반으로 만든 라이브러리](https://github.com/jax-ml/jax#neural-network-libraries)로 이루어진 더 넓은 생태계에 위와 같은 방식으로 기여하기

JAX 프로젝트는 [Google의 오픈소스 커뮤니티 가이드라인](https://opensource.google/conduct/)을 따릅니다.

## 기여하는 방법

풀 리퀘스트를 환영합니다. 특히 [contributions welcome](https://github.com/jax-ml/jax/issues?q=is%3Aopen+is%3Aissue+label%3A%22contributions+welcome%22)이나 [good first issue](https://github.com/jax-ml/jax/issues?q=is%3Aopen+is%3Aissue+label%3A%22good+first+issue%22) 라벨이 붙은 이슈에 대한 풀 리퀘스트라면 더욱 좋습니다.

그 밖의 제안은 먼저 GitHub [이슈](https://github.com/jax-ml/jax/issues/new/choose)나 [토론](https://github.com/jax-ml/jax/discussions)을 열어, 계획한 기여에 대한 의견을 구해 주세요.

## AI가 생성한 코드로 기여해도 되나요?

여기서 "AI"란 코드와 기타 디지털 산출물을 생성, 편집, 검토하거나 사람이 쓴 것 같은 글을 생성할 수 있는 대규모 언어 모델(LLM) 등의 생성형 AI 도구를 말합니다.

### 라이선스
Google 오픈소스 프로젝트에 제출하는 모든 기여물은 Google의 기여자 라이선스 계약(Contributor License Agreement, CLA)을 따라야 하며, 이 계약은 제출물에 포함된 모든 원저작물에 적용됩니다.
제출물이 CLA의 요구 사항을 지키는 한, 도구나 AI, 기계가 생성한 코드를 포함해 코딩 보조 도구를 사용하는 것은 금지되지 않습니다.

### 책임
직접 작성했든 AI가 생성했든, JAX에 기여하는 모든 코드에 대한 책임은 기여자 본인에게 있습니다.
제출하는 코드와 그 코드가 기존 코드와 어떤 관계인지 이해하고 설명할 수 있어야 합니다. 스스로 이해하고 설명할 수 없는 패치를 제출하는 것은 허용되지 않습니다.

### 기여의 양
AI를 사용하면 대량의 코드를 매우 빠르게 만들어 낼 수 있지만, JAX에 대한 모든 기여는 여전히 사람 리뷰어가 코드를 읽고, 검증하고, 최종 승인해야 합니다.
이 점을 염두에 두고 매우 큰 PR을 보내거나 짧은 시간에 여러 PR을 연달아 보내는 일은 피해 주세요. 리뷰는 사람의 속도로 진행된다는 점도 감안해 주세요.

### 소통
GitHub 토론이나 다른 포럼에서 다른 개발자와 소통할 때는 번역이나 문법 교정 외의 용도로 AI가 자신을 대신해 말하게 하지 마세요.
개발자가 챗봇과 이야기하고 싶다면 직접 하면 됩니다.

### AI 에이전트
JAX 프로젝트에서는 자율적으로 코드를 작성하고 풀 리퀘스트를 제출하는 AI 에이전트를 사용할 수 없습니다.
생성된 기여 내용은 반드시 위의 라이선스 섹션과 책임 섹션에 따라 사람이 확인해야 합니다.

### 감사의 글
이 섹션은 SymPy와 SciPy 개발자들의 AI 정책을 바탕으로 작성했습니다. 두 프로젝트의 개발자들께 감사드립니다.

## 풀 리퀘스트로 코드 기여하기

모든 개발은 git으로 진행하므로, git의 기본 지식이 있다고 가정합니다.

코드를 기여하려면 다음 단계를 따르세요:

1. [Google 기여자 라이선스 계약(CLA)](https://cla.developers.google.com/)에 서명합니다. 자세한 내용은 아래의 {ref}`pr-checklist`를 참고하세요.

2. [저장소 페이지](https://github.com/jax-ml/jax)에서 **Fork** 버튼을 클릭해 JAX 저장소를 포크합니다. 그러면 자신의 계정에 JAX 저장소의 사본이 만들어집니다.

3. 테스트를 실행할 수 있도록 로컬에 Python 3.12 이상을 설치합니다.

4. 포크한 저장소를 소스에서 `pip`으로 설치합니다. 이렇게 하면 코드를 수정하고 바로 테스트해 볼 수 있습니다:

   ```bash
   git clone https://github.com/YOUR_USERNAME/jax
   cd jax
   pip install -r build/test-requirements.txt  # 테스트에 필요한 패키지를 모두 설치합니다.
   pip install -e ".[cpu]"  # 현재 디렉터리의 JAX를 편집 가능 모드로 설치합니다.
   ```

5. JAX 저장소를 upstream 원격 저장소로 추가합니다. 변경 사항을 동기화할 때 사용합니다.

   ```bash
   git remote add upstream https://github.com/jax-ml/jax.git
   ```

6. 개발에 사용할 브랜치를 만듭니다:

   ```bash
   git checkout -b name-of-change
   ```

   그런 다음 즐겨 쓰는 편집기로 변경 사항을 구현합니다([Visual Studio Code](https://code.visualstudio.com/)를 권장합니다).

7. 저장소 최상위 디렉터리에서 다음을 실행해 코드가 JAX의 린트와 타입 검사를 통과하는지 확인합니다:

   ```bash
   pip install pre-commit
   pre-commit run --all
   ```

   자세한 내용은 {ref}`linting-and-type-checking`을 참고하세요.

8. 저장소 최상위 디렉터리에서 다음 명령을 실행해 테스트가 통과하는지 확인합니다:

   ```bash
   pytest -n auto tests/
   ```

   환경 변수 `JAX_ENABLE_X64=True`를 설정해 64비트 모드에서도 실행합니다:

   ```bash
   JAX_ENABLE_X64=True pytest -n auto tests/
   ```

   JAX의 테스트 스위트는 상당히 큽니다. 변경 사항을 다루는 테스트 파일을 알고 있다면 그 파일의 테스트만 실행해도 됩니다. 예를 들면 다음과 같습니다:

   ```bash
   pytest -n auto tests/lax_scipy_test.py
   ```

   `pytest -k` 플래그로 특정 테스트 이름과 일치하는 테스트만 골라 범위를 더 좁힐 수 있습니다:

   ```bash
   pytest -n auto tests/lax_scipy_test.py -k testLogSumExp
   ```

   JAX는 어떤 테스트를 실행할지 더 세밀하게 제어하는 방법도 제공합니다. 자세한 내용은 {ref}`running-tests`를 참고하세요.

9. 변경 사항이 만족스러우면 다음과 같이 커밋을 만듭니다([커밋 메시지 작성법](https://chris.beams.io/posts/git-commit/)):

   ```bash
   git add file1.py file2.py ...
   git commit -m "Your commit message"
   ```

   그런 다음 코드를 메인 저장소와 동기화합니다:

   ```bash
   git fetch upstream
   git rebase upstream/main
   ```

   마지막으로 개발 브랜치의 커밋을 푸시하고, 풀 리퀘스트를 만들 때 사용할 원격 브랜치를 포크에 만듭니다:

   ```bash
   git push --set-upstream origin name-of-change
   ```

   기여 내용은 반드시 커밋 하나로 만들어 주세요({ref}`single-change-commits` 참고).

10. JAX 저장소에서 풀 리퀘스트를 만들고 리뷰를 요청합니다. PR을 준비할 때 고려할 사항은 {ref}`pr-checklist`를 확인하고, 풀 리퀘스트 사용법을 더 알고 싶다면 [GitHub 도움말](https://help.github.com/articles/about-pull-requests/)을 참고하세요.

(pr-checklist)=

## JAX 풀 리퀘스트 체크리스트

JAX 풀 리퀘스트를 준비할 때 염두에 둘 사항은 다음과 같습니다:

### Google 기여자 라이선스 계약

이 프로젝트에 기여하려면 Google 기여자 라이선스 계약(CLA)이 필요합니다. 기여물의 저작권은 기여자(또는 기여자의 고용주)가 그대로 보유합니다. 이 계약은 기여물을 프로젝트의 일부로 사용하고 재배포할 권한을 우리에게 부여할 뿐입니다. 현재 등록된 계약을 확인하거나 새 계약에 서명하려면 <https://cla.developers.google.com/>을 방문하세요.

CLA는 보통 한 번만 제출하면 되므로, 이미 제출했다면(다른 프로젝트를 위한 것이었더라도) 다시 제출할 필요가 없을 것입니다. CLA에 서명했는지 확실하지 않다면 일단 PR을 여세요. 친절한 CI 봇이 확인해 줍니다.

(single-change-commits)=

### 변경 하나로 이루어진 커밋과 풀 리퀘스트

git 커밋은 그 자체로 완결된 하나의 변경이어야 하며, 내용을 잘 설명하는 메시지가 있어야 합니다. 그래야 리뷰하기 쉽고, 나중에 문제가 발견되었을 때 변경을 찾아내거나 되돌리기도 쉽습니다.

**풀 리퀘스트는 일반적으로 git 커밋 하나로 구성됩니다.** (대규모 리팩터링이나 내부 재작성 같은 경우에는 여러 개가 포함될 수도 있습니다.) 풀 리퀘스트의 리뷰를 준비하면서 여러 커밋을 하나로 합쳐야 할 수도 있습니다. 가능하면 PR 리뷰를 요청하기 전에 합쳐 주세요. 이때 `git rebase -i` 명령이 유용합니다.

(linting-and-type-checking)=

### 린트와 타입 검사

JAX는 [Pyrefly](https://pyrefly.org/)와 [ruff](https://docs.astral.sh/ruff/)를 사용해 코드 품질을 정적으로 검사합니다. 로컬에서 이 검사를 실행하는 가장 쉬운 방법은 [pre-commit](https://pre-commit.com/) 프레임워크를 사용하는 것입니다:

```bash
pip install pre-commit
pre-commit run --all-files
```

풀 리퀘스트에서 문서 노트북을 수정했다면 노트북에 대한 검사도 함께 실행됩니다(자세한 내용은 {ref}`update-notebooks`를 참고하세요).

### 전체 GitHub 테스트 스위트

PR을 올리면 GitHub CI에서 전체 테스트 스위트가 자동으로 실행됩니다. 여기서는 다양한 Python 버전, 의존성 버전, 설정 옵션을 테스트합니다. 로컬에서 발견하지 못한 실패가 이 테스트에서 드러나는 것은 흔한 일입니다. 문제를 고치려면 브랜치에 새 커밋을 푸시하면 됩니다.

### 비공개 테스트 스위트

PR 리뷰가 끝나면 JAX 메인테이너가 `pull ready` 표시를 합니다. 그러면 일반적인 GitHub CI에서는 사용할 수 없는 GPU 및 TPU 백엔드 테스트를 포함해 더 큰 규모의 테스트가 실행됩니다. 이 테스트의 자세한 결과는 공개되지 않지만, 실패가 발견되면 PR을 담당하는 JAX 메인테이너가 알려 드립니다. 예를 들어 수치 테스트의 허용 오차를 TPU와 CPU에서 다르게 설정해야 하는 경우가 드물지 않습니다.

### 휠 소스 업데이트

새 Python 패키지나 새 파일이 휠에 추가되면 다음 Bazel 타깃 중 하나를 업데이트해야 합니다:

[jax 휠 소스](https://github.com/jax-ml/jax/blob/0080c5c934d9e3668c93d88e2b94f66e05f9d8d8/BUILD.bazel#L29)

[jaxlib 휠 소스](https://github.com/jax-ml/jax/blob/0080c5c934d9e3668c93d88e2b94f66e05f9d8d8/jaxlib/tools/BUILD.bazel#L151)

[jax CUDA 플러그인 휠 소스](https://github.com/jax-ml/jax/blob/0080c5c934d9e3668c93d88e2b94f66e05f9d8d8/jaxlib/tools/BUILD.bazel#L210)

[jax CUDA pjrt 휠 소스](https://github.com/jax-ml/jax/blob/0080c5c934d9e3668c93d88e2b94f66e05f9d8d8/jaxlib/tools/BUILD.bazel#L318)

1. 정적 소스를 추가하는 경우: `static_srcs` 목록에 추가합니다.

   예: `jax` 휠에 `//:file.txt`를 추가합니다.

   ```
   wheel_sources(
      name = "jax_sources",
      data_srcs = [...],
      py_srcs = [...],
      static_srcs = [
         ...
         "//:file.txt"
      ],
   )
   ```

2. 플랫폼에 따라 달라지는 소스를 추가하는 경우: `data_srcs` 목록에 추가합니다.

   예: `jax` 휠에 `cc_library` 타깃 `//:cc_target`을 추가합니다.

   ```
   wheel_sources(
      name = "jax_sources",
      data_srcs = [
         ...
         "//:cc_target"
      ],
      py_srcs = [...],
      static_srcs = [...],
   )
   ```

   `data_srcs`에 있는 기존 타깃이 이미 `//:cc_target`에 전이적으로 의존한다면 명시적으로 추가할 필요가 없습니다.

3. 새 Python 패키지를 추가하는 경우: `__init__.py` 파일을 만들고, `__init__.py`를 소스로 포함하는 Bazel Python 규칙 타깃을 만들어 `py_srcs` 목록에 추가합니다.

   예: `jax` 휠에 새 패키지 `jax.test_package`를 추가합니다:

   `jax/test_package/BUILD` 파일의 내용은 다음과 같습니다:

   ```
   py_library(
      name = "init",
      srcs = ["__init__.py"],
      visibility = ["//visibility:public"],
   )
   ```

   ```
   wheel_sources(
      name = "jax_sources",
      data_srcs = [...],
      py_srcs = [
         ...
         "//jax/test_package:init",
      ],
      static_srcs = [...],
   )
   ```

4. 기존 패키지에 새 Python 소스를 추가하는 경우: 새 파일을 소스로 포함하도록 Bazel Python 규칙 타깃을 만들거나 업데이트하고 `py_srcs` 목록에 추가합니다.

   예: `jax` 휠에 새 파일 `jax/test_package/example.py`를 추가합니다:

   `jax/test_package/BUILD` 파일의 내용은 다음과 같습니다:

   ```
   py_library(
      name = "example",
      srcs = ["__init__.py",
               "example.py"],
      visibility = ["//visibility:public"],
   )
   ```

   ```
   wheel_sources(
      name = "jax_sources",
      data_srcs = [...],
      py_srcs = [
         ...
         "//jax/test_package:example",
      ],
      static_srcs = [...],
   )
   ```

   `py_srcs`에 있는 기존 타깃이 이미 `example.py`에 전이적으로 의존한다면 명시적으로 추가할 필요가 없습니다.
