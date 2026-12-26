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

(jax-201-profiling)=
# 벤치마킹과 프로파일링

<!--* freshness: { reviewed: '2026-07-09' } *-->

이 페이지에서는 JAX 프로그램을 측정하는 세 가지 방법을 다룹니다. *벤치마킹*(코드의 실행 시간을 재는 것으로, JAX에서는 약간의 주의가 필요합니다), *계산 프로파일링*(실제로 무엇이 어디서 얼마나 오래 실행되었는지 트레이스로 기록하기), *장치 메모리 프로파일링*(무엇이 왜 가속기의 메모리를 차지하고 있는지 확인하기)입니다. JAX가 GPU 메모리를 *할당*하는 방식과 메모리 부족 오류에 대처하는 방법은 {doc}`gpu-memory`를 참고하세요.

(jax-201-benchmarking)=
## JAX 코드 벤치마킹

까다로운 함수를 이제 막 JAX로 포팅했습니다. 정말 빨라졌을까요?

JAX 코드의 실행 시간을 잴 때, 특히 다른 시스템과 비교할 때는 JAX 특유의 다음 동작을 항상 염두에 두세요:

1. **JAX 코드는 JIT(Just-In-Time) 컴파일됩니다.** 대부분의 JAX 코드는 JIT 컴파일을 지원하도록 작성할 수 있으며, 그러면 *훨씬 빠르게* 실행될 수 있습니다({doc}`jit` 참고). JAX의 성능을 최대한 끌어내려면 가장 바깥쪽 함수 호출에 {func}`jax.jit`을 적용하세요.

   JAX 코드를 처음 실행할 때는 컴파일이 이루어지므로 더 느리다는 점을 기억하세요. JAX의 내장 함수도 JIT 컴파일되므로, 직접 작성한 코드에서 `jit`을 사용하지 않더라도 마찬가지입니다.
2. **JAX는 비동기 디스패치를 사용합니다.** 따라서 계산이 실제로 수행되었는지 보장하려면 `.block_until_ready()`를 호출해야 합니다({ref}`jax-201-async-dispatch` 참고).
3. **JAX는 기본적으로 32비트 dtype만 사용합니다.** 성능을 비교할 때는 dtype에 유의하세요. 64비트 계산은 32비트보다 비용이 크므로, 반드시 같은 정밀도로 비교해야 합니다(JAX의 기본값을 제어하는 방법은 {ref}`default-dtypes` 참고).
4. **CPU와 가속기 사이의 데이터 전송에는 시간이 걸립니다.** 함수를 계산하는 데 걸리는 시간만 측정하고 싶다면, 실행할 장치로 데이터를 먼저 전송해 두는 것이 좋습니다.

이 요령을 모두 적용해 JAX와 NumPy를 비교하는 마이크로벤치마크는 다음과 같습니다. IPython의 편리한 [`%time`과 `%timeit` 매직](https://ipython.readthedocs.io/en/stable/interactive/magics.html#magic-time)을 사용합니다:

```python
import numpy as np
import jax

def f(x):  # 벤치마크할 함수 (NumPy와 JAX에서 모두 동작)
    return x.T @ (x - x.mean(axis=0))

x_np = np.ones((1000, 1000), dtype=np.float32)  # JAX의 기본 dtype과 동일
%timeit f(x_np)  # NumPy 실행 시간 측정

# JAX 장치 전송 시간 측정
%time x_jax = jax.device_put(x_np).block_until_ready()

f_jit = jax.jit(f)
%time f_jit(x_jax).block_until_ready()  # JAX 컴파일 시간 측정
%timeit f_jit(x_jax).block_until_ready()  # JAX 실행 시간 측정
```

벤치마크는 얼마나 오래 걸리는지를 알려 줍니다. 시간이 어디에 쓰이는지 알아내려면 프로파일을 수집하세요.

(jax-201-profiling-computation)=
## 계산 프로파일링

JAX의 주된 프로파일링 도구는 [XProf](https://openxla.org/xprof)입니다. 장치별 타임라인, 연산 수준 통계, 메모리 사용량 등 프로그램 실행의 상세한 트레이스를 기록하고 시각화합니다. 그다음에는 두 가지 대안을 다룹니다. 트레이스를 대화형으로 빠르게 살펴보는 Perfetto 통합과, GPU 전용 분석을 위한 NVIDIA의 Nsight 도구입니다.

(jax-201-xprof)=
### XProf(TensorBoard 프로파일링)

XProf는 GPU와 TPU의 활동을 포함해 프로그램의 성능 트레이스와 프로파일을 수집하고 시각화합니다. 최종 결과는 다음과 같은 모습입니다:

![XProf 예시](../_static/tensorboard_profiler.png)

#### 설치

XProf는 TensorBoard 플러그인으로도, 독립 실행 프로그램으로도 사용할 수 있습니다:
```shell
pip install xprof
```

TensorBoard가 설치되어 있다면 `xprof` pip 패키지는 TensorBoard Profiler 플러그인도 함께 설치합니다. TensorFlow나 TensorBoard는 한 가지 버전만 설치하도록 주의하세요. 그렇지 않으면 {ref}`아래 <jax-201-multiple-installs>`에서 설명하는 "duplicate plugins" 오류가 발생할 수 있습니다. TensorBoard 설치에 대한 자세한 내용은 <https://www.tensorflow.org/guide/profiler>를 참고하세요.

TensorBoard 나이틀리 버전으로 프로파일링하려면 XProf도 나이틀리 버전이 필요합니다:
```shell
pip install tb-nightly xprof-nightly
```

#### XProf와 TensorBoard

XProf는 TensorBoard의 프로파일링 및 트레이스 캡처 기능을 뒷받침하는 도구입니다. `xprof`가 설치되어 있으면 TensorBoard에 "Profile" 탭이 나타납니다. 같은 로그 디렉터리를 가리키도록 실행하기만 하면, 이 탭을 사용하는 것은 XProf를 독립적으로 실행하는 것과 동일합니다. 프로파일 캡처, 분석, 보기 기능이 모두 포함됩니다. XProf는 이전에 권장되던 `tensorboard_plugin_profile`의 기능을 대체합니다.

```shell
$ tensorboard --logdir=/tmp/profile-data
[...]
Serving TensorBoard on localhost; to expose to the network, use a proxy or pass --bind_all
TensorBoard 2.19.0 at http://localhost:6006/ (Press CTRL+C to quit)
```

Google Cloud에서는 TensorBoard와 XProf를 쉽게 설정하고 호스팅하며 실행 후 분석 결과를 저장할 수 있도록 [`cloud-diagnostics-xprof`](https://github.com/AI-Hypercomputer/cloud-diagnostics-xprof)를 사용할 것을 권장합니다.

#### 프로그램으로 캡처하기

{func}`jax.profiler.start_trace`와 {func}`jax.profiler.stop_trace` 함수를 코드에 넣어 프로파일러 트레이스를 캡처할 수 있습니다. 트레이스 파일을 기록할 디렉터리를 지정해 {func}`~jax.profiler.start_trace`를 호출하세요. 이 디렉터리는 XProf를 시작할 때 사용하는 `--logdir` 디렉터리와 같아야 합니다. 그런 다음 XProf로 트레이스를 볼 수 있습니다.

예를 들어 프로파일러 트레이스를 수집하려면 다음과 같이 합니다:

```python
import jax

jax.profiler.start_trace("/tmp/profile-data")

# 프로파일링할 연산을 실행합니다
key = jax.random.key(0)
x = jax.random.normal(key, (5000, 5000))
y = x @ x
y.block_until_ready()

jax.profiler.stop_trace()
```

{func}`~jax.block_until_ready` 호출에 주목하세요. 장치에서의 실행이 트레이스에 확실히 캡처되도록 하기 위한 것입니다. 이것이 필요한 이유는 {ref}`jax-201-async-dispatch`를 참고하세요.

`start_trace`와 `stop_trace` 대신 {func}`jax.profiler.trace` 컨텍스트 관리자를 사용할 수도 있습니다:

```python
import jax

with jax.profiler.trace("/tmp/profile-data"):
  key = jax.random.key(0)
  x = jax.random.normal(key, (5000, 5000))
  y = x @ x
  y.block_until_ready()
```

(jax-201-viewing-trace)=
#### 트레이스 보기

트레이스를 캡처한 뒤에는 XProf UI로 볼 수 있습니다.

독립 실행형 XProf 명령에 로그 디렉터리를 지정하면 프로파일러 UI를 바로 실행할 수 있습니다:

```shell
$ xprof --port 8791 /tmp/profile-data
Attempting to start XProf server:
  Log Directory: /tmp/profile-data
  Port: 8791
XProf at http://localhost:8791/ (Press CTRL+C to quit)
```

브라우저에서 표시된 URL(예: http://localhost:8791/)로 이동하면 프로파일을 볼 수 있습니다.

사용할 수 있는 트레이스는 왼쪽의 "Runs" 드롭다운 메뉴에 나타납니다. 관심 있는 실행을 선택한 다음 "Tools" 드롭다운에서 trace_viewer를 선택하세요. 그러면 실행 타임라인이 보일 것입니다. WASD 키로 트레이스를 탐색하고, 클릭하거나 드래그해 이벤트를 선택하면 자세한 정보를 볼 수 있습니다. 트레이스 뷰어 사용법에 대한 자세한 내용은 [XProf 트레이스 뷰어 문서](https://openxla.org/xprof/trace_viewer)를 참고하세요.

트레이스 뷰어 외에도 XProf에는 같은 프로파일을 분석하는 다른 도구가 있습니다:

- [Framework Op Stats](https://openxla.org/xprof/framework_op_stats)
- [Graph Viewer](https://openxla.org/xprof/graph_viewer)
- [HLO Op Stats](https://openxla.org/xprof/hlo_op_stats)
- [Memory Profile](https://openxla.org/xprof/memory_profile)
- [Memory Viewer](https://openxla.org/xprof/memory_viewer)
- [HLO Op Profile](https://openxla.org/xprof/hlo_op_profile)
- [Roofline Model](https://openxla.org/xprof/roofline_model)

#### XProf로 수동 캡처하기

다음은 실행 중인 프로그램에서 N초 동안의 트레이스를 수동으로 캡처하는 방법입니다.

1. XProf 서버를 시작합니다:

    ```shell
    xprof --logdir /tmp/profile-data/
    ```

    <http://localhost:8791/>에서 XProf를 불러올 수 있어야 합니다. `--port` 플래그로 다른 포트를 지정할 수 있습니다. 원격 서버에서 JAX를 실행한다면 아래의 {ref}`jax-201-remote-profiling`을 참고하세요.<br /><br />

1. 프로파일링할 Python 프로그램이나 프로세스에서, 시작 부분에 가까운 곳에 다음을 추가합니다:

   ```python
   import jax.profiler
   jax.profiler.start_server(9999)
   ```

    이 코드는 XProf가 연결할 프로파일러 서버를 시작합니다. 다음 단계로 넘어가기 전에 프로파일러 서버가 실행 중이어야 합니다. 서버를 다 사용했으면 `jax.profiler.stop_server()`를 호출해 종료할 수 있습니다.

    오래 실행되는 프로그램의 일부(예: 긴 학습 루프)를 프로파일링하려면, 이 코드를 프로그램의 시작 부분에 넣고 평소처럼 프로그램을 시작하면 됩니다. 짧은 프로그램(예: 마이크로벤치마크)을 프로파일링하려면, IPython 셸에서 프로파일러 서버를 시작하고 다음 단계에서 캡처를 시작한 뒤 `%run`으로 짧은 프로그램을 실행하는 방법이 있습니다. 또는 프로그램의 시작 부분에서 프로파일러 서버를 시작하고 `time.sleep()`을 사용해 캡처를 시작할 시간을 충분히 확보하는 방법도 있습니다.<br /><br />

1. <http://localhost:8791/>을 열고 왼쪽 위의 "CAPTURE PROFILE" 버튼을 클릭합니다. 프로파일 서비스 URL로 "localhost:9999"를 입력합니다(이전 단계에서 시작한 프로파일러 서버의 주소입니다). 프로파일링할 시간을 밀리초 단위로 입력하고 "CAPTURE"를 클릭합니다.<br /><br />

1. 프로파일링할 코드가 아직 실행 중이 아니라면(예: Python 셸에서 프로파일러 서버를 시작한 경우), 캡처가 진행되는 동안 코드를 실행합니다.<br /><br />

1. 캡처가 끝나면 XProf가 자동으로 새로 고쳐집니다. (XProf의 모든 프로파일링 기능이 JAX와 연결되어 있지는 않으므로, 처음에는 아무것도 캡처되지 않은 것처럼 보일 수 있습니다.) 왼쪽의 "Tools"에서 `trace_viewer`를 선택하고, 위의 {ref}`jax-201-viewing-trace`에서 설명한 대로 프로파일을 살펴보세요.

#### 커스텀 트레이스 이벤트 추가하기

기본적으로 트레이스 뷰어의 이벤트는 대부분 저수준의 JAX 내부 함수입니다. 코드에서 {class}`jax.profiler.TraceAnnotation`과 {func}`jax.profiler.annotate_function`을 사용하면 직접 정의한 이벤트와 함수를 추가할 수 있습니다.

이를 보완하는 도구로 {func}`jax.named_scope`가 있습니다. 컨텍스트 안에서 만들어진 *연산*에 이름을 붙입니다. 트레이스 어노테이션과 달리 이 이름은 jaxpr과 컴파일된 HLO까지 전달되므로, 트레이스 타임라인뿐 아니라 XProf의 연산 수준 화면(그리고 컴파일러 덤프)에도 나타납니다.

#### 프로파일러 옵션 설정하기

`start_trace` 함수는 선택적 매개변수 `profiler_options`를 받으며, 이를 통해 프로파일러의 동작을 세밀하게 제어할 수 있습니다. 이 매개변수는 `jax.profiler.ProfileOptions`의 인스턴스여야 합니다.
<!-- TODO: Add API documentation for jax.profiler.ProfileOptions -->

예를 들어 모든 Python 및 호스트 트레이스를 비활성화하려면 다음과 같이 합니다:

```python
import jax

options = jax.profiler.ProfileOptions()
options.python_tracer_level = 0
options.host_tracer_level = 0
jax.profiler.start_trace("/tmp/profile-data", profiler_options=options)

# 프로파일링할 연산을 실행합니다
key = jax.random.key(0)
x = jax.random.normal(key, (5000, 5000))
y = x @ x
y.block_until_ready()

jax.profiler.stop_trace()
```

##### 일반 옵션

1.  `host_tracer_level`: 호스트 측 활동의 트레이스 수준을 설정합니다.

    지원되는 값:

    `0`: 호스트(CPU) 트레이싱을 완전히 비활성화합니다.

    `1`: 사용자가 계측한 TraceMe 이벤트만 트레이싱합니다.

    `2`: 수준 1의 트레이스에 더해, 비용이 큰 XLA 연산 같은 고수준 프로그램 실행 세부 정보를 포함합니다(기본값).

    `3`: 수준 2의 트레이스에 더해, 비용이 작은 XLA 연산 같은 더 상세한 저수준 프로그램 실행 세부 정보를 포함합니다.

2.  `python_tracer_level`: Python 트레이싱의 활성화 여부를 제어합니다.

    지원되는 값:

    `0`: Python 함수 호출 트레이싱을 비활성화합니다.

    `1`: Python 트레이싱을 활성화합니다(기본값).

##### 고급 설정 옵션

###### TPU 옵션

1.  `tpu_trace_mode`: TPU 트레이싱 모드를 지정합니다.

    지원되는 값:

    `TRACE_ONLY_HOST`: 호스트 측(CPU) 활동만 트레이싱하고, 장치(TPU/GPU) 트레이스는 수집하지 않습니다.

    `TRACE_ONLY_XLA`: 장치에서 XLA 수준의 연산만 트레이싱합니다.

    `TRACE_COMPUTE`: 장치에서 계산 연산을 트레이싱합니다.

    `TRACE_COMPUTE_AND_SYNC`: 장치에서 계산 연산과 동기화 이벤트를 모두 트레이싱합니다.

    `tpu_trace_mode`를 지정하지 않으면 트레이스 모드는 기본값인 `TRACE_ONLY_XLA`가 됩니다.

2.  `tpu_num_sparse_cores_to_trace`: TPU에서 트레이싱할 희소 코어(sparse core)의 수를 지정합니다.
3.  `tpu_num_sparse_core_tiles_to_trace`: TPU에서 각 희소 코어 안의 트레이싱할 타일 수를 지정합니다.
4.  `tpu_num_chips_to_profile_per_task`: 태스크당 프로파일링할 TPU 칩의 수를 지정합니다.
5.  `tpu_perf_counters`: 성능 카운터의 수집을 제어합니다. 기본값은 `True`입니다.

```{note}
전력 모니터링과 주기적 카운터 샘플링을 포함한 고급 프로파일링 플래그의 전체 목록은 OpenXLA XProf 저장소의 [고급 프로파일러 옵션](https://github.com/openxla/xprof/blob/master/docs/advanced_profiler_options.md)을 참고하세요.
```

###### GPU 옵션

GPU 프로파일링에는 다음 옵션을 사용할 수 있습니다:

*   `gpu_max_callback_api_events`: CUPTI 콜백 API가 수집하는 이벤트의 최대 수를 설정합니다. 기본값은 `2*1024*1024`입니다.
*   `gpu_max_activity_api_events`: CUPTI 활동 API가 수집하는 이벤트의 최대 수를 설정합니다. 기본값은 `2*1024*1024`입니다.
*   `gpu_max_annotation_strings`: 수집할 수 있는 어노테이션 문자열의 최대 수를 설정합니다. 기본값은 `1024*1024`입니다.
*   `gpu_enable_nvtx_tracking`: CUPTI에서 NVTX 추적을 활성화합니다. 기본값은 `False`입니다.
*   `gpu_enable_cupti_activity_graph_trace`: CUDA 그래프에 대한 CUPTI 활동 그래프 트레이싱을 활성화합니다. 기본값은 `False`입니다.
*   `gpu_pm_sample_counters`: CUPTI의 PM 샘플링 기능으로 수집할 GPU 성능 모니터링(Performance Monitoring) 지표를 쉼표로 구분한 문자열입니다(예: `"sm__cycles_active.avg.pct_of_peak_sustained_elapsed"`). PM 샘플링은 기본적으로 비활성화되어 있습니다. 사용할 수 있는 지표는 [NVIDIA의 CUPTI 문서](https://docs.nvidia.com/cupti/main/main.html#metrics-table)를 참고하세요.
*   `gpu_pm_sample_interval_us`: CUPTI PM 샘플링의 샘플링 간격을 마이크로초 단위로 설정합니다. 기본값은 `500`입니다.
*   `gpu_pm_sample_buffer_size_per_gpu_mb`: CUPTI PM 샘플링을 위한 장치당 시스템 메모리 버퍼 크기를 MB 단위로 설정합니다. 기본값은 64MB이고, 지원되는 최댓값은 4GB입니다.
*   `gpu_num_chips_to_profile_per_task`: 태스크당 프로파일링할 GPU 장치의 수를 지정합니다. 지정하지 않거나, 0으로 설정하거나, 유효하지 않은 값으로 설정하면 사용 가능한 모든 GPU를 프로파일링합니다. 트레이스 수집 크기를 줄이는 데 사용할 수 있습니다.
*   `gpu_dump_graph_node_mapping`: 활성화하면 CUDA 그래프 노드 매핑 정보를 트레이스에 덤프합니다. 기본값은 `False`입니다.

###### 예제

```python
options = jax.profiler.ProfileOptions()
options.advanced_configuration = {"tpu_trace_mode" : "TRACE_ONLY_HOST", "tpu_num_sparse_cores_to_trace" : 2}
```

인식할 수 없는 키나 옵션 값을 사용하면 `InvalidArgumentError`가 발생합니다.

#### 문제 해결

##### GPU 프로파일링

GPU에서 실행되는 프로그램이라면 트레이스 뷰어의 위쪽에 GPU 스트림의 트레이스가 나타나야 합니다. 호스트 트레이스만 보인다면 프로그램 로그나 출력에 다음 오류 메시지가 있는지 확인하세요.

**CUPTI 또는 `libcupti.so`를 불러올 수 없다는 오류가 발생하는 경우:** GPU 트레이싱은 NVIDIA의 CUPTI 라이브러리를 사용합니다.

- 권장되는 pip 설치 방식(`jax[cuda13]` 또는 `jax[cuda12]`)에서는 JAX가 설치하는 `nvidia-cuda-cupti` 휠에 CUPTI가 들어 있으므로, 설치 명령을 다시 실행해 복구하세요. 또한 `LD_LIBRARY_PATH`가 설정되어 있지 않은지 확인하세요. 이 변수는 pip로 설치한 CUDA 라이브러리보다 우선할 수 있습니다({doc}`/installation` 참고).
- 로컬 CUDA 설치 방식(`jax[cuda13-local]` 또는 `jax[cuda12-local]`)에서는 `libcupti.so`가 들어 있는 디렉터리를 `LD_LIBRARY_PATH`에 추가하세요. 보통 CUDA 설치 경로의 `extras/CUPTI/lib64` 아래에 있으며, `find / -name 'libcupti.so*' 2>/dev/null`로 찾을 수 있습니다.

메시지가 계속 나타나더라도 트레이스 뷰어에 GPU 스트림이 표시되는지 확인해 보세요. 라이브러리를 여러 위치에서 찾기 때문에, 모든 것이 정상적으로 동작할 때도 메시지가 나타나는 경우가 있습니다.

**다음과 같은 오류가 발생하는 경우: `failed with error CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`**<br />
NVIDIA 드라이버가 GPU 성능 카운터의 사용을 관리자로 제한하고 있습니다. 제한을 해제하려면 다음 명령을 실행하세요(재부팅이 필요합니다):
```shell
echo 'options nvidia "NVreg_RestrictProfilingToAdminUsers=0"' | sudo tee -a /etc/modprobe.d/nvidia-kernel-common.conf
sudo update-initramfs -u
sudo reboot now
```

자세한 내용은 [이 오류에 대한 NVIDIA 문서](https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-cupti)를 참고하세요.

(jax-201-remote-profiling)=
##### 원격 머신에서 프로파일링하기

프로파일링할 JAX 프로그램이 원격 머신에서 실행 중이라면, 위의 모든 절차를 원격 머신에서 실행하고(특히 TensorBoard 서버를 원격 머신에서 시작하고), SSH 로컬 포트 포워딩을 사용해 로컬 머신에서 TensorBoard 웹 UI에 접속하는 방법이 있습니다. 다음 SSH 명령으로 TensorBoard의 기본 포트 6006을 로컬 머신에서 원격 머신으로 포워딩하세요(독립 실행형 XProf라면 대신 XProf의 포트를 포워딩하세요. 기본값은 8791입니다):

```shell
ssh -L 6006:localhost:6006 <remote server address>
```

Google Cloud를 사용한다면 다음과 같이 합니다:
```bash
$ gcloud compute ssh <machine-name> -- -L 6006:localhost:6006
```

(jax-201-multiple-installs)=
##### 여러 TensorBoard가 설치된 경우

**TensorBoard를 시작할 때 다음과 같은 오류가 발생하며 실패하는 경우: `ValueError: Duplicate plugins for name projector`**

보통 두 가지 버전의 TensorBoard나 TensorFlow가 설치되어 있기 때문입니다(예를 들어 `tensorflow`, `tf-nightly`, `tensorboard`, `tb-nightly` pip 패키지에는 모두 TensorBoard가 포함되어 있습니다). pip 패키지 하나만 제거하면 `tensorboard` 실행 파일이 삭제될 수 있고 이를 되돌리기가 어려우므로, 모두 제거한 뒤 한 가지 버전만 다시 설치해야 할 수도 있습니다:

```shell
pip uninstall tensorflow tf-nightly tensorboard tb-nightly xprof xprof-nightly tensorboard-plugin-profile tbp-nightly
pip install tensorboard xprof
```

### 트레이스에서 살펴볼 것

트레이스에서 흔히 볼 수 있는 특징과 그 일반적인 의미는 다음과 같습니다:

- **장치 타임라인에서 연산 사이의 빈틈.** 장치가 유휴 상태로 호스트를 기다리고 있습니다. 일반적인 원인은 연산을 하나씩 즉시 디스패치하는 것(프로그램의 더 많은 부분을 `jax.jit`으로 감싸세요), 스텝 사이의 임계 경로에 있는 Python 작업(데이터 로딩, 로깅), 또는 값을 호스트로 가져오면서 강제되는 동기화(디버그 출력 포함, {doc}`debugging` 참고)입니다.
- **오래 걸리는 첫 번째 스텝.** 컴파일 때문이며, JAX 타입 시그니처마다 한 번씩 발생하는 것이 정상입니다. 계속 발생한다면 다시 트레이싱하고 있는 것입니다. {doc}`slow-compilation`을 참고하세요.
- **연달아 실행되는 수많은 작은 커널.** 연산당 오버헤드가 지배적입니다. JIT 컴파일하는 영역을 더 크게 잡으면 컴파일러가 융합할 수 있는 대상이 늘어납니다.
- **오래 걸리는 집합 연산.** 샤딩된 프로그램에서 `all-gather`, `reduce-scatter`, `all-reduce` 같은 연산에 쓰인 시간은 통신 시간입니다. 이를 계산 시간과 비교해 프로그램이 통신에 의해 제한되는지 판단하고, 그렇다면 샤딩 전략({doc}`sharding`)을 다시 검토하세요.
- **메모리 압박.** Memory Profile과 Memory Viewer 도구를 사용해 시간에 따른 할당량과 최대 사용 시점의 세부 내역을 확인하세요. 아래의 {ref}`jax-201-memory-profiling`을 참고하세요.

### 분산 코드 프로파일링

트레이스는 프로세스별로 캡처되며 로컬 장치마다 타임라인이 하나씩 있습니다. 따라서 한 호스트의 GPU 8개 전부(또는 TPU 호스트의 모든 칩)에서 실행되는 단일 프로세스 프로그램은 별도의 설정 없이도 캡처할 수 있으며, 샤딩된 계산이 실행하는 집합 연산도 포함됩니다. 멀티 프로세스 프로그램에서는 각 프로세스에서 프로파일러 서버를 시작하세요. XProf의 캡처 대화 상자에는 쉼표로 구분한 프로파일러 서비스 주소 목록을 입력할 수 있으므로, 여러 호스트를 하나의 프로파일로 캡처할 수 있습니다. (멀티 프로세스 프로그래밍 자체는 시스템 문서에서 다룹니다. {ref}`jax-501-multiprocess`를 참고하세요.)

### Perfetto로 프로그램 트레이스 보기

XProf보다 가벼운 대안으로, JAX 프로파일러는 [Perfetto 시각화 도구](https://ui.perfetto.dev)에서 볼 수 있는 트레이스를 생성할 수 있습니다. 아무것도 설치하지 않고 대화형으로 빠르게 살펴볼 때 유용합니다. 현재 이 방법은 링크를 클릭하고 Perfetto UI가 트레이스를 불러올 때까지 프로그램을 멈춥니다.

```python
with jax.profiler.trace("/tmp/jax-trace", create_perfetto_link=True):
  # 프로파일링할 연산을 실행합니다
  key = jax.random.key(0)
  x = jax.random.normal(key, (5000, 5000))
  y = x @ x
  y.block_until_ready()
```

이 계산이 끝나면 프로그램이 `ui.perfetto.dev` 링크를 열라는 안내를 표시합니다. 링크를 열면 Perfetto UI가 트레이스 파일을 불러와 시각화 도구를 엽니다.

![Perfetto 트레이스 뷰어](../_static/perfetto.png)

링크를 불러온 뒤에는 프로그램 실행이 계속됩니다. 이 링크는 한 번 열면 더 이상 유효하지 않지만, 계속 유효한 새 URL로 리디렉션됩니다. 그런 다음 Perfetto UI의 "Share" 버튼을 클릭하면 다른 사람과 공유할 수 있는 트레이스의 영구 링크를 만들 수 있습니다.

#### 원격 프로파일링

(호스팅된 VM 등) 원격으로 실행 중인 코드를 프로파일링할 때 링크가 동작하려면 포트 9001에 SSH 터널을 만들어야 합니다. 다음 명령으로 할 수 있습니다:
```bash
$ ssh -L 9001:127.0.0.1:9001 <user>@<host>
```
Google Cloud를 사용한다면 다음과 같이 합니다:
```bash
$ gcloud compute ssh <machine-name> -- -L 9001:127.0.0.1:9001
```

#### 수동 캡처

`jax.profiler.trace`를 사용해 프로그램으로 트레이스를 캡처하는 대신, 대상 스크립트에서 `jax.profiler.start_server(<port>)`를 호출해 프로파일링 서버를 시작할 수 있습니다. 스크립트의 일부에서만 프로파일러 서버가 필요하다면 `jax.profiler.stop_server()`를 호출해 종료할 수 있습니다.

스크립트가 실행 중이고 프로파일러 서버가 시작되었다면, 다음을 실행해 트레이스를 수동으로 캡처할 수 있습니다:
```bash
$ python -m jax.collect_profile <port> <duration_in_ms>
```

기본적으로 결과 트레이스 정보는 임시 디렉터리에 저장되지만, `--log_dir=<directory of choice>`를 전달해 바꿀 수 있습니다. 트레이서 수준도 `--host_tracer_level=2`, `--device_tracer_level=1`, `--python_tracer_level=1`(모두 기본값)처럼 플래그로 전달할 수 있으며, `--device_tracer_level=0`은 장치 트레이싱을 끕니다. 또한 기본적으로 프로그램은 `ui.perfetto.dev` 링크를 열라는 안내를 표시합니다. 링크를 열면 Perfetto UI가 트레이스 파일을 불러와 시각화 도구를 엽니다. 이 동작을 비활성화하려면 `--no_perfetto_link`를 전달하세요. 또는 TensorBoard가 `log_dir`을 가리키게 하여 트레이스를 분석할 수도 있습니다(위의 "XProf(TensorBoard 프로파일링)" 섹션 참고).

### Nsight

NVIDIA의 `Nsight` 도구를 사용해 GPU에서 JAX 코드를 트레이싱하고 프로파일링할 수 있습니다. 자세한 내용은 [`Nsight` 문서](https://developer.nvidia.com/tools-overview)를 참고하세요.

(jax-201-memory-profiling)=
## 장치 메모리 프로파일링

대부분의 장치 메모리 관련 질문(무엇보다 "프로그램이 왜 메모리 부족으로 종료되었을까?")에는 [XProf](jax-201-xprof)를 권장하며, 위에서 설명한 것과 같은 트레이스 캡처를 사용합니다. 프로파일을 수집한 다음 [Memory Profile](https://openxla.org/xprof/memory_profile)과 [Memory Viewer](https://openxla.org/xprof/memory_viewer) 도구를 열면 시간에 따른 메모리 사용량, 최대 사용 시점의 할당 내역, 각 버퍼의 크기와 수명을 볼 수 있습니다.

JAX에는 다른 관점을 제공하는 두 번째 보완적인 메모리 프로파일러도 있습니다. 장치에 살아 있는 모든 버퍼의 *스냅샷*을 만들고, 각 버퍼를 할당한 Python 호출 스택과 연결해 보여 줍니다. XProf는 프로파일링한 구간 *안에서* 일어나는 일을 보여 주는 반면, 이 스냅샷은 원하는 순간에 무엇이 메모리에 상주하는지 보여 주며, 서로 다른 시점의 스냅샷을 비교할 수도 있습니다. 따라서 Python 참조 때문에 계속 살아 있으면서 스텝마다 쌓이는 버퍼, 즉 메모리 *누수*를 찾아내는 데 적합합니다.

### 설치

JAX 장치 메모리 프로파일러의 출력은 pprof(<https://github.com/google/pprof>)로 해석할 수 있습니다. 먼저 [설치 안내](https://github.com/google/pprof#building-pprof)에 따라 `pprof`를 설치하세요. 이 글을 쓰는 시점에 `pprof`를 설치하려면 먼저 [Go](https://golang.org/) 1.16 이상과 [Graphviz](http://www.graphviz.org/)를 설치한 다음, 아래 명령을 실행해야 합니다.

```shell
go install github.com/google/pprof@latest
```

그러면 `pprof`가 `$GOPATH/bin/pprof`로 설치됩니다. `GOPATH`의 기본값은 `~/go`입니다.

```{note}
<https://github.com/google/pprof>의 `pprof`는 `gperftools` 패키지의 일부로 배포되는 같은 이름의 오래된 도구와 다릅니다. `gperftools` 버전의 `pprof`는 JAX에서 동작하지 않습니다.
```

### JAX 프로그램이 GPU 또는 TPU 메모리를 사용하는 방식 이해하기

장치 메모리 프로파일러는 JAX 프로그램이 GPU나 TPU 메모리를 많이 사용하는 이유를 알아내는 데 흔히 쓰입니다. 예를 들어 메모리 부족 문제를 디버깅할 때 사용합니다.

장치 메모리 프로파일을 디스크에 캡처하려면 {func}`jax.profiler.save_device_memory_profile`을 사용하세요. 예를 들어 다음 Python 프로그램을 생각해 봅시다:

```python
import jax
import jax.numpy as jnp
import jax.profiler

def func1(x):
  return jnp.tile(x, 10) * 0.5

def func2(x):
  y = func1(x)
  return y, jnp.tile(x, 10) + 1

x = jax.random.normal(jax.random.key(42), (1000, 1000))
y, z = func2(x)

z.block_until_ready()

jax.profiler.save_device_memory_profile("memory.prof")
```

먼저 위 프로그램을 실행한 다음, 아래 명령을 실행합니다.

```shell
pprof --http=: memory.prof
```

그러면 `pprof`가 웹 브라우저를 열어, 장치 메모리 프로파일을 콜 그래프 형식으로 시각화한 다음 화면을 보여 줍니다:

![장치 메모리 프로파일링 예시](../_static/device_memory_profile.svg)

콜 그래프는 살아 있는 각 버퍼가 할당된 시점의 Python 스택을 시각화한 것입니다. 예를 들어 이 경우 시각화 결과를 보면 `func2`와 그것이 호출한 함수들이 76.30MB를 할당했고, 그중 38.15MB는 `func2`가 `func1`을 호출한 부분에서 할당되었음을 알 수 있습니다. 콜 그래프 시각화를 해석하는 방법에 대한 자세한 내용은 [pprof 문서](https://github.com/google/pprof/blob/master/doc/README.md#interpreting-the-callgraph)를 참고하세요.

{func}`jax.jit`으로 컴파일한 함수의 내부는 장치 메모리 프로파일러에서 볼 수 없습니다. 즉 `jit`으로 컴파일한 함수 안에서 할당된 메모리는 모두 그 함수 전체에 귀속됩니다.

이 예제에서 `block_until_ready()`를 호출하는 이유는 장치 메모리 프로파일을 수집하기 전에 `func2`가 완료되도록 하기 위해서입니다. 자세한 내용은 {ref}`jax-201-async-dispatch`를 참고하세요.

### 메모리 누수 디버깅

REPL에서 먼저 간단히 확인할 때는 {func}`jax.live_arrays`를 사용하세요. 현재 백엔드에 살아 있는 모든 배열을 반환하므로, 별도의 도구 없이도 배열이 쌓이고 있는지 알아채기에 충분한 경우가 많습니다. 늘어나는 메모리의 원인이 되는 코드를 찾으려면 스냅샷을 사용하세요. `pprof`는 서로 다른 시점에 수집한 두 장치 메모리 프로파일 사이의 메모리 사용량 변화를 시각화할 수 있습니다. 예를 들어 계속 커지는 Python 리스트에 JAX 배열을 쌓는 다음 프로그램을 생각해 봅시다:

```python
import jax
import jax.numpy as jnp
import jax.profiler

def afunction():
  return jax.random.normal(jax.random.key(77), (1000000,))

z = afunction()

def anotherfunc():
  arrays = []
  for i in range(1, 10):
    x = jax.random.normal(jax.random.key(42), (i, 10000))
    arrays.append(x)
    x.block_until_ready()
    jax.profiler.save_device_memory_profile(f"memory{i}.prof")

anotherfunc()
```

실행이 끝난 시점의 장치 메모리 프로파일(`memory9.prof`)만 시각화하면, `anotherfunc`의 루프가 반복될 때마다 장치 메모리 할당이 더 쌓인다는 사실이 분명히 드러나지 않을 수 있습니다:

```shell
pprof --http=: memory9.prof
```

![실행이 끝난 시점의 장치 메모리 프로파일](../_static/device_memory_profile_leak1.svg)

`afunction` 안의 크지만 고정된 할당이 프로파일의 대부분을 차지하지만, 시간이 지나도 늘어나지는 않습니다.

`pprof`의 [`--diff_base` 기능](https://github.com/google/pprof/blob/master/doc/README.md#comparing-profiles)으로 루프 반복에 따른 메모리 사용량 변화를 시각화하면, 시간이 지나면서 프로그램의 메모리 사용량이 늘어나는 이유를 찾을 수 있습니다:

```shell
pprof --http=: --diff_base memory1.prof memory9.prof
```

![루프 반복에 따른 장치 메모리 프로파일의 차이](../_static/device_memory_profile_leak2.svg)

시각화 결과를 보면 메모리 증가의 원인이 `anotherfunc` 안의 `normal` 호출임을 알 수 있습니다.
