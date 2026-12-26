(jax-501-security)=
# 보안 고려 사항

<!--* freshness: { reviewed: '2026-08-17' } *-->

이 페이지에서는 JAX 배포 환경을 보호하기 위한 기능을 설명합니다.

(jax-501-coordination-service-mtls)=
## JAX 코디네이션 서비스 보호하기

### 기본 설정

{func}`jax.distributed.initialize`는 프로세스 0에서 gRPC 코디네이션 서비스(coordination service)를 시작하고, 모든 프로세스가 클라이언트로서 여기에 연결합니다. 기본적으로 이 연결은 암호화되지도 인증되지도 않습니다. 보호되지 않은 연결을 사용하는데 공격자가 `coordinator_address`에 접근하거나, 코디네이터로 위장하거나, 네트워크 트래픽을 가로챌 수 있다면, 공격자는 클러스터 구동 과정, JAX의 키/값 저장소, 기타 서비스 기능을 관찰하거나 변조할 수 있습니다. JAX 외부의 보호 수단으로는 방화벽 규칙, Kubernetes 네트워크 정책, GCP의 [자동 전송 중 암호화](https://docs.cloud.google.com/docs/security/encryption-in-transit#encryption-transit-with-networks)가 있습니다.

코디네이션 서비스 연결을 직접 보호하고 싶다면, `jax.distributed.initialize`에서 상호 TLS(mutual TLS, mTLS)를 활성화하는 선택적 인자와 그에 대응하는 설정을 사용하면 됩니다. mTLS에서는 클라이언트와 서비스가 서로를 인증합니다. 각자 자신의 신원을 증명하는, 인증 기관(CA)이 서명한 인증서를 제시한 다음 이후의 트래픽을 암호화합니다. (TLS도 같지만 서버만 인증되며, 어떤 클라이언트든 연결할 수 있습니다.) 다시 말해 서비스에 대한 각 연결에서 클라이언트와 서비스는 모두 상대 "피어"(각각 서비스와 클라이언트)를 인증합니다.

mTLS를 활성화하려면 다음 인자를 모두 제공해야 합니다:
* `mtls_cert_file`(또는 환경 변수 `JAX_MTLS_CERT_FILE`): CA가 서명한 해당 프로세스의 인증서로, 피어에게 전송합니다
* `mtls_key_file`(또는 환경 변수 `JAX_MTLS_KEY_FILE`): 해당 프로세스의 개인 키로, 자신이 `mtls_cert_file`의 소유자임을 피어에게 증명하는 데 사용합니다
* `mtls_ca_file`(또는 환경 변수 `JAX_MTLS_CA_FILE`): CA의 인증서로, 피어 프로세스가 보낸 `mtls_cert_file`을 검증하는 데 사용합니다

이 파일들을 준비하는 방법은 이 문서의 범위를 벗어납니다.

선택적으로 `verify_secure_credentials`(또는 환경 변수 `JAX_DISTRIBUTED_VERIFY_SECURE_CREDENTIALS`)를 `True`로 설정하면, 위의 mTLS 인자가 하나도 제공되지 않아 보호되지 않은 연결을 사용하게 될 때 프로그램이 중단됩니다. mTLS 인자를 하나라도 설정했는데 mTLS가 제대로 구성되지 않았다면, `verify_secure_credentials`와 관계없이 JAX가 예외를 발생시킵니다.

### 피어 신원 검증

선택적으로 `mtls_peer_uri_prefix`(또는 환경 변수 `JAX_MTLS_PEER_URI_PREFIX`)를 제공할 수 있습니다. 이 값은 각 프로세스가 피어의 서명된 신원이 유효한지 판단하는 방식을 바꿉니다.

접두사가 없으면(기본 동작) 클라이언트는 서비스가 CA가 서명한 유효한 인증서를 제시하는지, 그리고 인증서의 신원 중 하나가 서비스의 호스트 이름(즉, `coordinator_address`)과 일치하는지를 모두 검증합니다. 서비스는 어떤 클라이언트 주소를 예상해야 하는지 목록을 갖고 있지 않으므로, 클라이언트가 CA가 서명한 유효한 인증서를 갖고 있는지만 검증합니다. CA에서 서명된 인증서를 받았다는 사실만으로 클라이언트를 신뢰할 수 있는, 전용 CA를 사용하는 많은 배포 환경에서는 이것으로 충분합니다.

접두사가 있으면 클라이언트와 서비스 모두 피어가 유효한 인증서를 제시하는지, 그리고 인증서의 신원(구체적으로는 [URI SAN](https://en.wikipedia.org/wiki/Public_key_certificate#Subject_Alternative_Name_certificate) 중 하나)이 해당 접두사로 시작하는지 검증합니다. 이 접두사 검사는 클라이언트가 수행하는 서비스 호스트 이름 검사를 대체합니다. 접두사를 지정하는 방식은 `coordinator_address`가 인증서의 어떤 신원과도 일치하지 않거나, 서비스가 클라이언트를 추가로 검증하게 하고 싶을 때 유용합니다. 예를 들어 [SPIFFE](https://spiffe.io/) 배포 환경에서는 서로 다른 워크로드가 하나의 CA를 함께 사용하는데, 이때 접두사를 사용하면 모든 연결이 같은 워크로드에서 오는지 확인할 수 있습니다.

접두사는 반드시 `/`로 끝나야 합니다. 그렇지 않으면 `spiffe://example.org` 같은 접두사가 `spiffe://example.org/my-job/`처럼 의도한 신원뿐만 아니라 `spiffe://example.org.evil/...`처럼 의도하지 않은 신원과도 일치하게 됩니다.

## TPU 서비스 보호하기

TPU 런타임은 멀티 호스트 TPU 토폴로지의 부트스트랩이나 멀티 슬라이스 네트워크 집합 연산 처리 등을 위해 자체 내부 서비스를 시작합니다. libtpu 0.0.46부터는 다음 환경 변수를 사용해 이 서비스에 mTLS를 활성화할 수 있습니다:

* `TLS_CERT_FILE`: 해당 프로세스의 서명된 인증서
* `TLS_KEY_FILE`: 해당 프로세스의 개인 키
* `TLS_CA_FILE`: CA의 인증서
* `TLS_VERIFIER`: `noop`, `subject_prefix`, `cel` 중 하나(기본값은 `noop`). `noop`은 양쪽 모두 유효한 인증서가 있는지만 확인하고 신원은 검증하지 않는다는 뜻입니다.
* `TLS_VERIFIER_PREFIX`: `TLS_VERIFIER=subject_prefix`일 때 요구할 피어 SAN 접두사. `JAX_MTLS_PEER_URI_PREFIX`와 달리 URI SAN뿐만 아니라 일반 이름(common name)과 모든 SAN 유형에 적용됩니다.
* `TLS_VERIFIER_CEL_EXPRESSION`: 변수 `common_name`, `dns_names`, `uri_names`, `ip_names`, `email_names`를 사용하는 [Common Expression Language](https://cel.dev/) 표현식. 피어의 신원을 받아들여야 하면 참을 반환합니다

mTLS와 접두사 검증의 동작 방식에 대한 자세한 내용은 위 섹션을 참고하세요.

## 기타 네트워크 연결

다음 네트워크 연결은 평문이며 인증되지 않습니다. JAX에는 이를 위한 보안 기능이 없으므로 방화벽 규칙, Kubernetes 네트워크 정책, GCP의 [자동 전송 중 암호화](https://docs.cloud.google.com/docs/security/encryption-in-transit#encryption-transit-with-networks) 같은 외부 수단을 고려하세요.

* CPU 집합 연산과 NVLink를 사용하지 않는 GPU 집합 연산
* 실행 중인 워크로드의 프로파일을 캡처하는 데 사용할 수 있는, {func}`jax.profiler.start_server`가 시작한 서버에 대한 연결
