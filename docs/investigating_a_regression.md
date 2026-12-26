(investigating-a-regression)=
# 성능 저하 조사하기

<!--* freshness: { reviewed: '2023-11-15' } *-->

JAX를 업데이트했더니 속도가 느려졌나요?
시간이 조금 있어서 직접 조사해 볼 생각인가요?
먼저 JAX 이슈를 만들어 주세요.
성능 저하를 일으킨 커밋까지 정확히 찾아 준다면 큰 도움이 됩니다.

이 문서에서는 [15%의 성능 저하](https://github.com/jax-ml/jax/issues/17686)를 일으킨 커밋을 어떻게 찾아냈는지 설명합니다.

## 단계

재현 코드가 충분히 빠르게 실행된다면 어렵지 않게 할 수 있습니다. 이분 탐색이 아니라 무차별 대입 방식이지만, 재현 코드가 충분히 빠르다면 잘 동작합니다. 이 방식을 사용하면 항상 서로 호환되는 XLA와 JAX 커밋을 테스트하게 되고, XLA를 다시 컴파일하는 일도 줄어듭니다.

권장하는 조사 전략은 다음과 같습니다:
 1. 두 릴리스 사이의 나이틀리 컨테이너를 무차별 대입 방식으로 테스트합니다.
 2. XLA와 JAX의 동기화를 유지하면서 한 시간 단위로 다시 컴파일합니다.
 3. 최종 검증: 필요하면 커밋 몇 개를 수동으로 확인합니다(또는 git bisect를 사용합니다).

## 나이틀리 단위 조사

이 조사에는 [NVIDIA JAX-Toolbox 나이틀리 컨테이너](https://github.com/NVIDIA/JAX-Toolbox)를 사용할 수 있습니다.

- 어떤 날은 버그 때문에 컨테이너가 빌드되지 않거나 일시적인 성능 저하가 있습니다. 그런 날은 그냥 제외하세요.
- 그러면 성능 저하가 발생한 특정한 하루 또는 며칠로 범위가 좁혀집니다.
- 이 과정을 자동화하려면 스크립트 2개가 필요합니다:
    - test_runner.sh: 컨테이너와 테스트를 시작합니다.
    - test.sh: 빠진 의존성을 설치하고 테스트를 실행합니다.

다음은 이 이슈에 실제로 사용한 예제 스크립트입니다: https://github.com/jax-ml/jax/issues/17686
- test_runner.sh:
```
  for m in 7 8 9; do
    for d in `seq -w 1 30`; do
      docker run -v $PWD:/dir --gpus=all ghcr.io/nvidia/jax:nightly-2023-0${m}-${d} /bin/bash /dir/test.sh &> OUT-0${m}-${d}
    done
  Done
```

- test.sh:
```
  pip install jmp pyvista numpy matplotlib Rtree trimesh jmp termcolor orbax
  git clone https://github.com/Autodesk/XLB
  cd XLB
  export PYTHONPATH=.
  export CUDA_VISIBLE_DEVICES=0 # GPU는 1개만 필요합니다

  python3 examples/performance/MLUPS3d.py 256 200
```

그런 다음 각 출력을 grep으로 검색해 성능 저하가 언제 발생했는지 확인합니다: `grep MLUPS OUT*`. 우리가 얻은 결과는 다음과 같습니다:

```
OUT-07-06:MLUPS: 587.9240990200157
OUT-07-07:MLUPS: 587.8907972116419
OUT-07-08:MLUPS: 587.3186499464459
OUT-07-09:MLUPS: 587.3130127722537
OUT-07-10:MLUPS: 587.8526619429658
OUT-07-17:MLUPS: 570.1631097290182
OUT-07-18:MLUPS: 570.2819775617064
OUT-07-19:MLUPS: 570.1672213357352
OUT-07-20:MLUPS: 587.437153685251
OUT-07-21:MLUPS: 587.6702557143142
OUT-07-25:MLUPS: 577.3063618431178
OUT-07-26:MLUPS: 577.2362978080912
OUT-07-27:MLUPS: 577.2101850145785
OUT-07-28:MLUPS: 577.0716349809895
OUT-07-29:MLUPS: 577.4223280707176
OUT-07-30:MLUPS: 577.2255967221336
OUT-08-01:MLUPS: 577.277685388252
OUT-08-02:MLUPS: 577.0137874289354
OUT-08-03:MLUPS: 577.1333281553946
OUT-08-04:MLUPS: 577.305012020407
OUT-08-05:MLUPS: 577.2143988866626
OUT-08-06:MLUPS: 577.2409145495443
OUT-08-07:MLUPS: 577.2602819927345
OUT-08-08:MLUPS: 577.2823738293221
OUT-08-09:MLUPS: 577.3453199728248
OUT-08-11:MLUPS: 577.3161423260563
OUT-08-12:MLUPS: 577.1697775786824
OUT-08-13:MLUPS: 577.3049883393633
OUT-08-14:MLUPS: 576.9051978525331
OUT-08-15:MLUPS: 577.5331743016213
OUT-08-16:MLUPS: 577.5117505070573
OUT-08-18:MLUPS: 577.5930698237612
OUT-08-19:MLUPS: 577.3539885757353
OUT-08-20:MLUPS: 577.4190113959127
OUT-08-21:MLUPS: 577.300394253605
OUT-08-22:MLUPS: 577.4263792037783
OUT-08-23:MLUPS: 577.4087536357031
OUT-08-24:MLUPS: 577.1094728438082
OUT-08-25:  File "/XLB/examples/performance/MLUPS3d.py", line 5, in <module>
OUT-08-26:MLUPS: 537.0164618489928
OUT-08-27:MLUPS: 536.9545448661609
OUT-08-28:MLUPS: 536.2887650464874
OUT-08-29:MLUPS: 536.7178471720636
OUT-08-30:MLUPS: 536.6978912984252
OUT-09-01:MLUPS: 536.7030899164106
OUT-09-04:MLUPS: 536.5339818238837
OUT-09-05:MLUPS: 536.6507808565617
OUT-09-06:MLUPS: 536.7144494518315
OUT-09-08:MLUPS: 536.7376612408998
OUT-09-09:MLUPS: 536.7798324141778
OUT-09-10:MLUPS: 536.726157440174
OUT-09-11:MLUPS: 536.7446210750584
OUT-09-12:MLUPS: 536.6707332269023
OUT-09-13:MLUPS: 536.6777936517823
OUT-09-14:MLUPS: 536.7581523280307
OUT-09-15:MLUPS: 536.6156273667873
OUT-09-16:MLUPS: 536.7320935035265
OUT-09-17:MLUPS: 536.7104991444398
OUT-09-18:MLUPS: 536.7492269469092
OUT-09-19:MLUPS: 536.6760131792959
OUT-09-20:MLUPS: 536.7361260076634
```

이 결과에서 8월 24일은 정상이지만 8월 26일은 느려졌음을 알 수 있습니다. 8월 25일에는 다른 문제가 있어 결과를 얻지 못했습니다. 따라서 8월 24일과 8월 26일 사이를 한 시간 단위로 조사해야 합니다. 그보다 앞서 작은 속도 저하가 한 번 더 있었지만, 이 예제에서는 무시하겠습니다. 그 날짜 사이도 같은 방식으로 한 시간 단위로 조사하면 됩니다.

## 한 시간 단위 조사

이 단계에서는 두 날짜 사이의 매시간에 해당하는 JAX와 XLA를 체크아웃해 모두 다시 빌드하고 테스트를 실행합니다. 스크립트의 구조는 앞의 것과 다릅니다. 정상 동작하는 컨테이너를 시작한 뒤 계속 유지하고, 그 안에서 첫 빌드를 제외하고는 XLA 증분 빌드만 수행합니다. 그래서 첫 번째 반복 이후에는 훨씬 빠릅니다.

- test_runner2.sh:
```
  # 다음 컨테이너 안에서 이 스크립트를 실행하세요:
  # docker run -v $PWD:/dir --gpus=all ghcr.io/nvidia/jax:nightly-2023-08-24 /bin/bash
  cd /opt/xla-source
  git remote update
  cd /opt/jax-source
  git remote update
  pip install jmp pyvista numpy matplotlib Rtree trimesh jmp termcolor orbax
  cd /tmp
  git clone https://github.com/Autodesk/XLB
  cd XLB

  for d in `seq -w 24 26`; do
      for h in `seq -w 0 24`; do
          echo $m $d $h
          /bin/bash /dir/test2.sh Aug $d 2023 $h:00:00 &> OUT-08-${d}-$h
      done
  done
```

- test2.sh:
```
  echo "param: $@"
  cd /opt/xla-source
  git checkout `git rev-list -1 --before="$*" origin/main`
  git show -q
  cd /opt/jax-source
  git checkout `git rev-list -1 --before="$*" origin/main`
  git show -q

  rm /opt/jax-source/dist/jax*.whl
  build-jax.sh # 이 스크립트는 나이틀리 컨테이너에 들어 있습니다

  export PYTHONPATH=.
  export CUDA_VISIBLE_DEVICES=0 # GPU는 1개만 필요합니다

  python3 examples/performance/MLUPS3d.py 256 200
```

이제 새 출력 파일에 grep 명령을 실행하면 문제가 몇 시와 몇 시 사이에 나타났는지 알 수 있습니다.

## 최종 검증


이제 그 시간 사이의 JAX와 XLA 커밋 기록을 확인해야 합니다. 테스트할 커밋이 몇 개 있을 것입니다. 더 멋지게 하고 싶다면 git bisect를 사용해도 됩니다.

## 더 개선할 수 있을까요?

네! 크래시가 발생하는 회귀라면 이분 탐색을 할 수 있는 편이 유용할 것입니다. 하지만 더 복잡해집니다. 그런 방법을 문서로 기여하고 싶다면 PR을 보내 주세요 ;)

속도 저하의 경우에는 이분 탐색이 일부 정보를 가릴 수 있습니다. 이분 탐색을 했다면 여기서 성능 저하가 두 번 있었다는 사실을 이렇게 쉽게 알아채지 못했을 것입니다.
