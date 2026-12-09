# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | | |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
### 2.3 Attention (single-head, causal multi-head)
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):
- 초기 loss와 `ln(vocab_size)` 비교: ____ vs ____
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
- tiny-batch overfit: 초기 loss ____ -> 최종 loss ____ (____ step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | | | | | |
| Light | 1000 | 64 | | | | | |
| Basic | 3000 | 128 | | | | | |

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 macOS, PyTorch MPS(GPU) — python 3.12.16, torch 2.15.0
- loss curve: (이미지 첨부)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
- 감성 분류 loss, 관찰 정확도, 예측 예시:

### 4.1 실행 환경에 따른 결과 차이 (팀원 결과와 비교)

같은 seed(42)로 실행한 팀원 결과(`RyuSunwoo/mini_GPT_LLM` 브랜치 REPORT, Windows **CPU**)와 내 결과(macOS **MPS**)를 비교했다.

| 항목 | 내 결과 (MPS) | 팀원 (CPU) |
|---|---|---|
| 학습 전 loss | 5.939 | 5.861 |
| tiny-batch overfit | 5.850 → 0.0030 | 5.718 → 0.0030 |
| Smoke train / val loss | 5.750 → 4.556 / 5.802 → 4.434 | 같음 |
| Smoke backbone 분류 val 정확도 | 49.69% | 49.69% (예측 5개도 같음) |
| Light train / val loss (step 0 → 700) | 7.094 → 5.458 / 7.063 → 5.633 | 7.058 → 5.440 / 7.064 → 5.633 |
| Basic train / val loss | 8.161 → 6.741 / 8.162 → 6.806 | 8.156 → 6.759 / 8.162 → 6.805 |
| Light backbone 분류 val 정확도 (1/2/3 epoch) | 56.56 / 56.88 / **59.69%** | 53.75 / 56.56 / **56.25%** |
| Light 예측 예시 5개 중 정답 | 3개 | 4개 |

원인 후보를 하나씩 지웠다.

- 코드: `src/` 구현 7개 파일은 변수 이름·줄바꿈만 다르다. `configs.py`, `utils.py`, `tests/`는 같다. `bpe.py`는 3만 자로 vocab 300·600을 학습해 merges와 encode 결과가 같음을 확인했다.
- 하이퍼파라미터·parameter 수: 같다 (Light 660,224 / 분류 198,402 중 532,482).
- 실행 횟수: 학습 셀마다 `set_seed(42)`를 다시 호출하고 checkpoint를 덮어쓰므로 영향 없다.

남은 차이는 **계산 장치**다.

1. `set_seed`는 난수 생성기의 시작점을 정할 뿐이고, CPU와 MPS는 생성기가 따로 있어 같은 seed에서도 다른 난수열을 낸다.
2. dropout은 모델이 있는 장치에서 난수를 뽑는다. `drop_rate`가 Smoke는 0.0, Light·Basic은 0.1이다.
3. 그래서 Smoke는 장치 난수를 쓰지 않아(가중치 초기화와 shuffle은 CPU 난수) 결과가 소수점까지 같고, Light·Basic은 첫 step부터 갈라진다.
4. 학습 전 loss와 tiny-batch 시작 loss가 다른 것도 같은 이유다. 노트북이 입력을 `torch.randint(..., device=DEVICE)`로 장치에서 뽑는다.
5. Light backbone이 달라졌으니 그 위에서 학습한 분류 결과도 달라졌다.

(추정) MPS와 CPU의 부동소수점 연산 순서 차이도 작은 오차를 만들 수 있다. 다만 Smoke가 소수점까지 같았으므로 이번 차이의 주원인은 장치별 난수로 본다.

해석: Light 분류 정확도 차이는 validation 평가 320개 중 11개(약 3.4%p)다. 이 규모에서는 둘 중 하나가 틀린 결과가 아니라 seed·장치에 따른 변동이다. 실행 환경이 다르면 같은 seed로도 숫자가 재현되지 않으므로, 결과를 비교할 때는 장치를 함께 기록해야 한다.

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| | | | | |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| | | | |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
