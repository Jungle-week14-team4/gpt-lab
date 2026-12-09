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

**결론 (실험으로 확인, 아래 4.1.1): 장치 차이(MPS vs CPU) → 난수 차이 → dropout 차이 → 학습 결과 차이.** 코드와 seed가 같아도, dropout을 쓰는 규모(Light·Basic)는 장치가 다르면 결과가 재현되지 않는다.

**비교 조건**: 같은 seed(42), 같은 config. 내 결과는 macOS **MPS**, 팀원 결과(`RyuSunwoo/mini_GPT_LLM` 브랜치 REPORT)는 Windows **CPU**.

| 항목 | `drop_rate` | 내 결과 (MPS) | 팀원 (CPU) | 같은가 |
|---|---:|---|---|:---:|
| Smoke 사전 학습 train / val loss | 0.0 | 5.750 → 4.556 / 5.802 → 4.434 | 5.750 → 4.556 / 5.802 → 4.434 | ✅ |
| Smoke backbone 분류 val 정확도 | 0.0 | 49.69% | 49.69% (예측 5개도 같음) | ✅ |
| Light 사전 학습 train / val loss (step 0 → 700) | 0.1 | 7.094 → 5.458 / 7.063 → 5.633 | 7.058 → 5.440 / 7.064 → 5.633 | ❌ |
| Basic 사전 학습 train / val loss | 0.1 | 8.161 → 6.741 / 8.162 → 6.806 | 8.156 → 6.759 / 8.162 → 6.805 | ❌ |
| Light backbone 분류 val 정확도 (1 / 2 / 3 epoch) | 0.1 | 56.56 / 56.88 / **59.69%** | 53.75 / 56.56 / **56.25%** | ❌ |
| 학습 전 loss (입력을 장치에서 무작위 생성) | - | 5.939 | 5.861 | ❌ |
| tiny-batch overfit (입력을 장치에서 무작위 생성) | - | 5.850 → 0.0030 | 5.718 → 0.0030 | ❌ |

**원인 사슬**

```text
장치 차이 (MPS vs CPU)
-> 난수 생성기가 장치마다 따로 있음: set_seed(42)는 시작점만 같게 할 뿐, 나오는 난수열은 다름
-> dropout mask가 다름: 매 step마다 꺼지는 뉴런이 다름
-> gradient와 가중치 업데이트가 다름
-> 다른 Light backbone -> 다른 분류 결과
   (평가 loss 7.094 vs 7.058은 원인이 아니라 이 차이가 드러난 결과)
```

- Smoke는 `drop_rate` 0.0이라 장치 난수를 쓰지 않는다. 가중치 초기화와 shuffle은 CPU 난수를 쓰므로 결과가 소수점까지 같다.
- 학습 전 loss와 tiny-batch가 다른 것도 같은 원리다. 노트북이 입력을 `torch.randint(..., device=DEVICE)`로 장치에서 뽑아서, 처음부터 다른 데이터가 들어갔다.

**원인이 아닌 것 (확인 방법)**

| 후보 | 확인 결과 |
|---|---|
| 구현 코드 | `src/` 7개 파일은 변수 이름·줄바꿈만 다르다. `bpe.py`는 3만 자로 vocab 300·600을 학습해 merges와 encode가 같음을 확인했다. Smoke 결과가 같은 것도 근거다 |
| config·parameter 수 | `configs.py`가 같다. Light 660,224개, 분류 198,402 / 532,482개로 같다 |
| 실행 횟수 | 학습 셀마다 `set_seed(42)`를 다시 호출하고 checkpoint를 덮어쓴다 |
| 학습 속도 | Light 학습이 MPS 10초, CPU 23초로 다르지만 둘 다 800 step(160 × 5 epoch)을 밟았다. 속도는 계산 결과를 바꾸지 않는다 |

MPS와 CPU의 부동소수점 계산 순서 차이도 있지만, 4.1.1 실험에서 결과를 바꿀 크기가 아님을 확인했다(최대 차이 3.81e-07).

**해석**: Light 분류 정확도 차이는 validation 평가 320개 중 11개(약 3.4%p)다. 둘 중 하나가 틀린 것이 아니라 장치에 따른 변동이다. 결과를 비교할 때는 seed와 함께 **실행 장치**도 기록해야 한다.

#### 4.1.1 실험일지: 장치와 dropout이 Light 사전 학습 결과에 미치는 영향

- 날짜·환경: 2026-12-10, 내 Mac 한 대(python 3.12.16, torch 2.15.0)에서 장치만 바꿔 실행
- 목적: 위의 원인 사슬이 추론에 그치지 않는지 확인한다. 차이가 (1) 장치 때문인지, (2) 장치 중에서도 dropout 난수 때문인지, 부동소수점 계산 차이 때문인지 가린다.

**가설**

| 가설 | 내용 | 맞다면 예상 결과 |
|---|---|---|
| H1 | 팀원과의 차이는 코드·OS·CPU 종류가 아니라 **계산 장치(CPU vs MPS)** 때문이다 | 내 코드를 내 Mac의 **CPU**로 돌리면 팀원(Windows CPU) 결과와 같다 |
| H2 | 장치 차이는 **dropout 난수**를 통해 결과를 바꾼다 | dropout을 끄면(`drop_rate` 0.0) CPU와 MPS 결과가 같다 |
| H2 대립 | 부동소수점 계산 순서 차이도 결과를 바꾼다 | dropout을 꺼도 CPU와 MPS 결과가 눈에 띄게 다르다 |

**방법**

- 노트북 맨 아래에 실험 셀을 추가했다. 원래 Light 사전 학습 셀과 같은 순서로 실행했다: dataloader 생성 → `set_seed(42)` → 모델 생성 → AdamW → `train_model_simple`
- `drop_rate`만 `dict(LIGHT_CONFIG, drop_rate=...)` 복사본으로 바꿨다. 원본 config, 구현 코드, checkpoint는 건드리지 않았다(`ckpt_path` 없이 실행).
- 나머지 조건은 원래 Light 실행과 같다: 10만 자, batch 8, lr 3e-4, weight decay 0.1, grad clip 1.0, 5 epoch(800 step), 제공된 Light vocabulary

| 실행 | 장치 | `drop_rate` | 비교 대상 |
|---|---|---:|---|
| A | CPU | 0.1 | 팀원 결과 (Windows CPU, 0.1) |
| B | CPU | 0.0 | C |
| C | MPS | 0.0 | B |
| (참고) 원래 실행 | MPS | 0.1 | 4.1 표의 내 결과 |

**결과**

| 실행 | train loss (step 0 → 700) | val loss (step 0 → 700) | 걸린 시간 |
|---|---|---|---|
| A: CPU, 0.1 | 7.058 → 5.440 | 7.064 → 5.633 | 11초 |
| 팀원: Windows CPU, 0.1 | 7.058 → 5.440 | 7.064 → 5.633 | 23초 |
| (참고) 원래: MPS, 0.1 | 7.094 → 5.458 | 7.063 → 5.633 | 10초 |
| B: CPU, 0.0 | 7.093962 → 5.222476 | 7.063145 → 5.454612 | - |
| C: MPS, 0.0 | 7.093962 → 5.222476 | 7.063145 → 5.454612 | - |

- B와 C의 모든 평가 loss 중 최대 차이: **3.81e-07**

**판정**

- **H1 채택**: A가 팀원 결과와 소수점 셋째 자리까지 같다. 같은 코드도 CPU에서 돌리면 팀원 결과가 나오므로, 코드·OS(Windows vs macOS)·CPU 종류는 원인이 아니고 계산 장치가 원인이다.
- **H2 채택, 대립 가설 기각**: dropout을 끄면 CPU와 MPS의 차이가 3.81e-07로, float32가 구분할 수 있는 최소 단위(약 1.2e-07)의 3배 정도다. 부동소수점 차이는 존재하지만 결과를 바꾸는 크기는 아니다. 결과를 가른 것은 dropout 난수다.

**남은 질문 (미확인)**

- 원래 MPS·0.1 실행의 첫 평가값(7.094 / 7.063)이 dropout을 끈 B·C와 같다. CPU에서는 첫 step의 dropout만으로 7.094 → 7.058로 바뀌었는데, MPS에서는 첫 step에 dropout 효과가 보이지 않는다. 원인은 확인하지 못했다. 마지막 값은 B·C와 다르므로(5.458 vs 5.222) 이후 step에서는 dropout이 적용되었다.

**배운 점**

- `set_seed`로 맞출 수 있는 것은 한 장치 안의 재현성이다. 장치가 다르면 같은 seed도 다른 난수열을 낸다.
- 결과를 비교할 때는 seed와 함께 **실행 장치**를 기록해야 하고, 재현이 꼭 필요한 실험은 장치를 통일해야 한다.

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
