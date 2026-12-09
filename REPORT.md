# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

> 수치는 branch `Jun`(커밋 `cbeb9a6`)의 코드로 `gpt-lab.ipynb`를 처음부터 끝까지 실행한 셀 출력에서 가져왔다. 노트북 파일은 커밋하지 않았다. 노트북에 없는 값은 따로 실행해 확인했고 본문에 "따로 실행"이라고 적었다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302 | 4팀 | 류선우, 이서연, 조성준 | 각자 자기 branch에서 Day 2~8의 TODO를 전부 구현했다. 팀원의 REPORT 수치와 내 실행 결과를 비교해 구현이 같은 동작을 하는지 확인했다 |

나는 branch `Jun`에서 Day마다 `Jun-dayN`을 만들고, 함수 하나에 커밋 하나를 남긴 뒤 PR로 `Jun`에 합쳤다(Day 2만 `Jun`에 바로 커밋했다). Day마다 개념 질문에 먼저 답해 보고, 틀린 부분을 고친 다음 코드를 썼다.

---

## 1. 전체 흐름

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

모델이 학습하는 일은 "지금까지의 token을 보고 다음 token 맞히기" 하나다. 단계마다 푸는 문제가 하나씩 있다.

| 단계 | 푸는 문제 |
|---|---|
| BPE | 모델은 숫자만 계산하므로 글자를 정수 ID로 바꾼다. byte에서 시작해서 모르는 단어가 없다 |
| Dataset | 같은 token 열을 한 칸 밀면 입력과 정답이 된다. 사람이 붙인 정답이 필요 없다 |
| token embedding | ID 숫자 하나로는 크기 비교만 된다. 학습되는 벡터로 바꿔 뜻을 담을 칸을 만든다 |
| position embedding | "몇 번째 자리인가"를 더한다. 없으면 순서만 다른 두 문장이 같은 벡터 묶음이 된다 |
| attention | embedding까지는 token이 각자 혼자다. 다른 token의 정보를 q·k 점수만큼 섞어 문맥을 반영한다. GPT 안에서 token끼리 정보를 주고받는 곳은 여기뿐이다 |
| causal mask | 위치 t의 정답은 입력의 t+1번째 token이다. 미래를 가려 정답을 베끼지 못하게 한다 |
| multi-head | softmax 한 행의 합은 1이라 head 하나는 한 번에 한 관점만 본다. 여러 head로 여러 관계를 동시에 본다 |
| FeedForward | attention이 받아 온 정보를 token마다 따로 변환한다. 여기서는 token끼리 섞이지 않는다 |
| LayerNorm·shortcut | 블록을 여러 개 쌓아도 값의 크기와 gradient가 유지되게 한다 |
| out_head | 위치마다 숫자 C개를 vocabulary 후보 V개의 점수(logits)로 바꾼다 |
| loss / 생성 | 학습은 모든 위치의 logits를 target과 비교한다. 생성은 마지막 위치의 logits만 쓴다 |
| 분류 head | 블록은 그대로 두고 out_head만 2개 점수짜리로 바꾼다. 문장 전체를 본 위치는 마지막 non-pad token이다 |

Smoke 설정에서 tensor가 지나는 모양(`selfcheck --day 7 --trace`, 노트북 셀 37):

```text
input ids (2, 8) -> tok_emb (2, 8, 64) + pos_emb (8, 64) -> trf_blocks x 2 (2, 8, 64)
-> final_norm (2, 8, 64) -> out_head (2, 8, 300)      parameter 140,160개
```

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다. "틀린 곳"은 내가 실제로 틀렸다가 고친 것이다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

#### 판단한 것

- `get_pair_counts`는 쌍 목록을 만든 뒤 dict로 센다. dict의 key는 바뀌지 않는 값이어야 해서 쌍을 tuple로 바꿨다.
- `merge_pair`는 `while`로 썼다. 쌍이 맞으면 두 칸, 아니면 한 칸을 가야 하는데 `for`는 다음 바퀴에 `i`를 덮어쓴다.
- `train`은 병합할 때마다 `ids`가 바뀌므로 매 바퀴 쌍을 다시 센다. 가장 자주 나온 쌍을 고르고, 동률이면 ID가 작은 쌍을 고른다(`key=lambda p: (counts[p], -p[0], -p[1])`).
- 새 ID는 지금 사전의 크기(`len(self.id_to_token)`)다. 새 token은 두 token의 bytes를 이어 붙인 값이다.

#### 틀린 곳

- 쌍을 list로 둔 채 dict key로 써서 `TypeError: unhashable type: 'list'`가 났다.
- `ids[i:i + 2] == pair`로 비교했다. `[1, 2] == (1, 2)`는 `False`라 병합이 한 번도 일어나지 않았다. `list(pair)`로 맞췄다.
- 새 token을 `best[0] + best[1]`로 만들었다. ID 숫자끼리 더해져 `101 + 101 = 202`가 됐다. 사전에서 bytes를 꺼낸 뒤 이어야 한다.
- 쌍 세기를 `while` 밖에 둬서 처음 한 번만 셌다.

#### 검증 근거

| 확인한 것 | 결과 |
|---|---|
| 작은 입력 (셀 9) | `get_pair_counts([1, 2, 1, 2, 3])` → `{(1, 2): 2, (2, 1): 1, (2, 3): 1}`, `merge_pair([5, 5, 5], (5, 5), 99)` → `[99, 5]` |
| `"aaabdaaabac"` 학습 (셀 9) | merges `[(101, 101), (101, 102), (260, 261)]`, encode `[262, 104, 262, 101, 103]`. 손계산과 같다 |
| Smoke vocabulary (셀 11) | 어휘 300개, merge 40개, round-trip OK |
| 한글 (셀 12) | `"한글"` → `[296, 238, 188, 132]`. "한"은 token 하나, "글"은 byte token 세 개다 |
| 테스트 | `test_bpe.py` 17 passed |

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

#### 판단한 것

- 시작 위치는 `range(0, len(token_ids) - max_length, stride)`로 돈다. target이 한 칸 뒤라서 token이 하나 더 필요하다. 그래서 끝을 `max_length`만큼 앞에서 끊는다.
- input은 `token_ids[i : i + max_length]`, target은 `token_ids[i + 1 : i + max_length + 1]`이다.

#### 틀린 곳

- 슬라이스 끝에 길이를 넣었다(`i : max_length`). 끝 자리에는 "시작 + 길이"가 들어가야 한다. `i`가 커질수록 조각이 짧아졌다.

#### 검증 근거

| 확인한 것 | 결과 |
|---|---|
| token `[10..17]`, `max_length` 4 (따로 실행) | stride 4면 쌍 1개, stride 1이면 쌍 4개. 손계산과 같다 |
| 한 칸 차이 (셀 16) | `input[1:] == target[:-1]` → True |
| embedding shape (셀 17) | token `(2, 4, 8)` + position `(4, 8)` = `(2, 4, 8)` |
| 위치 정보 (셀 17) | 위치가 다른 같은 token의 벡터가 같은가 → False |
| 테스트 | `test_dataset.py` 6 passed |

### 2.3 Attention (single-head, causal multi-head)

#### Day 4 `scaled_dot_product_attention`에서 판단한 것

- score는 `queries @ keys.transpose(-1, -2)`다. 축을 뒤에서부터 지정해서 Day 5의 4차원 입력에도 그대로 쓸 수 있다.
- mask는 softmax 전에 `-inf`로 채운다. `e^-inf = 0`이라 weight가 0이 되고 행의 합은 그대로 1이다.
- `sqrt(D)`로 나눈다. 내적은 D개 항의 합이라 D가 크면 score가 커지고 softmax가 한 칸에 쏠린다. score의 표준편차를 재 보니 D = 2일 때 1.43, 64일 때 8.01, 512일 때 22.37이었다(따로 실행).
- softmax는 `dim=-1`로 한다. 행 하나가 "token 하나가 다른 token들을 보는 비율"이다.

#### Day 5 `MultiHeadAttention.forward`에서 판단한 것

- head로 나눌 때는 `view(B, T, H, D)` 다음에 `transpose(1, 2)`로 `(B, H, T, D)`를 만든다. Day 4 함수가 마지막 두 축을 (token, 숫자)로 보기 때문에 H를 앞으로 옮겨야 한다.
- score, mask, softmax는 다시 쓰지 않고 Day 4 함수를 한 번 부른다. 앞의 두 축 `(B, H)`는 묶음 번호로 처리돼 head마다 따로 계산한 것과 같다.
- mask는 입력 길이에 맞춰 `self.mask.bool()[:T, :T]`로 자른다. `causal_mask`가 꺼져 있으면 `None`을 넘긴다.
- 합칠 때는 `transpose`, `contiguous()`, `view(B, T, d_out)`, `out_proj` 순서로 한다. `transpose`는 읽는 순서만 바꾸고 메모리는 그대로 둬서 `view` 전에 `contiguous()`가 필요하다.

#### 틀린 곳

- `masked_fill(...)`의 결과를 변수로 받지 않았다. PyTorch 연산은 새 tensor를 돌려주고 원본은 바꾸지 않는다.
- q의 세 줄을 복사해 k, v를 만들다가 `keys = queries.view(...)`로 남겼다. 오류 없이 실행돼서 눈으로는 못 찾았다. `test_gradients_reach_all_projections`가 `W_key`에 gradient가 없다고 잡았다.
- mask를 `[T:, :T]`로 잘랐다. `T:`는 "T번부터 끝까지"다.
- `.contiguous.view(...)`로 괄호를 빼먹어 `AttributeError: 'builtin_function_or_method' object has no attribute 'view'`가 났다.

#### 검증 근거

| 확인한 것 | 결과 |
|---|---|
| 작은 입력 T = 3, D = 2 (셀 20) | weight 각 행의 합 1. 마지막 행 `[0.248, 0.248, 0.503]` |
| `sqrt(D)` (셀 21, D = 64) | 나누면 `[0.129, 0.102, 0.365, 0.117, 0.287]`, 안 나누면 `[0, 0, 0.873, 0, 0.127]` |
| mask 적용 전·후 (셀 26, head 0) | 켜면 위치 3의 행이 `[0.228, 0.232, 0.277, 0.263, 0]`, 끄면 `[0.181, 0.184, 0.220, 0.208, 0.206]` |
| 미래를 바꿔도 과거가 같은가 | Day 4 함수(셀 22) True, `MultiHeadAttention`(셀 27) True |
| `contiguous()` (셀 28) | 없으면 `view size is not compatible...` 오류, 넣으면 `(2, 4, 15)` |
| 테스트 | `test_attention_practice.py` 10 passed, `test_attention.py` 12 passed |

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

#### Day 6에서 판단한 것

- LayerNorm은 token 하나의 숫자 C개(마지막 축)로 평균과 분산을 구한다. `keepdim=True`로 `(B, T, 1)`을 유지해야 `x - mean`에서 token마다 자기 평균이 빠진다.
- FeedForward는 `Linear(C, 4C)` → `GELU` → `Linear(4C, C)`다. GELU가 없으면 Linear 두 개가 Linear 하나와 같아진다(`y = 2x`, `z = 3y`면 `z = 6x`).
- TransformerBlock의 `shortcut`은 `norm1`을 지나기 전의 `x`를 저장한다. 정규화한 값을 저장하면 블록을 지날 때마다 원래 값의 평균과 퍼짐이 지워진다. `shortcut`은 attention 앞과 FeedForward 앞에서 두 번 저장한다.

#### Day 7에서 판단한 것

- `tok_emb`에는 token ID를, `pos_emb`에는 자리 번호 `torch.arange(T, device=in_idx.device)`를 넣는다.
- 부품을 지날 때마다 `x = self.부품(x)`로 결과를 받아 다음 부품에 넘긴다.
- loss는 logits를 `flatten(0, 1)`로 `(B*T, V)`, target을 `flatten()`으로 `(B*T,)`로 펼쳐 `cross_entropy`에 넣는다. 위치 하나가 문제 하나다.
- 생성에서는 모델에 넣을 `idx_cond`(뒤쪽 `context_size`개)와 보관할 `idx`(전체)를 나눴다. 마지막 위치의 logits에서 `argmax(dim=-1, keepdim=True)`로 `(B, 1)`을 얻어 `torch.cat`으로 붙인다.

#### 틀린 곳

- `nn.Linear(emb_dim, emb_dim / 4)`로 썼다. 앞 부품이 4C개를 내보내므로 입력은 4C여야 한다. `/`는 소수를 만들어 `TypeError: empty(): argument 'size' ... must be tuple of ints`가 났다.
- `TransformerBlock.forward`에 `return x`가 없었다. 함수가 `None`을 돌려줘 다음 블록에서 `AttributeError: 'NoneType' object has no attribute 'mean'`이 난다. 이때 `pytest -k forward`로 돌려 통과했다고 착각했다. `-k`는 대소문자를 가리지 않아 Feed**Forward** 테스트만 실행됐다.
- `GPTModel.forward`에서 `self.drop_emb(x)`, `self.trf_blocks(x)`, `self.final_norm(x)`의 결과를 받지 않았다. 오류 없이 돌지만 블록을 하나도 지나지 않은 embedding으로 logits를 낸다. `test_uses_all_blocks_and_final_norm`과 `test_all_parameters_get_gradient`가 잡는다(따로 실행해 확인).
- 생성에서 `idx = idx[context_size:]`로 썼다. 축이 틀렸고(`:,` 없음), 앞쪽을 잘라 냈고(`-` 없음), `idx`에 덮어써서 앞 token을 잃는다.
- 다음 token을 `max(logits)`로 골랐다. `max`는 점수 값을 주는데, 이어 붙일 것은 그 점수의 번호(`argmax`)다. `idx.append(token)`도 썼는데 tensor에는 `append`가 없다.

#### 검증 근거

| 확인한 것 | 결과 |
|---|---|
| LayerNorm (셀 32) | 출력 평균 0, 표준편차 1. `nn.LayerNorm`과 일치 True |
| token끼리 섞이는 곳 (셀 33) | 위치 0만 바꿨을 때 위치 1~3 출력이 같은가: FeedForward True, attention False |
| shortcut (따로 실행) | attention과 FeedForward 출력을 0으로 만들면 블록 출력이 입력과 같다. shortcut을 `norm1` 뒤에서 저장하면 `norm2(norm1(x))`가 나온다 |
| shape (셀 37) | `(2, 8)` → `(2, 8, 64)` → `(2, 8, 300)`, parameter 140,160개 |
| 생성 길이 (셀 41) | 4 → 44 (새 token 40개) |
| 테스트 | `test_model.py`·`test_train.py` 28 passed (Day 6의 13개 포함) |

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

#### 판단한 것

- 먼저 모든 parameter를 동결한다. 그다음 기존 `out_head.in_features`에서 `emb_dim`을 읽고 `out_head`를 `Linear(emb_dim, num_classes)`로 바꾼다. 끝으로 마지막 블록과 `final_norm`의 `requires_grad`를 다시 켠다. `emb_dim`은 교체하기 전에 읽어야 한다.
- 문장 전체를 본 위치는 마지막 token뿐이다(causal mask). 짧은 리뷰는 오른쪽에 pad가 붙어서 교재의 `[:, -1]`은 pad 자리를 읽는다. 그래서 pad가 아닌 마지막 위치를 고른다.
- 위치는 `(not_pad.sum(dim=1) - 1).clamp(min=0)`으로 구한다. 행 번호 `arange(B)`와 짝지어 넣으면 문장마다 다른 위치를 고른다.

#### 틀린 곳

- `out_head = Linear(...)`로 썼다. `model.`을 붙이지 않으면 지역 변수만 생기고 모델의 부품은 그대로다.
- 입력 크기를 `out_head.out_dim`으로 읽었다. Linear의 속성 이름은 `in_features`다.
- `clamp(min=-1)`로 썼다. 전부 pad인 문장은 `0 - 1 = -1`이 그대로 남아 맨 끝 pad 자리를 읽는다. `test_all_pad_sample_uses_first_position`이 잡는다(따로 실행해 확인).

#### 검증 근거

| 확인한 것 | 결과 |
|---|---|
| 동결 범위 (셀 47, 50) | Smoke 121,090개 중 50,050개, Light 532,482개 중 198,402개만 학습 |
| pad 개수와 무관한가 (셀 47) | 같은 문장에 pad 2개·8개: `last_token_logits`는 True, 교재의 `[:, -1, :]`는 False |
| 테스트 | `test_finetune.py` 11 passed |

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): 84 passed (Day 2 17, Day 3 6, Day 4 10, Day 5 12, Day 6·7 28, Day 8 11). 터미널에서 실행했다. 노트북의 `selfcheck()` 셀은 helper가 subprocess 출력(UTF-8)을 Windows 기본 인코딩(cp949)으로 읽어 `UnicodeDecodeError`가 나고 출력이 나오지 않는다. 내 코드와는 무관하다.
- 초기 loss와 `ln(vocab_size)` 비교: 6.012 vs 5.704 (`ln(300)`, 무작위 token `(4, 16)`, 셀 38). 학습 전 모델은 300개 후보에 거의 같은 확률을 주므로 `-ln(1/300)` 근처가 나온다.
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험): mask를 켜면 대각선 위쪽이 모두 0이고 행의 합은 1이다(셀 26, 2.3의 표). 미래 token을 바꿔도 과거 위치의 출력이 같다(셀 22, 27 모두 True).
- tiny-batch overfit: 초기 loss 5.674 -> 최종 loss 0.0030 (200 step). step 0, 50, 100, 150에서 5.6743, 0.0138, 0.0064, 0.0042였다(셀 39). batch 하나를 외우게 해서 token shift부터 loss까지 계산과 gradient가 이어졌는지 보는 절차다. 일반화 성능은 알 수 없다.

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 1 epoch 끝까지 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 (160 × 5) | 5 epoch 끝까지 | 7.094 → 5.456 | 7.063 → 5.630 |
| Basic | 3000 | 128 | 2,954,112 | 0 | vocabulary 학습 중 중단 | 없음 | 없음 |

마지막 loss는 마지막 평가 step 기준이다(Smoke 60, Light 700).

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 GPU. Windows 11, RTX 3050 Laptop 4GB, Python 3.12.5, torch 2.14.1+cu126.
  - Smoke: 5천 자, train 270개·validation 55개 sample, batch 4, lr 1e-3. vocabulary는 직접 학습했다.
  - Light: 10만 자, train 1,282개·validation 128개 sample, batch 8, lr 3e-4. 제공된 Light vocabulary를 썼다. encode 20.2초, 학습 13초.
  - Basic은 vocabulary 학습 단계에서 중단했다. 내 BPE 구현이 느렸기 때문이다. 150만 자(333만 byte)에서 병합 한 바퀴가 3.86초 걸렸다(쌍 세기 2.36초, 병합 1.49초). 2,740바퀴면 최대 3시간쯤이고, encode도 같은 `merge_pair`를 2,740번 부른다. 원인은 `get_pair_counts`와 `merge_pair`가 위치마다 `ids[i:i + 2]`로 작은 리스트를 새로 만드는 것이다. `zip(ids, ids[1:])`로 세고 원소 두 개를 직접 비교하게 바꾸면 한 바퀴가 0.94초로 줄어드는 것을 따로 재서 확인했다. 제출 코드에는 반영하지 않았다.
- 실행 장치에 따른 차이: Light 사전 학습을 같은 코드, 같은 seed(42)로 장치와 `drop_rate`만 바꿔 다시 실행했다. checkpoint는 저장하지 않았다.

| 장치 | `drop_rate` | train loss 변화 | validation loss 변화 |
|---|---:|---|---|
| CPU | 0.1 | 7.058 → 5.440 | 7.064 → 5.633 |
| GPU | 0.1 | 7.094 → 5.456 | 7.063 → 5.630 |
| CPU | 0.0 | 7.094 → 5.222 | 7.063 → 5.455 |
| GPU | 0.0 | 7.094 → 5.222 | 7.063 → 5.455 |

  - CPU, `drop_rate` 0.1의 결과는 CPU로 실행한 팀원 류선우의 REPORT 수치와 같다.
  - dropout을 끄면 CPU와 GPU의 loss 차이는 모든 평가 지점에서 최대 2.86e-07이다.
  - 위 규모별 표의 Light 수치가 팀원과 조금 다른 것은 dropout 난수가 장치마다 다르게 나오기 때문이다. `drop_rate`가 0.0인 Smoke는 팀원의 수치와 소수점까지 같다.
- loss curve:

| Smoke | Light |
|---|---|
| ![Smoke loss](images/loss_smoke.png) | ![Light loss](images/loss_light.png) |

  - Light는 train과 validation이 함께 내려갔고 마지막 평가까지 계속 줄었다. 과대적합은 보이지 않고, 5 epoch으로는 학습이 덜 끝났다.
  - vocabulary 크기가 다르면 loss 값끼리 비교할 수 없다. 기준값 `ln(V)`에서 내려온 폭으로 보면 Smoke는 5.704 → 4.434로 1.27, Light는 6.908 → 5.630으로 1.28이다.
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과): Light, prompt `이 영화는`, `generate_text_simple`의 greedy, 새 token 50개(셀 49).

| epoch | 생성 결과 |
|---:|---|
| 1 | `이 영화는이는이는이이는이는이는이이는이는이이는이는이는이는이이는이이이는…` |
| 3 | `이 영화는이는는 계이는는 OO 개이는는는 계이는는�이는는 계. ㅋㅋ 우 다가이는는 OO�이는에에 OO �이` |
| 5 | `이 영화는건가 있는 이영화가 있는 이야기 영화도 아이는건는건는거지 정말이 있는건지않는 ㅋㅋ 정말이는건는건가 있는건는 OOO�이` |

  - 1 epoch에서는 token 하나만 되풀이한다. 5 epoch에서는 "이야기", "영화도", "정말" 같은 단어 조각이 나온다. 문장의 뜻은 이어지지 않는다.
  - Smoke의 생성 결과는 대부분 깨진 글자(`�`)다. 한글 한 글자가 3 byte인데 67 step만 학습한 모델은 byte token을 글자 경계에 맞게 잇지 못한다.
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):

| backbone | 데이터 | `max_length` | epoch | 그 밖의 조건 | 학습 parameter |
|---|---|---:|---:|---|---|
| Smoke checkpoint (`data/smoke_ckpt.pth`) | train 2,000개, validation 500개 | 32 | 2 | batch 16, lr 5e-4, weight decay 0.1 | 50,050 / 121,090 |
| Light checkpoint (`data/light_ckpt.pth`) | train 4,000개, validation 800개 | 64 | 3 | batch 16, lr 5e-4, weight decay 0.1 | 198,402 / 532,482 |

- 감성 분류 loss, 관찰 정확도, 예측 예시:

| backbone | train loss | validation loss | 관찰 정확도 (train / validation) |
|---|---|---|---|
| Smoke | 0.700 → 0.691 | 0.732 → 0.699 | 1 epoch 뒤 48.75% / 49.69%, 2 epoch 뒤 55.00% / 49.69% |
| Light | 0.884 → 0.571 | 0.823 → 0.690 | 1 epoch 뒤 52.50% / 53.75%, 2 epoch 뒤 63.75% / 53.44%, 3 epoch 뒤 72.50% / 59.38% |

  - 정확도는 평가 batch 5개(train 80개, validation 320개)로 잰 값이다.
  - Smoke backbone의 49.69%는 둘 중 하나를 찍는 수준이다. loss도 `ln(2)` = 0.693 근처에 있다. 분류를 배웠다고 볼 수 없고 train·eval loop가 끝까지 도는 것만 확인했다.
  - Light backbone은 과대적합으로 가고 있다. train loss는 0.884 → 0.571로 내려가는데 validation loss는 0.68~0.73에 머문다. 정확도도 train만 크게 오른다(52.50% → 72.50%). backbone을 13초만 학습해서 문맥 정보가 약한 것이 원인이라고 본다.

| 정답 | Smoke backbone 예측 | Light backbone 예측 | 리뷰 |
|---|---|---|---|
| 부정 | 부정 | 긍정 | 개재미없다. 감독의 연출력의 한계 |
| 긍정 | 부정 | 긍정 | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! |
| 부정 | 긍정 | 부정 | 소주미라클을 만들어라 |
| 긍정 | 긍정 | 긍정 | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. |
| 부정 | 긍정 | 부정 | 블랙 코미디가 싫어요. |

  - Smoke backbone은 5개 중 2개, Light backbone은 5개 중 4개를 맞혔다.

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| 오류 없음. `W_key`에 gradient가 없음 | `MultiHeadAttention`의 출력으로 `backward` | keys와 values가 queries와 같은 tensor였다. 불변조건: q, k, v는 서로 다른 Linear에서 나온다 | q의 세 줄을 복사하고 `keys = queries.view(...)`로 이름을 덜 바꿨다 | `keys = keys.view(...)`로 고침. `test_gradients_reach_all_projections` 통과, 12 passed |
| 오류 없음. 블록의 parameter에 gradient가 없음 | `GPTModel`의 logits로 `backward` | logits가 블록을 지나지 않은 embedding에서 나왔다. 불변조건: logits는 모든 블록과 `final_norm`을 지난다 | `self.trf_blocks(x)`처럼 결과를 받지 않았다. PyTorch 연산은 새 tensor를 돌려준다 | `x = self.trf_blocks(x)`로 고침. `test_uses_all_blocks_and_final_norm` 통과, 28 passed |
| 오류 없음. 전부 pad인 문장이 pad 자리를 읽음 | `input_batch = [[0, 0, 0]]`, `pad_token_id = 0` | `last = -1`. 불변조건: 유효 위치는 0 이상 | `clamp(min=-1)`로 써서 -1이 그대로 남았다. 인덱스 -1은 맨 끝이다 | `clamp(min=0)`. `test_all_pad_sample_uses_first_position` 통과, 11 passed |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| | | | |

---

## 7. 회고

- 이해한 개념: 단계마다 맡은 일이 하나씩이라는 것. 처음에는 position embedding과 문맥을 같은 것으로 봤고, BPE와 embedding의 역할도 섞었다. 지금은 "position은 몇 번째인지, 문맥은 attention이 만든다"로 구분한다. attention이 말하는 "관련 있다"가 "다음 token을 맞히는 데 쓸모 있다"는 뜻이라는 것도 알게 됐다. 모델이 문장의 뜻을 이해해서 고르는 줄 알았다.
- 남은 질문: Light 분류에서 validation loss가 0.69에서 움직이지 않았다. backbone 학습을 늘려야 하는지, 동결을 풀어야 하는지 모르겠다. Day 7·8은 교재를 읽지 못해서 selfcheck 질문(초기 loss가 `ln(V)` 근처인 이유, tiny-batch overfit이 확인하지 못하는 것)에 아직 내 말로 답하지 못한다.
- 다시 구현할 때 확인할 것: 같은 실수를 여러 번 했다. 연산 결과를 변수로 받지 않는 것(Day 4, 5, 7), 뒤쪽을 자를 때 `-`를 빼먹는 것(Day 5, 7), 설명을 코드로 그대로 옮기는 것이다. 오류 없이 도는 실수는 테스트만 잡아 줬다. `pytest -k`가 어떤 테스트를 골랐는지도 확인해야 한다. 작은 입력으로만 확인한 코드는 큰 데이터에서 속도를 따로 재야 한다.
