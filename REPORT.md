# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

> [!NOTE]
> 수치는 branch `RyuSunwoo/mini_GPT_LLM` 커밋 `fdde738`의 [`gpt-lab.ipynb`][nb] 셀 출력에서 가져왔다. 노트북에 없는 수치는 [`images/experiments.py`](images/experiments.py)로 다시 계산했고, 본문에 "보조 실험 E번호"로 표시했다. 코드 링크는 커밋 [`750fe93`][repo-sha] 기준이며 두 커밋의 `src/`는 같다. [4.1](#r41)·[4.2](#r42)의 추가 실험은 팀원 결과와 GPU 실행 로그([`images/basic_gpu_run_output.txt`](images/basic_gpu_run_output.txt))도 썼다. 발표용 정리는 [`PRESENTATION_dark.md`](PRESENTATION_dark.md)에 있다.

<details>
<summary><b>한눈에 보기</b></summary>

| 항목 | 결과 |
| --- | --- |
| 구현 | Day 2\~8의 TODO 전부 (BPE → Dataset → Attention → Block → GPT → 분류 head) |
| 테스트 | 84 passed (Day 2\~8 전체) |
| 학습 전 loss | 5.861 (기준값 `ln(300)` = 5.704) |
| tiny-batch overfit | 5.718 → 0.0030 (200 step) |
| 사전 학습 validation loss | Smoke 5.802 → 4.434 · Light 7.064 → 5.633 · Basic 8.162 → 6.805 |
| 감성 분류 validation 정확도 | Smoke backbone 49.69% · Light backbone 56.25% |

</details>

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302 | 4팀 | 류선우 | 각자 자기 branch에서 Day 2\~8의 TODO를 직접 구현하고, 코어타임(21시\~22시)에 공부한 개념을 공유하며 서로의 코드를 리뷰 |
| 302 | 4팀 | 이서연 | 같은 방식 |
| 302 | 4팀 | 조성준 | 같은 방식 |

**개인 학습 방식**: Day마다 교재 읽기 → 개념 질문 → 직접 구현 → 테스트 → 탑-다운 복습 → 보고서 반영 순서로 진행했다. 탑-다운 복습은 핵심 질문에 내 말로 먼저 답하고, 꼬리 질문과 작은 실험으로 틀린 부분을 고친 뒤 한 문단으로 정리하는 방식이다.

---

<a id="s1"></a>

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/overview-flow-dark.png">
  <img src="images/overview-flow-light.png" alt="전체 흐름. 텍스트가 BPE tokenizer(Day 2)와 GPTDatasetV1(Day 3)을 거쳐 input과 target이 되고, Embedding(Day 3)과 TransformerBlock(Day 4~6)을 지나 out_head에서 logits (B, T, V)가 된다(Day 7). logits는 cross entropy loss, greedy 생성(Day 7), 분류 head(Day 8) 세 곳에 쓰인다" width="100%">
</picture>

모델이 배우는 일은 **"지금까지의 token을 보고 다음 token 맞히기"** 하나다. 각 단계는 앞 단계가 남긴 문제를 푼다.

| 단계 | 연결 원리 (왜 필요한가) | 자세히 |
| --- | --- | --- |
| text → BPE token IDs | 모델은 숫자만 받고, 임베딩 표와 출력 층의 크기는 vocabulary 크기로 고정된다. 그래서 텍스트를 유한한 token ID로 바꾼다 | [2.1](#r21) <kbd>Day 2</kbd> |
| Dataset (input, target) | 같은 수열을 한 칸 밀면 (입력, 정답) 쌍이 된다. 길이 T짜리 한 쌍이 문제 T개다 | [2.2](#r22) <kbd>Day 3</kbd> |
| `tok_emb` + `pos_emb` | attention은 순서를 모르므로 "몇 번째인가"를 위치 임베딩으로 더한다 | [2.2](#r22) <kbd>Day 3</kbd> |
| causal multi-head attention | 임베딩에는 자기 정보만 있다. 다른 token의 정보를 관련도만큼 섞고, head로 관계를 여러 개 보고, mask로 미래(정답)를 가린다 | [2.3](#r23) <kbd>Day 4·5</kbd> |
| TransformerBlock × N | LayerNorm, FeedForward, 숏컷이 있어야 블록을 여러 번 쌓아도 학습된다. 입력과 출력의 shape가 같아 N번 쌓을 수 있다 | [2.4](#r24) <kbd>Day 6</kbd> |
| `final_norm` → `out_head` | 위치마다 C개 숫자(Smoke는 64개)를 후보 V개의 점수(logits)로 바꾼다 | [2.4](#r24) <kbd>Day 7</kbd> |
| loss / 생성 | 같은 logits를 학습은 모든 위치에, 생성은 마지막 위치에만 쓴다 | [2.4](#r24) <kbd>Day 7</kbd> |
| `out_head` 교체 → 마지막 non-pad | backbone은 그대로 두고 맨 끝만 바꿔 문장 분류에 쓴다. causal mask 때문에 문장 전체를 본 위치는 마지막 token뿐이다 | [2.5](#r25) <kbd>Day 8</kbd> |

<details>
<summary>Day별 진행 (교재 범위·커밋·테스트)</summary>

| Day | 주제 | 교재 | 직접 구현한 것 | 테스트 (노트북 셀) | 커밋 |
| ---: | --- | --- | --- | --- | --- |
| 1 | LLM과 GPT 기본 개념 | 1장 | (코드 없음) | | |
| 2 | byte-level BPE | 2.1\~2.5 | `get_pair_counts`, `merge_pair`, `train` | 17 passed (셀 10) | `c79c5de` · 12-02 |
| 3 | Dataset·Embedding | 2.6\~2.8 | `GPTDatasetV1` | 6 passed (셀 15) | `2372328` · 12-04 |
| 4 | single-head attention | 3.1\~3.4, 3.5.1 | `scaled_dot_product_attention` | 10 passed (셀 23) | `355822c` · 12-05 |
| 5 | causal multi-head attention | 3.5.2\~3.5.3, 3.6 | `MultiHeadAttention.forward` | 12 passed (셀 25) | `355822c` · 12-05 |
| 6 | LayerNorm, FeedForward, Block | 4.1\~4.5 | `LayerNorm.forward`, `FeedForward`, `TransformerBlock.forward` | 13 passed (셀 31) | `d50e134` · 12-06 |
| 7 | GPTModel, loss, 생성 | 4.6\~4.7, 5.1, 5.2, 5.4 | `GPTModel.forward`, `generate_text_simple`, `calc_loss_batch` | 28 passed (셀 36, Day 6 포함) | `2c4de41` · 12-07 |
| 8 | 감성 분류 head | 6.1\~6.3, 6.5\~6.7 | `prepare_for_classification`, `last_token_logits` | 11 passed (셀 45) | `750fe93` · 12-08 |

</details>

---

## 2. 핵심 구현

<a id="r21"></a>

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

> **핵심 질문**: 문자열을 왜 그대로 모델에 넣을 수 없으며, BPE는 무엇을 학습하는가?<br/>
> 📖 교재 2.1\~2.5 · <kbd>Day 2</kbd> · 💻 [`get_pair_counts`][c-pair] [`merge_pair`][c-merge] [`train`][c-train] · 🧪 `test_bpe.py` 17 passed

**판단한 것**

- **byte에서 시작**해서 모르는 단어가 없다. BPE가 학습하는 것은 **병합 순서(`merges`)와 사전**이다. 빈도를 세어 고르는 탐욕 알고리즘이라 loss와 역전파가 없다.
- 병합할 쌍은 최대 빈도와 그 쌍을 함께 기억하며 고르고, **동률이면 ID가 작은 쌍**을 고른다.

```python
if token_pair[pair] > biggest_pair_count or (token_pair[pair] == biggest_pair_count and pair < biggest_pair):
    biggest_pair_count = token_pair[pair]
    biggest_pair = pair
```

- **새 ID는 현재 사전 크기**(`len(self.id_to_token)`), **새 token은 두 token의 bytes를 이은 값**이다(ID의 합이 아니다).

**틀리기 쉬운 부분**

- `>`만 쓰면 동률일 때 먼저 나온 쌍을 골라, 아래 손계산의 병합 2가 달라진다.
- 셀 때는 겹쳐도 세고(`[5, 5, 5]` → 2회), 합칠 때는 겹치지 않게 바꾼다(`[99, 5]`).
- `merge_pair`는 원본을 바꾸지 않고 새 리스트를 돌려준다. 끝 확인을 쌍 비교보다 앞에 둬야 `[7]` 입력에서 `IndexError`가 나지 않는다.
- 한글 한 글자는 3 byte(UTF-8)라 token 하나가 글자의 일부일 수 있다. decode는 bytes를 모두 이어 붙인 뒤 한 번만 한다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/bpe-merge-dark.png">
  <img src="images/bpe-merge-light.png" alt="aaabdaaabac를 병합하는 과정. 병합 1에서 (a, a) 4회로 260 = aa, 병합 2에서 2회 동률이라 ID가 작은 (a, b)로 261 = ab, 병합 3에서 262 = aaab. encode 결과는 262, 104, 262, 101, 103" width="100%">
</picture>

**검증 근거**

| 확인한 것 | 방법 | 결과 |
| --- | --- | --- |
| 손계산과 같은가 | `"aaabdaaabac"` 학습 (셀 9) | merges `[(101, 101), (101, 102), (260, 261)]`, encode `[262, 104, 262, 101, 103]`. 손계산과 같음 |
| 동률 처리 | 병합 2의 후보 | `(260, a)`와 `(a, b)`가 2회씩, ID가 작은 `(a, b)`를 고름 |
| Smoke vocabulary | 셀 11 | vocabulary 300개, merge 40개, round-trip OK |
| 한글 | `"한글"` encode (셀 12) | `[296, 238, 188, 132]`. "한"은 token 하나, "글"은 byte token 세 개 |
| 테스트 | `pytest tests/test_bpe.py` (셀 10) | **17 passed** |

<sub>[↑ 1. 전체 흐름으로](#s1)</sub>

<a id="r22"></a>

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

> **핵심 질문**: input과 target은 왜 한 칸 차이며, 같은 token의 위치는 어떻게 표현하는가?<br/>
> 📖 교재 2.6\~2.8 · <kbd>Day 3</kbd> · 💻 [`GPTDatasetV1`][c-dataset] · 🧪 `test_dataset.py` 6 passed

**판단한 것**

- 같은 수열을 **한 칸 밀면** (입력, 정답) 쌍이 된다. 사람이 붙인 정답이 필요 없다(자기 지도 학습). 길이 T짜리 한 쌍이 **문제 T개**다.

```python
for i in range(0, len(token_ids) - max_length, stride):
    input_slice = token_ids[i : i + max_length]
    target_slice = token_ids[i + 1 : (i + max_length) + 1]
```

- **token 임베딩(무엇인가) + 위치 임베딩(몇 번째인가) = 입력 임베딩**이다. 임베딩은 계산이 아니라 가중치 표에서 행을 꺼내는 일이다.

**틀리기 쉬운 부분**

- 시작 위치는 `len(token_ids) - max_length` **앞에서 끊는다**. target이 한 칸 뒤라서 token이 하나 더 필요하다.
- 절대 위치 임베딩이라 표의 행 수(`context_length`)보다 긴 입력은 넣을 수 없다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/next-token-window-dark.png">
  <img src="images/next-token-window-light.png" alt="token IDs 10, 11, 12, 13, 14에서 max_length 3, stride 1로 만든 두 쌍. 시작 0은 input 10, 11, 12와 target 11, 12, 13. 시작 1은 input 11, 12, 13과 target 12, 13, 14" width="100%">
</picture>

**검증 근거**

| 확인한 것 | 방법 | 결과 |
| --- | --- | --- |
| 샘플 수 | token 33개를 `max_length` 8, `stride` 8로 자름 (보조 실험 E12) | 정확히 4개. target이 token 32까지 쓰고, 시작 위치 32에서는 샘플을 만들지 못함 |
| 한 칸 차이 | `input[1:] == target[:-1]` (셀 16) | True |
| embedding shape | 셀 17 | token `(2, 4, 8)` + position `(4, 8)` = `(2, 4, 8)` |
| 위치 정보 | 같은 token을 다른 위치에 넣으면 벡터가 같은가 (셀 17) | False |
| 테스트 | `pytest tests/test_dataset.py` (셀 15) | **6 passed** |

<sub>[↑ 1. 전체 흐름으로](#s1)</sub>

<a id="r23"></a>

### 2.3 Attention (single-head, causal multi-head)

#### Day 4 · single-head scaled dot-product attention

> **핵심 질문**: 한 token이 다른 token을 얼마나 참고할지를 어떤 계산으로 정하는가?<br/>
> 📖 교재 3.1\~3.4, 3.5.1 · <kbd>Day 4</kbd> · 💻 [`scaled_dot_product_attention`][c-sdpa] · 🧪 `test_attention_practice.py` 10 passed

**판단한 것**

- 관련도는 query와 key의 **점곱**이다. softmax로 합이 1인 weight로 바꿔 value를 가중 평균한다. score 행렬의 **행은 query, 열은 key**라서 softmax는 행 방향(`dim=-1`)으로 한다.

```python
attn_scores = queries @ keys.transpose(-2, -1)
masked = attn_scores.masked_fill(mask.bool(), -torch.inf)
attn_weights = torch.softmax(masked / keys.shape[-1]**0.5, dim=-1)
```

<sub>`masked_fill` 줄은 mask가 주어졌을 때만 실행된다.</sub>

- **`sqrt(D)`로 나누는 이유**: 점곱은 D개 항의 합이라 D가 클수록 커진다. 그대로 softmax하면 weight가 한 칸에 쏠리고, 나머지 칸의 gradient가 거의 0이 된다.
- **mask를 `-inf`로 채우는 이유**: 0은 "보지 마라"가 아니라 "보통 정도의 관련"이다. `exp(0) = 1`이라 weight를 받는다.
- 축은 **뒤에서부터** 지정한다(`-2, -1`, `dim=-1`). Day 5에서 4차원 입력에도 그대로 쓰기 위해서다.

**틀리기 쉬운 부분**

- mask는 **softmax 전에** 채운다. 뒤에 지우면 행의 합이 1이 아니게 된다.
- 대각선은 가리지 않는다. 가리면 첫 행이 `nan`이 된다.
- dropout은 value와 곱할 weight에만 적용하고, 반환하는 weight는 dropout 전 값이다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/sqrt-d-scaling-dark.png">
  <img src="images/sqrt-d-scaling-light.png" alt="D = 64에서 query 하나가 key 5개에 준 weight. 나누지 않으면 0, 0, 0.873, 0, 0.127로 한 칸에 쏠리고, sqrt(D)로 나누면 0.129, 0.102, 0.365, 0.117, 0.287로 퍼진다" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/mask-fill-dark.png">
  <img src="images/mask-fill-light.png" alt="score 2, 1, 미래 칸의 softmax. 미래 칸을 0으로 채우면 weight가 0.665, 0.245, 0.090으로 미래 token이 9%를 받고, -inf로 채우면 0.731, 0.269, 0이 된다" width="100%">
</picture>

**검증 근거**

| 확인한 것 | 방법 | 결과 |
| --- | --- | --- |
| 손계산과 같은가 | 작은 입력(T = 3, D = 2) (셀 20, 보조 실험 E11) | 기대값과 최대 차이 0, 모든 행의 합 1 |
| `sqrt(D)` scaling | D = 64 (셀 21) | 나누면 `[0.129, 0.102, 0.365, 0.117, 0.287]`, 안 나누면 `[0, 0, 0.873, 0, 0.127]` |
| mask를 0으로 채우면 | score가 2, 1인 칸과 미래 칸 (보조 실험 E2) | 0으로 채우면 미래 칸이 0.090을 받고, `-inf`면 0 |
| 미래를 바꿔도 과거가 같은가 | 위치 3\~4만 바꿈 (셀 22) | True |
| 테스트 | `pytest tests/test_attention_practice.py` (셀 23) | **10 passed** |

#### Day 5 · causal multi-head attention

> **핵심 질문**: 여러 attention head가 서로 다른 관계를 학습하도록 계산을 어떻게 나누며, causal mask는 미래 정보 사용을 어떻게 막는가?<br/>
> 📖 교재 3.5.2\~3.5.3, 3.6 · <kbd>Day 5</kbd> · 💻 [`MultiHeadAttention.forward`][c-mha] · 🧪 `test_attention.py` 12 passed

**판단한 것**

- **차원을 H개로 나누면** 전체 크기는 그대로인데 weight 분포가 H개 생겨, head마다 다른 관계를 볼 수 있다.
- 입력 `x`가 아니라 **Q·K·V를 만든 뒤에** 나눈다. Linear 층이 token 벡터 전체를 보고 query를 만들 수 있다.
- 나누는 순서: `view (B, T, H, D)` → `transpose (B, H, T, D)`. 합치는 순서: `transpose` → `contiguous` → `view` → `out_proj`.

```python
queries = queries.view(batch_size, token_count, self.num_heads, self.head_dim)
queries = queries.transpose(1, 2)
```

```python
context_vec = context_vec.transpose(1, 2)
context_vec = context_vec.contiguous().view(batch_size, token_count, self.d_out)
context_vec = self.out_proj(context_vec)
```

- score·mask·softmax는 다시 쓰지 않고 **Day 4 함수를 그대로 부른다**. 마지막 두 축에서만 계산되므로 head마다 for문을 돈 것과 같다.
- mask는 `register_buffer`로 한 번 만들어 두고 `[:T, :T]`로 잘라 쓴다. `causal_mask`가 꺼져 있으면 `None`을 넘긴다.

**틀리기 쉬운 부분**

- `view(B, H, T, D)`로 곧바로 나누면 token 0의 뒤 절반이 위치 1에 놓이는데도 **오류가 나지 않는다**. shape가 맞아서 테스트 없이는 알아차리기 어렵다.
- `transpose`는 메모리를 옮기지 않고 읽는 순서만 바꾼다. 그래서 `view` 전에 `contiguous()`가 필요하다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/head-split-dark.png">
  <img src="images/head-split-light.png" alt="(1, 3, 4) tensor를 head 2개로 나누는 두 방법. 곧바로 view(B, H, T, D)하면 head 0에 0 1, 2 3, 10 11이 들어가 token 0의 뒤 절반이 위치 1에 놓인다. view(B, T, H, D) 뒤 transpose하면 head 0에 0 1, 10 11, 20 21이 위치 순서대로 모인다" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/causal-mask-weights-dark.png">
  <img src="images/causal-mask-weights-light.png" alt="MultiHeadAttention head 0의 attention weight 5 × 5. causal_mask=False에서는 query 위치 1의 행이 0.17, 0.23, 0.22, 0.21, 0.16으로 미래 위치도 weight를 받고, 대각선 위쪽의 이 미래 칸 10개는 빨간 원으로 표시했다. causal_mask=True에서는 대각선 위쪽이 모두 0이고 같은 행은 0.43, 0.57, 0, 0, 0이다" width="100%">
</picture>

**검증 근거**

| 확인한 것 | 방법 | 결과 |
| --- | --- | --- |
| 미래 칸의 weight | head 0, 위치 3의 행 (셀 26) | mask를 켜면 위치 0\~3에 0.228, 0.232, 0.277, 0.263을 주고 미래인 위치 4에는 0. 끄면 위치 4도 0.206을 받음 |
| 미래를 바꿔도 과거가 같은가 | 길이 8 입력에서 위치 5\~7만 바꿈 (셀 27, 보조 실험 E13) | mask를 켜면 위치 0\~4의 출력 차이 0. 끄면 모든 위치가 달라짐 |
| `contiguous()` | 셀 28 | 없으면 오류가 나고, 넣으면 `(2, 4, 15)`로 합쳐짐 |
| 테스트 | `pytest tests/test_attention.py` (셀 25) | **12 passed** |

<sub>[↑ 1. 전체 흐름으로](#s1)</sub>

<a id="r24"></a>

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

#### Day 6 · LayerNorm, FeedForward, TransformerBlock

> **핵심 질문**: attention 외에 왜 정규화, 비선형 변환, shortcut 연결이 필요한가?<br/>
> 📖 교재 4.1\~4.5 · <kbd>Day 6</kbd> · 💻 [`LayerNorm.forward`][c-ln] [`FeedForward`][c-ff] [`TransformerBlock.forward`][c-block] · 🧪 `test_model.py` 13 passed

| 부품 | 없으면 생기는 문제 | 하는 일 |
| --- | --- | --- |
| LayerNorm | 층마다 값의 크기가 들쭉날쭉해 학습이 불안정 | token 벡터 하나 안의 값들을 평균 0, 분산 1로 |
| FeedForward (GELU) | 선형 계산은 쌓아도 하나로 합쳐짐 | 4배로 넓혀 비선형 변환 후 원래 크기로 |
| 숏컷 | 입력 쪽 층의 gradient가 0에 가까워짐 | 층을 통과한 결과에 원래 입력을 그대로 더함 |

**판단한 것**

```python
mean = x.mean(dim=-1, keepdim=True)
var = x.var(dim=-1, keepdim=True, unbiased=False)
```

```python
shortcut = x
x = self.drop_shortcut(self.att(self.norm1(x)))
x = x + shortcut
```

<sub>숏컷 3줄은 `norm2`와 `ff`로 한 번 더 반복된다.</sub>

- LayerNorm은 숏컷 길 위가 아니라 **옆길 입구**에만 있다(pre-LN). 입력과 출력의 shape `(B, T, C)`가 같아서 블록을 N번 쌓을 수 있다.
- GELU는 음수에도 작은 값과 기울기가 남는다. ReLU처럼 음수 칸의 gradient가 0이 되지 않는다.
- 덧셈은 역전파에서 **gradient를 그대로 복사해** 양쪽으로 보낸다.

**틀리기 쉬운 부분**

- 정규화는 **마지막 축**으로 한다. T 축으로 하면 미래 token의 값이 섞여 causal mask의 의미가 깨진다.
- `shortcut`은 **두 번 저장한다**. 두 번째는 "입력 + attention 결과"다.

**내가 자주 헷갈린 것**: 정규화하는 것도, 숏컷이 더하는 것도 층을 지나가는 **값**이다. 층 안의 **가중치**가 아니다. gradient는 가중치를 얼마나 고칠지 알려 주는 값이다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/shortcut-gradient-dark.png">
  <img src="images/shortcut-gradient-light.png" alt="5층 신경망의 층별 weight gradient. 가로축은 역전파가 가는 순서로 출력 쪽 층 5에서 입력 쪽 층 1까지다. 숏컷이 없으면 0.0050, 0.0014, 0.0007, 0.0001, 0.0002이고, 숏컷이 있으면 1.3259, 0.2666, 0.3290, 0.2069, 0.2217이다" width="100%">
</picture>

**검증 근거**

| 확인한 것 | 방법 | 결과 |
| --- | --- | --- |
| 숏컷이 gradient를 지키는가 | 5층 신경망의 층별 weight gradient (보조 실험 E5) | 숏컷이 없으면 층 1의 gradient가 0.2217 → 0.0002로 약 천분의 일 |
| 숏컷이 입력을 그대로 넘기는가 | `att.out_proj`와 `ff`의 마지막 `Linear`를 0으로 채움 (보조 실험 E14) | 블록 출력이 입력과 같음(-0.712, 0.977, -0.771, 1.351) |
| LayerNorm 출력 | 셀 32 | 평균 0, 표준편차 1. `nn.LayerNorm`과 일치: True |
| token끼리 섞이는 곳 | 위치 0만 바꿨을 때 위치 1\~3 출력이 같은가 (셀 33) | FeedForward는 동일(True), attention은 다름(False) |
| 테스트 | `pytest tests/test_model.py -k "LayerNorm or FeedForward or TransformerBlock"` (셀 31) | **13 passed** |

#### Day 7 · GPTModel, loss, generation

> **핵심 질문**: token ID는 어떻게 vocabulary logits가 되며 next-token loss는 어떻게 계산하는가?<br/>
> 📖 교재 4.6\~4.7, 5.1, 5.2, 5.4 · <kbd>Day 7</kbd> · 💻 [`GPTModel.forward`][c-gpt] [`calc_loss_batch`][c-loss] [`generate_text_simple`][c-gen] · 🧪 `test_model.py`·`test_train.py` 28 passed

**내 말로 정리한 답**

> **logits**: token ID번째 행을 `tok_emb`에서, 위치 번호의 행을 `pos_emb`에서 꺼내 더해 입력 임베딩을 만든다. dropout을 거친 뒤 TransformerBlock을 반복 통과시켜 앞쪽 token의 정보가 섞인 문맥 벡터로 바꾼다. 최종 층 정규화로 크기를 맞춘 뒤 `out_head`가 위치마다 64개 숫자를 후보 300개의 점수(logits)로 변환한다.
>
> **loss**: logits를 `(B·T, V)`, target을 `(B·T,)`로 펼쳐 위치 하나를 객관식 문제 하나로 만든다. 문제마다 softmax로 후보들의 확률을 구하고, target이 가리키는 정답 칸의 확률에 `-ln`을 씌워 모든 위치에 대해 평균 낸다. softmax부터 평균까지는 `F.cross_entropy`가 한 번에 처리한다.

**판단한 것**

```python
input_emb = self.tok_emb(in_idx) + self.pos_emb(torch.arange(in_idx.shape[-1], device=in_idx.device))
input_emb = self.drop_emb(input_emb)
context_vec = self.trf_blocks(input_emb)
final_norm = self.final_norm(context_vec)
logits = self.out_head(final_norm)
```

```python
loss = torch.nn.functional.cross_entropy(
    logits.flatten(0, 1), target_batch.flatten()
)
```

- 단계마다 뜻이 드러나게 변수 이름을 나눴다: 입력 임베딩 → 문맥 벡터 → logits. position index는 입력과 **같은 device**에 만든다.
- `final_norm`이 필요한 이유: pre-LN이라 숏컷 길의 값은 한 번도 정규화되지 않는다.
- 같은 logits를 **학습은 모든 위치**, **생성은 마지막 위치만** 쓴다.
- 생성 루프: 최근 `context_size`개를 넣고 → 마지막 위치 logits → argmax → 뒤에 붙인다. `keepdim=True`로 `(B, 1)`을 유지해 `torch.cat`으로 바로 붙인다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/last-position-dark.png">
  <img src="images/last-position-light.png" alt="prompt 이 영화는 = token 268, 260, 295, 272. 위치 0~2의 logits는 이미 입력에 있는 다음 token 260, 295, 272를 맞히고, 위치 3의 logits만 아직 없는 새 token을 맞힌다. 학습은 네 위치를 모두 쓰고 생성은 마지막 위치만 쓴다" width="100%">
</picture>

**학습 한 step에서 각 단계가 필요한 이유**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/train-step-dark.png">
  <img src="images/train-step-light.png" alt="학습 한 step. ① zero_grad 뒤 gradient 0개, ② loss 6.349, ③ backward 뒤 정답 칸 logit의 gradient 약 -0.33, ④ clip으로 gradient 전체 크기 5.30에서 1.0, ⑤ step 뒤 loss 4.743. 정답 칸 확률은 위치 0이 0.0038에서 0.0226, 위치 1이 0.0009에서 0.0034, 위치 2가 0.0016에서 0.0087로 올랐다" width="100%">
</picture>

- `zero_grad`: PyTorch는 gradient를 계속 더해 쌓는다. 비우지 않으면 지난 step의 gradient가 섞인다.
- `backward`: parameter를 조금 바꿀 때 loss가 얼마나 변하는지(gradient)를 autograd가 140,160개 모두에 대해 구한다.
- `clip_grad_norm_`: gradient가 한 번에 너무 크면 가중치가 크게 튄다. 전체 크기가 1.0을 넘지 않게 줄인다(5.30 → 1.0).
- `step`: gradient 반대 방향으로 가중치를 고친다. 정답 칸 logit의 gradient는 `(정답 확률 - 1) / 위치 수`라 늘 음수여서, step 뒤 정답 칸 logit이 올라간다(위치 0: 0.267 → 1.918).

<sub>"이 영화는" 한 문장, 학습 전 Smoke 모델(seed 0), AdamW(lr 3e-3)와 clip 1.0으로 한 step만 밟았다(보조 실험 E22). 한 step만으로 loss가 6.349 → 4.743이 됐다.</sub>

**틀리기 쉬운 부분**

- `cross_entropy`는 "문제 수 × 보기 수"를 받으므로 펼쳐서 넣는다. 펼치지 않으면 `RuntimeError: Expected target size [2, 300], got [2, 8]`가 난다(보조 실험 E9). softmax는 그 안에서 계산되므로 따로 넣지 않는다.
- 생성할 때 입력을 `context_size`로 자른다. `pos_emb` 표가 32줄뿐이라 길이 33을 넣으면 `IndexError`가 난다(보조 실험 E8).

**검증 근거**

| 확인한 것 | 방법 | 결과 |
| --- | --- | --- |
| shape | 셀 37 | `(2, 8)` → `(2, 8, 64)` → `(2, 8, 300)`, parameter 140,160개 |
| loss = 정답 확률의 `-ln` 평균 | "이 영화는" 한 문장 (보조 실험 E9) | 학습 전 정답 확률 0.0038, 0.0009, 0.0016 → loss 6.349. 60 step 뒤 loss 0.0063 |
| 정답 위치가 맞는가 | logits `(3, 8, 200)`, 정답 = 각 위치 argmax (보조 실험 E15) | 위치를 맞추면 loss 3.947, 섞으면 5.317 (`ln(200)` = 5.298) |
| 테스트 | `pytest tests/test_model.py tests/test_train.py` (셀 36) | **28 passed** (Day 6의 13개 포함) |

<sub>[↑ 1. 전체 흐름으로](#s1)</sub>

<a id="r25"></a>

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

> **핵심 질문**: 다음 token을 예측하는 backbone을 문장 분류에 어떻게 재사용하는가?<br/>
> 📖 교재 6.1\~6.3, 6.5\~6.7 · <kbd>Day 8</kbd> · 💻 [`prepare_for_classification`][c-prep] [`last_token_logits`][c-last] · 🧪 `test_finetune.py` 11 passed

| | 사전 학습 (Day 7) | 분류 미세 튜닝 (Day 8) |
| --- | --- | --- |
| 정답 | 한 칸 밀어 스스로 만듦 | 사람이 붙인 label (0 부정, 1 긍정) |
| `out_head` | 64 → 300 (후보 token) | 64 → 2 (부정, 긍정) |
| loss에 쓰는 위치 | 모든 위치 | 문장마다 한 위치 |
| 학습하는 가중치 | 전부 | 마지막 블록 + `final_norm` + 새 `out_head` |

**판단한 것**

```python
for param in model.parameters():
    param.requires_grad = False

model.out_head = torch.nn.Linear(
    in_features=model.out_head.in_features,
    out_features=num_classes
)
```

```python
not_pad = input_batch != pad_token_id
count = not_pad.sum(dim=-1)

last = (count - 1).clamp(min=0)

return logits[torch.arange(input_batch.shape[0], device=input_batch.device), last]
```

<sub>핵심 줄만 옮겼다. 마지막 블록과 `final_norm`의 `requires_grad`를 다시 켜는 줄은 생략했다.</sub>

- `emb_dim`은 config 없이 기존 `out_head.in_features`에서 얻는다.
- **왜 마지막 위치인가**: causal mask 때문에 문장 전체를 본 위치는 마지막 token뿐이다.
- **왜 non-pad인가**: 교재의 `[:, -1, :]`는 pad 자리를 읽어서, 같은 문장도 pad 개수에 따라 결과가 바뀐다.
- 행 번호 `arange(B)`와 `last`를 짝지어 넣으면 행마다 다른 위치를 고른다. 결과는 `(B, 2)`.

**틀리기 쉬운 부분**

- **순서**: 먼저 전부 동결하고, 그다음 `out_head`를 새로 만든다. 새 Linear는 기본으로 학습 가능하다.
- 전부 pad면 `count - 1`이 -1이 되므로 `clamp(min=0)`으로 0에 맞춘다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/freeze-params-dark.png">
  <img src="images/freeze-params-light.png" alt="prepare_for_classification 뒤 Smoke 모델. 위는 모델 순서대로 놓은 부분 여섯 개로, 입력 쪽 tok_emb 19,200, pos_emb 2,048, 블록 1 49,792개는 동결(회색)이고, 맨 끝 블록 2 49,792, final_norm 128, 새로 만든 out_head 130개는 학습(파랑)한다. 아래는 같은 순서로 이어 붙인 막대로, 전체 121,090개 중 동결 71,040개(58.7%), 학습 50,050개(41.3%)다" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/test-day8-dark.png">
  <img src="images/test-day8-light.png" alt="test_uses_last_non_pad_position. token 5, 6, 7 뒤에 pad를 3개 붙인 입력과 5개 붙인 입력을 비교한다. last_token_logits는 두 입력 모두 위치 2를 읽어 [-0.0482, -0.0922]로 같다. 교재의 [:, -1, :]는 pad 자리를 읽어 [-0.2593, 0.5525]와 [0.0177, 0.1752]로 다르다." width="100%">
</picture>

**검증 근거**

| 확인한 것 | 방법 | 결과 |
| --- | --- | --- |
| 동결 범위 | Smoke 모델 (셀 47) | 121,090개 중 50,050개(41.3%)만 학습. 같은 방식으로 Light 37.3%, Basic 18.7% (보조 실험 E10) |
| pad 개수와 무관한가 | token 5, 6, 7 뒤에 pad 3개·5개 (보조 실험 E16) | `last_token_logits`는 둘 다 위치 2를 읽어 `[-0.0482, -0.0922]`. 교재 방식은 `[-0.2593, 0.5525]`와 `[0.0177, 0.1752]` |
| 실제 문장 | pad 4개·12개를 붙인 "이 영화는" (보조 실험 E10) | `last_token_logits`는 둘 다 `[0.1020, 0.0362]`, 교재 방식은 `[-0.8730, 0.3792]`와 `[-0.2478, -0.1396]` |
| 마지막 위치 계산 | non-pad 개수 `[4, 2, 0]` (보조 실험 E10) | `[3, 1, 0]` |
| 테스트 | `pytest tests/test_finetune.py` (셀 45) | **11 passed** |

<sub>[↑ 1. 전체 흐름으로](#s1)</sub>

---

<a id="s3"></a>

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): **84 passed** (Day 2: 17, Day 3: 6, Day 4: 10, Day 5: 12, Day 6·7: 28, Day 8: 11)
  - <sub>Day 6의 13개는 Day 7의 28개에 포함된다. Day별 수는 노트북 셀 출력(셀 10, 15, 23, 25, 31, 36, 45)이고, 합계는 커밋 `750fe93`의 코드로 `selfcheck --all`을 Windows 로컬에서 다시 실행한 결과다.</sub>
- 초기 loss와 `ln(vocab_size)` 비교: **5.861** vs **5.704** (`ln(300)`, 무작위 token `(4, 16)`, 셀 38)
  - 기준값에 가까우므로 학습 전 모델은 300개 후보를 거의 고르게 찍고 있다. 크게 벗어났다면 초기화나 logits를 펼치는 순서를 의심해야 한다.
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
  - mask를 켜면 대각선 위쪽(미래 칸)이 모두 0이고 각 행의 합은 1이다(셀 26, [2.3](#r23)의 weight 그림).
  - 미래 token을 바꿔도 과거 출력이 같다: Day 4 함수(셀 22), `MultiHeadAttention`(셀 27) 모두 True.
- tiny-batch overfit: 초기 loss **5.718** -> 최종 loss **0.0030** (**200** step)
  - batch 하나(2 × 길이 8)를 반복해 외우게 했다(셀 39). token shift에서 loss까지의 계산과 gradient가 끊기지 않았는지 확인하는 디버깅 절차이고, 일반화 성능은 알려 주지 않는다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/tiny-batch-overfit-dark.png">
  <img src="images/tiny-batch-overfit-light.png" alt="batch 2 × 길이 8 하나를 200 step 반복한 loss. step 0에서 5.718, step 50에서 0.0134, 최종 0.0030. 기준선 ln 300 = 5.704" width="100%">
</picture>

<sub>step 0, 50, 100, 150에서 5.7183, 0.0134, 0.0063, 0.0041이었고 200 step 뒤에는 0.0030이다.</sub>

**보조 실험: causal mask를 끄고 학습하면**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/nomask-loss-dark.png">
  <img src="images/nomask-loss-light.png" alt="무작위 token으로 400 step 학습한 결과. mask를 켜면 학습 loss 5.333, 처음 보는 데이터 loss 5.953, 생성 조건 loss 5.958로 기준선 5.69 근처다. mask를 끄면 학습 loss 0.204, 처음 보는 데이터 loss 0.219로 낮지만 생성 조건 loss는 9.268로 치솟는다" width="100%">
</picture>

- 위치 `t`의 정답은 입력의 `t+1`번째 token이다. mask가 없으면 그 칸이 보여서 모델은 예측 대신 **옆 칸을 베끼는 법**을 배운다.
- 그래서 배울 것이 없는 무작위 데이터인데도 학습 loss가 0.204까지 내려간다(기준선 `ln(296)` = 5.690). 하지만 베낄 칸이 없는 생성 조건, 즉 앞 16개 token만 넣고 마지막 위치로 17번째 token을 맞히는 조건에서는 9.268로 무너진다.

| 직접 만든 짧은 리뷰 문장, 300 step | 생성 조건 정답률 | "이 영화는"으로 greedy 생성 |
| --- | ---: | --- |
| mask 켬 | 91% | `이 영화는 조금 아쉬웠다... 이` |
| mask 끔 | 62% | `이 영화는 이 이 이 이 이 이 �` |

**loss가 낮다고 잘 배웠다는 보장은 없다.** "미래를 바꿔도 과거가 같은가" 검증이 이 문제를 막는다.

<sub>[`images/experiment_nomask.py`](images/experiment_nomask.py)의 출력이다.</sub>

---

<a id="s4"></a>

## 4. 규모별 실행

세 규모 모두 끝까지 실행했다. 과제 범위 밖의 추가 실험은 [4.1](#r41)(실행 환경 비교)·[4.2](#r42)(Basic 10 epoch)에 있다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 1 epoch 끝까지 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 (160 × 5) | 5 epoch 끝까지 | 7.058 → 5.440 | 7.064 → 5.633 |
| Basic | 3000 | 128 | 2,954,112 | 784 (392 × 2) | 2 epoch 끝까지 | 8.156 → 6.759 | 8.162 → 6.805 |

<sub>Smoke는 셀 40, Light는 셀 49, Basic은 셀 52의 출력이다. 마지막 loss는 마지막 평가 step 기준이다(Smoke 60, Light 700, Basic 600). 모두 내 CPU에서 실행한 값이고, 장치가 다르면 Light·Basic 결과가 조금 달라진다([4.1](#r41)).</sub>

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 CPU (Windows, python 3.12.16, torch 2.15.0+cpu)
  - Smoke: 5천 자, 270 sample, batch 4, lr 1e-3, weight decay 0.1, grad clip 1.0
  - Light: 10만 자, 1,282 sample, batch 8, lr 3e-4, weight decay 0.1, grad clip 1.0, 제공된 Light vocabulary 사용, 학습 23초
  - Basic: 사전 학습 텍스트 전체(train 1,378,687자, validation 121,314자), 6,281 sample, batch 16, lr 3e-4, weight decay 0.1, grad clip 1.0, dropout 0.1. vocabulary는 직접 학습해 `data/nsmc_bpe_vocab_basic.json`에 저장했다. BPE 학습 1,361초(약 23분), encode 499초(약 8분), 모델 학습 약 5분(epoch별 checkpoint 저장 시각 기준)
- loss curve:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/scale-loss-dark.png">
  <img src="images/scale-loss-light.png" alt="Smoke, Light, Basic의 사전 학습 loss를 세 칸으로 나란히 그린 그림. 세 규모 모두 train과 validation loss가 기준선 ln(V) 근처에서 출발해 함께 내려간다. 마지막 validation loss는 기준선보다 Smoke 1.27(5.704 → 4.434), Light 1.27(6.908 → 5.633), Basic 1.20(8.006 → 6.805) 낮다" width="100%">
</picture>

  - 세 규모 모두 validation loss가 마지막 평가까지 내려갔다. 과대적합은 아직 보이지 않는다. Basic은 step 400 → 600 사이에 train loss가 0.46, validation loss가 0.43 떨어져, 784 step(2 epoch)으로는 학습이 덜 끝났다.
  - vocabulary 크기가 다르면 loss 값끼리 비교할 수 없어서, **기준값 `ln(V)`에서 내려온 폭**으로 본다: Smoke 1.27, Light 1.27, Basic 1.20.
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
  - Basic 2 epoch, prompt `이 영화는`, `generate_text_simple`의 greedy, 새 token 50개(셀 52)
  - `이 영화는 잘한 느낌을 보고 그려운거운거운가...이 아니라, 이것은 이지. 정말 재미있다. 그려한건, 이것이면 이것은거운거운 영화..정말 잘한 느낌을`
  - "잘한 느낌을 보고", "정말 재미있다."처럼 띄어쓰기와 문장부호가 맞는 구절이 나온다. 문장 전체의 뜻은 아직 이어지지 않는다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/generation-samples-dark.png">
  <img src="images/generation-samples-light.png" alt="prompt 이 영화는 하나에서 네 규모의 생성 결과로 갈라지는 그림. Smoke 1 epoch는 대부분 깨진 글자다. Light 5 epoch는 건가 있는 이영화는건는 이야기 영화. 계 그리고에 이야기, 정말이는건, 정말이 있는건가 있었다면 계이가로, 있는, 이야기, 정말 같은 단어 조각이 나온다. Basic 1 epoch는 가고가고이해이나이나이 이에가고이가고한가고이가지이 이에고도는가로 같은 조각을 되풀이한다. Basic 2 epoch는 잘한 느낌을 보고 그려운거운거운가...이 아니라, 이것은 이지. 정말 재미있다. 그려한건, 이것이면 이것은거운거운 영화..정말 잘한 느낌을로, 잘한 느낌을 보고와 정말 재미있다. 같은 구절이 나온다" width="100%">
</picture>

  - <sub>Smoke는 대부분 깨진 글자(`�`)이고, Light는 "정말", "이야기", "있는" 같은 단어 조각이 나온다. Smoke는 vocabulary에 글자 하나를 온전히 담은 token이 적고 67 step만 학습해 byte 조각을 글자 경계에 맞게 잇지 못한다.</sub>
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):

| backbone | 데이터 | `max_length` | epoch | 그 밖의 조건 | 학습 parameter |
| --- | --- | ---: | ---: | --- | --- |
| Smoke 사전 학습 checkpoint (`data/smoke_ckpt.pth`) | train 2,000개, validation 500개 | 32 | 2 | batch 16, lr 5e-4, weight decay 0.1 | 50,050 / 121,090 |
| Light 사전 학습 checkpoint (`data/light_ckpt.pth`) | train 4,000개, validation 800개 | 64 | 3 | batch 16, lr 5e-4, weight decay 0.1 | 198,402 / 532,482 |

- 감성 분류 loss, 관찰 정확도, 예측 예시:

| backbone | train loss | validation loss | 관찰 정확도 (train / validation) | validation 정확도 |
| --- | --- | --- | --- | ---: |
| Smoke | 0.700 → 0.691 | 0.732 → 0.699 | 1 epoch 뒤 48.75% / 49.69%, 2 epoch 뒤 55.00% / 49.69% | 49.69% |
| Light | 0.797 → 0.480 | 0.848 → 0.712 | 1 epoch 뒤 60.00% / 53.75%, 2 epoch 뒤 62.50% / 56.56%, 3 epoch 뒤 67.50% / 56.25% | 56.25% |

<sub>Smoke backbone은 셀 47, Light backbone은 셀 50의 출력이다. 관찰 정확도는 전체 데이터가 아니라 평가 batch 5개(train 80개, validation 320개)로 잰 값이다.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/clf-light-loss-dark.png">
  <img src="images/clf-light-loss-light.png" alt="Light backbone 감성 분류의 loss와 정확도. train loss는 0.797에서 0.480으로 내려가지만 validation loss는 0.848에서 0.712로 ln 2 = 0.693 근처에 머문다. epoch별 정확도는 train 60.00%, 62.50%, 67.50%, validation 53.75%, 56.56%, 56.25%다" width="100%">
</picture>

  - **Smoke backbone**: 49.69%는 둘 중 하나를 찍는 수준이고 loss도 `ln(2)` = 0.693 근처다. 분류를 배웠다고 볼 수 없고, train·eval loop가 끝까지 도는지만 확인했다.
  - **Light backbone**: 56.25%는 찍는 수준(50%)을 조금 넘는 정도이고 과대적합 쪽으로 가고 있다. train loss는 0.797 → 0.480으로 내려갔는데 validation loss는 첫 평가(0.848) 뒤로 `ln(2)` 근처(0.685\~0.731)에 머물고, 정확도도 train은 7.5%p 오르는데(60.00% → 67.50%) validation은 2.5%p만 오른다(53.75% → 56.25%).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/clf-predictions-dark.png">
  <img src="images/clf-predictions-light.png" alt="validation 데이터 앞 5개 리뷰에 대한 두 backbone의 예측. 개재미없다. 감독의 연출력의 한계(정답 부정)는 Smoke 부정, Light 긍정. 이제서야 보게된 대 명작 연출미가 정말 훌륭하다(정답 긍정)는 Smoke 부정, Light 긍정. 소주미라클을 만들어라(정답 부정)는 Smoke 긍정, Light 부정. 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요(정답 긍정)는 Smoke 긍정, Light 긍정. 블랙 코미디가 싫어요(정답 부정)는 Smoke 긍정, Light 부정. Smoke backbone은 5개 중 2개, Light backbone은 5개 중 4개를 맞혔다" width="100%">
</picture>

| 정답 | Smoke backbone 예측 | Light backbone 예측 | 리뷰 |
| --- | --- | --- | --- |
| 부정 | 부정 | 긍정 | 개재미없다. 감독의 연출력의 한계 |
| 긍정 | 부정 | 긍정 | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! |
| 부정 | 긍정 | 부정 | 소주미라클을 만들어라 |
| 긍정 | 긍정 | 긍정 | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. |
| 부정 | 긍정 | 부정 | 블랙 코미디가 싫어요. |

<a id="r41"></a>

### 4.1 추가 실험: 실행 환경에 따른 결과 차이 (CPU · MPS · CUDA)

과제가 정한 실행 범위 밖에서 따로 확인한 결과다. **seed가 같아도 장치가 다르면 Light·Basic 결과가 달라진다.**

같은 seed(42)·config로 세 장치에서 실행했다. 나는 Windows **CPU**, 팀원 두 명은 macOS **MPS**와 Windows **CUDA**다. MPS 수치와 실험은 [MPS 팀원 REPORT 4.1절][r-sylee], CUDA 수치와 실험은 [CUDA 팀원 REPORT 4절][r-jun]에서 가져왔다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/env-diff-dark.png">
  <img src="images/env-diff-light.png" alt="같은 seed 42에서 drop_rate 0.0인 Smoke는 장치 난수를 쓰지 않아 세 장치의 결과가 소수점까지 같다(val loss 4.434, 정확도 49.69%). drop_rate 0.1인 Light와 Basic은 dropout mask가 장치마다 달라져 결과가 갈린다(Light 정확도 CPU 56.25%, MPS 59.69%, CUDA 59.38%)" width="100%">
</picture>

- **왜 달라지나**: 장치마다 난수 생성기가 따로 있어, 같은 seed라도 매 step dropout이 끄는 뉴런이 다르다. 그래서 gradient와 가중치가 달라진다.

- **Smoke만 같은 이유**: `drop_rate`가 0.0이라 장치 난수를 쓰지 않는다. 초기화와 shuffle은 장치와 관계없이 CPU 난수로 정해져 소수점까지 같다.

- **실험으로 확인** ([MPS 팀원][r-sylee-exp] · [CUDA 팀원][r-jun]): 두 팀원이 각자 장치만 바꿔 Light를 다시 학습했다. CPU로 돌리면 내 Windows CPU 결과와 같고(원인은 OS가 아니라 장치), dropout을 끄면 CPU와의 차이가 최대 3.81e-07(MPS)·2.86e-07(CUDA)로 거의 없어진다(원인은 부동소수점이 아니라 dropout 난수).

**정리**: Light 분류 정확도는 CPU 56.25%, MPS 59.69%, CUDA 59.38%로 갈렸다. 가장 큰 차이 3.4%p도 validation 320개 중 11개다. 어느 쪽이 틀린 것이 아니라 장치에 따른 변동이므로, 결과를 비교할 때는 seed와 함께 **실행 장치**도 적는다.

<details>
<summary>항목별 수치 비교 (CPU · MPS · CUDA)</summary>

| 항목 | `drop_rate` | 나 (CPU) | MPS | CUDA |
| --- | ---: | --- | --- | --- |
| Smoke 사전 학습 loss (train / val) | 0.0 | 5.750 → 4.556 / 5.802 → 4.434 | 5.750 → 4.556 / 5.802 → 4.434 | 5.750 → 4.556 / 5.802 → 4.434 |
| Smoke 분류 val 정확도 | 0.0 | 49.69% | 49.69% (예측 5개도 같음) | 49.69% (예측 5개도 같음) |
| Light 사전 학습 loss (train / val) | 0.1 | 7.058 → 5.440 / 7.064 → 5.633 | 7.094 → 5.458 / 7.063 → 5.633 | 7.094 → 5.456 / 7.063 → 5.630 |
| Basic 사전 학습 loss (train / val) | 0.1 | 8.156 → 6.759 / 8.162 → 6.805 | 8.161 → 6.741 / 8.162 → 6.806 | 중단 |
| Light 분류 val 정확도 (epoch 1 / 2 / 3) | 0.1 | 53.75 / 56.56 / **56.25%** | 56.56 / 56.88 / **59.69%** | 53.75 / 53.44 / **59.38%** |
| 학습 전 loss | - | 5.861 | 5.939 | 6.012 |
| tiny-batch overfit | - | 5.718 → 0.0030 | 5.850 → 0.0030 | 5.674 → 0.0030 |

<sub>CUDA 팀원(RTX 3050 Laptop)은 Basic을 vocabulary 학습 단계에서 중단했다.</sub>

</details>

<details>
<summary>학습 전 loss와 step 0 train loss가 다른 이유</summary>

- **학습 전 loss·tiny-batch**: 입력부터 다르다. 노트북 셀 38, 39가 입력을 `torch.randint(..., device=DEVICE)`로 장치에서 뽑는다.

- **step 0 train loss가 CPU만 7.058이고 MPS·CUDA는 7.094** (MPS 팀원이 "남은 질문"으로 둔 현상을 코드로 본 설명): train loss는 shuffle한 `train_loader`의 앞 10 batch로 재고, 섞는 순서는 CPU 난수로 정해진다. CPU에서는 첫 step의 dropout이 그 난수를 먼저 꺼내 써서 순서가 바뀐다. MPS·CUDA는 dropout에 장치 난수를 써서 순서가 그대로다. CPU라도 dropout을 끄면 7.094가 나온 두 팀원의 실험 결과와도 맞는다.

</details>

<details>
<summary>팀원 실험: 장치와 dropout만 바꾼 Light 사전 학습</summary>

| 실행 | 장치 | `drop_rate` | train loss (step 0 → 700) | val loss (step 0 → 700) |
| --- | --- | ---: | --- | --- |
| 나 (Windows) | CPU | 0.1 | 7.058 → 5.440 | 7.064 → 5.633 |
| MPS 팀원 (Mac) | CPU | 0.1 | 7.058 → 5.440 | 7.064 → 5.633 |
| MPS 팀원 (Mac) | MPS | 0.1 | 7.094 → 5.458 | 7.063 → 5.633 |
| MPS 팀원 (Mac) | CPU | 0.0 | 7.093962 → 5.222476 | 7.063145 → 5.454612 |
| MPS 팀원 (Mac) | MPS | 0.0 | 7.093962 → 5.222476 | 7.063145 → 5.454612 |
| CUDA 팀원 (Windows) | CPU | 0.1 | 7.058 → 5.440 | 7.064 → 5.633 |
| CUDA 팀원 (Windows) | CUDA | 0.1 | 7.094 → 5.456 | 7.063 → 5.630 |
| CUDA 팀원 (Windows) | CPU | 0.0 | 7.094 → 5.222 | 7.063 → 5.455 |
| CUDA 팀원 (Windows) | CUDA | 0.0 | 7.094 → 5.222 | 7.063 → 5.455 |

<sub>dropout을 끈 두 실행의 모든 평가 loss 중 최대 차이는 CPU와 MPS가 3.81e-07, CPU와 CUDA가 2.86e-07이다. float32 반올림 오차 수준이다(float32 machine epsilon ≈ 1.2e-07).</sub>

</details>

<details>
<summary>원인이 아닌 것 (팀원들이 확인한 방법)</summary>

| 후보 | 확인 결과 |
| --- | --- |
| 구현 코드 | `src/` 7개 파일은 변수 이름과 줄바꿈만 다르다. `bpe.py`는 3만 자로 vocab 300·600을 학습해 merges·encode가 같았다 |
| config·parameter 수 | `configs.py`가 같고 parameter 수(Light 660,224개, 분류 198,402 / 532,482개)도 같다 |
| 실행 횟수 | 학습 셀마다 `set_seed(42)`를 다시 부르고 checkpoint를 덮어쓴다 |
| OS·CPU 종류 | Mac의 CPU로 돌린 결과가 Windows CPU 결과와 같다(MPS 팀원 실험) |
| 부동소수점 계산 순서 | dropout을 끄면 CPU와의 차이가 MPS 3.81e-07, CUDA 2.86e-07이다(두 팀원의 실험) |

</details>

<a id="r42"></a>

### 4.2 추가 실험: Basic을 GPU로 10 epoch 학습

**validation loss가 5.491까지 내려가고, 4 epoch부터 리뷰다운 문장이 나온다.**

과제의 Basic 설정에서 epoch만 2에서 10으로 늘려 내 노트북 GPU(RTX 4050)로 학습했다(93.9초, GPU 메모리 최대 368 MiB).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/basic-10epoch-dark.png">
  <img src="images/basic-10epoch-light.png" alt="Basic을 GPU로 10 epoch 학습한 loss. train은 8.161에서 5.015로, validation은 8.162에서 5.491로 내려간다. 과제 설정인 2 epoch 구간을 회색으로 표시했다. 아래는 epoch가 끝날 때마다 이 영화는 뒤에 greedy로 만든 문장이다. 1, 2 epoch는 깨진 구절이고, 4 epoch부터 정말 재밌다 같은 리뷰다운 문장이 나오지만 6 epoch에는 그리고를 되풀이한다" width="100%">
</picture>

- **loss**: validation loss가 `ln(3000)` = 8.006에서 내려온 폭이 2 epoch 1.20에서 10 epoch 2.52로 커졌다.

- **한계**: 마지막 2 epoch에는 validation loss가 0.03(5.520 → 5.491)만 내려가고, train loss와의 차이는 0.48로 벌어졌다. 이 데이터와 모델 크기로는 10 epoch 근처에서 개선이 거의 멈춘다.

- **생성**: 4 epoch부터 "정말 재밌다\~" 같은 리뷰다운 문장이 나온다. 다만 greedy는 점수가 가장 높은 token만 골라서 "그리고, 그리고"처럼 되풀이하기도 한다.

<details>
<summary>epoch별 loss와 생성 문장</summary>

| epoch (평가 step) | 2 (600) | 4 (1400) | 6 (2200) | 8 (3000) | 10 (3800) |
| --- | ---: | ---: | ---: | ---: | ---: |
| train loss | 6.739 | 5.614 | 5.318 | 5.144 | 5.015 |
| validation loss | 6.804 | 5.824 | 5.607 | 5.520 | 5.491 |
| train과 validation 차이 | 0.07 | 0.21 | 0.29 | 0.38 | 0.48 |

<sub>각 epoch 안의 마지막 평가 값이다(200 step마다 평가, 1 epoch = 392 step). 2 epoch 값(6.739 / 6.804)이 [4절 표](#4-규모별-실행)의 CPU 값(6.759 / 6.805)과 조금 다른 것은 위의 장치 차이 때문이다.</sub>

| epoch | 생성 결과 ("이 영화는" 뒤에 greedy, 앞부분) |
| --- | --- |
| 1 | 이 영화는가고가 이해이나이나이 고이나이해 한가고이가 … |
| 2 | 이 영화는 잘의 미화가 다가가 나서가...너무 이러지. 정말. … |
| 4 | 이 영화는 잘만들어진다 정말 재밌다\~ 이 영화가 왜 이렇게 지루하지않고... … |
| 6 | 이 영화는 처음부터 끝까지 봤다. 이것만으로도 본듯.ㅋ.5년도, 그리고, 그리고, 그리고, … |
| 10 | 이 영화는 처음으로 봤지만 그때마다 보이해진 않았다. 그때는 드라마. 정말 재미있는 드라마. … |

<sub>출처: [`images/basic_gpu_run_output.txt`](images/basic_gpu_run_output.txt). 노트북 셀 52의 Basic 학습을 epoch 수와 저장 경로만 바꿔 실행한 [`images/basic_gpu_run.py`](images/basic_gpu_run.py)의 출력이다.</sub>

</details>

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `IndexError: list index out of range` (`merge_pair` 첫 버전) | `merge_pair([7], (1, 2), 99)` | 마지막 원소에서 `ids[ids_idx + 1]`을 읽음. 불변조건: 쌍을 비교하려면 다음 원소가 있어야 한다 | 끝 확인이 쌍 비교보다 뒤에 있었다 | 끝 확인을 앞으로 옮김([코드][c-merge]). `[7]` → `[7]`, `[]` → `[]`(보조 실험 E7), `test_bpe.py` 17 passed |
| `train`의 merge 순서가 손계산과 다름 <!-- TODO: 당시 테스트 실패 메시지 --> | `BPETokenizer(vocab_size=300).train("aaabdaaabac")` | 기대 merges `[(101, 101), (101, 102), (260, 261)]`. 불변조건: 동률이면 작은 ID, 새 ID = 현재 사전 크기, 새 token = 두 token의 bytes를 이은 값 | ① for문이 끝난 뒤 반복 변수에 남은 마지막 key를 병합 ② 새 ID에 `self.vocab_size`, `len(ids)`를 씀 ③ 두 ID의 합을 token으로 등록 ④ `>`만 써서 동률일 때 먼저 나온 쌍을 고름 | 최대 빈도와 그 쌍을 함께 기억하고, `len(self.id_to_token)`, bytes `+`, 동률 조건을 넣음([코드][c-train]). 셀 9 출력이 손계산과 일치, 17 passed |
| `NotImplementedError` (구현했는데도 테스트 실패) | `pytest tests/test_bpe.py` | pytest가 읽은 `src/bpe.py`에 `raise NotImplementedError`가 남아 있었다 | 고친 내용이 pytest가 읽는 파일에 반영되지 않았다 <!-- TODO: 저장을 안 했는지, 다른 폴더의 파일을 고쳤는지 확인 --> | 이후 17 passed |
| `UnicodeDecodeError: 'cp949' codec can't decode byte 0xe2 in position 72` (노트북의 `selfcheck(N)` 셀 전부) | 노트북에서 `selfcheck(2)` | 출력이 비어 selfcheck 결과를 볼 수 없다. Day 8 셀에서는 같은 이유로 `r.stdout`이 `None`이 되어 `TypeError: 'NoneType' object is not subscriptable` | (추정) 노트북 helper가 `subprocess.run(..., text=True)`로 결과를 Windows 기본 인코딩(cp949)으로 읽는데, selfcheck 머리줄 `Day N — 제목`의 `—`는 UTF-8에서 `e2 80 94`다. 근거: 오류가 난 위치 72는 `=` 64개 + 줄바꿈 2 byte + `Day 2 ` 6 byte 바로 다음이다 | <!-- TODO: helper에 encoding="utf-8"을 지정하거나 터미널에서 실행해 확인 --> |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 『밑바닥부터 만들면서 배우는 LLM』 | Day별 범위는 [1. 전체 흐름](#s1)의 "Day별 진행"에 있음. 그림 4-15(GPT 모델 구조)를 참고해 Day별 위치 그림을 이 저장소의 모듈 이름으로 새로 그림 | (해당 없음) | 노트북의 작은 tensor 실험 |
| AI (Claude) | 개념 질문: BPE, 슬라이딩 윈도, 임베딩, attention, `sqrt(D)`, mask, multi-head, LayerNorm, 숏컷, logits, cross entropy, 학습 루프 | 교재의 해당 절을 먼저 읽음 | 핵심 질문에 내 말로 답한 뒤 틀린 부분을 다시 설명. 노트북 실험으로 확인 |
| AI (Claude) | Day 2: 내가 쓴 `merge_pair`, `train`이 실패한 이유. 정답 코드가 아니라 원인과 힌트만 요청 | 직접 구현하고 pytest 실행 | `test_bpe.py` 17 passed, 손계산과 일치 |
| AI (Claude) | Day 4: 구현 코드 리뷰(dropout 위치). Day 5: mask를 넘기는 방법 | 직접 구현 | `test_attention_practice.py` 10 passed, `test_attention.py` 12 passed |
| AI (Claude) | Day 8 `last_token_logits`: 빈칸 4개짜리 실습 스크립트와 단계별 힌트를 받아 한 줄씩 작성<br/>Day 8 `prepare_for_classification`: 교재 6.5 코드를 바탕으로 쓰고, `in_features`의 뜻과 `emb_dim`을 얻는 힌트를 받음 | 교재 6.5 읽기, `prepare_for_classification` 먼저 작성 | `test_finetune.py` 11 passed <!-- TODO: 실습 스크립트를 직접 실행해 확인한 내용 --> |
| AI (Claude) | [4.1](#r41)·[4.2](#r42) 추가 실험: Basic GPU 실행 스크립트(`images/basic_gpu_run.py`) 작성, 장치별 결과 차이의 원인을 코드로 설명, 그림 작성 | <!-- TODO: 먼저 시도한 것 --> | 두 팀원의 실험과 대조, GPU 실행 로그와 수치 대조 |

---

## 7. 회고

- 이해한 개념: 텍스트 → token → (입력, 정답) → 임베딩 → attention 블록 → logits로 이어지는 전체 흐름.
  BPE, causal mask, LayerNorm, 숏컷 같은 부품이 모두 "다음 token 맞히기" 하나를 위해 필요하다는 것을 알게 됐다.
- 남은 질문: validation loss를 더 줄이려면 데이터, 학습 step, 모델 크기 중 무엇을 바꿔야 할까?
  mask를 끄면 loss는 낮아져도 생성이 무너졌는데, 좋은 모델인지는 loss 말고 무엇으로 판단해야 할까?
- 다시 구현할 때 확인할 것: 하이퍼파라미터가 무엇의 크기인지 먼저 확인한다.
  `vocab_size`(후보 token 수)와 `emb_dim`(벡터 길이)을 헷갈렸고, 분류의 `max_length` 32가 짧아 Smoke에서 리뷰가 잘렸다.

[repo-sha]: https://github.com/Jungle-week14-team4/gpt-lab/tree/750fe93cd0be01dedbc852d0b64850bdd53fa8e8
[nb]: https://github.com/Jungle-week14-team4/gpt-lab/blob/fdde7380c2fdae5871a4d516e8d110792cebdb2c/gpt-lab.ipynb
[c-pair]: https://github.com/Jungle-week14-team4/gpt-lab/blob/750fe93cd0be01dedbc852d0b64850bdd53fa8e8/src/bpe.py#L33-L47
[c-merge]: https://github.com/Jungle-week14-team4/gpt-lab/blob/750fe93cd0be01dedbc852d0b64850bdd53fa8e8/src/bpe.py#L65-L80
[c-train]: https://github.com/Jungle-week14-team4/gpt-lab/blob/750fe93cd0be01dedbc852d0b64850bdd53fa8e8/src/bpe.py#L131-L155
[c-dataset]: https://github.com/Jungle-week14-team4/gpt-lab/blob/750fe93cd0be01dedbc852d0b64850bdd53fa8e8/src/dataset.py#L33-L38
[c-sdpa]: https://github.com/Jungle-week14-team4/gpt-lab/blob/750fe93cd0be01dedbc852d0b64850bdd53fa8e8/src/attention_practice.py#L44-L55
[c-mha]: https://github.com/Jungle-week14-team4/gpt-lab/blob/750fe93cd0be01dedbc852d0b64850bdd53fa8e8/src/attention.py#L68-L94
[c-ln]: https://github.com/Jungle-week14-team4/gpt-lab/blob/750fe93cd0be01dedbc852d0b64850bdd53fa8e8/src/model.py#L42-L46
[c-ff]: https://github.com/Jungle-week14-team4/gpt-lab/blob/750fe93cd0be01dedbc852d0b64850bdd53fa8e8/src/model.py#L68-L72
[c-block]: https://github.com/Jungle-week14-team4/gpt-lab/blob/750fe93cd0be01dedbc852d0b64850bdd53fa8e8/src/model.py#L102-L110
[c-gpt]: https://github.com/Jungle-week14-team4/gpt-lab/blob/750fe93cd0be01dedbc852d0b64850bdd53fa8e8/src/model.py#L138-L144
[c-gen]: https://github.com/Jungle-week14-team4/gpt-lab/blob/750fe93cd0be01dedbc852d0b64850bdd53fa8e8/src/model.py#L164-L174
[c-loss]: https://github.com/Jungle-week14-team4/gpt-lab/blob/750fe93cd0be01dedbc852d0b64850bdd53fa8e8/src/train.py#L45-L50
[c-prep]: https://github.com/Jungle-week14-team4/gpt-lab/blob/750fe93cd0be01dedbc852d0b64850bdd53fa8e8/src/finetune.py#L102-L115
[c-last]: https://github.com/Jungle-week14-team4/gpt-lab/blob/750fe93cd0be01dedbc852d0b64850bdd53fa8e8/src/finetune.py#L139-L146
[r-sylee]: https://github.com/Jungle-week14-team4/gpt-lab/blob/221372a60546bbf2181dcfdd19d51496e1f2cc89/REPORT.md#41-실행-환경에-따른-결과-차이-팀원-결과와-비교
[r-sylee-exp]: https://github.com/Jungle-week14-team4/gpt-lab/blob/221372a60546bbf2181dcfdd19d51496e1f2cc89/REPORT.md#411-실험일지-장치와-dropout이-light-사전-학습-결과에-미치는-영향
[r-jun]: https://github.com/Jungle-week14-team4/gpt-lab/blob/92ad2c27c305920534c7759acf5507c450f0fac2/REPORT.md#4-규모별-실행
