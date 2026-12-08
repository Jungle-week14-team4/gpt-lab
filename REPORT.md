# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

![progress](https://img.shields.io/badge/progress-Day_7_of_8-257de0?style=flat-square)
![tests](https://img.shields.io/badge/tests_Day_2--7-73_passed-2ea44f?style=flat-square)
![initial loss](https://img.shields.io/badge/initial_loss-5.861_vs_ln(300)_5.704-257de0?style=flat-square)
![tiny-batch](https://img.shields.io/badge/tiny--batch_overfit-5.718_to_0.0030-257de0?style=flat-square)

> [!NOTE]
> Day 7까지의 기록입니다. 수치는 branch `RyuSunwoo/mini_GPT_LLM`의 커밋 [`f30406f`][repo-sha]에 저장된 [`gpt-lab.ipynb`][nb] 셀 출력에서 가져왔고, 노트북에 없는 수치는 [`images/experiments.py`](images/experiments.py)로 다시 계산했습니다(본문에 "보조 실험"으로 표시). Day 8(감성 분류)과 Light·Basic 실행은 아직 하지 않았습니다.

**한눈에 보기**

| 확인한 것 | 결과 | 자세히 |
| --- | --- | --- |
| Day 2\~7 테스트 | 73 passed (17 + 6 + 10 + 12 + 21 + 7) | [3. 검증 결과](#3-검증-결과) |
| 학습 전 loss | 5.861, 기준값 `ln(300)` = 5.704 | [3. 검증 결과](#3-검증-결과) |
| tiny-batch overfit | 5.718 → 0.0030 (200 step) | [3. 검증 결과](#3-검증-결과) |
| Smoke 1 epoch (67 step) | train 5.750 → 4.556, validation 5.802 → 4.434 | [4. 규모별 실행](#4-규모별-실행) |

**Day별 진행**

| Day | 주제 | 직접 구현한 것 | 테스트 (노트북 셀) | 커밋 |
| ---: | --- | --- | --- | --- |
| 2 | byte-level BPE | `get_pair_counts`, `merge_pair`, `train` 병합 루프 | 17 passed (셀 10) | `c79c5de` · 12-02 |
| 3 | Dataset·Embedding | `GPTDatasetV1` 슬라이딩 윈도 | 6 passed (셀 15) | `2372328` · 12-04 |
| 4 | single-head attention | `scaled_dot_product_attention` | 10 passed (셀 23) | `355822c` · 12-05 |
| 5 | causal multi-head attention | `MultiHeadAttention.forward` | 12 passed (셀 25) | `355822c` · 12-05 |
| 6 | LayerNorm, FeedForward, Block | `LayerNorm.forward`, `FeedForward` layers, `TransformerBlock.forward` | 13 passed (셀 31) | `d50e134` · 12-06 |
| 7 | GPTModel, loss, 생성 | `GPTModel.forward`, `generate_text_simple`, `calc_loss_batch` | 28 passed (셀 36, Day 6의 13개 포함) | `2c4de41` · 12-07 |
| 8 | 감성 분류 | 🚧 구현 전 | | |

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| <!-- TODO: 반 --> | <!-- TODO: 팀명 --> | <!-- TODO: 팀원 --> | <!-- TODO: 구현·리뷰 방식 --> |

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

```mermaid
flowchart TD
    T["text"] --> TOK["BPE encode<br/>token IDs"]
    TOK --> DS["GPTDatasetV1<br/>input (B, T)<br/>target (B, T)"]
    DS -- "input" --> EMB["tok_emb + pos_emb<br/>(B, T, C)"]
    EMB --> BLK["TransformerBlock × N<br/>weight (B, H, T, T)<br/>출력 (B, T, C)"]
    BLK --> HEAD["final_norm<br/>out_head<br/>logits (B, T, V)"]
    HEAD --> LOSS["cross entropy<br/>loss 숫자 1개"]
    DS -- "target" --> LOSS
    HEAD --> GEN["마지막 위치 logits<br/>argmax<br/>다음 token 1개"]
    GEN -. "뒤에 붙여 다시 입력" .-> EMB
    HEAD -.-> CLS["out_head 교체<br/>마지막 non-pad<br/>logits (B, 2)"]
    classDef todo stroke-dasharray: 5 5
    class CLS todo
```

<sub>점선 테두리 = 아직 구현하지 않은 부분(Day 8). 점선 화살표 = 생성할 때만 도는 길.</sub>

모델이 배우는 일은 하나, **"지금까지의 token을 보고 다음 token 맞히기"** 다. 앞 단계는 텍스트를 그 문제의 입력과 정답으로 바꾸고, 뒤 단계는 같은 계산 결과를 학습(loss)과 생성(argmax)에 다르게 쓴다.

| 단계 | 연결 원리 | Smoke에서 본 shape (셀 37) | 자세히 |
| --- | --- | --- | --- |
| text → token IDs | 임베딩 표와 `out_head`의 크기가 vocabulary 크기로 고정되므로, 텍스트를 유한한 token ID로 바꾼다 | "한글" → `[296, 238, 188, 132]` | [2.1](#21-bpe-get_pair_counts-merge_pair-train) <kbd>Day 2</kbd> |
| token IDs → (input, target) | 같은 수열을 한 칸 밀어 정답을 만든다. 사람이 붙인 정답이 필요 없다 | input `(2, 8)` | [2.2](#22-dataset-gptdatasetv1embedding) <kbd>Day 3</kbd> |
| input → 벡터 | token 벡터(무엇인가)에 position 벡터(몇 번째인가)를 더한다 | `(2, 8)` → `(2, 8, 64)` | [2.2](#22-dataset-gptdatasetv1embedding) <kbd>Day 3</kbd> |
| attention | 각 token이 자기와 앞쪽 token의 값을 관련도만큼 섞는다. causal mask가 미래를 가려 "다음 token 맞히기"의 답이 새지 않는다 | weight `(B, H, T, T)` | [2.3](#23-attention-single-head-causal-multi-head) <kbd>Day 4</kbd> <kbd>Day 5</kbd> |
| TransformerBlock × N | LayerNorm·FeedForward·숏컷으로 감싸 입력과 출력의 크기를 같게 유지하므로 블록을 쌓을 수 있다 | `(2, 8, 64)` 유지, 2개 | [2.4](#24-blockgpt-layernorm-feedforward-transformerblock-gptmodel-calc_loss_batch-generation) <kbd>Day 6</kbd> |
| 벡터 → logits | 위치마다 "그 위치 다음 token" 후보 V개의 점수를 낸다 | `(2, 8, 300)` | [2.4](#24-blockgpt-layernorm-feedforward-transformerblock-gptmodel-calc_loss_batch-generation) <kbd>Day 7</kbd> |
| logits → loss | 모든 위치의 logits를 target과 비교한다(cross entropy) | 초기 loss 5.861 | [3](#3-검증-결과) <kbd>Day 7</kbd> |
| logits → 생성 | 마지막 위치의 logits만 꺼내 가장 큰 token을 붙이고 반복한다 | 길이 4 → 44 | [4](#4-규모별-실행) <kbd>Day 7</kbd> |
| logits → 분류 | 🚧 구현 전 | | [2.5](#25-분류-prepare_for_classification-last_token_logits) <kbd>Day 8</kbd> |

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

> **핵심 질문**: 문자열을 왜 그대로 모델에 넣을 수 없으며, BPE는 무엇을 학습하는가?<br/>
> 📖 교재 2.1\~2.5 · <kbd>Day 2</kbd> · 💻 [`get_pair_counts`][c-pair] · [`merge_pair`][c-merge] · [`train`][c-train] · 🧪 `test_bpe.py` 17 passed<br/>
> 교재와 다른 점: 교재는 `tiktoken`을 불러 쓰지만 이 과제는 byte-level BPE를 직접 구현한다. 특수 token은 `<pad>`, `<unk>`, `<bos>`, `<eos>`를 ID 0\~3에 둔다.

**왜 필요한가**

- 임베딩 표의 행 수와 `out_head`의 출력 개수가 vocabulary 크기로 고정된다. 그래서 텍스트를 유한한 token ID로 바꿔야 한다.
- 단어 단위는 한국어 조사·어미 때문에 vocabulary가 끝없이 늘고, byte 단위는 수열이 길어진다. byte-level BPE는 byte에서 시작해 자주 붙어 나오는 조각만 합치는 절충안이다. 모든 텍스트가 byte로 표현되므로 모르는 단어가 없다.
- BPE의 "학습"은 신경망 학습이 아니다. loss와 역전파 없이 빈도를 세어 고르는 탐욕 알고리즘이고, 결과물은 순서가 있는 `merges`와 사전 `id_to_token`, `token_to_id`다.

**그림으로 보기**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/bpe-merge-dark.png">
  <img src="images/bpe-merge-light.png" alt="aaabdaaabac를 병합하는 과정. 병합 1에서 (a, a) 4회로 260 = aa, 병합 2에서 2회 동률이라 ID가 작은 (a, b)로 261 = ab, 병합 3에서 262 = aaab. encode 결과는 262, 104, 262, 101, 103" width="760">
</picture>

한 번 반복할 때마다 가장 자주 붙어 나온 쌍 하나가 새 token이 된다. 병합 뒤에는 수열이 바뀌므로 다시 세야 하고, 그래서 `aa` → `aaab`처럼 작은 조각 위에 큰 조각이 쌓인다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/hangul-bytes-dark.png">
  <img src="images/hangul-bytes-light.png" alt="한글을 Smoke vocabulary로 encode한 결과. 한은 byte 3개가 token 296 하나로 합쳐지고, 글은 byte token 238, 188, 132 세 개로 남는다" width="760">
</picture>

한글 한 글자는 UTF-8에서 3 byte다. 5천 자로 학습한 Smoke vocabulary(merge 40개)에는 "한"을 만드는 merge는 있고 "글"을 만드는 merge는 없어서, 같은 단어 안에서도 조각의 크기가 다르다. token 하나가 글자의 일부일 수 있으므로 decode는 모든 bytes를 이어 붙인 뒤 마지막에 한 번만 한다.

**구현하며 판단한 것**

- **셀 때와 합칠 때의 규칙이 다르다.** `get_pair_counts`는 겹치는 쌍도 위치마다 센다(`[5, 5, 5]` → `{(5, 5): 2}`). `merge_pair`는 왼쪽부터 겹치지 않게 바꾼다(`[5, 5, 5]` → `[99, 5]`).
- **`merge_pair`는 새 리스트를 돌려준다.** `encode`에서도 쓰이는 함수라 입력을 바꾸면 안 된다. 인덱스를 1칸 또는 2칸씩 옮겨야 해서 `while`을 썼다.
- **끝 확인을 쌍 비교보다 앞에 둔다.** 뒤에 두면 마지막 원소에서 `ids[ids_idx + 1]`을 읽어 `IndexError`가 난다([5. 오류와 해결](#5-오류와-해결)).
- **동률이면 ID가 작은 쌍을 고른다.** 빈도가 더 크거나, 같으면서 `pair < biggest_pair`일 때만 바꾼다. 튜플은 앞 원소부터 비교되므로 docstring의 `key=lambda p: (counts[p], -p[0], -p[1])`와 같은 규칙이다. `>`만 쓰면 손계산 2번째 반복에서 `(101, 102)` 대신 먼저 나온 `(260, 101)`을 고른다.

  ```python
  if token_pair[pair] > biggest_pair_count or (token_pair[pair] == biggest_pair_count and pair < biggest_pair):
      biggest_pair_count = token_pair[pair]
      biggest_pair = pair
  ```

- **새 ID는 현재 사전 크기다.** 목표 크기 `self.vocab_size`나 수열 길이 `len(ids)`가 아니다. `encode`가 k번째 merge의 ID를 `260 + k`로 계산하므로 이 규칙이 어긋나면 encode 결과가 달라진다.
- **새 token은 두 bytes를 이어 붙인 값이다.** 두 ID를 더하는 것이 아니다(`b"a" + b"a" = b"aa"`).

  ```python
  new_id = len(self.id_to_token)
  new_token = self.id_to_token[biggest_pair[0]] + self.id_to_token[biggest_pair[1]]
  ```

- **병합 결과를 `ids`에 다시 담는다.** 그래야 다음 반복에서 새 token이 들어간 쌍을 센다. `ids`는 학습 중에만 쓰는 지역 변수라 `self`에 저장하지 않는다.
- **멈추는 조건은 두 가지다.** 목표 vocabulary 크기에 도달했거나, 가장 큰 빈도가 2 미만일 때. 이때도 `self`를 돌려준다(`BPETokenizer(...).train(...)`처럼 이어 쓰기 때문).

**검증 근거**

| 확인한 것 | 방법 | 결과 |
| --- | --- | --- |
| 손계산과 같은 merge 순서 | 노트북 셀 9, `"aaabdaaabac"` | merges `[(101, 101), (101, 102), (260, 261)]`, 새 token `b'aa'`, `b'ab'`, `b'aaab'`, encode `[262, 104, 262, 101, 103]` |
| 단위 테스트 | `pytest tests/test_bpe.py` (셀 10) | 17 passed |
| Smoke vocabulary 학습 | 셀 11, 5천 자 | 0.15초, 어휘 300개, merge 40개, round-trip OK |
| 한글 조각 | 셀 12 | "한글" → byte `[237, 149, 156, 234, 184, 128]` → BPE `[296, 238, 188, 132]` |
| 경계 입력 | 보조 실험 E7 | `merge_pair([7], (1, 2), 99)` → `[7]`, `[]` → `[]`, 원본 `[5, 5, 5]` 유지 |

<details>
<summary>테스트별 입력과 기대 결과 (17개)</summary>

| 테스트 | 입력 | 기대 결과 | 결과 |
|---|---|---|---|
| `TestGetPairCounts` (3개) | `[1, 2, 1, 2, 3]` / `[]`, `[7]` / `[5, 5, 5]` | `{(1,2): 2, (2,1): 1, (2,3): 1}` / `{}` / `{(5,5): 2}` | PASSED |
| `TestMergePair` (4개) | `[1, 2, 1, 2, 3]`, `(1, 2)` / `[5, 5, 5]`, `(5, 5)` / 없는 pair / 원본 보존 | `[99, 99, 3]` / `[99, 5]` / `[1, 2, 3]` / 입력 불변 | PASSED |
| `TestTrain::test_merges_match_hand_calculation` | `"aaabdaaabac"`, vocab 300 | merges `[(101,101), (101,102), (260,261)]`, 사전 크기 263 | PASSED |
| `TestTrain::test_new_token_bytes_and_ids` | 같은 코퍼스 | 260\~262 = `b"aa"`, `b"ab"`, `b"aaab"` | PASSED |
| `TestTrain::test_encode_uses_learned_merges` | 같은 코퍼스 | `[262, 104, 262, 101, 103]` | PASSED |
| `TestTrain::test_stops_at_vocab_size` | vocab 261 | merges `[(101,101)]`, 사전 크기 261 | PASSED |
| `TestTokenizerIntegration` (6개) | 특수 ID, vocab 증가, 한글·영문 round-trip 3종, save·load | ID 0\~3 / 260 초과 / 원문 복원 / 같은 encode 결과 | PASSED |

</details>

<sub>[↑ 1. 전체 흐름으로](#1-전체-흐름)</sub>

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

> **핵심 질문**: input과 target은 왜 한 칸 차이며, 같은 token의 위치는 어떻게 표현하는가?<br/>
> 📖 교재 2.6\~2.8 · <kbd>Day 3</kbd> · 💻 [`GPTDatasetV1.__init__`][c-dataset] · 🧪 `test_dataset.py` 6 passed<br/>
> 교재와 다른 점: tokenizer만 `tiktoken` 대신 Day 2의 BPE를 넘긴다. token·position embedding은 Day 7의 `GPTModel` 안에서 더한다.

**왜 필요한가**

- 모델이 푸는 문제는 "다음 token 맞히기"다. 정답은 텍스트 안에 이미 있으므로, 같은 수열을 한 칸 밀기만 하면 (입력, 정답) 쌍이 만들어진다.
- attention은 token의 순서를 모른다. 같은 token이 다른 위치에 있을 때 구분하려면 위치 정보를 입력에 더해야 한다.

**그림으로 보기**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/next-token-window-dark.png">
  <img src="images/next-token-window-light.png" alt="token IDs 10, 11, 12, 13, 14에서 max_length 3, stride 1로 만든 두 쌍. 시작 0은 input 10, 11, 12와 target 11, 12, 13. 시작 1은 input 11, 12, 13과 target 12, 13, 14" width="760">
</picture>

target의 각 칸은 같은 위치 input의 바로 다음 token이다. 그래서 길이 T짜리 한 쌍이 문제 T개가 된다(위치 0은 token 1개를 보고, 위치 2는 token 3개를 보고 맞힌다).

```mermaid
flowchart LR
    I["input IDs<br/>(2, 4)"] --> TE["token embedding<br/>ID번째 행을 꺼냄<br/>(2, 4, 8)"]
    P["position index<br/>0, 1, 2, 3"] --> PE["position embedding<br/>(4, 8)"]
    TE --> S["더하기<br/>(2, 4, 8)"]
    PE --> S
```

임베딩은 계산이 아니라 **가중치 행렬에서 행을 꺼내는 일**이다. position 벡터 `(4, 8)`은 broadcasting으로 batch의 모든 문장에 똑같이 더해진다.

**구현하며 판단한 것**

- **시작 위치의 끝은 `len(token_ids) - max_length`다.** target에 한 칸이 더 필요하므로 마지막 시작 위치에서도 `시작 + max_length` 위치의 token이 있어야 한다.

  ```python
  for i in range(0, len(token_ids) - max_length, stride):
      input_slice = token_ids[i : i + max_length]
      target_slice = token_ids[i + 1 : (i + max_length) + 1]
  ```

- **슬라이스는 새 리스트를 만든다.** 원본 `token_ids`는 바뀌지 않는다. 조각마다 `torch.tensor`로 바꿔 넣는다.
- **`stride`는 겹치는 정도를 정한다.** `stride = max_length`면 겹치지 않고, 작게 하면 쌍이 늘어나는 대신 겹친다.
- **Dataset과 DataLoader의 역할이 다르다.** Dataset은 쌍 하나를 꺼내 주고, DataLoader(제공 코드)가 그 쌍을 batch로 묶고 섞는다.
- **절대 위치 임베딩을 쓴다.** 위치 0, 1, 2…마다 학습되는 벡터가 하나씩 있다. 표의 행 수가 `context_length`라서 그보다 긴 입력은 넣을 수 없다(Day 7 생성에서 입력을 자르는 이유).

**검증 근거**

| 확인한 것 | 방법 | 결과 |
| --- | --- | --- |
| 단위 테스트 | `pytest tests/test_dataset.py` (셀 15) | 6 passed |
| 한 칸 차이 | 셀 16, `input[1:] == target[:-1]` | True |
| window 경계 | 셀 16, decode | `'최고의영화네요 자�'`: window가 한글의 byte 중간에서 끊겨 양 끝이 `�`로 보인다 |
| embedding shape | 셀 17 | token `(2, 4, 8)`, position `(4, 8)`, 합 `(2, 4, 8)` |
| 위치 구분 | 셀 17, token 7을 네 위치에 넣음 | 위치가 다르면 벡터가 같은가: False |

<sub>[↑ 1. 전체 흐름으로](#1-전체-흐름)</sub>

### 2.3 Attention (single-head, causal multi-head)

<a id="day4"></a>

#### Day 4 · single-head scaled dot-product attention

> **핵심 질문**: 한 token이 다른 token을 얼마나 참고할지를 어떤 계산으로 정하는가?<br/>
> 📖 교재 3.1\~3.4, 3.5.1 · <kbd>Day 4</kbd> · 💻 [`scaled_dot_product_attention`][c-sdpa] · 🧪 `test_attention_practice.py` 10 passed<br/>
> 교재와 다른 점: 교재의 클래스에서 score·mask·softmax·가중합 부분만 함수로 떼어 냈다. Day 5가 이 함수를 다시 쓴다.

**왜 필요한가**

임베딩 벡터에는 그 token 자신의 정보만 있다. attention은 문장 속 다른 token의 정보를 관련도만큼 섞어, 같은 token이라도 문맥에 따라 다른 벡터(context vector)가 되게 한다.

**그림으로 보기**

```mermaid
flowchart LR
    Q["queries<br/>(B, T, D)"] --> S["score = Q @ K 전치<br/>(B, T, T)"]
    K["keys<br/>(B, T, D)"] --> S
    S --> M["미래 칸을 -inf로<br/>(mask가 있을 때)"]
    M --> SC["sqrt(D)로 나눔"]
    SC --> W["softmax(dim=-1)<br/>weight (B, T, T)"]
    W --> DR["dropout<br/>(학습 중에만)"]
    DR --> C["weight @ V<br/>context_vec (B, T, D)"]
    V["values<br/>(B, T, D)"] --> C
    W --> R["반환하는 weight<br/>(dropout 전)"]
```

score 행렬의 칸 `(i, j)`는 query `i`와 key `j`의 점곱이다. 행은 query, 열은 key라서 softmax를 행 방향(`dim=-1`)으로 해야 "query 하나가 key들에게 나눠 주는 비율"의 합이 1이 된다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/sqrt-d-scaling-dark.png">
  <img src="images/sqrt-d-scaling-light.png" alt="D = 64에서 query 하나가 key 5개에 준 weight. sqrt(D)로 나누면 0.129, 0.102, 0.365, 0.117, 0.287로 퍼지고, 나누지 않으면 0, 0, 0.873, 0, 0.127로 한 칸에 쏠린다" width="760">
</picture>

점곱은 D개 항을 더한 값이라 D가 클수록 score의 편차가 커진다. 그대로 softmax에 넣으면 한 칸이 거의 다 가져간다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/mask-fill-dark.png">
  <img src="images/mask-fill-light.png" alt="score 2, 1, 미래 칸의 softmax. 미래 칸을 0으로 채우면 weight가 0.665, 0.245, 0.090으로 미래 token이 9%를 받고, -inf로 채우면 0.731, 0.269, 0이 된다" width="760">
</picture>

0은 "보지 마라"가 아니라 "보통 정도의 관련"이다. `exp(0) = 1`이라 weight를 받는다.

**구현하며 판단한 것**

- **`sqrt(D)`로 나눈다.** 나누지 않으면 softmax가 한 token에 몰려 gradient가 0에 가까워지고 query·key 가중치가 학습되지 않는다. 아래 보조 실험에서 D = 768일 때 gradient가 약 16배 작았다(0.0025 대 0.0397).

  | D | 나누지 않음: score 표준편차 / 최대 weight 평균 / gradient | `sqrt(D)`로 나눔 |
  | ---: | --- | --- |
  | 3 | 1.73 / 0.53 / 0.0330 | 1.00 / 0.39 / 0.0400 |
  | 64 | 8.02 / 0.89 / 0.0087 | 1.00 / 0.42 / 0.0391 |
  | 768 | 27.67 / 0.97 / 0.0025 | 1.00 / 0.42 / 0.0397 |

  <sub>보조 실험 E4: 무작위 query·key 1000쌍(token 6개, seed 0). gradient는 key 0이 받는 weight의 합을 score로 미분한 값의 평균 절댓값.</sub>

- **mask는 `-inf`로, softmax 전에 채운다.** softmax 뒤에 0으로 지우면 행의 합이 1이 아니게 된다(보조 실험 E2: score `[2, 1, 3]`에서 마지막 칸을 뒤늦게 지우면 남은 합이 0.335).
- **dropout은 값과 곱할 weight에만 적용한다.** 반환하는 weight는 dropout 전 값이다. dropout 후 값을 돌려주면 행의 합이 1이 아니고, mask로 가린 칸과 dropout으로 꺼진 칸을 구분할 수 없다.

  ```python
  attn_weights = torch.softmax(masked / keys.shape[-1]**0.5, dim=-1)
  context_vec = attn_weights @ values if dropout is None else dropout(attn_weights) @ values
  ```

- **축을 뒤에서부터 지정한다.** `transpose(-2, -1)`, `dim=-1`, `keys.shape[-1]`. Day 5에서 같은 함수에 4차원 `(B, H, T, D)`가 들어오기 때문이다.
- **causal mask는 대각선을 가리지 않는다.** 대각선까지 가리면 첫 token의 행이 전부 `-inf`가 되어 softmax 결과가 `nan`이 된다.

**검증 근거**

| 확인한 것 | 방법 | 결과 |
| --- | --- | --- |
| 손계산 (T = 3, D = 2) | 셀 20 | weight 1행 `[0.401, 0.198, 0.401]`, 모든 행의 합 1 |
| scaling 효과 | 셀 21, D = 64 | 위 그림의 수치 |
| 미래 token을 바꿔도 과거 출력이 같은가 | 셀 22, 위치 3\~4를 바꿈 | 과거(0\~2) 출력 동일: True |
| 단위 테스트 | `pytest tests/test_attention_practice.py` (셀 23) | 10 passed |

<a id="day5"></a>

#### Day 5 · causal multi-head attention

> **핵심 질문**: 여러 attention head가 서로 다른 관계를 학습하도록 계산을 어떻게 나누며, causal mask는 미래 정보 사용을 어떻게 막는가?<br/>
> 📖 교재 3.5.2\~3.5.3, 3.6 · <kbd>Day 5</kbd> · 💻 [`MultiHeadAttention.forward`][c-mha] · [mask buffer][c-mask] · 🧪 `test_attention.py` 12 passed<br/>
> 교재와 다른 점: forward 안에서 score·mask·softmax를 다시 쓰지 않고 Day 4 함수를 부른다. `causal_mask`, `return_attention_weights` 인자가 추가되어 있다.

**왜 필요한가**

head가 하나면 query마다 합이 1인 weight 분포가 하나뿐이라, 여러 관계가 한 번의 가중 평균에 섞인다. head를 H개로 나누면 차원의 총합(`d_out`)은 그대로인데 분포가 H개 생겨, head마다 다른 관계에 집중할 수 있다.

**그림으로 보기**

```mermaid
flowchart TD
    X["x<br/>(1, 5, 8)"] --> QKV["W_query<br/>W_key, W_value<br/>(1, 5, 8)"]
    QKV --> V1["view<br/>끝 축을 (H, D)로<br/>(1, 5, 2, 4)"]
    V1 --> T1["transpose(1, 2)<br/>head 축을 앞으로<br/>(1, 2, 5, 4)"]
    T1 --> ATT["Day 4 함수<br/>weight<br/>(1, 2, 5, 5)"]
    MASK["self.mask[:T, :T]<br/>(5, 5)"] --> ATT
    ATT --> T2["transpose(1, 2)<br/>(1, 5, 2, 4)"]
    T2 --> V2["contiguous<br/>view<br/>(1, 5, 8)"]
    V2 --> OUT["out_proj<br/>(1, 5, 8)"]
```

<sub>셀 26의 설정(`d_in = d_out = 8`, head 2개, T = 5)으로 따라간 shape. weight `(1, 2, 5, 5)`는 셀 26의 출력.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/head-split-dark.png">
  <img src="images/head-split-light.png" alt="(1, 3, 4) tensor를 head 2개로 나누는 두 방법. 곧바로 view(B, H, T, D)하면 head 0에 0 1, 2 3, 10 11이 들어가 token 0의 뒤 절반이 위치 1에 놓인다. view(B, T, H, D) 뒤 transpose하면 head 0에 0 1, 10 11, 20 21이 위치 순서대로 모인다" width="760">
</picture>

`view`는 메모리 순서대로 끊어 담기만 한다. 곧바로 `(B, H, T, D)`로 바꾸면 shape는 맞아서 오류가 나지 않는데 token이 섞인다. 마지막 축만 `(H, D)`로 쪼갠 뒤 `transpose`해야 한다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/attention-arcs-dark.png">
  <img src="images/attention-arcs-light.png" alt="causal mask를 켠 head 0에서 위치 3이 준 weight. 위치 0에 0.228, 위치 1에 0.232, 위치 2에 0.277, 자기 자신에 0.263, 미래인 위치 4에 0" width="760">
</picture>

위치 3은 자기와 앞쪽(0\~3)만 참고하고, 미래인 위치 4의 weight는 0이다. mask를 켜고 끈 전체 행렬은 [3. 검증 결과](#3-검증-결과)에 있다.

**구현하며 판단한 것**

- **`x`가 아니라 Q·K·V를 나눈다.** Linear 층이 token 벡터 전체를 보고 query를 만든 뒤에 잘라야 head가 입력 정보를 잃지 않는다. 셋을 같은 방법으로 나눠야 head마다 query 조각과 key 조각의 길이가 맞는다.
- **합칠 때 `contiguous()`가 필요하다.** `transpose`는 메모리를 옮기지 않고 읽는 순서만 바꾼다. `view`는 메모리 순서대로 읽으므로, 먼저 보이는 순서대로 다시 늘어놓아야 한다.

  ```python
  context_vec = context_vec.transpose(1, 2)
  context_vec = context_vec.contiguous().view(batch_size, token_count, self.d_out)
  context_vec = self.out_proj(context_vec)
  ```

- **`out_proj`가 head의 결과를 섞는다.** 이어 붙이기만 하면 head별 정보가 자기 칸에 따로 있다. `out_proj`는 출력의 각 칸을 모든 head의 칸으로 가중합해 하나의 표현으로 만든다.
- **Day 4 함수를 그대로 쓸 수 있다.** 행렬 곱·transpose·softmax가 마지막 두 축에서만 계산되고 앞의 `(B, H)`는 따로따로 처리되므로, head마다 for문을 돈 것과 같다.
- **mask는 buffer로 두고 `[:T, :T]`로 자른다.** 생성자에서 `context_length` 크기로 한 번 만들고, 실제 입력 길이에 맞춰 왼쪽 위를 잘라 쓴다. buffer는 학습되지 않지만 모델과 함께 device로 옮겨진다. `(T, T)` mask는 broadcasting으로 모든 문장과 head에 적용된다.
- **`causal_mask`가 꺼져 있으면 `None`을 넘긴다.** 자른 mask를 그대로 넘기면 여전히 미래가 가려진다.
- **dropout은 조건 없이 항상 넘긴다.** `nn.Dropout`이 `model.train()`·`model.eval()`에 따라 스스로 켜지고 꺼진다.

**검증 근거**

| 확인한 것 | 방법 | 결과 |
| --- | --- | --- |
| 단위 테스트 | `pytest tests/test_attention.py` (셀 25) | 12 passed |
| mask 적용 전·후 weight | 셀 26 | weight shape `(1, 2, 5, 5)`. mask를 켜면 대각선 위쪽이 모두 0 |
| 미래 token을 바꿔도 과거 출력이 같은가 | 셀 27, 길이 8에서 위치 5\~7을 바꿈 | 과거(0\~4) 출력 동일: True |
| transpose 뒤 view | 셀 28 | `is_contiguous: False`, view 오류, `contiguous()` 뒤 `(2, 4, 15)` |
| 곧바로 view하면 섞이는가 | 보조 실험 E3 | head 0 = `[0, 1], [2, 3], [10, 11]` (섞임) / 올바른 방법은 `[0, 1], [10, 11], [20, 21]`, 다시 합치면 원본과 같음: True |

<sub>[↑ 1. 전체 흐름으로](#1-전체-흐름)</sub>

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

<a id="day6"></a>

#### Day 6 · LayerNorm, FeedForward, TransformerBlock

> **핵심 질문**: attention 외에 왜 정규화, 비선형 변환, shortcut 연결이 필요한가?<br/>
> 📖 교재 4.1\~4.5 · <kbd>Day 6</kbd> · 💻 [`LayerNorm.forward`][c-ln] · [`FeedForward`][c-ff] · [`TransformerBlock.forward`][c-block] · 🧪 `test_model.py -k "LayerNorm or FeedForward or TransformerBlock"` 13 passed<br/>
> 교재와 다른 점: 없음. GELU는 교재 4.3의 tanh 근사식으로 제공된다.

**왜 필요한가**

- **LayerNorm**: 층을 지날 때마다 값의 크기가 들쭉날쭉하면 학습이 불안정하다. token 벡터 하나 안의 값들을 평균 0, 분산 1로 맞춘다.
- **FeedForward**: attention의 결과는 값 벡터의 가중 평균이라 선형 계산이다. 선형 계산은 여러 번 쌓아도 하나로 합쳐지므로, 사이에 비선형 함수(GELU)가 있어야 층을 쌓는 의미가 생긴다.
- **숏컷**: 층을 통과한 결과에 원래 입력을 그대로 더하는 연결이다. 없으면 역전파 때 층마다 미분값이 곱해져 입력 쪽 층의 gradient가 0에 가까워진다.

**그림으로 보기**

```mermaid
flowchart LR
    X["x<br/>(B, T, C)"] --> N1["norm1"]
    N1 --> ATT["att"]
    ATT --> D1["drop_shortcut"]
    D1 --> A1(("+"))
    X -- "숏컷" --> A1
    A1 --> N2["norm2"]
    N2 --> FF["ff: Linear 4배 → GELU → Linear"]
    FF --> D2["drop_shortcut"]
    D2 --> A2(("+"))
    A1 -- "숏컷" --> A2
    A2 --> O["출력<br/>(B, T, C)"]
```

LayerNorm은 숏컷 길이 아니라 attention·FeedForward로 들어가는 옆길 입구에만 있다(pre-LN). 입력과 출력의 shape가 같아서 블록을 N번 쌓을 수 있다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/shortcut-gradient-dark.png">
  <img src="images/shortcut-gradient-light.png" alt="5층 신경망의 층별 weight gradient. 숏컷이 없으면 입력 쪽부터 0.0002, 0.0001, 0.0007, 0.0014, 0.0050이고, 숏컷이 있으면 0.2217, 0.2069, 0.3290, 0.2666, 1.3259다" width="760">
</picture>

덧셈은 역전파에서 gradient를 그대로 복사해 양쪽으로 보낸다. 그래서 숏컷 길로는 gradient가 층을 거치지 않고 입력 쪽까지 전달된다. 숏컷이 없을 때 층 1의 gradient(0.0002)는 숏컷이 있을 때(0.2217)의 약 천분의 일이다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/gelu-relu-dark.png">
  <img src="images/gelu-relu-light.png" alt="GELU와 ReLU 곡선. x = -1에서 ReLU는 0, GELU는 -0.159이고, x = 1에서 GELU는 0.841이다" width="760">
</picture>

ReLU는 음수를 모두 0으로 만들지만, GELU는 0 근처에서 부드럽게 휘고 음수에서도 값이 조금 남는다.

**구현하며 판단한 것**

- **LayerNorm은 마지막 축(`dim=-1`)으로 정규화한다.** T 축으로 하면 앞쪽 token에 미래 token의 값이 섞여 causal mask의 의미가 깨지고, batch 축으로 하면 함께 들어온 다른 문장에 따라 결과가 달라진다.
- **`keepdim=True`가 필요하다.** 평균·분산을 `(B, T, 1)`로 남겨야 각 token의 칸에서 자기 평균이 빠진다. 분산은 `unbiased=False`(n으로 나눔)로 계산해 `nn.LayerNorm`과 맞춘다.

  ```python
  mean = x.mean(dim=-1, keepdim=True)
  var = x.var(dim=-1, keepdim=True, unbiased=False)
  ```

- **`scale`·`shift`는 길이가 `emb_dim`인 학습되는 parameter다.** 처음에는 1과 0이라 아무것도 바꾸지 않는다. 정규화가 모든 칸을 똑같이 맞춰 버리므로, 차원마다 필요한 폭과 중심을 학습으로 되찾게 한다.
- **FeedForward는 4배로 넓혔다가 원래 크기로 줄인다.** 넓힌 칸들이 여러 패턴을 감지하고, 다시 줄여야 숏컷으로 더할 수 있고 다음 블록에 넣을 수 있다. token마다 따로 계산하므로 token 사이의 정보는 섞지 않는다.
- **`shortcut`을 두 번 저장한다.** 두 번째 `shortcut`은 "입력 + attention 결과"다. 첫 번째 값을 다시 쓰면 블록 출력에서 attention 결과가 사라진다.

  ```python
  shortcut = x
  x = self.drop_shortcut(self.att(self.norm1(x)))
  x = x + shortcut
  ```

- **역전파는 따로 구현하지 않는다.** `x + shortcut`만 쓰면 PyTorch가 덧셈의 역전파를 자동으로 처리한다.
- **틀리기 쉬운 것: 값과 가중치.** LayerNorm이 정규화하는 것도, 숏컷이 더하는 것도 층을 지나가는 **값(벡터)** 이다. 층 안의 **가중치(parameter)** 가 아니다. gradient는 그 가중치를 얼마나 고칠지를 알려 주는 값이다.

**검증 근거**

| 확인한 것 | 방법 | 결과 |
| --- | --- | --- |
| 단위 테스트 | 셀 31 | 13 passed, 8 deselected |
| LayerNorm 출력 | 셀 32, 입력 평균 12.27, 8.36, 10.98, 6.03, 12.22, 12.09 | 출력 평균 0, 표준편차 1. `nn.LayerNorm`과 일치: True |
| token 사이 정보를 섞는 모듈 | 셀 33, 위치 0만 바꿈 | FeedForward는 위치 1\~3 출력 동일: True / attention은 False |
| 블록의 shape와 gradient | 셀 33 | shape 동일: True, 값 동일: False. grad norm `att.W_query.weight` 1.3542, `ff.layers.0.weight` 5.7125 |
| 숏컷 유무에 따른 gradient | 보조 실험 E5 (Linear + GELU 5층, seed 123) | 위 그림의 수치 |

<a id="day7"></a>

#### Day 7 · GPTModel, loss, generation

> **핵심 질문**: token ID는 어떻게 vocabulary logits가 되며 next-token loss는 어떻게 계산하는가?<br/>
> 📖 교재 4.6\~4.7, 5.1.1\~5.1.3, 5.2, 5.4 · <kbd>Day 7</kbd> · 💻 [`GPTModel.forward`][c-gpt] · [`generate_text_simple`][c-gen] · [`calc_loss_batch`][c-loss] · 🧪 `test_model.py` + `test_train.py` 28 passed<br/>
> 교재와 다른 점: 구조는 같다. 제공된 `train_model_simple`에 gradient clipping과 checkpoint 저장 인자가 추가되어 있다.

**왜 필요한가**

Day 2\~6의 부품을 한 줄로 이어야 "token ID가 들어가면 다음 token의 점수가 나오는" 모델이 된다. 그 점수(logits)를 정답과 비교하면 학습이고, 가장 큰 것을 골라 붙이면 생성이다.

**그림으로 보기**

```mermaid
flowchart TD
    IN["in_idx<br/>(2, 8)"] --> TE["tok_emb<br/>(2, 8, 64)"]
    AR["arange(T)<br/>같은 device"] --> PE["pos_emb<br/>(8, 64)"]
    TE --> ADD["더하기<br/>drop_emb<br/>(2, 8, 64)"]
    PE --> ADD
    ADD --> BLK["trf_blocks 2개<br/>(2, 8, 64)"]
    BLK --> FN["final_norm<br/>(2, 8, 64)"]
    FN --> LG["out_head<br/>logits (2, 8, 300)"]
    LG --> FL["학습: 전부 펼침<br/>logits (B·T, V)<br/>target (B·T)"]
    FL --> CE["cross_entropy<br/>loss 숫자 1개"]
    LG --> LAST["생성: 마지막 위치<br/>logits[:, -1, :]<br/>(B, V)"]
    LAST --> AM["softmax<br/>argmax<br/>다음 token (B, 1)"]
    AM --> CAT["입력 뒤에 붙임<br/>context로 자름<br/>처음부터 반복"]
```

<sub>shape는 셀 37의 trace(Smoke 설정, batch 2, 길이 8). 파라미터는 140,160개.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/last-position-dark.png">
  <img src="images/last-position-light.png" alt="prompt 이 영화는 = token 268, 260, 295, 272. 위치 0~2의 logits는 이미 입력에 있는 다음 token 260, 295, 272를 맞히고, 위치 3의 logits만 아직 없는 새 token을 맞힌다. 학습은 네 위치를 모두 쓰고 생성은 마지막 위치만 쓴다" width="760">
</picture>

logits는 위치마다 하나씩 나온다. 위치 `t`의 logits는 "위치 `t`까지 보고 맞힌 다음 token"의 점수다. 학습에서는 모든 위치가 문제이므로 전부 쓰고, 생성에서는 아직 없는 token을 맞히는 마지막 위치만 쓴다.

**구현하며 판단한 것**

- **position index를 입력과 같은 device에 만든다.** `torch.arange(T, device=in_idx.device)`. position 벡터 `(T, C)`는 broadcasting으로 `(B, T, C)`에 더해진다.

  ```python
  x = self.tok_emb(in_idx) + self.pos_emb(torch.arange(in_idx.shape[-1], device=in_idx.device))
  ```

- **`forward`는 logits만 돌려준다.** logits는 softmax 전의 점수이고 확률이 아니다. loss는 `calc_loss_batch`에서 계산한다.
- **`cross_entropy`에 넣기 전에 펼친다.** `F.cross_entropy`는 `(N, C)`와 `(N,)`을 받으므로 logits는 `flatten(0, 1)`로 `(B·T, V)`, target은 `flatten()`으로 `(B·T)`가 된다. softmax는 `cross_entropy` 안에서 계산되므로 따로 하지 않는다.

  ```python
  loss = torch.nn.functional.cross_entropy(
      logits.flatten(0, 1), target_batch.flatten()
  )
  ```

- **학습 전 loss는 `ln(vocab_size)` 근처여야 한다.** 아무것도 모르는 모델이 V개 token에 같은 확률 `1/V`를 주면 loss가 `-ln(1/V) = ln(V)`다. 이 값에서 크게 벗어나면 초기화나 loss 계산이 잘못된 것이다.
- **생성할 때 입력을 `context_size`로 자른다.** `pos_emb`의 행이 `context_length`개뿐이라 더 긴 입력은 넣을 수 없다. 보조 실험 E8에서 길이 33을 그대로 넣으면 `IndexError: index out of range in self`가 났고, 자르면 `(1, 32, 300)`이 나왔다.

  ```python
  idx_cut = idx[:, -context_size:]
  next_token_logits = logits[:, -1, :]
  vocab_idx_next = torch.argmax(next_token_probs, dim=-1, keepdim=True)
  ```

- **`keepdim=True`로 `(B, 1)`을 유지한다.** 그래야 `torch.cat(..., dim=1)`로 수열 뒤에 붙일 수 있다.
- **생성은 `torch.no_grad()` 안에서 한다.** 가중치를 고치지 않으므로 gradient를 기록할 필요가 없다.
- **greedy는 softmax 없이도 같은 token을 고른다.** softmax는 크기 순서를 바꾸지 않는다. 교재 4.7처럼 확률로 바꾼 뒤 가장 큰 것을 골랐다.

**검증 근거**

| 확인한 것 | 방법 | 결과 |
| --- | --- | --- |
| 단위 테스트 | `pytest tests/test_model.py tests/test_train.py` (셀 36) | 28 passed |
| shape 흐름 | 셀 37 | `(2, 8)` → `(2, 8, 64)` → logits `(2, 8, 300)`, 파라미터 140,160 |
| 초기 loss, tiny-batch overfit | 셀 38, 39 | [3. 검증 결과](#3-검증-결과) |
| Smoke 학습, greedy 생성 | 셀 40, 41 | [4. 규모별 실행](#4-규모별-실행) |
| 마지막 위치 logits | 보조 실험 E8, prompt "이 영화는" | prompt `(1, 4)` → logits `(1, 4, 300)` → 마지막 위치 `(1, 300)` |

<sub>[↑ 1. 전체 흐름으로](#1-전체-흐름)</sub>

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

> **핵심 질문**: 다음 token을 예측하는 backbone을 문장 분류에 어떻게 재사용하는가?<br/>
> 📖 교재 6.1\~6.3, 6.5\~6.7 · <kbd>Day 8</kbd>

🚧 구현 전이다. `tests/test_finetune.py`는 아직 통과하지 못한다.

<!-- TODO: Day 8 구현 후 작성 (out_head 교체, 동결 범위, 마지막 non-pad 위치를 고르는 이유, 검증 근거) -->

<sub>[↑ 1. 전체 흐름으로](#1-전체-흐름)</sub>

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):

  | 범위 | 명령 | 결과 | 출처 |
  | --- | --- | --- | --- |
  | Day 2 | `pytest tests/test_bpe.py` | 17 passed | 노트북 셀 10 |
  | Day 3 | `pytest tests/test_dataset.py` | 6 passed | 셀 15 |
  | Day 4 | `pytest tests/test_attention_practice.py` | 10 passed | 셀 23 |
  | Day 5 | `pytest tests/test_attention.py` | 12 passed | 셀 25 |
  | Day 6\~7 | `pytest tests/test_model.py tests/test_train.py` | 28 passed | 셀 36 |
  | **Day 2\~7 합계** | | **73 passed** | |
  | 전체 | `python tools/selfcheck.py --all` | 77 passed, 7 failed | 같은 커밋을 Linux에서 다시 실행한 결과 |

  실패한 7개는 모두 Day 8의 `tests/test_finetune.py`다(구현 전). 노트북의 `selfcheck` 셀은 인코딩 오류로 출력을 보지 못했다([5. 오류와 해결](#5-오류와-해결)).

  <!-- TODO: 내 컴퓨터 터미널에서 `python tools/selfcheck.py --all`을 실행한 결과로 위 마지막 줄을 확인 -->

- 초기 loss와 `ln(vocab_size)` 비교: **5.861** vs **5.704** (`ln(300)`, 셀 38)

  무작위 token `(4, 16)`으로 계산했다. 초기 가중치가 만든 logits가 완전히 고르지는 않아서 기준값보다 조금 크다.

- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/causal-mask-weights-dark.png">
    <img src="images/causal-mask-weights-light.png" alt="MultiHeadAttention head 0의 attention weight 5 × 5. causal_mask=True에서는 대각선 위쪽이 모두 0이고 query 위치 1의 행은 0.43, 0.57, 0, 0, 0이다. causal_mask=False에서는 같은 행이 0.17, 0.23, 0.22, 0.21, 0.16으로 미래 위치도 weight를 받는다" width="760">
  </picture>

  | 확인한 것 | 방법 | 결과 |
  | --- | --- | --- |
  | mask를 켜면 미래 칸이 0인가 | 셀 26, head 0의 weight | 대각선 위쪽이 모두 0, 각 행의 합 1 |
  | mask를 끄면 미래를 보는가 | 셀 26 | 위치 0이 위치 1\~4에 0.249, 0.189, 0.214, 0.155를 줌 |
  | 미래 token을 바꿔도 과거 출력이 같은가 (Day 4 함수) | 셀 22, 위치 3\~4를 바꿈 | 과거(0\~2) 출력 동일: True |
  | 미래 token을 바꿔도 과거 출력이 같은가 (`MultiHeadAttention`) | 셀 27, 위치 5\~7을 바꿈 | 과거(0\~4) 출력 동일: True |

  마지막 행(위치 4)은 mask를 켜도 끄도 같다(0.151, 0.234, 0.270, 0.231, 0.114). 마지막 위치에는 가릴 미래가 없기 때문이다.

- tiny-batch overfit: 초기 loss **5.718** -> 최종 loss **0.0030** (**200** step)

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/tiny-batch-overfit-dark.png">
    <img src="images/tiny-batch-overfit-light.png" alt="batch 2 × 길이 8 하나를 200 step 반복한 loss. step 0에서 5.718, step 50에서 0.0134, 최종 0.0030. 기준선 ln 300 = 5.704" width="760">
  </picture>

  batch 2 × 길이 8 하나를 AdamW(lr 3e-3)로 반복했다(셀 39, seed 0). 50 step마다 기록한 값은 5.7183, 0.0134, 0.0063, 0.0041이다. 이 실험은 좋은 모델을 만드는 것이 아니라, token shift에서 loss까지의 계산과 gradient가 끊기지 않고 이어졌는지 확인하는 디버깅 절차다. 일반화 성능은 알려 주지 않는다.

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 1 epoch 끝까지 (5천 자, 270 sample, batch 4) | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | <!-- TODO --> | <!-- TODO --> | 아직 실행하지 않음 | | |
| Basic | 3000 | 128 | <!-- TODO --> | <!-- TODO --> | 아직 실행하지 않음 | | |

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 CPU (Windows, python 3.12.16, torch 2.15.0+cpu, 셀 3)
- loss curve: (이미지 첨부)

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/smoke-loss-dark.png">
    <img src="images/smoke-loss-light.png" alt="Smoke 1 epoch의 loss. train은 step 0에서 5.750, step 60에서 4.556. validation은 5.802에서 4.434. 기준선 ln 300 = 5.704" width="760">
  </picture>

  20 step마다 평가한 값이다(셀 40, lr 1e-3, weight decay 0.1, grad clip 1.0, seed 42).

  | step | 0 | 20 | 40 | 60 |
  | --- | ---: | ---: | ---: | ---: |
  | train loss | 5.750 | 4.825 | 4.483 | 4.556 |
  | validation loss | 5.802 | 4.879 | 4.498 | 4.434 |

  두 loss 모두 `ln(300)` 근처에서 출발해 함께 내려갔다. train loss가 step 40에서 60 사이에 조금 오른 것은 batch 3개(`eval_iter` 3)로만 평가한 값이라 흔들림이 크기 때문으로 본다.

- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):

  | 항목 | 값 |
  | --- | --- |
  | 규모 | Smoke (1 epoch 학습 직후) |
  | prompt | `이 영화는` (token 4개: 268, 260, 295, 272) |
  | 생성 방식 | greedy (`generate_text_simple`, `max_new_tokens` 40, `context_size` 32) |
  | 결과 | 길이 4 → 44. `이 영화는� �������� ��� ������ …` (셀 41) |

  길이가 44까지 늘어난 것으로 context window(32)를 넘어도 입력을 잘라 가며 이어 붙인다는 것을 확인했다. 출력의 `�`는 생성된 token들의 bytes가 올바른 UTF-8 글자를 이루지 못했다는 뜻이다. 한글은 한 글자가 3 byte인데 Smoke vocabulary(merge 40개)에는 글자 하나를 온전히 담은 token이 적다. 조각들이 글자 경계에 맞게 이어져야 글자가 되는데, 67 step만 학습한 모델은 아직 그렇게 잇지 못한다.

- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch): 🚧 Day 8 구현 전 <!-- TODO -->
- 감성 분류 loss, 관찰 정확도, 예측 예시: 🚧 Day 8 구현 전 <!-- TODO -->

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `IndexError: list index out of range` (`merge_pair` 첫 버전) | `merge_pair([7], (1, 2), 99)` | 마지막 원소에서 `ids[ids_idx + 1]`을 읽음. 불변조건: 쌍을 비교하려면 다음 원소가 있어야 한다 | 끝 확인이 쌍 비교보다 뒤에 있었다 | 끝 확인을 앞으로 옮김([코드][c-merge]). `[7]` → `[7]`, `[]` → `[]`(보조 실험 E7), `test_bpe.py` 17 passed |
| `train`의 merge 순서가 손계산과 다름 <!-- TODO: 당시 테스트 실패 메시지 --> | `BPETokenizer(vocab_size=300).train("aaabdaaabac")` | 기대 merges `[(101, 101), (101, 102), (260, 261)]`. 불변조건: 동률이면 작은 ID, 새 ID = 현재 사전 크기, 새 token = 두 bytes를 이은 값 | ① for문이 끝난 뒤 반복 변수에 남은 마지막 key를 병합 ② 새 ID에 `self.vocab_size`, `len(ids)`를 씀 ③ 두 ID의 합을 token으로 등록 ④ `>`만 써서 동률일 때 먼저 나온 쌍을 고름 | 최대 빈도와 그 쌍을 함께 기억하고, `len(self.id_to_token)`, bytes `+`, 동률 조건을 넣음([코드][c-train]). 셀 9 출력이 손계산과 일치, 17 passed |
| `NotImplementedError` (구현했는데도 테스트 실패) | `pytest tests/test_bpe.py` | pytest가 읽은 `src/bpe.py`에 `raise NotImplementedError`가 남아 있었다 | 고친 내용이 pytest가 읽는 파일에 반영되지 않았다 <!-- TODO: 저장을 안 했는지, 다른 폴더의 파일을 고쳤는지 확인 --> | 이후 17 passed |
| `UnicodeDecodeError: 'cp949' codec can't decode byte 0xe2 in position 72` (노트북의 `selfcheck(N)` 셀 전부) | 노트북에서 `selfcheck(2)` | 출력이 비어 selfcheck 결과를 볼 수 없다. Day 8 셀에서는 같은 이유로 `r.stdout`이 `None`이 되어 `TypeError: 'NoneType' object is not subscriptable` | (추정) 노트북 helper가 `subprocess.run(..., text=True)`로 결과를 Windows 기본 인코딩(cp949)으로 읽는데, selfcheck 머리줄 `Day N — 제목`의 `—`는 UTF-8에서 `e2 80 94`다. 근거: 오류가 난 위치 72는 `=` 64개 + 줄바꿈 2 byte + `Day 2 ` 6 byte 바로 다음이다 | <!-- TODO: helper에 encoding="utf-8"을 지정하거나 터미널에서 실행해 확인 --> |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 『밑바닥부터 만들면서 배우는 LLM』 | Day별 범위(1장, 2.1\~2.8, 3.1\~3.6, 4.1\~4.7, 5.1\~5.2, 5.4). 그림 2-13, 2-16, 2-17, 3-8, 3-14, 4-17 | | 노트북의 작은 tensor 실험 |
| HINTS.md | <!-- TODO: 사용한 Day와 힌트 단계 --> | | |
| 동료 | <!-- TODO: 팀 코어타임에서 참고한 내용 --> | | |
| AI (Claude) | 개념 질문: LLM 구조, BPE, 슬라이딩 윈도, 임베딩, attention의 query·key·value, `sqrt(D)`, mask, multi-head, LayerNorm, 숏컷, logits | 교재의 해당 절을 먼저 읽음 | 핵심 질문에 내 말로 답한 뒤 틀린 부분을 다시 설명. 노트북 실험으로 확인(셀 20\~22, 26\~28, 32\~33) |
| AI (Claude) | 내가 쓴 `merge_pair`, `train` 코드가 실패한 이유. 정답 코드가 아니라 원인과 힌트만 요청 | 직접 구현하고 pytest 실행 | 고친 뒤 `test_bpe.py` 17 passed, 셀 9가 손계산과 일치 |
| AI (Claude) | Day 4 구현 코드 리뷰(dropout을 적용하는 위치), Day 5 mask를 넘기는 방법 | 직접 구현 | `test_attention_practice.py` 10 passed, `test_attention.py` 12 passed |
| AI (Claude) | Day 5 실험용 스크립트 `day5_step4_lab.py`(빈칸 6개)를 받아 view·transpose·contiguous를 실험 | | <!-- TODO: 빈칸을 채워 실행한 결과 --> |
| AI (Claude) | 이 보고서의 초안 문장, Mermaid 그림, PNG 그림 13종(`images/make_figs.py`), 보조 실험(`images/experiments.py`), Linux에서 다시 실행한 `selfcheck --all` 결과 | 대화에서 내가 답한 내용과 저장소 코드·노트북 출력을 재료로 줌 | <!-- TODO: 읽고 고친 부분, 수치를 노트북과 대조한 방법 --> |

---

## 7. 회고

<!-- TODO: 본인의 말로 작성 -->

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:

[repo-sha]: https://github.com/Jungle-week14-team4/gpt-lab/tree/f30406f6c5a06d5ffebdedde7b4aabdfbc604d57
[nb]: https://github.com/Jungle-week14-team4/gpt-lab/blob/f30406f6c5a06d5ffebdedde7b4aabdfbc604d57/gpt-lab.ipynb
[c-pair]: https://github.com/Jungle-week14-team4/gpt-lab/blob/f30406f6c5a06d5ffebdedde7b4aabdfbc604d57/src/bpe.py#L33-L47
[c-merge]: https://github.com/Jungle-week14-team4/gpt-lab/blob/f30406f6c5a06d5ffebdedde7b4aabdfbc604d57/src/bpe.py#L65-L80
[c-train]: https://github.com/Jungle-week14-team4/gpt-lab/blob/f30406f6c5a06d5ffebdedde7b4aabdfbc604d57/src/bpe.py#L131-L155
[c-dataset]: https://github.com/Jungle-week14-team4/gpt-lab/blob/f30406f6c5a06d5ffebdedde7b4aabdfbc604d57/src/dataset.py#L33-L38
[c-sdpa]: https://github.com/Jungle-week14-team4/gpt-lab/blob/f30406f6c5a06d5ffebdedde7b4aabdfbc604d57/src/attention_practice.py#L44-L55
[c-mha]: https://github.com/Jungle-week14-team4/gpt-lab/blob/f30406f6c5a06d5ffebdedde7b4aabdfbc604d57/src/attention.py#L68-L94
[c-mask]: https://github.com/Jungle-week14-team4/gpt-lab/blob/f30406f6c5a06d5ffebdedde7b4aabdfbc604d57/src/attention.py#L33-L34
[c-ln]: https://github.com/Jungle-week14-team4/gpt-lab/blob/f30406f6c5a06d5ffebdedde7b4aabdfbc604d57/src/model.py#L42-L46
[c-ff]: https://github.com/Jungle-week14-team4/gpt-lab/blob/f30406f6c5a06d5ffebdedde7b4aabdfbc604d57/src/model.py#L68-L72
[c-block]: https://github.com/Jungle-week14-team4/gpt-lab/blob/f30406f6c5a06d5ffebdedde7b4aabdfbc604d57/src/model.py#L102-L110
[c-gpt]: https://github.com/Jungle-week14-team4/gpt-lab/blob/f30406f6c5a06d5ffebdedde7b4aabdfbc604d57/src/model.py#L138-L144
[c-gen]: https://github.com/Jungle-week14-team4/gpt-lab/blob/f30406f6c5a06d5ffebdedde7b4aabdfbc604d57/src/model.py#L164-L174
[c-loss]: https://github.com/Jungle-week14-team4/gpt-lab/blob/f30406f6c5a06d5ffebdedde7b4aabdfbc604d57/src/train.py#L45-L50
