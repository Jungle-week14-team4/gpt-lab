# mini GPT LLM 구현 — 발표 자료

> Week14-15 「AI 이해하기」 두 번째 과제 · 류선우
>
> **과제 목표**: PyTorch 기본 모듈로 작은 GPT를 구현하고 **각 구성 요소가 왜 필요한지** 설명한다. 생성 품질이나 분류 정확도를 겨루는 과제가 아니다.
>
> <sub>코드 기준: branch `RyuSunwoo/mini_GPT_LLM`, 커밋 [`750fe93`][repo-sha] · 실행 결과 기준: 커밋 `fdde738`의 [`gpt-lab.ipynb`][nb] 셀 출력. 두 커밋의 `src/`는 같다.</sub>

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

**목차**

| 절 | 내용 |
| --- | --- |
| [0](#s0) | 반·팀원과 진행 방식 |
| [1](#s1) | 8일 진행 순서 |
| [2](#s2) | 핵심 구현: [Day 2](#day2) · [Day 3](#day3) · [Day 4](#day4) · [Day 5](#day5) · [Day 6](#day6) · [Day 7](#day7) · [Day 8](#day8) |
| [3](#s3) | 검증 결과 |
| [4](#s4) | 규모별 실행 |
| [5](#s5) | 번외: 실행 환경 비교 · Basic 10 epoch |
| [6](#s6) | 참고와 AI 사용 |

---

<a id="s0"></a>

# 0. 반·팀원과 진행 방식

| 반 | 팀명 | 팀원 |
|---|---|:---:|
| 302 | 4팀 | 류선우 |
| 302 | 4팀 | 이서연 |
| 302 | 4팀 | 조성준 |

**구현·리뷰 방식** (세 명 모두 같은 방식): 각자 자기 branch에서 Day 2\~8의 TODO를 직접 구현하고, 코어타임(21시\~22시)에 공부한 개념을 공유하면서 서로의 코드를 리뷰했다.

**개인 학습 방식**: Day마다 같은 순서로 진행했다.

```mermaid
flowchart LR
    A["교재 읽기"] --> B["개념 질문"]
    B --> C["직접 구현"]
    C --> D["테스트"]
    D --> E["탑-다운 복습"]
    E --> F["보고서 반영"]
    classDef default fill:transparent,stroke:#257de0,stroke-width:1.5px
```

<kbd>[다음: Day 2 ▶](#day2)</kbd>

**탑-다운 복습**: 핵심 질문에 내 말로 먼저 답한다 → 꼬리 질문과 작은 실험으로 틀린 부분을 고친다 → 한 문단으로 정리한다.

---

<a id="s1"></a>

# 1. 8일 진행 순서

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/overview-flow-dark.png">
  <img src="images/overview-flow-light.png" alt="전체 흐름. 텍스트가 BPE tokenizer(Day 2)와 GPTDatasetV1(Day 3)을 거쳐 input과 target이 되고, Embedding(Day 3)과 TransformerBlock(Day 4~6)을 지나 out_head에서 logits (B, T, V)가 된다(Day 7). logits는 cross entropy loss, greedy 생성(Day 7), 분류 head(Day 8) 세 곳에 쓰인다" width="100%">
</picture>

모델이 배우는 일은 **"지금까지의 token을 보고 다음 token 맞히기"** 하나다.

- **왼쪽 열**: 텍스트를 입력과 정답으로 바꾼다.

- **가운데 열**: 입력에서 점수(logits)를 만든다.

- **오른쪽 열**: logits를 loss, 생성, 분류 세 곳에 쓴다.

| Day | 주제 | 왜 필요한가 | 직접 구현한 것 | 테스트 |
| ---: | --- | --- | --- | --- |
| 1 | LLM과 GPT 기본 개념 | 부품이 전체에서 맡는 역할을 먼저 본다 | (코드 없음) | |
| [2](#day2) | byte-level BPE | 텍스트를 유한한 token ID로 바꾼다 | `get_pair_counts`, `merge_pair`, `train` | 17 passed |
| [3](#day3) | Dataset·Embedding | (입력, 정답) 쌍과 위치 정보를 만든다 | `GPTDatasetV1` | 6 passed |
| [4](#day4) | single-head attention | 다른 token의 정보를 섞어 문맥을 만든다 | `scaled_dot_product_attention` | 10 passed |
| [5](#day5) | causal multi-head attention | 여러 관계를 보고, 미래(정답)를 가린다 | `MultiHeadAttention.forward` | 12 passed |
| [6](#day6) | LayerNorm, FeedForward, Block | 블록을 여러 번 쌓아도 학습되게 한다 | `LayerNorm.forward`, `FeedForward`, `TransformerBlock.forward` | 13 passed |
| [7](#day7) | GPTModel, loss, 생성 | 부품을 이어 logits를 만들어 학습하고 생성한다 | `GPTModel.forward`, `generate_text_simple`, `calc_loss_batch` | 28 passed (Day 6 포함) |
| [8](#day8) | 감성 분류 head | 맨 끝만 바꿔 backbone을 문장 분류에 다시 쓴다 | `prepare_for_classification`, `last_token_logits` | 11 passed |

<details>
<summary>교재 범위와 커밋</summary>

| Day | 교재 | 커밋 |
| ---: | --- | --- |
| 1 | 1장 | |
| 2 | 2.1\~2.5 | `c79c5de` · 12-02 |
| 3 | 2.6\~2.8 | `2372328` · 12-04 |
| 4 | 3.1\~3.4, 3.5.1 | `355822c` · 12-05 |
| 5 | 3.5.2\~3.5.3, 3.6 | `355822c` · 12-05 |
| 6 | 4.1\~4.5 | `d50e134` · 12-06 |
| 7 | 4.6\~4.7, 5.1, 5.2, 5.4 | `2c4de41` · 12-07 |
| 8 | 6.1\~6.3, 6.5\~6.7 | `750fe93` · 12-08 |

</details>

---

<a id="s2"></a>

# 2. 핵심 구현

<a id="day2"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="images/day-bar-dark.png"><img src="images/day-bar-light.png" alt="" height="28" align="absmiddle"></picture> Day 2 · byte-level BPE

> **핵심 질문**: 문자열을 왜 그대로 모델에 넣을 수 없으며, BPE는 무엇을 학습하는가?
>
> **구현한 부분**: `get_pair_counts`, `merge_pair`, `train`의 병합 루프
>
> **필요한 이유**: 모델은 숫자만 받고, 임베딩 표와 출력 층의 크기는 vocabulary 크기로 고정된다. 그래서 텍스트를 **유한한 token ID**로 바꿔야 한다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/where-day2-dark.png">
  <img src="images/where-day2-light.png" alt="GPT 모델 구조에서 Day 2가 구현한 곳. 텍스트 → 토큰화 → 입력·정답 쌍 → 임베딩 → 블록 × N → 최종 정규화 → 출력 층 → loss · 생성 흐름에서 토큰화(BPETokenizer) 상자가 강조돼 있다. 아래 줄은 BPETokenizer.train의 예시로, aaabdaaabac의 byte 11개가 3번 병합돼 token 5개 aaab, d, aaab, a, c(262, 104, 262, 101, 103)가 된다. 병합 순서는 260 = aa, 261 = ab, 262 = aaab다" width="100%">
</picture>

<kbd>[🧪 테스트 결과로 ▼](#test2)</kbd>

<br/>

### 📖 개념 정리

- **byte에서 시작**해서 모르는 단어가 없다. 자주 붙어 나오는 쌍을 합쳐 더 긴 token을 만든다.

- BPE가 학습하는 것은 **병합 순서(`merges`)와 사전**이다. 신경망 학습이 아니라 빈도를 세어 고르는 탐욕 알고리즘이라 loss와 역전파가 없다.

- 한글 한 글자는 3 byte(UTF-8)라서 token 하나가 **글자의 일부**일 수 있다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/hangul-bytes-dark.png">
  <img src="images/hangul-bytes-light.png" alt="한글을 Smoke vocabulary로 encode한 결과. 한은 byte 3개가 token 296 하나로 합쳐지고, 글은 byte token 238, 188, 132 세 개로 남는다" width="100%">
</picture>

<br/>

### 💻 구현한 코드

<kbd>📄 [src/bpe.py L131-155][c-train]</kbd> <kbd>[`get_pair_counts`][c-pair]</kbd> <kbd>[`merge_pair`][c-merge]</kbd>

<details>
<summary>핵심 코드와 설명 보기</summary>

```python
if token_pair[pair] > biggest_pair_count or (token_pair[pair] == biggest_pair_count and pair < biggest_pair):
    biggest_pair_count = token_pair[pair]
    biggest_pair = pair
```

```python
new_id = len(self.id_to_token)
new_token = self.id_to_token[biggest_pair[0]] + self.id_to_token[biggest_pair[1]]
```

<sub>`train`의 병합 루프에서 핵심 줄만 옮겼다.</sub>

- **동률이면 ID가 작은 쌍**을 고른다. `>`만 쓰면 아래 손계산의 병합 2가 달라진다.

- **새 ID는 현재 사전 크기**, **새 token은 두 token의 bytes를 이은 값**이다(ID의 합이 아니다).

**세부 내용**

- 셀 때는 겹쳐도 세고(`[5, 5, 5]` → 2회), 합칠 때는 겹치지 않게 바꾼다(`[99, 5]`).

- `merge_pair`는 원본을 바꾸지 않고 **새 리스트**를 돌려준다. 끝 확인을 쌍 비교보다 앞에 둬서 `[7]` 입력의 `IndexError`를 막는다.

- token 하나가 글자의 일부일 수 있어서 decode는 bytes를 모두 이어 붙인 뒤 **한 번만** 한다.

</details>

<a id="test2"></a>

<br/>

### 🧪 테스트 결과 - 테스트 케이스: `test_merges_match_hand_calculation`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/bpe-merge-dark.png">
  <img src="images/bpe-merge-light.png" alt="aaabdaaabac를 병합하는 과정. 병합 1에서 (a, a) 4회로 260 = aa, 병합 2에서 2회 동률이라 ID가 작은 (a, b)로 261 = ab, 병합 3에서 262 = aaab. encode 결과는 262, 104, 262, 101, 103" width="100%">
</picture>

<kbd>[다음: Day 3 ▶](#day3)</kbd>

병합 2의 동률(2회)에서 ID가 작은 `(a, b)`를 골라야 손계산과 같아진다.

`pytest tests/test_bpe.py`: **17 passed** (셀 10)

<details>
<summary>나머지 확인 항목</summary>

| 확인한 것 | 결과 |
| --- | --- |
| `"aaabdaaabac"` 학습 (셀 9) | merges `[(101, 101), (101, 102), (260, 261)]`, encode `[262, 104, 262, 101, 103]`. 손계산과 같음 |
| 병합 2에서 동률인 쌍 | `(260, a)`와 `(a, b)`가 2회씩 |
| Smoke vocabulary 학습 (셀 11) | 어휘 300개, merge 40개, round-trip OK |
| `"한글"` encode (셀 12) | `[296, 238, 188, 132]` |

</details>

<sub>[↑ 진행 순서로](#s1)</sub>

<br/>

<a id="day3"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="images/day-bar-dark.png"><img src="images/day-bar-light.png" alt="" height="28" align="absmiddle"></picture> Day 3 · Dataset·Embedding

> **핵심 질문**: input과 target은 왜 한 칸 차이며, 같은 token의 위치는 어떻게 표현하는가?
>
> **구현한 부분**: `GPTDatasetV1`의 슬라이딩 윈도
>
> **필요한 이유**: 다음 token 맞히기를 학습하려면 (입력, 정답) 쌍이 있어야 한다. attention은 순서를 모르므로 위치 정보도 더해 줘야 한다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/where-day3-dark.png">
  <img src="images/where-day3-light.png" alt="GPT 모델 구조에서 Day 3이 구현한 곳. 텍스트 → 토큰화 → 입력·정답 쌍 → 임베딩 → 블록 × N → 최종 정규화 → 출력 층 → loss · 생성 흐름에서 입력·정답 쌍(GPTDatasetV1) 상자가 강조돼 있고, 임베딩 상자는 관련된 부분으로 옅게 칠해져 있다. 아래 줄은 슬라이딩 윈도의 예시로, token IDs 10, 11, 12, 13, 14를 max_length 3, stride 1로 자르면 시작 0은 input 10, 11, 12와 target 11, 12, 13, 시작 1은 input 11, 12, 13과 target 12, 13, 14가 된다" width="100%">
</picture>

<kbd>[🧪 테스트 결과로 ▼](#test3)</kbd>

<br/>

### 📖 개념 정리

- 같은 수열을 **한 칸 밀면** (입력, 정답) 쌍이 된다. 사람이 붙인 정답이 필요 없다(자기 지도 학습).

- 길이 T짜리 한 쌍이 **문제 T개**다.

- **token 임베딩(무엇인가) + 위치 임베딩(몇 번째인가) = 입력 임베딩**이다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/next-token-window-dark.png">
  <img src="images/next-token-window-light.png" alt="token IDs 10, 11, 12, 13, 14에서 max_length 3, stride 1로 만든 두 쌍. 시작 0은 input 10, 11, 12와 target 11, 12, 13. 시작 1은 input 11, 12, 13과 target 12, 13, 14" width="100%">
</picture>

<br/>

### 💻 구현한 코드

<kbd>📄 [src/dataset.py L33-38][c-dataset]</kbd>

<details>
<summary>핵심 코드와 설명 보기</summary>

```python
for i in range(0, len(token_ids) - max_length, stride):
    input_slice = token_ids[i : i + max_length]
    target_slice = token_ids[i + 1 : (i + max_length) + 1]
```

- 시작 위치는 `len(token_ids) - max_length` **앞에서 끊는다**. target이 한 칸 뒤라서 token이 하나 더 필요하다.

**세부 내용**

- `stride`는 이웃한 쌍이 겹치는 정도를 정한다.

- Dataset은 쌍 하나를 꺼내 주고, DataLoader가 그 쌍을 batch로 묶고 섞는다.

- 임베딩은 계산이 아니라 가중치 표에서 **행을 꺼내는 일**이다. 절대 위치 임베딩이라 표의 행 수(`context_length`)보다 긴 입력은 넣을 수 없다.

</details>

<a id="test3"></a>

<br/>

### 🧪 테스트 결과 - 테스트 케이스: `test_number_of_samples`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/test-day3-dark.png">
  <img src="images/test-day3-light.png" alt="test_number_of_samples. token ID 0부터 32까지 33개를 max_length 8, stride 8로 자른다. 샘플 0은 input 0부터 7과 target 1부터 8, 샘플 1은 input 8부터 15와 target 9부터 16, 샘플 2는 input 16부터 23과 target 17부터 24, 샘플 3은 input 24부터 31과 target 25부터 32이다. 샘플은 4개이고 마지막 target은 32에서 끝난다." width="100%">
</picture>

<kbd>[다음: Day 4 ▶](#day4)</kbd>

token 33개를 `max_length` 8, `stride` 8로 자르면 샘플이 정확히 4개여야 한다(보조 실험 E12).

`pytest tests/test_dataset.py`: **6 passed** (셀 15)

<details>
<summary>나머지 확인 항목</summary>

| 확인한 것 | 결과 |
| --- | --- |
| 마지막 샘플 (E12) | target이 token 32까지 쓴다. 시작 위치 32에서는 샘플을 만들지 못한다 |
| `input[1:] == target[:-1]` (셀 16) | True |
| embedding shape (셀 17) | token `(2, 4, 8)` + position `(4, 8)` = `(2, 4, 8)` |
| 같은 token을 다른 위치에 넣으면 벡터가 같은가 (셀 17) | False |

</details>

<sub>[↑ 진행 순서로](#s1)</sub>

<br/>

<a id="day4"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="images/day-bar-dark.png"><img src="images/day-bar-light.png" alt="" height="28" align="absmiddle"></picture> Day 4 · single-head attention

> **핵심 질문**: 한 token이 다른 token을 얼마나 참고할지를 어떤 계산으로 정하는가?
>
> **구현한 부분**: `scaled_dot_product_attention`
>
> **필요한 이유**: 임베딩에는 그 token 자신의 정보만 있다. 다른 token의 정보를 섞어야 문맥이 생긴다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/where-day4-dark.png">
  <img src="images/where-day4-light.png" alt="GPT 모델 구조에서 Day 4가 구현한 곳. 텍스트 → 토큰화 → 입력·정답 쌍 → 임베딩 → 블록 × N → 최종 정규화 → 출력 층 → loss · 생성 흐름에서 블록 × N 상자가 강조돼 있다. 아래 줄은 블록 안에서 head 하나가 하는 scaled_dot_product_attention의 계산 순서로, Q·K·V (B, T, D)에서 시작해 score(Q @ K 전치) → mask(미래 칸을 -inf로) → scaling(sqrt(D)로 나눔) → softmax(행의 합 1) → 가중합(weight @ V)을 거쳐 context_vec이 된다" width="100%">
</picture>

<kbd>[🧪 테스트 결과로 ▼](#test4)</kbd>

<br/>

### 📖 개념 정리

- attention은 **다른 token의 값을 관련도만큼 섞어** 문맥 벡터를 만든다.

- 관련도는 query와 key의 **점곱**이다. softmax로 합이 1인 weight로 바꿔 value를 가중 평균한다.

- score 행렬의 **행은 query, 열은 key**다. 그래서 softmax는 행 방향(`dim=-1`)으로 한다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/qkv-roles-dark.png">
  <img src="images/qkv-roles-light.png" alt="학습된 Smoke 모델 첫 블록에서 하다가는의 마지막 token 는의 벡터 x(앞 4칸 -0.374, 1.565, 0.393, -0.664)가 서로 다른 Linear 세 개를 지나 query(-0.479, 1.144, -0.887, 0.100), key(1.243, -0.012, -0.411, -0.455), value(0.679, -0.347, -0.444, 0.045)가 된다. query는 다른 token의 key와 점곱해 score를 만들고, key는 다른 token의 query와 점곱되고, value는 weight만큼 곱해져 새 벡터에 들어간다" width="100%">
</picture>

<sub>노트북 셀 40이 저장한 Smoke checkpoint의 값이다(보조 실험 E19). 입력 "하다가는"은 이 모델의 vocabulary에서 하, 다, 가, 는 네 token으로 나뉜다. Linear 세 개는 Day 5의 `MultiHeadAttention`에 있고, Day 4 함수는 이 세 벡터를 입력으로 받는다.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/qk-score-dark.png">
  <img src="images/qk-score-light.png" alt="같은 모델의 head 0에서 token 는의 query(앞 4칸 -0.479, 1.144, -0.887, 0.100)를 네 token의 key와 각각 점곱해 score를 만든다. key 앞 4칸은 하가 -0.039, 0.957, -0.328, -0.715, 다가 -0.656, 0.161, -0.077, 0.175, 가가 -0.083, 0.456, -0.061, -0.016, 는이 1.243, -0.012, -0.411, -0.455이고, score는 차례로 -0.004, 3.198, -1.608, -2.300이다" width="100%">
</picture>

**score를 만드는 방법**: query와 key의 같은 칸끼리 곱해 모두 더한다(점곱). key 하나마다 score가 하나 나온다.

<sub>보조 실험 E20. 이 score를 `sqrt(16) = 4`로 나눠 softmax하면 이 절 마지막 그림의 weight(0.224, 0.499, 0.150, 0.126)가 된다.</sub>

<details>
<summary>계산 순서 전체 보기 (shape 포함)</summary>

```mermaid
flowchart LR
    Q["queries<br/>(B, T, D)"] --> S["score<br/>Q @ K 전치<br/>(B, T, T)"]
    K["keys<br/>(B, T, D)"] --> S
    S --> M["미래 칸을 -inf로<br/>(mask가 있을 때)"]
    M --> SC["sqrt(D)로 나눔"]
    SC --> W["softmax(dim=-1)<br/>weight (B, T, T)"]
    W --> C["weight @ V<br/>context_vec<br/>(B, T, D)"]
    V["values<br/>(B, T, D)"] --> C
    classDef default fill:transparent,stroke:#257de0,stroke-width:1.5px
```

<sub>dropout은 그림에서 생략했다.</sub>

</details>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/sqrt-d-scaling-dark.png">
  <img src="images/sqrt-d-scaling-light.png" alt="D = 64에서 query 하나가 key 5개에 준 weight. 나누지 않으면 0, 0, 0.873, 0, 0.127로 한 칸에 쏠리고, sqrt(D)로 나누면 0.129, 0.102, 0.365, 0.117, 0.287로 퍼진다" width="100%">
</picture>

**`sqrt(D)`로 나누는 이유**: 점곱은 D개 항의 합이라 D가 클수록 커진다. 그대로 softmax하면 weight가 한 칸에 쏠리고, 나머지 칸의 gradient가 거의 0이 된다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/mask-fill-dark.png">
  <img src="images/mask-fill-light.png" alt="score 2, 1, 미래 칸의 softmax. 미래 칸을 0으로 채우면 weight가 0.665, 0.245, 0.090으로 미래 token이 9%를 받고, -inf로 채우면 0.731, 0.269, 0이 된다" width="100%">
</picture>

**mask를 `-inf`로 채우는 이유**: 0은 "보지 마라"가 아니라 "보통 정도의 관련"이다. `exp(0) = 1`이라 weight를 받는다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/weighted-sum-dark.png">
  <img src="images/weighted-sum-light.png" alt="같은 모델의 head 0에서 token 는의 새 벡터를 만드는 계산. weight 0.224, 0.499, 0.150, 0.126을 네 token의 value에 곱해 더한다. value 앞 4칸은 하가 -1.536, -1.230, -0.520, 0.136, 다가 -0.381, -0.787, -1.064, 0.668, 가가 -0.046, -0.174, 1.286, -0.075, 는이 0.679, -0.347, -0.444, 0.045이고, 더한 새 벡터는 -0.456, -0.739, -0.511, 0.358이다" width="100%">
</picture>

**새 벡터를 만드는 방법**: value에 weight를 곱해 더한다. weight가 큰 token의 value가 더 많이 섞인다.

<sub>Day 4 함수에 head 0의 query, key, value를 넣어 계산했다(보조 실험 E19). weight는 Day 5의 head별 weight 그림에 있는 head 0과 같다.</sub>

<br/>

### 💻 구현한 코드

<kbd>📄 [src/attention_practice.py L44-55][c-sdpa]</kbd>

<details>
<summary>핵심 코드와 설명 보기</summary>

```python
attn_scores = queries @ keys.transpose(-2, -1)
masked = attn_scores.masked_fill(mask.bool(), -torch.inf)
attn_weights = torch.softmax(masked / keys.shape[-1]**0.5, dim=-1)
context_vec = attn_weights @ values if dropout is None else dropout(attn_weights) @ values
```

<sub>핵심 줄만 옮겼다. `masked_fill` 줄은 mask가 주어졌을 때만 실행된다.</sub>

- mask는 **softmax 전에** 채운다. 뒤에 지우면 행의 합이 1이 아니게 된다.

- 축은 **뒤에서부터** 지정한다(`-2, -1`, `dim=-1`). Day 5에서 4차원 입력에도 그대로 쓰기 위해서다.

**세부 내용**

- dropout은 value와 곱할 weight에만 적용하고, 반환하는 weight는 dropout 전 값이다.

- 대각선은 가리지 않는다. 가리면 첫 행이 `nan`이 된다.

</details>

<a id="test4"></a>

<br/>

### 🧪 테스트 결과 - 테스트 케이스: `test_matches_hand_calculation`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/test-day4-dark.png">
  <img src="images/test-day4-light.png" alt="test_matches_hand_calculation. 입력 x는 [1, 0], [0, 1], [1, 1]이다. 점곱한 score는 [1, 0, 1], [0, 1, 1], [1, 1, 2]이다. sqrt(D)로 나누고(D = 2) softmax를 하면 weight는 [0.401, 0.198, 0.401], [0.198, 0.401, 0.401], [0.248, 0.248, 0.503]이다. 테스트 기대값과의 최대 차이는 0이고 각 행의 합은 1이다." width="100%">
</picture>

<kbd>[다음: Day 5 ▶](#day5)</kbd>

작은 입력(T = 3, D = 2)의 weight가 손계산과 같은지 본다(보조 실험 E11).

`pytest tests/test_attention_practice.py`: **10 passed** (셀 23)

<details>
<summary>나머지 확인 항목</summary>

| 확인한 것 | 결과 |
| --- | --- |
| token 2의 weight (E11) | 자기 자신과의 score가 2로 가장 커서 자기 자신에게 0.503을 준다 |
| 노트북 셀 20 | 손계산과 같은 weight, 모든 행의 합은 1 |
| `sqrt(D)` scaling (셀 21) | 나누면 `[0.129, 0.102, 0.365, 0.117, 0.287]`, 안 나누면 `[0, 0, 0.873, 0, 0.127]` |
| 미래 token(위치 3\~4)을 바꿔도 과거 출력이 같은가 (셀 22) | True |

</details>

<sub>[↑ 진행 순서로](#s1)</sub>

<br/>

<a id="day5"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="images/day-bar-dark.png"><img src="images/day-bar-light.png" alt="" height="28" align="absmiddle"></picture> Day 5 · causal multi-head attention

> **핵심 질문**: 여러 attention head가 서로 다른 관계를 학습하도록 계산을 어떻게 나누며, causal mask는 미래 정보 사용을 어떻게 막는가?
>
> **구현한 부분**: `MultiHeadAttention.forward`
>
> **필요한 이유**: head 하나로는 관계를 한 가지만 본다. 여러 head로 나누고, 정답이 새지 않게 미래를 가려야 한다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/where-day5-dark.png">
  <img src="images/where-day5-light.png" alt="GPT 모델 구조에서 Day 5가 구현한 곳. 텍스트 → 토큰화 → 입력·정답 쌍 → 임베딩 → 블록 × N → 최종 정규화 → 출력 층 → loss · 생성 흐름에서 블록 × N 상자가 강조돼 있다. 아래 줄은 MultiHeadAttention.forward의 순서로, 입력 x (B, T, d_in)에서 시작해 Q·K·V(Linear 세 개) → head 분리(view → transpose) → Day 4(Day 4 함수를 head마다) → head 결합(transpose → contiguous → view) → out_proj(결과를 섞는다)를 거쳐 context_vec이 된다" width="100%">
</picture>

<kbd>[🧪 테스트 결과로 ▼](#test5)</kbd>

<br/>

### 📖 개념 정리

- **차원을 H개로 나누면** 전체 크기는 그대로인데 weight 분포가 H개 생겨, head마다 다른 관계를 볼 수 있다.

- 나누는 순서: `view (B, T, H, D)` → `transpose (B, H, T, D)`. 합치는 순서: `transpose` → `contiguous` → `view` → `out_proj`.

- causal mask는 미래 칸의 weight를 0으로 만들어, 각 위치가 **자기와 앞쪽만** 보게 한다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/head-split-dark.png">
  <img src="images/head-split-light.png" alt="(1, 3, 4) tensor를 head 2개로 나누는 두 방법. 곧바로 view(B, H, T, D)하면 head 0에 0 1, 2 3, 10 11이 들어가 token 0의 뒤 절반이 위치 1에 놓인다. view(B, T, H, D) 뒤 transpose하면 head 0에 0 1, 10 11, 20 21이 위치 순서대로 모인다" width="100%">
</picture>

`view(B, H, T, D)`로 곧바로 나누면 token 0의 뒤 절반이 위치 1에 놓이는데도 **오류가 나지 않는다**. shape가 맞아서 테스트 없이는 알아차리기 어렵다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/causal-mask-weights-dark.png">
  <img src="images/causal-mask-weights-light.png" alt="MultiHeadAttention head 0의 attention weight 5 × 5. causal_mask=False에서는 query 위치 1의 행이 0.17, 0.23, 0.22, 0.21, 0.16으로 미래 위치도 weight를 받고, 대각선 위쪽의 이 미래 칸 10개는 빨간 원으로 표시했다. causal_mask=True에서는 대각선 위쪽이 모두 0이고 같은 행은 0.43, 0.57, 0, 0, 0이다" width="100%">
</picture>

<sub>셀 26의 출력이다. 대각선 위쪽이 미래 칸이다.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/head-weights-dark.png">
  <img src="images/head-weights-light.png" alt="학습된 Smoke 모델 첫 블록에서 하다가는의 마지막 token 는이 네 token에 준 weight. head 0은 0.224, 0.499, 0.150, 0.126으로 다에 가장 크고, head 1은 0.264, 0.172, 0.309, 0.255로 가에, head 2는 0.244, 0.226, 0.098, 0.432, head 3은 0.227, 0.244, 0.190, 0.339로 자기 자신에 가장 크다" width="100%">
</picture>

<sub>노트북 셀 40이 저장한 Smoke checkpoint에서 뽑은 값이다(보조 실험 E18).</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/head-concat-dark.png">
  <img src="images/head-concat-light.png" alt="head별 결과를 합치는 순서. 위에서 아래로, head 0부터 head 3까지 각각 (T, 16)인 결과 네 개를 이어 붙여 (T, 64)를 만들고, out_proj를 지나 context_vec (T, 64)가 된다. Smoke는 head_dim 16 × head 4개 = emb_dim 64다" width="100%">
</picture>

<br/>

### 💻 구현한 코드

<kbd>📄 [src/attention.py L68-94][c-mha]</kbd>

<details>
<summary>핵심 코드와 설명 보기</summary>

```python
queries = queries.view(batch_size, token_count, self.num_heads, self.head_dim)
queries = queries.transpose(1, 2)
```

```python
context_vec = context_vec.transpose(1, 2)
context_vec = context_vec.contiguous().view(batch_size, token_count, self.d_out)
context_vec = self.out_proj(context_vec)
```

<sub>핵심 줄만 옮겼다. keys, values도 queries와 같은 방법으로 나눈다.</sub>

- 입력 `x`가 아니라 **Q·K·V를 만든 뒤에** 나눈다. Linear 층이 token 벡터 전체를 보고 query를 만들 수 있다.

- score·mask·softmax는 다시 쓰지 않고 **Day 4 함수를 그대로 부른다**. 마지막 두 축에서만 계산되므로 head마다 for문을 돈 것과 같다.

**세부 내용**

- mask는 `register_buffer`로 한 번 만들어 두고 `[:T, :T]`로 잘라 쓴다. `causal_mask`가 꺼져 있으면 `None`을 넘긴다.

- 마지막의 `out_proj`가 head별 결과를 섞는다.

- `transpose`는 메모리를 옮기지 않고 **읽는 순서만** 바꾼다. 그래서 `view` 전에 `contiguous()`가 필요하다. `view`는 메모리 순서대로 끊어 담기만 한다.

</details>

<a id="test5"></a>

<br/>

### 🧪 테스트 결과 - 테스트 케이스: `test_changing_future_does_not_change_past`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/test-day5-dark.png">
  <img src="images/test-day5-light.png" alt="test_changing_future_does_not_change_past. 길이 8 입력에서 위치 5, 6, 7만 바꿨다. causal mask를 켜면 위치 0부터 4까지의 출력 차이는 0이고 위치 5, 6, 7은 0.208, 0.224, 0.293이다. mask를 끄면 모든 위치가 0.225에서 0.348까지 달라진다." width="100%">
</picture>

<kbd>[다음: Day 6 ▶](#day6)</kbd>

뒤쪽 token(위치 5\~7)만 바꿔도 앞쪽 위치(0\~4)의 출력이 같아야 한다. mask를 끄면 모든 위치가 달라진다(보조 실험 E13, seed 0).

`pytest tests/test_attention.py`: **12 passed** (셀 25)

<details>
<summary>나머지 확인 항목</summary>

| 확인한 것 | 결과 |
| --- | --- |
| head 0에서 위치 3의 weight (셀 26) | mask를 켜면 위치 0\~3에 0.228, 0.232, 0.277, 0.263을 주고 미래인 위치 4에는 0을 준다. mask를 끄면 위치 4도 0.206을 받는다 |
| 미래 token을 바꿔도 과거 출력이 같은가 (셀 27) | True |
| `contiguous()` (셀 28) | 없으면 오류가 나고, 넣으면 `(2, 4, 15)`로 합쳐진다 |

</details>

<sub>[↑ 진행 순서로](#s1)</sub>

<br/>

<a id="day6"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="images/day-bar-dark.png"><img src="images/day-bar-light.png" alt="" height="28" align="absmiddle"></picture> Day 6 · LayerNorm, FeedForward, TransformerBlock

> **핵심 질문**: attention 외에 왜 정규화, 비선형 변환, shortcut 연결이 필요한가?
>
> **구현한 부분**: `LayerNorm.forward`, `FeedForward`, `TransformerBlock.forward`
>
> **필요한 이유**: attention만 쌓으면 값의 크기가 흔들리고(→ LayerNorm), token마다 비선형 변환이 없고(→ FeedForward), 깊어질수록 gradient가 사라진다(→ 숏컷). 세 가지가 있어야 블록을 여러 번 쌓아도 학습된다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/where-day6-dark.png">
  <img src="images/where-day6-light.png" alt="GPT 모델 구조에서 Day 6이 구현한 곳. 텍스트 → 토큰화 → 입력·정답 쌍 → 임베딩 → 블록 × N → 최종 정규화 → 출력 층 → loss · 생성 흐름에서 블록 × N 상자가 강조돼 있다. 아래 줄은 트랜스포머 블록 하나의 안쪽(층 정규화 → 마스크드 멀티 헤드 어텐션 → 숏컷 더하기 → 층 정규화 → 피드 포워드 → 숏컷 더하기)이고, 층 정규화 2개(norm1, norm2), 피드 포워드(ff), 숏컷 2개가 강조돼 있다" width="100%">
</picture>

<kbd>[🧪 테스트 결과로 ▼](#test6)</kbd>

<br/>

### 📖 개념 정리

| 부품 | 없으면 생기는 문제 | 하는 일 |
| --- | --- | --- |
| LayerNorm | 층마다 값의 크기가 들쭉날쭉해 학습이 불안정 | token 벡터 하나 안의 값들을 평균 0, 분산 1로 |
| FeedForward (GELU) | 선형 계산은 쌓아도 하나로 합쳐짐 | 4배로 넓혀 비선형 변환 후 원래 크기로 |
| 숏컷 | 입력 쪽 층의 gradient가 0에 가까워짐 | 층을 통과한 결과에 원래 입력을 그대로 더함 |

- LayerNorm은 숏컷 길이 아니라 **옆길 입구**에만 있다(pre-LN).

- 입력과 출력의 shape `(B, T, C)`가 같아서 **블록을 N번 쌓을 수 있다**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/gelu-relu-dark.png">
  <img src="images/gelu-relu-light.png" alt="FeedForward의 흐름과 GELU 곡선. 윗줄은 입력(emb_dim) → Linear(emb_dim → 4 * emb_dim) → GELU → Linear(4 * emb_dim → emb_dim) → 출력(emb_dim)이다. 아래는 GELU와 ReLU 곡선이고, 학습된 Smoke 모델에서 token 는의 첫 Linear 뒤 256칸이 GELU 곡선 위에 점으로 찍혀 있다. 음수였던 108칸은 모두 -0.170에서 0 사이로 눌리고, 양수였던 148칸은 거의 그대로 지나간다" width="100%">
</picture>

**GELU가 ReLU보다 나은 점**: ReLU는 음수를 모두 0으로 만들어 그 칸의 기울기도 0이 된다. GELU는 음수에도 작은 값과 기울기가 남아, 음수였던 108칸으로도 gradient가 흐른다. 0에서 꺾이지 않고 부드럽게 이어진다.

<sub>점은 노트북 셀 40이 저장한 Smoke checkpoint의 값이다(보조 실험 E21). GELU와 ReLU의 비교는 교재 4.3과 `src/model.py`의 GELU 설명을 따랐다.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/shortcut-gradient-dark.png">
  <img src="images/shortcut-gradient-light.png" alt="5층 신경망의 층별 weight gradient. 가로축은 역전파가 가는 순서로 출력 쪽 층 5에서 입력 쪽 층 1까지다. 숏컷이 없으면 0.0050, 0.0014, 0.0007, 0.0001, 0.0002이고, 숏컷이 있으면 1.3259, 0.2666, 0.3290, 0.2069, 0.2217이다" width="100%">
</picture>

덧셈은 역전파에서 **gradient를 그대로 복사해** 양쪽으로 보낸다. 숏컷이 없으면 층 1의 gradient가 약 천분의 일이 된다(0.2217 → 0.0002, 보조 실험 E5).

<br/>

### 💻 구현한 코드

<kbd>📄 [`LayerNorm.forward`][c-ln]</kbd> <kbd>[`FeedForward`][c-ff]</kbd> <kbd>[`TransformerBlock.forward`][c-block]</kbd>

<details>
<summary>핵심 코드와 설명 보기</summary>

```python
mean = x.mean(dim=-1, keepdim=True)
var = x.var(dim=-1, keepdim=True, unbiased=False)
```

```python
shortcut = x
x = self.drop_shortcut(self.att(self.norm1(x)))
x = x + shortcut
```

<sub>핵심 줄만 옮겼다. 숏컷 3줄은 `norm2`와 `ff`로 한 번 더 반복된다.</sub>

- 정규화는 **마지막 축**으로 한다. T 축으로 하면 미래 token의 값이 섞여 causal mask의 의미가 깨진다.

- `shortcut`은 **두 번 저장한다**. 두 번째는 "입력 + attention 결과"다.

**세부 내용**

- `keepdim=True`로 축을 남겨서 `x`와 바로 빼고 나눌 수 있게 한다.

- 역전파는 따로 구현하지 않는다. forward만 쓰면 autograd가 계산한다.

</details>

**내가 자주 헷갈린 것**: 정규화하는 것도, 숏컷이 더하는 것도 층을 지나가는 **값**이다. 층 안의 **가중치**가 아니다. gradient는 가중치를 얼마나 고칠지 알려 주는 값이다.

<a id="test6"></a>

<br/>

### 🧪 테스트 결과 - 테스트 케이스: `test_shortcut_keeps_input_when_sublayers_output_zero`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/test-day6-dark.png">
  <img src="images/test-day6-light.png" alt="test_shortcut_keeps_input_when_sublayers_output_zero. 어텐션 sublayer와 피드 포워드 sublayer의 출력을 0으로 만들면 숏컷으로 더해진 x만 남아 블록 출력이 입력과 같다. 입력 x[0, 0, :4]와 블록 출력[0, 0, :4]는 모두 -0.712, 0.977, -0.771, 1.351이다. 0으로 만들기 전에는 차이가 최대 0.9였다." width="100%">
</picture>

<kbd>[다음: Day 7 ▶](#day7)</kbd>

두 sublayer의 출력을 0으로 만들면, 숏컷으로 더해진 x만 남아 블록 출력이 입력과 같아야 한다(보조 실험 E14, seed 0).

`pytest tests/test_model.py -k "LayerNorm or FeedForward or TransformerBlock"`: **13 passed** (셀 31)

<details>
<summary>나머지 확인 항목</summary>

| 확인한 것 | 결과 |
| --- | --- |
| sublayer 출력을 0으로 만든 방법 (E14) | `att.out_proj`와 `ff`의 마지막 `Linear`를 0으로 채운다. 숏컷(`x + ...`)이 없다면 0만 남는다 |
| LayerNorm 출력 (셀 32) | 평균 0, 표준편차 1. `nn.LayerNorm`과 일치: True |
| 위치 0만 바꿨을 때 위치 1\~3 출력 (셀 33) | FeedForward는 동일(True), attention은 다름(False) |

</details>

<sub>[↑ 진행 순서로](#s1)</sub>

<br/>

<a id="day7"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="images/day-bar-dark.png"><img src="images/day-bar-light.png" alt="" height="28" align="absmiddle"></picture> Day 7 · GPTModel, loss, 생성

> **핵심 질문**: token ID는 어떻게 vocabulary logits가 되며 next-token loss는 어떻게 계산하는가?
>
> **구현한 부분**: `GPTModel.forward`, `generate_text_simple`, `calc_loss_batch`
>
> **필요한 이유**: 부품을 이어야 token ID가 logits가 된다. logits가 있어야 loss로 학습하고 다음 token을 생성할 수 있다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/where-day7-dark.png">
  <img src="images/where-day7-light.png" alt="GPT 모델 구조에서 Day 7이 구현한 곳. 텍스트 → 토큰화 → 입력·정답 쌍 → 임베딩 → 블록 × N → 최종 정규화 → 출력 층 → loss · 생성 흐름에서 임베딩, 최종 정규화, 출력 층, loss · 생성 상자가 강조돼 있고, 블록 × N 상자는 관련된 부분으로 옅게 칠해져 있다. 아래 줄은 logits (B, T, vocab_size)가 두 곳에 쓰이는 모습이다. calc_loss_batch는 모든 위치로 cross entropy를 계산해 loss를 내고, generate_text_simple은 마지막 위치에서 argmax로 새 token을 골라 뒤에 붙인다" width="100%">
</picture>

<kbd>[🧪 테스트 결과로 ▼](#test7)</kbd>

<br/>

### 📝 내 말로 정리한 답

> **logits**: token ID번째 행을 `tok_emb`에서, 위치 번호의 행을 `pos_emb`에서 꺼내 더해 입력 임베딩을 만든다. dropout을 거친 뒤 TransformerBlock을 반복 통과시켜 앞쪽 token의 정보가 섞인 문맥 벡터로 바꾼다. 최종 층 정규화로 크기를 맞춘 뒤 `out_head`가 위치마다 64개 숫자를 후보 300개의 점수(logits)로 변환한다.
>
> **loss**: logits를 `(B·T, V)`, target을 `(B·T,)`로 펼쳐 위치 하나를 객관식 문제 하나로 만든다. 문제마다 softmax로 후보들의 확률을 구하고, target이 가리키는 정답 칸의 확률에 `-ln`을 씌워 모든 위치에 대해 평균 낸다. softmax부터 평균까지는 `F.cross_entropy`가 한 번에 처리한다.

<br/>

### 📖 개념 정리

```mermaid
flowchart LR
    IN["in_idx<br/>(2, 8)"] --> EMB["input_emb<br/>tok_emb<br/>+ pos_emb<br/>(2, 8, 64)"]
    EMB --> BLK["context_vec<br/>trf_blocks 2개<br/>(2, 8, 64)"]
    BLK --> FN["final_norm<br/>(2, 8, 64)"]
    FN --> LG["logits<br/>out_head<br/>(2, 8, 300)"]
    classDef default fill:transparent,stroke:#257de0,stroke-width:1.5px
```

<sub>shape는 셀 37의 출력이다. parameter는 140,160개다.</sub>

- 위치 `t`의 logits는 **"위치 `t`까지 읽고 예측한 다음 token"** 의 점수이고, 확률이 아니다. 칸 번호가 후보 token ID다.

- 같은 logits를 **학습은 모든 위치**, **생성은 마지막 위치만** 쓴다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/last-position-dark.png">
  <img src="images/last-position-light.png" alt="prompt 이 영화는 = token 268, 260, 295, 272. 위치 0~2의 logits는 이미 입력에 있는 다음 token 260, 295, 272를 맞히고, 위치 3의 logits만 아직 없는 새 token을 맞힌다. 학습은 네 위치를 모두 쓰고 생성은 마지막 위치만 쓴다" width="100%">
</picture>

**loss = 모든 위치의 `-ln(정답 확률)` 평균.** 아래 표는 "이 영화는" 한 문장으로 계산한 값이다(보조 실험 E9).

| 위치 | 정답 | 학습 전 정답 확률 | `-ln` | 60 step 후 정답 확률 | `-ln` |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | 260 | 0.0038 | 5.570 | 0.9937 | 0.006 |
| 1 | 295 | 0.0009 | 7.069 | 0.9930 | 0.007 |
| 2 | 272 | 0.0016 | 6.408 | 0.9946 | 0.005 |
| **loss** | | | **6.349** | | **0.0063** |

아무것도 모르는 모델은 정답 확률이 `1/300`쯤이라 loss가 `ln(300)` = 5.704 근처에서 시작한다. 학습은 **정답 칸**의 확률을 1 쪽으로 끌어올리는 일이다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/train-step-dark.png">
  <img src="images/train-step-light.png" alt="학습 한 step. ① zero_grad 뒤 gradient 0개, ② loss 6.349, ③ backward 뒤 정답 칸 logit의 gradient 약 -0.33, ④ clip으로 gradient 전체 크기 5.30에서 1.0, ⑤ step 뒤 loss 4.743. 정답 칸 확률은 위치 0이 0.0038에서 0.0226, 위치 1이 0.0009에서 0.0034, 위치 2가 0.0016에서 0.0087로 올랐다" width="100%">
</picture>

**한 step의 단계별로 필요한 이유**

- `zero_grad`: PyTorch는 gradient를 계속 더해 쌓는다. 비우지 않으면 지난 step의 gradient가 섞인다.

- `backward`: parameter를 조금 바꿀 때 loss가 얼마나 변하는지(gradient)를 autograd가 140,160개 모두에 대해 구한다.

- clip: gradient가 한 번에 너무 크면 가중치가 크게 튄다. 전체 크기가 1.0을 넘지 않게 줄인다(5.30 → 1.0).

- `step`: gradient 반대 방향으로 가중치를 고친다. 정답 칸 logit의 gradient는 `(정답 확률 - 1) / 위치 수`라 늘 음수여서, step 뒤 정답 칸 logit이 올라간다(위치 0: 0.267 → 1.918).

한 step만으로 loss가 6.349 → 4.743이 됐다.

<sub>`train_model_simple`과 같은 순서로, 위 표와 같은 시작 모델에 AdamW(lr 3e-3)와 clip 1.0을 써서 한 step만 밟았다(보조 실험 E22). ⑤의 0.003은 `out_head.weight`가 바뀐 크기의 평균이다.</sub>

<br/>

### 💻 구현한 코드

<kbd>📄 [`GPTModel.forward`][c-gpt]</kbd> <kbd>[`calc_loss_batch`][c-loss]</kbd> <kbd>[`generate_text_simple`][c-gen]</kbd>

<details>
<summary>핵심 코드와 설명 보기</summary>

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

```python
idx_cut = idx[:, -context_size:]
next_token_logits = logits[:, -1, :]
idx_next = torch.argmax(next_token_probs, dim=-1, keepdim=True)
idx = torch.cat((idx, idx_next), dim=1)
```

<sub>핵심 줄만 옮겼다. `next_token_probs`는 `next_token_logits`에 softmax를 씌운 값이다.</sub>

- `cross_entropy`는 "문제 수 × 보기 수"를 받으므로 펼쳐서 넣는다. softmax는 그 안에서 계산되므로 loss 쪽에는 넣지 않는다.

- 생성할 때 입력을 `context_size`로 자른다. `pos_emb` 표가 32줄뿐이라 길이 33을 넣으면 `IndexError`가 난다(E8).

**세부 내용**

- `out_head` 전까지는 `(B, T, 64)`가 유지된다. 64는 임베딩 차원, 300은 vocabulary 크기이고, 64 → 300은 확장이 아니라 **변환**이다.

- `final_norm`이 필요한 이유: pre-LN이라 숏컷 길의 값은 한 번도 정규화되지 않는다.

- 단계마다 뜻이 드러나게 변수 이름을 나눴다: 입력 임베딩 → 문맥 벡터 → logits.

- position index는 입력과 **같은 device**에 만든다(`device=in_idx.device`).

- logits를 펼치지 않고 넣으면 `RuntimeError: Expected target size [2, 300], got [2, 8]`가 난다(E9).

- **생성 루프**: 최근 `context_size`개를 넣고 → 마지막 위치 logits → argmax → 뒤에 붙인다. token 하나에 forward 한 번이다. 길이가 넘치면 맨 앞부터 잘린다(선입선출).

- greedy는 softmax 없이도 같은 token을 고르고, 같은 입력에는 항상 같은 결과를 낸다.

- `keepdim=True`로 `(B, 1)`을 유지해 `torch.cat`으로 바로 붙인다.

</details>

<a id="test7"></a>

<br/>

### 🧪 테스트 결과 - 테스트 케이스: `test_target_position_alignment`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/test-day7-dark.png">
  <img src="images/test-day7-light.png" alt="test_target_position_alignment. logits shape은 (3, 8, 200)이다. 각 위치 logits의 argmax를 그 위치의 정답으로 두면 loss는 3.947이고, 같은 정답을 다른 위치와 짝지으면 5.317이다. 무작위 추측의 loss ln(200)은 5.298이다." width="100%">
</picture>

<kbd>[다음: Day 8 ▶](#day8)</kbd>

각 위치의 argmax를 그 위치의 정답으로 두면 loss가 작고, 다른 위치와 짝지으면 `ln(200)` 수준으로 올라간다. 펼칠 때 순서가 어긋나면 여기서 걸린다(보조 실험 E15, seed 0).

`pytest tests/test_model.py tests/test_train.py`: **28 passed** (셀 36)

<sub>초기 loss와 tiny-batch overfit(셀 38, 39)은 [3. 검증 결과](#s3)에, Smoke 학습과 생성(셀 40, 41)은 [4. 규모별 실행](#s4)에 있다.</sub>

<sub>[↑ 진행 순서로](#s1)</sub>

<br/>

<a id="day8"></a>

## <picture><source media="(prefers-color-scheme: dark)" srcset="images/day-bar-dark.png"><img src="images/day-bar-light.png" alt="" height="28" align="absmiddle"></picture> Day 8 · 감성 분류 head

> **핵심 질문**: 다음 token을 예측하는 backbone을 문장 분류에 어떻게 재사용하는가?
>
> **구현한 부분**: `prepare_for_classification`, `last_token_logits`
>
> **필요한 이유**: backbone은 "문장을 읽고 문맥 벡터를 만드는 법"을 이미 배웠다. **맨 끝만 바꾸면** 적은 가중치만 학습해 문장 분류에 쓸 수 있다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/where-day8-dark.png">
  <img src="images/where-day8-light.png" alt="GPT 모델 구조에서 Day 8이 구현한 곳. 텍스트 → 토큰화 → 입력·정답 쌍 → 임베딩 → 블록 × N → 최종 정규화 → 출력 층 → loss · 생성 흐름에서 출력 층(out_head) 상자가 강조돼 있고, 블록 × N과 최종 정규화 상자는 관련된 부분으로 옅게 칠해져 있다. 아래 줄은 분류용으로 바꾼 두 곳이다. prepare_for_classification은 out_head를 emb_dim → vocab_size에서 emb_dim → num_classes로 교체하고 새 out_head, 마지막 블록, final_norm만 학습한다. last_token_logits는 token 5, 6, 7 뒤에 pad가 붙은 문장에서 마지막 non-pad 위치인 7의 logits만 쓴다" width="100%">
</picture>

<kbd>[🧪 테스트 결과로 ▼](#test8)</kbd>

<br/>

### 📖 개념 정리

| | 사전 학습 (Day 7) | 분류 미세 튜닝 (Day 8) |
| --- | --- | --- |
| 정답 | 한 칸 밀어 스스로 만듦 | 사람이 붙인 label (0 부정, 1 긍정) |
| `out_head` | 64 → 300 (후보 token) | 64 → 2 (부정, 긍정) |
| logits | `(B, T, 300)` | `(B, T, 2)` |
| loss에 쓰는 위치 | 모든 위치 | 문장마다 한 위치 |
| 학습하는 가중치 | 전부 | 마지막 블록 + `final_norm` + 새 `out_head` |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/freeze-params-dark.png">
  <img src="images/freeze-params-light.png" alt="prepare_for_classification 뒤 Smoke 모델. 위는 모델 순서대로 놓은 부분 여섯 개로, 입력 쪽 tok_emb 19,200, pos_emb 2,048, 블록 1 49,792개는 동결(회색)이고, 맨 끝 블록 2 49,792, final_norm 128, 새로 만든 out_head 130개는 학습(파랑)한다. 아래는 같은 순서로 이어 붙인 막대로, 전체 121,090개 중 동결 71,040개(58.7%), 학습 50,050개(41.3%)다" width="100%">
</picture>

**동결** = `requires_grad=False`. Smoke는 121,090개 중 50,050개(41.3%)만 학습한다(셀 47).

- **왜 마지막 위치인가**: causal mask 때문에 문장 전체를 본 위치는 마지막 token뿐이다.

- **왜 non-pad인가**: 교재의 `[:, -1, :]`는 pad 자리를 읽어서, 같은 문장도 pad 개수에 따라 결과가 바뀐다(아래 테스트 케이스).

<br/>

### 💻 구현한 코드

<kbd>📄 [`prepare_for_classification`][c-prep]</kbd> <kbd>[`last_token_logits`][c-last]</kbd>

<details>
<summary>핵심 코드와 설명 보기</summary>

```python
for param in model.parameters():
    param.requires_grad = False

model.out_head = torch.nn.Linear(
    in_features=model.out_head.in_features,
    out_features=num_classes
)

for param in model.trf_blocks[-1].parameters():
    param.requires_grad = True
for param in model.final_norm.parameters():
    param.requires_grad = True
```

```python
logits = model(input_batch)

not_pad = input_batch != pad_token_id
count = not_pad.sum(dim=-1)

last = (count - 1).clamp(min=0)

return logits[torch.arange(input_batch.shape[0], device=input_batch.device), last]
```

- **순서가 중요하다**: 먼저 전부 동결하고, 그다음 `out_head`를 새로 만든다. 새 Linear는 기본으로 학습 가능하다.

- non-pad 개수에서 1을 빼면 마지막 위치다. 전부 pad면 -1이 되므로 `clamp(min=0)`으로 0에 맞춘다.

**세부 내용**

- `emb_dim`은 config 없이 **기존 `out_head.in_features`** 에서 얻는다.

- 행 번호 `arange(B)`와 `last`를 짝지어 넣으면 **행마다 다른 위치**를 고른다. 결과는 `(B, 2)`.

- 동결한 가중치에는 gradient를 구하지 않고 optimizer가 고치지 않는다. 같은 방식으로 Light는 37.3%, Basic은 18.7%만 학습한다(보조 실험 E10).

</details>

<a id="test8"></a>

<br/>

### 🧪 테스트 결과 - 테스트 케이스: `test_uses_last_non_pad_position`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/test-day8-dark.png">
  <img src="images/test-day8-light.png" alt="test_uses_last_non_pad_position. token 5, 6, 7 뒤에 pad를 3개 붙인 입력과 5개 붙인 입력을 비교한다. last_token_logits는 두 입력 모두 위치 2를 읽어 [-0.0482, -0.0922]로 같다. 교재의 [:, -1, :]는 pad 자리를 읽어 [-0.2593, 0.5525]와 [0.0177, 0.1752]로 다르다." width="100%">
</picture>

<kbd>[다음: 3절 검증 결과 ▶](#s3)</kbd>

같은 문장에 pad만 더 붙여도 logits가 같아야 한다. 교재의 `[:, -1, :]`는 여기서 실패한다(보조 실험 E16).

`pytest tests/test_finetune.py`: **11 passed** (셀 45)

<details>
<summary>나머지 확인 항목</summary>

| 확인한 것 | 결과 |
| --- | --- |
| 테스트에서 읽는 위치 (E16) | `last_token_logits`는 두 입력 모두 마지막 non-pad 위치(2)를 읽는다 |
| pad만 더 붙여도 logits가 같은가 (셀 47) | `last_token_logits`는 True, 교재 방식은 False |
| pad 4개·12개를 붙인 "이 영화는" (E10) | `last_token_logits`는 둘 다 `[0.1020, 0.0362]`, 교재 `[:, -1, :]`는 `[-0.8730, 0.3792]`와 `[-0.2478, -0.1396]` |
| `out_head` 교체 후 logits shape (E10) | `(4, 8, 2)` |
| non-pad 개수 `[4, 2, 0]` → 마지막 위치 (E10) | `[3, 1, 0]` |

</details>

<sub>분류 학습 결과는 [4. 규모별 실행](#s4)에 있다.</sub>

<sub>[↑ 진행 순서로](#s1)</sub>

---

<a id="s3"></a>

# 3. 검증 결과

### ① 전체 테스트: 84 passed

| Day 2 | Day 3 | Day 4 | Day 5 | Day 6·7 | Day 8 | 합계 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 6 | 10 | 12 | 28 | 11 | **84** |

<sub>Day 6의 13개는 Day 7의 28개에 포함된다. Day별 수는 노트북 셀 출력(셀 10, 15, 23, 25, 31, 36, 45)이고, 합계는 커밋 `750fe93`의 코드로 `python tools/selfcheck.py --all`을 Windows 로컬에서 다시 실행한 결과다.</sub>

<br/>

### ② 학습 전 loss: 5.861 (기준값 `ln(300)` = 5.704)

무작위 token `(4, 16)`으로 계산했다(셀 38). 기준값에 가까우므로 학습 전 모델은 300개 후보를 거의 고르게 찍고 있다. 크게 벗어났다면 초기화나 logits를 펼치는 순서를 의심해야 한다.

<kbd>[다음: ④ tiny-batch ▶](#v4)</kbd>

<br/>

### ③ causal mask: 미래 칸의 weight가 0이고, 미래를 바꿔도 과거 출력이 같다

| 확인한 것 | 결과 | 자세히 |
| --- | --- | --- |
| mask를 켜면 미래 칸이 0인가 (셀 26) | 대각선 위쪽이 모두 0, 각 행의 합 1 | [Day 5](#day5)의 weight 그림 |
| 미래 token을 바꿔도 과거 출력이 같은가 (셀 22, 27) | Day 4 함수, `MultiHeadAttention` 모두 True | [Day 5](#day5)의 테스트 케이스 |

<a id="v4"></a>

<br/>

### ④ tiny-batch overfit: 5.718 → 0.0030 (200 step)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/tiny-batch-overfit-dark.png">
  <img src="images/tiny-batch-overfit-light.png" alt="batch 2 × 길이 8 하나를 200 step 반복한 loss. step 0에서 5.718, step 50에서 0.0134, 최종 0.0030. 기준선 ln 300 = 5.704" width="100%">
</picture>

<kbd>[다음: ⑤ mask 실험 ▶](#v5)</kbd>

batch 하나를 반복해 외우게 했다(셀 39). **token shift에서 loss까지의 계산과 gradient가 끊기지 않았는지** 확인하는 디버깅 절차다. 일반화 성능은 알려 주지 않는다.

<sub>step 0, 50, 100, 150에서 5.7183, 0.0134, 0.0063, 0.0041이었고 200 step 뒤에는 0.0030이다.</sub>

<a id="v5"></a>

<br/>

### ⑤ 보조 실험: causal mask를 끄고 학습하면

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/nomask-loss-dark.png">
  <img src="images/nomask-loss-light.png" alt="무작위 token으로 400 step 학습한 결과. mask를 켜면 학습 loss 5.333, 처음 보는 데이터 loss 5.953, 생성 조건 loss 5.958로 기준선 5.69 근처다. mask를 끄면 학습 loss 0.204, 처음 보는 데이터 loss 0.219로 낮지만 생성 조건 loss는 9.268로 치솟는다" width="100%">
</picture>

<kbd>[다음: 4절 규모별 실행 ▶](#s4)</kbd>

- 위치 `t`의 정답은 입력의 `t+1`번째 token이다. mask가 없으면 그 칸이 보여서 모델은 예측 대신 **옆 칸을 베끼는 법**을 배운다.

- 그래서 배울 것이 없는 무작위 데이터인데도 loss가 0.204까지 내려가고, 베낄 칸이 없는 **생성 조건에서는 9.268로 무너진다**.

<details>
<summary>수치 표와 조건</summary>

| 무작위 token, 400 step | 학습 loss | 처음 보는 데이터 loss | 생성 조건 loss |
| --- | ---: | ---: | ---: |
| mask 켬 | 5.333 | 5.953 | 5.958 |
| mask 끔 | 0.204 | 0.219 | 9.268 |

기준선은 `ln(296)` = 5.690이다. "생성 조건"은 앞 16개 token만 넣고 마지막 위치로 17번째 token을 맞히는 것이다.

</details>

직접 만든 짧은 리뷰 문장으로 300 step 학습했을 때도 같은 현상이 나타났다.

| | 생성 조건 정답률 | "이 영화는"으로 greedy 생성 |
| --- | ---: | --- |
| mask 켬 | 91% | `이 영화는 조금 아쉬웠다... 이` |
| mask 끔 | 62% | `이 영화는 이 이 이 이 이 이 �` |

**loss가 낮다고 잘 배웠다는 보장은 없다.** ③의 "미래를 바꿔도 과거가 같은가" 검증이 이 문제를 막는다.

<sub>[`images/experiment_nomask.py`](images/experiment_nomask.py)의 출력이다.</sub>

---

<a id="s4"></a>

# 4. 규모별 실행

### 사전 학습 loss: 기준값에서 1.20\~1.27 내려갔다

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss | validation loss |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 1 epoch 끝까지 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 (160 × 5) | 5 epoch 끝까지 | 7.058 → 5.440 | 7.064 → 5.633 |
| Basic | 3000 | 128 | 2,954,112 | 784 (392 × 2) | 2 epoch 끝까지 | 8.156 → 6.759 | 8.162 → 6.805 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/scale-loss-dark.png">
  <img src="images/scale-loss-light.png" alt="Smoke, Light, Basic의 사전 학습 loss를 세 칸으로 나란히 그린 그림. 세 규모 모두 train과 validation loss가 기준선 ln(V) 근처에서 출발해 함께 내려간다. 마지막 validation loss는 기준선보다 Smoke 1.27(5.704 → 4.434), Light 1.27(6.908 → 5.633), Basic 1.20(8.006 → 6.805) 낮다" width="100%">
</picture>

<kbd>[다음: 생성 ▶](#s4-gen)</kbd>

- 세 규모 모두 validation loss가 마지막 평가까지 내려갔다. **과대적합은 아직 보이지 않는다.**

- vocabulary 크기가 다르면 loss 값끼리 비교할 수 없어서, **기준값 `ln(V)`에서 내려온 폭**으로 본다(Smoke 1.27, Light 1.27, Basic 1.20).

<sub>Smoke는 셀 40, Light는 셀 49, Basic은 셀 52의 출력이다. 내려온 폭은 기준값(5.704, 6.908, 8.006)에서 마지막 validation loss를 뺀 값이다. 모두 내 CPU에서 실행한 값이고, 장치가 다르면 Light·Basic 결과가 조금 달라진다([5. 번외](#s5)).</sub>

<details>
<summary>실행 환경과 조건</summary>

- **실행 환경**: 로컬 CPU (Windows, python 3.12.16, torch 2.15.0+cpu)

- **Smoke 조건**: 5천 자, 270 sample, batch 4, lr 1e-3, weight decay 0.1, grad clip 1.0

- **Light 조건**: 10만 자, 1,282 sample, batch 8, lr 3e-4, weight decay 0.1, grad clip 1.0, 제공된 Light vocabulary 사용, 학습 23초

- **Basic 조건**: 사전 학습 텍스트 전체(train 1,378,687자, validation 121,314자), 6,281 sample, batch 16, lr 3e-4, weight decay 0.1, grad clip 1.0, dropout 0.1. vocabulary는 직접 학습해 `data/nsmc_bpe_vocab_basic.json`에 저장했다. BPE 학습 1,361초(약 23분), encode 499초(약 8분), 모델 학습 약 5분(epoch별 checkpoint 저장 시각 기준).

- 표의 마지막 loss는 마지막 평가 step 기준이다(Smoke 60, Light 700, Basic 600).

</details>

<details>
<summary>step별 loss</summary>

**Smoke** (셀 40)

| step | 0 | 20 | 40 | 60 |
| --- | ---: | ---: | ---: | ---: |
| train loss | 5.750 | 4.825 | 4.483 | 4.556 |
| validation loss | 5.802 | 4.879 | 4.498 | 4.434 |

**Light** (셀 49)

| step | 0 | 100 | 200 | 300 | 400 | 500 | 600 | 700 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train loss | 7.058 | 6.249 | 6.236 | 6.199 | 6.064 | 5.858 | 5.687 | 5.440 |
| validation loss | 7.064 | 6.307 | 6.284 | 6.239 | 6.155 | 5.996 | 5.825 | 5.633 |

**Basic** (셀 52)

| step | 0 | 200 | 400 | 600 |
| --- | ---: | ---: | ---: | ---: |
| train loss | 8.156 | 7.290 | 7.220 | 6.759 |
| validation loss | 8.162 | 7.303 | 7.235 | 6.805 |

Basic은 step 400 → 600 사이에 train loss가 0.46, validation loss가 0.43 떨어져 아직 내려가는 중이다. 784 step(2 epoch)으로는 학습이 덜 끝났다. train과 validation의 차이는 0.05 안쪽이다.

</details>

<a id="s4-gen"></a>

<br/>

### 생성: 깨진 글자 → 단어 조각 → 구절

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/generation-samples-dark.png">
  <img src="images/generation-samples-light.png" alt="prompt 이 영화는 하나에서 네 규모의 생성 결과로 갈라지는 그림. Smoke 1 epoch는 대부분 깨진 글자다. Light 5 epoch는 건가 있는 이영화는건는 이야기 영화. 계 그리고에 이야기, 정말이는건, 정말이 있는건가 있었다면 계이가로, 있는, 이야기, 정말 같은 단어 조각이 나온다. Basic 1 epoch는 가고가고이해이나이나이 이에가고이가고한가고이가지이 이에고도는가로 같은 조각을 되풀이한다. Basic 2 epoch는 잘한 느낌을 보고 그려운거운거운가...이 아니라, 이것은 이지. 정말 재미있다. 그려한건, 이것이면 이것은거운거운 영화..정말 잘한 느낌을로, 잘한 느낌을 보고와 정말 재미있다. 같은 구절이 나온다" width="100%">
</picture>

<kbd>[다음: 감성 분류 ▶](#s4-clf)</kbd>

<details>
<summary>표로 보기</summary>

| 규모 | `이 영화는` 뒤에 greedy로 생성한 결과 | 관찰 |
| --- | --- | --- |
| Smoke (1 epoch) | `이 영화는� �������� ��� ������ …` | 대부분 깨진 글자(`�`)다 |
| Light (5 epoch) | `이 영화는건가 있는 이영화는건는 이야기 영화. 계 그리고에 이야기`<br/>`정말이는건`<br/>`정말이 있는건가 있었다면 계이가` | "정말", "이야기", "있는" 같은 **단어 조각**이 나온다. 문장은 아직 되지 않는다 |
| Basic (1 epoch) | `이 영화는가고가고이해이나이나이 이에가고이가고한가고이가지이 이에고도는가 …` | "가고"를 되풀이한다 |
| Basic (2 epoch) | `이 영화는 잘한 느낌을 보고 그려운거운거운가...이 아니라, 이것은 이지. 정말 재미있다. 그려한건, 이것이면 이것은거운거운 영화..정말 잘한 느낌을` | "잘한 느낌을 보고", "정말 재미있다."처럼 띄어쓰기와 문장부호가 맞는 **구절**이 나온다. 문장 전체의 뜻은 아직 이어지지 않는다 |

</details>

- **Smoke에 `�`가 많은 이유**: vocabulary에 글자 하나를 온전히 담은 token이 적고, 67 step만 학습해 byte 조각을 글자 경계에 맞게 잇지 못한다.

- **Smoke의 생성 길이 4 → 44**: context(32)를 넘어도 앞을 잘라 가며 이어 붙인다는 것을 확인했다.

<sub>모두 `generate_text_simple`의 greedy 결과다. 새 token은 Smoke 40개(셀 41, prompt 4개 뒤에 붙임), Light 40개(셀 56), Basic은 epoch 끝마다 50개(셀 52)다. Basic에서는 `�`가 나오지 않았다.</sub>

<a id="s4-clf"></a>

<br/>

### 감성 분류: 아직 찍는 수준 근처 (Smoke 49.69%, Light 56.25%)

| backbone | 학습 | train loss | validation loss | validation 정확도 |
| --- | --- | --- | --- | ---: |
| Smoke | 2 epoch | 0.700 → 0.691 | 0.732 → 0.699 | 49.69% |
| Light | 3 epoch | 0.797 → 0.480 | 0.848 → 0.712 | 56.25% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/clf-light-loss-dark.png">
  <img src="images/clf-light-loss-light.png" alt="Light backbone 감성 분류의 loss와 정확도. train loss는 0.797에서 0.480으로 내려가지만 validation loss는 0.848에서 0.712로 ln 2 = 0.693 근처에 머문다. epoch별 정확도는 train 60.00%, 62.50%, 67.50%, validation 53.75%, 56.56%, 56.25%다" width="100%">
</picture>

<kbd>[다음: 5절 번외 ▶](#s5)</kbd>

- **Smoke backbone**: 49.69%는 둘 중 하나를 찍는 수준이고, loss도 `ln(2)` = 0.693 근처다. **분류를 배웠다고 볼 수 없다.** train·eval loop가 끝까지 도는지만 확인했다.

- **Light backbone**: 56.25%는 찍는 수준(50%)을 조금 넘는 정도이고, **과대적합 쪽으로 가고 있다**. train loss는 0.797 → 0.480으로 내려갔는데 validation loss는 `ln(2)` 근처(0.685\~0.731)에 머문다. 정확도도 train은 7.5%p 오르는데(60.00% → 67.50%) validation은 2.5%p만 오른다(53.75% → 56.25%).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/clf-predictions-dark.png">
  <img src="images/clf-predictions-light.png" alt="validation 데이터 앞 5개 리뷰에 대한 두 backbone의 예측. 개재미없다. 감독의 연출력의 한계(정답 부정)는 Smoke 부정, Light 긍정. 이제서야 보게된 대 명작 연출미가 정말 훌륭하다(정답 긍정)는 Smoke 부정, Light 긍정. 소주미라클을 만들어라(정답 부정)는 Smoke 긍정, Light 부정. 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요(정답 긍정)는 Smoke 긍정, Light 긍정. 블랙 코미디가 싫어요(정답 부정)는 Smoke 긍정, Light 부정. Smoke backbone은 5개 중 2개, Light backbone은 5개 중 4개를 맞혔다" width="100%">
</picture>

<details>
<summary>표로 보기</summary>

| 정답 | Smoke backbone 예측 | Light backbone 예측 | 리뷰 |
| --- | --- | --- | --- |
| 부정 | 부정 | 긍정 | 개재미없다. 감독의 연출력의 한계 |
| 긍정 | 부정 | 긍정 | 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! |
| 부정 | 긍정 | 부정 | 소주미라클을 만들어라 |
| 긍정 | 긍정 | 긍정 | 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. |
| 부정 | 긍정 | 부정 | 블랙 코미디가 싫어요. |

</details>

<details>
<summary>학습 설정과 epoch별 수치</summary>

**Smoke backbone** (셀 47)

| 항목 | 값 |
| --- | --- |
| backbone | Smoke 사전 학습 checkpoint (`data/smoke_ckpt.pth`) |
| 데이터 | train 2,000개, validation 500개, `max_length` 32 |
| 학습 조건 | 2 epoch, batch 16, lr 5e-4, weight decay 0.1 |
| 학습 parameter | 50,050 / 전체 121,090 |
| loss (train / validation) | 0.700 / 0.732 → 0.691 / 0.699 |
| 관찰 정확도 (train / validation) | 1 epoch 뒤 48.75% / 49.69%, 2 epoch 뒤 55.00% / 49.69% |

**Light backbone** (셀 50)

| 항목 | 값 |
| --- | --- |
| backbone | Light 사전 학습 checkpoint (`data/light_ckpt.pth`) |
| 데이터 | train 4,000개, validation 800개, `max_length` 64 |
| 학습 조건 | 3 epoch, batch 16, lr 5e-4, weight decay 0.1 |
| 학습 parameter | 198,402 / 전체 532,482 |
| loss (train / validation) | 0.797 / 0.848 → 0.480 / 0.712 |
| 관찰 정확도 (train / validation) | 1 epoch 뒤 60.00% / 53.75%, 2 epoch 뒤 62.50% / 56.56%, 3 epoch 뒤 67.50% / 56.25% |

</details>

<sub>Smoke backbone은 셀 47, Light backbone은 셀 50의 출력이다. 관찰 정확도는 전체 데이터가 아니라 평가 batch 5개(train 80개, validation 320개)로 잰 값이다.</sub>

---

<a id="s5"></a>

# 5. 번외

과제가 정한 실행 범위 밖에서 따로 확인한 결과다.

### 실행 환경 비교: seed가 같아도 장치가 다르면 Light·Basic 결과가 달라진다

같은 seed(42)·config로 세 장치에서 실행했다. 나는 Windows **CPU**, 팀원 두 명은 macOS **MPS**와 Windows **CUDA**다. MPS 수치와 실험은 [MPS 팀원 REPORT 4.1절][r-sylee], CUDA 수치와 실험은 [CUDA 팀원 REPORT 4절][r-jun]에서 가져왔다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/env-diff-dark.png">
  <img src="images/env-diff-light.png" alt="같은 seed 42에서 drop_rate 0.0인 Smoke는 장치 난수를 쓰지 않아 세 장치의 결과가 소수점까지 같다(val loss 4.434, 정확도 49.69%). drop_rate 0.1인 Light와 Basic은 dropout mask가 장치마다 달라져 결과가 갈린다(Light 정확도 CPU 56.25%, MPS 59.69%, CUDA 59.38%)" width="100%">
</picture>

<kbd>[다음: Basic 10 epoch ▶](#s5-basic)</kbd>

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

<a id="s5-basic"></a>

<br/>

### Basic을 GPU로 10 epoch 학습하면 validation loss가 5.491까지 내려간다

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

<sub>각 epoch 안의 마지막 평가 값이다(200 step마다 평가, 1 epoch = 392 step). 2 epoch 값(6.739 / 6.804)이 4절의 CPU 값(6.759 / 6.805)과 조금 다른 것은 위의 장치 차이 때문이다.</sub>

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

<a id="s6"></a>

# 6. 참고와 AI 사용

| 출처 | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 『밑바닥부터 만들면서 배우는 LLM』 | Day별 범위는 [1. 8일 진행 순서](#s1)에 있음. 그림 4-15(GPT 모델 구조)를 참고해 Day별 위치 그림을 이 저장소의 모듈 이름으로 새로 그림 | | 노트북의 작은 tensor 실험 |
| AI (Claude) | 개념 질문: BPE, 슬라이딩 윈도, 임베딩, attention, `sqrt(D)`, mask, multi-head, LayerNorm, 숏컷, logits, cross entropy, 학습 루프 | 교재의 해당 절을 먼저 읽음 | 핵심 질문에 내 말로 답한 뒤 틀린 부분을 다시 설명. 노트북 실험으로 확인 |
| AI (Claude) | Day 2: 내가 쓴 `merge_pair`, `train`이 실패한 이유. 정답 코드가 아니라 원인과 힌트만 요청 | 직접 구현하고 pytest 실행 | `test_bpe.py` 17 passed, 손계산과 일치 |
| AI (Claude) | Day 4: 구현 코드 리뷰(dropout 위치). Day 5: mask를 넘기는 방법 | 직접 구현 | `test_attention_practice.py` 10 passed, `test_attention.py` 12 passed |
| AI (Claude) | Day 8 `last_token_logits`: 빈칸 4개짜리 실습 스크립트와 단계별 힌트를 받아 한 줄씩 작성<br/>Day 8 `prepare_for_classification`: 교재 6.5 코드를 바탕으로 쓰고, `in_features`의 뜻과 `emb_dim`을 얻는 힌트를 받음 | 교재 6.5 읽기, `prepare_for_classification` 먼저 작성 | `test_finetune.py` 11 passed <!-- TODO: 실습 스크립트를 직접 실행해 확인한 내용 --> |
| AI (Claude) | [5. 번외](#s5): Basic GPU 실행 스크립트(`images/basic_gpu_run.py`) 작성, 장치별 결과 차이의 원인을 코드로 설명, 그림 작성 | <!-- TODO: 먼저 시도한 것 --> | 두 팀원의 실험과 대조, GPU 실행 로그와 수치 대조 |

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
