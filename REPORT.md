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

**왜 필요한가**

- 임베딩 표와 `out_head`의 크기가 vocabulary 크기로 고정되므로 텍스트를 유한한 token ID로 바꿔야 한다.
- 단어 단위는 한국어 조사·어미 때문에 vocabulary가 폭발하고, byte 단위는 수열이 너무 길어진다. byte-level BPE는 byte에서 시작해 자주 붙는 조각만 합치는 절충안이라 `<unk>`가 사실상 필요 없다.

**BPE의 "학습"이 만드는 것**

- 결과물은 순서가 있는 `merges`와 사전 `id_to_token`, `token_to_id`뿐이다. loss·역전파 없이 빈도로 고르는 탐욕 알고리즘이며, 모델 학습 중에는 바뀌지 않는다.

**`get_pair_counts`**

```python
def get_pair_counts(ids: list[int]) -> dict[tuple[int, int], int]:
    ids_len = len(ids)
    token_pair = {}

    if not ids:
        print("빈 배열")
        return token_pair

    for i in range(ids_len - 1):
        pair = (ids[i], ids[i+1])
        if pair in token_pair:
            token_pair[pair] += 1
        else:
            token_pair[pair] = 1

    return token_pair
```

- 겹치는 pair도 위치마다 따로 센다(`[5, 5, 5]` → `{(5, 5): 2}`). 길이 0·1 입력은 `{}`를 반환한다.

**`merge_pair`**

```python
def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    ids_idx = 0
    ids_len = len(ids)
    temp = []

    while ids_idx < ids_len:
        if ids_idx == ids_len - 1:
            temp.append(ids[ids_idx])
            break
        elif (ids[ids_idx], ids[ids_idx + 1]) == pair:
            temp.append(new_id)
            ids_idx += 2
        else:
            temp.append(ids[ids_idx])
            ids_idx += 1

    return temp
```

- 셀 때와 달리 왼쪽부터 겹치지 않게 치환한다(`[5, 5, 5]` → `[99, 5]`). 입력은 바꾸지 않고 새 리스트를 반환한다.
- 인덱스를 1칸 또는 2칸씩 옮겨야 해서 `while`을 썼고, `IndexError`를 막으려고 끝 확인을 pair 비교보다 앞에 뒀다.

**`train` 병합 루프**

```text
counts = get_pair_counts(ids)
→ 가장 많은 pair 선택 (동률이면 ID가 작은 pair)
→ 가장 큰 빈도가 2 미만이면 중단 (return self)
→ new_id = len(self.id_to_token)
→ new_token = 두 token의 bytes를 이어 붙인 값
→ id_to_token, token_to_id, merges 세 곳 갱신
→ ids = merge_pair(ids, pair, new_id)
```

```python
    def train(self, corpus: str):
...
        while len(self.id_to_token) < self.vocab_size:
            # raise NotImplementedError("BPETokenizer.train의 병합 루프를 구현하세요.")

            token_pair = get_pair_counts(ids)

            biggest_pair_count = 0
            biggest_pair = (0, 0)
            for pair in token_pair:
                if token_pair[pair] > biggest_pair_count or (token_pair[pair] == biggest_pair_count and pair < biggest_pair):
                    biggest_pair_count = token_pair[pair]
                    biggest_pair = pair

            if biggest_pair_count < 2:
                return self
            
            new_id = len(self.id_to_token)
            new_token = self.id_to_token[biggest_pair[0]] + self.id_to_token[biggest_pair[1]]

            self.id_to_token[new_id] = new_token
            self.token_to_id[new_token] = new_id
            self.merges.append(biggest_pair)

            ids = merge_pair(ids, biggest_pair, new_id)
```

- **동률 처리**: 빈도가 더 크거나, 같으면서 `pair < biggest_pair`(튜플은 앞 원소부터 비교)일 때 교체한다. docstring의 `key=lambda p: (counts[p], -p[0], -p[1])`와 같은 규칙이고, 이를 지켜야 `data/*.json`과 같은 vocabulary가 나온다.
- **새 ID·새 token**: 새 ID는 현재 사전 크기 `len(self.id_to_token)`(260, 261, …)이고, 새 token은 두 ID를 더한 값이 아니라 두 bytes를 이어 붙인 값이다(`b"a" + b"a" = b"aa"`).
- **수열 갱신·멈춤**: 병합 결과를 `ids`에 다시 담아 다음 반복에서 새 token이 포함된 pair를 센다. 목표 크기에 도달하거나 최대 빈도가 2 미만이면 멈추고, 이때도 `self`를 반환한다.

**함께 정리한 개념**

- **ID 규칙**: 특수 token 0~3, byte 4~259, 이후 병합 순서대로 ID를 붙인다. `encode`는 byte부터 시작하므로 텍스트 속 `<pad>` 글자는 ID 0이 되지 않는다.
- **한글과 decode**: 한글은 3byte라 병합 중간에 반쪽 글자 token이 생길 수 있어, 모든 bytes를 이어 붙인 뒤 마지막에 한 번만 decode한다.
- **GPT-2와의 차이**: GPT-2는 단어 단위로 먼저 나눈 뒤 병합하지만, 이 과제는 코퍼스 전체를 한 수열로 다뤄 공백을 넘는 병합이 생길 수 있다.

**검증 (`pytest tests/test_bpe.py -v`: 17 passed, `python tools/selfcheck.py --day 2`: 통과)**

| 테스트 | 입력 | 기대 결과 | 결과 |
|---|---|---|---|
| `TestGetPairCounts` (3개) | `[1, 2, 1, 2, 3]` / `[]`, `[7]` / `[5, 5, 5]` | `{(1,2): 2, (2,1): 1, (2,3): 1}` / `{}` / `{(5,5): 2}` | PASSED |
| `TestMergePair` (4개) | `[1, 2, 1, 2, 3]`, `(1, 2)` / `[5, 5, 5]`, `(5, 5)` / 없는 pair / 원본 보존 | `[99, 99, 3]` / `[99, 5]` / `[1, 2, 3]` / 입력 불변 | PASSED |
| `TestTrain::test_merges_match_hand_calculation` | `"aaabdaaabac"`, vocab 300 | merges `[(101,101), (101,102), (260,261)]`, 사전 크기 263 | PASSED |
| `TestTrain::test_new_token_bytes_and_ids` | 같은 코퍼스 | 260~262 = `b"aa"`, `b"ab"`, `b"aaab"` | PASSED |
| `TestTrain::test_encode_uses_learned_merges` | 같은 코퍼스 | `[262, 104, 262, 101, 103]` | PASSED |
| `TestTrain::test_stops_at_vocab_size` | vocab 261 | merges `[(101,101)]`, 사전 크기 261 | PASSED |
| `TestTokenizerIntegration` (6개) | 특수 ID, vocab 증가, 한글·영문 round-trip 3종, save·load | ID 0~3 / 260 초과 / 원문 복원 / 같은 encode 결과 | PASSED |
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

- 실행 환경 (로컬 CPU / Colab GPU 등):
- loss curve: (이미지 첨부)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
- 감성 분류 loss, 관찰 정확도, 예측 예시:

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
