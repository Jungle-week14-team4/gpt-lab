"""보조 실험: 학습할 때 causal mask를 끄면 어떻게 되는가 (PRESENTATION.md 3장, 그림 nomask-loss).

src/attention.py의 MultiHeadAttention.forward에 causal_mask=False를 넘겨 Smoke 모델을 학습한다.
  실험 A: 다음 token을 앞에서 전혀 예측할 수 없는 무작위 token 수열 (400 step)
  실험 B: 이 파일에서 만든 짧은 리뷰 문장 (300 step)
"생성 조건" = 앞 16개 token만 넣고 마지막 위치로 17번째 token을 맞히기 (뒤 token을 볼 수 없는 상황).

실행: python images/experiment_nomask.py      (저장소 맨 위에서. 결과는 images/experiment_nomask_output.txt)
"""
import math, random, sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F
import attention
from bpe import BPETokenizer
from configs import SMOKE_CONFIG
from model import GPTModel, generate_text_simple

T, V = SMOKE_CONFIG["context_length"], SMOKE_CONFIG["vocab_size"]
MASK = {"on": True}
_orig = attention.MultiHeadAttention.forward
attention.MultiHeadAttention.forward = lambda self, x, causal_mask=True, **kw: _orig(self, x, causal_mask=MASK["on"], **kw)


def windows(ids, stride=8):
    ids = torch.as_tensor(ids)
    starts = range(0, len(ids) - T - 1, stride)
    return torch.stack([ids[i:i + T] for i in starts]), torch.stack([ids[i + 1:i + T + 1] for i in starts])


def run(Xtr, Ytr, Xva, Yva, mask_on, steps, batch, lr, log_at):
    MASK["on"] = mask_on
    torch.manual_seed(0)
    m = GPTModel(SMOKE_CONFIG)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1)
    g = torch.Generator().manual_seed(1)
    hist = []
    for step in range(steps):
        idx = torch.randint(0, len(Xtr), (batch,), generator=g)
        opt.zero_grad()
        loss = F.cross_entropy(m(Xtr[idx]).flatten(0, 1), Ytr[idx].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step in log_at:
            hist.append((step, round(loss.item(), 3)))
    m.eval()
    with torch.no_grad():
        val_all = F.cross_entropy(m(Xva).flatten(0, 1), Yva.flatten()).item()
        lg = m(Xva[:, :16])[:, -1, :]
        gen_loss = F.cross_entropy(lg, Yva[:, 15]).item()
        gen_acc = (lg.argmax(-1) == Yva[:, 15]).float().mean().item()
    return m, hist, val_all, gen_loss, gen_acc


# ---- 실험 A: 무작위 token ----
g = torch.Generator().manual_seed(0)
Xtr, Ytr = windows(torch.randint(4, V, (20000,), generator=g))
Xva, Yva = windows(torch.randint(4, V, (4000,), generator=g))
print(f"A 무작위 token: train window {len(Xtr)}, val window {len(Xva)}, ln({V - 4}) = {math.log(V - 4):.3f}")
for name, flag in (("mask 켬", True), ("mask 끔", False)):
    _, hist, va, gl, ga = run(Xtr, Ytr, Xva, Yva, flag, 400, 8, 3e-3, (0, 100, 200, 399))
    print(f"A [{name}] train loss {hist} | val loss(모든 위치) {va:.3f} | 생성 조건 loss {gl:.3f}, 정답률 {ga:.1%}")

# ---- 실험 B: 직접 만든 짧은 리뷰 문장 ----
tok = BPETokenizer(vocab_size=300).load(ROOT / "data" / "nsmc_bpe_vocab_smoke.json")
random.seed(0)
subj = ["이 영화는", "그 배우는", "이 드라마는", "음악이", "결말이", "연출이"]
adj = ["정말 재미있다", "너무 지루했다", "생각보다 좋았다", "조금 아쉬웠다", "최고였다", "별로였다"]
end = [".", "!", " ㅋㅋ", "..."]
corpus = lambda n: " ".join(f"{random.choice(subj)} {random.choice(adj)}{random.choice(end)}" for _ in range(n))
Xtr, Ytr = windows(tok.encode(corpus(400)))
Xva, Yva = windows(tok.encode(corpus(80)))
print(f"B 리뷰 문장: train window {len(Xtr)}, val window {len(Xva)}")
for name, flag in (("mask 켬", True), ("mask 끔", False)):
    m, hist, va, gl, ga = run(Xtr, Ytr, Xva, Yva, flag, 300, 4, 1e-3, (0, 100, 200, 299))
    out = generate_text_simple(m, torch.tensor([tok.encode("이 영화는")]), 20, T)
    print(f"B [{name}] train loss {hist} | val loss(모든 위치) {va:.3f} | 생성 조건 loss {gl:.3f}, 정답률 {ga:.0%}")
    print(f"B [{name}] greedy 생성: {tok.decode(out[0].tolist())!r}")
