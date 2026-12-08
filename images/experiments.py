"""REPORT.md 보조 실험. 노트북에 없는 수치(그림 6종과 표)를 src/ 코드로 다시 계산한다.

실행: python images/experiments.py        (저장소 맨 위에서. 결과는 images/experiments_output.txt)
출력은 REPORT.md의 "보조 실험" 표와 images/make_figs.py의 숫자에 그대로 쓰였다.
"""
import math, sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn as nn
from bpe import BPETokenizer
from model import GELU

torch.set_printoptions(precision=4, sci_mode=False)

# ---- E1. Smoke vocabulary로 본 token 조각 (그림 hangul-bytes, last-position) ----
tok = BPETokenizer(vocab_size=300).load(ROOT / "data" / "nsmc_bpe_vocab_smoke.json")
for s in ["한글", "이 영화는"]:
    ids = tok.encode(s)
    print("E1", repr(s), "bytes", list(s.encode("utf-8")), "ids", ids,
          "pieces", [tok.id_to_token[i] for i in ids])

# ---- E2. mask를 0으로 채울 때와 -inf로 채울 때 (그림 mask-fill) ----
for name, row in [("zero", [2.0, 1.0, 0.0]), ("-inf", [2.0, 1.0, float("-inf")])]:
    print("E2", name, [round(v, 3) for v in torch.softmax(torch.tensor(row), -1).tolist()])
p = torch.softmax(torch.tensor([2.0, 1.0, 3.0]), -1)
print("E2 softmax 후 0으로 지움", [round(v, 3) for v in p[:2].tolist()], "합", round(p[:2].sum().item(), 3))

# ---- E3. head 분리: 곧바로 view vs view 후 transpose (그림 head-split) ----
x = torch.tensor([[[0, 1, 2, 3], [10, 11, 12, 13], [20, 21, 22, 23]]])   # (B=1, T=3, d_out=4)
B, T, H, D = 1, 3, 2, 2
print("E3 wrong", x.view(B, H, T, D)[0].tolist())
right = x.view(B, T, H, D).transpose(1, 2)
print("E3 right", right[0].tolist(), "contiguous", right.is_contiguous())
back = right.contiguous().transpose(1, 2)
try:
    back.view(B, T, H * D)
except RuntimeError as e:
    print("E3 view 오류:", str(e)[:60])
print("E3 복원", torch.equal(back.contiguous().view(B, T, H * D), x))

# ---- E4. sqrt(D) scaling: D별 score 표준편차, 최대 weight, gradient (표) ----
torch.manual_seed(0)
for Dk in [3, 64, 768]:
    q, k = torch.randn(1000, 6, Dk), torch.randn(1000, 6, Dk)
    s = q @ k.transpose(-2, -1)
    for name, sc in [("raw", s), ("scaled", s / Dk ** 0.5)]:
        sc = sc.clone().requires_grad_(True)
        w = torch.softmax(sc, -1)
        w[..., 0].sum().backward()
        print(f"E4 D={Dk:4d} {name:6s} std={sc.std().item():6.2f} "
              f"max_w={w.max(-1).values.mean().item():.2f} grad={sc.grad.abs().mean().item():.4f}")

# ---- E5. shortcut 유무에 따른 층별 gradient (그림 shortcut-gradient, 교재 4.4와 같은 5층 신경망) ----
class DeepNet(nn.Module):
    def __init__(self, sizes, use_shortcut):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.ModuleList(
            [nn.Sequential(nn.Linear(sizes[i], sizes[i + 1]), GELU()) for i in range(len(sizes) - 1)])

    def forward(self, x):
        for layer in self.layers:
            out = layer(x)
            x = x + out if (self.use_shortcut and x.shape == out.shape) else out
        return x

for use in [False, True]:
    torch.manual_seed(123)
    net = DeepNet([3, 3, 3, 3, 3, 1], use)
    loss = nn.MSELoss()(net(torch.tensor([[1.0, 0.0, -1.0]])), torch.tensor([[0.0]]))
    loss.backward()
    print("E5 shortcut" if use else "E5 no-shortcut",
          [round(net.layers[i][0].weight.grad.abs().mean().item(), 4) for i in range(5)])

# ---- E6. GELU와 ReLU 값 (그림 gelu-relu) ----
g = GELU()
xs = torch.tensor([-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0])
print("E6 x   ", xs.tolist())
print("E6 gelu", [round(v, 3) for v in g(xs).tolist()])
print("E6 relu", torch.relu(xs).tolist())

# ---- E7. BPE 경계 입력 (REPORT 2.1, 5장) ----
from bpe import get_pair_counts, merge_pair
print("E7 get_pair_counts([5, 5, 5])", get_pair_counts([5, 5, 5]), "| [7]", get_pair_counts([7]))
print("E7 merge_pair([7], (1, 2), 99)", merge_pair([7], (1, 2), 99), "| []", merge_pair([], (1, 2), 99))
src = [5, 5, 5]
print("E7 merge_pair([5, 5, 5], (5, 5), 99)", merge_pair(src, (5, 5), 99), "| 원본", src)

# ---- E8. Day 7: 마지막 위치 logits와 context 길이 (REPORT 2.4, 그림 last-position) ----
from configs import SMOKE_CONFIG
from model import GPTModel
torch.manual_seed(0)
gpt = GPTModel(SMOKE_CONFIG).eval()
prompt = torch.tensor([tok.encode("이 영화는")])
with torch.no_grad():
    lg = gpt(prompt)
print("E8 prompt", tuple(prompt.shape), "logits", tuple(lg.shape), "마지막 위치", tuple(lg[:, -1, :].shape))
too_long = torch.zeros(1, SMOKE_CONFIG["context_length"] + 1, dtype=torch.long)
try:
    gpt(too_long)
    print("E8 길이 33 입력: 오류 없음")
except Exception as e:
    print("E8 길이 33 입력:", type(e).__name__, str(e)[:60])
print("E8 자른 뒤", tuple(gpt(too_long[:, -SMOKE_CONFIG["context_length"]:]).shape))
