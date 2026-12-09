"""REPORT.md·PRESENTATION.md 보조 실험. 노트북에 없는 수치(그림과 표)를 src/ 코드로 다시 계산한다.
E11~E16은 tests/의 테스트 하나씩과 같은 입력을 넣은 것이다(PRESENTATION.md의 테스트 케이스 그림).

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

# ---- E9. Day 7: "이 영화는" 한 문장의 logits와 loss, 학습 전과 60 step 후 (PRESENTATION Day 7) ----
import torch.nn.functional as F
from train import calc_loss_batch
ids = tok.encode("이 영화는")
x9, y9 = torch.tensor([ids[:-1]]), torch.tensor([ids[1:]])
torch.manual_seed(0)
m9 = GPTModel(SMOKE_CONFIG)
def e9(tag):
    m9.eval()
    with torch.no_grad():
        lg = m9(x9)
        p = torch.softmax(lg, dim=-1)
        pc = [p[0, t, y9[0, t]].item() for t in range(3)]
        ce = F.cross_entropy(lg.flatten(0, 1), y9.flatten()).item()
    print("E9", tag, "위치 0 logits[5, 260, 272, 295]", [round(lg[0, 0, k].item(), 2) for k in (5, 260, 272, 295)],
          "argmax", lg[0].argmax(-1).tolist())
    print("E9", tag, "정답 확률", [round(v, 4) for v in pc], "-ln", [round(-math.log(v), 3) for v in pc],
          "평균", round(sum(-math.log(v) for v in pc) / 3, 4), "F.cross_entropy", round(ce, 4))
    m9.train()
e9("학습 전")
opt9 = torch.optim.AdamW(m9.parameters(), lr=3e-3)
for _ in range(60):
    opt9.zero_grad(); calc_loss_batch(x9, y9, m9, torch.device("cpu")).backward(); opt9.step()
e9("60 step 후")
lg16, tg16 = torch.randn(2, 8, 300, generator=torch.Generator().manual_seed(0)), torch.randint(0, 300, (2, 8), generator=torch.Generator().manual_seed(1))
try:
    F.cross_entropy(lg16, tg16)
except Exception as e:
    print("E9 (2, 8, 300)을 펼치지 않고 넣으면:", type(e).__name__, str(e)[:60])
print("E9 펼친 shape", tuple(lg16.flatten(0, 1).shape), tuple(tg16.flatten().shape))

# ---- E10. Day 8: 동결 범위와 마지막 non-pad 위치 (PRESENTATION Day 8, 그림 freeze-params, last-nonpad) ----
from configs import LIGHT_CONFIG, BASIC_CONFIG
from finetune import prepare_for_classification, last_token_logits
n_of = lambda mod: sum(p.numel() for p in mod.parameters())
for name, cfg in (("Smoke", SMOKE_CONFIG), ("Light", LIGHT_CONFIG), ("Basic", BASIC_CONFIG)):
    torch.manual_seed(0)
    m = prepare_for_classification(GPTModel(cfg))
    tot = n_of(m); tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"E10 {name}: 사전 학습 모델 {n_of(GPTModel(cfg)):,} | 분류 모델 전체 {tot:,} | 학습 가능 {tr:,} ({tr / tot:.1%})")
    if name == "Smoke":
        parts = [("tok_emb", m.tok_emb), ("pos_emb", m.pos_emb), ("앞쪽 블록", m.trf_blocks[:-1]),
                 ("마지막 블록", m.trf_blocks[-1]), ("final_norm", m.final_norm), ("out_head", m.out_head)]
        for pn, mod in parts:
            print(f"E10   {pn}: {n_of(mod):,} | 학습 가능: {all(p.requires_grad for p in mod.parameters())}")
        print("E10   logits shape", tuple(m(torch.zeros(4, 8, dtype=torch.long)).shape))
torch.manual_seed(0)
m10 = prepare_for_classification(GPTModel(SMOKE_CONFIG)).eval()
lab = torch.tensor([[268, 260, 295, 272, 0, 0, 0, 0], [15, 42, 0, 0, 0, 0, 0, 0], [0] * 8])
print("E10 non-pad 개수", (lab != 0).sum(dim=-1).tolist(), "→ 마지막 위치", ((lab != 0).sum(dim=-1) - 1).clamp(min=0).tolist())
pad4, pad12 = torch.tensor([ids + [0] * 4]), torch.tensor([ids + [0] * 12])
with torch.no_grad():
    r = lambda t: [round(v, 4) for v in t.tolist()]
    print("E10 같은 문장, pad 4개 :", "last_token_logits", r(last_token_logits(m10, pad4)[0]), "| [:, -1, :]", r(m10(pad4)[0, -1]))
    print("E10 같은 문장, pad 12개:", "last_token_logits", r(last_token_logits(m10, pad12)[0]), "| [:, -1, :]", r(m10(pad12)[0, -1]))

# ---- E11. Day 4 테스트 케이스: tests/test_attention_practice.py의 test_matches_hand_calculation (그림 test-day4) ----
# 테스트와 같은 입력(T = 3, D = 2, query = key = value = x)을 넣고, 테스트가 기대하는 값과 나란히 찍는다.
from attention_practice import scaled_dot_product_attention
x11 = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
out11, w11 = scaled_dot_product_attention(x11, x11, x11)
score11 = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 2.0]])      # 테스트에 적힌 손계산 score (x @ x^T)
expect11 = torch.softmax(score11 / math.sqrt(2), dim=-1)
r3 = lambda t: [[round(v, 3) for v in row] for row in t.tolist()]
print("E11 x @ x^T", (x11[0] @ x11[0].T).tolist(), "| / sqrt(2)", r3(score11 / math.sqrt(2)))
print("E11 weight (내 코드)", r3(w11[0]))
print("E11 weight (테스트 기대값)", r3(expect11))
print("E11 weight 최대 차이", f"{(w11[0] - expect11).abs().max().item():.1e}", "| 행 합", [round(v, 3) for v in w11[0].sum(-1).tolist()])
print("E11 context (내 코드)", r3(out11[0]), "| 기대값과 최대 차이", f"{(out11[0] - expect11 @ x11[0]).abs().max().item():.1e}")

# ==== E12~E16. Day별 테스트 케이스 (PRESENTATION "테스트 결과", 그림 test-day3 ~ test-day8) ====
# tests/의 테스트 하나와 같은 입력을 src/ 코드에 넣는다. 테스트가 seed 없이 무작위 입력을 쓰는 곳은 seed를 0으로 고정했다.
CFG_TEST = dict(vocab_size=200, context_length=32, emb_dim=32, n_heads=4, n_layers=2, drop_rate=0.0, qkv_bias=False)   # tests/conftest.py의 GPT_CONFIG_TEST
CFG_TINY = dict(vocab_size=64, context_length=16, emb_dim=16, n_heads=4, n_layers=1, drop_rate=0.0, qkv_bias=False)    # tests/conftest.py의 GPT_CONFIG_TINY
r4 = lambda t: [round(v, 4) for v in t.tolist()]
first = lambda o: o[0] if isinstance(o, tuple) else o

# ---- E12. Day 3: test_number_of_samples (token 33개, max_length 8, stride 8) ----
from dataset import GPTDatasetV1
class IdTok:                       # tests/test_dataset.py의 IdTokenizer와 같다
    def encode(self, ids):
        return list(ids)
ds12 = GPTDatasetV1(list(range(33)), IdTok(), max_length=8, stride=8)
print("E12 token 33개, max_length 8, stride 8 → 샘플 수", len(ds12))
for i in range(len(ds12)):
    xi, yi = ds12[i]
    print(f"E12   샘플 {i}: input {xi[0].item()}~{xi[-1].item()} | target {yi[0].item()}~{yi[-1].item()}")
print("E12 token 8개, max_length 8, stride 1 → 샘플 수", len(GPTDatasetV1(list(range(8)), IdTok(), max_length=8, stride=1)))

# ---- E13. Day 5: test_changing_future_does_not_change_past (위치 5~7을 바꾼다) ----
from attention import MultiHeadAttention
torch.manual_seed(0)
m13 = MultiHeadAttention(d_in=32, d_out=32, context_length=16, dropout=0.0, num_heads=4).eval()
x13a = torch.randn(1, 8, 32)
x13b = x13a.clone()
x13b[0, 5:] = torch.randn(3, 32)
with torch.no_grad():
    for tag, kw in (("mask 켬", {}), ("mask 끔", {"causal_mask": False})):
        d13 = (first(m13(x13a, **kw)) - first(m13(x13b, **kw))).abs().amax(dim=-1)[0]
        print("E13", tag, "위치별 |출력 차이| 최대", [round(v, 3) for v in d13.tolist()], "| 위치 0~4 최대", f"{d13[:5].max().item():.1e}")

# ---- E14. Day 6: test_shortcut_keeps_input_when_sublayers_output_zero ----
from model import TransformerBlock
torch.manual_seed(0)
blk14 = TransformerBlock(CFG_TEST).eval()
x14 = torch.randn(2, 6, 32)
with torch.no_grad():
    print("E14 그대로일 때 |블록 출력 - 입력| 최대", round((blk14(x14) - x14).abs().max().item(), 3))
    last_ff14 = [l for l in blk14.ff.layers if isinstance(l, nn.Linear)][-1]
    for lin in (blk14.att.out_proj, last_ff14):
        lin.weight.zero_(); lin.bias.zero_()
    out14 = blk14(x14)
    print("E14 out_proj와 ff의 마지막 Linear를 0으로: attention 출력 최대 절댓값", first(blk14.att(blk14.norm1(x14))).abs().max().item(),
          "| ff 출력 최대 절댓값", blk14.ff(blk14.norm2(x14)).abs().max().item())
    print("E14 입력 x[0, 0, :4]", r4(x14[0, 0, :4]), "| 블록 출력[0, 0, :4]", r4(out14[0, 0, :4]),
          "| |블록 출력 - 입력| 최대", f"{(out14 - x14).abs().max().item():.1e}")

# ---- E15. Day 7: test_target_position_alignment (정답의 위치를 맞춘 것과 섞은 것) ----
torch.manual_seed(0)
m15 = GPTModel(CFG_TEST).eval()
x15 = torch.randint(0, 200, (3, 8))
with torch.no_grad():
    best15 = m15(x15).argmax(dim=-1)
    shuf15 = best15.transpose(0, 1).reshape(3, 8)
    la15 = calc_loss_batch(x15, best15, m15, torch.device("cpu")).item()
    lb15 = calc_loss_batch(x15, shuf15, m15, torch.device("cpu")).item()
print("E15 logits shape", tuple(m15(x15).shape), "| 위치를 맞춘 정답 loss", round(la15, 4), "| 위치를 섞은 정답 loss", round(lb15, 4),
      "| ln(200)", round(math.log(200), 4), "| 두 정답이 같은 칸", int((best15 == shuf15).sum()), "/ 24")

# ---- E16. Day 8: test_uses_last_non_pad_position (같은 문장, pad 3개와 5개) ----
torch.manual_seed(0)
m16 = prepare_for_classification(GPTModel(CFG_TINY), num_classes=2).eval()
short16, long16 = torch.tensor([[5, 6, 7, 0, 0, 0]]), torch.tensor([[5, 6, 7, 0, 0, 0, 0, 0]])
with torch.no_grad():
    a16, b16 = last_token_logits(m16, short16, 0), last_token_logits(m16, long16, 0)
    print("E16 pad 3개:", "last_token_logits", r4(a16[0]), "| [:, -1, :]", r4(m16(short16)[0, -1]))
    print("E16 pad 5개:", "last_token_logits", r4(b16[0]), "| [:, -1, :]", r4(m16(long16)[0, -1]))
    print("E16 last_token_logits 차이 최대", f"{(a16 - b16).abs().max().item():.1e}", "| shape", tuple(a16.shape),
          "| [:, -1, :] 차이 최대", round((m16(short16)[0, -1] - m16(long16)[0, -1]).abs().max().item(), 4))

# ---- E17. Day 4: 노트북 셀 21과 같은 코드로 score를 다시 계산 (그림 sqrt-d-scaling의 score 행) ----
torch.manual_seed(0)
D = 64
q, k = torch.randn(1, 5, D), torch.randn(1, 5, D)
raw = (q @ k.transpose(-2, -1))[0, 0]
r3 = lambda v: [round(x, 3) for x in v.tolist()]
print("E17 score", r3(raw), "| score / sqrt(D)", r3(raw / math.sqrt(D)))
print("E17 weight: 나눈 뒤", r3(torch.softmax(raw / math.sqrt(D), -1)), "| 나누지 않고", r3(torch.softmax(raw, -1)))

# ---- E18. Day 5: 학습된 Smoke 모델의 head별 attention weight (그림 head-weights) ----
# data/smoke_ckpt.pth는 노트북 셀 40이 저장한 checkpoint다(저장소에는 올리지 않는 파일). 없으면 건너뛴다.
# 입력은 "하다가는"이다. Smoke vocabulary에서 하(281), 다(267), 가(284), 는(272)이 각각 token 하나라서
# token 하나가 글자 하나로 떨어진다. E18~E21이 모두 이 입력을 쓴다.
from configs import SMOKE_CONFIG
from model import GPTModel
ckpt18 = ROOT / "data" / "smoke_ckpt.pth"
if ckpt18.exists():
    m18 = GPTModel(SMOKE_CONFIG)
    m18.load_state_dict(torch.load(ckpt18, map_location="cpu")["model_state_dict"])
    m18.eval()
    ids18 = tok.encode("하다가는")
    x18 = torch.tensor([ids18])
    with torch.no_grad():
        h18 = m18.drop_emb(m18.tok_emb(x18) + m18.pos_emb(torch.arange(x18.shape[1])))
        blk18 = m18.trf_blocks[0]
        ctx18, w18 = blk18.att(blk18.norm1(h18), return_attention_weights=True)
    print("E18 입력", [tok.id_to_token[i].decode("utf-8") for i in ids18], "| ids", ids18, "| weight shape", tuple(w18.shape), "| head_dim", blk18.att.head_dim, "| 출력 shape", tuple(ctx18.shape))
    for hd in range(w18.shape[1]):
        print("E18 첫 블록 head", hd, "마지막 token의 weight", r3(w18[0, hd, -1]))
else:
    print("E18 건너뜀: data/smoke_ckpt.pth 없음")

# ---- E19. Day 4: 같은 모델에서 token 하나의 query·key·value, 그리고 weight × value (그림 qkv-roles, weighted-sum) ----
# E18과 같은 입력("하다가는")을 쓴다. head 0은 d_out 64칸 중 앞 16칸이다(view(B, T, H, D)의 첫 구간).
# Day 4 함수 scaled_dot_product_attention에 head 0의 query, key, value를 직접 넣어 E18의 head 0 weight와 같은지도 본다.
if ckpt18.exists():
    att19 = blk18.att
    Hd19 = att19.head_dim
    with torch.no_grad():
        x19 = blk18.norm1(h18)                                                  # (1, 4, 64) attention에 들어가는 벡터
        Q19, K19, V19 = att19.W_query(x19), att19.W_key(x19), att19.W_value(x19)
        q19, k19, v19 = Q19[..., :Hd19], K19[..., :Hd19], V19[..., :Hd19]       # head 0
        ctx19, w19 = scaled_dot_product_attention(q19, k19, v19, att19.mask[:4, :4])
    print("E19 shape: x", tuple(x19.shape), "| query, key, value 각각", tuple(Q19.shape), "| head 0", tuple(q19.shape))
    print('E19 "는"의 x 앞 4칸', r3(x19[0, -1, :4]))
    print('E19 "는"의 query 앞 4칸', r3(Q19[0, -1, :4]), "| key 앞 4칸", r3(K19[0, -1, :4]), "| value 앞 4칸", r3(V19[0, -1, :4]))
    print('E19 Day 4 함수로 계산한 head 0 "는"의 weight', r3(w19[0, -1]),
          "| E18(MultiHeadAttention)과 최대 차이", f"{(w19[0] - w18[0, 0]).abs().max().item():.1e}")
    for j in range(4):
        print("E19 token", j, "의 value 앞 4칸 (head 0)", r3(v19[0, j, :4]))
    print('E19 "는"의 context_vec 앞 4칸 (head 0, out_proj 전)', r3(ctx19[0, -1, :4]),
          "| weight @ value를 직접 더한 값과 최대 차이", f"{(ctx19[0, -1] - (w19[0, -1, :, None] * v19[0]).sum(0)).abs().max().item():.1e}")
else:
    print("E19 건너뜀: data/smoke_ckpt.pth 없음")

# ---- E20. Day 4: 같은 모델에서 query와 key를 점곱해 만든 score (그림 qk-score) ----
# E19의 head 0 query, key를 그대로 쓴다. query는 마지막 token "는", key는 token 네 개다.
# score를 sqrt(head_dim) = 4로 나눠 softmax하면 E19의 weight와 같은지도 본다.
if ckpt18.exists():
    with torch.no_grad():
        s20 = q19 @ k19.transpose(-2, -1)                                       # (1, 4, 4) 행은 query, 열은 key
    print("E20 score shape", tuple(s20.shape), '| "는"의 query 앞 4칸 (head 0)', r3(q19[0, -1, :4]))
    for j in range(4):
        print("E20 token", j, "의 key 앞 4칸 (head 0)", r3(k19[0, j, :4]),
              '| "는"의 query와 점곱(16칸)', round((q19[0, -1] * k19[0, j]).sum().item(), 3))
    print('E20 "는" 행의 score', r3(s20[0, -1]), "| sqrt(16)으로 나눈 값", r3(s20[0, -1] / math.sqrt(Hd19)))
    print('E20 softmax한 weight', r3(torch.softmax(s20[0, -1] / math.sqrt(Hd19), -1)),
          "| E19의 weight와 최대 차이", f"{(torch.softmax(s20[0, -1] / math.sqrt(Hd19), -1) - w19[0, -1]).abs().max().item():.1e}")
else:
    print("E20 건너뜀: data/smoke_ckpt.pth 없음")

# ---- E21. Day 6: 같은 모델의 FeedForward에 token 하나를 넣은 값 (그림 gelu-relu) ----
# 첫 블록의 ff.layers(Linear → GELU → Linear)를 한 단계씩 따라간다. 입력은 attention sublayer 뒤에 norm2를 지난 벡터다.
# 그림은 "는"의 첫 Linear 뒤 256칸을 GELU 곡선 위에 점으로 찍는다. 그래서 256칸을 모두 출력한다.
if ckpt18.exists():
    with torch.no_grad():
        h21 = h18 + blk18.att(blk18.norm1(h18))                                 # attention sublayer 뒤 (eval이라 dropout 없음)
        x21 = blk18.norm2(h21)                                                  # (1, 4, 64) FeedForward에 들어가는 벡터
        lin1_21, gelu21, lin2_21 = blk18.ff.layers
        a21 = lin1_21(x21); g21 = gelu21(a21); o21 = lin2_21(g21)
        diff21 = (o21 - blk18.ff(x21)).abs().max().item()
    a21n, g21n = a21[0, -1], g21[0, -1]                                         # 마지막 token "는"
    print("E21 shape: 입력", tuple(x21.shape), "| 첫 Linear 뒤", tuple(a21.shape), "| GELU 뒤", tuple(g21.shape), "| 출력", tuple(o21.shape),
          "| ff(x)와 최대 차이", f"{diff21:.1e}")
    print('E21 "는"의 첫 Linear 뒤 256칸: 음수', int((a21n < 0).sum()), "칸, 양수", int((a21n > 0).sum()), "칸",
          "| 최소", round(a21n.min().item(), 3), "최대", round(a21n.max().item(), 3))
    print('E21 "는"의 GELU 뒤 256칸: 최소', round(g21n.min().item(), 3), "최대", round(g21n.max().item(), 3),
          "| 음수였던 칸의 GELU 뒤 범위", round(g21n[a21n < 0].min().item(), 3), "~", round(g21n[a21n < 0].max().item(), 3))
    print('E21 "는"의 첫 Linear 뒤 256칸', r3(a21n))
else:
    print("E21 건너뜀: data/smoke_ckpt.pth 없음")

# ---- E22. Day 7: 학습 한 step을 단계별로 본 값 (그림 train-step) ----
# E9와 같은 문장("이 영화는"), 같은 시작 모델(seed 0), 같은 optimizer(AdamW, lr 3e-3)로 한 step만 밟는다.
# 순서는 train_model_simple과 같다: zero_grad → loss → backward → clip(max_norm 1.0, SMOKE_TRAIN의 grad_clip) → step.
# logits에 retain_grad를 걸어 정답 칸의 gradient(= (정답 확률 - 1) / 위치 수)도 본다.
torch.manual_seed(0)
m22 = GPTModel(SMOKE_CONFIG)
opt22 = torch.optim.AdamW(m22.parameters(), lr=3e-3)
def e22_probs():
    with torch.no_grad():
        lg = m22(x9)
    p = torch.softmax(lg, dim=-1)
    return lg, [p[0, t, y9[0, t]].item() for t in range(3)], F.cross_entropy(lg.flatten(0, 1), y9.flatten()).item()
lg22a, pc22a, ce22a = e22_probs()
gnorm = lambda: math.sqrt(sum((p.grad ** 2).sum().item() for p in m22.parameters() if p.grad is not None))
opt22.zero_grad()
print("E22 ① zero_grad 뒤 gradient가 있는 parameter 수", sum(p.grad is not None for p in m22.parameters()))
lg22 = m22(x9); lg22.retain_grad()
loss22 = F.cross_entropy(lg22.flatten(0, 1), y9.flatten())
print("E22 ② loss", round(loss22.item(), 4), "| 정답 확률", [round(v, 4) for v in pc22a])
loss22.backward()
gc22 = [lg22.grad[0, t, y9[0, t]].item() for t in range(3)]
print("E22 ③ backward 뒤 gradient 전체 크기", round(gnorm(), 4),
      "| parameter", sum(p.numel() for p in m22.parameters()), "개 모두 gradient 있음", all(p.grad is not None for p in m22.parameters()))
print("E22 ③ 정답 칸 logits의 gradient", [round(v, 4) for v in gc22],
      "| (정답 확률 - 1) / 3", [round((v - 1) / 3, 4) for v in pc22a],
      "| 위치 0의 정답 아닌 299칸 gradient 합", round(lg22.grad[0, 0].sum().item() - gc22[0], 4))
total22 = torch.nn.utils.clip_grad_norm_(m22.parameters(), max_norm=1.0)
print("E22 ④ clip: 전체 크기", round(total22.item(), 4), "→", round(gnorm(), 4))
w_before = m22.out_head.weight.detach().clone()
opt22.step()
print("E22 ⑤ step: out_head.weight가 바뀐 크기 평균", round((m22.out_head.weight.detach() - w_before).abs().mean().item(), 5), "| lr", 3e-3)
lg22b, pc22b, ce22b = e22_probs()
print("E22 ⑤ 정답 칸 logit", [round(lg22a[0, t, y9[0, t]].item(), 3) for t in range(3)], "→", [round(lg22b[0, t, y9[0, t]].item(), 3) for t in range(3)])
print("E22 ⑤ 정답 확률", [round(v, 4) for v in pc22a], "→", [round(v, 4) for v in pc22b])
print("E22 ⑤ loss", round(ce22a, 4), "→", round(ce22b, 4))
