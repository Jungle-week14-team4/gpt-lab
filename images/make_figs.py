"""gpt-lab REPORT.md용 그림 생성 (Day 2~7, 13종 × 라이트·다크).

수치 출처
  - gpt-lab.ipynb(커밋 f30406f)의 셀 출력: bpe-merge, hangul-bytes, sqrt-d-scaling, causal-mask-weights,
    attention-arcs, tiny-batch-overfit, smoke-loss
  - 과제 문서 예시 [10, 11, 12, 13, 14]: next-token-window
  - images/experiments.py의 출력(src/ 코드로 다시 계산): mask-fill, head-split, shortcut-gradient,
    gelu-relu, last-position

실행: python images/make_figs.py images      (저장소 맨 위에서)
"""
import math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)
for f in ("Regular", "Bold"):
    fm.fontManager.addfont(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc")
plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  s1="#257de0", s2="#f47230", tint="#cce3fd", box="#f3f3f3", on_s1="#ffffff"),
    "dark": dict(surface="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 s1="#338ced", s2="#e76624", tint="#0e3d7e", box="#1c2128", on_s1="#ffffff"),
}


def canvas(T, w, h, xlim, ylim):
    fig = plt.figure(figsize=(w, h), dpi=200, facecolor=T["surface"])
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_facecolor(T["surface"])
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")
    return fig, ax


def title(ax, T, x, y, main, sub=None):
    ax.text(x, y, main, color=T["ink"], fontsize=15, fontweight="bold", va="top", ha="left")
    if sub:
        ax.text(x, y - 0.62, sub, color=T["ink2"], fontsize=10.5, va="top", ha="left")


def box(ax, x, y, w, h, fc, ec, text=None, tc=None, fs=12, lw=1.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fc, ec=ec, lw=lw))
    if text is not None:
        ax.text(x + w / 2, y + h / 2, text, color=tc, fontsize=fs, ha="center", va="center",
                fontweight="bold" if bold else "normal")


def style_axes(ax, T):
    ax.set_facecolor(T["surface"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(T["axis"])
    ax.tick_params(colors=T["ink2"], length=0, labelsize=10)
    ax.grid(axis="y", color=T["grid"], lw=1); ax.set_axisbelow(True)


# ---------- 1. BPE 병합 과정 ----------
def fig_bpe(T, path):
    fig, ax = canvas(T, 9, 4.9, (0, 18), (0, 9.8))
    title(ax, T, 0.5, 9.4, 'BPE 병합: "aaabdaaabac"', "한 번 반복할 때마다 가장 자주 붙어 나온 쌍 하나를 새 token으로 합친다")
    rows = [
        ("시작", ["a", "a", "a", "b", "d", "a", "a", "a", "b", "a", "c"], None, "byte 11개"),
        ("병합 1", ["aa", "a", "b", "d", "aa", "a", "b", "a", "c"], "aa", "260 = aa  ·  (a, a) 4회로 최다"),
        ("병합 2", ["aa", "ab", "d", "aa", "ab", "a", "c"], "ab", "261 = ab  ·  2회 동률 → 작은 ID"),
        ("병합 3", ["aaab", "d", "aaab", "a", "c"], "aaab", "262 = aaab  ·  (260, 261) 2회"),
    ]
    x0, unit, gap, h = 2.4, 0.82, 0.12, 0.95
    for r, (lab, toks, new, note) in enumerate(rows):
        y = 6.9 - r * 1.55
        ax.text(0.5, y + h / 2, lab, color=T["ink"], fontsize=11.5, va="center", fontweight="bold")
        x = x0
        for t in toks:
            w = unit * len(t) - gap
            if t == new:
                box(ax, x, y, w, h, T["s1"], T["s1"], t, T["on_s1"], 12, bold=True)
            elif len(t) > 1:
                box(ax, x, y, w, h, T["tint"], T["tint"], t, T["ink"], 12)
            else:
                box(ax, x, y, w, h, T["box"], T["axis"], t, T["ink"], 12)
            x += unit * len(t)
        ax.text(x0 + unit * 11 + 0.5, y + h / 2, note, color=T["ink2"], fontsize=10.5, va="center")
    # 마지막 줄 token ID
    x = x0
    for t, i in zip(["aaab", "d", "aaab", "a", "c"], [262, 104, 262, 101, 103]):
        ax.text(x + (unit * len(t) - gap) / 2, 6.9 - 3 * 1.55 - 0.35, str(i), color=T["ink2"], fontsize=10, ha="center", va="center")
        x += unit * len(t)
    ax.text(x0 + unit * 11 + 0.5, 6.9 - 3 * 1.55 - 0.35, "← encode 결과 (token ID)", color=T["ink2"], fontsize=10, va="center")
    # 범례
    lx, ly = 0.5, 0.45
    for fc, ec, lab in [(T["s1"], T["s1"], "이번에 합친 token"), (T["tint"], T["tint"], "앞에서 합친 token"), (T["box"], T["axis"], "byte")]:
        box(ax, lx, ly, 0.5, 0.42, fc, ec)
        ax.text(lx + 0.68, ly + 0.21, lab, color=T["ink2"], fontsize=10, va="center")
        lx += 4.2
    fig.savefig(path, facecolor=T["surface"]); plt.close(fig)


# ---------- 2. 슬라이딩 윈도 ----------
def fig_window(T, path):
    fig, ax = canvas(T, 9, 5.2, (0, 18), (0, 10.4))
    title(ax, T, 0.5, 10.0, "input과 target은 한 칸 차이", "token IDs = [10, 11, 12, 13, 14], max_length = 3, stride = 1")
    ids = [10, 11, 12, 13, 14]
    x0, w, step, h = 5.0, 1.5, 1.9, 0.9
    cx = lambda c: x0 + c * step
    y = 7.6
    ax.text(0.5, y + h / 2, "token IDs", color=T["ink"], fontsize=11.5, va="center", fontweight="bold")
    for c, v in enumerate(ids):
        box(ax, cx(c), y, w, h, T["box"], T["axis"], str(v), T["ink"], 13)
    for s, ytop in ((0, 5.9), (1, 2.9)):
        yi, yt = ytop, ytop - 1.55
        ax.text(0.5, yi + h / 2, f"시작 {s}", color=T["ink"], fontsize=11.5, va="center", fontweight="bold")
        ax.text(2.3, yi + h / 2, "input", color=T["ink2"], fontsize=10.5, va="center")
        ax.text(2.3, yt + h / 2, "target", color=T["ink2"], fontsize=10.5, va="center")
        for k in range(3):
            box(ax, cx(s + k), yi, w, h, T["s1"], T["s1"], str(ids[s + k]), T["on_s1"], 13, bold=True)
            box(ax, cx(s + k + 1), yt, w, h, T["surface"], T["s2"], str(ids[s + k + 1]), T["ink"], 13, lw=2)
            ax.add_patch(FancyArrowPatch((cx(s + k) + w / 2, yi - 0.05), (cx(s + k + 1) + w / 2 - 0.25, yt + h + 0.05),
                                         arrowstyle="-|>", mutation_scale=11, lw=1.2, color=T["ink2"]))
    ax.text(cx(4) + w + 0.4, 5.9 - 0.33, "각 위치의 정답은\n바로 다음 token", color=T["ink2"], fontsize=10.5, va="center", linespacing=1.5)
    fig.savefig(path, facecolor=T["surface"]); plt.close(fig)


# ---------- 3. sqrt(D) scaling ----------
def fig_scaling(T, path):
    scaled = [0.129, 0.102, 0.365, 0.117, 0.287]
    raw = [0.0, 0.0, 0.873, 0.0, 0.127]
    fig = plt.figure(figsize=(9, 4.3), dpi=200, facecolor=T["surface"])
    fig.text(0.04, 0.945, "sqrt(D)로 나누지 않으면 softmax가 한 칸으로 쏠린다", color=T["ink"], fontsize=15, fontweight="bold", va="top")
    fig.text(0.04, 0.855, "D = 64, query 하나가 key 5개에 준 attention weight (노트북 Day 4 실험)", color=T["ink2"], fontsize=10.5, va="top")
    for i, (vals, name) in enumerate([(scaled, "score / sqrt(D) 후 softmax"), (raw, "나누지 않고 softmax")]):
        ax = fig.add_axes([0.11 + i * 0.47, 0.11, 0.38, 0.6]); ax.set_facecolor(T["surface"])
        ax.set_xlim(0, 1.0); ax.set_ylim(4.6, -0.6)
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color(T["axis"])
        ax.set_xticks([]); ax.set_yticks(range(5)); ax.set_yticklabels([f"key {k}" for k in range(5)])
        ax.tick_params(colors=T["ink2"], length=0, labelsize=10.5)
        for k, v in enumerate(vals):
            if v > 0:
                ax.add_patch(FancyBboxPatch((0, k - 0.22), v, 0.44, boxstyle="round,pad=0,rounding_size=0.018", fc=T["s1"], ec="none", mutation_aspect=8))
                ax.add_patch(Rectangle((0, k - 0.22), min(v, 0.03), 0.44, fc=T["s1"], ec="none"))
            ax.text(v + 0.025, k, f"{v:.3f}", color=T["ink"], fontsize=10.5, va="center")
        ax.set_title(name, color=T["ink"], fontsize=11.5, loc="left", pad=8, fontweight="bold")
    fig.savefig(path, facecolor=T["surface"]); plt.close(fig)


# ---------- 4. causal mask 적용 전후 attention weight ----------
W_ON = [[1.0, 0, 0, 0, 0], [0.432, 0.568, 0, 0, 0], [0.448, 0.283, 0.269, 0, 0],
        [0.228, 0.232, 0.277, 0.263, 0], [0.151, 0.234, 0.270, 0.231, 0.114]]
W_OFF = [[0.195, 0.249, 0.189, 0.214, 0.155], [0.174, 0.228, 0.224, 0.211, 0.164], [0.218, 0.138, 0.131, 0.161, 0.352],
         [0.181, 0.184, 0.220, 0.208, 0.206], [0.151, 0.234, 0.270, 0.231, 0.114]]


def fig_causal(T, path):
    fig = plt.figure(figsize=(9, 5.5), dpi=200, facecolor=T["surface"])
    fig.text(0.04, 0.955, "causal mask를 켜면 미래 위치의 weight가 0이 된다", color=T["ink"], fontsize=15, fontweight="bold", va="top")
    fig.text(0.04, 0.88, "MultiHeadAttention head 0의 attention weight (T = 5). 원의 넓이 = weight, 각 행의 합 = 1", color=T["ink2"], fontsize=10.5, va="top")
    for p, (W, name, masked) in enumerate([(W_ON, "causal_mask=True", True), (W_OFF, "causal_mask=False", False)]):
        ax = fig.add_axes([0.1 + p * 0.47, 0.1, 0.385, 0.385 * 9 / 5.5]); ax.set_facecolor(T["surface"])
        ax.set_xlim(-0.5, 4.5); ax.set_ylim(4.5, -0.5); ax.set_aspect("equal")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.xaxis.tick_top()
        ax.tick_params(colors=T["ink2"], length=0, labelsize=10.5)
        ax.set_xlabel("key 위치", color=T["ink2"], fontsize=10.5, labelpad=6); ax.xaxis.set_label_position("top")
        if p == 0:
            ax.set_ylabel("query 위치", color=T["ink2"], fontsize=10.5, labelpad=6)
        for i in range(5):
            for j in range(5):
                future = j > i
                ax.add_patch(Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fc=T["grid"] if (masked and future) else T["surface"], ec=T["grid"], lw=1))
                w = W[i][j]
                if w > 0:
                    ax.add_patch(Circle((j, i - 0.1), 0.34 * math.sqrt(w), fc=T["s1"], ec="none"))
                ax.text(j, i + 0.33, f"{w:.2f}" if w > 0 else "0", color=T["ink"] if w > 0 else T["ink2"], fontsize=8.5, ha="center", va="center")
        ax.text(-0.5, 4.85, name, color=T["ink"], fontsize=11.5, va="center")
        if masked:
            ax.add_patch(Rectangle((2.35, 4.69), 0.3, 0.3, fc=T["grid"], ec=T["grid"], clip_on=False))
            ax.text(2.78, 4.85, "가려진 미래 위치", color=T["ink2"], fontsize=9.5, va="center")
    fig.savefig(path, facecolor=T["surface"]); plt.close(fig)


# ---------- 5. attention arc: 위치 3이 참고하는 위치 ----------
def fig_arcs(T, path):
    fig, ax = canvas(T, 9, 3.7, (0, 18), (0, 7.4))
    title(ax, T, 0.5, 7.0, "위치 3은 0~3만 참고한다", "선의 굵기 = attention weight (causal_mask=True, head 0의 query 3 행)")
    w, h, step, x0, y = 2.2, 1.0, 3.3, 1.4, 1.9
    cx = lambda c: x0 + c * step + w / 2
    weights = [0.228, 0.232, 0.277, 0.263, 0.0]
    for c in range(5):
        is_q = c == 3
        box(ax, x0 + c * step, y, w, h, T["tint"] if is_q else T["box"], T["s1"] if is_q else T["axis"], f"위치 {c}", T["ink"], 12, lw=2 if is_q else 1.2, bold=is_q)
    land = [0.2, -0.25, -0.7]
    for c in range(3):
        ax.add_patch(FancyArrowPatch((cx(3) + land[c], y + h + 0.08), (cx(c), y + h + 0.08), connectionstyle="arc3,rad=0.42",
                                     arrowstyle="-", lw=weights[c] * 22, color=T["s1"], capstyle="round"))
        ax.text(cx(c), y - 0.5, f"{weights[c]:.3f}", color=T["ink"], fontsize=11, ha="center", va="center")
    ax.text(cx(3), y - 0.5, "자기 자신 0.263", color=T["ink"], fontsize=11, ha="center", va="center")
    ax.text(cx(3), y - 1.05, "query", color=T["ink2"], fontsize=10, ha="center", va="center")
    ax.add_patch(FancyArrowPatch((cx(3) + 0.65, y + h + 0.08), (cx(4), y + h + 0.08), connectionstyle="arc3,rad=-0.6",
                                 arrowstyle="-", lw=1.4, color=T["axis"], linestyle=(0, (4, 3))))
    ax.text(cx(4), y - 0.5, "0", color=T["ink2"], fontsize=11, ha="center", va="center")
    ax.text(cx(4), y - 1.05, "미래 위치: 가림", color=T["ink2"], fontsize=10, ha="center", va="center")
    fig.savefig(path, facecolor=T["surface"]); plt.close(fig)


# ---------- 6. tiny-batch overfit ----------
def fig_overfit(T, path):
    steps = [0, 50, 100, 150, 200]
    loss = [5.7183, 0.0134, 0.0063, 0.0041, 0.0030]
    fig = plt.figure(figsize=(9, 4.4), dpi=200, facecolor=T["surface"])
    fig.text(0.04, 0.95, "tiny-batch overfit: 같은 batch를 반복하면 loss가 0에 가까워진다", color=T["ink"], fontsize=15, fontweight="bold", va="top")
    fig.text(0.04, 0.86, "batch 2 × 길이 8 하나를 200 step 반복 (AdamW, lr 3e-3). 50 step마다 기록한 값", color=T["ink2"], fontsize=10.5, va="top")
    ax = fig.add_axes([0.08, 0.14, 0.86, 0.6]); style_axes(ax, T)
    ax.axhline(math.log(300), color=T["axis"], lw=1)
    ax.text(200, math.log(300) + 0.18, "ln 300 = 5.704 (아무것도 모르는 모델의 loss)", color=T["ink2"], fontsize=10, ha="right", va="bottom")
    ax.plot(steps, loss, color=T["s1"], lw=2, solid_capstyle="round", solid_joinstyle="round", marker="o", ms=8, mec=T["surface"], mew=2, clip_on=False, zorder=5)
    ax.text(8, 5.22, "5.718", color=T["ink"], fontsize=11, va="center", fontweight="bold")
    ax.text(200, 0.42, "0.0030", color=T["ink"], fontsize=11, ha="right", va="center", fontweight="bold")
    ax.text(54, 0.45, "0.0134", color=T["ink"], fontsize=10.5, ha="left", va="center")
    ax.set_xlim(-8, 208); ax.set_ylim(0, 6.6); ax.set_xticks(steps); ax.set_yticks([0, 2, 4, 6])
    ax.set_xlabel("step", color=T["ink2"], fontsize=10.5); ax.set_ylabel("loss", color=T["ink2"], fontsize=10.5)
    fig.savefig(path, facecolor=T["surface"]); plt.close(fig)


# ---------- 7. Smoke 학습 곡선 ----------
def fig_smoke(T, path):
    steps = [0, 20, 40, 60]
    tr = [5.750, 4.825, 4.483, 4.556]
    va = [5.802, 4.879, 4.498, 4.434]
    fig = plt.figure(figsize=(9, 4.4), dpi=200, facecolor=T["surface"])
    fig.text(0.04, 0.95, "Smoke 1 epoch: ln 300 근처에서 출발해 함께 내려간다", color=T["ink"], fontsize=15, fontweight="bold", va="top")
    fig.text(0.04, 0.86, "5천 자 · vocab 300 · context 32 · 파라미터 140,160개 · 67 step 중 20 step마다 평가", color=T["ink2"], fontsize=10.5, va="top")
    ax = fig.add_axes([0.08, 0.14, 0.78, 0.6]); style_axes(ax, T)
    ax.axhline(math.log(300), color=T["axis"], lw=1)
    ax.text(60, math.log(300) + 0.03, "ln 300 = 5.704", color=T["ink2"], fontsize=10, ha="right", va="bottom")
    ax.plot(steps, tr, color=T["s1"], lw=2, marker="o", ms=8, mec=T["surface"], mew=2, label="train", solid_capstyle="round")
    ax.plot(steps, va, color=T["s2"], lw=2, marker="o", ms=8, mec=T["surface"], mew=2, label="validation", solid_capstyle="round")
    ax.text(62.5, 4.556 + 0.03, "train 4.556", color=T["ink"], fontsize=10.5, va="center")
    ax.text(62.5, 4.434 - 0.03, "validation 4.434", color=T["ink"], fontsize=10.5, va="center")
    ax.set_xlim(-3, 61.5); ax.set_ylim(4.2, 6.0); ax.set_xticks(steps); ax.set_yticks([4.5, 5.0, 5.5, 6.0])
    ax.set_xlabel("step", color=T["ink2"], fontsize=10.5); ax.set_ylabel("loss", color=T["ink2"], fontsize=10.5)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False, fontsize=10.5, handlelength=1.6)
    for t in leg.get_texts():
        t.set_color(T["ink2"])
    fig.savefig(path, facecolor=T["surface"]); plt.close(fig)



# ---------- 8. 한글이 byte를 거쳐 BPE token이 되는 과정 ----------
def fig_hangul(T, path):
    fig, ax = canvas(T, 9, 4.9, (0, 18), (0, 9.8))
    title(ax, T, 0.5, 9.4, '"한"은 token 하나로 합쳐지고 "글"은 byte 3개로 남는다',
          'Smoke vocabulary(5천 자, 어휘 300개, merge 40개)로 "한글"을 encode한 결과')
    x0, w, step, h = 3.6, 1.4, 1.65, 0.95
    cx = lambda c: x0 + c * step
    rows = [("UTF-8 byte", [237, 149, 156, 234, 184, 128], "한 글자 = 3 byte"),
            ("byte token ID", [241, 153, 160, 238, 188, 132], "byte 값 + 4 (0~3은 특수 token)")]
    y = 6.75
    ax.text(0.5, y + h / 2, "글자", color=T["ink"], fontsize=11.5, va="center", fontweight="bold")
    for c, ch in ((0, "한"), (3, "글")):
        box(ax, cx(c), y, step * 2 + w, h, T["surface"], T["axis"], ch, T["ink"], 14, bold=True)
    for r, (lab, vals, note) in enumerate(rows):
        y = 5.2 - r * 1.55
        ax.text(0.5, y + h / 2, lab, color=T["ink"], fontsize=11.5, va="center", fontweight="bold")
        for c, v in enumerate(vals):
            box(ax, cx(c), y, w, h, T["box"], T["axis"], str(v), T["ink"], 12)
        ax.text(cx(5) + w + 0.45, y + h / 2, note, color=T["ink2"], fontsize=10.5, va="center")
    y = 5.2 - 2 * 1.55
    ax.text(0.5, y + h / 2, "BPE token ID", color=T["ink"], fontsize=11.5, va="center", fontweight="bold")
    box(ax, cx(0), y, step * 2 + w, h, T["s1"], T["s1"], "296", T["on_s1"], 13, bold=True)
    for c, v in zip((3, 4, 5), (238, 188, 132)):
        box(ax, cx(c), y, w, h, T["box"], T["axis"], str(v), T["ink"], 12)
    ax.text(cx(5) + w + 0.45, y + h / 2, "merge 40개를 순서대로 적용", color=T["ink2"], fontsize=10.5, va="center")
    lx, ly = 0.5, 0.5
    for fc, ec, lab in [(T["s1"], T["s1"], "merge로 합쳐진 token"), (T["box"], T["axis"], "byte token (합칠 merge가 없음)")]:
        box(ax, lx, ly, 0.5, 0.42, fc, ec)
        ax.text(lx + 0.68, ly + 0.21, lab, color=T["ink2"], fontsize=10, va="center")
        lx += 5.2
    fig.savefig(path, facecolor=T["surface"]); plt.close(fig)


# ---------- 9. mask를 0으로 채울 때와 -inf로 채울 때 ----------
def fig_maskfill(T, path):
    zero = [0.665, 0.245, 0.090]
    ninf = [0.731, 0.269, 0.0]
    labels = ["과거 token\n(score 2)", "과거 token\n(score 1)", "미래 token\n(가릴 칸)"]
    fig = plt.figure(figsize=(9, 3.9), dpi=200, facecolor=T["surface"])
    fig.text(0.04, 0.94, "0으로 채우면 미래 token이 weight 9%를 받는다", color=T["ink"], fontsize=15, fontweight="bold", va="top")
    fig.text(0.04, 0.84, "score 한 행 [2, 1, 미래]의 softmax.  exp(0) = 1 이지만 exp(-inf) = 0", color=T["ink2"], fontsize=10.5, va="top")
    for i, (vals, name) in enumerate([(zero, "미래 칸의 score를 0으로"), (ninf, "미래 칸의 score를 -inf로")]):
        ax = fig.add_axes([0.16 + i * 0.45, 0.1, 0.33, 0.56]); ax.set_facecolor(T["surface"])
        ax.set_xlim(0, 1.0); ax.set_ylim(2.6, -0.6)
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color(T["axis"])
        ax.set_xticks([]); ax.set_yticks(range(3)); ax.set_yticklabels(labels if i == 0 else ["", "", ""], linespacing=1.4)
        ax.tick_params(colors=T["ink2"], length=0, labelsize=10)
        for k, v in enumerate(vals):
            if v > 0:
                ax.add_patch(FancyBboxPatch((0, k - 0.2), v, 0.4, boxstyle="round,pad=0,rounding_size=0.018", fc=T["s1"], ec="none", mutation_aspect=8))
                ax.add_patch(Rectangle((0, k - 0.2), min(v, 0.03), 0.4, fc=T["s1"], ec="none"))
            ax.text(v + 0.025, k, f"{v:.3f}" if v > 0 else "0", color=T["ink"], fontsize=10.5, va="center")
        ax.set_title(name, color=T["ink"], fontsize=11.5, loc="left", pad=8, fontweight="bold")
    fig.savefig(path, facecolor=T["surface"]); plt.close(fig)


# ---------- 10. head 분리: 곧바로 view vs view 후 transpose ----------
def fig_headsplit(T, path):
    fig, ax = canvas(T, 9, 5.2, (0, 18), (0, 10.4))
    title(ax, T, 0.5, 10.0, "곧바로 view하면 한 head에 다른 token의 조각이 섞인다",
          "B = 1, T = 3, d_out = 4를 head 2개(D = 2)로 나눈다. 숫자의 십의 자리 = 온 token (0, 1, 2)")
    style = [(T["box"], T["axis"], T["ink"]), (T["tint"], T["tint"], T["ink"]), (T["s1"], T["s1"], T["on_s1"])]
    h = 0.85

    def pair(x, y, vals, w=1.9):
        fc, ec, tc = style[vals[0] // 10]
        box(ax, x, y, w, h, fc, ec, f"{vals[0]}  {vals[1]}", tc, 11.5)

    # 입력
    y = 7.3
    ax.text(0.5, y + h / 2, "입력 (B, T, d_out)", color=T["ink"], fontsize=11.5, va="center", fontweight="bold")
    for t in range(3):
        fc, ec, tc = style[t]
        x = 4.9 + t * 4.2
        box(ax, x, y, 3.8, h, fc, ec, "   ".join(str(10 * t + k) for k in range(4)), tc, 11.5)
        ax.text(x + 1.9, y + h + 0.3, f"token {t}", color=T["ink2"], fontsize=10, ha="center", va="center")
    # 두 방법
    panels = [(0.5, "view(B, H, T, D)", [[(0, 1), (2, 3), (10, 11)], [(12, 13), (20, 21), (22, 23)]],
               "틀림: head 0의 위치 1에 token 0의 뒤 절반이 들어간다"),
              (9.4, "view(B, T, H, D) → transpose(1, 2)", [[(0, 1), (10, 11), (20, 21)], [(2, 3), (12, 13), (22, 23)]],
               "맞음: head마다 token 0, 1, 2의 조각이 위치 순서대로")]
    for px, name, heads, note in panels:
        ax.text(px, 5.95, name, color=T["ink"], fontsize=11.5, va="center", fontweight="bold")
        for hd, row in enumerate(heads):
            y = 4.15 - hd * 1.25
            ax.text(px, y + h / 2, f"head {hd}", color=T["ink2"], fontsize=10.5, va="center")
            for c, vals in enumerate(row):
                pair(px + 1.75 + c * 2.1, y, vals)
        for c in range(3):
            ax.text(px + 1.75 + c * 2.1 + 0.95, 4.15 + h + 0.3, f"위치 {c}", color=T["ink2"], fontsize=10, ha="center", va="center")
        ax.text(px, 2.2, note, color=T["ink2"], fontsize=10, va="center")
    ax.plot([8.85, 8.85], [2.0, 6.2], color=T["grid"], lw=1)
    lx, ly = 0.5, 0.55
    for t in range(3):
        fc, ec, _ = style[t]
        box(ax, lx, ly, 0.5, 0.42, fc, ec)
        ax.text(lx + 0.68, ly + 0.21, f"token {t}에서 온 값", color=T["ink2"], fontsize=10, va="center")
        lx += 4.2
    fig.savefig(path, facecolor=T["surface"]); plt.close(fig)


# ---------- 11. shortcut 유무에 따른 층별 gradient ----------
def fig_shortcut(T, path):
    layers = [1, 2, 3, 4, 5]
    off = [0.0002, 0.0001, 0.0007, 0.0014, 0.0050]
    on = [0.2217, 0.2069, 0.3290, 0.2666, 1.3259]
    fig = plt.figure(figsize=(9, 4.6), dpi=200, facecolor=T["surface"])
    fig.text(0.04, 0.95, "숏컷이 없으면 입력 쪽 층의 gradient가 0.0002까지 줄어든다", color=T["ink"], fontsize=15, fontweight="bold", va="top")
    fig.text(0.04, 0.865, "Linear + GELU 5층 신경망의 층별 weight gradient(평균 절댓값). 세로축은 로그 눈금", color=T["ink2"], fontsize=10.5, va="top")
    ax = fig.add_axes([0.09, 0.14, 0.72, 0.6]); style_axes(ax, T)
    ax.set_yscale("log")
    ax.plot(layers, on, color=T["s1"], lw=2, marker="o", ms=8, mec=T["surface"], mew=2, label="숏컷 있음", solid_capstyle="round", clip_on=False, zorder=5)
    ax.plot(layers, off, color=T["s2"], lw=2, marker="o", ms=8, mec=T["surface"], mew=2, label="숏컷 없음", solid_capstyle="round", clip_on=False, zorder=5)
    ax.text(5.14, 1.3259, "숏컷 있음 1.3259", color=T["ink"], fontsize=10.5, va="center")
    ax.text(5.14, 0.0050, "숏컷 없음 0.0050", color=T["ink"], fontsize=10.5, va="center")
    ax.text(1.0, 0.2217 * 1.75, "0.2217", color=T["ink"], fontsize=10.5, ha="center", va="bottom")
    ax.text(1.0, 0.0002 * 1.75, "0.0002", color=T["ink"], fontsize=10.5, ha="center", va="bottom")
    ax.set_xlim(0.75, 5.1); ax.set_ylim(0.00005, 5)
    ax.set_xticks(layers); ax.set_xticklabels(["층 1\n(입력 쪽)", "층 2", "층 3", "층 4", "층 5\n(출력 쪽)"])
    ax.set_yticks([0.0001, 0.001, 0.01, 0.1, 1]); ax.set_yticklabels(["0.0001", "0.001", "0.01", "0.1", "1"])
    ax.minorticks_off()
    ax.set_ylabel("gradient", color=T["ink2"], fontsize=10.5)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False, fontsize=10.5, handlelength=1.6)
    for t in leg.get_texts():
        t.set_color(T["ink2"])
    fig.savefig(path, facecolor=T["surface"]); plt.close(fig)


# ---------- 12. GELU와 ReLU ----------
def fig_gelu(T, path):
    gelu = lambda x: 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))   # src/model.py GELU와 같은 식
    xs = [i / 50 for i in range(-150, 101)]
    fig = plt.figure(figsize=(9, 4.5), dpi=200, facecolor=T["surface"])
    fig.text(0.04, 0.95, "GELU는 0 근처에서 부드럽게 휘고, 음수에서도 값이 조금 남는다", color=T["ink"], fontsize=15, fontweight="bold", va="top")
    fig.text(0.04, 0.865, "src/model.py의 GELU(tanh 근사)와 ReLU.  x = -1에서 GELU = -0.159, ReLU = 0", color=T["ink2"], fontsize=10.5, va="top")
    ax = fig.add_axes([0.08, 0.14, 0.86, 0.6]); style_axes(ax, T)
    ax.axvline(0, color=T["axis"], lw=1); ax.axhline(0, color=T["axis"], lw=1)
    ax.plot(xs, [max(0.0, x) for x in xs], color=T["s2"], lw=2, label="ReLU", solid_capstyle="round")
    ax.plot(xs, [gelu(x) for x in xs], color=T["s1"], lw=2, label="GELU", solid_capstyle="round")
    ax.plot([-1], [gelu(-1)], marker="o", ms=8, color=T["s1"], mec=T["surface"], mew=2, zorder=6)
    ax.plot([-1], [0], marker="o", ms=8, color=T["s2"], mec=T["surface"], mew=2, zorder=6)
    ax.text(-1, gelu(-1) - 0.2, "GELU(-1) = -0.159", color=T["ink"], fontsize=10.5, ha="center", va="top")
    ax.text(-1, 0.16, "ReLU(-1) = 0", color=T["ink"], fontsize=10.5, ha="center", va="bottom")
    ax.text(1.02, gelu(1) - 0.12, "GELU(1) = 0.841", color=T["ink"], fontsize=10.5, ha="left", va="top")
    ax.plot([1], [gelu(1)], marker="o", ms=8, color=T["s1"], mec=T["surface"], mew=2, zorder=6)
    ax.set_xlim(-3, 2); ax.set_ylim(-0.6, 2.1); ax.set_xticks([-3, -2, -1, 0, 1, 2]); ax.set_yticks([0, 1, 2])
    ax.set_xlabel("입력 x", color=T["ink2"], fontsize=10.5); ax.set_ylabel("출력", color=T["ink2"], fontsize=10.5)
    leg = ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), ncol=2, frameon=False, fontsize=10.5, handlelength=1.6)
    for t in leg.get_texts():
        t.set_color(T["ink2"])
    fig.savefig(path, facecolor=T["surface"]); plt.close(fig)


# ---------- 13. 학습은 모든 위치, 생성은 마지막 위치 ----------
def fig_lastpos(T, path):
    fig, ax = canvas(T, 9, 5.5, (0, 18), (0, 11.0))
    title(ax, T, 0.5, 10.6, "생성할 때는 마지막 위치의 logits만 쓴다",
          'prompt "이 영화는" = Smoke token 4개. 위치마다 "그 위치 다음 token"의 점수 300개(logits)가 나온다')
    x0, w, step, h = 4.3, 2.9, 3.3, 1.0
    cx = lambda c: x0 + c * step
    ids = [268, 260, 295, 272]
    piece = ["이", "공백 + 영의 첫 byte", "영의 나머지 + 화", "는"]
    y = 7.3
    ax.text(0.5, y + h / 2, "입력 token", color=T["ink"], fontsize=11.5, va="center", fontweight="bold")
    for c in range(4):
        box(ax, cx(c), y, w, h, T["box"], T["axis"], str(ids[c]), T["ink"], 13)
        ax.text(cx(c) + w / 2, y + h + 0.32, f"위치 {c}", color=T["ink2"], fontsize=10, ha="center", va="center")
        ax.text(cx(c) + w / 2, y - 0.33, piece[c], color=T["ink2"], fontsize=9.5, ha="center", va="center")
    y2 = 4.35
    ax.text(0.5, y2 + h / 2 + 0.22, "이 위치의", color=T["ink"], fontsize=11.5, va="center", fontweight="bold")
    ax.text(0.5, y2 + h / 2 - 0.3, "logits가 맞히는 것", color=T["ink"], fontsize=11.5, va="center", fontweight="bold")
    for c in range(4):
        ax.add_patch(FancyArrowPatch((cx(c) + w / 2, y - 0.62), (cx(c) + w / 2, y2 + h + 0.08),
                                     arrowstyle="-|>", mutation_scale=11, lw=1.2, color=T["ink2"]))
        if c < 3:
            box(ax, cx(c), y2, w, h, T["surface"], T["s2"], f"다음 = {ids[c + 1]}", T["ink"], 12, lw=2)
        else:
            box(ax, cx(c), y2, w, h, T["s1"], T["s1"], "새 token", T["on_s1"], 12.5, bold=True)
    # 학습 / 생성 범위
    yb = 3.55
    ax.plot([cx(0), cx(3) + w], [yb, yb], color=T["s2"], lw=2, solid_capstyle="round")
    ax.text(cx(0), yb - 0.42, "학습: 네 위치 모두 target과 비교한다  (calc_loss_batch)", color=T["ink"], fontsize=10.5, va="center")
    yb2 = 2.3
    ax.plot([cx(3), cx(3) + w], [yb2, yb2], color=T["s1"], lw=2, solid_capstyle="round")
    ax.text(cx(3) + w, yb2 - 0.42, "생성: 이 위치만 꺼내 argmax  (logits[:, -1, :])", color=T["ink"], fontsize=10.5, va="center", ha="right")
    lx, ly = 0.5, 0.55
    for fc, ec, lw_, lab in [(T["surface"], T["s2"], 2, "이미 입력에 있는 token을 맞히는 위치"), (T["s1"], T["s1"], 1.2, "아직 없는 다음 token을 맞히는 위치")]:
        box(ax, lx, ly, 0.5, 0.42, fc, ec, lw=lw_)
        ax.text(lx + 0.68, ly + 0.21, lab, color=T["ink2"], fontsize=10, va="center")
        lx += 7.2
    fig.savefig(path, facecolor=T["surface"]); plt.close(fig)


FIGS = {"bpe-merge": fig_bpe, "hangul-bytes": fig_hangul, "next-token-window": fig_window,
        "sqrt-d-scaling": fig_scaling, "mask-fill": fig_maskfill, "causal-mask-weights": fig_causal,
        "attention-arcs": fig_arcs, "head-split": fig_headsplit, "shortcut-gradient": fig_shortcut,
        "gelu-relu": fig_gelu, "last-position": fig_lastpos, "tiny-batch-overfit": fig_overfit,
        "smoke-loss": fig_smoke}
for name, fn in FIGS.items():
    for mode, T in THEMES.items():
        fn(T, f"{OUT}/{name}-{mode}.png")
print("ok", len(FIGS) * 2)
