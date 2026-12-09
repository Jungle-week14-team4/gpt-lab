"""gpt-lab REPORT.md·PRESENTATION.md용 그림 생성 (Day 2~8, 40종 × 라이트·다크).

수치 출처
  - gpt-lab.ipynb(커밋 f30406f)의 셀 출력: bpe-merge, hangul-bytes, sqrt-d-scaling, causal-mask-weights,
    attention-arcs, tiny-batch-overfit, smoke-loss
  - gpt-lab.ipynb(커밋 fdde738) 셀 50의 출력: clf-light-loss
  - gpt-lab.ipynb(커밋 fdde738) 셀 47, 50의 예측 출력: clf-predictions
  - gpt-lab.ipynb(커밋 fdde738) 셀 41, 56, 52의 생성 출력: generation-samples
  - gpt-lab.ipynb(커밋 fdde738) 셀 40, 49, 52의 출력: scale-loss
  - 과제 문서 예시 [10, 11, 12, 13, 14]: next-token-window
  - images/experiments.py의 출력 E17(노트북 셀 21과 같은 코드로 다시 계산한 score): sqrt-d-scaling의 score 행
  - images/experiments.py의 출력 E18(노트북 셀 40이 저장한 Smoke checkpoint의 첫 블록 attention weight): head-weights
  - images/experiments.py의 출력 E19(같은 checkpoint에서 token 하나의 query·key·value와 weight × value): qkv-roles, weighted-sum
  - images/experiments.py의 출력 E20(같은 checkpoint에서 query와 key를 점곱한 score): qk-score
  - images/experiments.py의 출력 E21(같은 checkpoint의 FeedForward에서 첫 Linear 뒤 256칸): gelu-relu
  - images/experiments.py의 출력 E22("이 영화는" 한 문장으로 학습 한 step을 단계별로 본 값): train-step
  - images/experiments.py의 출력(src/ 코드로 다시 계산): mask-fill, head-split, shortcut-gradient,
    last-position, last-nonpad, freeze-params
  - images/experiment_nomask.py의 출력: nomask-loss
  - src/의 모듈·함수 이름으로 그린 구조. 아래 줄의 예시 값은 과제 문서의 예시(Day 2 "aaabdaaabac", Day 3 [10, 11, 12, 13, 14])와
    tests/test_finetune.py의 test_uses_last_non_pad_position 입력(Day 8): where-day2 ~ where-day8
  - 수치 없음(Day 제목 앞에 붙이는 계열 색 막대): day-bar
  - 수치 없음(src/configs.py의 Smoke 설정 emb_dim 64, n_heads 4로 그린 구조): head-concat
  - images/experiments.py의 출력 E11~E16(tests/의 테스트 하나와 같은 입력을 src/ 코드에 넣은 값): test-day3 ~ test-day8
  - gpt-lab.ipynb(커밋 fdde738) 셀 40, 47, 50의 출력, 팀원 REPORT 4.1절(sylee 브랜치, 커밋 221372a)의 MPS 결과,
    팀원 REPORT 4절(Jun 브랜치, 커밋 92ad2c2)의 CUDA 결과: env-diff
  - images/basic_gpu_run_output.txt(노트북 셀 52를 GPU로 10 epoch 실행한 출력): basic-10epoch

실행: python images/make_figs.py images                 (저장소 맨 위에서, 전부 다시 만듦)
      python images/make_figs.py images last-nonpad     (이름을 준 그림만 다시 만듦)
전체 흐름 그림(overview-flow)은 images/build_overview.py가 따로 만든다.
"""
import math, os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch
from matplotlib.transforms import Affine2D, Bbox
import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
ONLY = sys.argv[2:]          # 그림 이름을 주면 그 그림만 다시 만든다 (예: last-nonpad freeze-params)
os.makedirs(OUT, exist_ok=True)
# 한글 글꼴: Noto Sans CJK가 있으면 쓰고(원본 그림의 글꼴), 없으면 OS에 있는 한글 글꼴을 쓴다.
_noto = [f"/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc" for f in ("Regular", "Bold")]
if all(os.path.exists(f) for f in _noto):
    for f in _noto:
        fm.fontManager.addfont(f)
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
else:
    _have = {f.name for f in fm.fontManager.ttflist}
    _pick = next((n for n in ("Noto Sans CJK KR", "Noto Sans KR", "Malgun Gothic", "AppleGothic", "NanumGothic") if n in _have), None)
    if _pick is None:
        sys.exit("한글 글꼴을 찾지 못했습니다. Noto Sans KR 또는 맑은 고딕을 설치하세요.")
    plt.rcParams["font.family"] = _pick
plt.rcParams["axes.unicode_minus"] = False

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  s1="#257de0", s2="#f04452", tint="#cce3fd", tint2="#fdd5d9", box="#f3f3f3", on_s1="#ffffff", frame="#d1d9e0", panel="#f2f4f6"),
    "dark": dict(surface="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 s1="#338ced", s2="#f04452", tint="#0e3d7e", tint2="#6e1c26", box="#1c2128", on_s1="#ffffff", frame="#3d444d", panel="#161b22"),
}


def canvas(T, w, h, xlim, ylim):
    fig = plt.figure(figsize=(w, h), dpi=200, facecolor=T["surface"])
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_facecolor(T["surface"])
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")
    return fig, ax


PAD_PX = 50          # 내용 위·아래에 남기는 여백 (PNG px. 폭 1800px 기준이고 문서에서는 절반쯤으로 보인다)


def content_box(fig, T):
    """그림을 한 번 그려 배경색이 아닌 픽셀이 있는 세로 범위를 재고, 그 위·아래에 PAD_PX만 남긴 저장 범위를 돌려준다(인치).
    그림마다 캔버스 높이를 따로 잡아서 위·아래 여백이 21~132px로 달랐다. 저장할 때 여기서 한 번에 맞춘다.
    폭은 그대로 두고 높이만 바뀐다. 내용이 가장자리에 더 가까웠던 그림은 범위가 그림 밖으로 조금 넓어진다."""
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
    bg = np.round(np.array(matplotlib.colors.to_rgb(T["surface"])) * 255).astype(int)
    rows = np.where((buf != bg).any(axis=(1, 2)))[0]
    h, top, bottom = buf.shape[0], rows[0], rows[-1]
    return Bbox([[0, (h - bottom - 1 - PAD_PX) / fig.dpi], [fig.get_figwidth(), (h - top + PAD_PX) / fig.dpi]])


def frame(fig, T, area):
    """저장 범위 area(인치)의 가장자리에 회색 테두리를 그린다. GitHub은 Markdown의 img에 테두리를 줄 수 없어서 PNG 안에 그린다.
    색은 GitHub이 표·접는 상자에 쓰는 테두리 회색(라이트 #d1d9e0, 다크 #3d444d)이라 문서의 다른 선과 같아 보인다.
    선이 잘리지 않게 0.012인치 안쪽에 그리고, 모서리는 GitHub 코드 상자와 비슷하게 둥글린다.
    좌표는 인치인데 transFigure를 거치게 했다. savefig가 범위를 자를 때 transFigure를 옮기므로 테두리도 같이 옮겨진다."""
    w, h = fig.get_size_inches()
    pad = 0.012
    fig.add_artist(FancyBboxPatch((area.x0 + pad, area.y0 + pad), area.width - 2 * pad, area.height - 2 * pad,
                                  boxstyle="round,pad=0,rounding_size=0.07", fc="none", ec=T["frame"], lw=0.8,
                                  transform=Affine2D().scale(1 / w, 1 / h) + fig.transFigure))


def save(fig, T, path):
    """위·아래 여백을 맞추고 테두리를 그려 저장한다. 그림 함수는 모두 이것으로 끝난다(글자 옆에 붙는 day-bar만 예외)."""
    area = content_box(fig, T)
    frame(fig, T, area)
    fig.savefig(path, facecolor=T["surface"], bbox_inches=area); plt.close(fig)


def _title_text(text_fn, fig, px_per_unit, T, x, y, main):
    """제목을 그린다. {중괄호}로 감싼 구절만 계열 1(파랑)으로 칠한다. 중괄호가 없으면 한 덩어리로 그린다.
    text_fn은 ax.text 또는 fig.text, px_per_unit은 그 좌표 1단위가 몇 픽셀인지다."""
    kw = dict(fontsize=15, fontweight="bold", va="top", ha="left")
    if "{" not in main:
        text_fn(x, y, main, color=T["ink"], **kw)
        return
    rend = fig.canvas.get_renderer()

    def px(s):
        tmp = text_fn(x, y, s, **kw); w = tmp.get_window_extent(rend).width; tmp.remove()
        return w

    done = ""
    for i, seg in enumerate(re.split(r"[{}]", main)):      # 홀수 번째 조각이 강조 구절
        if seg:
            # 앞 조각의 너비만큼 옮겨 그린다. 끝 공백이 잘리지 않게 "|"를 붙여 재고 뺀다
            off = (px(done + "|") - px("|")) / px_per_unit
            text_fn(x + off, y, seg, color=T["s1"] if i % 2 else T["ink"], **kw)
            done += seg


def fig_title(fig, T, x, y, main):
    _title_text(fig.text, fig, fig.bbox.width, T, x, y, main)


def title(ax, T, x, y, main, sub=None):
    x0, x1 = ax.get_xlim()
    _title_text(ax.text, ax.figure, ax.bbox.width / abs(x1 - x0), T, x, y, main)
    if sub:
        # 제목 위에서 부제 위까지는 좌표 단위와 상관없이 0.31인치다. (1인치 = 2단위인 그림에서는 예전과 같은 0.62)
        # 예전에는 0.62단위로 고정이라, 1인치가 2.56단위인 위치 그림(where-dayN)에서 두 줄이 붙어 보였다.
        y0, y1 = ax.get_ylim()
        per_inch = abs(y1 - y0) / (ax.figure.get_figheight() * ax.get_position().height)
        ax.text(x, y - 0.31 * per_inch, sub, color=T["ink2"], fontsize=10.5, va="top", ha="left")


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
    title(ax, T, 0.5, 9.4, '{BPE 병합}: "aaabdaaabac"', "한 번 반복할 때마다 가장 자주 붙어 나온 쌍 하나를 새 token으로 합친다")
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
    save(fig, T, path)


# ---------- 2. 슬라이딩 윈도 ----------
def fig_window(T, path):
    fig, ax = canvas(T, 9, 5.2, (0, 18), (0, 10.4))
    title(ax, T, 0.5, 10.0, "input과 target은 {한 칸 차이}", "token IDs = [10, 11, 12, 13, 14], max_length = 3, stride = 1")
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
    save(fig, T, path)


# ---------- 3. sqrt(D) scaling ----------
def fig_scaling(T, path):
    # softmax에 넣는 score 한 행 → weight 한 행을 칸으로 그린다 (mask-fill, causal-mask-weights 그림과 같은 모양).
    # weight는 노트북 셀 21의 출력, score는 같은 코드(seed 0)로 다시 계산한 값(images/experiments.py E17)이다.
    raw = [-4.508, -6.386, 3.819, -5.284, 1.889]
    scaled = [-0.564, -0.798, 0.477, -0.661, 0.236]
    # 왼쪽이 나누지 않은 쪽, 오른쪽이 나눈 쪽이다 (mask-fill 그림과 같은 순서: 문제 → 해결)
    panels = [("나누지 않고 softmax", raw, [0.0, 0.0, 0.873, 0.0, 0.127],
               "가장 큰 값과 작은 값의 차이가 10.2라 key 2가 0.873을 가져간다"),
              ("score를 sqrt(D) = 8로 나눈 뒤 softmax", scaled, [0.129, 0.102, 0.365, 0.117, 0.287],
               "차이가 1.28로 줄어 weight가 다섯 칸에 퍼진다")]
    nonzero = [w for _, _, ws, _ in panels for w in ws if w > 0]
    lo, hi = min(nonzero), max(nonzero)                 # 두 패널이 같은 색 기준을 쓴다
    tint2 = tuple(b + (c - b) * 0.25 for b, c in zip(matplotlib.colors.to_rgb(T["surface"]), matplotlib.colors.to_rgb(T["s2"])))
    fig, ax = canvas(T, 9, 4.7, (0, 18), (0, 9.4))
    title(ax, T, 0.5, 9.0, "sqrt(D)로 나누지 않으면 softmax가 {한 칸으로 쏠린다}",
          "D = 64, query 하나와 key 5개의 score 한 행 (노트북 Day 4 실험). 원의 넓이와 색 = weight, 각 행의 합 = 1")
    cw, gap = 1.3, 0.12                                 # 칸 너비, 칸 사이
    ys, hs = 5.05, 1.1                                  # score 행의 아래쪽 y, 높이
    yw, hw = 1.75, 1.9                                  # weight 행의 아래쪽 y, 높이
    ax.text(0.5, ys + hs / 2, "score", color=T["ink"], fontsize=11.5, fontweight="bold", va="center")
    ax.text(0.5, yw + hw / 2, "weight", color=T["ink"], fontsize=11.5, fontweight="bold", va="center")
    for k, (name, scores, ws, note) in enumerate(panels):
        x0 = 2.2 + k * 8.25
        cx = lambda j: x0 + j * (cw + gap) + cw / 2
        ax.text(x0, 7.35, name, color=T["ink"], fontsize=11.5, fontweight="bold", va="center")
        top = max(ws)
        for j in range(5):
            ax.text(cx(j), 6.5, f"key {j}", color=T["ink2"], fontsize=10, ha="center", va="center")
            box(ax, cx(j) - cw / 2, ys, cw, hs, T["box"], T["axis"], f"{scores[j]:.2f}", T["ink"], 11.5)
            # weight 칸: 한 칸이 절반 넘게 가져가면(쏠림) 계열 2 테두리
            w = ws[j]
            skew = w == top and w > 0.5
            # 쏠린 칸은 계열 2 테두리에, 같은 색을 배경색과 25%로 섞은 색으로 안을 채운다
            box(ax, cx(j) - cw / 2, yw, cw, hw, tint2 if skew else T["surface"], T["s2"] if skew else T["axis"], lw=2 if skew else 1.2)
            if w > 0:
                ax.add_patch(Circle((cx(j), yw + hw * 0.6), 0.56 * math.sqrt(w), fc=ramp(T, (w - lo) / (hi - lo)), ec="none"))
            ax.text(cx(j), yw + 0.33, f"{w:.3f}", color=T["ink"] if w > 0 else T["ink2"], fontsize=10,
                    ha="center", va="center", fontweight="bold" if skew else "normal")
        # score 행에서 weight 행으로
        ax.annotate("", xy=(cx(2), yw + hw + 0.12), xytext=(cx(2), ys - 0.12),
                    arrowprops=dict(arrowstyle="-|>", color=T["ink2"], lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=12))
        ax.text(cx(2) + 0.3, (ys + yw + hw) / 2, "softmax", color=T["ink2"], fontsize=10, va="center")
        ax.text(x0, 1.05, note, color=T["ink2"], fontsize=10, va="center")
    save(fig, T, path)


# ---------- 3-2. token 벡터 하나에서 query, key, value를 만든다 ----------
# 수치는 images/experiments.py E19: 노트북 셀 40이 저장한 Smoke checkpoint, 첫 블록, "하다가는"의 마지막 token.
# "하다가는"은 Smoke vocabulary에서 하, 다, 가, 는 네 token으로 떨어진다(token 하나가 글자 하나).
def fig_qkv(T, path):
    X = [-0.374, 1.565, 0.393, -0.664]
    ROWS = [("query", "W_query(x)", [-0.479, 1.144, -0.887, 0.100], "찾는 쪽",
             "다른 token의 key와 점곱해 score를 만든다"),
            ("key", "W_key(x)", [1.243, -0.012, -0.411, -0.455], "비교되는 쪽",
             "다른 token의 query와 점곱된다"),
            ("value", "W_value(x)", [0.679, -0.347, -0.444, 0.045], "섞이는 값",
             "weight만큼 곱해져 새 벡터에 들어간다")]
    fig, ax = canvas(T, 9, 4.3, (0, 18), (0.6, 9.2))
    title(ax, T, 0.5, 8.8, "token 벡터 하나에서 {query, key, value 세 벡터}를 만든다",
          'Smoke 모델(1 epoch 학습)의 첫 블록. "하다가는"의 마지막 token "는". 64칸 중 앞 4칸의 값')
    cw, gap, ch = 1.3, 0.12, 0.95
    x0 = 3.7
    xe = x0 + 4 * cw + 3 * gap
    xt = xe + 1.5                                       # 오른쪽 설명이 시작하는 x

    def strip(y, vals, fc, ec):
        for j, v in enumerate(vals):
            box(ax, x0 + j * (cw + gap), y, cw, ch, fc, ec, f"{v:.3f}", T["ink"], 10.5)
        ax.text(xe + 0.3, y + ch / 2, "…", color=T["ink2"], fontsize=12, va="center")

    yx = 6.4
    ax.text(0.5, yx + ch / 2, "입력 x", color=T["ink"], fontsize=11.5, fontweight="bold", va="center")
    strip(yx, X, T["box"], T["axis"])
    ax.text(xt, yx + ch / 2, "attention에 들어온 token 벡터 (64칸)", color=T["ink2"], fontsize=10, va="center")
    ys = [4.55, 3.35, 2.15]
    xm = x0 + 2 * cw + 1.5 * gap
    ax.annotate("", xy=(xm, ys[0] + ch + 0.12), xytext=(xm, yx - 0.12),
                arrowprops=dict(arrowstyle="-|>", color=T["ink2"], lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=11))
    ax.text(xm + 0.3, (yx + ys[0] + ch) / 2, "서로 다른 Linear 세 개를 지난다", color=T["ink2"], fontsize=10, va="center")
    for (name, code, vals, role, desc), y in zip(ROWS, ys):
        ax.text(0.5, y + ch * 0.68, name, color=T["ink"], fontsize=11.5, fontweight="bold", va="center")
        ax.text(0.5, y + ch * 0.24, code, color=T["ink2"], fontsize=9.5, va="center")
        strip(y, vals, T["tint"], T["s1"])
        ax.text(xt, y + ch * 0.68, role, color=T["ink"], fontsize=10.5, fontweight="bold", va="center")
        ax.text(xt, y + ch * 0.24, desc, color=T["ink2"], fontsize=10, va="center")
    ax.text(0.5, 1.25, "같은 x에서 나왔지만 세 벡터의 값이 서로 다르다. Linear마다 학습된 가중치가 다르기 때문이다",
            color=T["ink2"], fontsize=10, va="center")
    save(fig, T, path)


# ---------- 3-2-2. query와 key를 점곱해 score를 만든다 ----------
# 수치는 images/experiments.py E20: E19와 같은 checkpoint·입력, head 0, query는 마지막 token "는".
def fig_qkscore(T, path):
    NAMES = ["하", "다", "가", "는"]
    Q = [-0.479, 1.144, -0.887, 0.100]
    K = [[-0.039, 0.957, -0.328, -0.715], [-0.656, 0.161, -0.077, 0.175],
         [-0.083, 0.456, -0.061, -0.016], [1.243, -0.012, -0.411, -0.455]]
    SC = [-0.004, 3.198, -1.608, -2.300]
    fig, ax = canvas(T, 9, 6.3, (0, 18), (0, 12.6))
    title(ax, T, 0.5, 12.2, "query와 key를 {점곱해 score}를 만든다",
          '같은 모델의 head 하나(head 0). 입력 "하다가는", query는 token "는". query와 key는 16칸 중 앞 4칸의 값')
    x0, wc, gap, ch, step = 3.4, 2.7, 0.12, 0.9, 1.04     # x0: 행 이름이 한 글자라 텐서를 그림 가운데쯤에 둔다
    xe = x0 + 4 * wc + 3 * gap
    xm = x0 + 2 * wc + 1.5 * gap
    cx = lambda j: x0 + j * (wc + gap) + wc / 2
    hrow = 0.45                                         # 단 이름(가운데)에서 첫 행 위까지
    g, alen = 0.3, 0.8                                  # 화살표 위·아래에 두는 간격(둘이 같다), 화살표 길이
    blue, plain = (T["tint"], T["s1"]), (T["surface"], T["axis"])

    def row(ytop, label, vals, style, me=False, dots=True):
        y = ytop - ch
        ax.text(0.5, y + ch / 2, label, color=T["ink"], fontsize=10.5, va="center", fontweight="bold" if me else "normal")
        for j, v in enumerate(vals):
            box(ax, x0 + j * (wc + gap), y, wc, ch, style[0], style[1], f"{v:.3f}", T["ink"], 11,
                bold=me and not dots and v == max(vals))    # score 행에서는 가장 큰 칸만 굵게
        if dots:
            ax.text(xe + 0.3, y + ch / 2, "…", color=T["ink2"], fontsize=12, va="center")
        return y

    def arrow(ybot, label):
        """ybot에서 g만큼 띄우고 시작해 alen만큼 내려간다. 돌려주는 값은 화살표 끝에서 다시 g만큼 내려간 y.
        선의 시작은 좌표보다 2px 위에서, 화살촉 끝은 2px 위에서 그려진다. 그만큼(0.02) 내려서 위·아래 간격을 같게 한다."""
        y0 = ybot - g - 0.02
        ax.annotate("", xy=(xm, y0 - alen), xytext=(xm, y0),
                    arrowprops=dict(arrowstyle="-|>", color=T["ink2"], lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=11))
        ax.text(xm + 0.3, y0 - alen / 2, label, color=T["ink2"], fontsize=10, va="center")
        return ybot - 2 * g - alen

    # 1단: query
    ytop = 9.7
    ax.text(0.5, ytop + hrow, "query", color=T["ink2"], fontsize=10, va="center")
    yb = row(ytop, "는", Q, blue, me=True)
    # 2단: key (화살표 끝에서 g 아래가 첫 key 행의 위쪽)
    ytop = arrow(yb, "key와 같은 칸끼리 곱해 모두 더한다 (점곱)")
    ax.text(0.5, ytop + hrow, "key", color=T["ink2"], fontsize=10, va="center")
    for n, (name, ks) in enumerate(zip(NAMES, K)):
        yb = row(ytop - n * step, name, ks, plain)
    # 3단: score (화살표 끝에서 g 아래가 열 이름 글자의 위쪽)
    yhead = arrow(yb, "query 하나와 key 하나마다 숫자 하나") + QK_HEAD_SHIFT
    ax.text(0.5, yhead, "score", color=T["ink2"], fontsize=10, va="top")
    for j, name in enumerate(NAMES):
        ax.text(cx(j), yhead, name, color=T["ink2"], fontsize=9.5, ha="center", va="top")
    row(yhead - 0.62, "는", SC, blue, me=True, dots=False)
    save(fig, T, path)


QK_HEAD_SHIFT = 0.03  # va="top"은 글자 상자의 위쪽에 맞춘다. 글자 획은 그보다 3px 아래에서 시작하므로 그만큼 올려 준다


# ---------- 3-3. weight를 곱한 value를 더해 새 벡터를 만든다 ----------
# 수치는 images/experiments.py E19. weight 행은 head-weights 그림의 head 0과 같은 값이다(E18).
def fig_weightedsum(T, path):
    NAMES = ["하", "다", "가", "는 (query)"]                  # 는은 이 계산의 query token이기도 하다
    WS = [0.224, 0.499, 0.150, 0.126]
    V = [[-1.536, -1.230, -0.520, 0.136], [-0.381, -0.787, -1.064, 0.668],
         [-0.046, -0.174, 1.286, -0.075], [0.679, -0.347, -0.444, 0.045]]
    CTX = [-0.456, -0.739, -0.511, 0.358]
    lo, hi = min(WS), max(WS)
    fig, ax = canvas(T, 9, 4.9, (0, 18), (0, 9.8))
    title(ax, T, 0.5, 9.4, "value를 {weight만큼 섞어} 새 벡터를 만든다",
          '같은 모델의 head 하나(head 0). 입력 "하다가는", query는 token "는". value 16칸 중 앞 4칸. 원의 넓이와 색 = weight')
    cw, gap, ch, step = 1.75, 0.12, 0.9, 1.04
    xw, ww = 3.6, 2.5                                   # weight 칸
    xv = 7.3                                            # value 칸이 시작하는 x
    xe = xv + 4 * cw + 3 * gap
    ytop = 6.55
    for x, name in [(0.5, "token"), (xw, "weight"), (xv, "value")]:
        ax.text(x, 7.85, name, color=T["ink2"], fontsize=10, va="center")
    top = max(WS)
    for r, (name, w, vals) in enumerate(zip(NAMES, WS, V)):
        y = ytop - r * step
        best = w == top
        ax.text(0.5, y + ch / 2, name, color=T["ink"], fontsize=10.5, va="center")
        box(ax, xw, y, ww, ch, T["surface"], T["s1"] if best else T["axis"], lw=2 if best else 1.2)
        ax.add_patch(Circle((xw + 0.62, y + ch / 2), 0.62 * math.sqrt(w), fc=ramp(T, (w - lo) / (hi - lo)), ec="none"))
        ax.text(xw + 1.65, y + ch / 2, f"{w:.3f}", color=T["ink"], fontsize=10.5, ha="center", va="center",
                fontweight="bold" if best else "normal")
        ax.text((xw + ww + xv) / 2, y + ch / 2, "×", color=T["ink2"], fontsize=12, ha="center", va="center")
        for j, v in enumerate(vals):
            box(ax, xv + j * (cw + gap), y, cw, ch, T["box"], T["axis"], f"{v:.3f}", T["ink"], 10.5)
        ax.text(xe + 0.3, y + ch / 2, "…", color=T["ink2"], fontsize=12, va="center")
    ylast = ytop - 3 * step
    yc = 1.7
    xm = xv + 2 * cw + 1.5 * gap
    ax.annotate("", xy=(xm, yc + ch + 0.12), xytext=(xm, ylast - 0.12),
                arrowprops=dict(arrowstyle="-|>", color=T["ink2"], lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=11))
    ax.text(xm + 0.3, (ylast + yc + ch) / 2, "weight를 곱해 네 줄을 더한다", color=T["ink2"], fontsize=10, va="center")
    ax.text(0.5, yc + ch / 2, '"는"의 새 벡터', color=T["ink"], fontsize=11.5, fontweight="bold", va="center")
    for j, v in enumerate(CTX):
        box(ax, xv + j * (cw + gap), yc, cw, ch, T["tint"], T["s1"], f"{v:.3f}", T["ink"], 10.5, bold=True)
    ax.text(xe + 0.3, yc + ch / 2, "…", color=T["ink2"], fontsize=12, va="center")
    ax.text(0.5, 0.75, "첫 칸: 0.224 × (-1.536) + 0.499 × (-0.381) + 0.150 × (-0.046) + 0.126 × 0.679 = -0.456",
            color=T["ink2"], fontsize=10, va="center")
    save(fig, T, path)


# ---------- 4. causal mask 적용 전후 attention weight ----------
W_ON = [[1.0, 0, 0, 0, 0], [0.432, 0.568, 0, 0, 0], [0.448, 0.283, 0.269, 0, 0],
        [0.228, 0.232, 0.277, 0.263, 0], [0.151, 0.234, 0.270, 0.231, 0.114]]
W_OFF = [[0.195, 0.249, 0.189, 0.214, 0.155], [0.174, 0.228, 0.224, 0.211, 0.164], [0.218, 0.138, 0.131, 0.161, 0.352],
         [0.181, 0.184, 0.220, 0.208, 0.206], [0.151, 0.234, 0.270, 0.231, 0.114]]


def fig_causal(T, path):
    fig = plt.figure(figsize=(9, 5.5), dpi=200, facecolor=T["surface"])
    fig_title(fig, T, 0.04, 0.955, "causal mask를 켜면 미래 위치의 {weight가 0}이 된다")
    fig.text(0.04, 0.88, "MultiHeadAttention head 0의 attention weight (T = 5). 원의 넓이와 색 = weight, 각 행의 합 = 1", color=T["ink2"], fontsize=10.5, va="top")
    nonzero = [w for W in (W_ON, W_OFF) for row in W for w in row if w > 0]
    lo, hi = min(nonzero), max(nonzero)                 # 두 패널이 같은 색 기준을 쓴다
    # 왼쪽이 mask를 끈 쪽, 오른쪽이 켠 쪽이다 (sqrt-d-scaling, mask-fill 그림과 같은 순서: 문제 → 해결)
    for p, (W, name, masked) in enumerate([(W_OFF, "causal_mask=False", False), (W_ON, "causal_mask=True", True)]):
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
                leak = future and not masked              # mask가 없어 미래 위치가 weight를 받은 칸
                if w > 0:
                    ax.add_patch(Circle((j, i - 0.1), 0.34 * math.sqrt(w), fc=ramp(T, (w - lo) / (hi - lo), red=leak), ec="none"))
                ax.text(j, i + 0.33, f"{w:.2f}" if w > 0 else "0", color=T["ink"] if w > 0 else T["ink2"], fontsize=8.5, ha="center", va="center")
        ax.text(-0.5, 4.85, name, color=T["ink"], fontsize=11.5, va="center")
        if masked:
            ax.add_patch(Rectangle((2.35, 4.69), 0.3, 0.3, fc=T["grid"], ec=T["grid"], clip_on=False))
            ax.text(2.78, 4.85, "가려진 미래 위치", color=T["ink2"], fontsize=9.5, va="center")
        else:                                           # 색 범례 (축 밖이라 clip을 끈다)
            n, bx, bw = 40, 2.85, 1.1
            for k in range(n):
                ax.add_patch(Rectangle((bx + bw * k / n, 4.74), bw / n * 1.05, 0.22, fc=ramp(T, k / (n - 1)), ec="none", clip_on=False))
            ax.text(bx - 0.1, 4.85, f"{lo:.2f}", color=T["ink2"], fontsize=9.5, ha="right", va="center")
            ax.text(bx + bw + 0.1, 4.85, f"{hi:.2f}", color=T["ink2"], fontsize=9.5, ha="left", va="center")
            for k in range(n):                          # 빨강 범례: 같은 농도 기준의 빨강 막대
                ax.add_patch(Rectangle((bx + bw * k / n, 5.19), bw / n * 1.05, 0.22, fc=ramp(T, k / (n - 1), red=True), ec="none", clip_on=False))
            ax.text(bx - 0.1, 5.3, "미래 위치가 받은 weight (정답이 새는 칸)", color=T["ink2"], fontsize=9.5, ha="right", va="center")
    save(fig, T, path)


# ---------- 5. attention arc: 위치 3이 참고하는 위치 ----------
def fig_arcs(T, path):
    fig, ax = canvas(T, 9, 3.7, (0, 18), (0, 7.4))
    title(ax, T, 0.5, 7.0, "위치 3은 {0~3만} 참고한다", "선의 굵기 = attention weight (causal_mask=True, head 0의 query 3 행)")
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
    save(fig, T, path)


# ---------- 6. tiny-batch overfit ----------
def fig_overfit(T, path):
    steps = [0, 50, 100, 150, 200]
    loss = [5.7183, 0.0134, 0.0063, 0.0041, 0.0030]
    fig = plt.figure(figsize=(9, 4.4), dpi=200, facecolor=T["surface"])
    fig_title(fig, T, 0.04, 0.95, "tiny-batch overfit: 같은 batch를 반복하면 {loss가 0에 가까워진다}")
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
    save(fig, T, path)


# ---------- 7. Smoke 학습 곡선 ----------
def fig_smoke(T, path):
    steps = [0, 20, 40, 60]
    tr = [5.750, 4.825, 4.483, 4.556]
    va = [5.802, 4.879, 4.498, 4.434]
    fig = plt.figure(figsize=(9, 4.4), dpi=200, facecolor=T["surface"])
    fig_title(fig, T, 0.04, 0.95, "Smoke 1 epoch: ln 300 근처에서 출발해 {함께 내려간다}")
    fig.text(0.04, 0.86, "5천 자 · vocab 300 · context 32 · 파라미터 140,160개 · 67 step 중 20 step마다 평가", color=T["ink2"], fontsize=10.5, va="top")
    ax = fig.add_axes([0.08, 0.14, 0.765, 0.6]); style_axes(ax, T)      # 오른쪽 끝 라벨이 테두리에 닿지 않게 0.78 → 0.765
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
    save(fig, T, path)


# ---------- 7-2. Light backbone 감성 분류: loss와 정확도 ----------
# 수치는 gpt-lab.ipynb(커밋 fdde738) 셀 50의 출력 그대로다. 단위가 달라서 y축을 겹치지 않고 그림을 둘로 나눴다.
def fig_clf_light(T, path):
    steps = list(range(0, 701, 50))
    tr = [0.797, 0.725, 0.663, 0.652, 0.701, 0.625, 0.685, 0.661, 0.583, 0.657, 0.606, 0.576, 0.529, 0.490, 0.480]
    va = [0.848, 0.722, 0.713, 0.685, 0.699, 0.696, 0.713, 0.699, 0.699, 0.731, 0.685, 0.708, 0.710, 0.695, 0.712]
    epochs = [1, 2, 3]
    tr_acc = [60.00, 62.50, 67.50]
    va_acc = [53.75, 56.56, 56.25]
    line = dict(lw=2, marker="o", mec=T["surface"], mew=2, solid_capstyle="round", solid_joinstyle="round", clip_on=False, zorder=5)
    fig = plt.figure(figsize=(9, 4.6), dpi=200, facecolor=T["surface"])
    fig_title(fig, T, 0.04, 0.955, "Light 감성 분류: {train만 좋아지고} validation은 찍는 수준 근처에 머문다")
    fig.text(0.04, 0.868, "Light backbone · train 4,000개 / validation 800개 · 3 epoch · 평가 batch 5개(train 80개, validation 320개)로 잰 값", color=T["ink2"], fontsize=10.5, va="top")

    # 왼쪽: 50 step마다 잰 loss
    ax = fig.add_axes([0.07, 0.15, 0.50, 0.53]); style_axes(ax, T)
    fig.text(0.07, 0.745, "loss (50 step마다)", color=T["ink"], fontsize=11, fontweight="bold", va="top")
    ax.axhline(math.log(2), color=T["axis"], lw=1)
    ax.text(750, 0.752, "ln 2 = 0.693 (찍는 수준)", color=T["ink2"], fontsize=10, ha="right", va="bottom")
    ax.plot(steps, tr, color=T["s1"], ms=6.5, label="train", **line)
    ax.plot(steps, va, color=T["s2"], ms=6.5, label="validation", **line)
    ax.text(716, 0.480, "0.480", color=T["ink"], fontsize=10.5, va="center", fontweight="bold")
    ax.text(716, 0.712, "0.712", color=T["ink"], fontsize=10.5, va="center", fontweight="bold")
    ax.set_xlim(-15, 750); ax.set_ylim(0.44, 0.88)
    ax.set_xticks([0, 250, 500, 750]); ax.set_xticklabels(["0", "250\n1 epoch", "500\n2 epoch", "750\n3 epoch"])
    ax.set_yticks([0.5, 0.6, 0.8])      # 0.7 격자선은 ln 2 기준선(0.693)과 겹쳐 보여서 뺐다
    ax.set_xlabel("step", color=T["ink2"], fontsize=10.5, labelpad=2)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False, fontsize=10.5, handlelength=1.6)
    for t in leg.get_texts():
        t.set_color(T["ink2"])

    # 오른쪽: epoch가 끝날 때마다 잰 정확도
    ax2 = fig.add_axes([0.715, 0.15, 0.185, 0.53]); style_axes(ax2, T)
    fig.text(0.715, 0.745, "정확도 (epoch 끝마다)", color=T["ink"], fontsize=11, fontweight="bold", va="top")
    ax2.axhline(50, color=T["axis"], lw=1)
    ax2.text(3.12, 50, "50%\n(찍는 수준)", color=T["ink2"], fontsize=10, ha="left", va="center", linespacing=1.25)
    ax2.plot(epochs, tr_acc, color=T["s1"], ms=8, **line)
    ax2.plot(epochs, va_acc, color=T["s2"], ms=8, **line)
    ax2.text(3.12, 67.50, "67.50%", color=T["ink"], fontsize=10.5, va="center", fontweight="bold")
    ax2.text(3.12, 56.25, "56.25%", color=T["ink"], fontsize=10.5, va="center", fontweight="bold")
    ax2.set_xlim(0.85, 3.05); ax2.set_ylim(44, 72)
    ax2.set_xticks(epochs); ax2.set_yticks([50, 60, 70]); ax2.set_yticklabels(["50%", "60%", "70%"])
    ax2.set_xlabel("epoch", color=T["ink2"], fontsize=10.5, labelpad=2)
    save(fig, T, path)



# ---------- 7-3. 규모별 사전 학습 loss (Smoke · Light · Basic) ----------
# 수치는 gpt-lab.ipynb(커밋 fdde738) 셀 40, 49, 52의 출력 그대로다.
# vocabulary 크기가 달라 loss 값을 한 축에 겹칠 수 없어서 칸을 나눴다. 세로 폭은 세 칸 모두 2.0이라 기울기는 비교할 수 있다.
def fig_scale_loss(T, path):
    panels = [
        dict(name="Smoke (1 epoch)", info="vocab 300 · 67 step", V=300, ylim=(4.2, 6.2), xticks=[0, 20, 40, 60],
             steps=[0, 20, 40, 60], tr=[5.750, 4.825, 4.483, 4.556], va=[5.802, 4.879, 4.498, 4.434]),
        dict(name="Light (5 epoch)", info="vocab 1000 · 800 step", V=1000, ylim=(5.3, 7.3), xticks=[0, 200, 400, 600],
             steps=[0, 100, 200, 300, 400, 500, 600, 700],
             tr=[7.058, 6.249, 6.236, 6.199, 6.064, 5.858, 5.687, 5.440],
             va=[7.064, 6.307, 6.284, 6.239, 6.155, 5.996, 5.825, 5.633]),
        dict(name="Basic (2 epoch)", info="vocab 3000 · 784 step", V=3000, ylim=(6.5, 8.5), xticks=[0, 200, 400, 600],
             steps=[0, 200, 400, 600], tr=[8.156, 7.290, 7.220, 6.759], va=[8.162, 7.303, 7.235, 6.805]),
    ]
    line = dict(lw=2, marker="o", ms=6.5, mec=T["surface"], mew=2, solid_capstyle="round", solid_joinstyle="round", clip_on=False, zorder=5)
    fig = plt.figure(figsize=(9, 4.9), dpi=200, facecolor=T["surface"])
    fig_title(fig, T, 0.04, 0.957, "Smoke · Light · Basic 모두 ln(V) 근처에서 출발해 {함께 내려간다}")
    fig.text(0.04, 0.875, "회색 선 = 아무것도 모르는 모델의 loss ln(V) · 숫자 = 마지막 validation loss가 그 선보다 낮은 정도 · 세로 폭은 세 칸 모두 2.0",
             color=T["ink2"], fontsize=10.5, va="top")
    for k, P in enumerate(panels):
        x0 = 0.06 + 0.325 * k
        ax = fig.add_axes([x0, 0.13, 0.26, 0.515]); style_axes(ax, T)
        fig.text(x0, 0.755, P["name"], color=T["ink"], fontsize=11, fontweight="bold", va="top")
        fig.text(x0, 0.703, P["info"], color=T["ink2"], fontsize=10, va="top")
        base = math.log(P["V"]); xe = P["steps"][-1]; pad = xe * 0.05
        ax.axhline(base, color=T["axis"], lw=1)
        ax.text(xe + pad, base + 0.05, f"ln {P['V']} = {base:.3f}", color=T["ink2"], fontsize=10, ha="right", va="bottom")
        # 기준선에서 마지막 validation loss까지 내려온 폭
        ax.plot([xe, xe], [P["va"][-1], base], color=T["axis"], lw=1, zorder=2)
        ax.text(xe - pad * 0.9, (base + P["va"][-1]) / 2, f"\u2212{base - P['va'][-1]:.2f}", color=T["ink"], fontsize=11.5,
                fontweight="bold", ha="right", va="center")
        ax.plot(P["steps"], P["tr"], color=T["s1"], label="train", **line)
        ax.plot(P["steps"], P["va"], color=T["s2"], label="validation", **line)
        ax.set_xlim(-pad, xe + pad); ax.set_ylim(*P["ylim"])
        ax.set_xticks(P["xticks"]); ax.set_yticks([P["ylim"][0] + 0.3 + 0.5 * i for i in range(4)])
        ax.set_xlabel("step", color=T["ink2"], fontsize=10.5, labelpad=2)
        if k == 0:
            leg = ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), frameon=False, fontsize=10.5, handlelength=1.6, labelspacing=0.35)
            for tx in leg.get_texts():
                tx.set_color(T["ink2"])
    save(fig, T, path)


# ---------- 7-4. 같은 리뷰 5개에 대한 두 backbone의 예측 ----------
# 노트북 셀 47(Smoke backbone), 셀 50(Light backbone)의 show_predictions 출력. validation 데이터 앞 5개다.
def fig_clf_pred(T, path):
    ROWS = [("개재미없다. 감독의 연출력의 한계", "부정", "부정", "긍정"),
            ("이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!!", "긍정", "부정", "긍정"),
            ("소주미라클을 만들어라", "부정", "긍정", "부정"),
            ("귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요..", "긍정", "긍정", "긍정"),
            ("블랙 코미디가 싫어요.", "부정", "긍정", "부정")]
    names = ["Smoke backbone", "Light backbone"]
    hit = [sum(r[1] == r[k] for r in ROWS) for k in (2, 3)]                 # [2, 4]
    fig, ax = canvas(T, 9, 5.0, (0, 18), (0, 10.0))
    title(ax, T, 0.5, 9.5, f"같은 리뷰 5개에서 Light backbone이 {{{hit[1]}개를 맞혔다}}",
          f"Smoke backbone은 {hit[0]}개. validation 데이터 앞 5개의 예측 (노트북 셀 47, 50). 표본이 작아 참고용")
    cx = [11.0, 13.5, 16.2]                                                 # 정답, Smoke, Light 열의 가운데
    ax.text(0.5, 8.0, "리뷰", color=T["ink2"], fontsize=10, va="center")                # 열 이름 넷은 같은 글자 모양이다
    for x, name in zip(cx, ["정답"] + names):
        ax.text(x, 8.0, name, color=T["ink2"], fontsize=10, ha="center", va="center")

    tone = {"부정": T["s2"], "긍정": T["s1"]}                               # 부정 = 계열 2(빨강), 긍정 = 계열 1(파랑)

    def pred(x, y, lab, ok, ha="center"):
        # 정답과 같은 예측만 라벨 색의 굵은 글씨. 다른 예측은 보조 글자색의 보통 굵기다.
        ax.text(x, y, lab, color=tone[lab] if ok else T["ink2"], fontsize=11, fontweight="bold" if ok else "normal",
                ha=ha, va="center")

    ytop, step = 6.95, 1.0
    for r, row in enumerate(ROWS):
        y = ytop - r * step
        ax.plot([0.5, 17.5], [y + step / 2, y + step / 2], color=T["grid"], lw=1)
        ax.text(0.5, y, row[0], color=T["ink"], fontsize=10.5, va="center")
        ax.text(cx[0], y, row[1], color=tone[row[1]], fontsize=11, fontweight="bold", ha="center", va="center")
        for k in (1, 2):
            pred(cx[k], y, row[k + 1], row[k + 1] == row[1])
    yb = ytop - 5 * step
    ax.plot([0.5, 17.5], [yb + step / 2, yb + step / 2], color=T["axis"], lw=1.2)
    ax.text(cx[0], yb - 0.05, "맞힌 수", color=T["ink2"], fontsize=10, ha="center", va="center")
    for k in (1, 2):
        ax.text(cx[k], yb - 0.05, f"{hit[k - 1]} / 5", color=T["ink"], fontsize=13, fontweight="bold", ha="center", va="center")
    save(fig, T, path)


# ---------- 7-5. 같은 prompt에서 규모마다 생성한 문장 ----------
# 문장은 노트북 셀 41(Smoke), 56(Light), 52(Basic)의 생성 출력이다. «…»로 감싼 곳은 "뜻이 통하는 부분"으로 강조한다.
GEN_PROMPT = "이 영화는"
GEN_STAGES = [
    ("Smoke", "1 epoch", "깨진 글자", "� �������� ��� ������ …"),
    ("Light", "5 epoch", "단어 조각",
     "건가 «있는» 이영화는건는 «이야기» 영화. 계 그리고에 «이야기»\n«정말»이는건\n«정말»이 «있는»건가 있었다면 계이가"),
    ("Basic", "1 epoch", "같은 조각 되풀이", "가고가고이해이나이나이 이에가고이가고한가고이가지이 이에고도는가 …"),
    ("Basic", "2 epoch", "구절",
     "«잘한 느낌을 보고» 그려운거운거운가...이 아니라, 이것은 이지. «정말 재미있다.» 그려한건, 이것이면 이것은거운거운 영화..정말 잘한 느낌을"),
]
# 글자 모양: (색 이름, 굵게). g = 생성한 글자, h = 강조, x = 깨진 글자(U+FFFD), e = 줄임표
GEN_STYLE = {"g": ("ink", False), "h": ("s1", True), "x": ("ink2", False), "e": ("ink2", False)}
_tw_cache = {}


def _gen_font(s):
    """깨진 글자(U+FFFD)는 한글 글꼴에 없어서 matplotlib에 들어 있는 DejaVu Sans로 그린다."""
    return {"fontfamily": "DejaVu Sans"} if "�" in s else {}


def _tw(ax, s, fs, bold):
    """글자열의 너비(좌표 단위). 끝 공백이 잘리지 않게 "|"를 붙여 재고 뺀다."""
    x0, x1 = ax.get_xlim()
    key = (s, fs, bold, ax.bbox.width / abs(x1 - x0))
    if key not in _tw_cache:
        rend = ax.figure.canvas.get_renderer()
        kw = dict(fontsize=fs, fontweight="bold" if bold else "normal", **_gen_font(s))
        a, b = ax.text(0, 0, s + "|", **kw), ax.text(0, 0, "|", **kw)
        _tw_cache[key] = (a.get_window_extent(rend).width - b.get_window_extent(rend).width) / key[3]
        a.remove(); b.remove()
    return _tw_cache[key]


def _gen_segments(text):
    """«…» 표시와 깨진 글자·줄임표를 (글자열, 모양) 조각으로 나눈다."""
    out = []
    for i, part in enumerate(re.split(r"[«»]", text)):
        if i % 2:
            out.append((part, "h"))
        else:
            out += [(p, "x" if p[0] == "�" else "e" if p[0] == "…" else "g") for p in re.split(r"(�+|…)", part) if p]
    return out


def _gen_wrap(ax, segments, fs, maxw):
    """글자 단위로 줄을 나눈다. 줄 안에 공백이 있으면 마지막 공백에서 끊는다. 돌려주는 값은 줄마다 [글자열, 모양] 목록."""
    lines, line, width, last_sp = [], [], 0.0, None
    for c, st in ((c, st) for t, st in segments for c in t):
        if c == "\n":
            lines.append(line); line, width, last_sp = [], 0.0, None
            continue
        w = _tw(ax, c, fs, GEN_STYLE[st][1])
        if width + w > maxw and line:
            if last_sp is not None and c != " ":
                lines.append(line[:last_sp]); line = line[last_sp + 1:]
            else:
                lines.append(line); line = []
            width, last_sp = sum(_tw(ax, cc, fs, GEN_STYLE[ss][1]) for cc, ss in line), None
        if c == " " and not line:
            continue
        if c == " ":
            last_sp = len(line)
        line.append((c, st)); width += w
    if line:
        lines.append(line)
    merged = []
    for ln in lines:
        runs = []
        for c, st in ln:
            if runs and runs[-1][1] == st:
                runs[-1][0] += c
            else:
                runs.append([c, st])
        merged.append(runs)
    return merged


def fig_gen(T, path):
    fs, lh = 10.5, 0.66
    fig, ax = canvas(T, 9, 7.5, (0, 18), (0, 15))
    title(ax, T, 0.5, 14.5, "같은 prompt에서 규모마다 {다른 문장이 나온다}",
          '"이 영화는" 뒤에 greedy로 생성한 결과 (노트북 셀 41, 56, 52). 강조한 곳 = 뜻이 통하는 부분')
    box(ax, 0.5, 12.0, 2.6, 1.0, T["tint"], T["s1"], GEN_PROMPT, T["ink"], 11.5, bold=True)
    ax.text(3.4, 12.5, "prompt", color=T["ink2"], fontsize=10, va="center")
    xk, xl, xt = 1.2, 2.5, 6.0                          # 줄기, 규모 칸, 문장 칸의 x
    arrow = dict(arrowstyle="-|>", color=T["ink2"], lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=10)
    y, ys, seps = 10.6, [], []
    for name, sub, tag, text in GEN_STAGES:
        lines = _gen_wrap(ax, _gen_segments(text), fs, 17.5 - xt)
        ys.append(y); seps.append(y + 0.62)
        ax.text(xl, y, name, color=T["ink"], fontsize=11.5, fontweight="bold", va="center")
        ax.text(xl + _tw(ax, name, 11.5, True) + 0.25, y, sub, color=T["ink2"], fontsize=10, va="center")
        ax.text(xl, y - lh, tag, color=T["ink2"], fontsize=10, va="center")
        for i, runs in enumerate(lines):
            x = xt
            for s, st in runs:
                col, bold = GEN_STYLE[st]
                ax.text(x, y - i * lh, s, color=T[col], fontsize=fs, fontweight="bold" if bold else "normal",
                        va="center", **_gen_font(s))
                x += _tw(ax, s, fs, bold)
        y -= max(len(lines) * lh, 2 * lh) + 0.75
    for yy in seps[1:]:                                 # 행과 행 사이에만 줄을 긋는다 (첫 행 위, 마지막 행 아래에는 없다)
        ax.plot([xl, 17.5], [yy, yy], color=T["grid"], lw=1)
    ax.plot([xk, xk], [ys[-1], 12.0], color=T["ink2"], lw=1.2)
    for yy in ys:
        ax.annotate("", xy=(xl - 0.2, yy), xytext=(xk, yy), arrowprops=arrow)
    save(fig, T, path)


# ---------- 8. 한글이 byte를 거쳐 BPE token이 되는 과정 ----------
def fig_hangul(T, path):
    fig, ax = canvas(T, 9, 4.9, (0, 18), (0, 9.8))
    title(ax, T, 0.5, 9.4, '"한"은 {token 하나로 합쳐지고} "글"은 byte 3개로 남는다',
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
    save(fig, T, path)


# ---------- 9. mask를 0으로 채울 때와 -inf로 채울 때 ----------
def fig_maskfill(T, path):
    # score 한 행 → softmax → weight 한 행을 칸으로 그린다 (causal-mask-weights 그림의 한 행과 같은 모양).
    panels = [("미래 칸의 score를 0으로", ["2", "1", "0"], [0.665, 0.245, 0.090], "exp(0) = 1이라 미래 token도 weight를 받는다"),
              ("미래 칸의 score를 -inf로", ["2", "1", "-inf"], [0.731, 0.269, 0.0], "exp(-inf) = 0이라 미래 token의 weight는 0이다")]
    cols = ["과거", "과거", "미래 (채운 칸)"]
    nonzero = [w for _, _, ws, _ in panels for w in ws if w > 0]
    lo, hi = min(nonzero), max(nonzero)                 # 두 패널이 같은 색 기준을 쓴다
    tint2 = tuple(b + (c - b) * 0.25 for b, c in zip(matplotlib.colors.to_rgb(T["surface"]), matplotlib.colors.to_rgb(T["s2"])))
    fig, ax = canvas(T, 9, 4.7, (0, 18), (0, 9.4))
    title(ax, T, 0.5, 9.0, "0으로 채우면 미래 token이 {weight 9%}를 받는다",
          "score 한 행 [2, 1, 미래]에 softmax를 한 결과. 원의 넓이와 색 = weight, 각 행의 합 = 1")
    cw, gap = 1.9, 0.15                                 # 칸 너비, 칸 사이
    ys, hs = 5.05, 1.1                                  # score 행의 아래쪽 y, 높이
    yw, hw = 1.75, 1.9                                  # weight 행의 아래쪽 y, 높이
    ax.text(0.5, ys + hs / 2, "score", color=T["ink"], fontsize=11.5, fontweight="bold", va="center")
    ax.text(0.5, yw + hw / 2, "weight", color=T["ink"], fontsize=11.5, fontweight="bold", va="center")
    for k, (name, scores, ws, note) in enumerate(panels):
        x0 = 2.7 + k * 7.9
        cx = lambda j: x0 + j * (cw + gap) + cw / 2
        ax.text(x0, 7.35, name, color=T["ink"], fontsize=11.5, fontweight="bold", va="center")
        for j in range(3):
            future = j == 2
            ax.text(cx(j), 6.5, cols[j], color=T["ink2"], fontsize=10, ha="center", va="center")
            # score 칸: 채운 칸만 옅은 파랑
            box(ax, cx(j) - cw / 2, ys, cw, hs, T["tint"] if future else T["box"], T["s1"] if future else T["axis"],
                scores[j], T["ink"], 13, lw=1.6 if future else 1.2, bold=future)
            # weight 칸: 0이면 가려진 칸(회색), 미래 token이 weight를 받았으면 계열 2 테두리
            w = ws[j]
            leak = future and w > 0
            # 미래 token이 weight를 받은 칸은 계열 2 테두리에, 같은 색을 배경색과 25%로 섞은 색으로 안을 채운다 (sqrt-d-scaling과 같은 표시)
            fill = tint2 if leak else (T["grid"] if w == 0 else T["surface"])
            box(ax, cx(j) - cw / 2, yw, cw, hw, fill, T["s2"] if leak else T["axis"], lw=2 if leak else 1.2)
            if w > 0:
                ax.add_patch(Circle((cx(j), yw + hw * 0.6), 0.68 * math.sqrt(w), fc=ramp(T, (w - lo) / (hi - lo)), ec="none"))
            ax.text(cx(j), yw + 0.33, f"{w:.3f}" if w > 0 else "0", color=T["ink"] if w > 0 else T["ink2"], fontsize=10.5,
                    ha="center", va="center", fontweight="bold" if leak else "normal")
        # score 행에서 weight 행으로
        ax.annotate("", xy=(cx(1), yw + hw + 0.12), xytext=(cx(1), ys - 0.12),
                    arrowprops=dict(arrowstyle="-|>", color=T["ink2"], lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=12))
        ax.text(cx(1) + 0.3, (ys + yw + hw) / 2, "softmax", color=T["ink2"], fontsize=10, va="center")
        ax.text(x0, 1.05, note, color=T["ink2"], fontsize=10, va="center")
    save(fig, T, path)


# ---------- 10. head 분리: 곧바로 view vs view 후 transpose ----------
def fig_headsplit(T, path):
    fig, ax = canvas(T, 9, 5.2, (0, 18), (0, 10.4))
    title(ax, T, 0.5, 10.0, "곧바로 view하면 한 head에 {다른 token의 조각이 섞인다}",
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
    save(fig, T, path)


# ---------- 10-2. head마다 따로 본다 ----------
# 학습된 Smoke 모델(1 epoch) 첫 블록에서 "하다가는"의 마지막 token이 준 weight (E18).
def fig_headweights(T, path):
    W = [[0.224, 0.499, 0.150, 0.126], [0.264, 0.172, 0.309, 0.255],
         [0.244, 0.226, 0.098, 0.432], [0.227, 0.244, 0.190, 0.339]]
    cols = ["하", "다", "가", "는 (query)"]                   # weighted-sum 그림과 같은 이름
    flat = [w for row in W for w in row]
    lo, hi = min(flat), max(flat)
    fig, ax = canvas(T, 9, 4.6, (0, 18), (0, 9.2))
    title(ax, T, 0.5, 8.8, "head 4개가 {각자 다른 token을 본다}",
          'Smoke 모델(1 epoch 학습)의 첫 블록. "하다가는"의 마지막 token "는"이 네 token에 준 weight. 원의 넓이와 색 = weight')
    cw, gap, hw, vgap = 3.55, 0.12, 1.3, 0.16
    x0, ytop = 2.8, 6.65
    cx = lambda j: x0 + j * (cw + gap) + cw / 2
    for j, name in enumerate(cols):
        ax.text(cx(j), ytop + 0.4, name, color=T["ink2"], fontsize=9.5, ha="center", va="center")
    for r, ws in enumerate(W):
        y = ytop - (r + 1) * hw - r * vgap
        ax.text(0.5, y + hw / 2, f"head {r}", color=T["ink"], fontsize=11.5, fontweight="bold", va="center")
        top = max(ws)
        for j, w in enumerate(ws):
            best = w == top                             # 그 head에서 가장 큰 칸은 계열 1 테두리
            box(ax, cx(j) - cw / 2, y, cw, hw, T["surface"], T["s1"] if best else T["axis"], lw=2 if best else 1.2)
            ax.add_patch(Circle((cx(j) - 0.7, y + hw / 2), 0.72 * math.sqrt(w), fc=ramp(T, (w - lo) / (hi - lo)), ec="none"))
            ax.text(cx(j) + 0.7, y + hw / 2, f"{w:.3f}", color=T["ink"], fontsize=10.5, ha="center", va="center",
                    fontweight="bold" if best else "normal")
    ax.text(0.5, 0.45, 'head 0은 "다"에, head 1은 "가"에, head 2와 3은 자기 자신에 가장 큰 weight를 준다', color=T["ink2"], fontsize=10, va="center")
    save(fig, T, path)


# ---------- 10-3. head별 결과를 이어 붙이고 out_proj로 합친다 (위에서 아래로) ----------
# 수치는 Smoke 설정뿐이다: emb_dim 64 = head 4개 × head_dim 16 (E18의 출력 shape와 같다).
def fig_headconcat(T, path):
    fig, ax = canvas(T, 9, 3.5, (0, 18), (0, 7.0))
    title(ax, T, 0.5, 6.6, "head별 결과를 {이어 붙여 하나로 합친다}",
          "Smoke: head_dim 16 × head 4개 = emb_dim 64.  out_proj는 학습되는 Linear(64, 64)")
    bw, bgap, bh = 2.7, 0.45, 0.8
    x0 = 3.9
    y1, y2, y3 = 4.05, 2.35, 0.55                       # head별 결과, 이어 붙인 것, 출력
    sx = x0 + (4 * bw + 3 * bgap - 4 * bw) / 2          # 이어 붙인 띠의 왼쪽 (가운데 정렬)
    arrow = dict(arrowstyle="-|>", color=T["ink2"], lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=11)
    for name, y in [("head별 결과", y1), ("이어 붙이기", y2), ("출력", y3)]:
        ax.text(0.5, y + bh / 2, name, color=T["ink"], fontsize=11.5, fontweight="bold", va="center")
    for r in range(4):
        bx = x0 + r * (bw + bgap)
        box(ax, bx, y1, bw, bh, T["tint"], T["s1"], f"head {r}  (T, 16)", T["ink"], 10.5)
        box(ax, sx + r * bw, y2, bw, bh, T["tint"], T["s1"], f"head {r}의 16칸", T["ink"], 10.5)
        ax.annotate("", xy=(sx + r * bw + bw / 2, y2 + bh + 0.1), xytext=(bx + bw / 2, y1 - 0.1), arrowprops=arrow)
    xe = sx + 4 * bw
    ax.text(xe + 0.3, y2 + bh / 2, "(T, 64)", color=T["ink2"], fontsize=10, va="center")
    xm = sx + 2 * bw
    ax.annotate("", xy=(xm, y3 + bh + 0.1), xytext=(xm, y2 - 0.1), arrowprops=arrow)
    ax.text(xm + 0.3, (y2 + y3 + bh) / 2, "out_proj", color=T["ink2"], fontsize=10, va="center")
    box(ax, sx, y3, 4 * bw, bh, T["s1"], T["s1"], "context_vec (T, 64)", T["on_s1"], 11, bold=True)
    save(fig, T, path)


# ---------- 11. shortcut 유무에 따른 층별 gradient ----------
def fig_shortcut(T, path):
    # 가로축은 역전파가 가는 순서다: 왼쪽이 층 5(출력 쪽), 오른쪽이 층 1(입력 쪽). 수치는 images/experiments.py E5.
    xs = [1, 2, 3, 4, 5]
    off = [0.0002, 0.0001, 0.0007, 0.0014, 0.0050][::-1]      # 적은 순서는 층 1 ~ 층 5, 그리는 순서는 층 5 ~ 층 1
    on = [0.2217, 0.2069, 0.3290, 0.2666, 1.3259][::-1]
    fig = plt.figure(figsize=(9, 4.6), dpi=200, facecolor=T["surface"])
    fig_title(fig, T, 0.04, 0.95, "숏컷이 없으면 입력 쪽 층의 gradient가 {0.0002까지 줄어든다}")
    fig.text(0.04, 0.865, "Linear + GELU 5층 신경망의 층별 weight gradient(평균 절댓값). 세로축은 로그 눈금", color=T["ink2"], fontsize=10.5, va="top")
    ax = fig.add_axes([0.09, 0.14, 0.72, 0.6]); style_axes(ax, T)
    ax.set_yscale("log")
    ax.plot(xs, on, color=T["s1"], lw=2, marker="o", ms=8, mec=T["surface"], mew=2, label="숏컷 있음", solid_capstyle="round", clip_on=False, zorder=5)
    ax.plot(xs, off, color=T["s2"], lw=2, marker="o", ms=8, mec=T["surface"], mew=2, label="숏컷 없음", solid_capstyle="round", clip_on=False, zorder=5)
    ax.text(5.14, on[-1], f"숏컷 있음 {on[-1]:.4f}", color=T["ink"], fontsize=10.5, va="center")
    ax.text(5.14, off[-1], f"숏컷 없음 {off[-1]:.4f}", color=T["ink"], fontsize=10.5, va="center")
    ax.text(1.0, on[0] * 1.75, f"{on[0]:.4f}", color=T["ink"], fontsize=10.5, ha="center", va="bottom")
    ax.text(1.0, off[0] * 1.75, f"{off[0]:.4f}", color=T["ink"], fontsize=10.5, ha="center", va="bottom")
    ax.set_xlim(0.75, 5.1); ax.set_ylim(0.00005, 5)
    ax.set_xticks(xs); ax.set_xticklabels(["층 5\n(출력 쪽)", "층 4", "층 3", "층 2", "층 1\n(입력 쪽)"])
    ax.set_yticks([0.0001, 0.001, 0.01, 0.1, 1]); ax.set_yticklabels(["0.0001", "0.001", "0.01", "0.1", "1"])
    ax.minorticks_off()
    ax.set_ylabel("gradient", color=T["ink2"], fontsize=10.5)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False, fontsize=10.5, handlelength=1.6)
    for t in leg.get_texts():
        t.set_color(T["ink2"])
    # 가로축 아래에 역전파 방향을 적는다 (층 번호가 거꾸로인 이유)
    ax.annotate("", xy=(4.1, -0.19), xytext=(3.25, -0.19), xycoords=("data", "axes fraction"), textcoords=("data", "axes fraction"),
                arrowprops=dict(arrowstyle="-|>", color=T["ink2"], lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=11), annotation_clip=False)
    ax.text(3.15, -0.19, "역전파가 가는 방향", color=T["ink2"], fontsize=10, ha="right", va="center", transform=ax.get_xaxis_transform())
    save(fig, T, path)


# ---------- 12. FeedForward: Linear → GELU → Linear, 그리고 GELU와 ReLU ----------
# 점은 images/experiments.py E21: 노트북 셀 40이 저장한 Smoke checkpoint, 첫 블록의 ff, "하다가는"의 마지막 token "는".
# 첫 Linear 뒤 256칸(4 * emb_dim)의 값이다. GELU 뒤 값은 src/model.py의 GELU와 같은 식으로 계산한다.
FF_HIDDEN = [
    -0.301, 0.094, 0.117, 0.890, -0.320, 1.343, 0.530, -0.018, -0.308, 0.374, -0.319, 0.777, -1.781, 0.849, 0.428, 0.034,
    -1.458, 0.671, 0.042, -0.760, -0.584, 1.235, -0.323, 1.203, 0.276, 1.155, -1.000, 1.089, 0.314, -0.012, 1.278, 0.874,
    -0.379, 1.043, 0.369, 0.848, -0.799, -0.269, 0.160, -0.001, -0.577, -0.800, -0.259, -1.407, 1.146, -0.224, 0.683, 0.534,
    0.101, 0.445, -0.303, -0.548, -0.467, -0.773, -0.122, 0.954, 0.488, 0.010, 0.613, -0.030, 0.611, -0.144, -0.194, -1.012,
    0.412, 1.327, 0.178, -0.202, -0.207, 0.288, -0.127, 0.380, -0.585, 0.597, 0.185, -0.040, 0.580, -0.957, 0.772, 0.058,
    -0.270, 0.508, -0.041, -0.253, -0.314, 0.396, -0.305, 1.381, 0.805, 0.948, 0.390, -1.202, -0.086, 0.406, 1.236, 0.303,
    -0.900, 1.105, -0.019, -0.210, 0.231, -0.075, -0.543, -0.148, -0.654, 1.591, 0.061, -0.615, -0.831, -0.553, -0.552, 0.359,
    -0.212, 0.542, 0.082, 1.110, -0.455, 0.511, 0.144, 0.623, -1.091, 0.264, -0.749, 1.069, -0.179, 1.154, 0.174, 1.522,
    0.554, 0.874, 0.922, 0.855, 1.367, 0.789, 0.603, 0.778, -0.777, 0.494, 1.037, -0.421, -0.404, 1.532, -0.620, -0.309,
    -0.782, -0.141, 0.529, -0.077, 0.837, 0.358, 0.518, 0.620, 0.433, 0.975, -0.380, -0.521, -0.779, 0.492, -0.041, -0.372,
    0.591, 0.166, 0.170, 0.073, 1.139, 0.400, -0.508, 0.983, -0.185, 0.247, -0.443, 0.173, 0.314, -0.931, -0.339, 0.372,
    0.157, -0.044, 0.326, 0.735, 0.241, -0.520, 0.126, 1.128, 0.342, 0.410, 0.321, 0.783, 0.467, -0.417, 0.356, 1.878,
    0.764, -0.881, -0.293, -1.031, 0.681, 0.805, 0.252, -0.707, -0.404, -0.855, 0.707, -0.295, 0.615, -0.014, -0.249, -0.241,
    -0.298, 0.120, 1.106, 1.256, 0.528, -0.637, 1.400, 0.398, 1.105, -0.244, -1.086, -0.889, -0.091, 0.371, 0.549, 1.045,
    0.712, 1.072, -0.171, -0.118, -0.545, 0.681, 0.099, -0.415, -0.212, -0.212, 0.090, 0.426, -0.024, 1.358, -1.059, 1.424,
    0.784, 0.450, -0.641, 0.212, 0.085, 1.483, 1.372, 1.302, -0.252, 0.304, 0.125, -0.004, 0.427, 0.015, -0.533, 0.164]
LINE_ALPHA = 0.25    # gelu-relu 그림에서 ReLU·GELU 곡선의 농도 (배경색과 섞는 비율)


def fig_gelu(T, path):
    gelu = lambda x: 0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))   # src/model.py GELU와 같은 식
    after = [gelu(v) for v in FF_HIDDEN]
    neg = [g for v, g in zip(FF_HIDDEN, after) if v < 0]
    n_neg, n_pos = len(neg), sum(1 for v in FF_HIDDEN if v > 0)                                    # 108, 148
    fig = plt.figure(figsize=(9, 5.6), dpi=200, facecolor=T["surface"])
    fig_title(fig, T, 0.04, 0.96, "FeedForward는 4배로 넓힌 값을 {GELU 곡선으로 휘게 한다}")
    fig.text(0.04, 0.892, 'Smoke 모델(emb_dim = 64)의 첫 블록, "하다가는"의 token "는". 점 = 첫 Linear 뒤 256칸(4 * emb_dim)의 실제 값',
             color=T["ink2"], fontsize=10.5, va="top")

    # 윗줄: 입력 → Linear → GELU → Linear → 출력. 크기는 코드의 변수명으로 적는다.
    fa = fig.add_axes([0.04, 0.7, 0.92, 0.12]); fa.set_xlim(0, 18); fa.set_ylim(0, 1.3); fa.axis("off")
    kinds = {"plain": (T["box"], T["axis"], T["ink"], T["ink2"], 1.2),
             "op": (T["tint"], T["s1"], T["ink"], T["ink"], 1.4),
             "strong": (T["s1"], T["s1"], T["on_s1"], T["on_s1"], 1.4)}
    nodes = [("입력", "emb_dim", "plain", 2.2), ("Linear", "emb_dim → 4 * emb_dim", "op", 3.9), ("GELU", None, "strong", 2.2),
             ("Linear", "4 * emb_dim → emb_dim", "op", 3.9), ("출력", "emb_dim", "plain", 2.2)]
    x, gp = 0.3, 0.65
    for i, (name, sub, kind, w) in enumerate(nodes):
        fc, ec, tc, sc, lw = kinds[kind]
        box(fa, x, 0.05, w, 1.2, fc, ec, lw=lw)
        fa.text(x + w / 2, 0.84 if sub else 0.65, name, color=tc, fontsize=11, ha="center", va="center", fontweight="bold")
        if sub:
            fa.text(x + w / 2, 0.4, sub, color=sc, fontsize=9.5, ha="center", va="center")
        if i < len(nodes) - 1:
            fa.annotate("", xy=(x + w + gp - 0.08, 0.65), xytext=(x + w + 0.08, 0.65),
                        arrowprops=dict(arrowstyle="-|>", color=T["ink2"], lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=11))
        x += w + gp

    # 아래: GELU와 ReLU 곡선, 그 위에 실제 256칸
    ax = fig.add_axes([0.08, 0.11, 0.86, 0.5]); style_axes(ax, T)
    xs = [i / 50 for i in range(-125, 111)]
    ax.axvline(0, color=T["axis"], lw=1); ax.axhline(0, color=T["axis"], lw=1)
    # 곡선은 옅게, 실제 값인 점은 진하게 그린다 (점이 주인공이다).
    # alpha로 옅게 하면 y = 0의 축 선이나 다른 곡선과 겹친 곳만 색이 달라진다. 그래서 배경색과 미리 섞은 불투명 색을 쓴다.
    bg = matplotlib.colors.to_rgb(T["surface"])
    faint = lambda key: tuple(b + (c - b) * LINE_ALPHA for b, c in zip(bg, matplotlib.colors.to_rgb(T[key])))
    ax.plot(xs, [max(0.0, v) for v in xs], color=faint("s2"), lw=2, label="ReLU", solid_capstyle="round", zorder=3)
    ax.plot(xs, [gelu(v) for v in xs], color=faint("s1"), lw=2, label="GELU", solid_capstyle="round", zorder=4)
    ax.plot(FF_HIDDEN, after, ls="none", marker="o", ms=5, color=T["s1"], mec=T["surface"], mew=0.8, zorder=6)
    ax.text(-1.2, -0.42, f"음수였던 {n_neg}칸: 모두 {min(neg):.3f} ~ 0 사이로 눌린다", color=T["ink"], fontsize=10.5, ha="center", va="top")
    ax.text(2.15, 0.3, f"양수였던 {n_pos}칸: 거의 그대로 지나간다", color=T["ink"], fontsize=10.5, ha="right", va="top")
    ax.set_xlim(-2.5, 2.2); ax.set_ylim(-0.75, 2.1); ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_yticks([0, 1, 2])
    ax.set_xlabel("첫 Linear 뒤의 값 (GELU 입력)", color=T["ink2"], fontsize=10.5); ax.set_ylabel("GELU 뒤의 값", color=T["ink2"], fontsize=10.5)
    leg = ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), ncol=2, frameon=False, fontsize=10.5, handlelength=1.6)
    for t in leg.get_texts():
        t.set_color(T["ink"])                        # 곡선이 옅어서 이름은 본문 글자색으로 진하게 (다크에서는 흰색)
    save(fig, T, path)


# ---------- 13. 학습은 모든 위치, 생성은 마지막 위치 ----------
def fig_lastpos(T, path):
    fig, ax = canvas(T, 9, 5.5, (0, 18), (0, 11.0))
    title(ax, T, 0.5, 10.6, "생성할 때는 {마지막 위치의 logits만} 쓴다",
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
    save(fig, T, path)


# ---------- 14. Day 8: 마지막 non-pad 위치 ----------
def fig_lastnonpad(T, path):
    fig, ax = canvas(T, 9, 4.3, (0, 18), (0, 8.6))
    title(ax, T, 0.5, 8.2, "분류는 문장마다 {마지막 non-pad 위치}의 logits를 쓴다",
          "길이 8로 맞춘 리뷰 3개 (0 = 오른쪽에 붙인 pad).  non-pad 개수 − 1 = 마지막 유효 위치")
    rows = [("샘플 0", [268, 260, 295, 272, 0, 0, 0, 0], 3, "4개 → 위치 3"),
            ("샘플 1", [15, 42, 0, 0, 0, 0, 0, 0], 1, "2개 → 위치 1"),
            ("샘플 2", [0, 0, 0, 0, 0, 0, 0, 0], 0, "0개 → 위치 0")]
    x0, w, step, h = 2.6, 1.22, 1.4, 0.95
    for c in range(8):
        ax.text(x0 + c * step + w / 2, 6.55, f"위치 {c}", color=T["ink2"], fontsize=10, ha="center", va="center")
    for r, (lab, ids, last, note) in enumerate(rows):
        y = 5.15 - r * 1.4
        ax.text(0.5, y + h / 2, lab, color=T["ink"], fontsize=11.5, va="center", fontweight="bold")
        for c, v in enumerate(ids):
            x = x0 + c * step
            if c == last:
                box(ax, x, y, w, h, T["s1"], T["s1"], str(v), T["on_s1"], 12.5, bold=True)
            elif c == 7:
                box(ax, x, y, w, h, T["surface"], T["s2"], str(v), T["ink2"], 12, lw=2)
            elif v != 0:
                box(ax, x, y, w, h, T["box"], T["axis"], str(v), T["ink"], 12)
            else:
                box(ax, x, y, w, h, T["surface"], T["grid"], str(v), T["ink2"], 12)
        ax.text(x0 + 8 * step + 0.15, y + h / 2, note, color=T["ink"], fontsize=11, va="center")
    lx, ly = 0.5, 0.75
    for fc, ec, lw_, lab, dx in [(T["s1"], T["s1"], 1.2, "과제: 마지막 non-pad 위치 (전부 pad면 위치 0)", 8.4),
                                 (T["surface"], T["s2"], 2, "교재 [:, -1, :]가 읽는 위치 (pad)", 6.0),
                                 (T["box"], T["axis"], 1.2, "리뷰 token", 0)]:
        box(ax, lx, ly, 0.5, 0.42, fc, ec, lw=lw_)
        ax.text(lx + 0.68, ly + 0.21, lab, color=T["ink2"], fontsize=10, va="center")
        lx += dx
    save(fig, T, path)


# ---------- 15. Day 8: 동결 범위 ----------
# 위: 모델 순서대로 부분 6개(동결 회색, 학습 파랑)와 parameter 수. 아래: 같은 순서로 이어 붙인 100% 막대.
# "맨 끝만 학습한다"(위치)와 "41.3%만 학습한다"(비율)를 한 장에 보인다. 수치는 노트북 셀 47과 images/experiments.py.
FZ = [("tok_emb", "tok_emb", 19200, False), ("pos_emb", "pos_emb", 2048, False), ("블록 1", "블록 1", 49792, False),
      ("블록 2 (마지막)", "블록 2\n(마지막)", 49792, True), ("final_norm", "final_norm", 128, True),
      ("out_head (새로 만듦)", "out_head\n(새로 만듦)", 130, True)]


def fig_freeze(T, path):
    total = sum(p[2] for p in FZ); trained = sum(p[2] for p in FZ if p[3])
    fig, ax = canvas(T, 9, 3.6, (0, 18), (0.6, 7.8))
    title(ax, T, 0.5, 7.4, f"Smoke 분류 모델은 가중치의 {{{trained / total:.1%}만}} 학습한다",
          f"prepare_for_classification 뒤의 모델. 위: 부분별 parameter 수, 아래: 전체 {total:,}개에서 차지하는 몫")
    # 위: 모델 흐름
    x0, x1, y, h, gap = 0.5, 17.5, 4.0, 1.25, 0.42
    w = (x1 - x0 - gap * (len(FZ) - 1)) / len(FZ)
    for k, (_, label, n, tr) in enumerate(FZ):
        x = x0 + k * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.14", fc=T["s1"] if tr else T["panel"], ec="none"))
        ax.text(x + w / 2, y + h / 2, label, color=T["on_s1"] if tr else T["ink"], fontsize=10.5, ha="center", va="center",
                fontweight="bold", linespacing=1.3)
        ax.text(x + w / 2, y - 0.38, f"{n:,}", color=T["ink"], fontsize=10.5, ha="center", va="center")
        ax.text(x + w / 2, y - 0.82, "학습" if tr else "동결", color=T["s1"] if tr else T["ink2"], fontsize=9.5, ha="center", va="center",
                fontweight="bold" if tr else "normal")
        if k:
            ax.add_patch(FancyArrowPatch((x - gap + 0.06, y + h / 2), (x - 0.06, y + h / 2), arrowstyle="-|>", mutation_scale=8,
                                         color=T["axis"], lw=1.1, shrinkA=0, shrinkB=0))
    # 아래: 100% 막대 (같은 순서). final_norm·out_head는 폭이 0.02단위쯤이라 파란 조각 끝에 붙어 보인다.
    by, bh, s, x = 1.5, 0.75, (x1 - x0) / total, x0
    for _, _, n, tr in FZ:
        ax.add_patch(Rectangle((x, by), n * s, bh, fc=T["s1"] if tr else T["grid"], ec=T["surface"], lw=1.5))
        x += n * s
    xs = x0 + (total - trained) * s
    ax.text((x0 + xs) / 2, by + bh / 2, f"동결  {total - trained:,}개 · {1 - trained / total:.1%}", color=T["ink"], fontsize=10.5,
            ha="center", va="center", fontweight="bold")
    ax.text((xs + x1) / 2, by + bh / 2, f"학습  {trained:,}개 · {trained / total:.1%}", color=T["on_s1"], fontsize=10.5,
            ha="center", va="center", fontweight="bold")
    save(fig, T, path)


# ---------- 16. causal mask를 끄고 학습하면 ----------
def fig_nomask(T, path):
    cats = ["학습 loss\n(400번째 step)", "처음 보는 데이터의 loss\n(모든 위치로 계산)", "생성 조건의 loss\n(앞 16개 → 다음 1개)"]
    on, off = [5.333, 5.953, 5.958], [0.204, 0.219, 9.268]
    fig = plt.figure(figsize=(9, 4.7), dpi=200, facecolor=T["surface"])
    fig_title(fig, T, 0.04, 0.955, "mask를 끄면 loss는 낮아지지만 {생성 조건에서는 무너진다}")
    fig.text(0.04, 0.87, "예측할 수 없는 무작위 token으로 Smoke 모델을 400 step 학습.  mask가 없으면 옆 칸의 정답을 베낀다", color=T["ink2"], fontsize=10.5, va="top")
    ax = fig.add_axes([0.07, 0.2, 0.88, 0.5]); style_axes(ax, T)
    ax.set_xlim(-0.6, 3.15); ax.set_ylim(0, 10.5); ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.axhline(5.690, color=T["axis"], lw=1.2)
    ax.text(2.42, 5.86, "아무렇게나 찍을 때\nln(296) = 5.69", color=T["ink2"], fontsize=9.5, ha="left", va="bottom", linespacing=1.4)
    wbar = 0.24
    for i in range(3):
        for vals, col, dx in ((on, T["s1"], -0.14), (off, T["s2"], 0.14)):
            ax.bar(i + dx, vals[i], width=wbar, color=col, ec=T["surface"], lw=2, zorder=3)
            ax.text(i + dx, vals[i] + 0.2, f"{vals[i]:.3f}", color=T["ink"], fontsize=10.5, ha="center", va="bottom", zorder=4)
    ax.set_xticks(range(3)); ax.set_xticklabels(cats, linespacing=1.4)
    ax.tick_params(axis="x", colors=T["ink"], labelsize=10.5, pad=6)
    lx = 0.62
    for col, lab in [(T["s1"], "mask 켬"), (T["s2"], "mask 끔")]:
        fig.patches.append(Rectangle((lx, 0.742), 0.022, 0.03, transform=fig.transFigure, fc=col, ec="none"))
        fig.text(lx + 0.03, 0.757, lab, color=T["ink2"], fontsize=10, va="center")
        lx += 0.14
    save(fig, T, path)


# ---------- 17. Day별 위치 (GPT 모델 구조에서 이번 Day가 구현한 곳) ----------
# 수치 없음. 상자 이름은 src/model.py, src/attention.py의 모듈 이름을 따랐다.
WHERE = {
    2: ("{Day 2}는 텍스트를 token ID로 바꾸는 {토큰화}를 구현했다", {"tok": "on"}),
    3: ("{Day 3}은 token ID로 {입력·정답 쌍을 만드는 부분}을 구현했다", {"data": "on", "emb": "tint"}),
    4: ("{Day 4}는 {어텐션 계산(head 하나)}을 구현했다", {"blk": "on"}),
    5: ("{Day 5}는 {마스크드 멀티 헤드 어텐션}을 구현했다", {"blk": "on"}),
    6: ("{Day 6}은 {층 정규화, 피드 포워드, 숏컷}으로 블록을 조립했다",
        {"blk": "on", "n1": "on", "n2": "on", "ff": "on", "add1": "on", "add2": "on"}),
    7: ("{Day 7}은 부품을 이어 {logits를 만들고 loss와 생성}에 썼다",
        {"emb": "on", "fnorm": "on", "head": "on", "use": "on", "blk": "tint"}),
    8: ("{Day 8}은 {출력 층을 분류용으로} 바꿨다", {"head": "on", "blk": "tint", "fnorm": "tint"}),
}


# 위치 그림의 스타일: 상자는 테두리 없이 색으로만 구분한다. 그림 바탕은 페이지 배경색(surface)이고,
# "이번 Day에 구현한 부분의 안쪽" 블록만 옅은 회색(panel)으로 깐다.
# 보통 상자는 바탕과 반대 색이다: 흰 바탕 위에서는 옅은 회색, 회색 블록 위에서는 바탕색.
# 다크는 색 차이가 작아서 보통 상자와 블록에 가는 선(edge)을 더한다.
SOFT = {"light": dict(edge=None, line="#a3adb8"), "dark": dict(edge="#30363d", line="#6e7681")}


def make_where(day):
    main, st = WHERE[day]

    def fig_where(T, path):
        S = SOFT["dark" if T is THEMES["dark"] else "light"]
        E = 1.6                                            # 아래 줄 블록을 세로로 늘린 만큼 (글자 사이를 넓히려고 키웠다)
        W, H = 23.0, 9.1 + E
        fig, ax = canvas(T, 9, 9 * H / W, (0, W), (0, H))
        title(ax, T, 0.5, 8.7 + E, main, "GPT 모델 구조에서의 위치.  아래 줄은 이번 Day에 구현한 부분의 안쪽")

        def rbox(x, y, w, h, fc, r=0.12, z=1.0, ec="none", lw=0):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))

        def plain(x, y, w, h, r=0.12, z=0.3, on_block=False):
            """보통 상자. 흰 바탕 위에서는 옅은 회색(panel), 회색 블록 위에서는 바탕색(surface)으로 칠한다."""
            rbox(x, y, w, h, T["surface"] if on_block else T["panel"], r, z, ec=S["edge"] or "none", lw=1 if S["edge"] else 0)

        def node(key, x, y, w, h, name, code=None, fs=10.5, z=0.3):
            s = st.get(key)
            tc, cc = (T["on_s1"], T["on_s1"]) if s == "on" else (T["ink"], T["ink2"])
            if s in ("on", "tint"):
                rbox(x, y, w, h, T["s1"] if s == "on" else T["tint"], z=z + 0.7)
            else:
                plain(x, y, w, h, z=z)
            if code:
                ax.text(x + w / 2, y + h * 0.66, name, color=tc, fontsize=fs, ha="center", va="center", fontweight="bold", zorder=3)
                ax.text(x + w / 2, y + h * 0.27, code, color=cc, fontsize=9.5, ha="center", va="center", zorder=3)
            else:
                ax.text(x + w / 2, y + h / 2, name, color=tc, fontsize=fs, ha="center", va="center", fontweight="bold", zorder=3)

        def arrow(x1, y1, x2, y2, col=None, lw=1.2, cs="arc3,rad=0"):
            ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, color=col or S["line"], lw=lw,
                                         connectionstyle=cs, shrinkA=0, shrinkB=0, zorder=2.5))

        def pill_w(text):
            return 0.46 + 0.21 * len(text) + 0.13 * sum(1 for c in text if "가" <= c <= "힣")

        def pill(xc, yc, text, fc, tc):
            """연결선 위에 얹는 알약 모양 이름표."""
            w = pill_w(text)
            rbox(xc - w / 2, yc - 0.3, w, 0.6, fc, r=0.3, z=4)
            ax.text(xc, yc, text, color=tc, fontsize=9.5, ha="center", va="center", fontweight="bold", zorder=5)

        # 윗줄: 전체 흐름
        y1, h1, gap = 5.6 + E, 1.25, 0.32
        top = [("text", 1.4, "텍스트", "str"), ("tok", 2.5, "토큰화", "BPETokenizer"),
               ("data", 2.6, "입력·정답 쌍", "GPTDatasetV1"), ("emb", 3.6, "임베딩", "tok_emb + pos_emb"),
               ("blk", 2.8, "블록 × N", "trf_blocks"), ("fnorm", 2.3, "최종 정규화", "final_norm"),
               ("head", 1.9, "출력 층", "out_head"), ("use", 2.9, "loss · 생성", "logits를 받아 씀")]
        x = (W - sum(t[1] for t in top) - gap * (len(top) - 1)) / 2
        pos = {}
        for i, (key, w, name, code) in enumerate(top):
            node(key, x, y1, w, h1, name, code)
            pos[key] = (x, w)
            if i:
                arrow(x - gap + 0.03, y1 + h1 / 2, x - 0.03, y1 + h1 / 2)
            x += w + gap

        # 아랫줄: 이번 Day에 구현한 부분의 안쪽을 담은 옅은 회색 블록. 윗줄에서 이번 Day의 상자와 선으로 잇는다.
        # 블록 안의 보통 상자는 바탕색(surface)으로 칠한다.
        # 예시 값의 출처: Day 2는 과제 문서의 "aaabdaaabac"(노트북 셀 9), Day 3은 과제 문서의 [10, 11, 12, 13, 14],
        # Day 8은 tests/test_finetune.py의 test_uses_last_non_pad_position(token 5, 6, 7 뒤에 pad)이다.
        fx0, fx1, fy0, fy1 = 1.6, 21.4, 1.15, 4.8 + E
        ka, kb = {2: ("tok", "tok"), 3: ("data", "data"), 4: ("blk", "blk"), 5: ("blk", "blk"), 6: ("blk", "blk"),
                  7: ("head", "use"), 8: ("head", "head")}[day]
        ax.plot([pos[ka][0], fx0 + 0.3], [y1, fy1], color=S["line"], lw=1, zorder=0.15)
        ax.plot([pos[kb][0] + pos[kb][1], fx1 - 0.3], [y1, fy1], color=S["line"], lw=1, zorder=0.15)
        rbox(fx0, fy0, fx1 - fx0, fy1 - fy0, T["panel"], r=0.25, z=0.3, ec=S["edge"] or "none", lw=1 if S["edge"] else 0)

        def label(text):
            ax.text(fx0 + 0.5, fy1 - 0.55, text, color=T["ink2"], fontsize=10, ha="left", va="center", zorder=3)

        def note(x, y, text, **kw):
            ax.text(x, y, text, color=T["ink2"], fontsize=10, va="center", zorder=3, **kw)

        def chip(x, y, w, h, name, sub=None, kind="op"):
            fc, tc = {"op": (T["tint"], T["ink"]), "plain": (T["surface"], T["ink"]), "on": (T["s1"], T["on_s1"])}[kind]
            rbox(x, y, w, h, fc)
            ax.text(x + w / 2, y + h * (0.66 if sub else 0.5), name, color=tc, fontsize=10.5, ha="center", va="center", fontweight="bold", zorder=3)
            if sub:
                ax.text(x + w / 2, y + h * 0.28, sub, color=tc if kind == "on" else T["ink2"], fontsize=10, ha="center", va="center", zorder=3)

        def cell(x, y, w, h, fc, text, tc, bold=False, r=0.1):
            rbox(x, y, w, h, fc, r=r)
            ax.text(x + w / 2, y + h / 2, text, color=tc, fontsize=10.5, ha="center", va="center", fontweight="bold" if bold else "normal", zorder=3)

        def cells(x, y, vals, cw, ch, fc, tc, bold=False, cg=0.08):
            for j, v in enumerate(vals):
                cell(x + j * (cw + cg), y, cw, ch, fc, str(v), tc, bold)

        def dot(x, y):
            ax.add_patch(Circle((x, y), 0.11, fc=T["s1"], ec="none", zorder=5))

        def conn(x1, y1, x2, y2, text=None, rad=0.0, at=0.5, dy=0.0):
            """이번 Day의 흐름을 나타내는 파란 연결선. 시작에 점을 찍고, text가 있으면 선 위에 이름표를 얹는다."""
            dot(x1, y1)
            arrow(x1, y1, x2, y2, col=T["s1"], lw=1.6, cs=f"arc3,rad={rad}")
            if text:
                pill(x1 + (x2 - x1) * at, y1 + (y2 - y1) * at + dy, text, T["s1"], T["on_s1"])

        def result(x, yc, text, w, tail=None):
            """흐름의 끝에 놓는 둥근 결과 칩."""
            rbox(x, yc - 0.42, w, 0.84, T["surface"], r=0.42)
            ax.text(x + w / 2, yc, text, color=T["ink"], fontsize=10.5, ha="center", va="center", fontweight="bold", zorder=3)
            if tail:
                note(x + w + 0.25, yc, tail)

        def pipeline(x1, x2, yc, steps):
            """연결선 하나 위에 단계 이름표를 차례로 얹는다. steps = (이름, 설명, 이번 Day의 것인가).
            설명은 이름표의 위·아래에 번갈아 적어서 옆 설명과 겹치지 않게 한다."""
            conn(x1, yc, x2, yc)
            ws = [pill_w(name) for name, _, _ in steps]
            g = (x2 - 0.25 - x1 - 0.25 - sum(ws)) / (len(steps) + 1)
            x = x1 + 0.25 + g
            for i, ((name, sub, mine), w) in enumerate(zip(steps, ws)):
                pill(x + w / 2, yc, name, T["s1"] if mine else T["tint"], T["on_s1"] if mine else T["ink"])
                note(x + w / 2, yc + (-0.85 if i % 2 == 0 else 0.85), sub, ha="center")
                x += w + g

        YC = (fy0 + fy1 - 0.7) / 2                           # 블록 안에서 내용이 놓이는 세로 가운데 (위쪽 0.7은 블록 이름 줄)
        if day == 2:
            label('BPETokenizer.train: 가장 자주 붙어 나온 쌍을 새 token으로 합친다  (예: "aaabdaaabac")')
            ch = 0.8
            ym = YC + 0.15 - ch / 2
            note(2.4, ym + ch + 0.5, "byte 11개")
            cells(2.4, ym, list("aaabdaaabac"), 0.6, ch, T["surface"], T["ink"])
            conn(10.1, ym + ch / 2, 12.8, ym + ch / 2, "3번 병합")
            x = 13.05
            note(x, ym + ch + 0.5, "token 5개")
            for piece, tid, w in (("aaab", 262, 1.7), ("d", 104, 0.8), ("aaab", 262, 1.7), ("a", 101, 0.8), ("c", 103, 0.8)):
                merged = len(piece) > 1
                cell(x, ym, w, ch, T["s1"] if merged else T["surface"], piece, T["on_s1"] if merged else T["ink"], bold=merged)
                ax.text(x + w / 2, ym - 0.42, str(tid), color=T["ink2"], fontsize=9.5, ha="center", va="center", zorder=3)
                x += w + 0.08
            note(2.4, fy0 + 0.75, "병합 순서:  260 = aa  →  261 = ab  →  262 = aaab")
        elif day == 3:
            label("GPTDatasetV1의 슬라이딩 윈도  (max_length = 3, stride = 1)")
            cw, ch, rg, gg = 0.95, 0.64, 0.14, 0.75               # 칸 너비·높이, input과 target 줄 사이, 두 쌍 사이
            ids = [10, 11, 12, 13, 14]
            ys = YC - ch / 2
            note(2.4, ys + ch + 0.5, "token IDs")
            cells(2.4, ys, ids, cw, ch, T["surface"], T["ink"])
            x0 = 13.0
            gh = 2 * ch + rg                                    # 한 쌍의 높이
            for k, sign in enumerate((1, -1)):
                gc = YC + sign * (gh + gg) / 2                  # 이 쌍의 세로 가운데
                yi, yt = gc + rg / 2, gc - rg / 2 - ch          # input 줄, target 줄의 아래쪽
                conn(7.75, YC, x0 - 1.6, gc, f"시작 {k}", rad=-0.25 * sign, at=0.55, dy=0.18 * sign)
                note(x0 - 0.25, yi + ch / 2, "input", ha="right")
                note(x0 - 0.25, yt + ch / 2, "target", ha="right")
                cells(x0, yi, ids[k:k + 3], cw, ch, T["s1"], T["on_s1"], bold=True)
                cells(x0, yt, ids[k + 1:k + 4], cw, ch, T["s2"], T["on_s1"], bold=True)
            note(16.8, YC, "target은 input을 한 칸 민 것")
        elif day == 4:
            label("scaled_dot_product_attention: 블록 안에서 head 하나가 하는 계산")
            chip(2.3, YC - 0.65, 2.9, 1.3, "Q · K · V", "(B, T, D)", "plain")
            pipeline(5.2, 17.25, YC, [("score", "Q @ K 전치", True), ("mask", "미래 칸을 -inf로", True), ("scaling", "sqrt(D)로 나눔", True),
                                      ("softmax", "행의 합 1", True), ("가중합", "weight @ V", True)])
            result(17.4, YC, "context_vec", 2.9)
        elif day == 5:
            label("MultiHeadAttention.forward: head로 나누고, 계산하고, 다시 합친다")
            chip(2.1, YC - 0.65, 2.6, 1.3, "입력 x", "(B, T, d_in)", "plain")
            pipeline(4.7, 17.85, YC, [("Q·K·V", "Linear 세 개", True), ("head 분리", "view → transpose", True), ("Day 4", "Day 4 함수를 head마다", False),
                                      ("head 결합", "transpose → contiguous → view", True), ("out_proj", "결과를 섞는다", True)])
            result(18.0, YC, "context_vec", 2.9)
        elif day == 6:
            label("트랜스포머 블록 하나")
            ym, hb = YC - 0.35, 1.3
            node("n1", 3.0, ym - hb / 2, 2.6, hb, "층 정규화", "norm1")
            # 어텐션: 바깥 상자(멀티 헤드) 안에 계산 상자(head 하나). 이 Day에 구현한 부분이 아니라 보통 상자로 둔다.
            rbox(6.2, ym - 1.15, 5.4, 2.5, T["surface"])
            ax.text(6.2 + 2.7, ym + 0.93, "마스크드 멀티 헤드 어텐션", color=T["ink"], fontsize=10.5, ha="center", va="center", fontweight="bold", zorder=3)
            node("calc", 6.55, ym - 0.9, 4.7, 1.3, "어텐션 계산", "head 하나: score → softmax", z=1.5)
            node("n2", 13.7, ym - hb / 2, 2.6, hb, "층 정규화", "norm2")
            node("ff", 16.9, ym - hb / 2, 2.9, hb, "피드 포워드", "ff")
            for cx in (12.5, 20.6):
                ax.add_patch(Circle((cx, ym), 0.36, fc=T["s1"], ec="none", zorder=3))
                ax.text(cx, ym, "+", color=T["on_s1"], fontsize=11, ha="center", va="center", fontweight="bold", zorder=4)
            ys = ym + 2.05                                      # 숏컷 선의 높이
            for xb, xa in ((2.3, 12.5), (13.25, 20.6)):
                dot(xb, ym)                                  # 숏컷이 갈라지는 곳
                ax.plot([xb, xb, xa], [ym, ys, ys], color=T["s1"], lw=1.6, solid_capstyle="round", solid_joinstyle="round", zorder=2.5)
                arrow(xa, ys, xa, ym + 0.38, col=T["s1"], lw=1.6)
                pill((xb + xa) / 2, ys, "숏컷", T["s1"], T["on_s1"])
            arrow(fx0, ym, 2.97, ym); arrow(5.6, ym, 6.17, ym); arrow(11.6, ym, 12.12, ym)
            arrow(12.86, ym, 13.67, ym); arrow(16.3, ym, 16.87, ym); arrow(19.8, ym, 20.22, ym)
            ax.plot([20.96, fx1], [ym, ym], color=S["line"], lw=1.2, zorder=2.5)
        elif day == 7:
            label("GPTModel.forward가 만든 logits를 두 곳에 쓴다")
            chip(2.5, YC - 0.7, 3.7, 1.4, "logits", "(B, T, vocab_size)", "plain")
            for sign, where, name, sub, res, rw, tail in ((1, "모든 위치", "calc_loss_batch", "cross entropy", "loss", 1.5, "숫자 하나"),
                                                          (-1, "마지막 위치", "generate_text_simple", "argmax", "새 token", 2.3, "뒤에 붙여 다시 입력")):
                yy = YC + sign * 1.1
                conn(6.2, YC, 9.55, yy, where, rad=-0.28 * sign, at=0.507, dy=0.2 * sign)
                chip(9.6, yy - 0.65, 4.8, 1.3, name, sub)
                arrow(14.55, yy, 15.65, yy)
                result(15.75, yy, res, rw, tail)
        elif day == 8:
            label("분류용으로 바꾼 두 곳")
            h = 1.3
            y = YC - 0.1 - h / 2
            yh = YC + 1.72                                      # 두 함수 이름을 적는 줄 (아래 이름표와 겹치지 않게 위로 올렸다)
            note(2.4, yh, "prepare_for_classification")
            chip(2.4, y, 4.3, h, "out_head", "emb_dim → vocab_size", "plain")
            conn(6.9, y + h / 2, 8.75, y + h / 2, "교체", at=0.47)
            chip(8.85, y, 4.5, h, "새 out_head", "emb_dim → num_classes", "on")
            note(2.4, fy0 + 0.6, "새 out_head, 마지막 블록, final_norm만 학습한다")
            xr, ch = 14.1, 0.9
            yr = YC - 0.525 - ch / 2
            note(xr, yh, "last_token_logits")
            for j, v in enumerate(["5", "6", "7", "pad", "pad"]):
                last = j == 2
                cell(xr + j * 1.33, yr, 1.25, ch, T["s1"] if last else T["surface"], v,
                     T["on_s1"] if last else (T["ink2"] if v == "pad" else T["ink"]), bold=last)
            xc = xr + 2 * 1.33 + 0.625
            pill(xc, yr + ch + 0.72, "마지막 non-pad", T["s1"], T["on_s1"])
            arrow(xc, yr + ch + 0.41, xc, yr + ch + 0.05, col=T["s1"], lw=1.6)
            note(xr, fy0 + 0.6, "문장마다 이 위치의 logits만 쓴다")

        # 범례
        lx, ly = 0.5, 0.5
        for fc, lab in [(T["s1"], "이번 Day에 구현한 부분"), (T["tint"], "관련된 부분")]:
            rbox(lx, ly - 0.2, 0.55, 0.4, fc, r=0.1)
            ax.text(lx + 0.75, ly, lab, color=T["ink2"], fontsize=9.5, va="center", zorder=3)
            lx += 5.2
        save(fig, T, path)

    return fig_where


FIGS = {"bpe-merge": fig_bpe, "hangul-bytes": fig_hangul, "next-token-window": fig_window,
        "sqrt-d-scaling": fig_scaling, "mask-fill": fig_maskfill, "causal-mask-weights": fig_causal,
        "attention-arcs": fig_arcs, "head-split": fig_headsplit, "shortcut-gradient": fig_shortcut,
        "gelu-relu": fig_gelu, "last-position": fig_lastpos, "tiny-batch-overfit": fig_overfit,
        "smoke-loss": fig_smoke, "last-nonpad": fig_lastnonpad, "freeze-params": fig_freeze,
        "nomask-loss": fig_nomask, "clf-light-loss": fig_clf_light, "scale-loss": fig_scale_loss,
        "head-weights": fig_headweights, "head-concat": fig_headconcat,
        "qkv-roles": fig_qkv, "qk-score": fig_qkscore, "weighted-sum": fig_weightedsum, "clf-predictions": fig_clf_pred,
        "generation-samples": fig_gen}
FIGS.update({f"where-day{d}": make_where(d) for d in WHERE})


# ---------- 18. Day 제목 앞에 붙이는 색 막대 ----------
# 수치 없음. GitHub은 제목 글자에 색을 줄 수 없어서, 계열 색(s1) 막대를 제목 앞에 둔다. 20 × 72 px.
# <img height="24" align="absmiddle">로 넣는다. 가운데 맞춤은 소문자 높이의 중심에 맞춰져서 대문자·한글보다
# 조금 낮다. 그래서 아래 1/6(표시 4px)을 비워 막대를 2px 올렸다.
# 글자 옆에 붙는 그림이라 배경을 투명으로 저장한다(다른 그림과 다름). 배경색이 다른 화면에서도 테두리가 안 보인다.
def fig_daybar(T, path):
    fig, ax = canvas(T, 0.1, 0.36, (0, 1), (0, 3.6))
    ax.add_patch(FancyBboxPatch((0, 0.6), 1, 3, boxstyle="round,pad=0,rounding_size=0.3", fc=T["s1"], ec="none"))
    fig.savefig(path, transparent=True); plt.close(fig)


FIGS["day-bar"] = fig_daybar


# ---------- 19. Day별 테스트 케이스 ----------
# tests/의 테스트 하나를 골라 입력 → 계산 → 결과를 그린다. 수치는 images/experiments.py(E11~)가
# 테스트와 같은 입력을 src/ 코드에 넣어 찍은 값이다.
def check_line(ax, T, x, y, w, cond, result):
    """그림 맨 아래의 '통과 조건 / 결과' 줄."""
    box(ax, x, y, w, 0.95, T["box"], T["box"])
    ax.text(x + 0.35, y + 0.475, "통과 조건", color=T["ink2"], fontsize=10, va="center")
    ax.text(x + 2.0, y + 0.475, cond, color=T["ink"], fontsize=10.5, va="center")
    ax.text(x + w * 0.56, y + 0.475, "결과", color=T["ink2"], fontsize=10, va="center")
    ax.text(x + w * 0.56 + 1.0, y + 0.475, result, color=T["ink"], fontsize=10.5, va="center", fontweight="bold")


def ramp(T, t, red=False):
    """크기가 있는 값(weight)의 색. t = 0이면 옅은 파랑(tint 쪽), t = 1이면 계열 색 s1.
    red=True면 같은 방식으로 tint2 → s2(빨강). 문제가 되는 값을 같은 농도 기준으로 칠할 때 쓴다.
    색상은 그대로 두고 농도만 바꾼다. 값은 항상 숫자로도 적는다(색만으로 구분하지 않는다)."""
    a, b = (matplotlib.colors.to_rgb(T[k]) for k in (("tint2", "s2") if red else ("tint", "s1")))
    t = 0.2 + 0.8 * max(0.0, min(1.0, t))
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def ramp_bar(ax, T, x, y, w, lo, hi):
    """ramp 색의 범례. 왼쪽 끝이 lo, 오른쪽 끝이 hi."""
    n = 40
    for k in range(n):
        ax.add_patch(Rectangle((x + w * k / n, y), w / n * 1.05, 0.24, fc=ramp(T, k / (n - 1)), ec="none"))
    ax.text(x - 0.15, y + 0.12, lo, color=T["ink2"], fontsize=9.5, ha="right", va="center")
    ax.text(x + w + 0.15, y + 0.12, hi, color=T["ink2"], fontsize=9.5, ha="left", va="center")


def fig_test4(T, path):
    X = [[1, 0], [0, 1], [1, 1]]
    SCORE = [[1, 0, 1], [0, 1, 1], [1, 1, 2]]
    WEIGHT = [[0.401, 0.198, 0.401], [0.198, 0.401, 0.401], [0.248, 0.248, 0.503]]     # E11, 내 코드 = 기대값
    fig, ax = canvas(T, 9, 4.3, (0, 18), (0.6, 9.2))
    title(ax, T, 0.5, 8.8, "손으로 계산한 weight와 내 코드의 {weight가 같다}",
          "test_matches_hand_calculation.  T = 3, D = 2, query = key = value = x")
    cw, ch, sx, sy = 1.3, 0.95, 1.42, 1.15
    ytop = 5.6
    cy = lambda r: ytop - r * sy

    def head(x, cols, main, sub):
        ax.text(x, 7.4, main, color=T["ink"], fontsize=11.5, va="center", fontweight="bold")
        ax.text(x, 6.92, sub, color=T["ink2"], fontsize=9.5, va="center")

    def arrow(x1, x2, lab):
        y = cy(1) + ch / 2
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="-|>", color=T["ink2"], lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=10))
        ax.text((x1 + x2) / 2, y + 0.3, lab, color=T["ink2"], fontsize=9.5, ha="center", va="bottom", linespacing=1.4)

    # 입력 x
    x1 = 2.2
    head(x1, 2, "입력 x", "token 3개, 차원 2")
    for r in range(3):
        ax.text(0.5, cy(r) + ch / 2, f"token {r}", color=T["ink2"], fontsize=10, va="center")
        for c in range(2):
            box(ax, x1 + c * sx, cy(r), cw, ch, T["box"], T["axis"], str(X[r][c]), T["ink"], 12.5)
    # score
    x2 = 6.7
    head(x2, 3, "score", "행 = query, 열 = key")
    for r in range(3):
        for c in range(3):
            box(ax, x2 + c * sx, cy(r), cw, ch, T["box"], T["axis"], str(SCORE[r][c]), T["ink"], 12.5)
    # weight
    x3, wx, ww = 12.75, 1.55, 1.43            # weight 칸은 숫자 자리가 필요해 조금 넓다
    head(x3, 3, "attention weight", "원의 넓이와 색 = weight")
    lo, hi = min(min(row) for row in WEIGHT), max(max(row) for row in WEIGHT)
    for r in range(3):
        for c in range(3):
            w = WEIGHT[r][c]
            box(ax, x3 + c * wx, cy(r), ww, ch, T["surface"], T["axis"])
            ax.add_patch(Circle((x3 + c * wx + 0.36, cy(r) + ch / 2), 0.32 * math.sqrt(w),
                                fc=ramp(T, (w - lo) / (hi - lo)), ec="none"))
            ax.text(x3 + c * wx + 1.0, cy(r) + ch / 2, f"{w:.3f}", color=T["ink"], fontsize=9.5, ha="center", va="center")
    ramp_bar(ax, T, x3 + 2 * wx + ww - 2.9, cy(2) - 0.62, 2.0, f"{lo:.3f}", f"{hi:.3f}")
    arrow(x1 + sx + cw + 0.2, x2 - 0.2, "점곱\nx @ x.T")
    arrow(x2 + 2 * sx + cw + 0.2, x3 - 0.2, "÷ sqrt(D)\nsoftmax")
    check_line(ax, T, 0.5, 1.25, 17.0, "기대값과의 차이 ≤ 1e-5", "최대 차이 0,  각 행의 합 1  →  통과")
    save(fig, T, path)


def fig_test3(T, path):
    fig, ax = canvas(T, 9, 4.8, (0, 18), (0.4, 10.0))
    title(ax, T, 0.5, 9.6, "token 33개에서 샘플은 {정확히 4개}가 나온다",
          "test_number_of_samples.  token ID 0~32, max_length = 8, stride = 8")
    x0, st = 0.75, 0.5
    ax.text(x0, 8.05, "token ID", color=T["ink2"], fontsize=9.5, va="center")
    for i in range(33):
        last = i == 32
        box(ax, x0 + i * st, 7.1, st - 0.06, 0.6, T["s2"] if last else T["box"], T["s2"] if last else T["axis"],
            str(i), T["on_s1"] if last else T["ink"], 7.5, lw=1, bold=last)     # 32는 target 블록과 같은 배경색
    for k in range(4):                                   # E12: input 8k ~ 8k+7, target 8k+1 ~ 8k+8
        yi = 6.05 - k * 1.12
        box(ax, x0 + 8 * k * st, yi, 8 * st - 0.06, 0.44, T["s1"], T["s1"],
            f"샘플 {k}  input {8 * k}~{8 * k + 7}", T["on_s1"], 9.5, bold=True)
        box(ax, x0 + (8 * k + 1) * st, yi - 0.52, 8 * st - 0.06, 0.44, T["s2"], T["s2"],     # input 블록처럼 배경을 칠한다
            f"target {8 * k + 1}~{8 * k + 8}", T["on_s1"], 9.5, bold=True)
    ax.text(x0, 2.95, "다음 시작 위치 32에는 input 8개를 채울 token이 없다.", color=T["ink2"], fontsize=10, va="center")
    ax.text(x0, 2.45, "token 32는 마지막 target으로만 쓰인다.", color=T["ink2"], fontsize=10, va="center")
    check_line(ax, T, 0.5, 0.85, 17.0, "샘플 수 = 4,  마지막 target의 끝 = 32", "4개,  32  →  통과")
    save(fig, T, path)


def fig_test5(T, path):
    ON = [0, 0, 0, 0, 0, 0.208, 0.224, 0.293]                                  # E13, causal mask 켬
    OFF = [0.236, 0.245, 0.256, 0.268, 0.305, 0.348, 0.225, 0.293]             # E13, causal mask 끔
    fig, ax = canvas(T, 9, 4.6, (0, 18), (0.4, 9.6))
    title(ax, T, 0.5, 9.2, "미래 token을 바꿔도 {과거 위치의 출력은 그대로다}",
          "test_changing_future_does_not_change_past.  T = 8, 위치 5~7의 입력만 다른 값으로 바꿈")
    x0, st, w, h = 4.7, 1.62, 1.46, 0.9
    for c in range(8):
        ax.text(x0 + c * st + w / 2, 7.55, f"위치 {c}", color=T["ink2"], fontsize=10, ha="center", va="center")

    def row(y, main, sub, dim=False):
        ax.text(0.5, y + h / 2 + (0.2 if sub else 0), main, color=T["ink2"] if dim else T["ink"], fontsize=11, va="center",
                fontweight="normal" if dim else "bold")
        if sub:
            ax.text(0.5, y + h / 2 - 0.26, sub, color=T["ink2"], fontsize=9.5, va="center")

    y = 6.2
    row(y, "입력", None)
    for c in range(8):
        if c < 5:
            box(ax, x0 + c * st, y, w, h, T["box"], T["axis"], "그대로", T["ink2"], 10)
        else:
            box(ax, x0 + c * st, y, w, h, T["surface"], T["s2"], "바꿈", T["ink"], 10.5, lw=2, bold=True)
    y = 4.75
    row(y, "출력 차이", "causal mask 켬")
    for c, v in enumerate(ON):
        if v == 0:
            box(ax, x0 + c * st, y, w, h, T["s1"], T["s1"], "0", T["on_s1"], 12.5, bold=True)
        else:
            box(ax, x0 + c * st, y, w, h, T["box"], T["axis"], f"{v:.3f}", T["ink"], 11)
    y = 3.3
    row(y, "출력 차이", "참고: mask 끔", dim=True)
    for c, v in enumerate(OFF):
        box(ax, x0 + c * st, y, w, h, T["box"], T["axis"], f"{v:.3f}", T["ink"], 11)
    ax.text(0.5, 2.5, "출력 차이 = 바꾸기 전과 후의 출력에서, 위치마다 가장 크게 달라진 값", color=T["ink2"], fontsize=9.5, va="center")
    check_line(ax, T, 0.5, 0.85, 17.0, "위치 0~4의 출력 차이 ≤ 1e-5", "최대 차이 0  →  통과")
    save(fig, T, path)


def fig_test6(T, path):
    XIN = [-0.712, 0.977, -0.771, 1.351]                                       # E14, x[0, 0, :4] = 블록 출력[0, 0, :4]
    fig, ax = canvas(T, 9, 4.7, (0, 18), (0.4, 9.8))
    title(ax, T, 0.5, 9.4, "sublayer 출력이 0이면 {블록 출력은 입력과 같다}",
          "test_shortcut_keeps_input_when_sublayers_output_zero.  att.out_proj와 ff의 마지막 Linear를 0으로 만듦")
    ym, h = 6.1, 1.15
    # 노드 부분은 where-day6의 블록 그림과 같은 양식이다: 테두리 없는 옅은 상자, 회색 화살표, 파란 숏컷 선과 갈라지는 점,
    # 선 위의 "숏컷" 이름표. 이 그림은 where 그림보다 1 inch당 단위가 작아서 점·이름표 크기에 K를 곱한다.
    S = SOFT["dark" if T is THEMES["dark"] else "light"]
    K = 18 / 23

    def rbox(x, y, w, hh, fc, r=0.12, z=1.0):
        ax.add_patch(FancyBboxPatch((x, y), w, hh, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc,
                                    ec=S["edge"] or "none", lw=1 if S["edge"] and fc == T["panel"] else 0, zorder=z))

    def arrow(x1, y1, x2, y2, col=None, lw=1.2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, color=col or S["line"], lw=lw,
                                     shrinkA=0, shrinkB=0, zorder=2.5))

    def node(x, w, name, code=None, on=False):
        rbox(x, ym - h / 2, w, h, T["s1"] if on else T["panel"])
        tc, cc = (T["on_s1"], T["on_s1"]) if on else (T["ink"], T["ink2"])
        if code:
            ax.text(x + w / 2, ym + 0.2, name, color=tc, fontsize=10.5, ha="center", va="center", fontweight="bold", zorder=3)
            ax.text(x + w / 2, ym - 0.26, code, color=cc, fontsize=9.5, ha="center", va="center", zorder=3)
        else:
            ax.text(x + w / 2, ym, name, color=tc, fontsize=11, ha="center", va="center", fontweight="bold", zorder=3)

    def pill(xc, yc, text):
        w = (0.46 + 0.21 * len(text) + 0.13 * sum(1 for c in text if "가" <= c <= "힣")) * K
        rbox(xc - w / 2, yc - 0.3 * K, w, 0.6 * K, T["s1"], r=0.3 * K, z=4)
        ax.text(xc, yc, text, color=T["on_s1"], fontsize=9.5, ha="center", va="center", fontweight="bold", zorder=5)

    node(0.5, 1.8, "입력 x")
    node(3.5, 4.0, "어텐션 sublayer", "norm1 → att")
    node(9.6, 4.0, "피드 포워드 sublayer", "norm2 → ff")
    node(15.6, 1.9, "출력 = x", on=True)
    for cx in (8.55, 14.65):
        ax.add_patch(Circle((cx, ym), 0.36, fc=T["s1"], ec="none", zorder=3))
        ax.text(cx, ym, "+", color=T["on_s1"], fontsize=11, ha="center", va="center", fontweight="bold", zorder=4)
    arrow(2.3, ym, 3.47, ym); arrow(7.5, ym, 8.16, ym); arrow(8.91, ym, 9.57, ym)
    arrow(13.6, ym, 14.26, ym); arrow(15.01, ym, 15.57, ym)
    for xm in (7.83, 13.93):
        ax.text(xm, ym + 0.32, "0", color=T["ink"], fontsize=11, ha="center", va="center", fontweight="bold")
    ys = ym + 1.6                                                              # 숏컷 선의 높이
    for xb, xa in ((2.9, 8.55), (9.24, 14.65)):
        ax.add_patch(Circle((xb, ym), 0.11 * K, fc=T["s1"], ec="none", zorder=5))   # 숏컷이 갈라지는 곳
        ax.plot([xb, xb, xa], [ym, ys, ys], color=T["s1"], lw=1.6, solid_capstyle="round", solid_joinstyle="round", zorder=2.5)
        arrow(xa, ys, xa, ym + 0.38, col=T["s1"], lw=1.6)
        pill((xb + xa) / 2, ys, "숏컷")
    # 값 비교
    x0, st, w, hh = 4.7, 1.75, 1.6, 0.78
    for r, (lab, fc, ec, tc) in enumerate([("입력 x[0, 0, :4]", T["box"], T["axis"], T["ink"]),
                                            ("블록 출력[0, 0, :4]", T["tint"], T["tint"], T["ink"])]):
        y = 3.75 - r * 0.98
        ax.text(0.5, y + hh / 2, lab, color=T["ink"], fontsize=10.5, va="center")
        for c, v in enumerate(XIN):
            box(ax, x0 + c * st, y, w, hh, fc, ec, f"{v:.3f}", tc, 11)
    ax.text(12.1, 3.75 + hh / 2, "참고: 0으로 만들기 전에는", color=T["ink2"], fontsize=9.5, va="center")
    ax.text(12.1, 3.75 - 0.98 + hh / 2 + 0.42, "블록 출력과 입력의 차이가 최대 0.9", color=T["ink2"], fontsize=9.5, va="center")
    check_line(ax, T, 0.5, 0.85, 17.0, "블록 출력과 입력의 차이 ≤ 1e-6", "최대 차이 0  →  통과")
    save(fig, T, path)


def fig_test7(T, path):
    ALIGNED, SHUFFLED, LNV = 3.947, 5.317, 5.298                               # E15
    fig, ax = canvas(T, 9, 4.1, (0, 18), (0.4, 8.6))
    title(ax, T, 0.5, 8.2, "정답의 위치를 맞추면 {loss가 더 작다}",
          "test_target_position_alignment.  logits (3, 8, 200),  정답 = 각 위치 logits의 argmax")
    bx, sc, h = 6.3, 1.85, 0.95
    rows = [(5.0, "위치를 맞춘 정답", "logits[b, t]와 정답[b, t]를 짝지음", ALIGNED, T["s1"]),
            (3.45, "위치를 섞은 정답", "24칸 중 3칸만 원래 정답과 같음", SHUFFLED, T["tint"])]
    ax.plot([bx + LNV * sc] * 2, [3.2, 6.35], color=T["axis"], lw=1.2)
    ax.text(bx + LNV * sc, 6.6, "무작위 추측의 loss  ln(200) = 5.298", color=T["ink2"], fontsize=9.5, ha="right", va="center")
    for y, main, sub, v, col in rows:
        ax.text(0.5, y + h / 2 + 0.2, main, color=T["ink"], fontsize=11, va="center", fontweight="bold")
        ax.text(0.5, y + h / 2 - 0.27, sub, color=T["ink2"], fontsize=9.5, va="center")
        ax.add_patch(FancyBboxPatch((bx, y), v * sc, h, boxstyle="round,pad=0,rounding_size=0.1", fc=col, ec="none"))
        ax.add_patch(Rectangle((bx, y), 0.2, h, fc=col, ec="none"))
        ax.text(bx + v * sc + 0.2, y + h / 2, f"{v:.3f}", color=T["ink"], fontsize=11.5, va="center", fontweight="bold")
    ax.plot([bx, bx], [3.2, 6.2], color=T["axis"], lw=1.2)
    ax.text(bx, 2.75, "loss 0", color=T["ink2"], fontsize=9.5, ha="center", va="center")
    check_line(ax, T, 0.5, 0.85, 17.0, "맞춘 정답의 loss < 섞은 정답의 loss", "3.947 < 5.317  →  통과")
    save(fig, T, path)


def fig_test8(T, path):
    rows = [("pad 3개", [5, 6, 7, 0, 0, 0], "[-0.0482, -0.0922]", "[-0.2593, 0.5525]"),         # E16
            ("pad 5개", [5, 6, 7, 0, 0, 0, 0, 0], "[-0.0482, -0.0922]", "[0.0177, 0.1752]")]
    fig, ax = canvas(T, 9, 4.7, (0, 18), (0.4, 9.8))
    title(ax, T, 0.5, 9.4, "pad 개수가 달라도 같은 문장은 {같은 logits}를 낸다",
          "test_uses_last_non_pad_position.  token 5, 6, 7 뒤에 pad(0)를 3개, 5개 붙인 두 입력")
    x0, st, w, h = 2.5, 1.04, 0.92, 0.9
    c1, c2 = 11.35, 14.6
    ax.text(0.5, 7.75, "위치", color=T["ink2"], fontsize=10, va="center")
    for c in range(8):
        ax.text(x0 + c * st + w / 2, 7.75, str(c), color=T["ink2"], fontsize=10, ha="center", va="center")
    ax.text(c1, 7.75, "last_token_logits", color=T["ink"], fontsize=10.5, va="center", fontweight="bold")
    ax.text(c2, 7.75, "교재 [:, -1, :]", color=T["ink2"], fontsize=10.5, va="center")
    for r, (lab, ids, mine, naive) in enumerate(rows):
        y = 6.3 - r * 1.35
        ax.text(0.5, y + h / 2, lab, color=T["ink"], fontsize=11, va="center", fontweight="bold")
        for c, v in enumerate(ids):
            x = x0 + c * st
            if c == 2:
                box(ax, x, y, w, h, T["s1"], T["s1"], str(v), T["on_s1"], 12.5, bold=True)
            elif c == len(ids) - 1:
                box(ax, x, y, w, h, T["surface"], T["s2"], str(v), T["ink2"], 12, lw=2)
            elif v != 0:
                box(ax, x, y, w, h, T["box"], T["axis"], str(v), T["ink"], 12)
            else:
                box(ax, x, y, w, h, T["surface"], T["grid"], str(v), T["ink2"], 12)
        ax.text(c1, y + h / 2, mine, color=T["ink"], fontsize=10, va="center", fontweight="bold")
        ax.text(c2, y + h / 2, naive, color=T["ink2"], fontsize=10, va="center")
    ax.text(c1, 4.3, "두 입력이 같다", color=T["ink"], fontsize=10, va="center")
    ax.text(c2, 4.3, "다르다 (차이 0.377)", color=T["ink2"], fontsize=10, va="center")
    lx, ly = 0.5, 2.75
    for fc, ec, lw_, lab, dx in [(T["s1"], T["s1"], 1.2, "last_token_logits가 읽는 위치 (마지막 non-pad)", 8.6),
                                 (T["surface"], T["s2"], 2, "[:, -1, :]가 읽는 위치 (pad)", 0)]:
        box(ax, lx, ly, 0.5, 0.42, fc, ec, lw=lw_)
        ax.text(lx + 0.68, ly + 0.21, lab, color=T["ink2"], fontsize=10, va="center")
        lx += dx
    check_line(ax, T, 0.5, 0.85, 17.0, "두 입력의 logits 차이 ≤ 1e-5", "최대 차이 0  →  통과")
    save(fig, T, path)


FIGS.update({"test-day3": fig_test3, "test-day4": fig_test4, "test-day5": fig_test5,
             "test-day6": fig_test6, "test-day7": fig_test7, "test-day8": fig_test8})


# ---------- 20. Day 7: 학습 한 step (zero_grad → loss → backward → clip → step) ----------
# 값은 images/experiments.py의 E22. "이 영화는" 한 문장, E9와 같은 시작 모델(seed 0), AdamW lr 3e-3, clip 1.0.
STEP_CARDS = [("①", "zero_grad()", "gradient 0개", "이전 step의\ngradient를 비운다"),
              ("②", "loss", "6.349", "forward로 logits를 얻고\ncross entropy를 잰다"),
              ("③", "backward()", "정답 칸 -0.33", "140,160개 parameter\n모두 gradient를 받는다"),
              ("④", "clip", "5.30 → 1.0", "clip_grad_norm_으로\n전체 크기를 1.0에 맞춘다"),
              ("⑤", "step()", "loss 4.743", "gradient 반대 방향으로\n0.003씩 고친다")]
STEP_PROBS = [("위치 0", "정답 260", 0.0038, 0.0226), ("위치 1", "정답 295", 0.0009, 0.0034), ("위치 2", "정답 272", 0.0016, 0.0087)]


def rbar(ax, x, y, w, h, col):
    """test-day7 막대와 같은 방식: 모서리를 둥글린 상자 위에 왼쪽 끝만 직사각형을 덮어, 끝(오른쪽)만 둥글게 보이게 한다."""
    r = min(0.1, w / 2)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=col, ec="none"))
    ax.add_patch(Rectangle((x, y), min(0.2, w / 2), h, fc=col, ec="none"))


def fig_trainstep(T, path):
    fig, ax = canvas(T, 9, 5.9, (0, 18), (0, 11.8))
    title(ax, T, 0.5, 11.4, "학습 한 step이 {정답 칸의 확률}을 끌어올린다",
          '"이 영화는" 한 문장, 학습 전 Smoke 모델(seed 0), AdamW lr 3e-3으로 한 step만 밟은 값 (보조 실험 E22)')
    # 위: 다섯 단계 카드 (회색 바탕, 테두리 없음)
    y, h, w, gap, x = 6.75, 2.9, 3.12, 0.38, 0.5
    for i, (n, name, val, desc) in enumerate(STEP_CARDS):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18", fc=T["panel"], ec="none"))
        ax.text(x + 0.25, y + h - 0.38, f"{n} {name}", color=T["ink"], fontsize=10.5, fontweight="bold", va="center")
        ax.text(x + 0.25, y + h - 1.05, val, color=T["s1"], fontsize=12.5, fontweight="bold", va="center")
        ax.text(x + 0.25, y + 0.62, desc, color=T["ink2"], fontsize=9, va="center", linespacing=1.4)
        if i < 4:
            ax.add_patch(FancyArrowPatch((x + w + 0.05, y + h / 2), (x + w + gap - 0.05, y + h / 2),
                                         arrowstyle="-|>", mutation_scale=13, lw=1.6, color=T["ink2"]))
        x += w + gap
    # 아래: 위치별 정답 칸 확률, step 전(회색) → 후(파랑)
    ax.text(0.5, 5.35, "정답 칸의 확률: step 전 → 후", color=T["ink"], fontsize=11, fontweight="bold", va="center")
    x0, xs = 3.6, 13.6 / 0.025
    for i, (p, ans, a, b) in enumerate(STEP_PROBS):
        yc = 4.2 - i * 1.35
        ax.text(0.5, yc, p, color=T["ink"], fontsize=10.5, va="center")
        ax.text(1.75, yc, ans, color=T["ink2"], fontsize=9.5, va="center")
        rbar(ax, x0, yc + 0.06, a * xs, 0.34, T["axis"])
        ax.text(x0 + a * xs + 0.12, yc + 0.23, f"{a:.4f}", color=T["ink2"], fontsize=9, va="center")
        rbar(ax, x0, yc - 0.4, b * xs, 0.34, T["s1"])
        ax.text(x0 + b * xs + 0.12, yc - 0.23, f"{b:.4f}", color=T["ink"], fontsize=9, va="center", fontweight="bold")
    ax.plot([x0, x0], [0.95, 4.75], color=T["axis"], lw=1)
    lx, ly = 0.5, 0.35
    for fc, lab in [(T["axis"], "step 전"), (T["s1"], "step 후")]:
        ax.add_patch(Rectangle((lx, ly), 0.5, 0.3, fc=fc, ec="none"))
        ax.text(lx + 0.68, ly + 0.15, lab, color=T["ink2"], fontsize=10, va="center")
        lx += 2.6
    ax.text(17.5, 0.5, "세 위치 모두 3.8~5.9배, loss 6.349 → 4.743", color=T["ink2"], fontsize=10, va="center", ha="right")
    save(fig, T, path)


FIGS["train-step"] = fig_trainstep


# ---------- 21. 실행 환경 비교 (CPU vs MPS) ----------
# 내 값은 gpt-lab.ipynb(커밋 fdde738) 셀 40(Smoke), 47(Smoke 분류), 50(Light 분류)의 출력이다.
# MPS 값은 팀원 REPORT 4.1절(sylee 브랜치, 커밋 221372a), CUDA 값은 팀원 REPORT 4절(Jun 브랜치, 커밋 92ad2c2)이다. 노드 양식은 where-day6과 같다.
def fig_envdiff(T, path):
    fig, ax = canvas(T, 9, 5.0, (0, 18), (0.2, 10.2))
    title(ax, T, 0.5, 9.8, "seed가 같아도 {dropout이 장치 난수를 쓰면} 결과가 갈린다",
          "같은 seed 42 · 같은 config.  나: Windows CPU,  팀원: macOS MPS · Windows CUDA")
    S = SOFT["dark" if T is THEMES["dark"] else "light"]
    K = 18 / 23

    def rbox(x, y, w, hh, fc, r=0.12, z=1.0):
        ax.add_patch(FancyBboxPatch((x, y), w, hh, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc,
                                    ec=S["edge"] or "none", lw=1 if S["edge"] and fc == T["panel"] else 0, zorder=z))

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, color=S["line"], lw=1.2,
                                     shrinkA=0, shrinkB=0, zorder=2.5))

    def pill(xc, yc, text):
        w = (0.46 + 0.21 * len(text) + 0.13 * sum(1 for c in text if "가" <= c <= "힣")) * K
        rbox(xc - w / 2, yc - 0.3 * K, w, 0.6 * K, T["s1"], r=0.3 * K, z=4)
        ax.text(xc, yc, text, color=T["on_s1"], fontsize=9.5, ha="center", va="center", fontweight="bold", zorder=5)

    def node(x, yc, w, name, sub, fc=None):
        h = 1.15
        rbox(x, yc - h / 2, w, h, fc or T["panel"])
        tc, sc = (T["on_s1"], T["on_s1"]) if fc else (T["ink"], T["ink2"])
        ax.text(x + w / 2, yc + 0.22, name, color=tc, fontsize=10.5, ha="center", va="center", fontweight="bold", zorder=3)
        ax.text(x + w / 2, yc - 0.25, sub, color=sc, fontsize=9.5, ha="center", va="center", zorder=3)

    def branch(x, y):                                                          # 갈라지는 곳의 파란 점
        ax.add_patch(Circle((x, y), 0.11 * K, fc=T["s1"], ec="none", zorder=5))

    ym, ya, yb = 5.2, 7.2, 3.2
    rbox(0.5, ym - 0.575, 2.4, 1.15, T["panel"])
    ax.text(1.7, ym, "set_seed(42)", color=T["ink"], fontsize=10.5, ha="center", va="center", fontweight="bold", zorder=3)
    xb = 3.25
    branch(xb, ym)
    for y in (ya, yb):
        ax.plot([2.9, xb, xb, 4.2], [ym, ym, y, y], color=S["line"], lw=1.2, solid_joinstyle="round", zorder=2)
    # 위 갈래: Smoke (세 장치가 같다)
    pill(4.95, ya, "drop_rate 0.0"); arrow(5.75, ya, 6.4, ya)
    node(6.4, ya, 4.2, "장치 난수를 안 쓴다", "초기화·shuffle은 둘 다 CPU 난수")
    arrow(10.6, ya, 11.3, ya)
    node(11.3, ya, 6.2, "Smoke: 소수점까지 같다", "세 장치 모두 val loss 4.434 · 정확도 49.69%", fc=T["s1"])
    # 아래 갈래: Light·Basic (장치마다 갈라진다)
    pill(4.95, yb, "drop_rate 0.1"); arrow(5.75, yb, 6.4, yb)
    node(6.4, yb, 4.2, "dropout mask가 다르다", "장치마다 난수열이 다름")
    xs = 10.95
    branch(xs, yb)
    ax.plot([10.6, xs], [yb, yb], color=S["line"], lw=1.2, zorder=2)
    for (dev, acc), y in zip([("CPU (나)", "56.25%"), ("MPS", "59.69%"), ("CUDA", "59.38%")], (yb + 1.3, yb, yb - 1.3)):
        ax.plot([xs, xs, 11.3], [yb, y, y], color=S["line"], lw=1.2, solid_joinstyle="round", zorder=2)
        arrow(11.3, y, 11.6, y)
        rbox(11.6, y - 0.45, 5.9, 0.9, T["s2"])
        ax.text(11.9, y, dev, color=T["on_s1"], fontsize=10.5, va="center", fontweight="bold", zorder=3)
        ax.text(17.2, y, f"Light 정확도 {acc}", color=T["on_s1"], fontsize=10, ha="right", va="center", zorder=3)
    ax.text(0.5, 0.75, "학습 전 loss와 tiny-batch도 다르다: 노트북 셀 38, 39가 입력을 torch.randint(..., device=DEVICE)로 장치에서 뽑기 때문",
            color=T["ink2"], fontsize=10, va="center")
    save(fig, T, path)

FIGS["env-diff"] = fig_envdiff


# ---------- 22. Basic을 GPU로 10 epoch (loss + 생성 문장) ----------
# 값은 images/basic_gpu_run_output.txt. 200 step마다 평가했고 1 epoch = 392 step이다.
BG_TR = [8.161, 7.282, 7.194, 6.739, 6.236, 5.972, 5.763, 5.614, 5.525, 5.468,
         5.372, 5.318, 5.257, 5.245, 5.170, 5.144, 5.112, 5.050, 5.069, 5.015]
BG_VA = [8.162, 7.303, 7.229, 6.804, 6.363, 6.101, 5.935, 5.824, 5.737, 5.686,
         5.640, 5.607, 5.575, 5.559, 5.539, 5.520, 5.515, 5.500, 5.502, 5.491]
BG_GEN = [("1", "이 영화는가고가 이해이나이나이…"), ("2", "이 영화는 잘의 미화가 다가가 나서가…"),
          ("4", "…정말 재밌다~ 이 영화가 왜 이렇게…"), ("6", "…처음부터 끝까지 봤다. …그리고, 그리고, 그리고"),
          ("10", "…그때는 드라마. 정말 재미있는 드라마.")]


def fig_basic10(T, path):
    steps = list(range(0, 3801, 200)); E = 392; base = math.log(3000)
    line = dict(lw=2, marker="o", ms=5.5, mec=T["surface"], mew=1.5, solid_capstyle="round", solid_joinstyle="round",
                clip_on=False, zorder=5)
    fig = plt.figure(figsize=(9, 6.2), dpi=200, facecolor=T["surface"])
    fig_title(fig, T, 0.04, 0.965, "epoch가 늘수록 loss가 내려가고 {생성 문장이 리뷰다워진다}")
    fig.text(0.04, 0.9, "Basic (vocab 3000) · 노트북 셀 52에서 epoch만 10으로 늘려 GPU로 학습 · 200 step마다 평가",
             color=T["ink2"], fontsize=10.5, va="top")
    ax = fig.add_axes([0.07, 0.46, 0.84, 0.38]); style_axes(ax, T)
    ax.axvspan(-60, 2 * E, color=T["panel"], zorder=0)
    ax.text(E, 4.95, "과제 설정\n(2 epoch)", color=T["ink2"], fontsize=9.5, ha="center", va="bottom", linespacing=1.2)
    ax.axhline(base, color=T["axis"], lw=1)
    ax.text(3950, base + 0.06, f"ln 3000 = {base:.3f}", color=T["ink2"], fontsize=10, ha="right", va="bottom")
    ax.plot(steps, BG_TR, color=T["s1"], label="train", **line)
    ax.plot(steps, BG_VA, color=T["s2"], label="validation", **line)
    ax.text(4000, 5.491, "5.491", color=T["ink"], fontsize=10.5, va="center", fontweight="bold")
    ax.text(4000, 5.015, "5.015", color=T["ink"], fontsize=10.5, va="center", fontweight="bold")
    ax.set_xlim(-60, 3960); ax.set_ylim(4.9, 8.4)
    ax.set_xticks([k * E for k in (0, 2, 4, 6, 8, 10)]); ax.set_xticklabels(["0", "2", "4", "6", "8", "10"])
    ax.set_xlabel("epoch", color=T["ink2"], fontsize=10.5, labelpad=2)
    ax.set_yticks([5, 6, 7, 8])
    leg = ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.92), frameon=False, fontsize=10.5)
    for tx in leg.get_texts():
        tx.set_color(T["ink2"])
    # 아래: epoch가 끝날 때마다 "이 영화는" 뒤에 greedy로 만든 문장
    bx = fig.add_axes([0, 0, 1, 0.38]); bx.set_xlim(0, 18); bx.set_ylim(0, 4.56); bx.axis("off")
    bx.text(0.5, 4.2, '생성: "이 영화는" 뒤에 greedy (epoch가 끝날 때마다)', color=T["ink"], fontsize=11, fontweight="bold", va="center")
    for i, (ep, s) in enumerate(BG_GEN):
        y = 3.4 - i * 0.72
        on = ep in ("4", "6", "10")                                       # 리뷰다운 문장이 나오기 시작한 뒤
        bx.add_patch(FancyBboxPatch((0.5, y - 0.27), 1.6, 0.54, boxstyle="round,pad=0,rounding_size=0.27",
                                    fc=T["s1"] if on else T["panel"], ec="none"))
        bx.text(1.3, y, f"{ep} epoch", color=T["on_s1"] if on else T["ink"], fontsize=9.5, ha="center", va="center", fontweight="bold")
        bx.text(2.5, y, s, color=T["ink"], fontsize=10.5, va="center")
    save(fig, T, path)


FIGS["basic-10epoch"] = fig_basic10
_unknown = [n for n in ONLY if n not in FIGS]
if _unknown:
    sys.exit(f"없는 그림 이름: {_unknown}. 가능한 이름: {list(FIGS)}")
_todo = {n: f for n, f in FIGS.items() if not ONLY or n in ONLY}
for name, fn in _todo.items():
    for mode, T in THEMES.items():
        fn(T, f"{OUT}/{name}-{mode}.png")
print("ok", len(_todo) * 2)
