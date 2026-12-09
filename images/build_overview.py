"""전체 흐름 그림(overview-flow) 생성. diagram-design 스킬의 Architecture 문법을 따르고, 색은 다른 PNG 그림과 맞췄다.

실행: python images/build_overview.py <출력 폴더>
  → overview-flow.html, overview-flow-dark.html (SVG가 들어 있는 HTML)
PNG는 이 HTML의 SVG를 브라우저(헤드리스 Chrome, 2배 해상도)로 캡처해 만든다.
가장자리 테두리와 위·아래 여백(50px)은 SVG의 viewBox에 들어 있다. 이 둘을 넣기 전에 캡처한 PNG는 다시 캡처하지 않고,
같은 값으로 위·아래를 자르고 테두리를 덧그렸다(그래서 지금 PNG는 1520 × 810이다).
"""
import sys, unicodedata, pathlib

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parent)

SKINS = {
    "light": dict(frame="#d1d9e0", paper="#ffffff", ink="#191919", muted="#666666", soft="#666666", accent="#257de0",
                  rgb_ink="25,25,25", rgb_muted="102,102,102", rgb_acc="37,125,224", step_fill="#ffffff", tint=0.10),
    "dark":  dict(frame="#3d444d", paper="#0d1117", ink="#efefef", muted="#9c9c9c", soft="#9c9c9c", accent="#338ced",
                  rgb_ink="239,239,239", rgb_muted="156,156,156", rgb_acc="51,140,237", step_fill="#1c2128", tint=0.16),
}
SANS = "'Geist', 'Noto Sans KR', 'Noto Sans CJK KR', 'Apple SD Gothic Neo', 'Malgun Gothic', system-ui, sans-serif"
MONO = "'Geist Mono', ui-monospace, 'DejaVu Sans Mono', monospace"

def width(s, size, adv=0.60, track=0.0):
    w = sum(1.0 if unicodedata.east_asian_width(c) in "WF" else adv for c in s)
    return (w + track * len(s)) * size

def up4(v):
    return int(-(-v // 4) * 4)

W, H = 760, 416
# 보이는 세로 범위. 내용(위 44, 아래 399)의 위·아래에 25단위(PNG 50px)씩만 남긴다. make_figs.py의 PAD_PX와 같은 여백이다.
VY, VH = 19, 405
NW, NH = 184, 60
COLX = [40, 288, 536]
ROWY = [64, 160, 256]

# (col, row, kind, tag, name, sublabel)
NODES = {
    "text":  (0, 0, "input",    "INPUT",   "텍스트",                "str"),
    "bpe":   (0, 1, "step",     "DAY 2",   "BPE tokenizer",         "encode → token IDs"),
    "ds":    (0, 2, "step",     "DAY 3",   "GPTDatasetV1",          "input, target (B, T)"),
    "emb":   (1, 0, "step",     "DAY 3",   "Embedding",             "tok_emb + pos_emb (B, T, C)"),
    "blk":   (1, 1, "step",     "DAY 4–6", "TransformerBlock × N",  "attention (B, H, T, T)"),
    "head":  (1, 2, "focal",    "DAY 7",   "out_head → logits",     "(B, T, V)"),
    "gen":   (2, 0, "step",     "DAY 7",   "생성 (greedy)",          "logits[:, -1, :] → argmax"),
    "cls":   (2, 1, "step",     "DAY 8",   "분류 head",              "last non-pad → (B, 2)"),
    "loss":  (2, 2, "step",     "DAY 7",   "cross entropy loss",    "scalar"),
}

def box(k):
    c, r = NODES[k][0], NODES[k][1]
    return COLX[c], ROWY[r]

def build(mode):
    S = SKINS[mode]
    a = lambda rgb, o: f"rgba({S[rgb]},{o})"
    slug = "overview-flow" if mode == "light" else "overview-flow-dark"
    o = []
    add = o.append
    add(f'<svg viewBox="0 {VY} {W} {VH}" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="{slug}-title {slug}-desc">')
    add(f'<title id="{slug}-title">mini GPT 전체 흐름</title>')
    add(f'<desc id="{slug}-desc">텍스트가 BPE token ID와 input·target 쌍이 되고, embedding과 TransformerBlock을 지나 logits가 된 뒤 loss, 생성, 분류 세 곳에 쓰이는 흐름.</desc>')
    add('<defs>')
    for mid, col in (("arrow", S["muted"]), ("arrow-accent", S["accent"]), ("arrow-link", S["accent"])):
        add(f'<marker id="{mid}" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="{col}"/></marker>')
    add('</defs>')
    add(f'<rect x="0" y="{VY}" width="{W}" height="{VH}" fill="{S["paper"]}"/>')
    # 가장자리의 회색 테두리. make_figs.py의 frame()과 같은 색·굵기·모서리다(PNG 1520px 기준 2.2px, 반지름 14px).
    add(f'<rect x="1.2" y="{VY + 1.2}" width="{W - 2.4}" height="{VH - 2.4}" rx="7" fill="none" stroke="{S["frame"]}" stroke-width="1.1"/>')

    # column eyebrows
    for x, lab in zip(COLX, ("DATA", "MODEL", "USE")):
        add(f'<text x="{x}" y="50" fill="{S["soft"]}" font-size="8" font-weight="500" font-family="{MONO}" letter-spacing="0.18em">{lab}</text>')

    st = f'fill="none" stroke="{S["muted"]}" stroke-width="1.2" marker-end="url(#arrow)"'
    # --- arrows first ---
    for cx in (COLX[0] + NW // 2, COLX[1] + NW // 2):
        add(f'<line x1="{cx}" y1="{ROWY[0]+NH}" x2="{cx}" y2="{ROWY[1]}" {st}/>')
        add(f'<line x1="{cx}" y1="{ROWY[1]+NH}" x2="{cx}" y2="{ROWY[2]}" {st}/>')
    # Dataset -> Embedding (INPUT)
    add(f'<path d="M 224,286 H 236 Q 244,286 244,278 V 102 Q 244,94 252,94 H 288" {st}/>')
    # logits -> generation / classification / loss (fanned ports 271, 286, 301)
    add(f'<path d="M 472,271 H 484 Q 492,271 492,263 V 112 Q 492,104 500,104 H 536" {st}/>')
    add(f'<path d="M 472,286 H 508 Q 516,286 516,278 V 198 Q 516,190 524,190 H 536" {st}/>')
    add(f'<line x1="472" y1="301" x2="536" y2="301" {st}/>')
    # Dataset -> loss (TARGET)
    add(f'<path d="M 132,316 V 340 Q 132,348 140,348 H 620 Q 628,348 628,340 V 316" {st}/>')
    # generation -> embedding (loop, dashed)
    add(f'<line x1="536" y1="84" x2="472" y2="84" fill="none" stroke="{S["muted"]}" stroke-width="1" stroke-dasharray="5,4" marker-end="url(#arrow)"/>')

    # --- arrow labels (opaque masks) ---
    def mono_label(cx, top, text):
        w = up4(width(text, 8, 0.62, 0.06) + 8)
        add(f'<rect x="{cx - w//2}" y="{top}" width="{w}" height="12" rx="2" fill="{S["paper"]}"/>')
        add(f'<text x="{cx}" y="{top+9}" fill="{S["soft"]}" font-size="8" font-family="{MONO}" text-anchor="middle" letter-spacing="0.06em">{text}</text>')
    mono_label(268, 136, "INPUT")     # right of vertical x=244 (gap 6), between rows
    mono_label(380, 330, "TARGET")    # above horizontal y=348 (gap 6)
    # Korean label: 12px sans 500, 16px mask
    kw = up4(width("반복", 12) + 8)
    add(f'<rect x="{504 - kw//2}" y="62" width="{kw}" height="16" rx="2" fill="{S["paper"]}"/>')
    add(f'<text x="504" y="74" fill="{S["soft"]}" font-size="12" font-weight="500" font-family="{SANS}" text-anchor="middle">반복</text>')

    # --- nodes ---
    for k, (c, r, kind, tag, name, sub) in NODES.items():
        x, y = COLX[c], ROWY[r]
        cx = x + NW // 2
        if kind == "focal":
            fill, stroke, extra, tagstroke = a("rgb_acc", S["tint"]), S["accent"], "", a("rgb_acc", 0.5)
        elif kind == "input":
            fill, stroke, extra, tagstroke = a("rgb_muted", 0.10), S["soft"], "", a("rgb_muted", 0.5)
        elif kind == "optional":
            fill, stroke, extra, tagstroke = a("rgb_ink", 0.02), a("rgb_ink", 0.35), ' stroke-dasharray="4,3"', a("rgb_ink", 0.3)
        else:
            fill, stroke, extra, tagstroke = S["step_fill"], S["ink"], "", a("rgb_ink", 0.4)
        add(f'<rect x="{x}" y="{y}" width="{NW}" height="{NH}" rx="6" fill="{S["paper"]}"/>')
        add(f'<rect x="{x}" y="{y}" width="{NW}" height="{NH}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1"{extra}/>')
        tw = up4(width(tag, 7, 0.62, 0.08) + 8)
        add(f'<rect x="{x+8}" y="{y+6}" width="{tw}" height="12" rx="2" fill="transparent" stroke="{tagstroke}" stroke-width="0.8"/>')
        add(f'<text x="{x+8+tw/2:g}" y="{y+15}" fill="{S["soft"]}" font-size="7" font-family="{MONO}" text-anchor="middle" letter-spacing="0.08em">{tag}</text>')
        add(f'<text x="{cx}" y="{y+36}" fill="{S["ink"]}" font-size="12" font-weight="600" font-family="{SANS}" text-anchor="middle">{name}</text>')
        add(f'<text x="{cx}" y="{y+51}" fill="{S["muted"]}" font-size="9" font-family="{MONO}" text-anchor="middle">{sub}</text>')

    # --- legend strip ---
    ly = 392
    add(f'<line x1="40" y1="{ly-20}" x2="{W-40}" y2="{ly-20}" stroke="{a("rgb_ink", 0.10)}" stroke-width="0.8"/>')
    add(f'<text x="40" y="{ly+4}" fill="{S["muted"]}" font-size="8" font-family="{MONO}" letter-spacing="0.18em">LEGEND</text>')
    x = 112
    items = [("focal", "갈림길: logits를 세 곳에 쓴다"), ("dash", "생성할 때만: 새 token을 붙여 다시 입력")]
    for kind, text in items:
        if kind == "focal":
            add(f'<rect x="{x}" y="{ly-5}" width="16" height="10" rx="2" fill="{a("rgb_acc", S["tint"])}" stroke="{S["accent"]}" stroke-width="1"/>')
        elif kind == "optional":
            add(f'<rect x="{x}" y="{ly-5}" width="16" height="10" rx="2" fill="{a("rgb_ink", 0.02)}" stroke="{a("rgb_ink", 0.35)}" stroke-width="1" stroke-dasharray="4,3"/>')
        else:
            add(f'<line x1="{x}" y1="{ly}" x2="{x+16}" y2="{ly}" stroke="{S["muted"]}" stroke-width="1" stroke-dasharray="5,4"/>')
        add(f'<text x="{x+24}" y="{ly+4}" fill="{S["muted"]}" font-size="12" font-weight="500" font-family="{SANS}">{text}</text>')
        x += up4(24 + width(text, 12) + 24)
    add('</svg>')
    svg = "\n        ".join(o)
    html = f'''<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>mini GPT 전체 흐름</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    :root {{
      --color-paper: {S["paper"]}; --color-ink: {S["ink"]}; --color-muted: {S["muted"]}; --color-accent: {S["accent"]};
      --font-sans: {SANS};
      --font-serif: 'Instrument Serif', 'Noto Serif', 'Noto Serif KR', serif;
      --font-mono: {MONO};
    }}
    body {{ font-family: var(--font-sans); background: var(--color-paper); color: var(--color-ink); min-height: 100vh;
           display: flex; align-items: center; justify-content: center; padding: 3rem 2rem; }}
    .frame {{ max-width: 1200px; width: 100%; }}
    .diagram-container {{ width: 100%; overflow-x: auto; }}
    .eyebrow {{ font-family: var(--font-mono); font-size: 0.66rem; font-weight: 500; letter-spacing: 0.18em; text-transform: uppercase; color: var(--color-muted); margin-bottom: 0.5rem; }}
    h1 {{ font-family: var(--font-serif); font-size: clamp(1.5rem, 2.4vw + 0.75rem, 2rem); font-weight: 400; letter-spacing: -0.02em; line-height: 1.15; color: var(--color-ink); margin-bottom: 1.5rem; }}
    svg {{ width: 100%; min-width: {W}px; max-width: {W}px; display: block; }}
    @media print {{ .diagram-container {{ overflow-x: visible; }} svg {{ min-width: 0; }} }}
  </style>
</head>
<body>
  <div class="frame">
    <p class="eyebrow">Architecture · mini GPT</p>
    <h1>텍스트에서 logits까지, 그리고 logits의 세 가지 쓰임</h1>
    <div class="diagram-container">
        {svg}
    </div>
  </div>
</body>
</html>
'''
    (OUT / f"{slug}.html").write_text(html, encoding="utf-8")
    return slug

for m in SKINS:
    print(build(m))
