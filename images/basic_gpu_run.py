"""Basic을 GPU로 10 epoch 학습한다. 노트북 셀(환경설정·import·데이터·Basic)을 그대로 실행하고,
epoch 수·checkpoint 경로·loss 그림 경로만 바꾼다. gpt-lab.ipynb와 src/는 수정하지 않는다.
실행: (gpt-lab 폴더에서) gpt-lab-gpu 환경의 python으로 이 파일을 실행.
출력: images/basic_gpu_run_output.txt (ROOT 줄의 로컬 경로만 가렸다)."""
import json, sys, time, traceback
import matplotlib; matplotlib.use("Agg")

NUM_EPOCHS = 10
T0 = time.time()


class Stamp:
    """출력 줄마다 시작 후 경과 시간을 붙인다."""
    def __init__(self, s): self.s, self.nl = s, True
    def write(self, x):
        for part in x.splitlines(keepends=True):
            if self.nl and part.strip():
                self.s.write(f"[{time.time() - T0:7.1f}s] ")
            self.s.write(part); self.nl = part.endswith("\n")
        self.s.flush()
    def flush(self): self.s.flush()


sys.stdout = Stamp(sys.stdout)

nb = json.load(open("gpt-lab.ipynb", encoding="utf-8"))
cells = {c.get("id", "")[:8]: "".join(c["source"]) for c in nb["cells"]}
basic_src = cells["dcc5eaf7"]
for a, b in [("'data/basic_ckpt.pth'", "'data/basic_gpu_ckpt.pth'"), ("'data/loss_basic.png'", "'data/loss_basic_gpu.png'")]:
    assert a in basic_src, a
    basic_src = basic_src.replace(a, b)
assert "RUN_BASIC = True" in basic_src

order = [("09058c0f", "환경설정"), ("9ddf14b5", "import"), ("f4e9a909", "데이터"),
         (None, "from dataset import GPTDatasetV1, create_dataloader_v1"),
         (None, "from model import GPTModel, generate_text_simple"),
         (None, "from bpe import BPETokenizer\nfrom train import (train_model_simple, plot_losses, save_checkpoint, generate,\n                   text_to_token_ids, token_ids_to_text)"),
         (None, f"BASIC_TRAIN['num_epochs'] = {NUM_EPOCHS}\nprint('BASIC_TRAIN =', BASIC_TRAIN)"),
         ("__patch", "epoch 시간 기록"),
         ("__basic", "Basic (GPU)")]

PATCH = r"""
import train as _train, torch as _torch
_orig_save = _train.save_checkpoint
EPOCH_TIMES = []
_t_train = [None]
def _timed_save(model, optimizer, path):
    if _torch.cuda.is_available():
        _torch.cuda.synchronize()
    EPOCH_TIMES.append(time.time())
    print(f'epoch {len(EPOCH_TIMES)} 끝 | 학습 시작 후 {EPOCH_TIMES[-1] - _t_train[0]:.1f}s')
    _orig_save(model, optimizer, path)
_train.save_checkpoint = _timed_save
_orig_tms = train_model_simple
def train_model_simple(*a, **k):
    _t_train[0] = time.time()
    return _orig_tms(*a, **k)
"""

g = {"__name__": "__main__"}
for cid, name in order:
    src = name if cid is None else PATCH if cid == "__patch" else basic_src if cid == "__basic" else cells[cid]
    src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("%"))
    print(f"\n########## {name.splitlines()[0]} ##########")
    t0 = time.time()
    try:
        exec(compile(src, name.splitlines()[0], "exec"), g)
    except Exception:
        traceback.print_exc(); sys.exit(1)
    print(f"[셀 {time.time() - t0:.1f}s]")

import torch
tl, vl, seen = g["basic_hist"]
m, tok, cfg, dev = g["basic_model"], g["basic_tok"], g["BASIC_CONFIG"], g["DEVICE"]
print(f"\ndevice {dev} | {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | torch {torch.__version__}")
print(f"최대 GPU 메모리 {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB" if torch.cuda.is_available() else "")
ets = g["EPOCH_TIMES"]; t_start = g["_t_train"][0]
print("epoch별 누적 학습 시간(s):", [round(t - t_start, 1) for t in ets])
print("eval 기록 (eval_freq 200 step마다):")
for i, (a, b) in enumerate(zip(tl, vl)):
    print(f"  step {i * 200:>5} train {a:.3f} val {b:.3f}")
print(f"Basic vocab {cfg['vocab_size']} ctx {cfg['context_length']} params {g['count_parameters'](m):,} "
      f"tokens seen {seen[-1]:,} train/val {tl[0]:.3f}/{vl[0]:.3f} -> {tl[-1]:.3f}/{vl[-1]:.3f}")
m.eval()
prompt = g["text_to_token_ids"]("이 영화는", tok).to(dev)
out = g["generate"](m, prompt, 50, cfg["context_length"], temperature=0.0)
print("[Basic greedy, eval 모드]", g["token_ids_to_text"](out, tok))
print(f"\n총 {time.time() - T0:.0f}s")
