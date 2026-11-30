"""Train + evaluate small CNN vs ResNet-18 on ESC-50 sound alerts.
Run after:  git clone --depth 1 https://github.com/karolpiczak/ESC-50.git
Split (ESC-50 predefined folds): train = 1-3, validation = 4 (early stopping), test = 5.
Augmentation is applied on the fly to TRAIN batches only, so no leakage into val/test.
"""
import copy, io, json
import numpy as np, pandas as pd, librosa, torch, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from common import *

ROOT = "ESC-50"
torch.manual_seed(0); np.random.seed(0)

# ---------- data ----------
meta = pd.read_csv(f"{ROOT}/meta/esc50.csv")
meta["label"] = meta.category.apply(lambda c: CLASSES.index(c) if c in ALERTS else len(ALERTS))
alert = meta[meta.category.isin(ALERTS)]
other = (meta[~meta.category.isin(ALERTS)]
         .groupby("fold", group_keys=False).apply(lambda d: d.sample(40, random_state=0)))
df = pd.concat([alert, other]).reset_index(drop=True)
print("clips per class:\n", df.label.map(lambda i: CLASSES[i]).value_counts())

wavs = [librosa.load(f"{ROOT}/audio/{f}", sr=SR)[0] for f in df.filename]
X = torch.tensor(np.stack([mel(w) for w in wavs]))[:, None]
y = torch.tensor(df.label.values)
tr, va, te = (df.fold <= 3).values, (df.fold == 4).values, (df.fold == 5).values
Xtr, ytr, Xva, yva, Xte, yte = X[tr], y[tr], X[va], y[va], X[te], y[te]
wav_te = [w for w, m in zip(wavs, te) if m]
print("train/val/test:", len(Xtr), len(Xva), len(Xte))


# ---------- helpers ----------
def augment(x):
    x = x.clone()
    for i in range(len(x)):
        x[i] = torch.roll(x[i], np.random.randint(-40, 40), dims=2)          # time shift
        f = np.random.randint(0, 10); f0 = np.random.randint(0, N_MELS - f)
        x[i, :, f0:f0 + f, :] = 0                                            # frequency mask
        t = np.random.randint(0, 25); t0 = np.random.randint(0, x.shape[3] - t)
        x[i, :, :, t0:t0 + t] = 0                                            # time mask
    return x


@torch.no_grad()
def predict(model, X):
    model.eval()
    return torch.cat([model(X[i:i + 64]).argmax(1) for i in range(0, len(X), 64)])


def acc(model, X, y):
    return (predict(model, X) == y).float().mean().item()


def fit(model, lr, epochs=40, patience=6):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best, bad, best_state = -1, 0, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 16):
            idx = perm[i:i + 16]
            if len(idx) < 2:
                continue
            loss = F.cross_entropy(model(augment(Xtr[idx])), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        v = acc(model, Xva, yva)
        print(f"  epoch {ep + 1:2d}  loss {loss.item():.3f}  val acc {v:.3f}")
        if v > best:
            best, bad, best_state = v, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                print("  early stopping"); break
    model.load_state_dict(best_state)
    return model


def add_noise(w, snr_db):
    p = np.mean(w ** 2)
    return (w + np.random.randn(len(w)) * np.sqrt(p / 10 ** (snr_db / 10))).astype(np.float32)


def size_mb(sd):
    b = io.BytesIO(); torch.save(sd, b); return b.tell() / 1e6


def to_half(sd):
    return {k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}


def from_half(sd):
    return {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}


# ---------- train + evaluate ----------
results = {}
for name, lr in [("cnn", 1e-3), ("resnet", 3e-4)]:
    print(f"\n=== {name} ===")
    model = fit(get_model(name), lr)
    sd = model.state_dict()
    torch.save(sd, f"{name}.pt")

    pred = predict(model, Xte).numpy()
    cm = confusion_matrix(yte.numpy(), pred, labels=range(len(CLASSES)))
    rep = classification_report(yte.numpy(), pred, labels=range(len(CLASSES)),
                                target_names=CLASSES, output_dict=True, zero_division=0)
    print(classification_report(yte.numpy(), pred, labels=range(len(CLASSES)),
                                target_names=CLASSES, zero_division=0))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(xticks_rotation=45, colorbar=False)
    plt.tight_layout(); plt.savefig(f"confusion_{name}.png", dpi=150); plt.close()

    n_alert = len(ALERTS)
    missed = int(cm[:n_alert, n_alert].sum())          # real alert sound predicted "other"
    false_alarms = int(cm[n_alert, :n_alert].sum())    # "other" predicted as an alert

    # weight-only FP16 compression
    m16 = get_model(name, pretrained=False)
    m16.load_state_dict(from_half(to_half(sd)))
    # noise robustness on test clips
    noisy = {}
    for snr in (20, 10, 0):
        Xn = torch.tensor(np.stack([mel(add_noise(w, snr)) for w in wav_te]))[:, None]
        noisy[f"snr{snr}dB"] = round(acc(model, Xn, yte), 3)

    results[name] = {
        "params": sum(p.numel() for p in model.parameters()),
        "test_acc": round(acc(model, Xte, yte), 3),
        "per_class_recall": {c: round(rep[c]["recall"], 3) for c in CLASSES},
        "missed_alerts": missed, "false_alarms": false_alarms,
        "size_fp32_MB": round(size_mb(sd), 2),
        "size_fp16_MB": round(size_mb(to_half(sd)), 2),
        "test_acc_fp16": round(acc(m16, Xte, yte), 3),
        "noisy_acc": noisy,
    }

json.dump(results, open("results.json", "w"), indent=2)
print("\n=== SUMMARY (put this in your report) ===")
print(json.dumps(results, indent=2))
