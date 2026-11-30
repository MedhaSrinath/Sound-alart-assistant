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
# ---- verify that all six classes are present in the training labels ----
class_counts_check = torch.bincount(ytr, minlength=len(CLASSES))
missing_idxs = (class_counts_check == 0).nonzero(as_tuple=False).flatten().tolist()
if missing_idxs:
    missing_names = [CLASSES[i] for i in missing_idxs]
    raise ValueError(f"Training set missing classes: {missing_names}")
# ----- class‑weight computation (training data only) -----
class_counts = class_counts_check.float()
# inverse frequency – rarer classes receive larger weight
class_weights = 1.0 / class_counts
# normalize so the average weight is 1 (helps optimizer stability)
class_weights = class_weights / class_weights.mean()
# keep as a float tensor on CPU (torch.cross_entropy expects 1‑D tensor)
class_weights = class_weights.to(dtype=torch.float)
# print distribution and weights for viva explanation
print("\n--- Training class distribution and weights ---")
for i, cnt in enumerate(class_counts):
    print(f"{CLASSES[i]:<15}: {int(cnt)} samples, weight={class_weights[i]:.3f}")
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


def fit(model, lr, epochs=40, patience=6, class_weights=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best, bad, best_state = -1, 0, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 16):
            idx = perm[i:i + 16]
            if len(idx) < 2:
                continue
            # apply class‑weighted loss if weights are provided
            if class_weights is not None:
                loss = F.cross_entropy(model(augment(Xtr[idx])), ytr[idx], weight=class_weights)
            else:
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
    # ---- refined alert metrics ----
    # total real alert samples (any alert class)
    total_alert = int(cm[:n_alert, :].sum())
    # correctly identified alerts (exact class)
    correct_alert = int(np.trace(cm[:n_alert, :n_alert]))
    # missed alerts: real alert predicted as "Other"
    missed_alerts = int(cm[:n_alert, n_alert].sum())
    # alert detection recall: proportion of alerts detected as ANY alert class (i.e., not "Other")
    alert_detection_recall = (total_alert - missed_alerts) / total_alert if total_alert else 0.0
    # alert classification accuracy: exact‑class correctness among alerts
    alert_classification_accuracy = correct_alert / total_alert if total_alert else 0.0
    # false alarms: real "Other" samples predicted as any alert class
    false_alarms = int(cm[n_alert, :n_alert].sum())
    total_other = int(cm[n_alert, :].sum())
    false_alarm_rate = false_alarms / total_other if total_other else 0.0
    # print a concise summary for the viva
    print("\n--- Alert evaluation summary ---")
    print(f"Total alerts: {total_alert}, Total other: {total_other}")
    print(f"Missed alerts (predicted as Other): {missed_alerts}")
    print(f"Alert detection recall (any alert): {alert_detection_recall:.2%}")
    print(f"Alert classification accuracy (exact class): {alert_classification_accuracy:.2%}")
    print(f"False alarms (Other → alert): {false_alarms}")
    print(f"False alarm rate: {false_alarm_rate:.2%}\n")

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
        "per_class_precision": {c: round(rep[c]["precision"], 3) for c in CLASSES},
        "per_class_f1": {c: round(rep[c]["f1-score"], 3) for c in CLASSES},
        "alert_detection_recall": round(alert_detection_recall, 3),
        "alert_classification_accuracy": round(alert_classification_accuracy, 3),
        "missed_alerts": missed_alerts,
        "false_alarms": false_alarms,
        "false_alarm_rate": round(false_alarm_rate, 3),
        "size_fp32_MB": round(size_mb(sd), 2),
        "size_fp16_MB": round(size_mb(to_half(sd)), 2),
        "test_acc_fp16": round(acc(m16, Xte, yte), 3),
        "noisy_acc": noisy,
    }

json.dump(results, open("results.json", "w"), indent=2)
print("\n=== SUMMARY (put this in your report) ===")
print(json.dumps(results, indent=2))
