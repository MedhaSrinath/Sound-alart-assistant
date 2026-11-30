import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

ALERTS = ["crying_baby", "siren", "door_wood_knock", "glass_breaking", "clock_alarm"]
CLASSES = ALERTS + ["other"]
SR, DUR, N_MELS = 22050, 5, 64


def mel(y):
    """waveform -> log-mel spectrogram (64 x 216), scaled to roughly [-1, 1]."""
    y = librosa.util.fix_length(y, size=SR * DUR)
    m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=512, n_mels=N_MELS)
    m = librosa.power_to_db(m, ref=np.max)
    return ((m + 40) / 40).astype(np.float32)


class SmallCNN(nn.Module):
    def __init__(self, n=len(CLASSES)):
        super().__init__()

        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]

        self.features = nn.Sequential(*block(1, 16), *block(16, 32), *block(32, 64), *block(64, 64))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(64, n))

    def forward(self, x):
        return self.head(self.features(x))


def make_resnet(pretrained=True):
    m = torchvision.models.resnet18(weights="DEFAULT" if pretrained else None)
    w = m.conv1.weight.data.sum(1, keepdim=True)  # RGB filters -> 1 channel
    m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    m.conv1.weight.data = w
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, len(CLASSES)))
    return m


def get_model(name, pretrained=True):
    return SmallCNN() if name == "cnn" else make_resnet(pretrained)


def target_layer(name, model):
    return model.features if name == "cnn" else model.layer4


def gradcam(model, layer, x, cls=None):
    """Returns (heatmap in [0,1] same size as x, class probabilities)."""
    store = {}

    def fwd_hook(m, i, o):
        store["a"] = o
        o.register_hook(lambda g: store.update(g=g))

    h = layer.register_forward_hook(fwd_hook)
    model.eval()
    out = model(x)
    cls = int(out.argmax(1)) if cls is None else cls
    model.zero_grad()
    out[0, cls].backward()
    h.remove()
    w = store["g"].mean((2, 3), keepdim=True)
    cam = F.relu((w * store["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().numpy(), out.softmax(1)[0].detach().numpy()
