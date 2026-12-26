"""Window classifiers. Each takes raw windows (n, 128, 6) in g and rad/s; scaling happens inside."""
import numpy as np
import torch
from torch import nn

N_CLASSES = 6


def features(X):
    """The 13 features the service uses today, for many windows at once (utils/features.py)."""
    X = np.asarray(X, dtype=np.float32)
    return np.concatenate([X.mean(1), X.std(1), np.sqrt((X ** 2).sum(2).mean(1))[:, None]], axis=1)


def upright(x):
    """(n, 128, 6) -> (n, 128, 4): movement along gravity and across it, for each sensor. The window's mean
    acceleration stands in for gravity. The result does not depend on the phone's angle."""
    x = torch.as_tensor(x)
    down = x[:, :, :3].mean(1, keepdim=True)
    down = down / down.norm(dim=2, keepdim=True).clamp(min=1e-6)
    out = []
    for s in (x[:, :, :3], x[:, :, 3:]):
        along = (s * down).sum(2, keepdim=True)
        out += [along, (s - along * down).norm(dim=2, keepdim=True)]
    return torch.cat(out, 2)


class Scaled(nn.Module):
    """Standardise with training-set statistics, stored in the model so every runtime applies the same."""
    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


class CNN(nn.Module):
    def __init__(self, width=32, channels=6):
        super().__init__()
        def block(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm1d(o), nn.ReLU())
        self.body = nn.Sequential(block(channels, width, 7), nn.MaxPool1d(2), block(width, 2 * width, 5), nn.MaxPool1d(2),
                                  block(2 * width, 2 * width, 3))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * width, N_CLASSES))

    def forward(self, x):                       # (n, 128, 6)
        return self.head(self.body(x.transpose(1, 2)).mean(2))


class CNNGRU(nn.Module):
    """Convolutions shorten the sequence to 32 steps, then a GRU reads them in order."""
    def __init__(self, width=32, hidden=48):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(6, width, 7, stride=2, padding=3), nn.ReLU(),
                                  nn.Conv1d(width, width, 5, stride=2, padding=2), nn.ReLU())
        self.gru = nn.GRU(width, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, N_CLASSES))

    def forward(self, x):
        out, _ = self.gru(self.body(x.transpose(1, 2)).transpose(1, 2))
        return self.head(out[:, -1])


def mlp():
    return nn.Sequential(nn.Linear(13, 128), nn.ReLU(), nn.Linear(128, N_CLASSES))


def random_rotation(x):
    """Turn each window by a random 3-D rotation, the same for accelerometer and gyroscope, as if the
    phone sat at another angle."""
    q, r = torch.linalg.qr(torch.randn(len(x), 3, 3))
    q = q * torch.sign(torch.diagonal(r, dim1=1, dim2=2))[:, None, :]
    q[:, :, 0] *= torch.sign(torch.linalg.det(q))[:, None]
    return torch.cat([x[:, :, :3] @ q, x[:, :, 3:] @ q], dim=2)


def fit(net, X, y, Xv, yv, rotate=False, epochs=40, patience=6, batch=128, lr=1e-3, seed=0):
    """Train with class weights; keep the epoch with the best macro-F1 on the validation person.
    Returns the model and a temperature fitted on that person (calibration)."""
    from sklearn.metrics import f1_score
    torch.manual_seed(seed)
    X, y, Xv = torch.as_tensor(X), torch.as_tensor(y), torch.as_tensor(Xv)
    axes = tuple(range(X.ndim - 1))
    model = Scaled(net, X.mean(axes), X.std(axes) + 1e-6)
    count = torch.bincount(y, minlength=N_CLASSES).float()
    loss_fn = nn.CrossEntropyLoss(weight=torch.where(count > 0, len(y) / (N_CLASSES * count.clamp(min=1)), 0.))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    best, state, bad = -1, None, 0
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(y)).split(batch):
            xb = random_rotation(X[idx]) if rotate else X[idx]
            opt.zero_grad()
            loss_fn(model(xb), y[idx]).backward()
            opt.step()
        f1 = f1_score(yv, logits(model, Xv).argmax(1), average="macro")
        if f1 > best:
            best, state, bad = f1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model, temperature(logits(model, Xv), yv)


@torch.no_grad()
def logits(model, X, batch=4096):
    model.eval()
    return torch.cat([model(b) for b in torch.as_tensor(X).split(batch)]).numpy()


def softmax(z, T=1.0):
    z = z / T
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def temperature(z, y):
    grid = np.exp(np.linspace(np.log(0.3), np.log(10), 60))
    nll = [-np.log(softmax(z, T)[np.arange(len(y)), y] + 1e-12).mean() for T in grid]
    return float(grid[int(np.argmin(nll))])
