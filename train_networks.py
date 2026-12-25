"""Trains the 240 networks of Section 5 and saves their answers in data/bank.npz. Needs a GPU (33 minutes on Kaggle).

You do not need this step to repeat the statistics: data/bank.npz is included.
New training gives slightly different networks, because GPU arithmetic and library versions differ.

    python train_networks.py --out data/bank_new.npz
    python train_networks.py --smoke --out smoke.npz      (test of the code on artificial images, no GPU, no download)
"""
import argparse, itertools, os, time
import numpy as np, torch, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/bank_new.npz")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
SMOKE = args.smoke
if os.path.exists(args.out):
    raise SystemExit(f"{args.out} exists; choose another name")

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SIZE, SEEDS, BATCH, STEPS = 64, [10, 11, 12, 13, 14], 128, 250          # the pilot study used seeds 0, 1, 2
ARCHS, TRAIN_SIZES, N_POOL = ("resnet18", "efficientnet_b0", "vit_tiny_patch16_224"), (500, 1000, 2000, 5000), 4500
if SMOKE:
    SIZE, SEEDS, BATCH, STEPS, ARCHS, TRAIN_SIZES, N_POOL = 28, [0, 1], 32, 40, ("a", "b"), (100, 300), 800


def load(name):
    """All images of one MedMNIST data set. The official splits are merged and divided again at random."""
    if SMOKE:                                                            # artificial images: the colour depends on the class
        r = np.random.default_rng(sum(map(ord, name)))
        y, c = r.integers(0, 4, 1500), r.integers(60, 200, (4, 3))
        return np.clip(c[y][:, None, None] + r.normal(0, 60, (1500, 28, 28, 3)), 0, 255).astype(np.uint8), y
    import medmnist
    os.makedirs("data/medmnist", exist_ok=True)
    X, y = [], []
    for split in ("train", "val", "test"):
        d = getattr(medmnist, name)(split=split, download=True, root="data/medmnist")
        X.append(d.imgs)
        y.append(d.labels.squeeze().astype("int64"))
    X, y = np.concatenate(X), np.concatenate(y)
    return (np.repeat(X[..., None], 3, -1) if X.ndim == 3 else X), y


MEAN, STD = (torch.tensor(v, device=DEV).view(1, 3, 1, 1) for v in ([.485, .456, .406], [.229, .224, .225]))


def to_tensor(x):
    x = torch.from_numpy(np.ascontiguousarray(x)).to(DEV).permute(0, 3, 1, 2).float() / 255
    return F.interpolate((x - MEAN) / STD, size=(SIZE, SIZE), mode="bilinear", align_corners=False)


def new_network(arch, classes):
    if SMOKE:
        width = 8 if arch == "a" else 12
        return torch.nn.Sequential(torch.nn.Conv2d(3, width, 5, 4), torch.nn.BatchNorm2d(width), torch.nn.ReLU(),
                                   torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(width, classes)).to(DEV)
    import timm
    return timm.create_model(arch, pretrained=True, num_classes=classes, **({"img_size": SIZE} if "vit" in arch else {})).to(DEV)


def fit(model, X, y, seed, lr):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=STEPS)
    rng, target, scaler = np.random.default_rng(seed), torch.from_numpy(y).to(DEV), torch.amp.GradScaler(enabled=DEV == "cuda")
    for _ in range(STEPS):
        i = rng.integers(0, len(y), BATCH)
        x = to_tensor(X[i])
        x = x.flip(3) if rng.random() < .5 else x
        with torch.autocast(DEV, torch.float16, enabled=DEV == "cuda"):
            loss = F.cross_entropy(model(x), target[i])
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
    return model


@torch.no_grad()
def answers(model, X):
    model.eval()
    p = torch.cat([model(to_tensor(X[i:i + 500])).float().softmax(1).cpu() for i in range(0, len(X), 500)]).numpy()
    return p.argmax(1), p.max(1)


data = {"skin": load("DermaMNIST"), "blood": load("BloodMNIST"), "tissue": load("PathMNIST"), "CT organs": load("OrganCMNIST")}
bank, start = {}, time.time()
for seed, (name, (X, y)) in itertools.product(SEEDS, data.items()):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    order, classes = rng.permutation(len(X)), int(y.max()) + 1
    pool, rest = order[:N_POOL], order[N_POOL:]                          # the pool is never used for training
    names, pred, conf = [], [], []
    for arch in ARCHS:
        for n in TRAIN_SIZES:
            tr = rng.choice(rest, n, replace=False)
            a, c = answers(fit(new_network(arch, classes), X[tr], y[tr], seed, 2e-4 if "vit" in arch else 5e-4), X[pool])
            names.append(f"{arch}/{n}")
            pred.append(a)
            conf.append(c)
    for k, v in dict(names=names, pred=np.array(pred), conf=np.array(conf), y=y[pool], C=classes).items():
        bank[f"{seed}|{name}|{k}"] = v
    np.savez_compressed(args.out, **bank)
    print(seed, name, "errors %", (100 * (np.array(pred) != y[pool]).mean(1)).round(1), f"{(time.time() - start) / 60:.1f} min", flush=True)
