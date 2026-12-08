import argparse
import csv
import json
import os
import platform
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlretrieve

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
import torch
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.stats import wilcoxon
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
WORDS = "yes no up down left right on off stop go".split()
LABELS = WORDS + ["unknown"]
SEEDS = [17, 29, 43, 59, 71]
RATE = 16000


def download(root):
    root.mkdir(parents=True, exist_ok=True)
    archive = root.parent / "speech_commands_v0.02.tar.gz"
    if not archive.exists():
        temporary = archive.with_suffix(".part")
        urlretrieve(URL, temporary)
        temporary.replace(archive)
    with tarfile.open(archive, "r:gz") as source:
        source.extractall(root, filter="data")
    (root / ".download-complete").write_text(
        datetime.now(timezone.utc).isoformat(), encoding="utf-8"
    )


def split_dataset(root, limit=None):
    paths = sorted(p for p in root.glob("*/*.wav") if p.parent.name != "_background_noise_")
    valid, test = (
        {Path(line.strip()).as_posix() for line in (root / name).read_text(encoding="utf-8").splitlines() if line.strip()}
        for name in ("validation_list.txt", "testing_list.txt")
    )
    known_paths = {p.relative_to(root).as_posix() for p in paths}
    if valid & test or (valid | test) - known_paths:
        raise ValueError("Resmî bölme listeleri çakışıyor veya veri eksik.")
    groups = {key: [] for key in ("train", "val", "test")}
    speaker_split = {}
    for path in paths:
        relative = path.relative_to(root).as_posix()
        split = "val" if relative in valid else "test" if relative in test else "train"
        speaker = path.stem.split("_nohash_")[0]
        if speaker_split.setdefault(speaker, split) != split:
            raise ValueError(f"Konuşmacı bölme çakışması: {speaker}")
        word = path.parent.name
        label = LABELS.index(word) if word in WORDS else len(WORDS)
        groups[split].append((path, label, speaker))
    if limit:
        rng = np.random.default_rng(2026)
        for split, items in groups.items():
            groups[split] = []
            for label in range(len(LABELS)):
                pool = [item for item in items if item[1] == label]
                indices = rng.choice(len(pool), min(limit, len(pool)), replace=False)
                groups[split].extend(pool[i] for i in indices)
    return groups


def mel_filters():
    mel_max = 2595 * np.log10(1 + (RATE / 2) / 700)
    points = 700 * (10 ** (np.linspace(0, mel_max, 42) / 2595) - 1)
    frequencies = np.fft.rfftfreq(512, 1 / RATE)
    left, center, right = points[:-2, None], points[1:-1, None], points[2:, None]
    return np.maximum(0, np.minimum(
        (frequencies - left) / (center - left), (right - frequencies) / (right - center)
    ))


FILTERS = mel_filters()
WINDOW = np.hanning(400)


def features(root, split, items, output):
    if not items:
        raise ValueError(f"Boş veri bölmesi: {split}")
    result = np.empty((len(items), 98, 40), dtype=np.float32)
    metadata = []
    for index, (path, label, speaker) in enumerate(items):
        rate, wave = wavfile.read(path)
        if wave.dtype != np.int16 or wave.ndim != 1:
            raise ValueError(f"Beklenmeyen WAV biçimi: {path}")
        signal = wave.astype(np.float32) / 32768
        if rate != RATE:
            divisor = np.gcd(rate, RATE)
            signal = resample_poly(signal, RATE // divisor, rate // divisor)
        signal = np.pad(signal[:RATE], (0, max(0, RATE - len(signal))))
        frames = np.lib.stride_tricks.sliding_window_view(signal, 400)[::160]
        power = np.abs(np.fft.rfft(frames * WINDOW, n=512)) ** 2 / 512
        result[index] = np.log(np.maximum(power @ FILTERS.T, 1e-10))
        metadata.append([path.relative_to(root).as_posix(), LABELS[label], speaker, len(wave), rate])
    with (output / f"{split}_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label", "speaker", "samples", "sample_rate"])
        writer.writerows(metadata)
    return result, np.array([item[1] for item in items]), np.array([item[2] for item in items])


def pooled_mfcc(logmel):
    vectors = []
    for start in range(0, len(logmel), 512):
        mfcc = dct(logmel[start:start+512], type=2, axis=-1, norm="ortho")[..., :13]
        segments = np.array_split(mfcc, 4, axis=1)
        vectors.append(np.concatenate(
            [stat(part, axis=1) for part in segments for stat in (np.mean, np.std)], axis=1
        ))
    return np.concatenate(vectors)


class GridPool(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, x):
        n, c, h, w = x.shape
        blocks = x.reshape(n, c, 2, h // 2, 2, w // 2)
        blocks = blocks.permute(0, 1, 2, 4, 3, 5).flatten(4)
        if self.mode == "avg":
            return blocks.mean(dim=-1)
        return blocks.max(dim=-1).values


def network(pool):
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(),
        GridPool(pool),
        nn.Flatten(), nn.Linear(192, len(LABELS)),
    )


def macro_f1(y, prediction):
    return f1_score(y, prediction, labels=np.arange(len(LABELS)), average="macro", zero_division=0)


@torch.inference_mode()
def infer(model, data):
    model.eval()
    return np.concatenate([
        model(batch.to(next(model.parameters()).device)).argmax(1).cpu().numpy()
        for batch in data.split(128)
    ])


def fit_cnn(train, val, seed, pool, epochs, device, output):
    xt, yt = train
    xv, yv = val
    best = (-1, None, None)
    for lr in (0.001, 0.0003):
        torch.manual_seed(seed)
        model = network(pool).to(device)
        loader = DataLoader(TensorDataset(xt, torch.from_numpy(yt)), batch_size=128,
                            shuffle=True, generator=torch.Generator().manual_seed(seed))
        weights = len(yt) / (len(LABELS) * np.maximum(1, np.bincount(yt, minlength=len(LABELS))))
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        for epoch in range(1, epochs + 1):
            model.train()
            for x, y in loader:
                optimizer.zero_grad()
                loss = loss_fn(model(x.to(device)), y.to(device))
                loss.backward()
                optimizer.step()
            score = macro_f1(yv, infer(model, xv))
            if score > best[0]:
                best = (score, {"lr": lr, "epoch": epoch},
                        {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    torch.save(best[2], output)
    return model, best[1], best[0]


def statistics(y, a, b, speakers):
    unique, membership = np.unique(speakers, return_inverse=True)
    size = len(LABELS)
    matrices = []
    for prediction in (a, b):
        cms = np.zeros((len(a), len(unique), size, size), dtype=np.int32)
        for seed, row in enumerate(prediction):
            np.add.at(cms[seed], (membership, y, row), 1)
        matrices.append(cms)

    def scores(cm):
        denom = cm.sum(-1) + cm.sum(-2)
        diag = np.diagonal(cm, axis1=-2, axis2=-1)
        return np.divide(2 * diag, denom, out=np.zeros_like(diag, dtype=float),
                         where=denom != 0).mean(-1)

    deltas = scores(matrices[0].sum(1)) - scores(matrices[1].sum(1))
    rng = np.random.default_rng(319)
    intervals = []
    for _ in range(2000):
        counts = np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))
        intervals.append((scores(np.einsum("sijk,i->sjk", matrices[0], counts))
                          - scores(np.einsum("sijk,i->sjk", matrices[1], counts))).mean())
    std = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
    return {
        "mean_paired_macro_f1_difference": float(deltas.mean()),
        "speaker_bootstrap_ci95_fixed_seeds": np.quantile(intervals, [.025, .975]).tolist(),
        "paired_cohen_dz": float(deltas.mean() / std) if std else None,
        "seed_level_wilcoxon_exploratory_p": float(wilcoxon(deltas).pvalue)
        if len(deltas) >= 5 and np.any(deltas) else None,
        "seed_differences": deltas.tolist(),
    }


def plot_matrix(matrix, path):
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=45, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set(xlabel="Tahmin", ylabel="Gerçek etiket")
    fig.colorbar(image, ax=ax, label="Satır içindeki oran")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(args):
    output = args.output
    if args.smoke:
        output = output.with_name(output.name + "_smoke")
    output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    groups = split_dataset(args.data, 40 if args.smoke else None)
    train, val, test = [features(args.data, split, groups[split], output) for split in groups]
    y, v, t = train[1], val[1], test[1]
    counts = {split: dict(zip(LABELS, np.bincount(data[1], minlength=len(LABELS)).tolist()))
              for split, data in zip(groups, (train, val, test))}
    fig, ax = plt.subplots(figsize=(10, 4))
    for offset, (split, values) in enumerate(counts.items()):
        ax.bar(np.arange(len(LABELS)) + (offset - 1) * .25, list(values.values()), .25, label=split)
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=40, ha="right")
    ax.set_ylabel("Klip sayısı")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "class_counts.png", dpi=160)
    plt.close(fig)
    x, xv, xt = (pooled_mfcc(data[0]) for data in (train, val, test))
    mean = train[0].mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    sum_squared = np.zeros_like(mean, dtype=np.float64)
    for batch in np.array_split(train[0], max(1, (len(y) + 511) // 512)):
        sum_squared += np.square(batch - mean, dtype=np.float64).sum(axis=(0, 1))
    std = np.sqrt(sum_squared / (len(y) * train[0].shape[1])).astype(np.float32).clip(1e-6)
    np.savez(output / "cnn_normalization.npz", mean=mean, std=std)
    for data in (train, val, test):
        np.subtract(data[0], mean, out=data[0])
        np.divide(data[0], std, out=data[0])
    cnn_data = tuple(torch.from_numpy(data[0]).unsqueeze(1) for data in (train, val, test))
    del train, val, test
    seeds = SEEDS[:1] if args.smoke else SEEDS
    records, predictions = [], {}
    for seed in seeds:
        candidates = {
            "majority": [("most_frequent", DummyClassifier(strategy="most_frequent"))],
            "logistic": [(c, make_pipeline(StandardScaler(), LogisticRegression(
                C=c, max_iter=1000, class_weight="balanced", random_state=seed))) for c in (.1, 1, 10)],
            "forest": [(depth, RandomForestClassifier(
                n_estimators=100, max_depth=depth, class_weight="balanced",
                random_state=seed, n_jobs=-1)) for depth in (12, 24)],
        }
        for name in list(candidates) + ["cnn_avg", "cnn_max"]:
            started = time.perf_counter()
            if name in candidates:
                selected = max(
                    ((macro_f1(v, m.fit(x, y).predict(xv)), setting, m)
                     for setting, m in candidates[name]), key=lambda row: row[0]
                )
                val_f1, config, model = selected
                joblib.dump(model, output / f"{name}_{seed}.joblib")
                predict = lambda: model.predict(xt)
            else:
                model, config, val_f1 = fit_cnn(
                    (cnn_data[0], y), (cnn_data[1], v), seed,
                    name.split("_")[-1], 2 if args.smoke else args.epochs, device,
                    output / f"{name}_{seed}.pt",
                )
                predict = lambda: infer(model, cnn_data[2])
            fit_seconds = time.perf_counter() - started
            started = time.perf_counter()
            pred = predict()
            seconds = time.perf_counter() - started
            predictions.setdefault(name, []).append(pred)
            recalls = f1_score(t, pred, labels=np.arange(len(LABELS)), average=None, zero_division=0)
            records.append(dict(model=name, seed=seed, configuration=config,
                                validation_macro_f1=val_f1, accuracy=accuracy_score(t, pred),
                                macro_f1=macro_f1(t, pred), per_class_f1=dict(zip(LABELS, recalls.tolist())),
                                unknown_false_accept_rate=float(np.mean(pred[t == len(WORDS)] != len(WORDS))),
                                fit_selection_seconds=fit_seconds, batch_test_seconds=seconds))
            print(seed, name, flush=True)
    summary = {}
    for name, rows in predictions.items():
        cm = sum(confusion_matrix(t, row, labels=np.arange(len(LABELS))) for row in rows)
        matrix = cm / np.maximum(1, cm.sum(axis=1, keepdims=True))
        plot_matrix(matrix, output / f"{name}_confusion.png")
        summary[name] = {}
        for metric in ("accuracy", "macro_f1", "unknown_false_accept_rate", "batch_test_seconds"):
            values = [row[metric] for row in records if row["model"] == name]
            summary[name][metric] = dict(mean=float(np.mean(values)),
                                         sd=float(np.std(values, ddof=1)) if len(values) > 1 else None)
    np.savez_compressed(output / "predictions.npz", truth=t, seeds=seeds,
                        labels=LABELS, **{name: np.stack(rows) for name, rows in predictions.items()})
    report = dict(smoke=args.smoke, utc=datetime.now(timezone.utc).isoformat(), device=str(device),
                  platform=platform.platform(), processor=platform.processor(),
                  torch=str(torch.__version__), numpy=np.__version__, scipy=scipy.__version__,
                  sklearn=sklearn.__version__, source=URL, counts=counts, seeds=seeds,
                  epochs=2 if args.smoke else args.epochs, results=records, summary=summary)
    if not args.smoke:
        report["primary_analysis_cnn_avg_minus_logistic"] = statistics(
            t, np.stack(predictions["cnn_avg"]), np.stack(predictions["logistic"]),
            np.array([item[2] for item in groups["test"]])
        )
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Speech Commands v2 anahtar kelime tanıma")
    parser.add_argument("--data", type=Path, default=Path("data/speech_commands_v0.02"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--download", action="store_true", help="Resmî veri setini ilk çalıştırmada indir")
    parser.add_argument("--smoke", action="store_true", help="Küçük alt kümede iş akışını doğrula")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs en az 1 olmalı.")
    if args.download and not (args.data / ".download-complete").exists():
        download(args.data)
    run(args)

