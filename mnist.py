#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import joblib

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# -------------------------
# Utilities
# -------------------------
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def ensure_dirs():
    Path("./data").mkdir(exist_ok=True)
    Path("./models").mkdir(exist_ok=True)
    Path("./outputs_fashion_mnist").mkdir(exist_ok=True)

def pretty_sec(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    return f"{m}m {s}s" if m else f"{s}s"


# -------------------------
# Data
# -------------------------
def load_fashion_mnist():
    tfm = transforms.ToTensor()
    train_ds = datasets.FashionMNIST(root="./data", train=True,  download=True, transform=tfm)
    test_ds  = datasets.FashionMNIST(root="./data", train=False, download=True, transform=tfm)
    return train_ds, test_ds

def to_numpy_flatten(ds):
    X = ds.data.numpy().astype(np.float32) / 255.0
    y = ds.targets.numpy().astype(np.int64)
    X = X.reshape(X.shape[0], -1)
    return X, y

def class_names():
    return np.array([
        "T-shirt/top","Trouser","Pullover","Dress","Coat",
        "Sandal","Shirt","Sneaker","Bag","Ankle boot"
    ])


# -------------------------
# Visualization
# -------------------------
def plot_samples_grid(ds, outpath, nrows=4, ncols=8):
    plt.figure(figsize=(ncols*1.1, nrows*1.1))
    for i in range(nrows*ncols):
        idx = np.random.randint(0, len(ds))
        img, label = ds[idx]
        plt.subplot(nrows, ncols, i+1)
        plt.imshow(img.squeeze().numpy(), cmap='gray')
        plt.title(str(label), fontsize=8)
        plt.axis('off')
    plt.tight_layout()
    plt.savefig(outpath, dpi=200); plt.close()

def plot_confusion_matrix(cm, labels, outpath, title="Confusion Matrix"):
    fig = plt.figure(figsize=(6,5))
    ax = fig.add_subplot(111)
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_title(title)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200); plt.close()

def plot_bar_metrics(df, outpath):
    metrics = ["accuracy","precision_macro","recall_macro","f1_macro"]
    x = np.arange(len(df))
    width = 0.2
    fig = plt.figure(figsize=(9,4.5))
    ax = fig.add_subplot(111)
    for i, m in enumerate(metrics):
        ax.bar(x + i*width, df[m].values, width, label=m)
    ax.set_xticks(x + 1.5*width)
    ax.set_xticklabels(df["model"].values, rotation=30, ha='right')
    ax.set_ylim(0,1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200); plt.close()

def plot_micro_roc_by_model(y_true, proba_dict, outpath, n_classes=10):
    """
    Draw micro-averaged ROC per model on one figure, with legend showing AUC.
    proba_dict: {model_name: y_proba(ndarray)}
    """
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    fig = plt.figure(figsize=(6,5))
    ax = fig.add_subplot(111)
    for name, y_proba in proba_dict.items():
        fpr, tpr, _ = roc_curve(y_bin.ravel(), y_proba.ravel())  # micro-average
        auc = roc_auc_score(y_bin, y_proba, average="micro", multi_class="ovr")
        ax.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0,1],[0,1],'--')
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("Micro ROC by Model (OvR)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200); plt.close()


# -------------------------
# Classical models (3 only)
# -------------------------
def get_models_3():
    """
    Use 3 models only:
    - LogisticRegression (linear baseline): no 'multi_class' param (deprecation), higher max_iter to avoid convergence warn
    - RandomForest
    - CNN (torch) handled separately
    """
    logreg = Pipeline([
        ("scaler", StandardScaler(with_mean=True)),
        ("clf", LogisticRegression(
            max_iter=500,           # 충분히 크게
            solver="saga",          # 대용량/희소에 강함
            n_jobs=-1,
            random_state=42,
            tol=1e-3                # 수렴 기준 완화로 경고 방지
        ))
    ])

    rf = RandomForestClassifier(
        n_estimators=250,
        max_depth=None,
        n_jobs=-1,
        random_state=42
    )

    return {
        "LogReg": logreg,
        "RandomForest": rf
    }

def fit_or_load(name, model, Xtr, Ytr, retrain=False):
    path = Path("./models") / f"{name}.joblib"
    if (not retrain) and path.exists():
        print(f"[{name}] loaded from cache: {path}")
        return joblib.load(path), 0.0
    print(f"[{name}] training started ...")
    t0 = time.time()
    model.fit(Xtr, Ytr)
    t = time.time() - t0
    joblib.dump(model, path)
    print(f"[{name}] training done in {pretty_sec(t)}; saved -> {path}")
    return model, t

def eval_model(name, model, Xte, Yte, n_classes=10):
    t0 = time.time()
    y_pred = model.predict(Xte)
    infer_t = time.time() - t0
    metrics = {
        "model": name,
        "accuracy": accuracy_score(Yte, y_pred),
        "precision_macro": precision_score(Yte, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(Yte, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(Yte, y_pred, average="macro", zero_division=0),
    }
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(Xte)
        y_bin = label_binarize(Yte, classes=list(range(n_classes)))
        metrics["auc_macro"] = roc_auc_score(y_bin, proba, average="macro", multi_class="ovr")
    else:
        metrics["auc_macro"] = np.nan
    print(f"[{name}] inference done in {pretty_sec(infer_t)}")
    return metrics, y_pred, proba


# -------------------------
# Simple CNN (PyTorch)
# -------------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool  = nn.MaxPool2d(2,2)
        self.drop  = nn.Dropout(0.25)
        self.fc1   = nn.Linear(64*7*7, 128)
        self.fc2   = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x,1)
        x = F.relu(self.fc1(x))
        x = self.drop(x)
        x = self.fc2(x)
        return x

def train_cnn(train_ds, val_ds, epochs=5, batch_size=128, retrain=False, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path("./models/cnn.pt")
    model = SimpleCNN().to(device)
    if (not retrain) and model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("[CNN] loaded from cache:", model_path)
        return model, 0.0

    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()

    tr_hist, va_hist = [], []
    print("[CNN] training started ...")
    t0 = time.time()
    for ep in range(1, epochs+1):
        model.train(); tr_loss = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward(); opt.step()
            tr_loss += loss.item() * xb.size(0)

        model.eval(); va_loss = 0.0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = crit(logits, yb)
                va_loss += loss.item() * xb.size(0)

        tr_hist.append(tr_loss / len(tr_loader.dataset))
        va_hist.append(va_loss / len(va_loader.dataset))
        print(f"[CNN] Epoch {ep}/{epochs} - train {tr_hist[-1]:.4f} | val {va_hist[-1]:.4f}")

    t = time.time() - t0
    torch.save(model.state_dict(), model_path)
    print(f"[CNN] training done in {pretty_sec(t)}; saved -> {model_path}")

    fig = plt.figure(figsize=(6,4))
    ax = fig.add_subplot(111)
    ax.plot(range(1,epochs+1), tr_hist, label="train")
    ax.plot(range(1,epochs+1), va_hist, label="val")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("CNN Training Curves")
    ax.legend()
    plt.tight_layout()
    plt.savefig("./outputs_fashion_mnist/training_curves_cnn.png", dpi=200)
    plt.close()
    return model, t

def predict_cnn(model, ds, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    model.eval()
    all_logits, all_y = [], []
    t0 = time.time()
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            all_logits.append(logits.cpu().numpy())
            all_y.append(yb.numpy())
    infer_t = time.time() - t0
    logits = np.concatenate(all_logits, axis=0)
    y_true = np.concatenate(all_y, axis=0)
    y_proba = np.exp(logits - logits.max(axis=1, keepdims=True))
    y_proba = y_proba / (y_proba.sum(axis=1, keepdims=True) + 1e-12)
    y_pred = y_proba.argmax(axis=1)
    print(f"[CNN] inference done in {pretty_sec(infer_t)}")
    return y_true, y_pred, y_proba


# -------------------------
# Main
# -------------------------
def main(args):
    set_seed(42)
    ensure_dirs()

    # Data
    train_ds, test_ds = load_fashion_mnist()
    plot_samples_grid(train_ds, "./outputs_fashion_mnist/samples_grid.png")

    X_tr_full, y_tr_full = to_numpy_flatten(train_ds)
    X_te, y_te = to_numpy_flatten(test_ds)

    # For CNN: make small val split
    idx = np.arange(len(train_ds))
    tr_idx, va_idx = train_test_split(idx, test_size=0.1, random_state=42, stratify=y_tr_full)
    train_ds_cnn = Subset(train_ds, tr_idx.tolist())
    val_ds_cnn   = Subset(train_ds, va_idx.tolist())

    # --------- sklearn models (2) ---------
    models = get_models_3()
    results = []
    proba_for_roc = {}   # model_name -> y_proba (for micro-ROC)
    best = {"name": None, "f1": -1, "pred": None, "is_cnn": False}

    # LogisticRegression & RandomForest
    for name, model in models.items():
        mdl, train_t = fit_or_load(name, model, X_tr_full, y_tr_full, retrain=args.retrain)
        metrics, y_pred, proba = eval_model(name, mdl, X_te, y_te, n_classes=10)
        metrics["train_time"] = train_t
        results.append(metrics)
        if proba is not None:
            proba_for_roc[name] = proba
        if metrics["f1_macro"] > best["f1"]:
            best.update(name=name, f1=metrics["f1_macro"], pred=y_pred, is_cnn=False)

    # --------- CNN ---------
    cnn, train_t = train_cnn(train_ds_cnn, val_ds_cnn, epochs=args.epochs, retrain=args.retrain)
    y_true_cnn, y_pred_cnn, y_proba_cnn = predict_cnn(cnn, test_ds)
    metrics_cnn = {
        "model":"CNN",
        "accuracy": accuracy_score(y_true_cnn, y_pred_cnn),
        "precision_macro": precision_score(y_true_cnn, y_pred_cnn, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true_cnn, y_pred_cnn, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true_cnn, y_pred_cnn, average="macro", zero_division=0),
        "auc_macro": roc_auc_score(label_binarize(y_true_cnn, classes=list(range(10))),
                                   y_proba_cnn, average="macro", multi_class="ovr"),
        "train_time": train_t
    }
    results.append(metrics_cnn)
    proba_for_roc["CNN"] = y_proba_cnn
    if metrics_cnn["f1_macro"] > best["f1"]:
        best.update(name="CNN", f1=metrics_cnn["f1_macro"], pred=y_pred_cnn, is_cnn=True)

    # --------- exports ---------
    df = pd.DataFrame(results).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    df.to_csv("./outputs_fashion_mnist/metrics_summary.csv", index=False)

    labels = class_names()
    if best["is_cnn"]:
        y_true_best = y_true_cnn
        x_imgs_best = test_ds.data.numpy().astype(np.float32)/255.0
    else:
        y_true_best = y_te
        x_imgs_best = X_te.reshape(-1,28,28)

    cm = confusion_matrix(y_true_best, best["pred"], labels=list(range(10)))
    plot_confusion_matrix(cm, labels, "./outputs_fashion_mnist/confusion_matrix_best.png")

    # New: micro-averaged ROC per model (3 curves with legend)
    plot_micro_roc_by_model(
        y_true=y_true_best if best["is_cnn"] else y_te,
        proba_dict=proba_for_roc,
        outpath="./outputs_fashion_mnist/roc_models.png",
        n_classes=10
    )

    plot_bar_metrics(df, "./outputs_fashion_mnist/bar_metrics.png")

    # Misclassified examples (from best)
    mis_idx = np.where(y_true_best != best["pred"])[0][:24]
    if len(mis_idx) > 0:
        rows = int(np.ceil(len(mis_idx)/6))
        plt.figure(figsize=(6*1.2, rows*1.2))
        for i, idx in enumerate(mis_idx):
            plt.subplot(rows, 6, i+1)
            plt.imshow(x_imgs_best[idx], cmap='gray')
            plt.title(f"T:{y_true_best[idx]} P:{best['pred'][idx]}", fontsize=8)
            plt.axis('off')
        plt.tight_layout()
        plt.savefig("./outputs_fashion_mnist/misclassified_examples.png", dpi=200)
        plt.close()

    print("== DONE ==")
    print(df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true", help="force retrain all models")
    parser.add_argument("--epochs", type=int, default=5, help="CNN training epochs")
    args = parser.parse_args()
    main(args)
