import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import accuracy, auc, confusion, evaluate, log_loss, roc_curve
from models import LogisticRegression, NeuralNet
from preprocess import StandardScaler, impute_from_training, prepare_data

CSV = sys.argv[1] if len(sys.argv) > 1 else "data/high_diamond_ranked_10min.csv"
for folder in ("figures", "results", "model"):
    os.makedirs(folder, exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"figures/{name}", dpi=150)
    plt.close(fig)
    print(f"  saved figures/{name}")


# k-fold cross-validation (mean and std of validation log loss)
def stratified_folds(y, k=5, seed=0):
    """Create deterministic folds while preserving class proportions."""
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for cls in np.unique(y):
        indices = rng.permutation(np.flatnonzero(y == cls))
        for fold_id, chunk in enumerate(np.array_split(indices, k)):
            folds[fold_id].extend(chunk.tolist())
    return [np.asarray(rng.permutation(fold), dtype=int) for fold in folds]


def cv_loss(make, X, y, k=5):
    """Cross-validation with stratified folds and fold-specific preprocessing."""
    folds = stratified_folds(y, k=k, seed=0)
    losses = []
    for i in range(k):
        va_idx = folds[i]
        tr_idx = np.concatenate([fold for j, fold in enumerate(folds) if j != i])
        Xtr, Xva = impute_from_training(X[tr_idx], X[va_idx])
        scaler = StandardScaler().fit(Xtr)
        Xtr, Xva = scaler.transform(Xtr), scaler.transform(Xva)
        m = make().fit(Xtr, y[tr_idx])
        losses.append(log_loss(y[va_idx], m.predict_proba(Xva)))
    return np.mean(losses), np.std(losses)


# grid search over hyperparameters using cross-validation
def grid_search(title, grid, make, X, y):
    rows = []
    for params in grid:
        mean, std = cv_loss(lambda: make(**params), X, y)
        rows.append({**params, "cv_log_loss": mean, "std": std})
    table = pd.DataFrame(rows).sort_values("cv_log_loss")
    print(f"\n{title} (5-fold CV, lower is better)")
    print(table.round(4).to_string(index=False))
    return table.iloc[0].to_dict()


# permutation importance: accuracy drop when one feature is shuffled
def perm_importance(model, X, y, repeats=5):
    rng = np.random.default_rng(0)
    base = accuracy(y, (model.predict_proba(X) >= 0.5).astype(float))
    out = []
    for j in range(X.shape[1]):
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - accuracy(y, (model.predict_proba(Xp) >= 0.5).astype(float)))
        out.append(np.mean(drops))
    return np.array(out)


def acc_of(model, X, y):
    return accuracy(y, (model.predict_proba(X) >= 0.5).astype(float))


def main():
    d = prepare_data(CSV)
    Xtr, ytr, Xva, yva, Xte, yte = (d[k] for k in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"))
    names = d["names"]
    Xtr_cv = d["X_train_cv"]

    # 1. Tune using raw training rows. Each CV fold fits its own imputer/scaler.
    best_lr = grid_search("Logistic regression", [{"l2": v} for v in (0, 0.001, 0.01, 0.1, 1.0)],
                          lambda **p: LogisticRegression(**p), Xtr_cv, ytr)
    nn_grid = [{"hidden": h, "l2": v} for h in (4, 16, 64) for v in (0, 0.001, 0.01, 0.1)]
    best_nn = grid_search("Neural network", nn_grid,
                          lambda **p: NeuralNet(epochs=25, **p), Xtr_cv, ytr)
    lr_l2, nn_h, nn_l2 = best_lr["l2"], int(best_nn["hidden"]), best_nn["l2"]
    print(f"\nChosen: logistic l2={lr_l2}, network hidden={nn_h}, l2={nn_l2}")

    # 2. final models (network uses early stopping on the validation set)
    lr = LogisticRegression(l2=lr_l2).fit(Xtr, ytr, Xva, yva)
    nn = NeuralNet(hidden=nn_h, l2=nn_l2, epochs=300, patience=15).fit(Xtr, ytr, Xva, yva)
    print(f"Network stopped after {len(nn.history['train_loss'])} epochs")

    # 3. test-set evaluation against two baselines
    gi = next(i for i, f in enumerate(names) if "GoldDiff" in f)
    zero = (0 - d["scaler"].mean_[gi]) / d["scaler"].std_[gi]
    rule = evaluate(yte, Xte[:, gi], thr=zero)
    rule["log_loss"] = np.nan
    results = pd.DataFrame({
        "Majority class": evaluate(yte, np.full(len(yte), ytr.mean())),
        "Gold-diff rule": rule,
        "Logistic regression": evaluate(yte, lr.predict_proba(Xte)),
        "Neural network": evaluate(yte, nn.predict_proba(Xte)),
    }).T
    print("\nTest-set results")
    print(results.round(4).to_string())
    results.round(4).to_csv("results/test_results.csv")

    # 4. ROC curves and confusion matrices
    fig, ax = plt.subplots(figsize=(5, 5))
    for label, score in (("Logistic regression", lr.predict_proba(Xte)),
                         ("Neural network", nn.predict_proba(Xte)),
                         ("Gold-diff rule", Xte[:, gi])):
        fpr, tpr = roc_curve(yte, score)
        ax.plot(fpr, tpr, label=f"{label} (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve (test set)")
    ax.legend(loc="lower right")
    save(fig, "06_roc_curve.png")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, (label, model) in zip(axes, (("Logistic regression", lr), ("Neural network", nn))):
        tn, fp, fn, tp = confusion(yte, (model.predict_proba(Xte) >= 0.5).astype(float))
        ax.imshow([[tn, fp], [fn, tp]], cmap="Blues")
        for (i, j), v in np.ndenumerate([[tn, fp], [fn, tp]]):
            ax.text(j, i, v, ha="center", va="center", fontsize=14)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred red", "Pred blue"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Actual red", "Actual blue"])
        ax.set_title(label)
    save(fig, "07_confusion_matrices.png")

    # 5. overfitting / underfitting: training curves for four settings
    under = NeuralNet(hidden=1, l2=0.3, epochs=100).fit(Xtr, ytr, Xva, yva)
    over = NeuralNet(hidden=128, l2=0.0, epochs=300).fit(Xtr, ytr, Xva, yva)
    runs = (("Logistic regression (tuned)", lr), ("Underfit: 1 unit, strong L2", under),
            ("Overfit: 128 units, no L2", over), ("Mitigated: tuned + early stopping", nn))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (label, m) in zip(axes.ravel(), runs):
        ax.plot(m.history["train_loss"], label="train")
        ax.plot(m.history["val_loss"], label="validation")
        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Log loss")
        ax.legend()
    save(fig, "08_loss_curves.png")
    v = over.history["val_loss"]
    print(f"\nOverfit network: best validation loss {min(v):.4f} at epoch {int(np.argmin(v)) + 1}, "
          f"final {v[-1]:.4f}; train loss {over.history['train_loss'][-1]:.4f}")
    print(f"Underfit network: train loss {under.history['train_loss'][-1]:.4f}, "
          f"validation loss {under.history['val_loss'][-1]:.4f}")

    # 6. learning curve: train / validation loss against training-set size
    rng = np.random.default_rng(1)
    sizes = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0)
    curves = {"Logistic regression": [], "Large network (64 units, no L2)": []}
    for frac in sizes:
        idx = rng.choice(len(ytr), int(frac * len(ytr)), replace=False)
        for label, m in (("Logistic regression", LogisticRegression(l2=0.0)),
                         ("Large network (64 units, no L2)", NeuralNet(hidden=64, l2=0.0, epochs=150))):
            m.fit(Xtr[idx], ytr[idx])
            curves[label].append((log_loss(ytr[idx], m.predict_proba(Xtr[idx])),
                                  log_loss(yva, m.predict_proba(Xva))))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (label, vals) in zip(axes, curves.items()):
        ax.plot([int(f * len(ytr)) for f in sizes], [t for t, _ in vals], "o-", label="train")
        ax.plot([int(f * len(ytr)) for f in sizes], [v for _, v in vals], "o-", label="validation")
        ax.set_xscale("log")
        ax.set_title(label)
        ax.set_xlabel("Training samples")
        ax.set_ylabel("Log loss")
        ax.legend()
    save(fig, "09_learning_curves.png")

    # 7. complexity sweeps: hidden units and L2 strength
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    sweeps = (("Hidden units", [1, 2, 4, 8, 16, 32, 64, 128], lambda v: NeuralNet(hidden=v, l2=0.0, epochs=150)),
              ("L2 strength (64 units)", [0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 3.0],
               lambda v: NeuralNet(hidden=64, l2=v, epochs=150)))
    for col, (label, values, make) in enumerate(sweeps):
        rows = []
        for v in values:
            m = make(v).fit(Xtr, ytr)
            rows.append((log_loss(ytr, m.predict_proba(Xtr)), log_loss(yva, m.predict_proba(Xva)),
                         acc_of(m, Xtr, ytr), acc_of(m, Xva, yva)))
        rows = np.array(rows)
        xs = values if col == 0 else range(len(values))
        for row, (title, a, b) in enumerate((("Log loss", 0, 1), ("Accuracy", 2, 3))):
            ax = axes[row, col]
            ax.plot(xs, rows[:, a], "o-", label="train")
            ax.plot(xs, rows[:, b], "o-", label="validation")
            ax.set_ylabel(title)
            ax.set_xlabel(label)
            ax.legend()
            if col == 0:
                ax.set_xscale("log", base=2)
            else:
                ax.set_xticks(list(xs))
                ax.set_xticklabels([str(v) for v in values], fontsize=8)
    save(fig, "10_complexity_sweeps.png")

    # 8. feature importance: logistic coefficients and network permutation importance
    # Use validation data for feature interpretation; keep the test set for
    # final, one-time performance evaluation.
    imp = perm_importance(nn, Xva, yva)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    o = np.argsort(np.abs(lr.w))
    axes[0].barh([names[i] for i in o], lr.w[o], color="#00798c")
    axes[0].set_title("Logistic coefficients (standardised)", fontsize=10)
    o = np.argsort(imp)
    axes[1].barh([names[i] for i in o], imp[o], color="#edae49")
    axes[1].set_title("Network permutation importance (validation)", fontsize=10)
    save(fig, "11_feature_importance.png")

    # 9. save weights and scaler for the demo app
    np.savez("model/weights.npz", lr_w=lr.w, lr_b=lr.b, W1=nn.W1, b1=nn.b1, W2=nn.W2, b2=nn.b2,
             names=np.asarray(names, dtype=str))
    d["scaler"].save("model/scaler.npz")
    print("\nSaved model/weights.npz and model/scaler.npz")


if __name__ == "__main__":
    main()
