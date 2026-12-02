"""Metrics, confusion matrices and all visualisations."""
import os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)


def _slug(s):
    return s.lower().replace(" ", "_").replace("(", "").replace(")", "")


def evaluate_all(models, train_times, X_test, y_test, out_dir):
    rows, preds = [], {}
    for name, m in models.items():
        t0 = time.perf_counter()
        yp = m.predict(X_test)
        pt = time.perf_counter() - t0
        preds[name] = yp
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, yp),
            "Precision": precision_score(y_test, yp, average="macro", zero_division=0),
            "Recall": recall_score(y_test, yp, average="macro", zero_division=0),
            "F1-Score": f1_score(y_test, yp, average="macro", zero_division=0),
            "Training Time (s)": train_times[name],
            "Prediction Time (s)": pt,
        })
        np.savetxt(os.path.join(out_dir, f"confusion_matrix_{_slug(name)}.csv"),
                   confusion_matrix(y_test, yp), fmt="%d", delimiter=",")
        with open(os.path.join(out_dir, f"classification_report_{_slug(name)}.txt"), "w") as f:
            f.write(classification_report(y_test, yp, digits=4))
    df = pd.DataFrame(rows).sort_values(["Accuracy", "F1-Score"], ascending=False).reset_index(drop=True)
    df.to_csv(os.path.join(out_dir, "results.csv"), index=False)
    return df, preds


def plot_samples(digits, out_dir):
    fig, axes = plt.subplots(4, 10, figsize=(12, 5.2))
    for ax, img, lab in zip(axes.ravel(), digits.images, digits.target):
        ax.imshow(img, cmap="gray_r"); ax.set_title(str(lab), fontsize=9); ax.axis("off")
    fig.suptitle("Sample Handwritten Digit Images (8×8)")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "sample_digits.png"), dpi=150); plt.close(fig)


def plot_class_distribution(df, out_dir):
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = df["label"].value_counts().sort_index()
    sns.barplot(x=counts.index, y=counts.values, color="#4C78A8", ax=ax)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 1, str(v), ha="center", fontsize=9)
    ax.set_xlabel("Digit Class"); ax.set_ylabel("Number of Samples"); ax.set_title("Class Distribution")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "class_distribution.png"), dpi=150); plt.close(fig)


def plot_accuracy_comparison(res, out_dir):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=res, y="Model", x="Accuracy", color="#4C78A8", ax=ax)
    for i, v in enumerate(res["Accuracy"]):
        ax.text(v + 0.002, i, f"{v*100:.2f}%", va="center", fontsize=9)
    ax.set_xlim(max(0.0, res["Accuracy"].min() - 0.05), 1.03)
    ax.set_title("Model Accuracy Comparison"); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "accuracy_comparison.png"), dpi=150); plt.close(fig)


def plot_metrics_and_times(res, out_dir):
    m = res.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-Score"])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.barplot(data=m, x="Model", y="value", hue="variable", ax=ax)
    ax.set_ylim(max(0.0, m["value"].min() - 0.05), 1.02); ax.set_ylabel("Score")
    ax.set_title("Accuracy, Precision, Recall and F1-score (macro)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right"); ax.legend(title="")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "metrics_comparison.png"), dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.barplot(data=res, y="Model", x="Training Time (s)", color="#F58518", ax=axes[0]); axes[0].set_title("Training Time")
    sns.barplot(data=res, y="Model", x="Prediction Time (s)", color="#54A24B", ax=axes[1]); axes[1].set_title("Prediction Time")
    axes[1].set_ylabel(""); axes[1].set_yticklabels([])
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "time_comparison.png"), dpi=150); plt.close(fig)


def plot_confusion_matrices(preds, y_test, out_dir):
    for name, yp in preds.items():
        cm = confusion_matrix(y_test, yp)
        fig, ax = plt.subplots(figsize=(5.6, 4.8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion Matrix – {name}")
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"cm_{_slug(name)}.png"), dpi=150); plt.close(fig)


def plot_actual_vs_predicted(best_name, yp, y_test, X_test_raw, out_dir):
    wrong = np.where(yp != y_test)[0]; right = np.where(yp == y_test)[0]
    idx = list(right[:20 - min(len(wrong), 8)]) + list(wrong[:8])
    fig, axes = plt.subplots(2, 10, figsize=(12, 3.4))
    for ax in axes.ravel(): ax.axis("off")
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(X_test_raw[i].reshape(8, 8), cmap="gray_r")
        ok = yp[i] == y_test[i]
        ax.set_title(f"A:{y_test[i]} P:{yp[i]}", fontsize=9, color="green" if ok else "red")
    fig.suptitle(f"Actual (A) vs Predicted (P) – {best_name}  (green = correct, red = misclassified)")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "actual_vs_predicted.png"), dpi=150); plt.close(fig)
    n = min(len(y_test), 25)
    pd.DataFrame({"Actual": y_test[:n], "Predicted": yp[:n]}).to_csv(
        os.path.join(out_dir, "actual_vs_predicted.csv"), index=False)
