"""Run the full pipeline: load -> preprocess -> train -> evaluate -> visualise -> save."""
import os, sys, json
import joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import preprocessing as pp, training as tr, evaluation as ev

BASE = os.path.dirname(os.path.abspath(__file__))
OUT, MOD, DAT = (os.path.join(BASE, d) for d in ("outputs", "models", "dataset"))


def main():
    for d in (OUT, MOD, DAT): os.makedirs(d, exist_ok=True)
    digits, df = pp.load_data()
    df.to_csv(os.path.join(DAT, "digits_dataset.csv"), index=False)
    info = pp.inspect_data(df, OUT)
    print("Dataset info:", json.dumps(info, indent=1))
    Xtr, Xte, ytr, yte, scaler, Xtr_raw, Xte_raw = pp.split_and_scale(df)
    print(f"Train: {Xtr.shape}, Test: {Xte.shape}")

    models, times = tr.train_all(Xtr, ytr)
    res, preds = ev.evaluate_all(models, times, Xte, yte, OUT)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    ev.plot_samples(digits, OUT); ev.plot_class_distribution(df, OUT)
    ev.plot_accuracy_comparison(res, OUT); ev.plot_metrics_and_times(res, OUT)
    ev.plot_confusion_matrices(preds, yte, OUT)
    best = res.iloc[0]["Model"]
    ev.plot_actual_vs_predicted(best, preds[best], yte, Xte_raw, OUT)

    for name, m in models.items():
        joblib.dump(m, os.path.join(MOD, f"{ev._slug(name)}.joblib"))
    joblib.dump(models[best], os.path.join(MOD, "best_model.joblib"))
    joblib.dump(scaler, os.path.join(MOD, "scaler.joblib"))
    json.dump({"best_model": best, "accuracy": float(res.iloc[0]["Accuracy"])},
              open(os.path.join(OUT, "best_model.json"), "w"), indent=2)
    print(f"\nBest model: {best}  (accuracy = {res.iloc[0]['Accuracy']:.4f}) -> saved to models/best_model.joblib")


if __name__ == "__main__":
    main()
