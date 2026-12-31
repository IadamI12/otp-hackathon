"""Train a 2-class LightGBM difficulty classifier.

Two data sources are supported via --dataset:

  supralabs  (default)  SupraLabs/Prompt-Routing-Dataset  (992 rows, MIT)
                        label from complexity_score (LLM-assigned, 1-5):
                            1-2 -> low (0),  3-5 -> high (1)

  apps                  codeparrot/apps  (train split, 5000 rows, MIT)
                        label from difficulty (human-expert tier):
                            introductory          -> low (0)
                            interview, competition -> high (1)

Pipeline is identical for both (cheap features + bge-small embedding +
binary LightGBM), so AUC is directly comparable across datasets.

The "uncertain / cascade" zone is NOT a trained class; at runtime it is the
band where predicted P(high) sits near 0.5 (see UNCERTAIN_BAND).

Output: classifier.txt next to this script (override with --out).

Run:
    pip install -r requirements.txt
    python train.py --dataset supralabs
    python train.py --dataset apps --out classifier_apps.txt
"""
import argparse
import os

import lightgbm as lgb
import numpy as np
from datasets import load_dataset
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

from features import (
    CHEAP_FEATURE_NAMES,
    FEATURE_NAMES,
    cheap_features,
    embed_prompts,
)

LABELS = ["low", "high"]
DEFAULT_OUT = os.path.join(os.path.dirname(__file__), "classifier.txt")

# At runtime, predicted P(high) inside this band is treated as "uncertain"
UNCERTAIN_BAND = (0.4, 0.6)


# flags is a list of (coding_task, math_task, requires_reasoning) per row;
# datasets without those booleans pass (False, False, False).


def load_supralabs():
    ds = load_dataset("SupraLabs/Prompt-Routing-Dataset", split="train")
    prompts, labels, flags = [], [], []
    for ex in ds:
        prompts.append(ex["prompt"] or "")
        labels.append(0 if int(ex["complexity_score"]) <= 2 else 1)
        flags.append(
            (
                bool(ex.get("coding_task", False)),
                bool(ex.get("math_task", False)),
                bool(ex.get("requires_reasoning", False)),
            )
        )
    return prompts, labels, flags


def load_apps():
    ds = load_dataset("4gate/codeparrot_apps", split="train")
    tier_to_label = {"introductory": 0, "interview": 1, "competition": 1}
    prompts, labels, flags = [], [], []
    skipped = 0
    for ex in ds:
        tier = (ex.get("difficulty") or "").strip().lower()
        if tier not in tier_to_label:
            skipped += 1
            continue
        prompts.append(ex["question"] or "")
        labels.append(tier_to_label[tier])
        # APPS has no coding/math/reasoning booleans; every row is a coding task.
        flags.append((True, False, False))
    if skipped:
        print(f"  skipped {skipped} rows with unknown difficulty")
    return prompts, labels, flags


LOADERS = {"supralabs": load_supralabs, "apps": load_apps}


def build_xy(dataset: str):
    print(f"Loading dataset '{dataset}' ...")
    prompts, labels, flags = LOADERS[dataset]()
    print(f"  {len(prompts)} usable rows")

    cheap_rows = []
    for prompt, (ct, mt, rr) in zip(prompts, flags):
        feat = cheap_features(
            prompt, coding_task=ct, math_task=mt, requires_reasoning=rr
        )
        cheap_rows.append([feat[name] for name in CHEAP_FEATURE_NAMES])
    cheap_arr = np.array(cheap_rows, dtype="float32")

    print("Computing embeddings (bge-small) ...")
    emb_arr = np.asarray(embed_prompts(prompts), dtype="float32")  #Embeddingek számítása, amiket majd a döntési fa használni fog a pontosabb döntés érdekében
    print(f"  embeddings shape: {emb_arr.shape}")

    X = np.hstack([cheap_arr, emb_arr])
    y = np.array(labels, dtype="int32")
    assert X.shape[1] == len(FEATURE_NAMES), (X.shape[1], len(FEATURE_NAMES))
    return X, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(LOADERS), default="supralabs")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=400)
    args = parser.parse_args()

    X, y = build_xy(args.dataset)

    print("\nClass distribution (0=low, 1=high):")
    print(f"  low:  {int((y == 0).sum())}")
    print(f"  high: {int((y == 1).sum())}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=args.n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=args.seed,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        feature_name=FEATURE_NAMES,
        callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)],
    )

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]  # P(high)

    print(f"\n=== Evaluation ({args.dataset}, held-out test set) ===")
    print(classification_report(y_test, y_pred, target_names=LABELS, zero_division=0))
    print("Confusion matrix (rows=true, cols=pred), order low/high:")
    print(confusion_matrix(y_test, y_pred))
    print(f"\nROC-AUC: {roc_auc_score(y_test, y_proba):.3f}")

    n_uncertain = int(((y_proba >= UNCERTAIN_BAND[0]) & (y_proba <= UNCERTAIN_BAND[1])).sum())
    print(
        f"Uncertain band P(high) in [{UNCERTAIN_BAND[0]}, {UNCERTAIN_BAND[1]}]: "
        f"{n_uncertain}/{len(y_proba)} test rows ({n_uncertain / len(y_proba):.0%})"
    )

    gains = dict(zip(FEATURE_NAMES, model.booster_.feature_importance(importance_type="gain")))
    cheap_gain = sum(gains[n] for n in CHEAP_FEATURE_NAMES)
    emb_gain = sum(v for k, v in gains.items() if k.startswith("emb_"))
    print("\nFeature importance (gain) -- cheap features:")
    for name in sorted(CHEAP_FEATURE_NAMES, key=lambda n: gains[n], reverse=True):
        print(f"  {name:20s} {gains[name]:10.1f}")
    print(f"\n  cheap features total gain: {cheap_gain:10.1f}")
    print(f"  embedding  total gain:     {emb_gain:10.1f}")

    model.booster_.save_model(args.out)
    print(f"\nSaved model to {args.out}")


if __name__ == "__main__":
    main()
