import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def evaluate_strategy(
    strategy,
    test_data: dict[str, list[np.ndarray]],
    db_path: str,
) -> dict:
    """
    Runs strategy.identify on every test image and returns classification metrics.
    test_data: {name: [BGR face crops]}
    """
    y_true, y_pred = [], []
    known_labels = sorted(test_data.keys())

    for true_name, crops in test_data.items():
        for crop in crops:
            pred_name, _ = strategy.identify(crop, db_path)
            y_true.append(true_name)
            y_pred.append(pred_name)

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
        labels=known_labels,
    )

    return {
        "accuracy": round(accuracy * 100, 1),
        "precision": round(precision * 100, 1),
        "recall": round(recall * 100, 1),
        "f1": round(f1 * 100, 1),
    }
