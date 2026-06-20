from typing import List, Dict, Any

def compute_classification_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
    """
    Computes accuracy, precision, recall, and F1-score for multiclass classification.
    """
    if len(y_true) != len(y_pred) or not y_true:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "count": len(y_true)
        }

    unique_classes = sorted(list(set(y_true + y_pred)))
    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)

    # Calculate micro/macro averages manually
    # Macro metrics: average metrics per class
    class_metrics = {}
    for c in unique_classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        
        class_metrics[c] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": sum(1 for t in y_true if t == c)
        }

    macro_precision = sum(m["precision"] for m in class_metrics.values()) / len(unique_classes)
    macro_recall = sum(m["recall"] for m in class_metrics.values()) / len(unique_classes)
    macro_f1 = sum(m["f1"] for m in class_metrics.values()) / len(unique_classes)

    return {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "class_details": class_metrics,
        "count": len(y_true)
    }

def print_metrics_summary(title: str, metrics: Dict[str, Any]):
    """
    Pretty prints a summary of the computed metrics.
    """
    print(f"\n==========================================")
    print(f" METRICS SUMMARY: {title}")
    print(f"==========================================")
    print(f"Total Count: {metrics['count']}")
    print(f"Overall Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro Precision:  {metrics['macro_precision']:.4f}")
    print(f"Macro Recall:     {metrics['macro_recall']:.4f}")
    print(f"Macro F1-Score:   {metrics['macro_f1']:.4f}")
    print("\nClass Level Details:")
    for cls, detail in metrics["class_details"].items():
        print(f"  Class '{cls}':")
        print(f"    Precision: {detail['precision']:.4f}")
        print(f"    Recall:    {detail['recall']:.4f}")
        print(f"    F1-Score:  {detail['f1']:.4f}")
        print(f"    Support:   {detail['support']}")
    print(f"==========================================\n")
