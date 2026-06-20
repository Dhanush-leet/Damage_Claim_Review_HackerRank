import os
import sys
import pandas as pd

# Add root folder to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

def compare_predictions_to_truth(predictions_csv: str, ground_truth_csv: str):
    """
    Compares the generated predictions with ground truth.
    """
    if not os.path.exists(predictions_csv):
        print(f"Error: Predictions file not found at {predictions_csv}")
        return
    if not os.path.exists(ground_truth_csv):
        print(f"Error: Ground truth file not found at {ground_truth_csv}")
        return

    pred_df = pd.read_csv(predictions_csv)
    truth_df = pd.read_csv(ground_truth_csv)

    # Resolve column mappings for prediction
    from src.utils.csv_reader import heuristic_column_mapping
    pred_col_map = heuristic_column_mapping(pred_df.columns.tolist())
    truth_col_map = heuristic_column_mapping(truth_df.columns.tolist())

    pred_id_col = pred_col_map.get('claim_id')
    truth_id_col = truth_col_map.get('claim_id')

    # Find the ground truth labels. We look for columns containing "label"
    truth_verdict_col = next((c for c in truth_df.columns if "verdict" in c.lower() and "label" in c.lower()), None)
    truth_severity_col = next((c for c in truth_df.columns if "severity" in c.lower() and "label" in c.lower()), None)

    # Fallback to standard names if no explicit "label_" column exists
    if not truth_verdict_col:
        truth_verdict_col = next((c for c in truth_df.columns if "verdict" in c.lower()), None)
    if not truth_severity_col:
        truth_severity_col = next((c for c in truth_df.columns if "severity" in c.lower()), None)

    if not truth_verdict_col or not truth_severity_col:
        print("Error: Ground truth labels (verdict / severity) could not be identified in the ground truth file.")
        print(f"Available columns: {truth_df.columns.tolist()}")
        return

    # Check prediction columns
    pred_verdict_col = "verdict"
    pred_severity_col = "severity"

    # Merge on ID
    pred_df[pred_id_col] = pred_df[pred_id_col].astype(str).str.strip()
    truth_df[truth_id_col] = truth_df[truth_id_col].astype(str).str.strip()

    merged = pd.merge(
        pred_df[[pred_id_col, pred_verdict_col, pred_severity_col, "justification"]],
        truth_df[[truth_id_col, truth_verdict_col, truth_severity_col]],
        left_on=pred_id_col,
        right_on=truth_id_col,
        suffixes=("_pred", "_true")
    )

    print("\n" + "="*80)
    print(" CLAIM PREDICTION COMPARISON TABLE")
    print("="*80)
    print(f"{'Claim ID':<15} | {'Verdict (True)':<15} | {'Verdict (Pred)':<15} | {'Match?':<6} | {'Severity Match?':<15}")
    print("-"*80)

    verdict_mismatches = 0
    severity_mismatches = 0

    for _, row in merged.iterrows():
        cid = row[pred_id_col]
        v_true = str(row[truth_verdict_col]).upper().strip()
        v_pred = str(row[pred_verdict_col]).upper().strip()
        s_true = str(row[truth_severity_col]).upper().strip()
        s_pred = str(row[pred_severity_col]).upper().strip()

        v_match = "YES" if v_true == v_pred else "NO"
        s_match = "YES" if s_true == s_pred else "NO"

        if v_match == "NO":
            verdict_mismatches += 1
        if s_match == "NO":
            severity_mismatches += 1

        print(f"{cid:<15} | {v_true:<15} | {v_pred:<15} | {v_match:<6} | {s_match:<15}")

    print("="*80)
    print(f"Total Rows Evaluated: {len(merged)}")
    print(f"Verdict Mismatches:  {verdict_mismatches}")
    print(f"Severity Mismatches: {severity_mismatches}")
    print("="*80 + "\n")

if __name__ == "__main__":
    compare_predictions_to_truth(
        predictions_csv="output/output.csv",
        ground_truth_csv="data/train.csv"
    )
