import os
import sys
import pandas as pd
import yaml
import time

# Add root folder to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.logger import StructuredLogger
from src.utils.vlm_client import VLMClient
from src.utils.csv_reader import load_claims_and_history
from src.utils.mock_generator import create_all_mock_data
from src.agents.claim_extractor import ClaimExtractorAgent
from src.agents.image_analyzer import ImageAnalyzerAgent
from src.agents.evidence_evaluator import EvidenceEvaluatorAgent
from src.agents.risk_analyzer import RiskAnalyzerAgent
from src.agents.verdict_generator import VerdictGeneratorAgent
from src.evaluation.metrics import compute_classification_metrics, print_metrics_summary
from src.evaluation.compare_predictions import compare_predictions_to_truth

def run_evaluation():
    config_path = "config.yaml"
    config = {}
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

    pipeline_conf = config.get("pipeline", {})
    data_dir = pipeline_conf.get("data_dir", "data")
    log_file = pipeline_conf.get("log_file", "logs/log.txt")

    eval_conf = config.get("evaluation", {})
    train_path = eval_conf.get("train_file", "data/train.csv")
    history_path = eval_conf.get("user_history_file", "data/user_history.csv")

    logger = StructuredLogger(log_file_path=log_file)
    logger.log_info("Starting model evaluation on labeled training set.")

    # Ensure train data exists
    if not os.path.exists(train_path) or not os.path.exists(history_path):
        create_all_mock_data(data_dir)

    print(f"Loading training data from: {train_path}")
    records = load_claims_and_history(
        claims_path=train_path,
        history_path=history_path,
        images_dir=os.path.join(data_dir, "images")
    )

    client = VLMClient(config_path=config_path)
    claim_extractor = ClaimExtractorAgent(client, logger)
    image_analyzer = ImageAnalyzerAgent(client, logger)
    evidence_evaluator = EvidenceEvaluatorAgent(logger)
    risk_analyzer = RiskAnalyzerAgent(logger)
    verdict_generator = VerdictGeneratorAgent(client, logger)

    y_true_verdict = []
    y_pred_verdict = []
    y_true_severity = []
    y_pred_severity = []
    eval_rows = []

    start_time = time.time()

    for i, record in enumerate(records):
        claim_id = record["claim_id"]
        raw = record["raw_row"]
        
        # Identify true labels
        true_verdict = raw.get("label_verdict") or raw.get("verdict")
        true_severity = raw.get("label_severity") or raw.get("severity")
        
        if not true_verdict or not true_severity:
            # Skip if no label is present in this row
            continue
            
        y_true_verdict.append(str(true_verdict).upper().strip())
        y_true_severity.append(str(true_severity).upper().strip())

        print(f"Evaluating {i+1}/{len(records)}: Claim ID = {claim_id}")
        
        try:
            # Pipeline execution
            claim_details = claim_extractor.extract_claim(record["conversation"], claim_id)
            image_summary = image_analyzer.analyze_images(record["image_paths"], claim_id)
            evidence_eval = evidence_evaluator.evaluate_evidence(claim_details, image_summary, claim_id)
            risk_details = risk_analyzer.analyze_risks(
                claim=claim_details,
                image_summary=image_summary,
                image_paths=record["image_paths"],
                user_history=record["user_history"],
                claim_id=claim_id
            )
            final_verdict = verdict_generator.generate_verdict(
                claim=claim_details,
                image_summary=image_summary,
                evidence_eval=evidence_eval,
                risk=risk_details,
                image_filenames=record["image_names"],
                claim_id=claim_id
            )

            pred_verdict = final_verdict.verdict.value.upper()
            pred_severity = final_verdict.severity.value.upper()
            
            y_pred_verdict.append(pred_verdict)
            y_pred_severity.append(pred_severity)

            # Keep details
            eval_rows.append({
                "claim_id": claim_id,
                "verdict": pred_verdict,
                "severity": pred_severity,
                "justification": final_verdict.justification
            })
        except Exception as e:
            print(f"Error evaluating claim {claim_id}: {e}")
            y_pred_verdict.append("INSUFFICIENT")
            y_pred_severity.append("NONE")
            eval_rows.append({
                "claim_id": claim_id,
                "verdict": "INSUFFICIENT",
                "severity": "NONE",
                "justification": f"Pipeline failure: {e}"
            })

    total_latency = time.time() - start_time
    avg_latency = total_latency / len(records) if records else 0.0

    # Write evaluation predictions temporarily to compare
    eval_csv = "output/eval_predictions.csv"
    pd.DataFrame(eval_rows).to_csv(eval_csv, index=False)

    # Compute and Print Metrics
    verdict_metrics = compute_classification_metrics(y_true_verdict, y_pred_verdict)
    severity_metrics = compute_classification_metrics(y_true_severity, y_pred_severity)

    print("\n" + "#"*50)
    print(" SYSTEM PERFORMANCE EVALUATION")
    print("#"*50)
    print(f"Total Evaluation Time: {total_latency:.2f} seconds")
    print(f"Average Claim Latency: {avg_latency:.2f} seconds/claim")
    
    print_metrics_summary("CLAIM VERDICT", verdict_metrics)
    print_metrics_summary("CLAIM SEVERITY", severity_metrics)

    # Side-by-side comparison table
    compare_predictions_to_truth(
        predictions_csv=eval_csv,
        ground_truth_csv=train_path
    )

    # Clean up temp file
    if os.path.exists(eval_csv):
        os.remove(eval_csv)

if __name__ == "__main__":
    run_evaluation()
