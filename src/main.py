import os
import sys
import pandas as pd
import yaml

# Add project root to path to ensure proper imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.logger import StructuredLogger
from src.utils.vlm_client import VLMClient
from src.utils.csv_reader import load_claims_and_history
from src.utils.mock_generator import create_all_mock_data
from src.agents.claim_extractor import ClaimExtractorAgent
from src.agents.image_analyzer import ImageAnalyzerAgent
from src.agents.evidence_evaluator import EvidenceEvaluatorAgent
from src.agents.risk_analyzer import RiskAnalyzerAgent
from src.agents.verdict_generator import VerdictGeneratorAgent

def run_pipeline():
    # 1. Load config
    config_path = "config.yaml"
    config = {}
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

    pipeline_conf = config.get("pipeline", {})
    data_dir = pipeline_conf.get("data_dir", "data")
    output_file = pipeline_conf.get("output_file", "output/output.csv")
    log_file = pipeline_conf.get("log_file", "logs/log.txt")
    auto_mock = pipeline_conf.get("auto_generate_mock_data", True)

    eval_conf = config.get("evaluation", {})
    test_path = eval_conf.get("test_file", "data/test.csv")
    history_path = eval_conf.get("user_history_file", "data/user_history.csv")

    # 2. Setup Logger
    logger = StructuredLogger(log_file_path=log_file)
    logger.log_info("Initializing Claim Verification Pipeline.")

    # 3. Handle Auto Mock Generation if data is missing
    if auto_mock:
        if not os.path.exists(test_path) or not os.path.exists(history_path):
            logger.log_info("Datasets not found. Running mock data generator.")
            create_all_mock_data(data_dir)

    # Verify files now exist
    if not os.path.exists(test_path):
        logger.log_error(f"Test data file not found: {test_path}")
        sys.exit(1)

    # 4. Instantiate VLM client and Agents
    client = VLMClient(config_path=config_path)
    
    claim_extractor = ClaimExtractorAgent(client, logger)
    image_analyzer = ImageAnalyzerAgent(client, logger)
    evidence_evaluator = EvidenceEvaluatorAgent(logger)
    risk_analyzer = RiskAnalyzerAgent(logger)
    verdict_generator = VerdictGeneratorAgent(client, logger)

    # 5. Load and process claims
    logger.log_info(f"Loading claims from {test_path} and history from {history_path}")
    records = load_claims_and_history(
        claims_path=test_path,
        history_path=history_path,
        images_dir=os.path.join(data_dir, "images")
    )
    logger.log_info(f"Loaded {len(records)} claim records for processing.")

    results = []
    
    for i, record in enumerate(records):
        claim_id = record["claim_id"]
        logger.log_info(f"--- Processing Claim {i+1}/{len(records)} (ID: {claim_id}) ---", claim_id)
        
        try:
            # Step A: Extract claim details from conversation text
            claim_details = claim_extractor.extract_claim(record["conversation"], claim_id)
            
            # Step B: Analyze images
            image_summary = image_analyzer.analyze_images(record["image_paths"], claim_id)
            
            # Step C: Evaluate evidence match and sufficiency
            evidence_eval = evidence_evaluator.evaluate_evidence(claim_details, image_summary, claim_id)
            
            # Step D: Analyze risk flags
            risk_details = risk_analyzer.analyze_risks(
                claim=claim_details,
                image_summary=image_summary,
                image_paths=record["image_paths"],
                user_history=record["user_history"],
                claim_id=claim_id
            )
            
            # Step E: Generate final verdict
            final_verdict = verdict_generator.generate_verdict(
                claim=claim_details,
                image_summary=image_summary,
                evidence_eval=evidence_eval,
                risk=risk_details,
                image_filenames=record["image_names"],
                claim_id=claim_id
            )
            
            # Save predictions. We merge the raw input columns with our new predictions
            output_row = record["raw_row"].copy()
            
            # Standard prediction outputs
            output_row["verdict"] = final_verdict.verdict.value
            output_row["severity"] = final_verdict.severity.value
            output_row["justification"] = final_verdict.justification
            output_row["supporting_images"] = ", ".join(final_verdict.supporting_images)
            output_row["confidence_score"] = final_verdict.confidence_score
            
            # Auxiliary risk flags for completeness
            output_row["image_quality_risk"] = int(risk_details.image_quality_risk)
            output_row["object_mismatch"] = int(risk_details.object_mismatch)
            output_row["authenticity_risk"] = int(risk_details.authenticity_risk)
            output_row["history_risk"] = int(risk_details.history_risk)
            
            results.append(output_row)
            logger.log_info(f"Claim {claim_id} processed successfully. Verdict: {final_verdict.verdict.value}.", claim_id)
            
        except Exception as e:
            logger.log_error(f"Failed to process claim {claim_id}: {e}", claim_id, str(e))
            # Append a fallback row to prevent failure of subsequent rows
            fallback_row = record["raw_row"].copy()
            fallback_row["verdict"] = "INSUFFICIENT"
            fallback_row["severity"] = "NONE"
            fallback_row["justification"] = f"Pipeline execution failed: {e}"
            fallback_row["supporting_images"] = ""
            fallback_row["confidence_score"] = 0.0
            fallback_row["image_quality_risk"] = 1
            fallback_row["object_mismatch"] = 0
            fallback_row["authenticity_risk"] = 0
            fallback_row["history_risk"] = 0
            results.append(fallback_row)

    # 6. Save results to output/output.csv
    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_file, index=False)
    logger.log_info(f"Pipeline execution completed. Results saved to {output_file}")
    print(f"Pipeline completed successfully. Output written to: {output_file}")

if __name__ == "__main__":
    run_pipeline()
