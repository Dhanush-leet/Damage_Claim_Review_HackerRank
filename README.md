# Multimodal Damage Claim Verification System

A production-grade, multi-agent AI system designed to automatically review and verify insurance-style damage claims. The system parses conversation histories, validates uploaded claim photos using Vision-Language Models (VLMs), evaluates evidence matching, calculates user risk, and renders a final structured verdict.

---

## Architecture

The system coordinates five specialized agents in a pipeline:

```
Claim CSV
   │
   ▼
ClaimExtractorAgent (Text parser)
   │
   ▼
ImageAnalyzerAgent (VLM vision analysis)
   │
   ▼
EvidenceEvaluatorAgent (Sufficiency & Match checker)
   │
   ▼
RiskAnalyzerAgent (Risk flag builder)
   │
   ▼
VerdictGeneratorAgent (Verdict consolidator)
   │
   ▼
output/output.csv
```

1. **ClaimExtractorAgent**: Parses conversation transcripts using an LLM to extract target object types, claimed damages, specific parts, and factual customer assertions.
2. **ImageAnalyzerAgent**: Uses VLM (Gemini, GPT-4o, or Qwen-2.5-VL) to visually evaluate claim images for object types, visible issues, damaged parts, damage severity, and image quality issues (blurry, dark, cropped, glare).
3. **EvidenceEvaluatorAgent**: Combines extracted claim assertions with image analysis findings. Uses strict object-specific verification rules to determine if the claim is `SUPPORTED`, `CONTRADICTED`, or `INSUFFICIENT`.
4. **RiskAnalyzerAgent**: Conducts comprehensive risk analysis:
   - **Quality Risk**: blurry, dark, cropped images.
   - **Mismatch Risk**: visual object contradicts claim.
   - **Authenticity Risk**: checks EXIF tags for software modifications and checks MD5 hash signatures to prevent duplicate image reuse.
   - **History Risk**: flags policyholders with suspicious claim counts or fraud histories.
5. **VerdictGeneratorAgent**: Synthesizes the full agent state, executes safety rules (like overriding mismatched objects to `CONTRADICTED` or bad quality to `INSUFFICIENT`), and formats the final prediction payload.

---

## Directory Structure

```text
damage-claim-review/
│
├── config.yaml              # Provider and model config
├── requirements.txt         # Package dependencies
├── README.md                # System documentation
│
├── data/                    # Claim datasets and images
│   ├── train.csv            # Labeled claims for validation
│   ├── test.csv             # Target claims
│   ├── user_history.csv     # Claims history
│   └── images/              # Local claim images
│
├── logs/
│   └── log.txt              # Detailed agent logs
│
├── output/
│   └── output.csv           # Pipeline predictions
│
└── src/
    ├── main.py              # Main pipeline runner
    ├── agents/              # Multi-agent implementations
    │   ├── claim_extractor.py
    │   ├── image_analyzer.py
    │   ├── evidence_evaluator.py
    │   ├── risk_analyzer.py
    │   └── verdict_generator.py
    ├── models/              # Pydantic schemas and enums
    │   ├── enums.py
    │   └── schemas.py
    ├── prompts/             # Agent instructions & prompt templates
    │   ├── claim_prompt.py
    │   ├── image_prompt.py
    │   └── verdict_prompt.py
    ├── utils/               # Utilities & loaders
    │   ├── csv_reader.py
    │   ├── image_loader.py
    │   ├── logger.py
    │   ├── mock_generator.py
    │   └── vlm_client.py
    └── evaluation/          # Benchmark and metrics script
        ├── metrics.py
        ├── compare_predictions.py
        └── run_eval.py
```

---

## Installation & Setup

1. **Prerequisites**: Python 3.11+ is recommended.
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **API Keys Configuration**:
   Configure your keys inside `config.yaml` or as system environment variables:
   - For Gemini: Set `GEMINI_API_KEY`
   - For OpenAI: Set `OPENAI_API_KEY`
   - For Qwen: Set `QWEN_API_KEY`

4. **Configuring Provider**:
   Change the `vlm.provider` parameter in `config.yaml` (options: `gemini`, `openai`, `qwen`, `mock`).

---

## Execution

### Run Main Pipeline
To execute the pipeline and write verdicts to `output/output.csv`:
```bash
python src/main.py
```

If dataset files or images are missing, the system will **automatically generate high-quality mock data** in the `data/` directory.

### Run Model Evaluation
To evaluate system performance against labeled training records and inspect precision, recall, and F1 metrics:
```bash
python src/evaluation/run_eval.py
```
This runs predictions on `data/train.csv` and prints a detailed performance report comparing predictions with ground truth.

### Run Web Dashboard Console
To run the local web server and visualize the claim reviews, visual evidence, metrics, and logs in real time:
```bash
python src/app.py
```
Once started, open your web browser and navigate to:
[http://localhost:8000](http://localhost:8000)
