import json
import re
from typing import List, Optional
from src.utils.vlm_client import VLMClient
from src.utils.logger import StructuredLogger
from src.models.schemas import ClaimExtraction, ImageAnalysis, RiskAnalysis, VerdictOutput, EvidenceEvaluation
from src.models.enums import Verdict, Severity, EvidenceStatus
from src.prompts.verdict_prompt import VERDICT_GENERATOR_SYSTEM, VERDICT_GENERATOR_USER

class VerdictGeneratorAgent:
    def __init__(self, client: VLMClient, logger: StructuredLogger):
        self.client = client
        self.logger = logger

    def generate_verdict(
        self,
        claim: ClaimExtraction,
        image_summary: ImageAnalysis,
        evidence_eval: EvidenceEvaluation,
        risk: RiskAnalysis,
        image_filenames: List[str],
        claim_id: str
    ) -> VerdictOutput:
        """
        Synthesizes claim extraction, image analysis, deterministic evaluation, and risks 
        to output a final validated verdict.
        """
        system_prompt = VERDICT_GENERATOR_SYSTEM
        user_prompt = VERDICT_GENERATOR_USER.format(
            claim_object_type=claim.object_type.value,
            claimed_issue=claim.claimed_issue,
            claimed_part=claim.damaged_part,
            claim_assertions=", ".join(claim.assertions),
            visual_findings=f"Detected Object: {image_summary.object_type}\nVisible Issue: {image_summary.visible_issue}\nDamaged Part: {image_summary.damaged_part}\nVisual Severity: {image_summary.severity}\nVisual Confidence: {image_summary.confidence}\nQuality Flags: {image_summary.quality_flags}",
            evaluator_status=evidence_eval.status.value,
            evaluator_details=evidence_eval.details,
            image_quality_risk=str(risk.image_quality_risk),
            object_mismatch=str(risk.object_mismatch),
            authenticity_risk=str(risk.authenticity_risk),
            history_risk=str(risk.history_risk),
            risk_details=risk.details
        )
        
        self.logger.log_info("Compiling agent findings and generating final verdict.", claim_id)
        
        raw_response = ""
        verdict_obj = None
        for attempt in range(3):
            try:
                raw_response = self.client.call_text_llm(system_prompt, user_prompt, claim_id)
                
                clean_json = self._clean_json_string(raw_response)
                data = json.loads(clean_json)
                
                # Normalize values in data before validation
                if "verdict" in data:
                    data["verdict"] = data["verdict"].upper()
                if "severity" in data:
                    data["severity"] = data["severity"].upper()
                
                # Check confidence score bounds
                if "confidence_score" not in data:
                    data["confidence_score"] = 0.8  # default
                
                verdict_obj = VerdictOutput(**data)
                break
            except Exception as e:
                self.logger.log_error(
                    message=f"Verdict generation JSON parsing failed on attempt {attempt+1}: {e}",
                    claim_id=claim_id,
                    exception=str(e)
                )
                user_prompt += f"\n\nSystem Note: Your previous response was invalid. Error: {e}. Please ensure you return EXACTLY the JSON specified in the schema."

        # Fallback if VLM/LLM response parsing failed completely
        if verdict_obj is None:
            verdict_obj = VerdictOutput(
                verdict=Verdict(evidence_eval.status.value),
                severity=Severity.NONE,
                supporting_images=[],
                justification=f"Failed to parse structured verdict from AI agents. Falling back to deterministic evaluation: {evidence_eval.details}",
                confidence_score=0.5
            )

        # Apply strict programmatic overrides to prevent agent hallucinations or logical mismatches
        return self._apply_programmatic_safety_checks(
            verdict_obj, claim, image_summary, evidence_eval, risk, image_filenames, claim_id
        )

    def _apply_programmatic_safety_checks(
        self,
        verdict: VerdictOutput,
        claim: ClaimExtraction,
        image_summary: ImageAnalysis,
        evidence_eval: EvidenceEvaluation,
        risk: RiskAnalysis,
        image_filenames: List[str],
        claim_id: str
    ) -> VerdictOutput:
        """
        Applies programmatic logic overrides to guarantee verdict correctness and explainability.
        """
        modified = False
        
        # Override 1: Mismatched object type must force CONTRADICTED
        if risk.object_mismatch and verdict.verdict != Verdict.CONTRADICTED:
            verdict.verdict = Verdict.CONTRADICTED
            verdict.severity = Severity.NONE
            verdict.supporting_images = []
            verdict.justification = (
                f"[Programmatic Override: Object Mismatch] The claim is contradicted because the visual evidence shows a different object type ({image_summary.object_type}) than what was claimed ({claim.object_type.value})."
            )
            verdict.confidence_score = 0.98
            modified = True
            
        # Override 2: Quality issues or missing images must force INSUFFICIENT
        elif (risk.image_quality_risk or "missing_images" in image_summary.quality_flags) and verdict.verdict == Verdict.SUPPORTED:
            verdict.verdict = Verdict.INSUFFICIENT
            verdict.severity = Severity.NONE
            verdict.supporting_images = []
            verdict.justification = (
                f"[Programmatic Override: Insufficient Quality] The evidence is insufficient to verify the claim due to poor image quality or missing images."
            )
            verdict.confidence_score = 0.85
            modified = True

        # Override 3: Explicit deterministic contradiction override
        elif evidence_eval.status == EvidenceStatus.CONTRADICTED and verdict.verdict != Verdict.CONTRADICTED:
            verdict.verdict = Verdict.CONTRADICTED
            verdict.severity = Severity.NONE
            verdict.supporting_images = []
            verdict.justification = f"[Programmatic Override: Contradiction] {evidence_eval.details}"
            verdict.confidence_score = 0.95
            modified = True

        # Override 4: Explicit deterministic sufficiency override
        elif evidence_eval.status == EvidenceStatus.INSUFFICIENT and verdict.verdict != Verdict.INSUFFICIENT:
            verdict.verdict = Verdict.INSUFFICIENT
            verdict.severity = Severity.NONE
            verdict.supporting_images = []
            verdict.justification = f"[Programmatic Override: Insufficient Evidence] {evidence_eval.details}"
            verdict.confidence_score = 0.85
            modified = True

        # Override 5: If supported, verify it has supporting images and correct severity
        if verdict.verdict == Verdict.SUPPORTED:
            # If no supporting images lists, fill with available images
            if not verdict.supporting_images and image_filenames:
                verdict.supporting_images = [image_filenames[0]]
                modified = True
            # If severity is NONE, override with image analyzer severity or default to LOW
            if verdict.severity == Severity.NONE:
                verdict.severity = image_summary.severity if image_summary.severity != Severity.NONE else Severity.LOW
                modified = True
                
        # Override 6: Contradicted / Insufficient claims must have NONE severity
        if verdict.verdict in [Verdict.CONTRADICTED, Verdict.INSUFFICIENT] and verdict.severity != Severity.NONE:
            verdict.severity = Severity.NONE
            modified = True

        # Aggregate confidence score
        # Let's adjust confidence score by subtracting penalties for risks
        confidence = verdict.confidence_score
        if risk.image_quality_risk:
            confidence = min(confidence, 0.70)
        if risk.authenticity_risk:
            confidence = min(confidence, 0.60)
        
        # Ensure VLM confidence is factored in
        if image_summary.confidence > 0 and verdict.verdict == Verdict.SUPPORTED:
            confidence = round(0.4 * image_summary.confidence + 0.6 * confidence, 2)
            
        if confidence != verdict.confidence_score:
            verdict.confidence_score = confidence
            modified = True

        if modified:
            self.logger.log_info(
                f"Applied safety overrides. Final Verdict: {verdict.verdict}, Severity: {verdict.severity}, Confidence: {verdict.confidence_score}", 
                claim_id
            )
            
        # Log final verdict call
        self.logger.log_agent_call(
            claim_id=claim_id,
            agent_name="VerdictGeneratorAgent_Final",
            prompt="Safety Checks & Consolidations",
            response=verdict.model_dump_json(),
            decision=str(verdict.verdict)
        )

        return verdict

    def _clean_json_string(self, text: str) -> str:
        text = text.strip()
        match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        match = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end != -1 and end > start:
            return text[start:end+1].strip()
        return text
