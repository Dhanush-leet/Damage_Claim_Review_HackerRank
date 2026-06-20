from typing import Dict, Any
from src.models.enums import EvidenceStatus, ObjectType, Severity
from src.models.schemas import ClaimExtraction, ImageAnalysis, EvidenceEvaluation
from src.utils.logger import StructuredLogger

class EvidenceEvaluatorAgent:
    def __init__(self, logger: StructuredLogger):
        self.logger = logger

    def evaluate_evidence(
        self, 
        claim: ClaimExtraction, 
        image_summary: ImageAnalysis, 
        claim_id: str
    ) -> EvidenceEvaluation:
        """
        Determines evidence sufficiency by comparing the claim to visual findings.
        Rules:
        - SUPPORTED: Visual damage matches claim.
        - CONTRADICTED: Visual evidence shows a different object or a pristine component.
        - INSUFFICIENT: Photo is blurry, dark, cropped, or does not show the claimed component.
        """
        self.logger.log_info("Evaluating claim evidence against visual findings.", claim_id)
        
        # 1. Object Mismatch Check (tolerance for synonyms)
        claim_obj = claim.object_type.value.lower()
        vis_obj = image_summary.object_type.lower()
        
        mismatch = False
        if claim_obj != "unknown" and vis_obj not in ["unknown", "none", "analysis failed on all images"]:
            # Standard synonyms list
            synonyms = {
                "car": ["car", "vehicle", "automobile", "bumper", "sedan", "suv", "truck"],
                "laptop": ["laptop", "computer", "notebook", "pc", "screen", "keyboard"],
                "package": ["package", "box", "cardboard", "carton", "delivery", "parcel"]
            }
            
            allowed = synonyms.get(claim_obj, [claim_obj])
            # Check if any allowed synonym is contained in the visual object string
            matched = any(word in vis_obj or vis_obj in word for word in allowed)
            if not matched:
                mismatch = True
                
        if mismatch:
            details = f"Object mismatch detected. Claim stated object type is '{claim_obj}', but visual analysis identified '{vis_obj}'."
            self.logger.log_info(f"Evaluation Decision: CONTRADICTED (reason: mismatch) - {details}", claim_id)
            return EvidenceEvaluation(status=EvidenceStatus.CONTRADICTED, details=details)

        # 2. Check quality issue flags for INSUFFICIENT status
        critical_flags = ["blurry", "dark", "cropped", "missing_images", "all_images_failed"]
        active_quality_issues = [f for f in image_summary.quality_flags if f in critical_flags]
        
        # 3. Check for specific part visibility based on object type
        part_not_visible = False
        claim_part = claim.damaged_part.lower()
        vis_part = image_summary.damaged_part.lower()
        
        if claim_obj == "laptop":
            # Laptop screen/keyboard must be visible if claimed
            if "screen" in claim_part and "screen" not in vis_part and "monitor" not in vis_part:
                if image_summary.severity != Severity.NONE:
                    part_not_visible = True
            elif "key" in claim_part or "keyboard" in claim_part:
                if "key" not in vis_part and "keyboard" not in vis_part:
                    if image_summary.severity != Severity.NONE:
                        part_not_visible = True
                        
        elif claim_obj == "car":
            # For car, if we claim bumper damage but bumper is not visible
            if "bumper" in claim_part and "bumper" not in vis_part:
                if image_summary.severity != Severity.NONE:
                    part_not_visible = True
            elif "door" in claim_part and "door" not in vis_part and "panel" not in vis_part:
                if image_summary.severity != Severity.NONE:
                    part_not_visible = True

        # If quality is bad or part is not visible, it's INSUFFICIENT
        if active_quality_issues or part_not_visible:
            reasons = []
            if active_quality_issues:
                reasons.append(f"poor image quality flags: {active_quality_issues}")
            if part_not_visible:
                reasons.append(f"claimed component '{claim.damaged_part}' is not clearly visible in the image")
            
            details = "Evidence is INSUFFICIENT to verify the claim because " + " and ".join(reasons) + "."
            self.logger.log_info(f"Evaluation Decision: INSUFFICIENT - {details}", claim_id)
            return EvidenceEvaluation(status=EvidenceStatus.INSUFFICIENT, details=details)

        # 4. Check for contradiction (clean component vs claimed damage)
        claim_has_damage = "none" not in claim.claimed_issue.lower() and claim.claimed_issue.strip() != ""
        vis_has_damage = image_summary.severity != Severity.NONE and "none" not in image_summary.visible_issue.lower()
        
        if claim_has_damage and not vis_has_damage:
            details = f"Contradiction detected. Claimant reported damage on '{claim.damaged_part}' ('{claim.claimed_issue}'), but the image shows the component is pristine with no visible damage."
            self.logger.log_info(f"Evaluation Decision: CONTRADICTED - {details}", claim_id)
            return EvidenceEvaluation(status=EvidenceStatus.CONTRADICTED, details=details)

        # 5. Supported case
        if vis_has_damage:
            details = f"Visual evidence supports the claim. Detected '{image_summary.visible_issue}' on '{image_summary.damaged_part}' with {image_summary.severity} severity."
            self.logger.log_info(f"Evaluation Decision: SUPPORTED - {details}", claim_id)
            return EvidenceEvaluation(status=EvidenceStatus.SUPPORTED, details=details)
            
        # Default fallback
        details = "The visual evidence does not provide enough distinct confirmation or contradiction details."
        self.logger.log_info(f"Evaluation Decision: INSUFFICIENT - {details}", claim_id)
        return EvidenceEvaluation(status=EvidenceStatus.INSUFFICIENT, details=details)
