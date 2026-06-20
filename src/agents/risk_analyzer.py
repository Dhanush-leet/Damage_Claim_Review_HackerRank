import os
from typing import List, Dict, Any, Set
from src.models.schemas import ClaimExtraction, ImageAnalysis, RiskAnalysis
from src.utils.logger import StructuredLogger
from src.utils.image_loader import calculate_image_hash, inspect_image_metadata

class RiskAnalyzerAgent:
    # Class-level cache to track image hashes globally across all claims
    _seen_image_hashes: Dict[str, str] = {} # hash -> claim_id

    def __init__(self, logger: StructuredLogger):
        self.logger = logger

    def analyze_risks(
        self,
        claim: ClaimExtraction,
        image_summary: ImageAnalysis,
        image_paths: List[str],
        user_history: Dict[str, Any],
        claim_id: str
    ) -> RiskAnalysis:
        """
        Evaluates risk signals and returns a structured RiskAnalysis report.
        """
        self.logger.log_info("Analyzing claim and visual risks.", claim_id)
        
        # 1. Image Quality Risk
        # Blurry, dark, or cropped flags trigger quality risk
        quality_risk = False
        quality_triggers = ["blurry", "dark", "cropped", "glare", "missing_images", "all_images_failed"]
        for flag in image_summary.quality_flags:
            if flag.lower() in quality_triggers:
                quality_risk = True
                break

        # 2. Object Mismatch Risk
        claim_obj = claim.object_type.value.lower()
        vis_obj = image_summary.object_type.lower()
        object_mismatch = False
        if claim_obj != "unknown" and vis_obj not in ["unknown", "none", "analysis failed on all images"]:
            synonyms = {
                "car": ["car", "vehicle", "automobile", "bumper", "sedan", "suv", "truck"],
                "laptop": ["laptop", "computer", "notebook", "pc", "screen", "keyboard"],
                "package": ["package", "box", "cardboard", "carton", "delivery", "parcel"]
            }
            allowed = synonyms.get(claim_obj, [claim_obj])
            matched = any(word in vis_obj or vis_obj in word for word in allowed)
            if not matched:
                object_mismatch = True

        # 3. Authenticity Risk (Duplicate hashes + EXIF edits)
        authenticity_risk = False
        auth_reasons = []
        
        for path in image_paths:
            # Check duplicate hash
            img_hash = calculate_image_hash(path)
            if img_hash:
                if img_hash in self._seen_image_hashes:
                    prior_claim = self._seen_image_hashes[img_hash]
                    if prior_claim != claim_id:
                        authenticity_risk = True
                        auth_reasons.append(f"Image '{os.path.basename(path)}' is a duplicate of an image in claim '{prior_claim}'")
                else:
                    self._seen_image_hashes[img_hash] = claim_id
            
            # Check EXIF editing history
            meta = inspect_image_metadata(path)
            if meta.get("is_edited"):
                authenticity_risk = True
                auth_reasons.append(f"Image '{os.path.basename(path)}' EXIF indicates editing software was used: {meta.get('software')}")

        # 4. User History Risk
        history_risk = False
        hist_reasons = []
        if user_history:
            past_claims = int(user_history.get("past_claims_count") or user_history.get("past_claims") or 0)
            flagged_claims = int(user_history.get("flagged_claims_count") or user_history.get("flagged_claims") or 0)
            risk_score = float(user_history.get("account_risk_score") or user_history.get("risk_score") or 0.0)
            
            if past_claims > 3:
                history_risk = True
                hist_reasons.append(f"High number of recent claims ({past_claims})")
            if flagged_claims > 0:
                history_risk = True
                hist_reasons.append(f"Previous flagged/fraudulent claims ({flagged_claims})")
            if risk_score > 0.5:
                history_risk = True
                hist_reasons.append(f"High account risk score ({risk_score})")

        # Compile risk details
        risk_descriptions = []
        if quality_risk:
            risk_descriptions.append(f"Image quality issues: {image_summary.quality_flags}")
        if object_mismatch:
            risk_descriptions.append(f"Object mismatch: claim type '{claim_obj}' vs visual type '{vis_obj}'")
        if authenticity_risk:
            risk_descriptions.append(f"Authenticity risks: {', '.join(auth_reasons)}")
        if history_risk:
            risk_descriptions.append(f"Historical user risks: {', '.join(hist_reasons)}")
            
        details = "; ".join(risk_descriptions) if risk_descriptions else "No significant risks detected."
        
        self.logger.log_info(f"Risk analysis complete. flags: quality={quality_risk}, mismatch={object_mismatch}, auth={authenticity_risk}, history={history_risk}", claim_id)
        
        return RiskAnalysis(
            image_quality_risk=quality_risk,
            object_mismatch=object_mismatch,
            authenticity_risk=authenticity_risk,
            history_risk=history_risk,
            details=details
        )
