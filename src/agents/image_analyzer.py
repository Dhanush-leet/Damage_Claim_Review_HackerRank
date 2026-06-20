import json
import os
import re
from typing import List, Optional
from concurrent.futures import ThreadPoolExecutor
from src.utils.vlm_client import VLMClient
from src.utils.logger import StructuredLogger
from src.utils.image_loader import encode_image_to_base64
from src.models.schemas import ImageAnalysis
from src.models.enums import Severity

class ImageAnalyzerAgent:
    def __init__(self, client: VLMClient, logger: StructuredLogger):
        self.client = client
        self.logger = logger

    def analyze_images(self, image_paths: List[str], claim_id: str) -> ImageAnalysis:
        """
        Analyzes a list of image paths concurrently and aggregates the visual findings.
        Returns a single unified ImageAnalysis object.
        """
        from src.prompts.image_prompt import IMAGE_ANALYZER_SYSTEM, IMAGE_ANALYZER_USER
        
        self.logger.log_info(f"Analyzing {len(image_paths)} images concurrently.", claim_id)
        
        if not image_paths:
            return ImageAnalysis(
                object_type="none",
                visible_issue="no images provided",
                damaged_part="none",
                severity=Severity.NONE,
                confidence=0.0,
                quality_flags=["missing_images"]
            )

        def process_single_image(path: str) -> Optional[ImageAnalysis]:
            if not os.path.exists(path):
                self.logger.log_error(f"Image file does not exist: {path}", claim_id)
                return None
                
            img_b64 = encode_image_to_base64(path, max_dim=1024)
            if not img_b64:
                self.logger.log_error(f"Failed to load or encode image: {path}", claim_id)
                return None
                
            image_filename = os.path.basename(path)
            
            raw_response = ""
            for attempt in range(3):
                try:
                    # Request analysis from VLM
                    raw_response = self.client.call_multimodal_vlm(
                        system_prompt=IMAGE_ANALYZER_SYSTEM,
                        user_prompt=IMAGE_ANALYZER_USER,
                        image_base64_list=[img_b64],
                        image_names=[image_filename],
                        claim_id=claim_id
                    )
                    
                    # Parse JSON
                    clean_json = self._clean_json_string(raw_response)
                    data = json.loads(clean_json)
                    
                    # Normalize fields
                    if "severity" in data and isinstance(data["severity"], str):
                        data["severity"] = data["severity"].strip().upper()
                    if "object_type" in data and isinstance(data["object_type"], str):
                        data["object_type"] = data["object_type"].strip().lower()
                    
                    # Validate schema
                    analysis = ImageAnalysis(**data)
                    
                    self.logger.log_agent_call(
                        claim_id=claim_id,
                        agent_name=f"ImageAnalyzerAgent({image_filename})",
                        prompt=IMAGE_ANALYZER_USER,
                        response=raw_response,
                        decision=analysis.model_dump_json()
                    )
                    return analysis
                except Exception as e:
                    self.logger.log_error(
                        message=f"Vision analysis/JSON validation failed for {image_filename} on attempt {attempt+1}: {e}",
                        claim_id=claim_id,
                        exception=str(e)
                    )
            return None

        # Execute VLM vision analysis calls in parallel using thread pool
        max_workers = min(len(image_paths), 4)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(process_single_image, image_paths))

        individual_analyses = [r for r in results if r is not None]
        
        # Aggregate findings across all successful analyses
        if not individual_analyses:
            return ImageAnalysis(
                object_type="unknown",
                visible_issue="analysis failed on all images",
                damaged_part="unknown",
                severity=Severity.NONE,
                confidence=0.0,
                quality_flags=["all_images_failed"]
            )
            
        return self._aggregate_analyses(individual_analyses)

    def _aggregate_analyses(self, analyses: List[ImageAnalysis]) -> ImageAnalysis:
        """
        Aggregates multiple ImageAnalysis items into a single summary report.
        """
        object_types = [a.object_type for a in analyses if a.object_type not in ["unknown", "none"]]
        detected_object = object_types[0] if object_types else analyses[0].object_type
        
        issues = list(set([a.visible_issue for a in analyses if a.visible_issue.lower() not in ["none", ""]]))
        visible_issue = ", ".join(issues) if issues else "none"
        
        parts = list(set([a.damaged_part for a in analyses if a.damaged_part.lower() not in ["none", ""]]))
        damaged_part = ", ".join(parts) if parts else "none"
        
        # Max severity logic
        severity_hierarchy = {Severity.NONE: 0, Severity.LOW: 1, Severity.MEDIUM: 2, Severity.HIGH: 3}
        max_severity = Severity.NONE
        for a in analyses:
            if severity_hierarchy.get(a.severity, 0) > severity_hierarchy.get(max_severity, 0):
                max_severity = a.severity
                
        # Confidence score aggregation
        avg_confidence = sum(a.confidence for a in analyses) / len(analyses)
        
        # Union of quality flags
        quality_flags = []
        for a in analyses:
            for flag in a.quality_flags:
                if flag not in quality_flags:
                    quality_flags.append(flag)
                    
        return ImageAnalysis(
            object_type=detected_object,
            visible_issue=visible_issue,
            damaged_part=damaged_part,
            severity=max_severity,
            confidence=round(avg_confidence, 2),
            quality_flags=quality_flags
        )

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
