from typing import List, Optional
from pydantic import BaseModel, Field
from src.models.enums import ObjectType, EvidenceStatus, Severity, Verdict

class ClaimExtraction(BaseModel):
    object_type: ObjectType = Field(
        ..., 
        description="The type of the object being claimed (car, laptop, package, unknown)"
    )
    claimed_issue: str = Field(
        ..., 
        description="Brief description of the issue or damage claimed by the user (e.g. cracked screen, dent, missing item)"
    )
    damaged_part: str = Field(
        ..., 
        description="Specific part or component claimed to be damaged (e.g. screen, door, box)"
    )
    assertions: List[str] = Field(
        default_factory=list, 
        description="List of key factual assertions made by the user in the conversation"
    )

class ImageAnalysis(BaseModel):
    object_type: str = Field(
        ..., 
        description="The identified type of the object in the image"
    )
    visible_issue: str = Field(
        ..., 
        description="Description of any visible damage or issue detected in the image"
    )
    damaged_part: str = Field(
        ..., 
        description="The specific component or part that shows visible damage"
    )
    severity: Severity = Field(
        ..., 
        description="Estimated severity of the visible damage (LOW, MEDIUM, HIGH, NONE)"
    )
    confidence: float = Field(
        ..., 
        description="Confidence score in the visual analysis (between 0.0 and 1.0)",
        ge=0.0,
        le=1.0
    )
    quality_flags: List[str] = Field(
        default_factory=list, 
        description="Quality issue flags identified in the image (e.g. 'blurry', 'dark', 'cropped')"
    )

class EvidenceEvaluation(BaseModel):
    status: EvidenceStatus = Field(
        ..., 
        description="Comparison status of the claim vs visual evidence (SUPPORTED, CONTRADICTED, INSUFFICIENT)"
    )
    details: str = Field(
        ..., 
        description="Detailed explanation comparing the claims to the image contents"
    )

class RiskAnalysis(BaseModel):
    image_quality_risk: bool = Field(
        ..., 
        description="Flag indicating if the image quality is poor (blurry, dark, cropped)"
    )
    object_mismatch: bool = Field(
        ..., 
        description="Flag indicating if the object type in the claim does not match the image content"
    )
    authenticity_risk: bool = Field(
        ..., 
        description="Flag indicating potential authenticity issues (duplicate, edited, AI artifacts)"
    )
    history_risk: bool = Field(
        ..., 
        description="Flag indicating historical fraud risk based on previous claim history"
    )
    details: str = Field(
        ..., 
        description="Justification for each of the flagged risks"
    )

class VerdictOutput(BaseModel):
    verdict: Verdict = Field(
        ..., 
        description="The final verdict on the claim (SUPPORTED, CONTRADICTED, INSUFFICIENT)"
    )
    severity: Severity = Field(
        ..., 
        description="The consolidated severity of the claim (LOW, MEDIUM, HIGH, NONE)"
    )
    supporting_images: List[str] = Field(
        ..., 
        description="List of image names/paths that support the verdict decision"
    )
    justification: str = Field(
        ..., 
        description="Grounded explanation for the verdict decision, referencing specific visible evidence"
    )
    confidence_score: float = Field(
        ...,
        description="Overall confidence score in the verdict decision (between 0.0 and 1.0)",
        ge=0.0,
        le=1.0
    )
