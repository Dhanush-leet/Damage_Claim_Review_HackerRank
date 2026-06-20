import json
import re
from typing import Optional
from src.utils.vlm_client import VLMClient
from src.utils.logger import StructuredLogger
from src.models.schemas import ClaimExtraction
from src.prompts.claim_prompt import CLAIM_EXTRACTOR_SYSTEM, CLAIM_EXTRACTOR_USER

class ClaimExtractorAgent:
    def __init__(self, client: VLMClient, logger: StructuredLogger):
        self.client = client
        self.logger = logger

    def extract_claim(self, conversation: str, claim_id: str) -> ClaimExtraction:
        """
        Parses claim conversation and returns a structured ClaimExtraction object.
        Includes validation retry logic.
        """
        system_prompt = CLAIM_EXTRACTOR_SYSTEM
        user_prompt = CLAIM_EXTRACTOR_USER.format(conversation=conversation)
        
        self.logger.log_info(f"Extracting claim details for conversation.", claim_id)
        
        raw_response = ""
        for attempt in range(3):
            try:
                # Call client
                raw_response = self.client.call_text_llm(system_prompt, user_prompt, claim_id)
                
                # Parse JSON
                clean_json = self._clean_json_string(raw_response)
                data = json.loads(clean_json)
                
                # Validate schema using Pydantic
                extraction = ClaimExtraction(**data)
                
                # Log success
                self.logger.log_agent_call(
                    claim_id=claim_id,
                    agent_name="ClaimExtractorAgent",
                    prompt=user_prompt,
                    response=raw_response,
                    decision=extraction.model_dump_json()
                )
                return extraction
            except Exception as e:
                self.logger.log_error(
                    message=f"JSON parsing/validation failed on attempt {attempt+1}: {e}",
                    claim_id=claim_id,
                    exception=str(e)
                )
                # Modify prompt slightly for next attempt if JSON was bad
                user_prompt += f"\n\nSystem Note: Your previous response was invalid. Error: {e}. Please ensure you return EXACTLY the JSON specified in the schema, without markdown formatting tags."
        
        # Safe fallback in case of absolute failure
        fallback = ClaimExtraction(
            object_type="unknown",
            claimed_issue="unable to extract issue",
            damaged_part="unknown",
            assertions=[]
        )
        self.logger.log_agent_call(
            claim_id=claim_id,
            agent_name="ClaimExtractorAgent",
            prompt=user_prompt,
            response=raw_response,
            decision=fallback.model_dump_json(),
            metadata={"status": "fallback_applied"}
        )
        return fallback

    def _clean_json_string(self, text: str) -> str:
        """
        Attempts to strip away markdown code fences and extraneous text surrounding the JSON.
        """
        text = text.strip()
        # Find json block inside ```json ... ```
        match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        # Find general code block ``` ... ```
        match = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        # Look for the first '{' and last '}'
        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end != -1 and end > start:
            return text[start:end+1].strip()
        return text
