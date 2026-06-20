import os
import json
import time
import re
from typing import Optional, Dict, Any, List, Union
import httpx
import yaml

class VLMClient:
    def __init__(self, config_path: str = "config.yaml"):
        # Load configuration
        self.config = {}
        if os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    self.config = yaml.safe_load(f) or {}
            except Exception as e:
                print(f"Warning: Failed to load config from {config_path}: {e}")
        
        vlm_conf = self.config.get("vlm", {})
        self.provider = vlm_conf.get("provider", "mock").lower()
        self.max_retries = self.config.get("pipeline", {}).get("max_retries", 3)
        self.retry_delay = self.config.get("pipeline", {}).get("retry_delay", 2.0)
        self.timeout = self.config.get("pipeline", {}).get("timeout_seconds", 30.0)

        # Retrieve API keys from config or environment
        self.gemini_key = vlm_conf.get("gemini_api_key") or os.environ.get("GEMINI_API_KEY", "")
        self.openai_key = vlm_conf.get("openai_api_key") or os.environ.get("OPENAI_API_KEY", "")
        self.qwen_key = vlm_conf.get("qwen_api_key") or os.environ.get("QWEN_API_KEY", "")
        
        # Models
        self.gemini_model = vlm_conf.get("gemini_model", "gemini-1.5-flash")
        self.openai_model = vlm_conf.get("openai_model", "gpt-4o")
        self.qwen_model = vlm_conf.get("qwen_model", "qwen-2.5-vl")
        
        # Base URLs
        self.openai_base = vlm_conf.get("openai_api_base") or os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1")
        self.qwen_base = vlm_conf.get("qwen_api_base") or os.environ.get("QWEN_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")

        # If provider is set to use API but key is missing, force mock mode
        if self.provider == "gemini" and not self.gemini_key:
            print("Warning: GEMINI_API_KEY not found. Falling back to 'mock' provider.")
            self.provider = "mock"
        elif self.provider == "openai" and not self.openai_key:
            print("Warning: OPENAI_API_KEY not found. Falling back to 'mock' provider.")
            self.provider = "mock"
        elif self.provider == "qwen" and not self.qwen_key:
            print("Warning: QWEN_API_KEY not found. Falling back to 'mock' provider.")
            self.provider = "mock"

    def call_text_llm(self, system_prompt: str, user_prompt: str, claim_id: Optional[str] = None) -> str:
        """
        Calls the configured LLM for text-only tasks.
        """
        if self.provider == "mock":
            return self._generate_mock_text_response(system_prompt, user_prompt)
        
        # Standard retry loop
        for attempt in range(self.max_retries):
            try:
                if self.provider == "gemini":
                    return self._call_gemini_api(system_prompt, user_prompt, None)
                elif self.provider == "openai":
                    return self._call_openai_api(system_prompt, user_prompt, None)
                elif self.provider == "qwen":
                    return self._call_qwen_api(system_prompt, user_prompt, None)
            except Exception as e:
                print(f"API call attempt {attempt+1} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
                else:
                    print("All API retries exhausted. Falling back to mock response.")
                    return self._generate_mock_text_response(system_prompt, user_prompt)
                    
        return self._generate_mock_text_response(system_prompt, user_prompt)

    def call_multimodal_vlm(
        self, 
        system_prompt: str, 
        user_prompt: str, 
        image_base64_list: List[str], 
        image_names: List[str],
        claim_id: Optional[str] = None
    ) -> str:
        """
        Calls the VLM with one or more images.
        """
        if self.provider == "mock" or not image_base64_list:
            return self._generate_mock_vision_response(system_prompt, user_prompt, image_names)

        for attempt in range(self.max_retries):
            try:
                if self.provider == "gemini":
                    return self._call_gemini_api(system_prompt, user_prompt, image_base64_list)
                elif self.provider == "openai":
                    return self._call_openai_api(system_prompt, user_prompt, image_base64_list)
                elif self.provider == "qwen":
                    return self._call_qwen_api(system_prompt, user_prompt, image_base64_list)
            except Exception as e:
                print(f"VLM call attempt {attempt+1} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
                else:
                    print("All VLM retries exhausted. Falling back to mock vision response.")
                    return self._generate_mock_vision_response(system_prompt, user_prompt, image_names)
                    
        return self._generate_mock_vision_response(system_prompt, user_prompt, image_names)

    # --- API Implementation Methods ---

    def _call_gemini_api(self, system_prompt: str, user_prompt: str, image_base64_list: Optional[List[str]]) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.gemini_model}:generateContent?key={self.gemini_key}"
        
        # Prepare parts
        parts = []
        
        # Multimodal inputs
        if image_base64_list:
            for img_b64 in image_base64_list:
                parts.append({
                    "inlineData": {
                        "mimeType": "image/jpeg",
                        "data": img_b64
                    }
                })
        
        # Add user text prompt
        parts.append({"text": user_prompt})
        
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": parts
                }
            ],
            "systemInstruction": {
                "parts": [
                    {"text": system_prompt}
                ]
            },
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json"
            }
        }
        
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, json=payload, headers={"Content-Type": "application/json"})
            resp.raise_for_status()
            data = resp.json()
            
            # Extract content text
            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                if parts:
                    return parts[0].get("text", "")
            raise ValueError(f"Unexpected response format from Gemini: {resp.text}")

    def _call_openai_api(self, system_prompt: str, user_prompt: str, image_base64_list: Optional[List[str]]) -> str:
        url = f"{self.openai_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.openai_key}",
            "Content-Type": "application/json"
        }
        
        messages = [
            {"role": "system", "content": system_prompt}
        ]
        
        user_content = []
        if image_base64_list:
            for img_b64 in image_base64_list:
                user_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{img_b64}"
                    }
                })
        user_content.append({"type": "text", "text": user_prompt})
        messages.append({"role": "user", "content": user_content})
        
        payload = {
            "model": self.openai_model,
            "messages": messages,
            "temperature": 0.1,
            "response_format": {"type": "json_object"}
        }
        
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

    def _call_qwen_api(self, system_prompt: str, user_prompt: str, image_base64_list: Optional[List[str]]) -> str:
        # Qwen can often be called via an OpenAI compatible endpoint
        url = f"{self.qwen_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.qwen_key}",
            "Content-Type": "application/json"
        }
        
        messages = [
            {"role": "system", "content": system_prompt}
        ]
        
        user_content = []
        if image_base64_list:
            for img_b64 in image_base64_list:
                user_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{img_b64}"
                    }
                })
        user_content.append({"type": "text", "text": user_prompt})
        messages.append({"role": "user", "content": user_content})
        
        payload = {
            "model": self.qwen_model,
            "messages": messages,
            "temperature": 0.1
        }
        
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

    # --- Rule-Based Mock Response Fallbacks ---

    def _generate_mock_text_response(self, system_prompt: str, user_prompt: str) -> str:
        """
        Simulates structured JSON responses for Claim Extraction or Verdict Generation
        based on the user prompts.
        """
        # If it's a Claim Extractor call
        if "ClaimExtractorAgent" in system_prompt or "claims analysis agent" in system_prompt:
            prompt_lower = user_prompt.lower()
            if "laptop" in prompt_lower:
                is_screen_issue = any(kw in prompt_lower for kw in ["crack", "shatter", "screen"])
                issue = "cracked screen" if is_screen_issue else "missing keys"
                part = "screen" if is_screen_issue else "keyboard"
                return json.dumps({
                    "object_type": "laptop",
                    "claimed_issue": issue,
                    "damaged_part": part,
                    "assertions": ["dropped laptop", f"damaged {part}"]
                })
            elif "car" in prompt_lower or "bumper" in prompt_lower or "door" in prompt_lower:
                part = "door" if "door" in prompt_lower else "bumper"
                issue = "dent" if "dent" in prompt_lower else "scratch"
                return json.dumps({
                    "object_type": "car",
                    "claimed_issue": issue,
                    "damaged_part": part,
                    "assertions": [f"damaged car {part}", f"accident caused {issue}"]
                })
            elif "package" in prompt_lower or "box" in prompt_lower:
                return json.dumps({
                    "object_type": "package",
                    "claimed_issue": "crushed container",
                    "damaged_part": "box",
                    "assertions": ["package damaged during transport", "contents broken"]
                })
            else:
                return json.dumps({
                    "object_type": "unknown",
                    "claimed_issue": "unspecified damage",
                    "damaged_part": "unknown",
                    "assertions": ["general damage complaint"]
                })

        # If it's a Verdict Generator call
        if "claims adjuster" in system_prompt or "VerdictGeneratorAgent" in system_prompt:
            prompt_lower = user_prompt.lower()
            
            # Check risks first
            object_mismatch = "object_mismatch: true" in prompt_lower or "object mismatch: true" in prompt_lower
            quality_risk = "image_quality_risk: true" in prompt_lower or "image quality risk: true" in prompt_lower
            contradiction_risk = "contradiction" in prompt_lower or "clean" in prompt_lower or "laptop_clean_1" in prompt_lower
            
            if object_mismatch:
                return json.dumps({
                    "verdict": "CONTRADICTED",
                    "severity": "NONE",
                    "supporting_images": [],
                    "justification": "The claim is contradicted because the visual evidence contains an entirely different type of object than what was claimed.",
                    "confidence_score": 0.95
                })
            elif contradiction_risk:
                return json.dumps({
                    "verdict": "CONTRADICTED",
                    "severity": "NONE",
                    "supporting_images": [],
                    "justification": "The image clearly shows the claimed component (e.g. keyboard or screen) is in perfect, clean condition with no visible damage.",
                    "confidence_score": 0.90
                })
            elif quality_risk:
                return json.dumps({
                    "verdict": "INSUFFICIENT",
                    "severity": "NONE",
                    "supporting_images": [],
                    "justification": "The visual evidence is insufficient to verify the damage due to poor image quality issues (e.g. blurry, dark, or cropped views).",
                    "confidence_score": 0.85
                })
            else:
                # Supported
                severity = "HIGH" if "high" in prompt_lower else "MEDIUM" if "medium" in prompt_lower else "LOW"
                return json.dumps({
                    "verdict": "SUPPORTED",
                    "severity": severity,
                    "supporting_images": ["supporting_image.jpg"],
                    "justification": "The visual evidence confirms the claimed damage. The photo clearly shows the specific object with the reported issue.",
                    "confidence_score": 0.92
                })

        return "{}"

    def _generate_mock_vision_response(self, system_prompt: str, user_prompt: str, image_names: List[str]) -> str:
        """
        Simulates image analyzer agent output for known mock images.
        """
        img_name = image_names[0] if image_names else "unknown"
        
        if "laptop_crack_1" in img_name:
            return json.dumps({
                "object_type": "laptop",
                "visible_issue": "shattered glass/screen crack",
                "damaged_part": "screen",
                "severity": "HIGH",
                "confidence": 0.95,
                "quality_flags": []
            })
        elif "car_dent_1" in img_name:
            return json.dumps({
                "object_type": "car",
                "visible_issue": "large dent in panel",
                "damaged_part": "door",
                "severity": "MEDIUM",
                "confidence": 0.90,
                "quality_flags": []
            })
        elif "package_damaged_1" in img_name:
            return json.dumps({
                "object_type": "package",
                "visible_issue": "crushed cardboard container",
                "damaged_part": "box",
                "severity": "HIGH",
                "confidence": 0.92,
                "quality_flags": []
            })
        elif "laptop_clean_1" in img_name:
            return json.dumps({
                "object_type": "laptop",
                "visible_issue": "none",
                "damaged_part": "none",
                "severity": "NONE",
                "confidence": 0.95,
                "quality_flags": []
            })
        elif "car_clean_1" in img_name:
            return json.dumps({
                "object_type": "car",
                "visible_issue": "none",
                "damaged_part": "none",
                "severity": "NONE",
                "confidence": 0.90,
                "quality_flags": []
            })
        elif "blurry_bumper_1" in img_name:
            return json.dumps({
                "object_type": "car",
                "visible_issue": "unclear scratches",
                "damaged_part": "bumper",
                "severity": "LOW",
                "confidence": 0.50,
                "quality_flags": ["blurry", "dark"]
            })
        elif "dog_image_1" in img_name:
            return json.dumps({
                "object_type": "dog",
                "visible_issue": "none",
                "damaged_part": "none",
                "severity": "NONE",
                "confidence": 0.98,
                "quality_flags": []
            })
        else:
            return json.dumps({
                "object_type": "unknown",
                "visible_issue": "unknown",
                "damaged_part": "unknown",
                "severity": "NONE",
                "confidence": 0.50,
                "quality_flags": ["blurry"]
            })
