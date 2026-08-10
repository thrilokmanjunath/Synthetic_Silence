import os
import json
import logging
from typing import Dict, Any, List, Optional
from abc import ABC, abstractmethod
from pydantic import BaseModel

logger = logging.getLogger("LLMProvider")

class ProviderConfig(BaseModel):
    provider_name: str
    model_name: str
    api_key: Optional[str] = None
    endpoint: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 2048
    execution_mode: str = "live"  # 'live', 'offline_test', 'mocked_test'

class LLMProvider(ABC):
    """Abstract base class for all LLM providers."""
    
    def __init__(self, config: ProviderConfig):
        self.config = config
        
    @abstractmethod
    def generate(self, prompt: str, schema: Optional[BaseModel] = None) -> Any:
        """
        Generate a response.
        If schema is provided, return structured JSON adhering to the Pydantic model.
        """
        pass

    @abstractmethod
    async def agenerate(self, prompt: str, schema: Optional[BaseModel] = None) -> Any:
        """Asynchronous generation."""
        pass

class GeminiProvider(LLMProvider):
    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        try:
            from google import genai
            from google.genai import types
            self.types = types
            self.client = genai.Client(api_key=config.api_key or os.environ.get("GEMINI_API_KEY"))
        except ImportError:
            logger.error("google-genai SDK not installed.")
            raise

    def generate(self, prompt: str, schema: Optional[BaseModel] = None) -> Any:
        gen_config = self.types.GenerateContentConfig(
            temperature=self.config.temperature,
            max_output_tokens=self.config.max_tokens,
        )
        if schema:
            gen_config.response_mime_type = "application/json"
            gen_config.response_schema = schema

        response = self.client.models.generate_content(
            model=self.config.model_name,
            contents=prompt,
            config=gen_config,
        )
        
        if schema:
            return response.parsed
        return response.text

    async def agenerate(self, prompt: str, schema: Optional[BaseModel] = None) -> Any:
        if self.config.execution_mode != "live":
            logger.info(f"Mocking Gemini response in {self.config.execution_mode} mode.")
            if schema:
                if schema.__name__ == "ExecutionPlan":
                    return schema(requires_retrieval=True, requires_mathematical_validation=True, target_agents=["claim_intelligence"], reasoning="mocked")
                elif schema.__name__ == "ExtractedClaimsList":
                    # Hardcode the claim class import for the mock
                    from engines.agents.claim_intelligence import ExtractedClaim
                    return schema(claims=[ExtractedClaim(text="Mocked claim", claim_type="Factual", confidence=0.9)])
                else:
                    return schema.model_construct()
            return "Mocked Gemini Response"
            
        gen_config = self.types.GenerateContentConfig(
            temperature=self.config.temperature,
            max_output_tokens=self.config.max_tokens,
        )
        if schema:
            gen_config.response_mime_type = "application/json"
            gen_config.response_schema = schema

        response = await self.client.aio.models.generate_content(
            model=self.config.model_name,
            contents=prompt,
            config=gen_config,
        )
        
        if schema:
            return response.parsed
        return response.text


class OpenAIProvider(LLMProvider):
    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        try:
            from openai import OpenAI
            self.client = OpenAI(
                api_key=config.api_key or os.environ.get("OPENAI_API_KEY"),
                base_url=config.endpoint # Allows vLLM / Ollama overrides
            )
        except ImportError:
            logger.error("openai SDK not installed.")
            raise

    def generate(self, prompt: str, schema: Optional[BaseModel] = None) -> Any:
        kwargs = {
            "model": self.config.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        
        # In OpenAI v1+, response_format requires specific handling
        if schema:
            # We assume JSON mode for generic use, or structured outputs if compatible
            kwargs["response_format"] = {"type": "json_object"}
            prompt += f"\n\nRespond in JSON format matching this schema:\n{schema.schema_json()}"
            kwargs["messages"] = [{"role": "user", "content": prompt}]
            
        response = self.client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content
        
        if schema:
            return schema.model_validate_json(content)
        return content

    async def agenerate(self, prompt: str, schema: Optional[BaseModel] = None) -> Any:
        if self.config.execution_mode != "live":
            logger.info(f"Mocking OpenAI response in {self.config.execution_mode} mode.")
            if schema:
                if schema.__name__ == "ExecutionPlan":
                    return schema(requires_retrieval=True, requires_mathematical_validation=True, target_agents=["claim_intelligence"], reasoning="mocked")
                elif schema.__name__ == "ExtractedClaimsList":
                    from engines.agents.claim_intelligence import ExtractedClaim
                    return schema(claims=[ExtractedClaim(text="Mocked claim", claim_type="Factual", confidence=0.9)])
                else:
                    return schema.model_construct()
            return "Mocked OpenAI Response"
            
        try:
            from openai import AsyncOpenAI
            aclient = AsyncOpenAI(
                api_key=self.config.api_key or os.environ.get("OPENAI_API_KEY"),
                base_url=self.config.endpoint
            )
        except ImportError:
            raise ImportError("openai SDK not installed.")
            
        kwargs = {
            "model": self.config.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        
        if schema:
            kwargs["response_format"] = {"type": "json_object"}
            prompt += f"\n\nRespond in JSON format matching this schema:\n{schema.schema_json()}"
            kwargs["messages"] = [{"role": "user", "content": prompt}]
            
        response = await aclient.chat.completions.create(**kwargs)
        content = response.choices[0].message.content
        
        if schema:
            return schema.model_validate_json(content)
        return content


class AnthropicProvider(LLMProvider):
    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        # Stub
        pass
        
    def generate(self, prompt: str, schema: Optional[BaseModel] = None) -> Any:
        raise NotImplementedError()
        
    async def agenerate(self, prompt: str, schema: Optional[BaseModel] = None) -> Any:
        raise NotImplementedError()


def create_provider(config: ProviderConfig) -> LLMProvider:
    provider_map = {
        "gemini": GeminiProvider,
        "openai": OpenAIProvider,
        "vllm": OpenAIProvider, # vLLM uses OpenAI compatible API
        "ollama": OpenAIProvider, # Ollama uses OpenAI compatible API
        "anthropic": AnthropicProvider
    }
    
    if config.provider_name.lower() not in provider_map:
        raise ValueError(f"Unsupported provider: {config.provider_name}")
        
    return provider_map[config.provider_name.lower()](config)
