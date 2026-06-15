import requests
import json
import time
from typing import Dict, List, Optional, Any, Generator, Callable
from dataclasses import dataclass
from enum import Enum


class ModelRole(Enum):
    BRAIN = "brain"
    CODING = "coding"
    VISION = "vision"
    GENERAL = "general"


@dataclass
class LLMResponse:
    content: str
    model: str
    finish_reason: str
    latency_ms: float
    tokens_used: int = 0
    thinking: Optional[str] = None


class LLMError(Exception):
    def __init__(self, message: str, status_code: int = None):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


class ModelRouter:
    def __init__(
        self,
        brain_model: str = "qwen2.5:14b",
        coding_model: str = "qwen2.5-coder:7b",
        vision_model: str = "qwen2.5-vl:7b",
        base_url: str = "http://localhost:11434"
    ):
        self.brain_model = brain_model
        self.coding_model = coding_model
        self.vision_model = vision_model
        self.base_url = base_url.rstrip("/")
        self._code_indicators = [
            "python", "javascript", "code", "function", "script",
            "debug", "implement", "write code", "programming",
            "bash", "shell", "terminal", "execute", "run command"
        ]
    
    def get_model_for_task(self, task_description: str = "") -> str:
        task_lower = task_description.lower()
        for indicator in self._code_indicators:
            if indicator in task_lower:
                return self.coding_model
        return self.brain_model
    
    def get_model_for_role(self, role: ModelRole) -> str:
        if role == ModelRole.BRAIN:
            return self.brain_model
        elif role == ModelRole.CODING:
            return self.coding_model
        elif role == ModelRole.VISION:
            return self.vision_model
        return self.brain_model
    
    def set_model(self, role: ModelRole, model: str):
        if role == ModelRole.BRAIN:
            self.brain_model = model
        elif role == ModelRole.CODING:
            self.coding_model = model
        elif role == ModelRole.VISION:
            self.vision_model = model


class LLMCore:
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        default_model: str = "qwen2.5:14b",
        timeout: int = 120,
        max_retries: int = 3
    ):
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout
        self.max_retries = max_retries
        self.router = ModelRouter(base_url=base_url)
    
    def _make_request(
        self,
        endpoint: str,
        data: Dict[str, Any],
        stream: bool = False
    ) -> requests.Response:
        url = f"{self.base_url}{endpoint}"
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    url,
                    json=data,
                    stream=stream,
                    timeout=self.timeout
                )
                response.raise_for_status()
                return response
            except requests.exceptions.RequestException as e:
                if attempt == self.max_retries - 1:
                    raise LLMError(f"Request failed after {self.max_retries} attempts: {str(e)}")
                time.sleep(1 * (attempt + 1))
        raise LLMError("Request failed")
    
    def complete(
        self,
        prompt: str,
        model: str = None,
        system: str = None,
        temperature: float = 0.7,
        max_tokens: int = 8192,
        stop: List[str] = None,
        context: List[Dict[str, str]] = None
    ) -> LLMResponse:
        model = model or self.default_model
        
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        
        if context:
            for msg in context:
                messages.append({
                    "role": msg.get("role", "user"),
                    "content": msg.get("content", "")
                })
        
        messages.append({"role": "user", "content": prompt})
        
        start_time = time.time()
        
        try:
            response = self._make_request(
                "/api/chat",
                {
                    "model": model,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                        "stop": stop or []
                    }
                }
            )
            
            result = response.json()
            latency_ms = (time.time() - start_time) * 1000
            
            content = result.get("message", {}).get("content", "")
            finish_reason = result.get("done_reason", "stop")
            tokens_used = result.get("eval_count", 0)
            
            thinking = None
            if "think" in content.lower()[:100]:
                parts = content.split("</think>", 1) if "</think>" in content else content.split("[/think]", 1)
                if len(parts) > 1:
                    thinking = parts[0].replace("<think>", "").replace("[/think]", "").strip()
                    content = parts[1].strip()
            
            return LLMResponse(
                content=content,
                model=model,
                finish_reason=finish_reason,
                latency_ms=latency_ms,
                tokens_used=tokens_used,
                thinking=thinking
            )
            
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                raise LLMError(f"Model '{model}' not found. Please pull the model first.", 404)
            raise LLMError(f"HTTP error: {str(e)}", e.response.status_code)
        except Exception as e:
            raise LLMError(f"Completion error: {str(e)}")
    
    def stream_complete(
        self,
        prompt: str,
        model: str = None,
        system: str = None,
        temperature: float = 0.7,
        max_tokens: int = 8192,
        stop: List[str] = None,
        context: List[Dict[str, str]] = None,
        on_token: Callable[[str], None] = None
    ) -> Generator[str, None, None]:
        model = model or self.default_model
        
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        
        if context:
            for msg in context:
                messages.append({
                    "role": msg.get("role", "user"),
                    "content": msg.get("content", "")
                })
        
        messages.append({"role": "user", "content": prompt})
        
        try:
            response = self._make_request(
                "/api/chat",
                {
                    "model": model,
                    "messages": messages,
                    "stream": True,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                        "stop": stop or []
                    }
                },
                stream=True
            )
            
            for line in response.iter_lines():
                if line:
                    try:
                        data = json.loads(line)
                        if "message" in data:
                            content = data["message"].get("content", "")
                            if content:
                                if on_token:
                                    on_token(content)
                                yield content
                        if data.get("done", False):
                            break
                    except json.JSONDecodeError:
                        continue
                        
        except Exception as e:
            raise LLMError(f"Stream error: {str(e)}")
    
    def generate_image(
        self,
        prompt: str,
        model: str = None,
        size: str = "512x512"
    ) -> Dict[str, Any]:
        model = model or self.default_model
        
        try:
            response = self._make_request(
                "/api/generate",
                {
                    "model": model,
                    "prompt": prompt,
                    "stream": False
                }
            )
            return {"success": True, "response": response.json()}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def check_health(self) -> bool:
        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=5
            )
            return response.status_code == 200
        except:
            return False
    
    def list_models(self) -> List[str]:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                data = response.json()
                return [m["name"] for m in data.get("models", [])]
            return []
        except:
            return []
    
    def pull_model(self, model: str, progress_callback: Callable[[float, str], None] = None) -> bool:
        try:
            response = requests.post(
                f"{self.base_url}/api/pull",
                json={"name": model},
                stream=True,
                timeout=3600
            )
            
            for line in response.iter_lines():
                if line:
                    try:
                        data = json.loads(line)
                        status = data.get("status", "")
                        progress = data.get("progress", 0)
                        if progress_callback:
                            progress_callback(progress, status)
                    except json.JSONDecodeError:
                        continue
            return True
        except:
            return False


class OllamaIntegration:
    def __init__(self, llm_core: LLMCore):
        self.llm = llm_core
        self.tools = {
            "bash": {
                "name": "bash",
                "description": "Execute bash commands in a sandboxed environment",
                "parameters": {
                    "command": {"type": "string", "description": "The command to execute"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds", "default": 30}
                }
            },
            "python": {
                "name": "python",
                "description": "Execute Python code",
                "parameters": {
                    "code": {"type": "string", "description": "Python code to execute"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds", "default": 30}
                }
            },
            "search": {
                "name": "search",
                "description": "Search the web for information",
                "parameters": {
                    "query": {"type": "string", "description": "Search query"},
                    "limit": {"type": "integer", "description": "Number of results", "default": 5}
                }
            },
            "file_read": {
                "name": "file_read",
                "description": "Read contents of a file",
                "parameters": {
                    "path": {"type": "string", "description": "File path to read"}
                }
            },
            "file_write": {
                "name": "file_write",
                "description": "Write content to a file",
                "parameters": {
                    "path": {"type": "string", "description": "File path to write to"},
                    "content": {"type": "string", "description": "Content to write"}
                }
            }
        }
    
    def format_tools_for_prompt(self) -> str:
        tool_descriptions = ["Available tools:"]
        for name, tool in self.tools.items():
            params = ", ".join([
                f"{p}: {info['description']}"
                for p, info in tool["parameters"].items()
            ])
            tool_descriptions.append(
                f"\n- {tool['name']}: {tool['description']}\n  Parameters: {params}"
            )
        return "\n".join(tool_descriptions)
    
    def parse_tool_calls(self, response: str) -> List[Dict[str, Any]]:
        tool_calls = []
        
        import re
        pattern = r'<tool_call>\s*(\w+)\s*\{([^}]+)\}'
        matches = re.findall(pattern, response, re.DOTALL)
        
        for match in matches:
            tool_name = match[0]
            params_str = match[1]
            
            params = {}
            param_pattern = r'(\w+):\s*["\']([^"\']*)["\']'
            param_matches = re.findall(param_pattern, params_str)
            for key, value in param_matches:
                params[key] = value
            
            if tool_name in self.tools:
                tool_calls.append({"name": tool_name, "parameters": params})
        
        return tool_calls


def create_llm_core(settings_manager) -> LLMCore:
    return LLMCore(
        base_url=settings_manager.get_ollama_base_url(),
        default_model=settings_manager.get_default_model()
    )