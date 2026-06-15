import json
import re
import time
import asyncio
from typing import Dict, List, Optional, Any, Callable, Generator
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

from src.llm_core import LLMCore, LLMResponse, ModelRole


class AgentStatus(Enum):
    IDLE = "idle"
    THINKING = "thinking"
    TOOL_CALLING = "tool_calling"
    EXECUTING = "executing"
    WAITING = "waiting"
    COMPLETE = "complete"
    ERROR = "error"


@dataclass
class ToolResult:
    tool_name: str
    parameters: Dict[str, Any]
    result: Any
    success: bool
    execution_time_ms: float
    error: Optional[str] = None


@dataclass
class TurnContext:
    user_message: str
    system_prompt: str
    conversation_history: List[Dict[str, str]] = field(default_factory=list)
    tools: List[Dict[str, Any]] = field(default_factory=list)
    model_override: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 8192
    max_turns: int = 10


@dataclass
class AgentTurn:
    turn_number: int
    status: AgentStatus
    llm_response: Optional[LLMResponse] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    tool_results: List[ToolResult] = field(default_factory=list)
    final_response: Optional[str] = None
    error: Optional[str] = None


class ToolExecutor:
    def __init__(self):
        self._tools = {}
    
    def register(self, name: str, func: Callable, description: str = ""):
        self._tools[name] = {
            "func": func,
            "description": description
        }
    
    def execute(self, tool_name: str, parameters: Dict[str, Any]) -> ToolResult:
        if tool_name not in self._tools:
            return ToolResult(
                tool_name=tool_name,
                parameters=parameters,
                result=None,
                success=False,
                execution_time_ms=0,
                error=f"Unknown tool: {tool_name}"
            )
        
        start_time = time.time()
        try:
            func = self._tools[tool_name]["func"]
            if asyncio.iscoroutinefunction(func):
                result = asyncio.get_event_loop().run_until_complete(func(**parameters))
            else:
                result = func(**parameters)
            execution_time = (time.time() - start_time) * 1000
            return ToolResult(
                tool_name=tool_name,
                parameters=parameters,
                result=result,
                success=True,
                execution_time_ms=execution_time
            )
        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            return ToolResult(
                tool_name=tool_name,
                parameters=parameters,
                result=None,
                success=False,
                execution_time_ms=execution_time,
                error=str(e)
            )
    
    def list_tools(self) -> List[str]:
        return list(self._tools.keys())


class AgentLoop:
    def __init__(
        self,
        llm_core: LLMCore,
        tool_executor: ToolExecutor = None,
        system_prompt: str = None,
        max_turns: int = 10
    ):
        self.llm = llm_core
        self.tool_executor = tool_executor or ToolExecutor()
        self.system_prompt = system_prompt or self._default_system_prompt()
        self.max_turns = max_turns
        self._code_indicators = [
            "python", "javascript", "code", "function", "debug",
            "implement", "write code", "bash", "shell", "terminal",
            "execute", "run", "script", "programming", "compile"
        ]
    
    def _default_system_prompt(self) -> str:
        return """You are a helpful AI assistant. You have access to various tools to help solve problems.

When you need to use a tool, respond with:
<tool_call>
{tool_name}
{{"param1": "value1", "param2": "value2"}}
</tool_call>

Available tools will be provided. Always try to use tools when appropriate for complex tasks."""
    
    def _should_use_coding_model(self, context: TurnContext) -> bool:
        combined = context.user_message + " " + context.system_prompt
        combined_lower = combined.lower()
        for indicator in self._code_indicators:
            if indicator in combined_lower:
                return True
        return False
    
    def _get_model_for_context(self, context: TurnContext) -> str:
        if context.model_override:
            return context.model_override
        
        if self._should_use_coding_model(context):
            return self.llm.router.coding_model
        
        return self.llm.router.brain_model
    
    def _build_messages(self, context: TurnContext, turns: List[AgentTurn]) -> List[Dict[str, str]]:
        messages = []
        
        if context.system_prompt:
            tools_section = ""
            if context.tools:
                tools_section = "\n\n" + "\n".join([
                    f"- {t.get('name')}: {t.get('description', '')}"
                    for t in context.tools
                ])
            system_with_tools = context.system_prompt + tools_section
            messages.append({"role": "system", "content": system_with_tools})
        
        for turn in turns:
            if turn.llm_response:
                messages.append({
                    "role": "assistant",
                    "content": turn.llm_response.content
                })
            
            for tool_result in turn.tool_results:
                result_content = json.dumps(tool_result.result) if tool_result.result else tool_result.error
                messages.append({
                    "role": "user",
                    "content": f"[Tool Result: {tool_result.tool_name}]\n{result_content}"
                })
        
        if context.conversation_history:
            for msg in context.conversation_history[-10:]:
                messages.append({
                    "role": msg.get("role", "user"),
                    "content": msg.get("content", "")
                })
        
        messages.append({"role": "user", "content": context.user_message})
        
        return messages
    
    def _parse_tool_calls(self, response: str) -> List[Dict[str, Any]]:
        tool_calls = []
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
            
            if tool_name in self.tool_executor.list_tools():
                tool_calls.append({"name": tool_name, "parameters": params})
        
        return tool_calls
    
    def _format_tool_results(self, results: List[ToolResult]) -> str:
        formatted = []
        for result in results:
            if result.success:
                formatted.append(f"[{result.tool_name}] Success: {result.result}")
            else:
                formatted.append(f"[{result.tool_name}] Error: {result.error}")
        return "\n\n".join(formatted)
    
    def execute_turn(
        self,
        context: TurnContext,
        turn: AgentTurn,
        on_stream: Callable[[str], None] = None
    ) -> AgentTurn:
        turn.status = AgentStatus.THINKING
        
        model = self._get_model_for_context(context)
        
        try:
            if on_stream:
                response = ""
                for chunk in self.llm.stream_complete(
                    prompt=context.user_message,
                    model=model,
                    system=context.system_prompt,
                    temperature=context.temperature,
                    max_tokens=context.max_tokens,
                    context=[m for m in context.conversation_history[-10:]] if context.conversation_history else None
                ):
                    response += chunk
                    on_stream(chunk)
                
                response = LLMResponse(
                    content=response,
                    model=model,
                    finish_reason="stop",
                    latency_ms=0,
                    tokens_used=len(response.split())
                )
            else:
                response = self.llm.complete(
                    prompt=context.user_message,
                    model=model,
                    system=context.system_prompt,
                    temperature=context.temperature,
                    max_tokens=context.max_tokens,
                    context=[m for m in context.conversation_history[-10:]] if context.conversation_history else None
                )
            
            turn.llm_response = response
            
            tool_calls = self._parse_tool_calls(response.content)
            turn.tool_calls = tool_calls
            
            if tool_calls:
                turn.status = AgentStatus.TOOL_CALLING
                for tool_call in tool_calls:
                    result = self.tool_executor.execute(
                        tool_call["name"],
                        tool_call["parameters"]
                    )
                    turn.tool_results.append(result)
                turn.status = AgentStatus.EXECUTING
            else:
                turn.final_response = response.content
                turn.status = AgentStatus.COMPLETE
                
        except Exception as e:
            turn.status = AgentStatus.ERROR
            turn.error = str(e)
        
        return turn
    
    def run(
        self,
        user_message: str,
        system_prompt: str = None,
        conversation_history: List[Dict[str, str]] = None,
        tools: List[Dict[str, Any]] = None,
        model_override: str = None,
        stream_callback: Callable[[str], None] = None,
        on_turn_complete: Callable[[AgentTurn], None] = None
    ) -> Generator[AgentTurn, None, AgentTurn]:
        context = TurnContext(
            user_message=user_message,
            system_prompt=system_prompt or self.system_prompt,
            conversation_history=conversation_history or [],
            tools=tools or [],
            model_override=model_override
        )
        
        turns = []
        
        for turn_num in range(self.max_turns):
            turn = AgentTurn(
                turn_number=turn_num + 1,
                status=AgentStatus.IDLE
            )
            
            self.execute_turn(context, turn, on_stream=stream_callback)
            
            turns.append(turn)
            
            if on_turn_complete:
                on_turn_complete(turn)
            
            if turn.status == AgentStatus.COMPLETE or turn.status == AgentStatus.ERROR:
                yield turn
                break
            
            context.conversation_history.append({
                "role": "assistant",
                "content": turn.llm_response.content if turn.llm_response else ""
            })
            
            if turn.tool_results:
                context.user_message = self._format_tool_results(turn.tool_results)
        
        final_turn = turns[-1] if turns else AgentTurn(1, AgentStatus.ERROR, error="No turns executed")
        yield final_turn
    
    def run_single(self, user_message: str, **kwargs) -> AgentTurn:
        result = None
        for turn in self.run(user_message, **kwargs):
            result = turn
        return result


class PipelineStep:
    def __init__(
        self,
        step_id: str,
        agent_name: str,
        instructions: str,
        model: str = None,
        tools: List[str] = None,
        condition: str = None
    ):
        self.step_id = step_id
        self.agent_name = agent_name
        self.instructions = instructions
        self.model = model
        self.tools = tools or []
        self.condition = condition


class AgentHandoff:
    def __init__(
        self,
        from_agent: str,
        to_agent: str,
        context_keys: List[str] = None
    ):
        self.from_agent = from_agent
        self.to_agent = to_agent
        self.context_keys = context_keys or []