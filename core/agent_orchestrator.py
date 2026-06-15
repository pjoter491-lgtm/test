import json
import asyncio
import time
import re
from typing import Dict, List, Optional, Any, Callable, Generator
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from concurrent.futures import ThreadPoolExecutor

from core.database import (
    db_get_pipeline, db_create_agent_run, db_update_agent_run,
    db_get_agent_run, db_get_agent_runs, AgentPipeline, AgentRun
)
from src.agent_loop import AgentLoop, TurnContext, AgentTurn, ToolExecutor, AgentStatus
from src.llm_core import LLMCore, ModelRole


class PipelineStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass
class StepResult:
    step_id: str
    agent_name: str
    status: PipelineStatus
    output: Optional[str] = None
    error: Optional[str] = None
    start_time: datetime = None
    end_time: datetime = None
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineExecutionResult:
    pipeline_id: int
    pipeline_name: str
    status: PipelineStatus
    steps: List[StepResult]
    total_duration_ms: float
    total_tokens: int = 0
    error: Optional[str] = None
    started_at: datetime = None
    finished_at: datetime = None


class BaseAgent:
    def __init__(self, name: str, role: str, instructions: str, model: str):
        self.name = name
        self.role = role
        self.instructions = instructions
        self.model = model

    async def execute(self, orchestrator, input_data: str, tools: List[str] = None) -> str:
        loop = AgentLoop(
            llm_core=orchestrator.llm,
            tool_executor=orchestrator.tool_executor,
            system_prompt=self.instructions
        )
        
        turn = await asyncio.get_event_loop().run_in_executor(
            orchestrator._executor,
            loop.run_single,
            input_data,
            None, # conversation_history
            None, # tools
            self.model
        )
        
        if turn.status == AgentStatus.ERROR:
            raise Exception(f"Agent {self.name} failed: {turn.error}")
        
        return turn.final_response or turn.llm_response.content if turn.llm_response else ""


class BrainAgent(BaseAgent):
    def __init__(self, model: str):
        super().__init__(
            "BrainAgent", 
            "brain", 
            "You are the Brain agent. Analyze the task and determine the best approach. Break down complex problems into smaller steps.",
            model
        )


class CodingAgent(BaseAgent):
    def __init__(self, model: str):
        super().__init__(
            "CodingAgent", 
            "coder", 
            "You are the Coding agent. Implement the solution based on the plan from the Brain agent. Write clean, efficient code.",
            model
        )


class VisionAgent(BaseAgent):
    def __init__(self, model: str):
        super().__init__(
            "VisionAgent", 
            "vision", 
            "You are the Vision agent. Analyze visual information and describe it accurately.",
            model
        )


class AgentOrchestrator:
    def __init__(
        self,
        llm_core: LLMCore,
        tool_executor: ToolExecutor = None,
        max_concurrent_steps: int = 1
    ):
        self.llm = llm_core
        self.tool_executor = tool_executor or ToolExecutor()
        self.max_concurrent_steps = max_concurrent_steps
        self._active_runs: Dict[int, PipelineExecutionResult] = {}
        self._cancelled_runs: set = set()
        self._executor = ThreadPoolExecutor(max_workers=4)
        
        # Initialize specialized agents
        self.brain_agent = BrainAgent(self.llm.router.brain_model)
        self.coding_agent = CodingAgent(self.llm.router.coding_model)
        self.vision_agent = VisionAgent(self.llm.router.vision_model)
    
    async def decompose_task(self, prompt: str) -> List[Dict[str, Any]]:
        """A lead agent analyzes the user prompt and breaks it into sub-tasks."""
        decomposition_prompt = f"""
        Analyze the following user task and break it down into sub-tasks for a multi-agent system.
        Each sub-task should specify:
        - id: a unique identifier
        - agent_role: one of [brain, coder, vision]
        - instructions: specific instructions for the agent
        - dependencies: list of task IDs that must be completed before this one
        
        User Task: {prompt}
        
        Respond with a JSON list of sub-tasks.
        """
        
        response = self.llm.complete(
            prompt=decomposition_prompt,
            model=self.llm.router.brain_model,
            system="You are a task decomposer. Always respond with valid JSON."
        )
        
        try:
            # Extract JSON from response
            json_match = re.search(r'\[.*\]', response.content, re.DOTALL)
            if json_match:
                tasks = json.loads(json_match.group(0))
                return tasks
            else:
                # Fallback to a single brain task if JSON not found
                return [{
                    "id": "task_1",
                    "agent_role": "brain",
                    "instructions": prompt,
                    "dependencies": []
                }]
        except Exception as e:
            print(f"Error decomposing task: {e}")
            return [{
                "id": "task_1",
                "agent_role": "brain",
                "instructions": prompt,
                "dependencies": []
            }]

    async def execute_task(self, prompt: str) -> Dict[str, Any]:
        """Execute a multi-agent task based on a user prompt."""
        sub_tasks = await self.decompose_task(prompt)
        
        results = {}
        completed_tasks = set()
        
        # For simplicity, execute tasks sequentially for now, respecting dependencies
        while len(completed_tasks) < len(sub_tasks):
            task_to_run = None
            for task in sub_tasks:
                if task["id"] not in completed_tasks:
                    deps = task.get("dependencies", [])
                    if all(dep in completed_tasks for dep in deps):
                        task_to_run = task
                        break
            
            if not task_to_run:
                break
                
            role = task_to_run["agent_role"]
            agent = self.brain_agent
            if role == "coder":
                agent = self.coding_agent
            elif role == "vision":
                agent = self.vision_agent
            
            # Combine input data from dependencies
            input_data = task_to_run["instructions"]
            for dep in task_to_run.get("dependencies", []):
                input_data += f"\n\nContext from {dep}:\n{results[dep]}"
            
            output = await agent.execute(self, input_data)
            results[task_to_run["id"]] = output
            completed_tasks.add(task_to_run["id"])
            
        return results

    def _parse_pipeline_definition(self, pipeline: AgentPipeline) -> Dict[str, Any]:
        return pipeline.definition
    
    def _get_step_tools(self, step: Dict[str, Any], available_tools: Dict[str, Callable]) -> List[Dict[str, Any]]:
        step_tools = step.get("tools", [])
        if not step_tools:
            return []
        
        result = []
        for tool_name in step_tools:
            if tool_name in available_tools:
                result.append({
                    "name": tool_name,
                    "description": available_tools[tool_name].__doc__ or f"Tool: {tool_name}"
                })
        return result
    
    def _route_model_for_step(self, step: Dict[str, Any]) -> Optional[str]:
        step_type = step.get("type", "").lower()
        agent_role = step.get("role", "").lower()
        
        if agent_role == "coder" or step_type == "coding":
            return self.llm.router.coding_model
        elif agent_role == "vision" or step_type == "vision":
            return self.llm.router.vision_model
        elif agent_role == "brain" or step_type == "brain":
            return self.llm.router.brain_model
        
        instructions = step.get("instructions", "").lower()
        if any(kw in instructions for kw in ["code", "python", "javascript", "debug"]):
            return self.llm.router.coding_model
        
        return self.llm.router.brain_model
    
    def _execute_step_sync(
        self,
        step: Dict[str, Any],
        context: Dict[str, Any],
        run_id: int
    ) -> StepResult:
        step_id = step.get("id", step.get("step_id", "unknown"))
        agent_name = step.get("agent_name", step.get("name", "unknown"))
        
        result = StepResult(
            step_id=step_id,
            agent_name=agent_name,
            status=PipelineStatus.PENDING,
            start_time=datetime.now()
        )
        
        try:
            db_update_agent_run(run_id, status="running")
            step_logs = []
            
            instructions = step.get("instructions", "")
            input_data = context.get("input", "")
            
            if step.get("input_source") == "previous_step":
                prev_step_id = step.get("previous_step_id")
                if prev_step_id and prev_step_id in context.get("step_outputs", {}):
                    input_data = context["step_outputs"][prev_step_id].get("output", "")
            
            combined_input = f"{input_data}\n\n{step.get('prompt_template', '')}".strip()
            
            model = self._route_model_for_step(step)
            
            loop = AgentLoop(
                llm_core=self.llm,
                tool_executor=self.tool_executor,
                system_prompt=instructions
            )
            
            step_logs.append({
                "timestamp": datetime.now().isoformat(),
                "event": "step_started",
                "model": model
            })
            
            turn = loop.run_single(
                user_message=combined_input,
                model_override=model
            )
            
            if turn.status == AgentStatus.ERROR:
                result.status = PipelineStatus.ERROR
                result.error = turn.error
                result.end_time = datetime.now()
            else:
                result.status = PipelineStatus.SUCCESS
                result.output = turn.final_response or turn.llm_response.content if turn.llm_response else None
                
                if turn.llm_response:
                    result.metrics = {
                        "tokens_used": turn.llm_response.tokens_used,
                        "latency_ms": turn.llm_response.latency_ms,
                        "model": turn.llm_response.model
                    }
                
                context["step_outputs"][step_id] = {
                    "output": result.output,
                    "metrics": result.metrics
                }
                
                step_logs.append({
                    "timestamp": datetime.now().isoformat(),
                    "event": "step_completed",
                    "output_length": len(result.output) if result.output else 0
                })
            
            result.end_time = datetime.now()
            result.metrics["duration_ms"] = (result.end_time - result.start_time).total_seconds() * 1000
            
            current_run = db_get_agent_run(run_id)
            if current_run:
                logs = current_run.logs
                logs.extend(step_logs)
                db_update_agent_run(run_id, logs=logs)
            
        except Exception as e:
            result.status = PipelineStatus.ERROR
            result.error = str(e)
            result.end_time = datetime.now()
        
        return result
    
    async def execute_step_async(
        self,
        step: Dict[str, Any],
        context: Dict[str, Any],
        run_id: int
    ) -> StepResult:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._executor,
            self._execute_step_sync,
            step,
            context,
            run_id
        )
    
    async def execute_pipeline(
        self,
        pipeline_id: int,
        input_data: str = "",
        on_step_complete: Callable[[StepResult], None] = None,
        on_progress: Callable[[float, str], None] = None
    ) -> PipelineExecutionResult:
        pipeline = db_get_pipeline(pipeline_id)
        if not pipeline:
            raise ValueError(f"Pipeline {pipeline_id} not found")
        
        run = db_create_agent_run(pipeline_id)
        
        start_time = datetime.now()
        result = PipelineExecutionResult(
            pipeline_id=pipeline_id,
            pipeline_name=pipeline.name,
            status=PipelineStatus.RUNNING,
            steps=[],
            started_at=start_time
        )
        
        self._active_runs[run.id] = result
        
        context = {
            "input": input_data,
            "step_outputs": {},
            "pipeline_id": pipeline_id,
            "run_id": run.id
        }
        
        definition = self._parse_pipeline_definition(pipeline)
        steps = definition.get("steps", [])
        
        if on_progress:
            on_progress(0, "Starting pipeline execution...")
        
        total_steps = len(steps)
        
        try:
            for i, step in enumerate(steps):
                if run.id in self._cancelled_runs:
                    result.status = PipelineStatus.CANCELLED
                    break
                
                if on_progress:
                    on_progress((i / total_steps) * 100, f"Executing step {i + 1}/{total_steps}")
                
                step_result = await self.execute_step_async(step, context, run.id)
                result.steps.append(step_result)
                
                if on_step_complete:
                    on_step_complete(step_result)
                
                if step_result.status == PipelineStatus.ERROR:
                    result.status = PipelineStatus.ERROR
                    result.error = f"Step {step_result.step_id} failed: {step_result.error}"
                    break
                
                if on_progress:
                    on_progress(((i + 1) / total_steps) * 100, f"Completed step {i + 1}/{total_steps}")
            
            if result.status == PipelineStatus.RUNNING:
                result.status = PipelineStatus.SUCCESS
            
        except Exception as e:
            result.status = PipelineStatus.ERROR
            result.error = str(e)
        
        result.finished_at = datetime.now()
        result.total_duration_ms = (result.finished_at - start_time).total_seconds() * 1000
        
        total_tokens = sum(
            s.metrics.get("tokens_used", 0) for s in result.steps
        )
        result.total_tokens = total_tokens
        
        metrics = {
            "total_steps": len(result.steps),
            "successful_steps": sum(1 for s in result.steps if s.status == PipelineStatus.SUCCESS),
            "failed_steps": sum(1 for s in result.steps if s.status == PipelineStatus.ERROR),
            "total_tokens": total_tokens,
            "total_duration_ms": result.total_duration_ms
        }
        
        db_update_agent_run(
            run.id,
            status="success" if result.status == PipelineStatus.SUCCESS else "error",
            metrics=metrics,
            context=context,
            error_message=result.error
        )
        
        if run.id in self._active_runs:
            del self._active_runs[run.id]
        
        return result
    
    def execute_pipeline_sync(
        self,
        pipeline_id: int,
        input_data: str = "",
        on_step_complete: Callable[[StepResult], None] = None,
        on_progress: Callable[[float, str], None] = None
    ) -> PipelineExecutionResult:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(
                self.execute_pipeline(
                    pipeline_id,
                    input_data,
                    on_step_complete,
                    on_progress
                )
            )
        finally:
            loop.close()
    
    def cancel_run(self, run_id: int):
        self._cancelled_runs.add(run_id)
        db_update_agent_run(run_id, status="cancelled")
    
    def get_active_run(self, run_id: int) -> Optional[PipelineExecutionResult]:
        return self._active_runs.get(run_id)
    
    def get_recent_runs(self, limit: int = 50) -> List[AgentRun]:
        return db_get_agent_runs(limit=limit)
    
    def get_run_metrics(self, run_id: int) -> Optional[Dict[str, Any]]:
        run = db_get_agent_run(run_id)
        if run:
            return {
                "status": run.status,
                "metrics": run.metrics,
                "logs": run.logs,
                "started_at": run.started_at,
                "finished_at": run.finished_at,
                "error_message": run.error_message
            }
        return None
    
    def get_pipeline_performance(self, pipeline_id: int, limit: int = 10) -> Dict[str, Any]:
        runs = db_get_agent_runs(pipeline_id=pipeline_id, limit=limit)
        
        if not runs:
            return {
                "total_runs": 0,
                "avg_duration_ms": 0,
                "avg_tokens": 0,
                "success_rate": 0
            }
        
        total_runs = len(runs)
        successful = sum(1 for r in runs if r.status == "success")
        
        durations = []
        tokens = []
        
        for run in runs:
            if run.metrics:
                durations.append(run.metrics.get("total_duration_ms", 0))
                tokens.append(run.metrics.get("total_tokens", 0))
        
        return {
            "total_runs": total_runs,
            "successful_runs": successful,
            "failed_runs": total_runs - successful,
            "success_rate": (successful / total_runs * 100) if total_runs > 0 else 0,
            "avg_duration_ms": sum(durations) / len(durations) if durations else 0,
            "avg_tokens": sum(tokens) / len(tokens) if tokens else 0,
            "total_tokens": sum(tokens)
        }
    
    def register_tool(self, name: str, func: Callable, description: str = ""):
        self.tool_executor.register(name, func, description)
    
    def list_available_tools(self) -> List[str]:
        return self.tool_executor.list_tools()
    
    def create_default_pipeline(self, name: str, owner: int = None) -> AgentPipeline:
        from core.database import db_create_pipeline
        
        definition = {
            "steps": [
                {
                    "id": "brain_step",
                    "name": "Brain Agent",
                    "agent_name": "Brain",
                    "role": "brain",
                    "instructions": "You are the Brain agent. Analyze the task and determine the best approach. Break down complex problems into smaller steps.",
                    "tools": []
                },
                {
                    "id": "coding_step",
                    "name": "Coding Agent",
                    "agent_name": "Coding",
                    "role": "coder",
                    "instructions": "You are the Coding agent. Implement the solution based on the plan from the Brain agent. Write clean, efficient code.",
                    "tools": ["bash", "python"]
                }
            ],
            "nodes": [
                {"id": "brain_step", "type": "agent", "position": {"x": 100, "y": 100}},
                {"id": "coding_step", "type": "agent", "position": {"x": 400, "y": 100}}
            ],
            "edges": [
                {"from": "brain_step", "to": "coding_step", "label": "Execute plan"}
            ]
        }
        
        return db_create_pipeline(
            name=name,
            description="Default agent pipeline with Brain and Coding agents",
            definition=definition,
            owner=owner
        )
