from fastapi import APIRouter, HTTPException, BackgroundTasks, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from datetime import datetime
import json
import asyncio

from core.database import (
    db_get_all_agents, db_get_agent, db_create_agent, db_update_agent, db_delete_agent,
    db_get_all_pipelines, db_get_pipeline, db_create_pipeline, db_update_pipeline, db_delete_pipeline,
    db_get_agent_runs, db_get_agent_run, db_create_agent_run, db_update_agent_run,
    AgentPipeline, AgentRun
)
from core.agent_orchestrator import AgentOrchestrator, PipelineStatus
from src.llm_core import LLMCore, ModelRole
from src.settings import get_user_settings, DEFAULT_SETTINGS

router = APIRouter(prefix="/api", tags=["agents"])

orchestrator: Optional[AgentOrchestrator] = None
llm_core: Optional[LLMCore] = None


def init_routes(orch: AgentOrchestrator, llm: LLMCore):
    global orchestrator, llm_core
    orchestrator = orch
    llm_core = llm


class AgentCreateRequest(BaseModel):
    name: str
    role: str
    instructions: str = ""
    model: Optional[str] = None
    tools: List[str] = []
    owner: Optional[int] = None


class AgentUpdateRequest(BaseModel):
    name: Optional[str] = None
    role: Optional[str] = None
    instructions: Optional[str] = None
    model: Optional[str] = None
    tools: Optional[List[str]] = None
    is_active: Optional[bool] = None


class PipelineCreateRequest(BaseModel):
    name: str
    description: str = ""
    definition: Dict[str, Any] = {}
    owner: Optional[int] = None


class PipelineUpdateRequest(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    definition: Optional[Dict[str, Any]] = None
    is_active: Optional[bool] = None


class PipelineRunRequest(BaseModel):
    pipeline_id: int
    input_data: str = ""


class SettingsUpdateRequest(BaseModel):
    brain_model: Optional[str] = None
    coding_model: Optional[str] = None
    vision_model: Optional[str] = None
    agent_monitoring_enabled: Optional[bool] = None
    log_level: Optional[str] = None
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    ollama_base_url: Optional[str] = None


@router.get("/agents")
async def list_agents(owner: Optional[int] = None):
    agents = db_get_all_agents(owner)
    return {"agents": [a.to_dict() for a in agents]}


@router.get("/agents/{agent_id}")
async def get_agent(agent_id: int):
    agent = db_get_agent(agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    return agent.to_dict()


@router.post("/agents")
async def create_agent(request: AgentCreateRequest):
    agent = db_create_agent(
        name=request.name,
        role=request.role,
        instructions=request.instructions,
        model=request.model,
        owner=request.owner,
        tools=request.tools
    )
    return agent.to_dict()


@router.put("/agents/{agent_id}")
async def update_agent(agent_id: int, request: AgentUpdateRequest):
    agent = db_get_agent(agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    
    db_update_agent(
        agent_id,
        name=request.name,
        role=request.role,
        instructions=request.instructions,
        model=request.model,
        tools=request.tools,
        is_active=request.is_active
    )
    
    updated = db_get_agent(agent_id)
    return updated.to_dict()


@router.delete("/agents/{agent_id}")
async def delete_agent(agent_id: int):
    agent = db_get_agent(agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    
    db_delete_agent(agent_id)
    return {"success": True, "message": "Agent deleted"}


@router.get("/pipelines")
async def list_pipelines(owner: Optional[int] = None):
    pipelines = db_get_all_pipelines(owner)
    return {"pipelines": [p.to_dict() for p in pipelines]}


@router.get("/pipelines/{pipeline_id}")
async def get_pipeline(pipeline_id: int):
    pipeline = db_get_pipeline(pipeline_id)
    if not pipeline:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    return pipeline.to_dict()


@router.post("/pipelines")
async def create_pipeline(request: PipelineCreateRequest):
    pipeline = db_create_pipeline(
        name=request.name,
        description=request.description,
        definition=request.definition,
        owner=request.owner
    )
    return pipeline.to_dict()


@router.put("/pipelines/{pipeline_id}")
async def update_pipeline(pipeline_id: int, request: PipelineUpdateRequest):
    pipeline = db_get_pipeline(pipeline_id)
    if not pipeline:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    
    db_update_pipeline(
        pipeline_id,
        name=request.name,
        description=request.description,
        definition=request.definition,
        is_active=request.is_active
    )
    
    updated = db_get_pipeline(pipeline_id)
    return updated.to_dict()


@router.delete("/pipelines/{pipeline_id}")
async def delete_pipeline(pipeline_id: int):
    pipeline = db_get_pipeline(pipeline_id)
    if not pipeline:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    
    db_delete_pipeline(pipeline_id)
    return {"success": True, "message": "Pipeline deleted"}


@router.post("/pipelines/{pipeline_id}/run")
async def run_pipeline(pipeline_id: int, background_tasks: BackgroundTasks):
    pipeline = db_get_pipeline(pipeline_id)
    if not pipeline:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    
    run = db_create_agent_run(pipeline_id)
    
    if orchestrator is None:
        raise HTTPException(status_code=500, detail="Orchestrator not initialized")
    
    async def execute():
        try:
            result = await orchestrator.execute_pipeline(pipeline_id)
            return result
        except Exception as e:
            db_update_agent_run(run.id, status="error", error_message=str(e))
            return None
    
    background_tasks.add_task(execute)
    
    return {
        "run_id": run.id,
        "pipeline_id": pipeline_id,
        "status": "starting",
        "message": "Pipeline execution started in background"
    }


@router.post("/pipelines/run")
async def run_pipeline_with_data(request: PipelineRunRequest, background_tasks: BackgroundTasks):
    pipeline = db_get_pipeline(request.pipeline_id)
    if not pipeline:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    
    run = db_create_agent_run(request.pipeline_id)
    
    if orchestrator is None:
        raise HTTPException(status_code=500, detail="Orchestrator not initialized")
    
    async def execute():
        try:
            result = await orchestrator.execute_pipeline(
                request.pipeline_id,
                input_data=request.input_data
            )
            return result
        except Exception as e:
            db_update_agent_run(run.id, status="error", error_message=str(e))
            return None
    
    background_tasks.add_task(execute)
    
    return {
        "run_id": run.id,
        "pipeline_id": request.pipeline_id,
        "status": "starting",
        "message": "Pipeline execution started"
    }


@router.get("/runs")
async def list_runs(
    pipeline_id: Optional[int] = None,
    status: Optional[str] = None,
    limit: int = 50
):
    runs = db_get_agent_runs(pipeline_id=pipeline_id, status=status, limit=limit)
    return {"runs": [r.to_dict() for r in runs]}


@router.get("/runs/{run_id}")
async def get_run(run_id: int):
    run = db_get_agent_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return run.to_dict()


@router.get("/runs/{run_id}/metrics")
async def get_run_metrics(run_id: int):
    if orchestrator is None:
        raise HTTPException(status_code=500, detail="Orchestrator not initialized")
    
    metrics = orchestrator.get_run_metrics(run_id)
    if not metrics:
        raise HTTPException(status_code=404, detail="Run not found")
    return metrics


@router.delete("/runs/{run_id}/cancel")
async def cancel_run(run_id: int):
    if orchestrator is None:
        raise HTTPException(status_code=500, detail="Orchestrator not initialized")
    
    orchestrator.cancel_run(run_id)
    return {"success": True, "message": "Run cancellation requested"}


@router.get("/monitoring")
async def get_monitoring_dashboard():
    if orchestrator is None:
        raise HTTPException(status_code=500, detail="Orchestrator not initialized")
    
    recent_runs = orchestrator.get_recent_runs(limit=50)
    
    active_runs = [r for r in recent_runs if r.status == "running"]
    completed_runs = [r for r in recent_runs if r.status in ("success", "error")]
    
    total_runs = len(recent_runs)
    successful = sum(1 for r in recent_runs if r.status == "success")
    
    avg_duration = 0
    avg_tokens = 0
    if completed_runs:
        durations = [r.metrics.get("total_duration_ms", 0) for r in completed_runs if r.metrics]
        tokens = [r.metrics.get("total_tokens", 0) for r in completed_runs if r.metrics]
        avg_duration = sum(durations) / len(durations) if durations else 0
        avg_tokens = sum(tokens) / len(tokens) if tokens else 0
    
    pipelines = db_get_all_pipelines()
    pipeline_stats = {}
    for p in pipelines:
        perf = orchestrator.get_pipeline_performance(p.id, limit=10)
        pipeline_stats[p.id] = {
            "name": p.name,
            "stats": perf
        }
    
    return {
        "overview": {
            "total_runs": total_runs,
            "active_runs": len(active_runs),
            "completed_runs": len(completed_runs),
            "successful_runs": successful,
            "success_rate": (successful / total_runs * 100) if total_runs > 0 else 0,
            "avg_duration_ms": avg_duration,
            "avg_tokens": avg_tokens
        },
        "recent_runs": [r.to_dict() for r in recent_runs[:20]],
        "pipeline_stats": pipeline_stats,
        "available_models": {
            "brain": llm_core.router.brain_model if llm_core else "qwen2.5:14b",
            "coding": llm_core.router.coding_model if llm_core else "qwen2.5-coder:7b",
            "vision": llm_core.router.vision_model if llm_core else "qwen2.5-vl:7b"
        } if llm_core else {}
    }


@router.get("/settings")
async def get_agent_settings(user_id: Optional[int] = None):
    settings = get_user_settings(user_id) if user_id else get_user_settings(1)
    return {
        "brain_model": settings.get_brain_model(),
        "coding_model": settings.get_coding_model(),
        "vision_model": settings.get_vision_model(),
        "agent_monitoring_enabled": settings.is_monitoring_enabled(),
        "log_level": settings.get_log_level(),
        "ollama_base_url": settings.get_ollama_base_url()
    }


@router.put("/settings")
async def update_agent_settings(request: SettingsUpdateRequest, user_id: Optional[int] = None):
    settings = get_user_settings(user_id) if user_id else get_user_settings(1)
    
    updates = {}
    if request.brain_model is not None:
        updates["brain_model"] = request.brain_model
        if llm_core:
            llm_core.router.brain_model = request.brain_model
    if request.coding_model is not None:
        updates["coding_model"] = request.coding_model
        if llm_core:
            llm_core.router.coding_model = request.coding_model
    if request.vision_model is not None:
        updates["vision_model"] = request.vision_model
        if llm_core:
            llm_core.router.vision_model = request.vision_model
    if request.agent_monitoring_enabled is not None:
        updates["agent_monitoring_enabled"] = request.agent_monitoring_enabled
    if request.log_level is not None:
        updates["log_level"] = request.log_level
    if request.max_tokens is not None:
        updates["max_tokens"] = request.max_tokens
    if request.temperature is not None:
        updates["temperature"] = request.temperature
    if request.ollama_base_url is not None:
        updates["ollama_base_url"] = request.ollama_base_url
        if llm_core:
            llm_core.base_url = request.ollama_base_url
    
    settings.update(updates)
    settings.save()
    
    return {"success": True, "settings": updates}


@router.get("/tools")
async def list_tools():
    if orchestrator is None:
        return {"tools": []}
    return {"tools": orchestrator.list_available_tools()}


@router.get("/models")
async def list_models():
    if llm_core is None:
        return {"models": [], "available_models": []}
    
    try:
        models = llm_core.list_models()
        return {
            "models": models,
            "available_models": {
                "brain": llm_core.router.brain_model,
                "coding": llm_core.router.coding_model,
                "vision": llm_core.router.vision_model
            }
        }
    except:
        return {
            "models": [],
            "available_models": {
                "brain": llm_core.router.brain_model,
                "coding": llm_core.router.coding_model,
                "vision": llm_core.router.vision_model
            }
        }


@router.post("/models/pull")
async def pull_model(model_name: str):
    if llm_core is None:
        raise HTTPException(status_code=500, detail="LLM core not initialized")
    
    def progress_callback(progress, status):
        pass
    
    success = llm_core.pull_model(model_name, progress_callback)
    
    return {"success": success, "message": f"Model {model_name} pulled successfully" if success else "Failed to pull model"}


@router.post("/pipelines/{pipeline_id}/duplicate")
async def duplicate_pipeline(pipeline_id: int, new_name: Optional[str] = None):
    pipeline = db_get_pipeline(pipeline_id)
    if not pipeline:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    
    name = new_name or f"{pipeline.name} (Copy)"
    
    new_pipeline = db_create_pipeline(
        name=name,
        description=pipeline.description,
        definition=pipeline.definition,
        owner=pipeline.owner
    )
    
    return new_pipeline.to_dict()