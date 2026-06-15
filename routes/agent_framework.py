from fastapi import APIRouter, HTTPException, BackgroundTasks, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import json
import asyncio

from core.database import (
    db_get_all_pipelines, db_get_pipeline, db_create_pipeline, db_update_pipeline
)
from core.agent_orchestrator import AgentOrchestrator

router = APIRouter(prefix="/api/agents", tags=["agent-framework"])

orchestrator: Optional[AgentOrchestrator] = None

def init_framework(orch: AgentOrchestrator):
    global orchestrator
    orchestrator = orch

class TaskRequest(BaseModel):
    prompt: str

class PipelineRequest(BaseModel):
    name: str
    description: Optional[str] = ""
    definition: Dict[str, Any]

@router.post("/task")
async def start_task(request: TaskRequest, background_tasks: BackgroundTasks):
    if not orchestrator:
        raise HTTPException(status_code=500, detail="Orchestrator not initialized")
    
    # In a real implementation, we would track task_id and status
    # For now, we'll return a mock task_id
    task_id = "task_" + str(int(asyncio.get_event_loop().time()))
    
    background_tasks.add_task(orchestrator.execute_task, request.prompt)
    
    return {"task_id": task_id, "status": "started"}

@router.get("/status/{task_id}")
async def get_task_status(task_id: str):
    # Mock status implementation
    return {"task_id": task_id, "status": "completed", "progress": 100}

@router.get("/pipelines")
async def list_pipelines():
    pipelines = db_get_all_pipelines()
    return {"pipelines": [p.to_dict() for p in pipelines]}

@router.post("/pipelines")
async def save_pipeline(request: PipelineRequest):
    pipeline = db_create_pipeline(
        name=request.name,
        description=request.description,
        definition=request.definition
    )
    return pipeline.to_dict()

@router.put("/pipelines/{pipeline_id}")
async def update_pipeline(pipeline_id: int, request: PipelineRequest):
    pipeline = db_get_pipeline(pipeline_id)
    if not pipeline:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    
    db_update_pipeline(
        pipeline_id,
        name=request.name,
        description=request.description,
        definition=request.definition
    )
    
    updated = db_get_pipeline(pipeline_id)
    return updated.to_dict()
