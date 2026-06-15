from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os
import json
import asyncio
from datetime import datetime

from core.database import init_db, db_get_user_by_username, db_get_all_conversations, db_get_conversation, db_create_conversation, db_update_conversation
from src.settings import get_user_settings, SettingsManager
from src.llm_core import LLMCore, create_llm_core
from src.agent_loop import AgentLoop, ToolExecutor, TurnContext, AgentStatus
from core.agent_orchestrator import AgentOrchestrator
from routes.agent_routes import router as agent_router, init_routes
from routes.agent_framework import router as framework_router, init_framework


app = FastAPI(title="Odysseus AI Chat", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

llm_core: Optional[LLMCore] = None
orchestrator: Optional[AgentOrchestrator] = None
tool_executor = ToolExecutor()


def init_tools():
    def bash_tool(command: str, timeout: int = 30) -> str:
        import subprocess
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout
            )
            return result.stdout or result.stderr or "Command executed with no output"
        except subprocess.TimeoutExpired:
            return f"Command timed out after {timeout} seconds"
        except Exception as e:
            return f"Error: {str(e)}"
    
    def python_tool(code: str, timeout: int = 30) -> str:
        import subprocess
        try:
            result = subprocess.run(
                ["python3", "-c", code],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=os.getcwd()
            )
            return result.stdout or result.stderr or "Code executed with no output"
        except subprocess.TimeoutExpired:
            return f"Execution timed out after {timeout} seconds"
        except Exception as e:
            return f"Error: {str(e)}"
    
    def file_read_tool(path: str) -> str:
        try:
            full_path = os.path.join(os.getcwd(), path)
            with open(full_path, 'r') as f:
                return f.read()
        except Exception as e:
            return f"Error reading file: {str(e)}"
    
    def file_write_tool(path: str, content: str) -> str:
        try:
            full_path = os.path.join(os.getcwd(), path)
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
            with open(full_path, 'w') as f:
                f.write(content)
            return f"File written successfully: {path}"
        except Exception as e:
            return f"Error writing file: {str(e)}"
    
    tool_executor.register("bash", bash_tool, "Execute bash commands")
    tool_executor.register("python", python_tool, "Execute Python code")
    tool_executor.register("file_read", file_read_tool, "Read file contents")
    tool_executor.register("file_write", file_write_tool, "Write content to file")


@app.on_event("startup")
async def startup_event():
    global llm_core, orchestrator
    
    init_db()
    init_tools()
    
    settings_manager = SettingsManager(user_id=1)
    llm_core = create_llm_core(settings_manager)
    
    orchestrator = AgentOrchestrator(
        llm_core=llm_core,
        tool_executor=tool_executor
    )
    
    init_routes(orchestrator, llm_core)
    init_framework(orchestrator)
    
    print("Odysseus AI Chat initialized")
    print(f"Brain model: {settings_manager.get_brain_model()}")
    print(f"Coding model: {settings_manager.get_coding_model()}")
    print(f"Vision model: {settings_manager.get_vision_model()}")


class ChatMessage(BaseModel):
    message: str
    conversation_id: Optional[int] = None
    model: Optional[str] = None
    system: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None


class ConversationCreate(BaseModel):
    title: Optional[str] = "New Chat"
    user_id: int = 1


@app.get("/")
async def root():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, 'r') as f:
            return HTMLResponse(content=f.read())
    return {"message": "Odysseus AI Chat API", "version": "1.0.0"}


@app.get("/api/health")
async def health_check():
    ollama_healthy = False
    if llm_core:
        try:
            ollama_healthy = llm_core.check_health()
        except:
            pass
    
    return {
        "status": "healthy",
        "ollama_connected": ollama_healthy,
        "timestamp": datetime.now().isoformat()
    }


@app.post("/api/chat")
async def chat(message: ChatMessage):
    if not llm_core:
        raise HTTPException(status_code=500, detail="LLM not initialized")
    
    try:
        model = message.model or llm_core.default_model
        temperature = message.temperature or 0.7
        max_tokens = message.max_tokens or 8192
        
        response = llm_core.complete(
            prompt=message.message,
            model=model,
            system=message.system,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        conv_id = message.conversation_id
        if conv_id:
            conv = db_get_conversation(conv_id)
            if conv:
                messages = conv.messages
                messages.append({"role": "user", "content": message.message})
                messages.append({"role": "assistant", "content": response.content})
                db_update_conversation(conv_id, messages)
        
        return {
            "response": response.content,
            "model": response.model,
            "tokens_used": response.tokens_used,
            "latency_ms": response.latency_ms,
            "thinking": response.thinking
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat/stream")
async def chat_stream(message: ChatMessage):
    if not llm_core:
        raise HTTPException(status_code=500, detail="LLM not initialized")
    
    async def generate():
        try:
            model = message.model or llm_core.default_model
            temperature = message.temperature or 0.7
            
            full_response = ""
            for chunk in llm_core.stream_complete(
                prompt=message.message,
                model=model,
                system=message.system,
                temperature=temperature
            ):
                full_response += chunk
                yield f"data: {json.dumps({'chunk': chunk})}\n\n"
            
            yield f"data: {json.dumps({'done': True, 'full_response': full_response})}\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


@app.get("/api/conversations")
async def list_conversations(user_id: int = 1):
    conversations = db_get_all_conversations(user_id)
    return {"conversations": [c.to_dict() for c in conversations]}


@app.post("/api/conversations")
async def create_conversation(request: ConversationCreate):
    conv = db_create_conversation(request.user_id, request.title)
    return conv.to_dict()


@app.get("/api/conversations/{conv_id}")
async def get_conversation(conv_id: int):
    conv = db_get_conversation(conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv.to_dict()


@app.put("/api/conversations/{conv_id}")
async def update_conversation(conv_id: int, messages: List[Dict[str, str]], title: Optional[str] = None):
    db_update_conversation(conv_id, messages, title)
    conv = db_get_conversation(conv_id)
    return conv.to_dict() if conv else {"error": "Conversation not found"}


@app.get("/api/models")
async def list_models():
    if not llm_core:
        return {"models": [], "configured": {}}
    
    try:
        models = llm_core.list_models()
        return {
            "models": models,
            "configured": {
                "default": llm_core.default_model,
                "brain": llm_core.router.brain_model,
                "coding": llm_core.router.coding_model,
                "vision": llm_core.router.vision_model
            }
        }
    except Exception as e:
        return {"models": [], "configured": {}, "error": str(e)}


@app.get("/api/settings")
async def get_settings(user_id: int = 1):
    settings = get_user_settings(user_id)
    return {
        "brain_model": settings.get_brain_model(),
        "coding_model": settings.get_coding_model(),
        "vision_model": settings.get_vision_model(),
        "agent_monitoring_enabled": settings.is_monitoring_enabled(),
        "log_level": settings.get_log_level(),
        "max_tokens": settings.get("max_tokens", 8192),
        "temperature": settings.get("temperature", 0.7),
        "ollama_base_url": settings.get_ollama_base_url()
    }


class SettingsUpdate(BaseModel):
    brain_model: Optional[str] = None
    coding_model: Optional[str] = None
    vision_model: Optional[str] = None
    agent_monitoring_enabled: Optional[bool] = None
    log_level: Optional[str] = None
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    ollama_base_url: Optional[str] = None


@app.put("/api/settings")
async def update_settings(request: SettingsUpdate, user_id: int = 1):
    settings = get_user_settings(user_id)
    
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
    
    return {"success": True, "updated": updates}


app.include_router(agent_router)
app.include_router(framework_router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)