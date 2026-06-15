import sqlite3
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any

DATABASE_PATH = os.environ.get("DATABASE_PATH", "data/odysseus.db")


def get_db_connection():
    """Get a database connection with row factory support."""
    os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize database with all migrations."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    migrations = [
        _migration_initial_schema,
        _migration_add_crew_members,
        _migration_add_scheduled_tasks,
        _migration_add_conversations,
        _migration_add_settings,
        _migration_add_agent_pipelines,
        _migration_add_agent_runs,
    ]
    
    for migration in migrations:
        migration(cursor, conn)
    
    conn.commit()
    conn.close()


def _migration_initial_schema(cursor, conn):
    """Initial schema for users and auth."""
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT DEFAULT 'user',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)


def _migration_add_crew_members(cursor, conn):
    """Add crew_members table for multi-agent system."""
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS crew_members (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            role TEXT NOT NULL,
            instructions TEXT,
            model TEXT,
            owner INTEGER,
            tools TEXT DEFAULT '[]',
            is_active BOOLEAN DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (owner) REFERENCES users(id)
        )
    """)


def _migration_add_scheduled_tasks(cursor, conn):
    """Add scheduled_tasks table for background agent tasks."""
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scheduled_tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_type TEXT NOT NULL,
            crew_member_id INTEGER,
            schedule TEXT,
            payload TEXT,
            status TEXT DEFAULT 'pending',
            last_run TIMESTAMP,
            next_run TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (crew_member_id) REFERENCES crew_members(id)
        )
    """)


def _migration_add_conversations(cursor, conn):
    """Add conversations table for chat history."""
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            title TEXT,
            messages TEXT DEFAULT '[]',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)


def _migration_add_settings(cursor, conn):
    """Add settings table for user preferences."""
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER UNIQUE,
            settings_json TEXT DEFAULT '{}',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)


def _migration_add_agent_pipelines(cursor, conn):
    """Add agent_pipelines table for workflow definitions."""
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS agent_pipelines (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            description TEXT,
            definition TEXT DEFAULT '{}',
            owner INTEGER,
            is_active BOOLEAN DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (owner) REFERENCES users(id)
        )
    """)


def _migration_add_agent_runs(cursor, conn):
    """Add agent_runs table for pipeline execution history."""
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS agent_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pipeline_id INTEGER NOT NULL,
            status TEXT DEFAULT 'pending',
            logs TEXT DEFAULT '[]',
            metrics TEXT DEFAULT '{}',
            started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            finished_at TIMESTAMP,
            error_message TEXT,
            context TEXT DEFAULT '{}',
            FOREIGN KEY (pipeline_id) REFERENCES agent_pipelines(id)
        )
    """)


class User:
    def __init__(self, id: int, username: str, password_hash: str, role: str = "user"):
        self.id = id
        self.username = username
        self.password_hash = password_hash
        self.role = role
    
    @classmethod
    def from_row(cls, row):
        return cls(row["id"], row["username"], row["password_hash"], row["role"])
    
    def to_dict(self):
        return {"id": self.id, "username": self.username, "role": self.role}


class CrewMember:
    def __init__(
        self,
        id: int,
        name: str,
        role: str,
        instructions: str = "",
        model: str = None,
        owner: int = None,
        tools: List[str] = None,
        is_active: bool = True,
    ):
        self.id = id
        self.name = name
        self.role = role
        self.instructions = instructions
        self.model = model
        self.owner = owner
        self.tools = tools or []
        self.is_active = is_active
    
    @classmethod
    def from_row(cls, row):
        tools = json.loads(row["tools"]) if row["tools"] else []
        return cls(
            row["id"], row["name"], row["role"], row["instructions"],
            row["model"], row["owner"], tools, bool(row["is_active"])
        )
    
    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "role": self.role,
            "instructions": self.instructions,
            "model": self.model,
            "owner": self.owner,
            "tools": self.tools,
            "is_active": self.is_active,
        }


class ScheduledTask:
    def __init__(
        self,
        id: int,
        task_type: str,
        crew_member_id: int = None,
        schedule: str = None,
        payload: str = "{}",
        status: str = "pending",
        last_run: datetime = None,
        next_run: datetime = None,
    ):
        self.id = id
        self.task_type = task_type
        self.crew_member_id = crew_member_id
        self.schedule = schedule
        self.payload = payload
        self.status = status
        self.last_run = last_run
        self.next_run = next_run
    
    @classmethod
    def from_row(cls, row):
        return cls(
            row["id"], row["task_type"], row["crew_member_id"],
            row["schedule"], row["payload"], row["status"],
            row["last_run"], row["next_run"]
        )
    
    def to_dict(self):
        return {
            "id": self.id,
            "task_type": self.task_type,
            "crew_member_id": self.crew_member_id,
            "schedule": self.schedule,
            "payload": json.loads(self.payload) if self.payload else {},
            "status": self.status,
            "last_run": self.last_run,
            "next_run": self.next_run,
        }


class Conversation:
    def __init__(
        self,
        id: int,
        user_id: int,
        title: str = "New Chat",
        messages: List[Dict] = None,
        created_at: datetime = None,
        updated_at: datetime = None,
    ):
        self.id = id
        self.user_id = user_id
        self.title = title
        self.messages = messages or []
        self.created_at = created_at
        self.updated_at = updated_at
    
    @classmethod
    def from_row(cls, row):
        messages = json.loads(row["messages"]) if row["messages"] else []
        return cls(
            row["id"], row["user_id"], row["title"], messages,
            row["created_at"], row["updated_at"]
        )
    
    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "title": self.title,
            "messages": self.messages,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class Settings:
    def __init__(self, id: int, user_id: int, settings_json: Dict = None):
        self.id = id
        self.user_id = user_id
        self.settings = settings_json or {}
    
    @classmethod
    def from_row(cls, row):
        settings = json.loads(row["settings_json"]) if row["settings_json"] else {}
        return cls(row["id"], row["user_id"], settings)
    
    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "settings": self.settings,
        }


class AgentPipeline:
    def __init__(
        self,
        id: int,
        name: str,
        description: str = "",
        definition: Dict = None,
        owner: int = None,
        is_active: bool = True,
        created_at: datetime = None,
        updated_at: datetime = None,
    ):
        self.id = id
        self.name = name
        self.description = description
        self.definition = definition or {"steps": [], "nodes": [], "edges": []}
        self.owner = owner
        self.is_active = is_active
        self.created_at = created_at
        self.updated_at = updated_at
    
    @classmethod
    def from_row(cls, row):
        definition = json.loads(row["definition"]) if row["definition"] else {}
        return cls(
            row["id"], row["name"], row["description"], definition,
            row["owner"], bool(row["is_active"]),
            row["created_at"], row["updated_at"]
        )
    
    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "definition": self.definition,
            "owner": self.owner,
            "is_active": self.is_active,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class AgentRun:
    def __init__(
        self,
        id: int,
        pipeline_id: int,
        status: str = "pending",
        logs: List[Dict] = None,
        metrics: Dict = None,
        started_at: datetime = None,
        finished_at: datetime = None,
        error_message: str = None,
        context: Dict = None,
    ):
        self.id = id
        self.pipeline_id = pipeline_id
        self.status = status
        self.logs = logs or []
        self.metrics = metrics or {}
        self.started_at = started_at
        self.finished_at = finished_at
        self.error_message = error_message
        self.context = context or {}
    
    @classmethod
    def from_row(cls, row):
        logs = json.loads(row["logs"]) if row["logs"] else []
        metrics = json.loads(row["metrics"]) if row["metrics"] else {}
        context = json.loads(row["context"]) if row["context"] else {}
        return cls(
            row["id"], row["pipeline_id"], row["status"], logs,
            metrics, row["started_at"], row["finished_at"],
            row["error_message"], context
        )
    
    def to_dict(self):
        return {
            "id": self.id,
            "pipeline_id": self.pipeline_id,
            "status": self.status,
            "logs": self.logs,
            "metrics": self.metrics,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error_message": self.error_message,
            "context": self.context,
        }


def db_get_user_by_username(username: str) -> Optional[User]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
    row = cursor.fetchone()
    conn.close()
    return User.from_row(row) if row else None


def db_get_user_by_id(user_id: int) -> Optional[User]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
    row = cursor.fetchone()
    conn.close()
    return User.from_row(row) if row else None


def db_create_user(username: str, password_hash: str, role: str = "user") -> User:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
        (username, password_hash, role)
    )
    user_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return User(user_id, username, password_hash, role)


def db_get_all_crew_members(owner: int = None) -> List[CrewMember]:
    conn = get_db_connection()
    cursor = conn.cursor()
    if owner:
        cursor.execute("SELECT * FROM crew_members WHERE owner = ?", (owner,))
    else:
        cursor.execute("SELECT * FROM crew_members")
    rows = cursor.fetchall()
    conn.close()
    return [CrewMember.from_row(row) for row in rows]


def db_get_crew_member(crew_id: int) -> Optional[CrewMember]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM crew_members WHERE id = ?", (crew_id,))
    row = cursor.fetchone()
    conn.close()
    return CrewMember.from_row(row) if row else None


def db_create_crew_member(
    name: str, role: str, instructions: str = "", model: str = None,
    owner: int = None, tools: List[str] = None
) -> CrewMember:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO crew_members (name, role, instructions, model, owner, tools) VALUES (?, ?, ?, ?, ?, ?)",
        (name, role, instructions, model, owner, json.dumps(tools or []))
    )
    crew_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return CrewMember(db_get_crew_member(crew_id).to_dict())


def db_update_crew_member(
    crew_id: int, name: str = None, role: str = None,
    instructions: str = None, model: str = None, tools: List[str] = None,
    is_active: bool = None
):
    conn = get_db_connection()
    cursor = conn.cursor()
    updates = []
    params = []
    if name is not None:
        updates.append("name = ?")
        params.append(name)
    if role is not None:
        updates.append("role = ?")
        params.append(role)
    if instructions is not None:
        updates.append("instructions = ?")
        params.append(instructions)
    if model is not None:
        updates.append("model = ?")
        params.append(model)
    if tools is not None:
        updates.append("tools = ?")
        params.append(json.dumps(tools))
    if is_active is not None:
        updates.append("is_active = ?")
        params.append(int(is_active))
    if updates:
        params.append(crew_id)
        cursor.execute(
            f"UPDATE crew_members SET {', '.join(updates)} WHERE id = ?",
            params
        )
        conn.commit()
    conn.close()


def db_delete_crew_member(crew_id: int):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM crew_members WHERE id = ?", (crew_id,))
    conn.commit()
    conn.close()


def db_get_all_pipelines(owner: int = None) -> List[AgentPipeline]:
    conn = get_db_connection()
    cursor = conn.cursor()
    if owner:
        cursor.execute("SELECT * FROM agent_pipelines WHERE owner = ?", (owner,))
    else:
        cursor.execute("SELECT * FROM agent_pipelines")
    rows = cursor.fetchall()
    conn.close()
    return [AgentPipeline.from_row(row) for row in rows]


def db_get_pipeline(pipeline_id: int) -> Optional[AgentPipeline]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM agent_pipelines WHERE id = ?", (pipeline_id,))
    row = cursor.fetchone()
    conn.close()
    return AgentPipeline.from_row(row) if row else None


def db_create_pipeline(
    name: str, description: str = "", definition: Dict = None,
    owner: int = None
) -> AgentPipeline:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO agent_pipelines (name, description, definition, owner) VALUES (?, ?, ?, ?)",
        (name, description, json.dumps(definition or {}), owner)
    )
    pipeline_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return AgentPipeline(db_get_pipeline(pipeline_id).to_dict())


def db_update_pipeline(
    pipeline_id: int, name: str = None, description: str = None,
    definition: Dict = None, is_active: bool = None
):
    conn = get_db_connection()
    cursor = conn.cursor()
    updates = []
    params = []
    if name is not None:
        updates.append("name = ?")
        params.append(name)
    if description is not None:
        updates.append("description = ?")
        params.append(description)
    if definition is not None:
        updates.append("definition = ?")
        params.append(json.dumps(definition))
    if is_active is not None:
        updates.append("is_active = ?")
        params.append(int(is_active))
    if updates:
        updates.append("updated_at = CURRENT_TIMESTAMP")
        params.append(pipeline_id)
        cursor.execute(
            f"UPDATE agent_pipelines SET {', '.join(updates)} WHERE id = ?",
            params
        )
        conn.commit()
    conn.close()


def db_delete_pipeline(pipeline_id: int):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM agent_runs WHERE pipeline_id = ?", (pipeline_id,))
    cursor.execute("DELETE FROM agent_pipelines WHERE id = ?", (pipeline_id,))
    conn.commit()
    conn.close()


def db_create_agent_run(pipeline_id: int) -> AgentRun:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO agent_runs (pipeline_id, status) VALUES (?, 'running')",
        (pipeline_id,)
    )
    run_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return AgentRun(id=run_id, pipeline_id=pipeline_id, status="running")


def db_update_agent_run(
    run_id: int, status: str = None, logs: List[Dict] = None,
    metrics: Dict = None, error_message: str = None, context: Dict = None
):
    conn = get_db_connection()
    cursor = conn.cursor()
    updates = []
    params = []
    if status is not None:
        updates.append("status = ?")
        params.append(status)
        if status in ("success", "error"):
            updates.append("finished_at = CURRENT_TIMESTAMP")
    if logs is not None:
        updates.append("logs = ?")
        params.append(json.dumps(logs))
    if metrics is not None:
        updates.append("metrics = ?")
        params.append(json.dumps(metrics))
    if error_message is not None:
        updates.append("error_message = ?")
        params.append(error_message)
    if context is not None:
        updates.append("context = ?")
        params.append(json.dumps(context))
    if updates:
        params.append(run_id)
        cursor.execute(
            f"UPDATE agent_runs SET {', '.join(updates)} WHERE id = ?",
            params
        )
        conn.commit()
    conn.close()


def db_get_agent_run(run_id: int) -> Optional[AgentRun]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM agent_runs WHERE id = ?", (run_id,))
    row = cursor.fetchone()
    conn.close()
    return AgentRun.from_row(row) if row else None


def db_get_agent_runs(
    pipeline_id: int = None, status: str = None, limit: int = 50
) -> List[AgentRun]:
    conn = get_db_connection()
    cursor = conn.cursor()
    query = "SELECT * FROM agent_runs"
    conditions = []
    params = []
    if pipeline_id is not None:
        conditions.append("pipeline_id = ?")
        params.append(pipeline_id)
    if status is not None:
        conditions.append("status = ?")
        params.append(status)
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY started_at DESC LIMIT ?"
    params.append(limit)
    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()
    return [AgentRun.from_row(row) for row in rows]


def db_get_settings(user_id: int) -> Optional[Settings]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM settings WHERE user_id = ?", (user_id,))
    row = cursor.fetchone()
    conn.close()
    return Settings.from_row(row) if row else None


def db_save_settings(user_id: int, settings: Dict):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT OR REPLACE INTO settings (user_id, settings_json, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP)",
        (user_id, json.dumps(settings))
    )
    conn.commit()
    conn.close()


def db_get_all_conversations(user_id: int) -> List[Conversation]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM conversations WHERE user_id = ? ORDER BY updated_at DESC",
        (user_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [Conversation.from_row(row) for row in rows]


def db_get_conversation(conv_id: int) -> Optional[Conversation]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,))
    row = cursor.fetchone()
    conn.close()
    return Conversation.from_row(row) if row else None


def db_create_conversation(user_id: int, title: str = "New Chat") -> Conversation:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO conversations (user_id, title) VALUES (?, ?)",
        (user_id, title)
    )
    conv_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return Conversation(id=conv_id, user_id=user_id, title=title)


def db_update_conversation(conv_id: int, messages: List[Dict], title: str = None):
    conn = get_db_connection()
    cursor = conn.cursor()
    updates = ["messages = ?", "updated_at = CURRENT_TIMESTAMP"]
    params = [json.dumps(messages)]
    if title is not None:
        updates.append("title = ?")
        params.append(title)
    params.append(conv_id)
    cursor.execute(
        f"UPDATE conversations SET {', '.join(updates)} WHERE id = ?",
        params
    )
    conn.commit()
    conn.close()


# Agent wrapper functions (agents are crew members)
def db_get_all_agents(owner: int = None) -> List[CrewMember]:
    """Get all agents (crew members). Alias for db_get_all_crew_members."""
    return db_get_all_crew_members(owner)


def db_get_agent(agent_id: int) -> Optional[CrewMember]:
    """Get an agent by ID. Alias for db_get_crew_member."""
    return db_get_crew_member(agent_id)


def db_create_agent(
    name: str, role: str, instructions: str = "", model: str = None,
    owner: int = None, tools: List[str] = None
) -> CrewMember:
    """Create an agent. Alias for db_create_crew_member."""
    return db_create_crew_member(name, role, instructions, model, owner, tools)


def db_update_agent(
    agent_id: int, name: str = None, role: str = None,
    instructions: str = None, model: str = None, tools: List[str] = None,
    is_active: bool = None
):
    """Update an agent. Alias for db_update_crew_member."""
    db_update_crew_member(agent_id, name, role, instructions, model, tools, is_active)


def db_delete_agent(agent_id: int):
    """Delete an agent. Alias for db_delete_crew_member."""
    db_delete_crew_member(agent_id)
