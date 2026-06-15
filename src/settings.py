import json
import os
from typing import Dict, Any, Optional
from core.database import db_get_settings, db_save_settings

DEFAULT_SETTINGS = {
    "theme": "dark",
    "language": "en",
    "font_size": 14,
    "stream_enabled": True,
    "show_timestamps": True,
    "brain_model": "qwen2.5:14b",
    "coding_model": "qwen2.5-coder:7b",
    "vision_model": "qwen2.5-vl:7b",
    "agent_monitoring_enabled": True,
    "log_level": "info",
    "max_tokens": 8192,
    "temperature": 0.7,
    "ollama_base_url": "http://localhost:11434",
    "default_model": "qwen2.5:14b",
    "context_window": 128000,
    "streaming": True,
    "tool_timeout": 60,
    "max_retries": 3,
    "safety_level": "medium",
}


class SettingsManager:
    def __init__(self, user_id: int = None):
        self.user_id = user_id
        self._cached_settings: Optional[Dict[str, Any]] = None
    
    def get_settings(self, reload: bool = False) -> Dict[str, Any]:
        if self._cached_settings is None or reload:
            self._cached_settings = self._load_settings()
        return self._cached_settings
    
    def _load_settings(self) -> Dict[str, Any]:
        if self.user_id is None:
            return DEFAULT_SETTINGS.copy()
        
        saved = db_get_settings(self.user_id)
        if saved:
            settings = DEFAULT_SETTINGS.copy()
            settings.update(saved.settings)
            return settings
        return DEFAULT_SETTINGS.copy()
    
    def get(self, key: str, default: Any = None) -> Any:
        settings = self.get_settings()
        return settings.get(key, default)
    
    def set(self, key: str, value: Any, save: bool = True):
        settings = self.get_settings()
        settings[key] = value
        self._cached_settings = settings
        if save and self.user_id is not None:
            db_save_settings(self.user_id, settings)
    
    def update(self, updates: Dict[str, Any], save: bool = True):
        settings = self.get_settings()
        settings.update(updates)
        self._cached_settings = settings
        if save and self.user_id is not None:
            db_save_settings(self.user_id, settings)
    
    def save(self):
        if self.user_id is not None and self._cached_settings is not None:
            db_save_settings(self.user_id, self._cached_settings)
    
    def get_brain_model(self) -> str:
        return self.get("brain_model", "qwen2.5:14b")
    
    def get_coding_model(self) -> str:
        return self.get("coding_model", "qwen2.5-coder:7b")
    
    def get_vision_model(self) -> str:
        return self.get("vision_model", "qwen2.5-vl:7b")
    
    def get_default_model(self) -> str:
        return self.get("default_model", "qwen2.5:14b")
    
    def get_ollama_base_url(self) -> str:
        return self.get("ollama_base_url", "http://localhost:11434")
    
    def is_monitoring_enabled(self) -> bool:
        return self.get("agent_monitoring_enabled", True)
    
    def get_log_level(self) -> str:
        return self.get("log_level", "info")


def get_global_settings() -> SettingsManager:
    return SettingsManager(user_id=None)


def get_user_settings(user_id: int) -> SettingsManager:
    return SettingsManager(user_id=user_id)


def merge_with_defaults(settings: Dict[str, Any]) -> Dict[str, Any]:
    result = DEFAULT_SETTINGS.copy()
    result.update(settings)
    return result
