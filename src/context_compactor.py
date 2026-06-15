import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass


@dataclass
class CompactionResult:
    original_tokens: int
    compacted_tokens: int
    preserved_messages: int
    removed_messages: int
    summary: Optional[str] = None


class ContextCompactor:
    def __init__(
        self,
        max_tokens: int = 128000,
        compression_ratio: float = 0.5,
        preserve_recent_count: int = 10
    ):
        self.max_tokens = max_tokens
        self.compression_ratio = compression_ratio
        self.preserve_recent_count = preserve_recent_count
    
    def estimate_tokens(self, text: str) -> int:
        return len(text.split()) * 1.3
    
    def compact_messages(
        self,
        messages: List[Dict[str, str]],
        current_task: str = "",
        include_summary: bool = True
    ) -> Tuple[List[Dict[str, str]], CompactionResult]:
        if not messages:
            return [], CompactionResult(0, 0, 0, 0)
        
        total_tokens = sum(self.estimate_tokens(m.get("content", "")) for m in messages)
        
        if total_tokens <= self.max_tokens:
            return messages, CompactionResult(
                original_tokens=total_tokens,
                compacted_tokens=total_tokens,
                preserved_messages=len(messages),
                removed_messages=0
            )
        
        recent_messages = messages[-self.preserve_recent_count:]
        older_messages = messages[:-self.preserve_recent_count]
        
        summary = ""
        if include_summary and older_messages:
            summary = self._generate_summary(older_messages)
        
        compacted = []
        
        if summary:
            compacted.append({
                "role": "system",
                "content": f"[Previous conversation summary]\n{summary}"
            })
        
        compacted.extend(recent_messages)
        
        new_total_tokens = sum(self.estimate_tokens(m.get("content", "")) for m in compacted)
        
        return compacted, CompactionResult(
            original_tokens=total_tokens,
            compacted_tokens=new_total_tokens,
            preserved_messages=len(compacted),
            removed_messages=len(messages) - len(compacted),
            summary=summary if include_summary else None
        )
    
    def _generate_summary(self, messages: List[Dict[str, str]]) -> str:
        if not messages:
            return ""
        
        topics = []
        decisions = []
        actions = []
        
        for msg in messages:
            content = msg.get("content", "")
            role = msg.get("role", "")
            
            if role == "user":
                if len(content) > 100:
                    topics.append(content[:100] + "...")
                else:
                    topics.append(content)
            elif role == "assistant" and "executed" in content.lower():
                actions.append(content[:150] + "..." if len(content) > 150 else content)
        
        summary_parts = []
        
        if topics:
            summary_parts.append(f"User topics discussed: {len(topics)}")
        
        if actions:
            summary_parts.append(f"Actions taken: {len(actions)}")
        
        return "\n".join(summary_parts) if summary_parts else "Previous conversation with no significant events."
    
    def extract_relevant_context(
        self,
        messages: List[Dict[str, str]],
        query: str,
        max_context_tokens: int = 50000
    ) -> List[Dict[str, str]]:
        if not messages:
            return []
        
        query_keywords = set(query.lower().split())
        
        scored_messages = []
        for i, msg in enumerate(messages):
            content = msg.get("content", "").lower()
            score = 0
            
            for keyword in query_keywords:
                if keyword in content:
                    score += content.count(keyword)
            
            recency_boost = 1 + (i / len(messages)) * 0.5
            score *= recency_boost
            
            scored_messages.append((score, i, msg))
        
        scored_messages.sort(key=lambda x: x[0], reverse=True)
        
        selected = []
        total_tokens = 0
        
        for score, i, msg in scored_messages:
            msg_tokens = self.estimate_tokens(msg.get("content", ""))
            if total_tokens + msg_tokens <= max_context_tokens:
                selected.append((i, msg))
                total_tokens += msg_tokens
        
        selected.sort(key=lambda x: x[0])
        
        return [msg for _, msg in selected]
    
    def build_context_window(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        current_task: str = "",
        target_tokens: int = 100000
    ) -> Tuple[str, List[Dict[str, str]]]:
        system_tokens = self.estimate_tokens(system_prompt)
        available_tokens = target_tokens - system_tokens
        
        if current_task:
            available_tokens -= self.estimate_tokens(current_task)
        
        if available_tokens <= 0:
            return system_prompt, []
        
        relevant = self.extract_relevant_context(
            messages,
            current_task,
            max_context_tokens=available_tokens
        )
        
        return system_prompt, relevant
    
    def format_for_api(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        max_tokens: int = 128000
    ) -> List[Dict[str, str]]:
        formatted = []
        
        if system_prompt:
            formatted.append({"role": "system", "content": system_prompt})
        
        remaining_tokens = max_tokens - self.estimate_tokens(system_prompt)
        
        for msg in reversed(messages):
            msg_tokens = self.estimate_tokens(msg.get("content", ""))
            if msg_tokens <= remaining_tokens:
                formatted.insert(1, msg)
                remaining_tokens -= msg_tokens
            else:
                break
        
        return formatted


class MultiAgentContextManager:
    def __init__(self, compactor: ContextCompactor = None):
        self.compactor = compactor or ContextCompactor()
        self.agent_contexts: Dict[str, List[Dict[str, str]]] = {}
        self.shared_context: Dict[str, Any] = {}
    
    def set_agent_context(self, agent_id: str, messages: List[Dict[str, str]]):
        self.agent_contexts[agent_id] = messages
    
    def get_agent_context(self, agent_id: str, max_tokens: int = 50000) -> List[Dict[str, str]]:
        messages = self.agent_contexts.get(agent_id, [])
        compacted, _ = self.compactor.compact_messages(messages)
        
        total_tokens = self.compactor.estimate_tokens(
            "".join(m.get("content", "") for m in compacted)
        )
        
        if total_tokens <= max_tokens:
            return compacted
        
        result = []
        remaining = max_tokens
        for msg in compacted:
            msg_tokens = self.compactor.estimate_tokens(msg.get("content", ""))
            if msg_tokens <= remaining:
                result.append(msg)
                remaining -= msg_tokens
        
        return result
    
    def share_context_between_agents(
        self,
        from_agent: str,
        to_agent: str,
        keys: List[str] = None
    ):
        if from_agent not in self.agent_contexts:
            return
        
        context = self.get_agent_context(from_agent)
        
        if not keys:
            if to_agent not in self.agent_contexts:
                self.agent_contexts[to_agent] = context
            else:
                self.agent_contexts[to_agent] = context + self.agent_contexts[to_agent]
        else:
            filtered = [
                {k: v for k, v in m.items() if k in keys}
                for m in context
            ]
            if to_agent not in self.agent_contexts:
                self.agent_contexts[to_agent] = filtered
            else:
                self.agent_contexts[to_agent] = filtered + self.agent_contexts[to_agent]
    
    def update_shared_context(self, key: str, value: Any):
        self.shared_context[key] = value
    
    def get_shared_context(self, key: str = None) -> Any:
        if key is None:
            return self.shared_context
        return self.shared_context.get(key)
    
    def clear_agent_context(self, agent_id: str):
        if agent_id in self.agent_contexts:
            del self.agent_contexts[agent_id]
    
    def clear_all_contexts(self):
        self.agent_contexts.clear()
        self.shared_context.clear()