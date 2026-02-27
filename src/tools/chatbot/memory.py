"""
C.1 — Hindi Chatbot conversation memory manager.
"""
from __future__ import annotations

from typing import List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


class ConversationMemory:
    """Simple conversation memory with sliding window."""

    def __init__(self, max_history: int = 20):
        self.max_history = max_history
        self.messages: List[BaseMessage] = []

    def add_user_message(self, content: str):
        self.messages.append(HumanMessage(content=content))
        self._trim()

    def add_ai_message(self, content: str):
        self.messages.append(AIMessage(content=content))
        self._trim()

    def get_history(self) -> List[BaseMessage]:
        return self.messages.copy()

    def clear(self):
        self.messages.clear()

    def _trim(self):
        if len(self.messages) > self.max_history:
            self.messages = self.messages[-self.max_history :]
