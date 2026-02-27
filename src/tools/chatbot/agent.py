"""
C.1 — Hindi Chatbot Agent (ReAct-style with LangGraph).

Conversational agent with Hindi-capable LLM, persistent memory,
retrieval tools, and multi-step reasoning.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from src.core.agent_base import create_agent, create_llm
from src.core.logger import get_logger
from src.tools.chatbot.memory import ConversationMemory
from src.tools.chatbot.tools import get_chatbot_tools

log = get_logger(__name__)

SYSTEM_PROMPT = """आप एक सहायक हिंदी चैटबॉट हैं। आप हिंदी में बातचीत करते हैं।
You are a helpful Hindi chatbot assistant. You can:
1. Search the Hindi corpus for relevant information
2. Analyze sentiment of Hindi text
3. Provide word morphology information
4. Transliterate between Hindi and Roman scripts

Always respond in Hindi unless the user specifically asks for English.
Use your tools when appropriate to provide accurate information.
Be conversational, helpful, and culturally aware."""


class HindiChatbot:
    """Interactive Hindi chatbot with tool-calling capabilities."""

    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None):
        self.memory = ConversationMemory()
        self.tools = get_chatbot_tools()
        self.agent = create_agent(
            tools=self.tools,
            system_prompt=SYSTEM_PROMPT,
            provider=provider,
            model=model,
        )
        log.info("Hindi chatbot initialized")

    def chat(self, user_input: str) -> str:
        """Process a user message and return response."""
        self.memory.add_user_message(user_input)

        try:
            if hasattr(self.agent, "invoke"):
                result = self.agent.invoke({
                    "input": user_input,
                    "chat_history": self.memory.get_history()[:-1],
                })
                response = result.get("output", "क्षमा करें, मैं समझ नहीं पाया।")
            else:
                response = self.agent.invoke(user_input)
                if hasattr(response, "content"):
                    response = response.content
                response = str(response)
        except Exception as e:
            log.error(f"Chat error: {e}")
            response = "क्षमा करें, कुछ त्रुटि हुई। कृपया पुनः प्रयास करें।"

        self.memory.add_ai_message(response)
        return response

    def reset(self):
        """Clear conversation history."""
        self.memory.clear()
        log.info("Conversation reset")
