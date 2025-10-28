"""
Conversational workflow for Next Level Education RAG Assistant
"""

from typing import List, Dict, Any, Optional
import logging
import time
from datetime import datetime, timedelta
import uuid

from llama_index.core.workflow import Workflow, step, Event, StopEvent, StartEvent

from config.settings import settings
from src.agents.smart_rag_agent import SmartRAGAgent

logger = logging.getLogger(__name__)


class ChatSession:
    """Manages a single chat session"""

    def __init__(self, session_id: str = None):
        self.session_id = session_id or str(uuid.uuid4())
        self.created_at = datetime.now()
        self.last_activity = datetime.now()
        self.messages: List[Dict[str, str]] = []
        self.context: Dict[str, Any] = {}

    def add_message(self, role: str, content: str):
        """Add a message to the session"""
        self.messages.append(
            {"role": role, "content": content, "timestamp": datetime.now().isoformat()}
        )
        self.last_activity = datetime.now()

    def is_expired(self) -> bool:
        """Check if session has expired"""
        timeout = timedelta(minutes=settings.session_timeout_minutes)
        return datetime.now() - self.last_activity > timeout

    def get_recent_messages(self, count: int = 10) -> List[Dict[str, str]]:
        """Get recent messages for context"""
        return self.messages[-count:] if self.messages else []

    def to_dict(self) -> Dict[str, Any]:
        """Convert session to dictionary"""
        return {
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat(),
            "last_activity": self.last_activity.isoformat(),
            "message_count": len(self.messages),
            "context": self.context,
        }


class ChatWorkflow(Workflow):
    """Main conversational workflow"""

    def __init__(self):
        super().__init__()
        try:
            self.agent = SmartRAGAgent()
            self.agent.initialize()  # Initialize the agent once
            logger.info("✅ ChatWorkflow initialized with SmartRAGAgent")
        except Exception as e:
            logger.error(f"❌ Failed to initialize agent: {e}")
            raise
        self.sessions: Dict[str, ChatSession] = {}

    @step
    def start(self, ev: StartEvent) -> Event:
        """Start the workflow"""
        logger.info("Starting chat workflow")
        return Event(payload={"status": "workflow_started"})

    @step
    def process_message(self, ev: Event) -> StopEvent:
        """Process incoming message"""
        request_start = time.time()
        try:
            # Extract message data
            message_data = ev.payload
            user_message = message_data.get("message", "")
            session_id = message_data.get("session_id")

            logger.info(f"[TIMING] Request start for: {user_message[:50]}...")

            # Get or create session
            session = self._get_or_create_session(session_id)

            # Add user message to session
            session.add_message("user", user_message)

            # Get agent response
            chat_history = session.get_recent_messages(settings.max_conversation_turns)

            # Run async agent chat in sync context using concurrent futures
            import asyncio
            import concurrent.futures

            def run_async():
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    logger.info(
                        f"[TIMING] Starting agent.chat() for: {user_message[:50]}..."
                    )
                    result = loop.run_until_complete(
                        self.agent.chat(user_message, chat_history)
                    )
                    logger.info(f"[TIMING] Completed agent.chat()")
                    return result
                finally:
                    loop.close()

            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(run_async)
                response = future.result()

            # Add assistant response to session
            session.add_message("assistant", response)

            total_time = time.time() - request_start
            logger.info(f"[TIMING] ⏱️  Total request completion: {total_time:.3f}s")

            # Return response with session info
            return StopEvent(
                payload={
                    "response": response,
                    "session_id": session.session_id,
                    "session_info": session.to_dict(),
                }
            )

        except Exception as e:
            logger.error(f"Error processing message: {e}")
            total_time = time.time() - request_start
            logger.error(f"[TIMING] Request failed after {total_time:.3f}s")
            return StopEvent(
                payload={
                    "response": "I apologize, but I encountered an error. Please try again.",
                    "session_id": session_id,
                    "error": str(e),
                }
            )

    @step
    def end(self, ev: Event) -> str:
        """End the workflow"""
        logger.info("Ending chat workflow")
        return "workflow_ended"

    def _get_or_create_session(self, session_id: str = None) -> ChatSession:
        """Get existing session or create new one"""
        if session_id and session_id in self.sessions:
            session = self.sessions[session_id]
            if not session.is_expired():
                return session
            else:
                # Remove expired session
                del self.sessions[session_id]

        # Create new session
        session = ChatSession(session_id)
        self.sessions[session_id] = session
        return session

    def cleanup_expired_sessions(self):
        """Remove expired sessions"""
        expired_sessions = [
            sid for sid, session in self.sessions.items() if session.is_expired()
        ]

        for sid in expired_sessions:
            del self.sessions[sid]

        logger.info(f"Cleaned up {len(expired_sessions)} expired sessions")

    def get_session_stats(self) -> Dict[str, Any]:
        """Get statistics about sessions"""
        active_sessions = len([s for s in self.sessions.values() if not s.is_expired()])
        total_messages = sum(len(s.messages) for s in self.sessions.values())

        return {
            "total_sessions": len(self.sessions),
            "active_sessions": active_sessions,
            "expired_sessions": len(self.sessions) - active_sessions,
            "total_messages": total_messages,
            "average_messages_per_session": (
                total_messages / len(self.sessions) if self.sessions else 0
            ),
        }


class SessionManager:
    """Manages chat sessions"""

    def __init__(self):
        self.workflow = ChatWorkflow()
        # Initialize workflow with StartEvent
        start_event = StartEvent()
        self.workflow.start(start_event)

    def process_message(self, message: str, session_id: str = None) -> Dict[str, Any]:
        """Process a user message"""
        try:
            # Clean up expired sessions
            self.workflow.cleanup_expired_sessions()

            # Create event for workflow
            event = Event(payload={"message": message, "session_id": session_id})

            # Process through workflow
            result_event = self.workflow.process_message(event)

            # Extract payload from the returned event
            return result_event.payload

        except Exception as e:
            logger.error(f"Error in session manager: {e}")
            return {
                "response": "I apologize, but I encountered an error. Please try again.",
                "session_id": session_id,
                "error": str(e),
            }

    def get_session_info(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get information about a specific session"""
        if session_id in self.workflow.sessions:
            return self.workflow.sessions[session_id].to_dict()
        return None

    def get_stats(self) -> Dict[str, Any]:
        """Get overall statistics"""
        stats = self.workflow.get_session_stats()
        stats["agent_stats"] = self.workflow.agent.get_stats()
        return stats
