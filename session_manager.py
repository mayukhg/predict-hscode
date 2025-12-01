"""
Session manager for conversational interactions.
"""
import time
import uuid
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import config


class Session:
    """Represents a user session for conversational interactions."""
    
    def __init__(self, session_id: str = None):
        """Initialize a new session."""
        self.session_id = session_id or str(uuid.uuid4())
        self.created_at = datetime.now()
        self.last_activity = datetime.now()
        self.conversation_history: List[Dict] = []
        self.context: Dict = {}
        self.is_active = True
    
    def add_message(self, role: str, content: str, metadata: Dict = None):
        """Add a message to the conversation history."""
        self.conversation_history.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        })
        self.last_activity = datetime.now()
    
    def is_expired(self) -> bool:
        """Check if the session has expired."""
        if not self.is_active:
            return True
        
        timeout = timedelta(seconds=config.SESSION_TIMEOUT)
        return datetime.now() - self.last_activity > timeout
    
    def get_context(self) -> Dict:
        """Get the current session context."""
        return {
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat(),
            "last_activity": self.last_activity.isoformat(),
            "message_count": len(self.conversation_history),
            "context": self.context
        }


class SessionManager:
    """Manages user sessions for conversational interactions."""
    
    def __init__(self):
        """Initialize the session manager."""
        self.sessions: Dict[str, Session] = {}
        self._cleanup_interval = 300  # 5 minutes
        self._last_cleanup = time.time()
    
    def create_session(self, session_id: Optional[str] = None) -> Session:
        """
        Create a new session.
        
        Args:
            session_id: Optional session ID (will generate if not provided)
            
        Returns:
            New Session object
        """
        session = Session(session_id)
        self.sessions[session.session_id] = session
        return session
    
    def get_session(self, session_id: str) -> Optional[Session]:
        """
        Get an existing session.
        
        Args:
            session_id: Session ID
            
        Returns:
            Session object or None if not found/expired
        """
        session = self.sessions.get(session_id)
        
        if session is None:
            return None
        
        if session.is_expired():
            self.sessions.pop(session_id, None)
            return None
        
        return session
    
    def get_or_create_session(self, session_id: Optional[str] = None) -> Session:
        """
        Get an existing session or create a new one.
        
        Args:
            session_id: Optional session ID
            
        Returns:
            Session object
        """
        if session_id:
            session = self.get_session(session_id)
            if session:
                return session
        
        return self.create_session(session_id)
    
    def cleanup_expired_sessions(self):
        """Remove expired sessions."""
        current_time = time.time()
        
        # Only cleanup every N seconds to avoid overhead
        if current_time - self._last_cleanup < self._cleanup_interval:
            return
        
        expired_ids = [
            sid for sid, session in self.sessions.items()
            if session.is_expired()
        ]
        
        for sid in expired_ids:
            self.sessions.pop(sid, None)
        
        self._last_cleanup = current_time
        
        # Enforce max session size
        if len(self.sessions) > config.MAX_SESSION_SIZE:
            # Remove oldest sessions
            sorted_sessions = sorted(
                self.sessions.items(),
                key=lambda x: x[1].last_activity
            )
            to_remove = len(self.sessions) - config.MAX_SESSION_SIZE
            for sid, _ in sorted_sessions[:to_remove]:
                self.sessions.pop(sid, None)
    
    def end_session(self, session_id: str):
        """End a session."""
        session = self.sessions.get(session_id)
        if session:
            session.is_active = False
            self.sessions.pop(session_id, None)


# Global instance
session_manager = SessionManager()

