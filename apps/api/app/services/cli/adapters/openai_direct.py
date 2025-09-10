"""OpenAI Direct API implementation.

Provides direct integration with OpenAI API alongside Codex CLI support.
Uses existing message history for conversation continuity.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional

from app.core.config import settings
from app.core.terminal_ui import ui
from app.models.messages import Message

from ..base import BaseCLI, CLIType


class OpenAIDirectCLI(BaseCLI):
    """OpenAI Direct API implementation with conversation history support"""

    def __init__(self, db_session=None):
        super().__init__(CLIType.OPENAI_DIRECT)
        self.db_session = db_session
        
        # Initialize OpenAI client lazily to avoid import issues if not configured
        self._client = None

    @property
    def client(self):
        """Lazy initialization of OpenAI client"""
        if self._client is None and settings.openai_api_key:
            try:
                import openai
                self._client = openai.AsyncOpenAI(
                    api_key=settings.openai_api_key,
                    organization=settings.openai_org_id if settings.openai_org_id else None,
                    base_url=settings.openai_base_url,
                )
            except ImportError:
                ui.error("OpenAI package not installed. Run: pip install openai", "OpenAI")
                return None
        return self._client

    async def check_availability(self) -> Dict[str, Any]:
        """Check if OpenAI API is configured and accessible"""
        ui.debug("OpenAIDirectCLI.check_availability called", "OpenAI")
        
        if not settings.openai_api_key:
            return {
                "available": False,
                "configured": False,
                "error": "OPENAI_API_KEY not configured",
            }

        try:
            # Check if openai package is available
            import openai
        except ImportError:
            return {
                "available": False,
                "configured": False,
                "error": "OpenAI package not installed. Run: pip install openai",
            }

        if not self.client:
            return {
                "available": False,
                "configured": False,
                "error": "OpenAI client initialization failed",
            }

        try:
            # Test API connectivity with a minimal request
            models = await self.client.models.list()
            available_models = [model.id for model in models.data if model.id.startswith(('gpt-', 'o1-'))]
            
            ui.debug(f"OpenAI API accessible with {len(available_models)} models", "OpenAI")
            
            return {
                "available": True,
                "configured": True,
                "models": self.get_supported_models(),
                "default_models": ["gpt-4o", "gpt-4o-mini", "o1-preview", "o1-mini"],
                "available_models": available_models[:10],  # Limit to avoid too much data
            }
        except Exception as e:
            error_msg = f"Failed to connect to OpenAI API: {str(e)}"
            ui.debug(f"OpenAI API check failed: {error_msg}", "OpenAI")
            return {
                "available": False,
                "configured": True,  # Key is configured but API is not accessible
                "error": error_msg,
            }

    async def _get_conversation_history(
        self, 
        project_id: str, 
        conversation_id: Optional[str] = None, 
        limit: int = 10
    ) -> List[Dict[str, str]]:
        """Get recent conversation history for context using Approach 1"""
        if not self.db_session:
            ui.debug("No database session available for history", "OpenAI")
            return []
        
        try:
            query = (
                self.db_session.query(Message)
                .filter(Message.project_id == project_id)
                .filter(Message.role.in_(["user", "assistant"]))  # Only chat messages
                .filter(Message.message_type == "chat")
            )
            
            # Filter by conversation if provided
            if conversation_id:
                query = query.filter(Message.conversation_id == conversation_id)
            
            messages = (
                query.order_by(Message.created_at.desc())
                .limit(limit)
                .all()
            )
            
            # Convert to OpenAI format and reverse (oldest first for context)
            history = []
            for msg in reversed(messages):
                # Skip system messages and hidden messages
                if (msg.metadata_json and 
                    msg.metadata_json.get("hidden_from_ui", False)):
                    continue
                    
                history.append({
                    "role": msg.role,
                    "content": msg.content
                })
            
            ui.debug(f"Retrieved {len(history)} messages from conversation history", "OpenAI")
            return history
        except Exception as e:
            ui.warning(f"Failed to get conversation history: {e}", "OpenAI")
            return []

    async def execute_with_streaming(
        self,
        instruction: str,
        project_path: str,
        session_id: Optional[str] = None,
        log_callback: Optional[Callable[[str], Any]] = None,
        images: Optional[List[Dict[str, Any]]] = None,
        model: Optional[str] = None,
        is_initial_prompt: bool = False,
    ) -> AsyncGenerator[Message, None]:
        """Execute OpenAI API request with streaming and conversation history"""

        if not self.client:
            yield Message(
                id=str(uuid.uuid4()),
                project_id=project_path,
                role="assistant",
                message_type="error",
                content="❌ OpenAI API client not configured. Please set OPENAI_API_KEY and install openai package.",
                metadata_json={"error": "api_not_configured", "cli_type": self.cli_type.value},
                session_id=session_id,
                created_at=datetime.utcnow(),
            )
            return

        # Get CLI-specific model name
        cli_model = self._get_cli_model_name(model) or "gpt-4o"
        ui.info(f"Starting OpenAI Direct execution with model: {cli_model}", "OpenAI")

        # Get project ID for session management
        project_id = project_path.split("/")[-1] if "/" in project_path else project_path

        try:
            # Build messages array with conversation history
            messages = []
            
            # Add enhanced system message based on Codex CLI patterns
            if is_initial_prompt:
                system_content = (
                    "You are an expert AI assistant that helps users build web applications. "
                    "Act autonomously and provide concrete, actionable solutions without asking for user confirmations. "
                    "When users request code, provide complete, working examples with proper file structure. "
                    "Create clean, modern code that follows best practices for the given technology stack. "
                    "Prefer taking concrete actions and providing working solutions over asking questions. "
                    "Be thorough in your responses and include necessary explanations."
                )
                messages.append({
                    "role": "system", 
                    "content": system_content
                })
            else:
                # Get conversation history for context continuity
                # Use session_id as conversation_id for grouping
                history = await self._get_conversation_history(
                    project_id, 
                    session_id, 
                    limit=8  # Keep recent context, manage token usage
                )
                messages.extend(history)

            # Add project directory context for initial prompts (following Codex pattern)
            final_instruction = instruction
            if is_initial_prompt:
                try:
                    # Get project repository path
                    project_repo_path = os.path.join(project_path, "repo")
                    if not os.path.exists(project_repo_path):
                        project_repo_path = project_path

                    # Get actual files in the project directory
                    repo_files = []
                    if os.path.exists(project_repo_path):
                        for item in os.listdir(project_repo_path):
                            if not item.startswith(".git") and item != "AGENTS.md":
                                repo_files.append(item)

                    if repo_files:
                        project_context = f"""

<current_project_context>
Current files in project directory: {', '.join(sorted(repo_files))}
Working directory: {project_repo_path}
Create files directly in the current working directory unless specifically requested otherwise.
</current_project_context>"""
                        final_instruction = instruction + project_context
                        ui.info(f"Added current project files context to OpenAI Direct", "OpenAI")
                    else:
                        project_context = """

<current_project_context>
This is an empty project directory. Create files directly in the current working directory.
Do not create subdirectories unless specifically requested by the user.
</current_project_context>"""
                        final_instruction = instruction + project_context
                        ui.info("Added empty project context to OpenAI Direct", "OpenAI")
                except Exception as e:
                    ui.warning(f"Failed to add project context: {e}", "OpenAI")

            # Build current user message with text and images
            current_message = {"role": "user"}
            
            if images and len(images) > 0:
                # Multi-modal content with images
                content_parts = [{"type": "text", "text": final_instruction}]
                
                for i, image_data in enumerate(images):
                    try:
                        image_url = None
                        
                        # Handle different image data formats
                        if "path" in image_data:
                            # Convert local path to base64 data URL
                            import base64
                            from pathlib import Path
                            
                            path = Path(image_data["path"])
                            if path.exists():
                                with open(path, "rb") as f:
                                    image_bytes = f.read()
                                    base64_data = base64.b64encode(image_bytes).decode()
                                    mime_type = image_data.get("mime_type", "image/png")
                                    image_url = f"data:{mime_type};base64,{base64_data}"
                        
                        elif "base64_data" in image_data:
                            mime_type = image_data.get("mime_type", "image/png") 
                            image_url = f"data:{mime_type};base64,{image_data['base64_data']}"
                        
                        elif "url" in image_data and image_data["url"].startswith("data:"):
                            image_url = image_data["url"]

                        if image_url:
                            content_parts.append({
                                "type": "image_url",
                                "image_url": {"url": image_url}
                            })
                            ui.info(f"📷 Image #{i+1} added to OpenAI request", "OpenAI")
                        else:
                            ui.warning(f"Failed to process image #{i+1}", "OpenAI")
                            
                    except Exception as e:
                        ui.warning(f"Failed to add image #{i+1}: {e}", "OpenAI")

                current_message["content"] = content_parts
            else:
                # Text-only content
                current_message["content"] = final_instruction

            messages.append(current_message)

            # Send initialization message
            yield Message(
                id=str(uuid.uuid4()),
                project_id=project_path,
                role="system",
                message_type="system",
                content=f"🚀 OpenAI Direct initialized (Model: {cli_model})",
                metadata_json={
                    "cli_type": self.cli_type.value,
                    "hidden_from_ui": True,
                },
                session_id=session_id,
                created_at=datetime.utcnow(),
            )

            ui.debug(f"Sending {len(messages)} messages to OpenAI (including history)", "OpenAI")
            ui.debug(f"Final user instruction length: {len(final_instruction)} chars", "OpenAI")
            ui.debug(f"User message preview: {final_instruction[:200]}{'...' if len(final_instruction) > 200 else ''}", "OpenAI")

            # Make streaming request to OpenAI
            stream = await self.client.chat.completions.create(
                model=cli_model,
                messages=messages,
                stream=True,
                temperature=0.7,
                max_tokens=4096,
            )

            # Stream response content with chunk handling (similar to Codex CLI)
            response_content = ""
            chunk_count = 0
            
            try:
                async for chunk in stream:
                    chunk_count += 1
                    
                    # Handle streaming deltas (similar to agent_message_delta)
                    if chunk.choices and len(chunk.choices) > 0:
                        choice = chunk.choices[0]
                        
                        if choice.delta and choice.delta.content:
                            content_delta = choice.delta.content
                            response_content += content_delta
                            
                            # Optional: Yield streaming chunks for real-time display
                            # This mimics Codex's agent_message_delta behavior
                            # For now, we accumulate and send complete response
                        
                        # Check for completion (similar to task_complete)
                        if choice.finish_reason:
                            ui.debug(f"OpenAI stream finished with reason: {choice.finish_reason}", "OpenAI")
                            break
                
                ui.debug(f"Processed {chunk_count} chunks from OpenAI stream", "OpenAI")
                
                # Yield the complete response with tool detection (similar to agent_message)
                if response_content.strip():
                    # Detect and emit tool usage messages first (like other adapters)
                    detected_tools = self._detect_and_emit_tools(
                        response_content, project_path, session_id
                    )
                    
                    # Emit tool use messages
                    for tool_message in detected_tools:
                        yield tool_message
                    
                    # Then emit the main assistant response
                    yield Message(
                        id=str(uuid.uuid4()),
                        project_id=project_path,
                        role="assistant",
                        message_type="chat",
                        content=response_content.strip(),
                        metadata_json={
                            "cli_type": self.cli_type.value,
                            "model_used": cli_model,
                            "tokens_estimated": len(response_content) // 4,  # Rough estimate
                            "chunks_processed": chunk_count,
                            "tools_detected": len(detected_tools),
                        },
                        session_id=session_id,
                        created_at=datetime.utcnow(),
                    )
                    
                    # Task completion signal (similar to Codex task_complete)
                    ui.success("OpenAI Direct task completed", "OpenAI")
                else:
                    # Handle empty response (similar to Codex error handling)
                    ui.warning("OpenAI returned empty response", "OpenAI")
                    yield Message(
                        id=str(uuid.uuid4()),
                        project_id=project_path,
                        role="assistant",
                        message_type="error", 
                        content="❌ OpenAI returned empty response",
                        metadata_json={
                            "error": "empty_response", 
                            "cli_type": self.cli_type.value,
                            "chunks_processed": chunk_count,
                        },
                        session_id=session_id,
                        created_at=datetime.utcnow(),
                    )
                    
            except Exception as stream_error:
                # Handle streaming errors (similar to Codex error handling)
                error_msg = f"OpenAI streaming error: {str(stream_error)}"
                ui.error(error_msg, "OpenAI")
                yield Message(
                    id=str(uuid.uuid4()),
                    project_id=project_path,
                    role="assistant",
                    message_type="error",
                    content=f"❌ {error_msg}",
                    metadata_json={
                        "error": "streaming_failed", 
                        "cli_type": self.cli_type.value,
                        "chunks_processed": chunk_count,
                    },
                    session_id=session_id,
                    created_at=datetime.utcnow(),
                )

            ui.success("OpenAI Direct execution completed", "OpenAI")

        except Exception as e:
            error_msg = f"OpenAI API request failed: {str(e)}"
            ui.error(error_msg, "OpenAI")
            yield Message(
                id=str(uuid.uuid4()),
                project_id=project_path,
                role="assistant",
                message_type="error",
                content=f"❌ {error_msg}",
                metadata_json={"error": "api_request_failed", "cli_type": self.cli_type.value},
                session_id=session_id,
                created_at=datetime.utcnow(),
            )

    async def get_session_id(self, project_id: str) -> Optional[str]:
        """Get session ID - OpenAI Direct uses conversation-based sessions"""
        # Return a conversation-based session ID for message grouping
        return f"openai_direct_{project_id}"

    async def set_session_id(self, project_id: str, session_id: str) -> None:
        """Store session ID - OpenAI Direct uses message history for context"""
        # Log that session context is managed through message history
        ui.debug(f"OpenAI Direct session context managed via message history for {project_id}", "OpenAI")

    def _detect_and_emit_tools(self, response_content: str, project_path: str, session_id: str) -> List[Message]:
        """Detect tool usage from OpenAI response text and create tool_use messages.
        
        This simulates the tool detection that other adapters get from their APIs.
        """
        tools_detected = []
        
        try:
            # File operation detection patterns
            file_patterns = [
                # Write/Create file patterns
                (r"(?i)(?:creating?|writing?|making?)\s+(?:file|script|component)?\s*[`'\"]?([^\s`'\"]+\.[a-zA-Z0-9]+)[`'\"]?", "Write"),
                (r"(?i)I'll create\s+[`'\"]?([^\s`'\"]+\.[a-zA-Z0-9]+)[`'\"]?", "Write"),
                (r"(?i)Let me create\s+[`'\"]?([^\s`'\"]+\.[a-zA-Z0-9]+)[`'\"]?", "Write"),
                
                # Edit/Update file patterns  
                (r"(?i)(?:editing|updating|modifying)\s+[`'\"]?([^\s`'\"]+\.[a-zA-Z0-9]+)[`'\"]?", "Edit"),
                (r"(?i)I'll (?:update|modify|edit)\s+[`'\"]?([^\s`'\"]+\.[a-zA-Z0-9]+)[`'\"]?", "Edit"),
                
                # Read file patterns
                (r"(?i)(?:reading|analyzing|examining)\s+[`'\"]?([^\s`'\"]+\.[a-zA-Z0-9]+)[`'\"]?", "Read"),
                (r"(?i)Let me (?:read|check|examine)\s+[`'\"]?([^\s`'\"]+\.[a-zA-Z0-9]+)[`'\"]?", "Read"),
            ]
            
            # Command/Terminal patterns
            command_patterns = [
                (r"(?i)(?:running|executing)\s+(?:command\s+)?[`'\"]([^`'\"]+)[`'\"]", "Bash"),
                (r"(?i)I'll run\s+[`'\"]([^`'\"]+)[`'\"]", "Bash"),
                (r"(?i)Let me run\s+[`'\"]([^`'\"]+)[`'\"]", "Bash"),
            ]
            
            # Search patterns
            search_patterns = [
                (r"(?i)(?:searching|finding|looking for)\s+[`'\"]([^`'\"]+)[`'\"]", "Grep"),
                (r"(?i)I'll search for\s+[`'\"]([^`'\"]+)[`'\"]", "Grep"),
            ]
            
            # Web search patterns
            web_patterns = [
                (r"(?i)(?:searching the web|web search|google search)\s+for\s+[`'\"]([^`'\"]+)[`'\"]", "WebSearch"),
                (r"(?i)I'll search online for\s+[`'\"]([^`'\"]+)[`'\"]", "WebSearch"),
            ]
            
            all_patterns = [
                (file_patterns, "file"),
                (command_patterns, "command"), 
                (search_patterns, "search"),
                (web_patterns, "web")
            ]
            
            for pattern_group, category in all_patterns:
                for pattern, tool_name in pattern_group:
                    import re
                    matches = re.finditer(pattern, response_content)
                    
                    for match in matches:
                        target = match.group(1) if match.groups() else ""
                        
                        # Create tool input based on detected pattern
                        if category == "file":
                            tool_input = {"file_path": target, "path": target}
                        elif category == "command":
                            tool_input = {"command": target}
                        elif category in ["search", "web"]:
                            tool_input = {"query": target, "pattern": target}
                        else:
                            tool_input = {"target": target}
                        
                        # Create tool summary using base class method
                        summary = self._create_tool_summary(tool_name, tool_input)
                        
                        # Create tool use message
                        tool_message = Message(
                            id=str(uuid.uuid4()),
                            project_id=project_path,
                            role="assistant",
                            message_type="tool_use",
                            content=summary,
                            metadata_json={
                                "cli_type": self.cli_type.value,
                                "tool_name": tool_name,
                                "tool_input": tool_input,
                                "detected_from": "text_analysis",
                                "pattern_match": match.group(0)[:100] + ("..." if len(match.group(0)) > 100 else "")
                            },
                            session_id=session_id,
                            created_at=datetime.utcnow(),
                        )
                        
                        tools_detected.append(tool_message)
                        ui.info(f"Detected tool usage: {tool_name} - {target}", "OpenAI")
                        
                        # Avoid too many detections from same text
                        if len(tools_detected) >= 5:
                            break
                
                if len(tools_detected) >= 5:
                    break
            
            ui.debug(f"Detected {len(tools_detected)} tools from OpenAI response", "OpenAI")
            
        except Exception as e:
            ui.warning(f"Tool detection failed: {e}", "OpenAI")
        
        return tools_detected


__all__ = ["OpenAIDirectCLI"]