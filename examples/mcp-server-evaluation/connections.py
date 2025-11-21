"""MCP Server Connection Handlers

This module provides connection classes for different MCP transport types.
"""

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger(__name__)


class MCPConnection(ABC):
    """Abstract base class for MCP connections."""

    @abstractmethod
    async def connect(self) -> None:
        """Establish connection to the MCP server."""
        pass

    @abstractmethod
    async def disconnect(self) -> None:
        """Close the connection to the MCP server."""
        pass

    @abstractmethod
    async def list_tools(self) -> list[dict[str, Any]]:
        """List available tools from the MCP server.

        Returns:
            List of tool definitions in Anthropic tool format.
        """
        pass

    @abstractmethod
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Call a tool on the MCP server.

        Args:
            name: The name of the tool to call.
            arguments: The arguments to pass to the tool.

        Returns:
            The tool's response.
        """
        pass

    async def __aenter__(self) -> "MCPConnection":
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.disconnect()


class StdioConnection(MCPConnection):
    """Connection to an MCP server via stdio."""

    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
    ):
        """Initialize stdio connection.

        Args:
            command: The command to run.
            args: Arguments for the command.
            env: Environment variables.
        """
        self.command = command
        self.args = args or []
        self.env = env
        self.process: asyncio.subprocess.Process | None = None
        self._tools: list[dict[str, Any]] = []
        self._request_id = 0

    async def connect(self) -> None:
        """Start the MCP server process."""
        import os

        # Merge environment variables
        process_env = os.environ.copy()
        if self.env:
            process_env.update(self.env)

        cmd = [self.command] + self.args
        logger.debug(f"Starting MCP server: {' '.join(cmd)}")

        self.process = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=process_env,
        )

        # Send initialize request
        await self._send_request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "mcp-eval", "version": "1.0.0"},
        })

        # Send initialized notification
        await self._send_notification("notifications/initialized", {})

    async def disconnect(self) -> None:
        """Stop the MCP server process."""
        if self.process:
            try:
                self.process.terminate()
                await asyncio.wait_for(self.process.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                self.process.kill()
            self.process = None

    async def _send_request(self, method: str, params: dict[str, Any]) -> Any:
        """Send a JSON-RPC request and wait for response."""
        if not self.process or not self.process.stdin or not self.process.stdout:
            raise RuntimeError("Not connected to MCP server")

        self._request_id += 1
        request = {
            "jsonrpc": "2.0",
            "id": self._request_id,
            "method": method,
            "params": params,
        }

        request_bytes = json.dumps(request).encode() + b"\n"
        self.process.stdin.write(request_bytes)
        await self.process.stdin.drain()

        # Read response
        response_line = await self.process.stdout.readline()
        if not response_line:
            raise RuntimeError("No response from MCP server")

        response = json.loads(response_line.decode())

        if "error" in response:
            raise RuntimeError(f"MCP error: {response['error']}")

        return response.get("result")

    async def _send_notification(self, method: str, params: dict[str, Any]) -> None:
        """Send a JSON-RPC notification (no response expected)."""
        if not self.process or not self.process.stdin:
            raise RuntimeError("Not connected to MCP server")

        notification = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        }

        notification_bytes = json.dumps(notification).encode() + b"\n"
        self.process.stdin.write(notification_bytes)
        await self.process.stdin.drain()

    async def list_tools(self) -> list[dict[str, Any]]:
        """List available tools from the MCP server."""
        result = await self._send_request("tools/list", {})
        mcp_tools = result.get("tools", [])

        # Convert MCP tool format to Anthropic tool format
        anthropic_tools = []
        for tool in mcp_tools:
            anthropic_tools.append({
                "name": tool["name"],
                "description": tool.get("description", ""),
                "input_schema": tool.get("inputSchema", {"type": "object", "properties": {}}),
            })

        self._tools = anthropic_tools
        return anthropic_tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Call a tool on the MCP server."""
        result = await self._send_request("tools/call", {
            "name": name,
            "arguments": arguments,
        })

        # Extract content from MCP response
        content = result.get("content", [])
        if len(content) == 1 and content[0].get("type") == "text":
            return content[0].get("text", "")
        return content


class HTTPConnection(MCPConnection):
    """Connection to an MCP server via HTTP."""

    def __init__(self, url: str, headers: dict[str, str] | None = None):
        """Initialize HTTP connection.

        Args:
            url: The MCP server URL.
            headers: HTTP headers to include in requests.
        """
        self.url = url.rstrip("/")
        self.headers = headers or {}
        self._session = None
        self._tools: list[dict[str, Any]] = []

    async def connect(self) -> None:
        """Initialize HTTP session."""
        try:
            import aiohttp
            self._session = aiohttp.ClientSession(headers=self.headers)
        except ImportError:
            raise ImportError("aiohttp is required for HTTP connections. Install with: pip install aiohttp")

        # Initialize the connection
        async with self._session.post(
            f"{self.url}/initialize",
            json={
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "mcp-eval", "version": "1.0.0"},
            },
        ) as response:
            response.raise_for_status()

    async def disconnect(self) -> None:
        """Close HTTP session."""
        if self._session:
            await self._session.close()
            self._session = None

    async def list_tools(self) -> list[dict[str, Any]]:
        """List available tools from the MCP server."""
        if not self._session:
            raise RuntimeError("Not connected to MCP server")

        async with self._session.get(f"{self.url}/tools/list") as response:
            response.raise_for_status()
            result = await response.json()

        mcp_tools = result.get("tools", [])

        # Convert MCP tool format to Anthropic tool format
        anthropic_tools = []
        for tool in mcp_tools:
            anthropic_tools.append({
                "name": tool["name"],
                "description": tool.get("description", ""),
                "input_schema": tool.get("inputSchema", {"type": "object", "properties": {}}),
            })

        self._tools = anthropic_tools
        return anthropic_tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Call a tool on the MCP server."""
        if not self._session:
            raise RuntimeError("Not connected to MCP server")

        async with self._session.post(
            f"{self.url}/tools/call",
            json={"name": name, "arguments": arguments},
        ) as response:
            response.raise_for_status()
            result = await response.json()

        # Extract content from MCP response
        content = result.get("content", [])
        if len(content) == 1 and content[0].get("type") == "text":
            return content[0].get("text", "")
        return content


class SSEConnection(MCPConnection):
    """Connection to an MCP server via Server-Sent Events."""

    def __init__(self, url: str, headers: dict[str, str] | None = None):
        """Initialize SSE connection.

        Args:
            url: The MCP server URL.
            headers: HTTP headers to include in requests.
        """
        self.url = url.rstrip("/")
        self.headers = headers or {}
        self._session = None
        self._tools: list[dict[str, Any]] = []

    async def connect(self) -> None:
        """Initialize SSE connection."""
        try:
            import aiohttp
            self._session = aiohttp.ClientSession(headers=self.headers)
        except ImportError:
            raise ImportError("aiohttp is required for SSE connections. Install with: pip install aiohttp")

        # Note: Real SSE implementation would establish an event stream here
        logger.info(f"SSE connection to {self.url} initialized")

    async def disconnect(self) -> None:
        """Close SSE connection."""
        if self._session:
            await self._session.close()
            self._session = None

    async def list_tools(self) -> list[dict[str, Any]]:
        """List available tools from the MCP server."""
        if not self._session:
            raise RuntimeError("Not connected to MCP server")

        # SSE typically uses POST for requests
        async with self._session.post(
            f"{self.url}/tools/list",
            json={},
        ) as response:
            response.raise_for_status()
            result = await response.json()

        mcp_tools = result.get("tools", [])

        # Convert MCP tool format to Anthropic tool format
        anthropic_tools = []
        for tool in mcp_tools:
            anthropic_tools.append({
                "name": tool["name"],
                "description": tool.get("description", ""),
                "input_schema": tool.get("inputSchema", {"type": "object", "properties": {}}),
            })

        self._tools = anthropic_tools
        return anthropic_tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Call a tool on the MCP server."""
        if not self._session:
            raise RuntimeError("Not connected to MCP server")

        async with self._session.post(
            f"{self.url}/tools/call",
            json={"name": name, "arguments": arguments},
        ) as response:
            response.raise_for_status()
            result = await response.json()

        # Extract content from MCP response
        content = result.get("content", [])
        if len(content) == 1 and content[0].get("type") == "text":
            return content[0].get("text", "")
        return content


def create_connection(
    transport: str,
    command: str | None = None,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    url: str | None = None,
    headers: dict[str, str] | None = None,
) -> MCPConnection:
    """Create an MCP connection based on transport type.

    Args:
        transport: The transport type ('stdio', 'http', or 'sse').
        command: Command for stdio transport.
        args: Arguments for stdio transport.
        env: Environment variables for stdio transport.
        url: URL for http/sse transport.
        headers: HTTP headers for http/sse transport.

    Returns:
        An MCPConnection instance.

    Raises:
        ValueError: If required parameters are missing.
    """
    if transport == "stdio":
        if not command:
            raise ValueError("Command is required for stdio transport")
        return StdioConnection(command, args, env)

    elif transport == "http":
        if not url:
            raise ValueError("URL is required for HTTP transport")
        return HTTPConnection(url, headers)

    elif transport == "sse":
        if not url:
            raise ValueError("URL is required for SSE transport")
        return SSEConnection(url, headers)

    else:
        raise ValueError(f"Unknown transport type: {transport}")
