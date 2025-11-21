import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { SSEClientTransport } from "@modelcontextprotocol/sdk/client/sse.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import { Transport } from "@modelcontextprotocol/sdk/shared/transport.js";
import { spawn, ChildProcess } from "child_process";

interface Tool {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

interface MCPConnectionOptions {
  name?: string;
  version?: string;
}

/**
 * Base class for MCP server connections.
 */
abstract class MCPConnection {
  protected client: Client | null = null;
  protected transport: Transport | null = null;
  protected options: MCPConnectionOptions;

  constructor(options: MCPConnectionOptions = {}) {
    this.options = {
      name: options.name ?? "mcp-client",
      version: options.version ?? "1.0.0",
    };
  }

  /**
   * Create the transport based on connection type.
   */
  protected abstract createTransport(): Promise<Transport>;

  /**
   * Initialize MCP server connection.
   */
  async connect(): Promise<this> {
    this.transport = await this.createTransport();

    this.client = new Client(
      { name: this.options.name!, version: this.options.version! },
      { capabilities: {} }
    );

    await this.client.connect(this.transport);
    return this;
  }

  /**
   * Clean up MCP server connection resources.
   */
  async disconnect(): Promise<void> {
    if (this.client) {
      await this.client.close();
      this.client = null;
    }
    this.transport = null;
  }

  /**
   * Retrieve available tools from the MCP server.
   */
  async listTools(): Promise<Tool[]> {
    if (!this.client) {
      throw new Error("Not connected. Call connect() first.");
    }

    const response = await this.client.listTools();
    return response.tools.map((tool) => ({
      name: tool.name,
      description: tool.description ?? "",
      inputSchema: tool.inputSchema as Record<string, unknown>,
    }));
  }

  /**
   * Call a tool on the MCP server with provided arguments.
   */
  async callTool(
    toolName: string,
    args: Record<string, unknown>
  ): Promise<unknown> {
    if (!this.client) {
      throw new Error("Not connected. Call connect() first.");
    }

    const result = await this.client.callTool({ name: toolName, arguments: args });
    return result.content;
  }

  /**
   * Execute a callback with automatic connection management.
   */
  async withConnection<T>(callback: (connection: this) => Promise<T>): Promise<T> {
    try {
      await this.connect();
      return await callback(this);
    } finally {
      await this.disconnect();
    }
  }
}

interface StdioOptions extends MCPConnectionOptions {
  command: string;
  args?: string[];
  env?: Record<string, string>;
}

/**
 * MCP connection using standard input/output.
 */
class MCPConnectionStdio extends MCPConnection {
  private command: string;
  private args: string[];
  private env: Record<string, string> | undefined;
  private childProcess: ChildProcess | null = null;

  constructor(options: StdioOptions) {
    super(options);
    this.command = options.command;
    this.args = options.args ?? [];
    this.env = options.env;
  }

  protected async createTransport(): Promise<Transport> {
    const serverParameters = {
      command: this.command,
      args: this.args,
      env: this.env,
    };

    const transport = new StdioClientTransport(serverParameters);
    return transport;
  }

  async disconnect(): Promise<void> {
    await super.disconnect();
    if (this.childProcess) {
      this.childProcess.kill();
      this.childProcess = null;
    }
  }
}

interface SSEOptions extends MCPConnectionOptions {
  url: string;
  headers?: Record<string, string>;
}

/**
 * MCP connection using Server-Sent Events.
 */
class MCPConnectionSSE extends MCPConnection {
  private url: string;
  private headers: Record<string, string>;

  constructor(options: SSEOptions) {
    super(options);
    this.url = options.url;
    this.headers = options.headers ?? {};
  }

  protected async createTransport(): Promise<Transport> {
    const url = new URL(this.url);
    const transport = new SSEClientTransport(url, {
      requestInit: {
        headers: this.headers,
      },
    });
    return transport;
  }
}

interface HTTPOptions extends MCPConnectionOptions {
  url: string;
  headers?: Record<string, string>;
}

/**
 * MCP connection using Streamable HTTP.
 */
class MCPConnectionHTTP extends MCPConnection {
  private url: string;
  private headers: Record<string, string>;

  constructor(options: HTTPOptions) {
    super(options);
    this.url = options.url;
    this.headers = options.headers ?? {};
  }

  protected async createTransport(): Promise<Transport> {
    const url = new URL(this.url);
    const transport = new StreamableHTTPClientTransport(url, {
      requestInit: {
        headers: this.headers,
      },
    });
    return transport;
  }
}

type TransportType = "stdio" | "sse" | "http" | "streamable_http" | "streamable-http";

interface CreateConnectionOptions {
  transport: TransportType;
  command?: string;
  args?: string[];
  env?: Record<string, string>;
  url?: string;
  headers?: Record<string, string>;
  name?: string;
  version?: string;
}

/**
 * Factory function to create the appropriate MCP connection.
 *
 * @param options - Connection configuration options
 * @param options.transport - Connection type ("stdio", "sse", or "http")
 * @param options.command - Command to run (stdio only)
 * @param options.args - Command arguments (stdio only)
 * @param options.env - Environment variables (stdio only)
 * @param options.url - Server URL (sse and http only)
 * @param options.headers - HTTP headers (sse and http only)
 * @returns MCPConnection instance
 */
function createConnection(options: CreateConnectionOptions): MCPConnection {
  const transportType = options.transport.toLowerCase() as TransportType;

  switch (transportType) {
    case "stdio":
      if (!options.command) {
        throw new Error("Command is required for stdio transport");
      }
      return new MCPConnectionStdio({
        command: options.command,
        args: options.args,
        env: options.env,
        name: options.name,
        version: options.version,
      });

    case "sse":
      if (!options.url) {
        throw new Error("URL is required for sse transport");
      }
      return new MCPConnectionSSE({
        url: options.url,
        headers: options.headers,
        name: options.name,
        version: options.version,
      });

    case "http":
    case "streamable_http":
    case "streamable-http":
      if (!options.url) {
        throw new Error("URL is required for http transport");
      }
      return new MCPConnectionHTTP({
        url: options.url,
        headers: options.headers,
        name: options.name,
        version: options.version,
      });

    default:
      throw new Error(
        `Unsupported transport type: ${options.transport}. Use 'stdio', 'sse', or 'http'`
      );
  }
}

export {
  MCPConnection,
  MCPConnectionStdio,
  MCPConnectionSSE,
  MCPConnectionHTTP,
  createConnection,
  Tool,
  MCPConnectionOptions,
  StdioOptions,
  SSEOptions,
  HTTPOptions,
  CreateConnectionOptions,
  TransportType,
};
