import {
  createConnection,
  MCPConnectionStdio,
  MCPConnectionSSE,
  MCPConnectionHTTP,
} from "./mcp-connection.js";

// Example 1: Using the factory function with stdio transport
async function exampleStdioFactory() {
  const connection = createConnection({
    transport: "stdio",
    command: "npx",
    args: ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
  });

  await connection.withConnection(async (conn) => {
    const tools = await conn.listTools();
    console.log("Available tools:", tools.map((t) => t.name));

    // Example tool call
    const result = await conn.callTool("read_file", { path: "/tmp/test.txt" });
    console.log("Result:", result);
  });
}

// Example 2: Direct class instantiation with SSE
async function exampleSSEDirect() {
  const connection = new MCPConnectionSSE({
    url: "http://localhost:8080/sse",
    headers: {
      Authorization: "Bearer your-token",
    },
  });

  try {
    await connection.connect();
    const tools = await connection.listTools();
    console.log("SSE tools:", tools);
  } finally {
    await connection.disconnect();
  }
}

// Example 3: HTTP streamable connection
async function exampleHTTP() {
  const connection = createConnection({
    transport: "http",
    url: "http://localhost:8080/mcp",
    headers: {
      "X-API-Key": "your-api-key",
    },
    name: "my-client",
    version: "2.0.0",
  });

  await connection.withConnection(async (conn) => {
    const tools = await conn.listTools();
    console.log("HTTP tools:", tools);
  });
}

// Example 4: Manual connection management
async function exampleManualManagement() {
  const connection = new MCPConnectionStdio({
    command: "node",
    args: ["./my-mcp-server.js"],
    env: {
      ...process.env,
      DEBUG: "true",
    } as Record<string, string>,
  });

  await connection.connect();

  try {
    // List available tools
    const tools = await connection.listTools();
    console.log("Tools:");
    for (const tool of tools) {
      console.log(`  - ${tool.name}: ${tool.description}`);
    }

    // Call a specific tool
    if (tools.some((t) => t.name === "get_weather")) {
      const weather = await connection.callTool("get_weather", {
        location: "San Francisco",
      });
      console.log("Weather:", weather);
    }
  } finally {
    await connection.disconnect();
  }
}

// Run examples
async function main() {
  console.log("MCP Client Examples\n");

  // Uncomment the example you want to run:
  // await exampleStdioFactory();
  // await exampleSSEDirect();
  // await exampleHTTP();
  // await exampleManualManagement();

  console.log("Edit this file and uncomment an example to run it.");
}

main().catch(console.error);
