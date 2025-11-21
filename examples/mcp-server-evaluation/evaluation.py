"""MCP Server Evaluation Harness

This script evaluates MCP servers by running test questions against them using Claude.
"""

import argparse
import asyncio
import json
import logging
import re
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from anthropic import Anthropic, APIError, RateLimitError

from connections import create_connection

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Default timeout for tool calls in seconds
DEFAULT_TOOL_TIMEOUT = 60.0

# API retry configuration
MAX_API_RETRIES = 4
INITIAL_RETRY_DELAY = 2.0

EVALUATION_PROMPT = """You are an AI assistant with access to tools.

When given a task, you MUST:
1. Use the available tools to complete the task
2. Provide summary of each step in your approach, wrapped in <summary> tags
3. Provide feedback on the tools provided, wrapped in <feedback> tags
4. Provide your final response, wrapped in <response> tags

Summary Requirements:
- In your <summary> tags, you must explain:
  - The steps you took to complete the task
  - Which tools you used, in what order, and why
  - The inputs you provided to each tool
  - The outputs you received from each tool
  - A summary for how you arrived at the response

Feedback Requirements:
- In your <feedback> tags, provide constructive feedback on the tools:
  - Comment on tool names: Are they clear and descriptive?
  - Comment on input parameters: Are they well-documented? Are required vs optional parameters clear?
  - Comment on descriptions: Do they accurately describe what the tool does?
  - Comment on any errors encountered during tool usage: Did the tool fail to execute? Did the tool return too many tokens?
  - Identify specific areas for improvement and explain WHY they would help
  - Be specific and actionable in your suggestions

Response Requirements:
- Your response should be concise and directly address what was asked
- Always wrap your final response in <response> tags
- If you cannot solve the task return <response>NOT_FOUND</response>
- For numeric responses, provide just the number
- For IDs, provide just the ID
- For names or text, provide the exact text requested
- Your response should go last"""


def parse_evaluation_file(file_path: Path) -> list[dict[str, Any]]:
    """Parse XML evaluation file with qa_pair elements.

    Args:
        file_path: Path to the XML evaluation file.

    Returns:
        List of dictionaries with 'question' and 'answer' keys.

    Raises:
        ValueError: If the file contains no valid QA pairs.
    """
    try:
        tree = ET.parse(file_path)
        root = tree.getroot()
        evaluations = []

        for qa_pair in root.findall(".//qa_pair"):
            question_elem = qa_pair.find("question")
            answer_elem = qa_pair.find("answer")

            if question_elem is not None and answer_elem is not None:
                question = (question_elem.text or "").strip()
                answer = (answer_elem.text or "").strip()

                if question and answer:
                    evaluations.append({
                        "question": question,
                        "answer": answer,
                    })
                else:
                    logger.warning(f"Skipping QA pair with empty question or answer")

        if not evaluations:
            raise ValueError(f"No valid QA pairs found in {file_path}")

        return evaluations
    except ET.ParseError as e:
        raise ValueError(f"Invalid XML in evaluation file {file_path}: {e}")


def extract_xml_content(text: str, tag: str) -> str | None:
    """Extract content from XML tags.

    Uses a more robust approach that handles basic nested content.

    Args:
        text: The text to search in.
        tag: The XML tag name to extract content from.

    Returns:
        The extracted content or None if not found.
    """
    # Use a non-greedy match but account for the last occurrence
    pattern = rf"<{tag}>(.*?)</{tag}>"
    matches = re.findall(pattern, text, re.DOTALL)
    if not matches:
        return None

    # Return the last match (in case of multiple), stripped
    content = matches[-1].strip()

    # Unescape basic XML entities
    content = content.replace("&lt;", "<")
    content = content.replace("&gt;", ">")
    content = content.replace("&amp;", "&")
    content = content.replace("&quot;", '"')
    content = content.replace("&apos;", "'")

    return content


def normalize_answer(answer: str) -> str:
    """Normalize an answer for comparison.

    Args:
        answer: The answer string to normalize.

    Returns:
        Normalized answer string.
    """
    # Strip whitespace and convert to lowercase
    normalized = answer.strip().lower()

    # Remove common punctuation that doesn't affect meaning
    normalized = normalized.rstrip(".")

    # Normalize whitespace
    normalized = " ".join(normalized.split())

    return normalized


def calculate_score(expected: str, actual: str | None) -> float:
    """Calculate score for an answer.

    Supports exact match and normalized comparison.

    Args:
        expected: The expected answer.
        actual: The actual answer from the model.

    Returns:
        Score between 0.0 and 1.0.
    """
    if actual is None:
        return 0.0

    # Exact match
    if expected == actual:
        return 1.0

    # Normalized match
    if normalize_answer(expected) == normalize_answer(actual):
        return 1.0

    # Try numeric comparison for numeric answers
    try:
        expected_num = float(expected)
        actual_num = float(actual)
        # Allow small floating point differences
        if abs(expected_num - actual_num) < 1e-9:
            return 1.0
    except ValueError:
        pass

    return 0.0


async def call_api_with_retry(
    client: Anthropic,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    system: str,
) -> Any:
    """Call the Anthropic API with exponential backoff retry.

    Args:
        client: The Anthropic client.
        model: The model to use.
        messages: The messages to send.
        tools: The tools available.
        system: The system prompt.

    Returns:
        The API response.

    Raises:
        APIError: If all retries fail.
    """
    delay = INITIAL_RETRY_DELAY
    last_exception = None

    for attempt in range(MAX_API_RETRIES + 1):
        try:
            return await asyncio.to_thread(
                client.messages.create,
                model=model,
                max_tokens=4096,
                system=system,
                messages=messages,
                tools=tools,
            )
        except RateLimitError as e:
            last_exception = e
            if attempt < MAX_API_RETRIES:
                logger.warning(f"Rate limited, retrying in {delay}s (attempt {attempt + 1}/{MAX_API_RETRIES})")
                await asyncio.sleep(delay)
                delay *= 2
            else:
                raise
        except APIError as e:
            # Only retry on transient errors (5xx)
            if e.status_code and e.status_code >= 500:
                last_exception = e
                if attempt < MAX_API_RETRIES:
                    logger.warning(f"API error {e.status_code}, retrying in {delay}s (attempt {attempt + 1}/{MAX_API_RETRIES})")
                    await asyncio.sleep(delay)
                    delay *= 2
                else:
                    raise
            else:
                raise

    raise last_exception


async def execute_tool_call(
    connection: Any,
    tool_name: str,
    tool_input: dict[str, Any],
    timeout: float = DEFAULT_TOOL_TIMEOUT,
) -> tuple[str, float]:
    """Execute a single tool call with timeout.

    Args:
        connection: The MCP connection.
        tool_name: Name of the tool to call.
        tool_input: Input parameters for the tool.
        timeout: Timeout in seconds.

    Returns:
        Tuple of (response_string, duration_seconds).
    """
    start_time = time.time()

    try:
        result = await asyncio.wait_for(
            connection.call_tool(tool_name, tool_input),
            timeout=timeout,
        )
        response = json.dumps(result) if isinstance(result, (dict, list)) else str(result)
    except asyncio.TimeoutError:
        response = f"Error: Tool '{tool_name}' timed out after {timeout}s"
        logger.warning(f"Tool '{tool_name}' timed out after {timeout}s")
    except Exception as e:
        response = f"Error executing tool '{tool_name}': {str(e)}\n{traceback.format_exc()}"
        logger.error(f"Tool '{tool_name}' failed: {e}")

    duration = time.time() - start_time
    return response, duration


async def agent_loop(
    client: Anthropic,
    model: str,
    question: str,
    tools: list[dict[str, Any]],
    connection: Any,
    tool_timeout: float = DEFAULT_TOOL_TIMEOUT,
) -> tuple[str | None, dict[str, Any]]:
    """Run the agent loop with MCP tools.

    Handles multiple parallel tool calls in a single response.

    Args:
        client: The Anthropic client.
        model: The model to use.
        question: The question to answer.
        tools: Available tools.
        connection: The MCP connection.
        tool_timeout: Timeout for each tool call.

    Returns:
        Tuple of (response_text, tool_metrics).
    """
    messages = [{"role": "user", "content": question}]
    tool_metrics: dict[str, dict[str, Any]] = {}

    response = await call_api_with_retry(client, model, messages, tools, EVALUATION_PROMPT)
    messages.append({"role": "assistant", "content": response.content})

    while response.stop_reason == "tool_use":
        # Collect ALL tool_use blocks (handles parallel tool calls)
        tool_uses = [block for block in response.content if block.type == "tool_use"]

        if not tool_uses:
            break

        # Execute all tool calls (could be parallelized further if needed)
        tool_results = []
        for tool_use in tool_uses:
            tool_name = tool_use.name
            tool_input = tool_use.input

            logger.debug(f"Executing tool '{tool_name}' with input: {tool_input}")

            tool_response, duration = await execute_tool_call(
                connection, tool_name, tool_input, tool_timeout
            )

            # Track metrics
            if tool_name not in tool_metrics:
                tool_metrics[tool_name] = {"count": 0, "durations": [], "errors": 0}
            tool_metrics[tool_name]["count"] += 1
            tool_metrics[tool_name]["durations"].append(duration)
            if tool_response.startswith("Error"):
                tool_metrics[tool_name]["errors"] += 1

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_use.id,
                "content": tool_response,
            })

        messages.append({"role": "user", "content": tool_results})

        response = await call_api_with_retry(client, model, messages, tools, EVALUATION_PROMPT)
        messages.append({"role": "assistant", "content": response.content})

    # Extract text response
    response_text = next(
        (block.text for block in response.content if hasattr(block, "text")),
        None,
    )
    return response_text, tool_metrics


async def evaluate_single_task(
    client: Anthropic,
    model: str,
    qa_pair: dict[str, Any],
    tools: list[dict[str, Any]],
    connection: Any,
    task_index: int,
    tool_timeout: float = DEFAULT_TOOL_TIMEOUT,
) -> dict[str, Any]:
    """Evaluate a single QA pair with the given tools.

    Args:
        client: The Anthropic client.
        model: The model to use.
        qa_pair: Dictionary with 'question' and 'answer'.
        tools: Available tools.
        connection: The MCP connection.
        task_index: Index of this task (for logging).
        tool_timeout: Timeout for tool calls.

    Returns:
        Dictionary with evaluation results.
    """
    start_time = time.time()

    logger.info(f"Task {task_index + 1}: {qa_pair['question'][:80]}...")

    try:
        response, tool_metrics = await agent_loop(
            client, model, qa_pair["question"], tools, connection, tool_timeout
        )

        response_value = extract_xml_content(response, "response") if response else None
        summary = extract_xml_content(response, "summary") if response else None
        feedback = extract_xml_content(response, "feedback") if response else None
        error = None

    except Exception as e:
        logger.error(f"Task {task_index + 1} failed: {e}")
        response_value = None
        summary = None
        feedback = None
        tool_metrics = {}
        error = str(e)

    duration_seconds = time.time() - start_time
    score = calculate_score(qa_pair["answer"], response_value)

    return {
        "question": qa_pair["question"],
        "expected": qa_pair["answer"],
        "actual": response_value,
        "score": score,
        "total_duration": duration_seconds,
        "tool_calls": tool_metrics,
        "num_tool_calls": sum(m["count"] for m in tool_metrics.values()),
        "summary": summary,
        "feedback": feedback,
        "error": error,
    }


def save_partial_results(results: list[dict[str, Any]], output_path: Path) -> None:
    """Save partial results to a JSON file.

    Args:
        results: List of result dictionaries.
        output_path: Path to save results to.
    """
    partial_path = output_path.with_suffix(".partial.json")
    try:
        partial_path.write_text(json.dumps(results, indent=2, default=str))
        logger.debug(f"Saved partial results to {partial_path}")
    except Exception as e:
        logger.warning(f"Failed to save partial results: {e}")


REPORT_HEADER = """
# Evaluation Report

## Summary

- **Accuracy**: {correct}/{total} ({accuracy:.1f}%)
- **Average Task Duration**: {average_duration_s:.2f}s
- **Average Tool Calls per Task**: {average_tool_calls:.2f}
- **Total Tool Calls**: {total_tool_calls}
- **Tasks with Errors**: {error_count}

---
"""

TASK_TEMPLATE = """
### Task {task_num}

**Question**: {question}
**Ground Truth Answer**: `{expected_answer}`
**Actual Answer**: `{actual_answer}`
**Correct**: {correct_indicator}
**Score**: {score:.2f}
**Duration**: {total_duration:.2f}s
**Tool Calls**: {tool_calls}
{error_section}
**Summary**
{summary}

**Feedback**
{feedback}

---
"""


async def run_evaluation(
    eval_path: Path,
    connection: Any,
    model: str = "claude-sonnet-4-20250514",
    output_path: Path | None = None,
    tool_timeout: float = DEFAULT_TOOL_TIMEOUT,
) -> str:
    """Run evaluation with MCP server tools.

    Args:
        eval_path: Path to the evaluation XML file.
        connection: The MCP connection.
        model: The Claude model to use.
        output_path: Optional path for saving partial results.
        tool_timeout: Timeout for tool calls.

    Returns:
        The evaluation report as a string.
    """
    logger.info("Starting Evaluation")

    client = Anthropic()

    tools = await connection.list_tools()
    logger.info(f"Loaded {len(tools)} tools from MCP server")

    qa_pairs = parse_evaluation_file(eval_path)
    logger.info(f"Loaded {len(qa_pairs)} evaluation tasks")

    results = []
    for i, qa_pair in enumerate(qa_pairs):
        logger.info(f"Processing task {i + 1}/{len(qa_pairs)}")
        result = await evaluate_single_task(
            client, model, qa_pair, tools, connection, i, tool_timeout
        )
        results.append(result)

        # Save partial results if output path specified
        if output_path:
            save_partial_results(results, output_path)

    # Calculate statistics
    total = len(results)
    correct = sum(1 for r in results if r["score"] == 1.0)
    accuracy = (correct / total) * 100 if total > 0 else 0
    average_duration_s = sum(r["total_duration"] for r in results) / total if total > 0 else 0
    average_tool_calls = sum(r["num_tool_calls"] for r in results) / total if total > 0 else 0
    total_tool_calls = sum(r["num_tool_calls"] for r in results)
    error_count = sum(1 for r in results if r.get("error"))

    report = REPORT_HEADER.format(
        correct=correct,
        total=total,
        accuracy=accuracy,
        average_duration_s=average_duration_s,
        average_tool_calls=average_tool_calls,
        total_tool_calls=total_tool_calls,
        error_count=error_count,
    )

    report += "".join([
        TASK_TEMPLATE.format(
            task_num=i + 1,
            question=result["question"],
            expected_answer=result["expected"],
            actual_answer=result["actual"] or "N/A",
            correct_indicator="PASS" if result["score"] == 1.0 else "FAIL",
            score=result["score"],
            total_duration=result["total_duration"],
            tool_calls=json.dumps(result["tool_calls"], indent=2),
            error_section=f"**Error**: {result['error']}\n" if result.get("error") else "",
            summary=result["summary"] or "N/A",
            feedback=result["feedback"] or "N/A",
        )
        for i, result in enumerate(results)
    ])

    # Clean up partial results file on success
    if output_path:
        partial_path = output_path.with_suffix(".partial.json")
        if partial_path.exists():
            partial_path.unlink()
            logger.debug(f"Cleaned up partial results file: {partial_path}")

    logger.info(f"Evaluation complete: {correct}/{total} correct ({accuracy:.1f}%)")
    return report


def parse_headers(header_list: list[str] | None) -> dict[str, str]:
    """Parse header strings in format 'Key: Value' into a dictionary.

    Args:
        header_list: List of header strings.

    Returns:
        Dictionary of headers.
    """
    headers = {}
    if not header_list:
        return headers

    for header in header_list:
        if ":" in header:
            key, value = header.split(":", 1)
            headers[key.strip()] = value.strip()
        else:
            logger.warning(f"Ignoring malformed header: {header}")
    return headers


def parse_env_vars(env_list: list[str] | None) -> dict[str, str]:
    """Parse environment variable strings in format 'KEY=VALUE' into a dictionary.

    Args:
        env_list: List of environment variable strings.

    Returns:
        Dictionary of environment variables.
    """
    env = {}
    if not env_list:
        return env

    for env_var in env_list:
        if "=" in env_var:
            key, value = env_var.split("=", 1)
            env[key.strip()] = value.strip()
        else:
            logger.warning(f"Ignoring malformed environment variable: {env_var}")
    return env


async def main():
    parser = argparse.ArgumentParser(
        description="Evaluate MCP servers using test questions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate a local stdio MCP server
  python evaluation.py -t stdio -c python -a my_server.py eval.xml

  # Evaluate an SSE MCP server
  python evaluation.py -t sse -u https://example.com/mcp -H "Authorization: Bearer token" eval.xml

  # Evaluate an HTTP MCP server with custom model
  python evaluation.py -t http -u https://example.com/mcp -m claude-sonnet-4-20250514 eval.xml
        """,
    )

    parser.add_argument("eval_file", type=Path, help="Path to evaluation XML file")
    parser.add_argument("-t", "--transport", choices=["stdio", "sse", "http"], default="stdio", help="Transport type (default: stdio)")
    parser.add_argument("-m", "--model", default="claude-sonnet-4-20250514", help="Claude model to use (default: claude-sonnet-4-20250514)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TOOL_TIMEOUT, help=f"Tool call timeout in seconds (default: {DEFAULT_TOOL_TIMEOUT})")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")

    stdio_group = parser.add_argument_group("stdio options")
    stdio_group.add_argument("-c", "--command", help="Command to run MCP server (stdio only)")
    stdio_group.add_argument("-a", "--args", nargs="+", help="Arguments for the command (stdio only)")
    stdio_group.add_argument("-e", "--env", nargs="+", help="Environment variables in KEY=VALUE format (stdio only)")

    remote_group = parser.add_argument_group("sse/http options")
    remote_group.add_argument("-u", "--url", help="MCP server URL (sse/http only)")
    remote_group.add_argument("-H", "--header", nargs="+", dest="headers", help="HTTP headers in 'Key: Value' format (sse/http only)")

    parser.add_argument("-o", "--output", type=Path, help="Output file for evaluation report (default: stdout)")

    args = parser.parse_args()

    # Configure logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if not args.eval_file.exists():
        logger.error(f"Evaluation file not found: {args.eval_file}")
        sys.exit(1)

    headers = parse_headers(args.headers)
    env_vars = parse_env_vars(args.env)

    try:
        connection = create_connection(
            transport=args.transport,
            command=args.command,
            args=args.args,
            env=env_vars,
            url=args.url,
            headers=headers,
        )
    except ValueError as e:
        logger.error(f"Connection error: {e}")
        sys.exit(1)

    logger.info(f"Connecting to MCP server via {args.transport}...")

    async with connection:
        logger.info("Connected successfully")
        report = await run_evaluation(
            args.eval_file,
            connection,
            args.model,
            output_path=args.output,
            tool_timeout=args.timeout,
        )

        if args.output:
            args.output.write_text(report)
            logger.info(f"Report saved to {args.output}")
        else:
            print("\n" + report)


if __name__ == "__main__":
    asyncio.run(main())
