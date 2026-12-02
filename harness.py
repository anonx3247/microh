import argparse
import asyncio
import functools
import inspect
import os
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel
from pydantic_ai import (
    Agent,
    ModelRetry,
    RunContext,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolOutput,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.messages import ModelMessage, ModelRequest
from pydantic_ai.models import Model
from pydantic_ai.run import AgentRunResult
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import UsageLimits

DEFAULT_MODEL = "anthropic:claude-sonnet-5-5"
MAX_OUTPUT_CHARS = 20_000
SYSTEM_PROMPT = (
    "You are a concise coding agent. Use the tools to complete the task, "
    "then call final_answer with the result. Background command results "
    "arrive later as user messages."
)


class FinalAnswer(BaseModel):
    answer: str


@dataclass
class Deps:
    finished: asyncio.Queue[str] = field(default_factory=asyncio.Queue)
    background: set[asyncio.Task[None]] = field(default_factory=set)


def clip(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return (
        text[:MAX_OUTPUT_CHARS]
        + f"\n... [{len(text) - MAX_OUTPUT_CHARS} chars truncated]"
    )


async def WebSearch(query: str) -> str:
    """Search the web with Brave and return titles, urls and snippets.

    Args:
        query: The search query.
    """
    key = os.environ.get("BRAVE_API_KEY")
    if not key:
        raise ModelRetry("BRAVE_API_KEY is not set")
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(
            "https://api.search.brave.com/res/v1/web/search",
            params={"q": query},
            headers={"X-Subscription-Token": key, "Accept": "application/json"},
        )
    response.raise_for_status()
    results = response.json().get("web", {}).get("results", [])
    return (
        "\n\n".join(
            f"{r['title']}\n{r['url']}\n{r.get('description', '')}" for r in results
        )
        or "No results"
    )


async def run_shell(
    cmd: str, env: dict[str, str]
) -> tuple[asyncio.subprocess.Process, asyncio.Task[str]]:
    process = await asyncio.create_subprocess_shell(
        cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env={**os.environ, **env},
    )

    async def collect() -> str:
        stdout, _ = await process.communicate()
        return clip(
            f"exit code {process.returncode}\n{stdout.decode(errors='replace')}"
        )

    return process, asyncio.ensure_future(collect())


async def Bash(
    ctx: RunContext[Deps],
    cmd: str,
    env: dict[str, str] | None = None,
    timeout: timedelta = timedelta(seconds=120),
    bkg_on_timeout: bool = False,
) -> str:
    """Run a shell command and return its exit code and combined output.

    Args:
        cmd: The shell command to run.
        env: Extra environment variables for the command.
        timeout: How long to wait for the command to finish.
        bkg_on_timeout: If true, a command exceeding the timeout keeps running in the
            background and its result is sent later as a user message. If false it is killed.
    """
    process, collector = await run_shell(cmd, env or {})
    done, _ = await asyncio.wait({collector}, timeout=timeout.total_seconds())
    if done:
        return collector.result()

    if not bkg_on_timeout:
        process.kill()
        await collector
        return f"Command killed after exceeding timeout of {timeout}"

    async def report() -> None:
        result = await collector
        await ctx.deps.finished.put(f"Background command `{cmd}` finished.\n{result}")

    task = asyncio.create_task(report())
    ctx.deps.background.add(task)
    task.add_done_callback(ctx.deps.background.discard)
    return f"Command exceeded {timeout} and was moved to the background. Its result will arrive as a user message."


async def Read(path: str) -> str:
    """Read a text file.

    Args:
        path: Path of the file to read.
    """
    try:
        return clip(Path(path).read_text())
    except OSError as error:
        raise ModelRetry(str(error)) from error


async def Edit(path: str, content: str, replacement: str) -> str:
    """Replace `content` with `replacement` in a file.

    `content` must match exactly one place in the file, so include enough surrounding
    text to make it unique. Otherwise an error is returned.

    Args:
        path: Path of the file to edit.
        content: Existing text to find.
        replacement: Text to put in its place.
    """
    file = Path(path)
    try:
        text = file.read_text()
    except OSError as error:
        raise ModelRetry(str(error)) from error
    matches = text.count(content)
    if matches == 0:
        raise ModelRetry("content not found in file")
    if matches > 1:
        raise ModelRetry(
            f"content matches {matches} places, include more surrounding text"
        )
    file.write_text(text.replace(content, replacement, 1))
    return f"Edited {path}"


Tool = Callable[..., Any]
TOOLS: dict[str, Tool] = {
    "WebSearch": WebSearch,
    "Bash": Bash,
    "Read": Read,
    "Edit": Edit,
}
TOOL_RETRIES = 10


def report_errors(tool: Tool) -> Tool:
    @functools.wraps(tool)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            result = tool(*args, **kwargs)
            return await result if inspect.isawaitable(result) else result
        except Exception as error:  # noqa: BLE001
            return f"Error: {error}" if str(error) else f"Error: {type(error).__name__}"

    return wrapper


def build_agent(
    model: str | Model,
    tools: Sequence[Tool] = tuple(TOOLS.values()),
    max_tokens: int = 4096,
) -> Agent[Deps, FinalAnswer]:
    return Agent(
        model,
        model_settings=ModelSettings(max_tokens=max_tokens),
        deps_type=Deps,
        instructions=SYSTEM_PROMPT,
        tools=[report_errors(tool) for tool in tools],
        output_type=ToolOutput(FinalAnswer, name="final_answer"),
        retries=TOOL_RETRIES,
    )


GRAY = "\033[90m"
RESET = "\033[0m"
TOOL_COLORS = {
    "Read": "\033[34m",
    "Edit": "\033[33m",
    "Bash": "\033[32m",
    "WebSearch": "\033[35m",
}
SUMMARY_LABELS = {
    "Read": "Read {n} file{s}",
    "Edit": "Edited {n} file{s}",
    "Bash": "Ran {n} command{s}",
    "WebSearch": "Searched web {n} time{s}",
}
TRUNCATED_RESULT_CHARS = 200


def paint(color: str, text: str) -> str:
    return f"{color}{text}{RESET}" if sys.stdout.isatty() else text


def gray(text: str) -> str:
    return paint(GRAY, text)


def tool(name: str, text: str | None = None) -> str:
    return paint(TOOL_COLORS.get(name, GRAY), text or name)


def tail(path: str) -> str:
    return Path(path).name


def describe(call: ToolCallPart, verbosity: int) -> str:
    args = call.args_as_dict()
    if verbosity >= 3:
        return tool(call.tool_name) + gray(f"({args})")
    match call.tool_name:
        case "Read" | "Edit":
            return tool(call.tool_name) + gray(f"({tail(str(args.get('path', '')))})")
        case "Bash":
            parts = str(args.get("cmd", "")).split()
            return tool("Bash") + gray(f"({parts[0] if parts else ''})")
        case "WebSearch":
            return tool("WebSearch", "Searched Web") + gray(
                f" for {args.get('query', '')!r}..."
            )
        case _:
            return tool(call.tool_name)


def summarize(calls: list[ToolCallPart]) -> str:
    counts = Counter(call.tool_name for call in calls)
    return gray(", ").join(
        tool(name, SUMMARY_LABELS[name].format(n=n, s="" if n == 1 else "s"))
        for name, n in counts.items()
        if name in SUMMARY_LABELS
    )


def show_response(parts: list[object], verbosity: int) -> None:
    calls = [
        part
        for part in parts
        if isinstance(part, ToolCallPart) and part.tool_name != "final_answer"
    ]
    for part in parts:
        if isinstance(part, ThinkingPart) and verbosity >= 3:
            print(gray(f"[thought] {part.content}"))
        elif isinstance(part, TextPart) and part.content.strip():
            print(gray(part.content))
    if not calls:
        return
    if verbosity == 1:
        print(gray("· ") + summarize(calls))
    else:
        for call in calls:
            print(gray("· ") + describe(call, verbosity))


def show_result(content: object, verbosity: int) -> str:
    text = str(content)
    if verbosity >= 4 or len(text) <= TRUNCATED_RESULT_CHARS:
        return text
    return text[:TRUNCATED_RESULT_CHARS].replace("\n", " ") + "…"


def show_request(request: ModelRequest, verbosity: int) -> None:
    if verbosity < 3:
        return
    returns = [part for part in request.parts if isinstance(part, ToolReturnPart)]
    for part in returns:
        result = gray(show_result(part.content, verbosity))
        if len(returns) > 1:
            print(gray("  ↳ ") + tool(part.tool_name) + gray(": ") + result)
        else:
            print(gray("  → ") + result)


async def run_once(
    agent: Agent[Deps, FinalAnswer],
    prompt: str,
    history: list[ModelMessage],
    deps: Deps,
    live: bool,
    verbosity: int,
) -> AgentRunResult[FinalAnswer]:
    async with agent.iter(
        prompt,
        deps=deps,
        message_history=history,
        usage_limits=UsageLimits(request_limit=None),
    ) as run:
        async for node in run:
            if Agent.is_model_request_node(node):
                while not deps.finished.empty():
                    node.request.parts = [
                        *node.request.parts,
                        UserPromptPart(deps.finished.get_nowait()),
                    ]
                if live:
                    show_request(node.request, verbosity)
            elif Agent.is_call_tools_node(node) and live:
                show_response(list(node.model_response.parts), verbosity)
    assert run.result is not None
    return run.result


async def run_harness(
    prompt: str,
    model: str,
    live: bool = False,
    verbosity: int = 1,
    max_tokens: int = 4096,
    tools: Sequence[Tool] = tuple(TOOLS.values()),
) -> str:
    agent = build_agent(model, tools, max_tokens)
    deps = Deps()
    history: list[ModelMessage] = []
    result = await run_once(agent, prompt, history, deps, live, verbosity)
    while deps.background or not deps.finished.empty():
        message = await deps.finished.get()
        result = await run_once(
            agent, message, result.all_messages(), deps, live, verbosity
        )
    return result.output.answer


def main() -> None:
    parser = argparse.ArgumentParser(prog="harness")
    parser.add_argument(
        "-p", "--prompt", help="task prompt (read from stdin if omitted)"
    )
    parser.add_argument(
        "--live", action="store_true", help="stream text, thoughts and tool use"
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="-v summary, -vv per-tool, -vvv full details with short results, -vvvv untruncated",
    )
    parser.add_argument(
        "-m", "--model", default=os.environ.get("HARNESS_MODEL", DEFAULT_MODEL)
    )
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--disable",
        nargs="+",
        default=[],
        choices=list(TOOLS),
        help="tools to turn off",
    )
    args = parser.parse_args()
    prompt: str = args.prompt if args.prompt is not None else sys.stdin.read()
    verbosity = max(1, min(4, args.verbose))
    tools = [tool for name, tool in TOOLS.items() if name not in args.disable]
    answer = asyncio.run(
        run_harness(prompt, args.model, args.live, verbosity, args.max_tokens, tools)
    )
    print(answer)


if __name__ == "__main__":
    main()
