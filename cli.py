"""CLI entry point for AgentFlow."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

from agentflow.schema import WorkflowSchema
from agentflow.executor import FlowExecutor
from agentflow.providers import create_provider, LLMProvider


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentflow",
        description="Multi-agent flow engine",
    )
    sub = parser.add_subparsers(dest="command")

    # run
    run_p = sub.add_parser("run", help="Execute a workflow")
    run_p.add_argument("workflow", help="Path to workflow YAML file")
    run_p.add_argument("--vars", nargs="*", help="Variables as key=value pairs")
    run_p.add_argument("--provider", choices=["openai", "ollama", "openrouter"], default="openai")
    run_p.add_argument("--provider-url", help="Provider base URL (for ollama)")
    run_p.add_argument("--api-key", help="API key for provider")
    run_p.add_argument("--output-dir", default="outputs", help="Output directory")
    run_p.add_argument("--dry-run", action="store_true", help="Parse and validate only")

    # list
    sub.add_parser("list", help="List available workflows")

    return parser


async def cmd_run(args: argparse.Namespace) -> int:
    # Load schema
    try:
        schema = WorkflowSchema.from_file(args.workflow)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    # Dry run
    if args.dry_run:
        print(f"Workflow: {schema.flow.name}")
        print(f"  Agents: {len(schema.agents)}")
        print(f"  Tasks:  {len(schema.tasks)}")
        print(f"  Steps:  {len(schema.flow.steps)}")
        if schema.context_config:
            print(f"  Context: enabled ({len(schema.context_config.sources)} sources)")
        print("Schema is valid.")
        return 0

    # Parse variables
    variables: dict[str, Any] = {}
    if args.vars:
        for pair in args.vars:
            if "=" in pair:
                k, v = pair.split("=", 1)
                variables[k.strip()] = v.strip()

    # Create provider
    provider_kwargs: dict[str, Any] = {}
    if args.provider == "ollama":
        provider_kwargs["base_url"] = args.provider_url or "http://localhost:11434"
    if args.api_key:
        provider_kwargs["api_key"] = args.api_key

    try:
        provider = create_provider(args.provider, **provider_kwargs)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    # Run
    executor = FlowExecutor(schema, provider)
    state = await executor.run(variables=variables)

    # Save outputs
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save final outputs
    output_file = output_dir / f"{schema.flow.name}.json"
    output_data = {
        "workflow": state.workflow_name,
        "tasks": {name: {
            "raw": out.raw,
            "fields": out.fields,
        } for name, out in state.tasks.items()},
        "context": state.context,
        "variables": state.variables,
        "errors": state.errors,
    }
    output_file.write_text(json.dumps(output_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Workflow completed. Output saved to: {output_file}")

    if state.errors:
        print(f"Errors: {len(state.errors)}")
        for err in state.errors:
            print(f"  - {err}")
        return 1

    return 0


def cmd_list(args: argparse.Namespace) -> int:
    workflows_dir = Path("workflows")
    if not workflows_dir.exists():
        print(f"No workflows directory found at: {workflows_dir}")
        return 0

    yamls = sorted(workflows_dir.glob("*.yaml")) + sorted(workflows_dir.glob("*.yml"))
    if not yamls:
        print("No workflow files found.")
        return 0

    print(f"Found {len(yamls)} workflow(s):\n")
    for y in yamls:
        try:
            schema = WorkflowSchema.from_file(y)
            print(f"  {y.name}")
            print(f"    Name:   {schema.flow.name}")
            print(f"    Agents: {len(schema.agents)}")
            print(f"    Tasks:  {len(schema.tasks)}")
            print()
        except Exception as e:
            print(f"  {y.name} (error: {e})\n")

    return 0


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    handlers = {
        "run": cmd_run,
        "list": cmd_list,
    }

    handler = handlers.get(args.command)
    if not handler:
        parser.print_help()
        return

    rc = asyncio.run(handler(args))
    sys.exit(rc)


if __name__ == "__main__":
    main()
