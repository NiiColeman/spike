import argparse
import asyncio
import json
from pathlib import Path

import torch
from aiohttp import web

from .api import application
from .checkpoint import prepare
from .service import Service
from .sparse import calibrate


async def local_chat(service, args):
    messages = [{"role": "user", "content": args.prompt}]
    async with service.running(inline=True):
        if args.compare:
            if not args.user.strip():
                raise ValueError("--compare requires --user")
            pair = await service.compare(messages, args.user, args.max_tokens)
            print("A:", pair["a"], "\nB:", pair["b"])
            vote = input("Choose a or b (Enter to skip): ")
            if vote.strip():
                service.router.feedback(pair["comparison_id"], args.user, vote.strip().lower())
        else:
            run = service.generate(messages, args.user, args.max_tokens, args.model)
            async for text, _ in run.pieces():
                print(text, end="", flush=True)
            print()


def main():
    parser = argparse.ArgumentParser(description="Serve or run a local text-model expert pool")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--checkpoint", type=Path, help="Run a single local text checkpoint on CPU")
    parser.add_argument("--backend", choices=["auto", "native", "transformers"], default="auto",
                        help="Decoder backend for --checkpoint (default: auto)")
    parser.add_argument("--db", default="preferences.sqlite")
    parser.add_argument("--sparse-decode", action="store_true", help="Enable profiled approximate FFNs for --checkpoint")
    modes = parser.add_subparsers(dest="command", required=True)
    pack = modes.add_parser("prepare", help="Create a pre-fused local checkpoint directory")
    pack.add_argument("output", type=Path)
    pack.add_argument("--dtype", choices=["float32", "float16", "bfloat16"])
    pack.add_argument("--calibration", type=Path, help="Local JSONL arrays of calibration token IDs")
    pack.add_argument("--hot-fraction", type=float, default=0.25)
    pack.add_argument("--cold-fraction", type=float, default=0.125)
    pack.add_argument("--predictor-features", type=int, default=32)
    serve = modes.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    chat = modes.add_parser("chat")
    chat.add_argument("prompt")
    chat.add_argument("--model", default="auto")
    chat.add_argument("--user", default="")
    chat.add_argument("--max-tokens", type=int, default=128)
    chat.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        if not args.checkpoint or args.sparse_decode or args.backend == "transformers":
            parser.error("prepare expects --checkpoint; use --calibration to prepare a sparse profile")
        source_path = args.checkpoint.expanduser()
        profiles = None
        if args.calibration:
            profiles = calibrate(source_path, args.calibration, args.hot_fraction,
                                 args.cold_fraction, args.predictor_features)
        prepare(source_path, args.output, profiles, getattr(torch, args.dtype) if args.dtype else None)
        return
    if args.config:
        if args.sparse_decode or args.backend != "auto":
            parser.error("Set backend and sparse_decode per expert when using --config")
        config = json.loads(args.config.read_text())
        for spec in config["models"]:
            spec["path"] = args.config.resolve().parent / Path(spec["path"]).expanduser()
    else:
        config = {"models": [{"id": "general", "path": args.checkpoint.expanduser(),
                              "devices": ["cpu"], "specialties": {"general": 1.0},
                              "backend": args.backend, "sparse_decode": args.sparse_decode}]}
    service = Service(config, args.db)
    if args.command == "serve":
        web.run_app(application(service), host=args.host, port=args.port, handler_cancellation=True)
    else:
        asyncio.run(local_chat(service, args))


if __name__ == "__main__":
    main()
