import argparse
import logging
from pathlib import Path

import uvicorn

from faithlab.api import create_app
from faithlab.config import load_config
from faithlab.pipeline import STAGES, Lazy, run


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="faithlab")
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("--config", type=Path, required=True)
    run_p.add_argument("--stages", default=",".join(STAGES))
    run_p.add_argument("--force", action="store_true")
    run_p.add_argument("--push", default=None)
    serve_p = sub.add_parser("serve")
    serve_p.add_argument("--config", type=Path, required=True)
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "run":
        stages = args.stages.split(",")
        unknown = [s for s in stages if s not in STAGES]
        if unknown:
            parser.error(f"unknown stages {unknown}; choose from {STAGES}")
        run(cfg, stages, args.force, args.push)
    else:
        uvicorn.run(create_app(cfg, Lazy(cfg)), host=args.host, port=args.port)
