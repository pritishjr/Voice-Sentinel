"""Voice Sentinel CLI entrypoint."""

from __future__ import annotations

import argparse
import logging
import sys

import uvicorn

from voice_sentinel.demo.attack_pack import DEMO_CACHE_DIR, ensure_demo_pack_sync
from voice_sentinel.models.engine import FrozenModelEngine
from voice_sentinel.server.app import create_app


def _cmd_prepare_demo() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print("[1/2] Downloading & warming up frozen H100 models...")
    engine = FrozenModelEngine()
    engine.preload()
    print(f"      Loaded on: {engine.device_name}")
    for k, v in engine.model_versions.items():
        print(f"      - {k}: {v}")
    print("[2/2] Generating Demo Attack Pack clips in .demo_cache/...")
    clips = ensure_demo_pack_sync()
    for name, path in clips.items():
        print(f"      - {name}: {path} ({path.stat().st_size / 1024:.1f} KB)")
    print("Demo preparation complete! Run: uv run voice-sentinel demo")


def _cmd_demo(host: str, port: int, preload: bool) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    engine = FrozenModelEngine()
    if preload:
        engine.preload()
    app = create_app(backend=engine, speaker_store_path=DEMO_CACHE_DIR / "speakers.npz")
    print(f"\nVoice Sentinel Live Demo Console running at http://{host}:{port}")
    print("If on a remote server, forward with: ssh -L 8000:localhost:8000 <user>@<server>\n")
    uvicorn.run(app, host=host, port=port, log_level="info")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="voice-sentinel",
        description="Voice Sentinel — Anti-Spoofing Voice Biometric Authenticator Live Demo",
    )
    sub = parser.add_subparsers(dest="command")

    demo_p = sub.add_parser("demo", help="Launch the live FastAPI + WebSocket security console")
    demo_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    demo_p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    demo_p.add_argument(
        "--no-preload",
        action="store_true",
        help="Lazy-load Hugging Face models on first request instead of at startup",
    )

    sub.add_parser("prepare-demo", help="Pre-download frozen models and generate Demo Attack Pack")

    args = parser.parse_args(argv)
    if args.command == "prepare-demo":
        _cmd_prepare_demo()
    elif args.command == "demo":
        _cmd_demo(args.host, args.port, preload=not args.no_preload)
    else:
        parser.print_help()
        sys.exit(0)
