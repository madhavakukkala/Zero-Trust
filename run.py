"""
Single entry point for the Zero-Trust Fraud Detection project.

Usage
-----
    python run.py train      # train + benchmark all models, save artifacts
    python run.py explain     # compute global SHAP feature importance
    python run.py serve       # launch the website + API (http://127.0.0.1:8000)
    python run.py all         # train -> explain -> serve
"""
from __future__ import annotations

import argparse
import sys


def cmd_train():
    from src.train import main
    main()


def cmd_explain():
    from src.explain import build_global_report
    build_global_report()
    print("[explain] global SHAP report written.")


def cmd_serve():
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Zero-Trust Fraud Detection")
    parser.add_argument("command", choices=["train", "explain", "serve", "all"])
    args = parser.parse_args(argv)

    if args.command in ("train", "all"):
        cmd_train()
    if args.command in ("explain", "all"):
        cmd_explain()
    if args.command in ("serve", "all"):
        cmd_serve()


if __name__ == "__main__":
    main(sys.argv[1:])
