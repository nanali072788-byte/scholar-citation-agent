from . import render
from ..cli import run_stage

if __name__ == "__main__":
    run_stage(render, "examples/result.json", "runs/report/preview.md")
