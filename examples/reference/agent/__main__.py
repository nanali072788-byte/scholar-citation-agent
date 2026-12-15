from . import analyze
from ..cli import run_stage

if __name__ == "__main__":
    run_stage(analyze, "examples/input.json", "runs/agent/result.json")
