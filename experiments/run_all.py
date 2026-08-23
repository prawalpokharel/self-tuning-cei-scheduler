"""Entry point named to match the README (`python experiments/run_all.py ...`).
The implementation lives in Runall.py; this just runs it as __main__ so the
command-line argument (e1|e2|e3|e4|convergence|all) is honored. Run from the
repo root so the relative data/results paths resolve.
"""
import os
import runpy

runpy.run_path(
    os.path.join(os.path.dirname(__file__), "Runall.py"),
    run_name="__main__",
)
