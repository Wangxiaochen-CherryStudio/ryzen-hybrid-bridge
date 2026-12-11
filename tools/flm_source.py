"""The pinned FastFlowLM checkout, and the one place that says which one."""
from pathlib import Path
import subprocess
import sys

REVISION = "c8106a253a557c6641b4de792a3281d91637efa5"
RELEASE = "v1.0.15"
FLAG = "--allow-flm-revision-mismatch"


def revision(checkout):
    """HEAD of `checkout`, or None when it is not a readable git checkout."""
    try:
        found = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                               capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return found.stdout.strip()


def check(checkout, allow_mismatch=False, overridable=True):
    """Fail unless `checkout` is the FastFlowLM revision the bridge is built for.

    This is not version-skew hygiene. src/flm_worker.cpp reinterprets the
    engine's live snapshot through hybrid_engine_state, tools/embed_flm.py
    rewrites FastFlowLM's source by exact string match, and the Q4NX converter
    reaches into private dev-kit internals. A different revision does not
    announce itself; it produces a build that runs and a state that is wrong.
    """
    found = revision(Path(checkout))
    if found == REVISION:
        return
    seen = f"is at {found[:12]}" if found else "is not a readable git checkout"
    message = (f"{checkout} {seen}, but the bridge is pinned to FastFlowLM "
               f"{RELEASE} at {REVISION[:12]}. The snapshot layout, the source "
               f"patch and the Q4NX converter are all tied to that revision.")
    if not allow_mismatch:
        raise SystemExit(f"{message} Pass {FLAG} to proceed anyway." if overridable else message)
    print(f"WARNING: {message}", file=sys.stderr, flush=True)


def add_argument(parser):
    """Offer the override on a tool that can reasonably continue without the pin."""
    parser.add_argument(FLAG, action="store_true",
                        help="Proceed against a FastFlowLM checkout that is not the pinned revision.")
