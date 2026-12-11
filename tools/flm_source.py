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
    """Hold `checkout` to the FastFlowLM revision the bridge is built for.

    This is not version-skew hygiene. src/flm_worker.cpp reinterprets the
    engine's live snapshot through hybrid_engine_state, tools/embed_flm.py
    rewrites FastFlowLM's source by exact string match, and the Q4NX converter
    reaches into private dev-kit internals. A different revision does not
    announce itself; it produces a build that runs and a state that is wrong.

    The wrong revision is therefore fatal, but an unknown one is not: an
    unpacked release archive has no .git, and that is how FastFlowLM usually
    arrives on a test machine. Those builds warn and proceed.
    """
    found = revision(Path(checkout))
    if found == REVISION:
        return
    pin = (f"the bridge is pinned to FastFlowLM {RELEASE} at {REVISION[:12]}. "
           f"The snapshot layout, the source patch and the Q4NX converter are "
           f"all tied to that revision.")
    if found is None:
        # Unpacking the release archive is the normal way to get FastFlowLM onto
        # a test machine, and it leaves no .git to read. There is no revision to
        # disagree with, so refusing here would block the documented build for
        # everyone who did not clone. Say what went unchecked and continue.
        print(f"WARNING: {checkout} is not a readable git checkout -- no .git, or "
              f"git is unavailable -- so its revision cannot be verified, and "
              f"{pin} Confirm it is the {RELEASE} source before trusting a run.",
              file=sys.stderr, flush=True)
        return
    # A checkout that does have a revision, and it is the wrong one, is a
    # mistake we can name precisely. That one still stops the build.
    message = f"{checkout} is at {found[:12]}, but {pin}"
    if not allow_mismatch:
        raise SystemExit(f"{message} Pass {FLAG} to proceed anyway." if overridable else message)
    print(f"WARNING: {message}", file=sys.stderr, flush=True)


def add_argument(parser):
    """Offer the override on a tool that can reasonably continue without the pin."""
    parser.add_argument(FLAG, action="store_true",
                        help="Proceed against a FastFlowLM checkout that is not the pinned revision.")
