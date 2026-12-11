"""Add the bridge export worker to a dedicated FastFlowLM v1.0.15 checkout."""
import argparse
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    checkout = parser.parse_args().checkout.resolve()
    rev = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    if rev != "c8106a253a557c6641b4de792a3281d91637efa5":
        raise SystemExit("Use a dedicated FastFlowLM v1.0.15 checkout at c8106a253.")
    root = Path(__file__).resolve().parents[1]
    source = checkout / "src/common/AutoModel/modeling_qwen3_5vl.cpp"
    include = source.with_name("ryzen_bridge_worker.inc")
    text = source.read_text(encoding="utf-8")
    original_include = '#include "oga/oga_vision.hpp"'
    original_call = "    this->_prefix_attach(this->lm_engine, api, kImageSoftTokenId);"
    if include.exists() or text.count(original_include) != 1 or text.count(original_call) != 1:
        raise SystemExit("The FastFlowLM entry point has unexpected changes or is already patched.")
    portable = (root / "src/flm_worker.cpp").read_text(encoding="utf-8")
    include.write_text("#define RYZEN_BRIDGE_EMBEDDED\n" + portable + "\n#undef RYZEN_BRIDGE_EMBEDDED\n",
                       encoding="utf-8", newline="\n")
    text = text.replace(original_include, original_include + '\n#include "ryzen_bridge_worker.inc"')
    source.write_text(text.replace(original_call, original_call + "\n    ryzen_bridge::attach(this->lm_engine, api);"),
                      encoding="utf-8", newline="\n")
    print(source)


if __name__ == "__main__":
    main()
