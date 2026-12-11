"""Build the Linux bridge against existing FastFlowLM and QVAC dependencies."""
import argparse
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("flm-source", "qvac-source", "fabric-lib", "llama-lib", "libcxx-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--xrt-include", type=Path, default=Path("/usr/include/xrt"))
    parser.add_argument("--output", type=Path, default=Path("build"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    flm = args.flm_source.resolve()
    qvac = args.qvac_source.resolve()
    fabric = args.fabric_lib.resolve()
    llama = args.llama_lib.resolve()
    libcxx = args.libcxx_root.resolve()
    rpath = ":".join(map(str, (fabric, llama, libcxx / "lib")))
    subprocess.run([
        "g++", "-std=c++20", "-O2", "-march=znver4", "-shared", "-fPIC", "-pthread",
        "-I", str(flm / "flm-dev-kit/FLM_DLL/include"),
        "-I", str(flm / "src/include"), "-I", str(args.xrt_include.resolve()),
        str(root / "src/flm_worker.cpp"), "-o", str(output / "flm-worker.so"),
    ], check=True)
    subprocess.run([
        "clang++", "-std=c++17", "-O2", "-stdlib=libc++",
        "-isystem", str(libcxx / "include/c++/v1"),
        "-I", str(qvac / "include"), "-I", str(qvac / "ggml/include"),
        str(root / "src/vulkan_worker.cpp"),
        "-L", str(llama), "-L", str(fabric), "-L", str(libcxx / "lib"),
        "-Wl,-rpath," + rpath, "-lllama", "-lqvac-ggml-1", "-lqvac-ggml-base-1",
        "-lc++abi", "-o", str(output / "vulkan-worker"),
    ], check=True)


if __name__ == "__main__":
    main()
