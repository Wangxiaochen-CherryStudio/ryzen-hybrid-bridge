"""Build the Linux bridge and, if needed, the pinned QVAC llama library."""
import argparse
import os
from pathlib import Path
import subprocess

import flm_source


def build_llama(qvac, fabric, libcxx, output):
    imported = output / "ggml-import"
    imported.mkdir(exist_ok=True)
    (imported / "ggml-config.cmake").write_text(
        f"""add_library(ggml::base SHARED IMPORTED GLOBAL)
set_target_properties(ggml::base PROPERTIES
    IMPORTED_LOCATION "{fabric}/libqvac-ggml-base-1.so")
add_library(ggml::ggml SHARED IMPORTED GLOBAL)
set_target_properties(ggml::ggml PROPERTIES
    IMPORTED_LOCATION "{fabric}/libqvac-ggml-1.so"
    INTERFACE_LINK_LIBRARIES ggml::base
    INTERFACE_INCLUDE_DIRECTORIES "{qvac}/ggml/include"
    INTERFACE_COMPILE_DEFINITIONS "GGML_BACKEND_DL;GGML_SHARED")
""", encoding="utf-8", newline="\n"
    )
    build = output / "qvac"
    libcxx_flags = f'-stdlib=libc++ -isystem "{libcxx}/include/c++/v1"'
    linker_flags = f'-L"{libcxx}/lib" -Wl,-rpath,"{libcxx}/lib"'
    subprocess.run([
        "cmake", "-S", str(qvac), "-B", str(build), "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++",
        "-DCMAKE_CXX_FLAGS=" + libcxx_flags, "-DCMAKE_SHARED_LINKER_FLAGS=" + linker_flags,
        "-DCMAKE_EXE_LINKER_FLAGS=" + linker_flags, "-DLLAMA_USE_SYSTEM_GGML=ON",
        "-Dggml_DIR=" + str(imported), "-DBUILD_SHARED_LIBS=ON", "-DBUILD_LLAMA=ON",
        "-DLLAMA_BUILD_COMMON=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF",
        "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_TOOLS=OFF", "-DLLAMA_BUILD_UI=OFF",
        "-DLLAMA_BUILD_MTMD=OFF", "-DLLAMA_CURL=OFF",
    ], check=True)
    subprocess.run(["cmake", "--build", str(build), "--target", "llama",
                    "--parallel", str(os.cpu_count() or 1)], check=True)
    return build / "bin"


def existing(value):
    """Resolve a path that has to be there, and say which one is not."""
    try:
        return Path(value).resolve(strict=True)
    except OSError as error:
        raise argparse.ArgumentTypeError(f"{value} does not exist") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("flm-source", "qvac-source", "fabric-lib", "libcxx-root"):
        parser.add_argument("--" + name, type=existing, required=True)
    parser.add_argument("--llama-lib", type=existing, help="Reuse a matching libllama directory.")
    parser.add_argument("--xrt-include", type=existing, default="/usr/include/xrt")
    parser.add_argument("--output", type=Path, default=Path("build"))
    parser.add_argument("--march", default="",
                        help="Target ISA for the FastFlowLM worker, e.g. znver4. "
                             "Off by default: the worker only moves bytes, and a "
                             "baseline build runs on every host.")
    flm_source.add_argument(parser)
    args = parser.parse_args()
    flm_source.check(args.flm_source, args.allow_flm_revision_mismatch)

    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    flm, qvac = args.flm_source, args.qvac_source
    fabric, libcxx = args.fabric_lib, args.libcxx_root
    llama = args.llama_lib if args.llama_lib else build_llama(qvac, fabric, libcxx, output)
    rpath = ":".join(map(str, (fabric, llama, libcxx / "lib")))
    # The FastFlowLM, QVAC and XRT headers go in with -isystem rather than -I.
    # They are not ours to fix, and under -Wall -Wextra they bury our own
    # warnings: on a baseline (non-AVX512) build of flm_worker.cpp, typedef.hpp
    # and causal_lm.hpp alone emit a wall of -Wunused-parameter.
    #
    # -Wno-psabi covers the rest of that wall. The dev kit returns __m256/__m512
    # by value from inline functions, and -Wpsabi fires at code generation
    # rather than at the header, so -isystem is not guaranteed to reach it. It
    # is passed unconditionally: a target that has the ISA has nothing to
    # report, so it costs those builds nothing, and conditioning it would mean
    # hand-keeping a list of which -march values imply AVX512.
    subprocess.run([
        "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Wno-psabi",
        "-shared", "-fPIC", "-pthread",
        *(["-march=" + args.march] if args.march else []),
        "-isystem", str(flm / "flm-dev-kit/FLM_DLL/include"),
        "-isystem", str(flm / "src/include"), "-isystem", str(args.xrt_include),
        str(root / "src/flm_worker.cpp"), "-o", str(output / "flm-worker.so"),
    ], check=True)
    subprocess.run([
        "clang++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-stdlib=libc++",
        "-isystem", str(libcxx / "include/c++/v1"),
        "-isystem", str(qvac / "include"), "-isystem", str(qvac / "ggml/include"),
        str(root / "src/vulkan_worker.cpp"),
        "-L", str(llama), "-L", str(fabric), "-L", str(libcxx / "lib"),
        "-Wl,-rpath," + rpath, "-lllama", "-lqvac-ggml-1", "-lqvac-ggml-base-1",
        "-lc++abi", "-o", str(output / "vulkan-worker"),
    ], check=True)


if __name__ == "__main__":
    main()
