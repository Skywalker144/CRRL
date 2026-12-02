"""Build the standalone C++17 extension for the invoking Python interpreter."""

from importlib.util import find_spec
import os
from pathlib import Path
import shlex
import subprocess
import sysconfig
import tempfile


def main():
    source = Path(__file__).resolve().parent
    package = source.parents[1] / "python/splab/games/lol_toplane"
    target = package / ("_toplane" + sysconfig.get_config_var("EXT_SUFFIX"))
    headers = find_spec("pybind11") or find_spec("torch")
    if not headers:
        raise SystemExit("Install pybind11 or PyTorch in the build interpreter.")
    include = Path(headers.origin).parent / "include"
    with tempfile.TemporaryDirectory(dir=package, prefix=".build-") as staging:
        output = Path(staging) / target.name
        subprocess.run([
            *shlex.split(os.environ.get("CXX", "c++")), "-std=c++17", "-O3", "-DNDEBUG",
            "-Wall", "-Wextra", "-fPIC", "-fvisibility=hidden", "-shared", "-fopenmp",
            "-I" + sysconfig.get_path("include"), "-I" + str(include),
            *(str(source / name) for name in ("world.cpp", "combat.cpp", "observation.cpp", "bindings.cpp")),
            "-o", str(output),
        ], check=True)
        output.replace(target)
    print(target)


if __name__ == "__main__":
    main()
