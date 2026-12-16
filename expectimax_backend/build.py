"""Build the native extension in place from the repository root."""

import sys
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension, library_paths


if __name__ == "__main__":
    backend_dir = Path(__file__).parent.relative_to(Path.cwd())
    windows = sys.platform == "win32"
    setup(
        packages=["expectimax_backend"],
        ext_modules=[
            CppExtension(
                name="expectimax_backend._backgammon_search",
                sources=[
                    (backend_dir / f"{stem}.cpp").as_posix()
                    for stem in ("benchmark", "model_search", "position", "evaluator", "search")
                ],
                depends=[path.as_posix() for path in backend_dir.glob("*.hpp")],
                extra_compile_args=["/O2", "/bigobj"] if windows else ["-O2", "-g0", "-ffp-contract=off"],
                extra_link_args=[] if windows else [
                    f"-Wl,-rpath,{path}" for path in library_paths()
                ] + (["-framework", "Accelerate"] if sys.platform == "darwin" else []),
            ),
        ],
        cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
        script_args=["build_ext", "--inplace"],
    )
