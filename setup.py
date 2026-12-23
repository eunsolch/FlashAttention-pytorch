"""Optional C++ extension. All project metadata lives in pyproject.toml.

The default install is pure Python. To build the extension against the PyTorch that is
already installed:

    FLASHATTENTION_BUILD_EXT=1 pip install --no-build-isolation -e .
"""
import os

from setuptools import setup

options = {}
if os.environ.get("FLASHATTENTION_BUILD_EXT") == "1":
    try:
        from torch.utils.cpp_extension import BuildExtension, CppExtension
    except ImportError as exc:
        raise SystemExit(
            "FLASHATTENTION_BUILD_EXT=1 needs an installed PyTorch and --no-build-isolation, "
            "so that the extension matches the PyTorch it will be loaded into."
        ) from exc
    options = dict(
        ext_modules=[
            CppExtension(
                name="flashattention_lab._aten",
                # Paths must be relative: setuptools rejects absolute ones.
                sources=["csrc/bindings.cpp", "csrc/blockwise.cpp"],
                depends=["csrc/blockwise.h"],
                extra_compile_args=["-O3"],
            )
        ],
        cmdclass={"build_ext": BuildExtension},
    )

setup(**options)
