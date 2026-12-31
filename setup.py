"""Build hook for the optional C++ blackbox decoder.

Package metadata lives in pyproject.toml. This file only declares the
extension module. It is optional: if there is no C++17 compiler the install
carries on and flightdoc uses its pure-Python decoder.

Set FLIGHTDOC_NO_EXT=1 to skip the extension and build a pure-Python
(py3-none-any) wheel; web/build_site.py does this for the Pyodide build.
"""

import os
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildExt(build_ext):
    def build_extensions(self):
        if self.compiler.compiler_type == "msvc":
            args = ["/std:c++17", "/O2", "/EHsc"]
        else:
            args = ["-std=c++17", "-O2", "-fvisibility=hidden"]
        for ext in self.extensions:
            ext.extra_compile_args = args + list(ext.extra_compile_args or [])
        super().build_extensions()


def ext_modules():
    if os.environ.get("FLIGHTDOC_NO_EXT", "") not in ("", "0"):
        return []
    if sys.platform == "emscripten" or sys.implementation.name != "cpython":
        return []
    return [
        Extension(
            "flightdoc.formats._bbcore",
            sources=["native/python/bbcore_module.cpp", "native/src/bbcore.cpp"],
            include_dirs=["native/include"],
            depends=["native/include/bbcore.hpp"],
            language="c++",
            optional=True,
        )
    ]


setup(ext_modules=ext_modules(), cmdclass={"build_ext": BuildExt})
