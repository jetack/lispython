import ast
import os
import pathlib
import sys
import sysconfig

from lispy.core.macro import compile_unit
from lispy.tools import parse


def stmt_to_dump(src):
    return ast.dump(ast.Module(compile_unit(parse(src), {}), type_ignores=[]))


def venv_layout(env):
    """(interpreter, site-packages) of a virtualenv at env made by this
    Python, from the platform's venv scheme."""
    paths = sysconfig.get_paths(scheme="venv", vars={"base": env, "platbase": env})
    name = "python.exe" if os.name == "nt" else "python"
    return pathlib.Path(paths["scripts"]) / name, pathlib.Path(paths["purelib"])


def venv_version():
    """The pyvenv.cfg version_info line of a virtualenv made by this Python."""
    return "version_info = {}.{}.{}\n".format(*sys.version_info[:3])
