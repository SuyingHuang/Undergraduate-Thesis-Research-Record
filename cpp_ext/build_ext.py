"""Build the optional C++17 module with the running interpreter's ABI."""
from argparse import ArgumentParser
from importlib.util import find_spec
from pathlib import Path
import shlex
import subprocess
import sysconfig


SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent
OUTPUT = ROOT / 'results/cpp_accel_prototype/build'


def pybind_include():
    # PyTorch ships a compatible header-only copy even without the PyPI package.
    installed = find_spec('pybind11')
    if installed is not None:
        import pybind11

        return Path(pybind11.get_include())
    torch = find_spec('torch')
    if torch is not None:
        include = Path(torch.origin).parent / 'include'
        if (include / 'pybind11/pybind11.h').is_file():
            return include
    raise RuntimeError('pybind11 headers not found. Install pybind11 for this interpreter.')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--cxx', default='/usr/bin/g++')
    args = parser.parse_args()
    includes = [Path(sysconfig.get_path('include')), pybind_include()]
    if not (includes[0] / 'Python.h').is_file():
        raise RuntimeError(f'Missing Python development headers in {includes[0]}')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / ('_lda_fast_cpp' + sysconfig.get_config_var('EXT_SUFFIX'))
    temporary = target.with_suffix('.tmp')
    command = [args.cxx, '-O3', '-std=c++17', '-fno-fast-math', '-ffp-contract=off',
               '-fPIC', '-fvisibility=hidden', '-shared', '-Wall', '-Wextra',
               *(f'-I{inc}' for inc in includes), str(SOURCE / 'bindings.cpp'),
               '-o', str(temporary), '-ldl']
    print(shlex.join(command), flush=True)
    try:
        subprocess.run(command, check=True)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(target)


if __name__ == '__main__':
    main()
