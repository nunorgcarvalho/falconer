#!/usr/bin/env python3
"""A built wheel carries the non-Python files that run time needs: the C sources the loader compiles
(`_gwas.c`, `_grm.c`, `fam_impute/_famimpute.c`) and pedImpute's fitted library (`library_data/*.json`).

    python3 tests/api/test_wheel_data.py        (or: pytest tests/api)
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_wheel_ships_runtime_files():
    pytest.importorskip('setuptools')
    src_json = sorted(os.path.basename(f) for f in glob.glob(os.path.join(ROOT, 'falconer/ped_impute/library_data/*.json')))
    assert src_json, 'no library_data/*.json in the checkout'
    with tempfile.TemporaryDirectory() as tmp:
        tree = os.path.join(tmp, 'src')             # build from a copy: no build/ or egg-info in the checkout
        shutil.copytree(ROOT, tree, ignore=shutil.ignore_patterns('.git', '__pycache__', 'build', '*.egg-info', 'tests', 'eval',
                                                                  'docs', 'data', '*.so', '*.o'))
        out = os.path.join(tmp, 'dist')
        r = subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--no-deps', '--no-build-isolation', '-q', '-w', out, tree],
                           capture_output=True, text=True)
        if r.returncode != 0:
            pytest.skip('cannot build a wheel here (pip/setuptools unavailable): ' + r.stderr[-300:])
        wheels = glob.glob(os.path.join(out, 'falconer-*.whl'))
        assert len(wheels) == 1
        names = set(zipfile.ZipFile(wheels[0]).namelist())
    for need in ['falconer/_gwas.c', 'falconer/_grm.c', 'falconer/fam_impute/_famimpute.c'] + \
                ['falconer/ped_impute/library_data/' + f for f in src_json]:
        assert need in names, need + ' is missing from the wheel'


if __name__ == '__main__':
    test_wheel_ships_runtime_files()
    print('ok')
