"""Run the repository's fixture tests without training or downloading data."""
import os
from pathlib import Path
import sys
import unittest

CODE = Path(__file__).resolve().parent
for location in (CODE / 'src', CODE):
    sys.path.insert(0, str(location))
os.environ['PYTHONPATH'] = os.pathsep.join([str(CODE / 'src'), str(CODE), os.environ.get('PYTHONPATH', '')])

if __name__ == '__main__':
    suite = unittest.defaultTestLoader.discover(str(CODE / 'tests'), pattern='test_*.py')
    if suite.countTestCases() == 0:
        raise SystemExit('No tests discovered')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
