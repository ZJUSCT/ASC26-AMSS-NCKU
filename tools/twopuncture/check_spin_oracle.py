"""Reject a saved full default solution if its physical spin input is changed."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

oracle, run = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
original = (run/'TwoPunctureinput.par').read_text()
changed, count = re.subn(r'(ABE::S_plusz\s*=\s*)[^\n]+', r'\g<1>0.19509112426035504', original)
assert count == 1 and changed != original
with tempfile.TemporaryDirectory(prefix='tp_spin_negative_') as folder:
    case = Path(folder)/'wrong_spin.par'
    case.write_text(changed)
    process = subprocess.run([str(oracle), str(case), str(run/'Ansorg.psid')],
        capture_output=True, text=True, timeout=60, env=dict(os.environ, OMP_NUM_THREADS='1'))
    result = json.loads(process.stdout)
    assert process.returncode == 1 and not result['passed']
    assert not result['residual_passed'] and result['max_abs_scaled_residual'] > result['newton_tolerance']
    print(json.dumps(dict(test='wrong_nonzero_spin_rejected', passed=True, oracle=result)))
