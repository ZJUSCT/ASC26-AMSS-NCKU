"""Raise baseline output precision without touching solver arithmetic."""
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
old = '  outfile.open(fname, ios::trunc);'
assert source.count(old) == 1
source = source.replace(old, old + '\n  outfile.precision(17); // Validation metadata only.')
path.write_text(source)
