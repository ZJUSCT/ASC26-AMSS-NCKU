"""Generate only TwoPuncture input from an explicit user configuration module."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from initial_data_check import SOLVER_SETTINGS, parse_case

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--input-module', type=Path, required=True)
p.add_argument('--repository', type=Path, required=True)
p.add_argument('--golden', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
out = a.output.resolve()
out.mkdir(parents=True, exist_ok=False)
source = a.input_module.resolve(strict=True)
shutil.copyfile(source, out/'AMSS_NCKU_Input.py')
spec = importlib.util.spec_from_file_location('AMSS_NCKU_Input', out/'AMSS_NCKU_Input.py')
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
os.environ['AMSS_FILE_DIRECTORY'] = str(out/'generated')
sys.path.insert(0, str(a.repository.resolve(strict=True)))
import generate_TwoPuncture_input
generate_TwoPuncture_input.generate_AMSSNCKU_TwoPuncture_input()
golden = a.golden.resolve(strict=True)
reference = out/'golden_initial'
reference.mkdir()
names = ('Ansorg.psid', 'puncture_parameters_new.txt', 'TwoPunctureinput.par', 'TwoPunctureABE_out.log')
for name in names:
    shutil.copyfile(golden/'AMSS_NCKU_output'/name, reference/name)
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
generated = out/'generated/AMSS-NCKU-TwoPuncture.input'
result = dict(input_module=str(source), input_module_sha256=digest(source),
    generated_sha256=digest(generated), golden_input_sha256=digest(reference/'TwoPunctureinput.par'),
    golden_source=str(golden), golden_hashes={name: digest(reference/name) for name in names})
result['input_matches_golden'] = result['generated_sha256'] == result['golden_input_sha256']
result['byte_input_matches_golden'] = result['input_matches_golden']
result['physical_input_matches_golden'] = False
result['physical_comparison'] = 'exact_parsed_non_solver_parameters'
try:
    generated_parameters = parse_case(generated)
    golden_parameters = parse_case(reference/'TwoPunctureinput.par')
    generated_physics = {key: value for key, value in generated_parameters.items() if key not in SOLVER_SETTINGS}
    golden_physics = {key: value for key, value in golden_parameters.items() if key not in SOLVER_SETTINGS}
    generated_metadata = {key: value for key, value in generated_parameters.items() if key in SOLVER_SETTINGS}
    golden_metadata = {key: value for key, value in golden_parameters.items() if key in SOLVER_SETTINGS}
    def differences(first, second):
        return {key: {'generated': first.get(key), 'golden': second.get(key)}
                for key in sorted(first.keys() | second.keys())
                if first.get(key) != second.get(key)}
    result['physical_input_matches_golden'] = generated_physics == golden_physics
    result['physical_parameter_differences'] = differences(generated_physics, golden_physics)
    result['solver_metadata'] = dict(generated=generated_metadata, golden=golden_metadata,
                                    differences=differences(generated_metadata, golden_metadata))
except ValueError as error:
    result['error'] = str(error)
(out/'provenance.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
if not result['physical_input_matches_golden']:
    raise SystemExit('Generated physical/numerical parameters differ from golden or are invalid; see provenance.json')
