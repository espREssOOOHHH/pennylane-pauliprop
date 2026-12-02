"""Generate C++ stepwise regression data from the checked-in Julia JSON."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'tests/fixtures/julia/pauliprop_v0.9.2.json'
TARGET = ROOT / 'cpp/tests/generated/julia_propagation.inc'


def term_list(terms):
    return '{' + ', '.join(f'term("{item["word"]}", {item["coeff"]!r})' for item in terms) + '}'


def generate():
    fixture = json.loads(SOURCE.read_text())
    lines = ['// Generated from tests/fixtures/julia/pauliprop_v0.9.2.json.',
             '// Run scripts/generate_julia_fixture.py --check to verify drift.',
             'const std::vector<JuliaCase> julia_cases{']
    for case in fixture['propagation']:
        lines.append('    {')
        lines.append(f'        {case["min_abs_coeff"]!r},')
        lines.append('        {')
        for step in case['steps']:
            mask = '{' + ', '.join('true' if value else 'false' for value in step['kept_mask']) + '}'
            lines.append(f'            {{{step["circuit_gate_index"]}, {term_list(step["merged_terms"])}, {mask}, {term_list(step["terms"])}, {step["expectation_zero"]!r}}},')
        lines.append('        },')
        lines.append('    },')
    lines.append('};')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    content = generate()
    if args.check:
        if not TARGET.exists() or TARGET.read_text() != content:
            raise SystemExit('Julia C++ fixture drift: regenerate scripts/generate_julia_fixture.py')
    else:
        TARGET.write_text(content)
