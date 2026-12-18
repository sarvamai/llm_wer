"""Cached responses bypass the response model and must preserve false verdicts."""
import ast
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
from verdict import verdict_is_equivalent

@pytest.mark.parametrize('key', ['equivalent', 'equivalence'])
@pytest.mark.parametrize('value', ['false', 'true', 1, [], {'unexpected': True}, None])
def test_cached_non_boolean_verdict_does_not_erase_an_error(value, key):
    # Execute the real consumer without initializing model or spreadsheet clients.
    tree = ast.parse(Path('main.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'process_llm_responses')
    ns = dict(verdict_is_equivalent=verdict_is_equivalent, Dict=Dict, List=List, Tuple=Tuple)
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'main.py', 'exec'), ns)
    segment = ('spoken', 'different')
    records = [{'key': dict(reference=segment[0], prediction=segment[1]), 'response': {key: value}}]
    flags, log = ns['process_llm_responses'](records, {segment: [{'row_idx': 0, 'segment_idx': 0}]})
    assert flags == {}
    assert log[0]['equivalent'] is False
