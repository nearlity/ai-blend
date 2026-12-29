"""Optional offline shot observations shared by parsing and the previs worker."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

if __package__:
    from .previs_shot_world import place_observations, link_props
else:
    from previs_shot_world import place_observations, link_props

from contextvars import ContextVar

SCHEMA = 6
HELD_ITEMS = ContextVar('held_items',default=True)


def component_path(root):
    if __package__:
        from .storage import data_root, read_json
    else:
        from storage import data_root, read_json
    configured = (read_json(data_root() / 'runtime-config.json', {}) or {}).get('semantics_root')
    if configured:
        return Path(configured)
    root = Path(root)
    if root.parent.name == 'video' and root.parent.parent.name == 'components':
        return root.parent.parent / 'scene-semantics' / 'qwen2.5-vl-7b'
    return root / 'models' / 'scene-semantics' / 'qwen2.5-vl-7b'


def representative_frames(shot):
    first, end = shot['first'] + 1, shot['end']
    return sorted({first + round((end - first) * t) for t in (.15, .5, .85)})


def comparison_windows(sheet, plan):
    """Use neighboring shots and a previous view of a returning physical set."""
    shots = sheet['shots']
    place_by_shot = {v['shot']: v.get('place') for v in plan.get('views', [])}
    previous = {}
    windows = []
    for i, shot in enumerate(shots):
        place = place_by_shot.get(shot['id'])
        if i >= 2:
            anchor = previous.get(place) if place else None
            indices = [anchor if anchor is not None and anchor < i-1 else i-2, i-1, i]
            windows.append([str(shots[j]['id']) for j in indices])
        if place:
            previous[place] = i
    if len(shots) == 2:
        windows.append([str(s['id']) for s in shots])
    return windows


def attach(source, sheet, plan, cancel, root):
    existing = plan.get('performance_candidates') or {}
    if (existing.get('state') == 'observed' and existing.get('schema') == SCHEMA
            and existing.get('cut_key') == plan.get('cut_key')
            and not (HELD_ITEMS.get() and existing.get('held_items_enabled') is False)):
        return False
    result = shot_observations(source, sheet, cancel, root, plan)
    if result is None:
        return False
    link_props(result.get('shots', []),plan.get('views', []))
    result['place_observations'] = place_observations(result.get('shots', []), plan.get('views', []))
    plan['performance_candidates'] = dict(result, schema=SCHEMA, cut_key=plan['cut_key'])
    return True


def shot_observations(source, sheet, cancel, root, plan):
    """The optional component owns its weights and libraries. The caller owns cancellation."""
    component = component_path(root)
    if not (component / 'model' / 'config.json').is_file():
        return None
    if __package__:
        from . import previs_crowd_evidence
    else:
        import previs_crowd_evidence
    shots = []
    for source_shot in sheet['shots']:
        shot = dict(id=str(source_shot['id']), frames=representative_frames(source_shot))
        # Three stills cannot describe a long take containing a fall, recovery
        # and an exit. Bound the interval between temporal observations.
        first, end = source_shot['first'] + 1, source_shot['end']
        step = max(1, round(2 * sheet['fps']))
        shot['temporal_frames'] = list(range(first, end + 1, step)) + ([end] if (end-first) % step else [])
        measured = previs_crowd_evidence.measure(source, source_shot, sheet['fps'], cancel)
        group = previs_crowd_evidence.spatial_group(measured)
        if group:
            shot['source_group'] = group
        shots.append(shot)
    windows = comparison_windows(sheet, plan)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='octap-shot-evidence-') as temporary:
        directory = Path(temporary)
        request = dict(source=str(Path(source).resolve()), shots=shots, windows=windows,held_items=HELD_ITEMS.get())
        (directory / 'input.json').write_text(json.dumps(request), encoding='utf8')
        command = [sys.executable, '-I', '-B', '-X', 'utf8', str(Path(__file__).with_name('previs_semantics_model.py')),
                   str(component), str(directory)]
        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        cancel()
        try:
            process = subprocess.Popen(command, cwd=str(directory), creationflags=flags)
        except OSError:
            return dict(state='unavailable', reason='component-runtime')
        try:
            while process.poll() is None:
                cancel()
                if time.monotonic() - start > 120 + 90 * len(shots) + 30 * len(windows):
                    return dict(state='unavailable', reason='timeout')
                time.sleep(.15)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
        if process.returncode or not (directory / 'observations.json').is_file():
            return dict(state='unavailable', reason='model-runtime')
        try:
            result = json.loads((directory / 'observations.json').read_text(encoding='utf8'))
        except (OSError, ValueError):
            return dict(state='unavailable', reason='incomplete-output')
        finally:
            try:
                result_timing = json.loads((directory/'diagnostic-stages.json').read_text('utf8'))
            except (OSError, ValueError):
                result_timing = []
    result['held_items_enabled']=HELD_ITEMS.get()
    if result_timing:
        result['diagnostic_stages'] = result_timing
    result['source_sha256'] = sheet.get('source_sha256', '')
    result['elapsed_s'] = round(time.monotonic()-start, 3)
    return result
