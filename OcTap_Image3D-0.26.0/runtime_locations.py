"""Connect verified local installations to the current Blender session."""
from pathlib import Path
import os
import bpy

from .runtime import runtime_locations as records, install_plan

RESTORING = False


def valid(feature, root):
    from . import ai_jobs
    if feature=='paint':
        from .runtime import paint_runtime
        try:return bool(paint_runtime.verify(root))
        except (OSError,ValueError):return False
    state = ai_jobs._runtime_state(root, install_plan.FEATURES[feature]['backend'], refresh=True)
    return bool(state.get('depth', {}).get('installed'))


def remember(prefs, features):
    if RESTORING:
        return
    roots = {key: bpy.path.abspath(getattr(prefs, install_plan.FEATURES[key]['field'])) for key in features}
    records.remember(roots, valid)


def changed(prefs, feature):
    if RESTORING:
        return
    from . import log
    raw = getattr(prefs, install_plan.FEATURES[feature]['field']).strip()
    if not raw:
        return
    try:
        if valid(feature, bpy.path.abspath(raw)):
            remember(prefs, [feature])
    except (OSError, ValueError, RuntimeError) as exc:
        log.logger().warning('AI installation location was not saved: %s', exc)


def restore(prefs):
    global RESTORING
    if RESTORING:
        return
    RESTORING = True
    try:
        configured = {key: bpy.path.abspath(getattr(prefs, item['field']))
                      for key, item in install_plan.FEATURES.items() if key in records.OWNERS and getattr(prefs, item['field']).strip()}
        parents = {str(Path(root).parent) for root in configured.values()}
        try:
            session = install_plan.load_session()
        except (OSError, ValueError):
            session = {}
        if session.get('status') == 'READY':
            for item in session.get('entries', []):
                if item.get('feature') in records.OWNERS and item.get('status') == 'SUCCEEDED':
                    configured[item['feature']] = item['root']
                    parents.add(str(Path(item['root']).parent))
        roots = records.recover(configured, parents, valid)
        for key, root in roots.items():
            field = install_plan.FEATURES[key]['field']
            raw = getattr(prefs, field).strip()
            if raw and os.path.normcase(os.path.abspath(bpy.path.abspath(raw))) == os.path.normcase(os.path.abspath(root)):
                continue
            setattr(prefs, field, root)
        return roots
    finally:
        RESTORING = False
