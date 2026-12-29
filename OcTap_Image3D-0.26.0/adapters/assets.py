"""Bounded handling of Windows sync-client sharing locks on owned staging data."""
import logging
import shutil
import time


def _retry_sharing(action):
    delays = (.05, .1, .2, .3, .4)
    for attempt in range(len(delays) + 1):
        try:
            return action()
        except OSError as exc:
            if getattr(exc, "winerror", None) not in (32, 33) or attempt == len(delays):
                raise
            time.sleep(delays[attempt])


def commit_staging(temporary, target, root):
    if temporary.resolve().parent != root or target.resolve().parent != root or temporary.is_symlink():
        raise ValueError("资产暂存目录已离开目标目录")
    _retry_sharing(lambda: temporary.rename(target))


def cleanup_staging(temporary, root, original_error):
    """Never replace a useful commit error with a secondary cleanup error."""
    if temporary.exists() and temporary.resolve().parent == root and not temporary.is_symlink():
        try:
            _retry_sharing(lambda: shutil.rmtree(temporary))
        except OSError as cleanup_error:
            detail = f"暂存资产暂时被占用，保留在 {temporary}：{cleanup_error}"
            if hasattr(original_error, "add_note"):
                original_error.add_note(detail)
            logging.getLogger("image_scene_builder").warning(detail)
