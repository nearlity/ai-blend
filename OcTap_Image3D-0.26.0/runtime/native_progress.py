"""Observed native phase boundaries; no simulated percentage during operators."""
import json
import os
from pathlib import Path
import uuid


def report(detail):
    path = os.environ.get('ISB_STAGE_PROGRESS')
    if not path:
        return
    target = Path(path)
    temporary = target.with_name('progress.'+uuid.uuid4().hex+'.part')
    temporary.write_text(json.dumps(dict(detail=str(detail)[:160]),ensure_ascii=False),encoding='utf-8')
    temporary.replace(target)
