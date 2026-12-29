"""Read the release catalog outside Blender's UI process."""
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from install_plan import scan
    try:
        result = scan(sys.argv[1])
    except (OSError, RuntimeError, ValueError) as exc:
        result = dict(bundles={}, errors=[dict(file=Path(sys.argv[1]).name, reason=str(exc))])
    sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False).encode('utf8'))
