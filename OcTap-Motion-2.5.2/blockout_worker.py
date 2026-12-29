"""Owned worker for cached depth-to-blockout conversion."""
import argparse,json,traceback
from pathlib import Path
from storage import atomic_json, file_hash
from blockout_fit import generate


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
    path=Path(args.job);folder=path.parent;job=json.loads(path.read_text('utf8'))
    def cancel():
        if (folder/'cancel.flag').exists() or (folder/'cancel.request').exists():raise InterruptedError('白模任务已取消')
    try:
        if job.get('previs_sha256') and file_hash(job['previs'])!=job['previs_sha256']:raise ValueError('镜头结果已变更，请重新生成白模')
        atomic_json(folder/'progress.json',dict(progress=.1,message='整理场景块体'))
        result=generate(job['previs'],folder/'blockout.json',job.get('blockout_mode','AUTO'),cancel)
        cancel();atomic_json(folder/'result.json',dict(ok=True,state='complete',message='白模已生成',blockout=str(folder/'blockout.json'),seconds=result['seconds']))
    except Exception as exc:
        atomic_json(folder/'result.json',dict(ok=False,state='cancelled' if isinstance(exc,InterruptedError) else 'failed',message=str(exc)))
        if not isinstance(exc,InterruptedError):traceback.print_exc()
        raise


if __name__=='__main__':main()
