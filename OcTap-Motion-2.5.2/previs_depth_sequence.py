"""Join short depth batches using their identical overlapping source exposure."""
import numpy as np


def align(previous, current, previous_index, current_index=0):
    a=np.asarray(previous['depth'][previous_index]);b=np.asarray(current['depth'][current_index])
    valid=np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)
    if valid.sum()<64:
        raise ValueError('相机相邻批次没有足够共同深度观测')
    ratios=a[valid]/b[valid]
    scale=float(np.median(ratios))
    if not .05 < scale < 20:
        raise ValueError('相机相邻批次深度尺度不一致')
    old=previous['extrinsics'][previous_index];new=current['extrinsics'][current_index]
    rotation=old[:3,:3].T@new[:3,:3]
    shift=old[:3,:3].T@(scale*new[:3,3]-old[:3,3])
    result={k:np.array(v,copy=True) for k,v in current.items()}
    result['depth']*=scale
    result['extrinsics'][:,:3,:3]=current['extrinsics'][:,:3,:3]@rotation.T
    result['extrinsics'][:,:3,3]=scale*current['extrinsics'][:,:3,3]-np.einsum('tij,j->ti',result['extrinsics'][:,:3,:3],shift)
    return result, dict(scale=scale,relative_depth_spread=float(np.median(abs(ratios-scale))/scale))


def infer(video, target, model, cancel, count, fps, infer_batch):
    from pathlib import Path
    import tempfile
    step=max(1,round(.75*fps))
    samples=np.unique(np.r_[np.arange(0,count,step),count-1]).astype(int)
    joined=None;reports=[]
    with tempfile.TemporaryDirectory(prefix='depth-sequence-',dir=Path(target).parent) as temp:
        for begin in range(0,len(samples)-1,6):
            indices=samples[begin:begin+8]
            if len(indices)<2:break
            cancel();path=Path(temp)/'batch.npz'
            infer_batch(video,path,model,cancel,indices=indices)
            with np.load(path,allow_pickle=False) as archive:
                batch={k:archive[k] for k in archive.files}
            if joined is None:
                joined=batch;continue
            match=int(np.flatnonzero(joined['indices']==indices[0])[0])
            batch,report=align(joined,batch,match)
            reports.append([int(indices[0]),report['scale'],report['relative_depth_spread']])
            keep=indices>joined['indices'][-1]
            old_count=len(joined['indices'])
            for key,value in batch.items():
                if (key not in ('original_hw','processed_hw') and value.ndim and value.shape[0]==len(indices)
                        and key in joined and joined[key].shape[0]==old_count):
                    joined[key]=np.concatenate((joined[key],value[keep]))
            if indices[-1]==samples[-1]:break
    joined['batch_registration']=np.asarray(reports)
    target=Path(target);partial=target.with_suffix('.npz.partial')
    try:
        with partial.open('wb') as stream:np.savez_compressed(stream,**joined)
        cancel();partial.replace(target)
    finally:partial.unlink(missing_ok=True)
