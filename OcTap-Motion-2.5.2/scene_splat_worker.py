"""Build a static RGB/depth splat preview using existing offline camera measurements."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .blockout_fit import exclusion
    from .blockout_people_masks import background
    from .blockout_observed_surface import supported
    from .blockout_relief import mask_graphics
    from .storage import read_json
else:
    from blockout_fit import exclusion
    from blockout_people_masks import background
    from blockout_observed_surface import supported
    from blockout_relief import mask_graphics
    from storage import read_json


def _behind_cast(world, radius, reference, guards, lenses):
    """Shift along the measured ray only when the resulting parallax stays below .025 frame widths."""
    origin=reference[:3,3]
    ray=world-origin
    factors=np.ones(len(world))
    keep=np.ones(len(world),bool)
    for view,cast_depth in guards:
        forward=-view[:3,2]
        projected=ray@forward-3.*radius
        required=cast_depth+(view[:3,3]-origin)@forward
        needs=projected*factors < required
        keep &= ~(needs & (projected<=.01))
        factors=np.maximum(factors,np.where(needs,required/np.maximum(projected,.01),1.))
    moved=origin+ray*factors[:,None]
    for view,_ in guards:
        old=(world-view[:3,3])@view[:3,:3]
        new=(moved-view[:3,3])@view[:3,:3]
        uv=old[:,:2]/np.maximum(.01,-old[:,2:])
        change=(new[:,:2]/np.maximum(.01,-new[:,2:])-uv)*lenses
        visible=(old[:,2]<-.01)&(np.abs(uv*lenses)<.6).all(1)
        keep &= ~visible | (np.linalg.norm(change,axis=1)<.025)
    return moved, radius*factors, keep


def build(manifest, shot_id, output, cast=None):
    from scipy.spatial.transform import Rotation
    data = read_json(manifest,{})
    shot = next(s for s in data['shots'] if s['id'] == shot_id)
    camera_path = Path(shot['camera'])
    folder = camera_path.parent.parent
    people = read_json(folder/'people.json',{})
    if shot['actors'] and not people.get('tracks'):
        raise ValueError('此镜缺少可用于排除人物的原片跟踪')
    with np.load(camera_path, allow_pickle=False) as pose:
        cameras = pose['camera_to_world']
        k = (pose['intrinsics_frames'].copy() if 'intrinsics_frames' in pose else pose['intrinsics'].copy())
    samples = []
    usable = {}
    cap = cv2.VideoCapture(str(folder/'input.mp4'))
    try:
        with np.load(folder/'da3-raw.npz',allow_pickle=False) as depth:
            oh,ow = depth['original_hw']
            w = min(480,int(ow))
            h = max(2,round(w*oh/ow))
            k[...,0,:] *= w/ow
            k[...,1,:] *= h/oh
            values = depth['depth'].astype('float32')*shot.get('metric_scale',1)
            confidences = depth['depth_conf'] if 'depth_conf' in depth else None
            for i,frame in enumerate(depth['indices']):
                f=int(frame)
                if f>=len(cameras):
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES,f)
                ok,image=cap.read()
                if not ok:
                    continue
                z=cv2.resize(values[i],(w,h))
                mask=exclusion(people,f,data['fps'],int(ow),int(oh))
                mask=cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)
                quality=np.isfinite(z)&(z>.05)
                if confidences is not None:
                    confidence=cv2.resize(confidences[i].astype('float32'),(w,h))
                    valid=np.isfinite(confidence)
                    quality &= valid & (confidence >= np.percentile(confidence[valid],15)) if valid.any() else False
                usable[f]=quality
                samples.append((f,cv2.resize(image,(w,h)),z,mask & quality))
    finally:
        cap.release()
    samples,outlines=background(samples,usable,shot,people,[ow,oh],data['fps'])
    samples=mask_graphics(samples)
    if len(samples)<3:
        raise ValueError('至少需要三个可解码的深度观测')
    guards=[]
    if cast:
        with np.load(cast,allow_pickle=False) as record:
            guards=list(zip(record['views'],record['depths']))
    points=[]
    for i,(frame,img,z,mask) in enumerate(samples):
        stride=4
        _,x,y,world,valid,colors,_=supported(samples,cameras,k,stride,reference=i)
        if valid.sum()<12:
            continue
        depth=z[y[valid],x[valid]]
        lens=k[frame] if k.ndim==3 else k
        radii=depth*stride/lens[0,0]
        xyz=world[valid.ravel()]
        rgb=colors[valid][:,::-1]/255.
        if guards:
            xyz,radii,keep=_behind_cast(xyz,radii,cameras[frame],guards,np.array([lens[0,0],lens[1,1]])/w)
            xyz,radii,rgb=xyz[keep],radii[keep],rgb[keep]
            if not len(xyz):
                continue
        # A finite thin ellipsoid, in the tangent plane of the measured source pixel.
        scale=np.log(np.maximum(.0001,radii[:,None]*[.75,.75,.23]))
        quat=Rotation.from_matrix(cameras[frame,:3,:3]).as_quat()[[3,0,1,2]]
        points.append(np.column_stack((xyz,(rgb-.5)/.28209479177,
                                       np.full(len(rgb),1.6),scale,np.tile(quat,(len(rgb),1)))))
    if not points:
        raise ValueError('不同画面中缺少可确认的静态背景')
    rows=np.concatenate(points)
    cell=max(.001,.8*float(np.median(np.exp(rows[:,7]))))
    _,unique=np.unique(np.floor(rows[:,:3]/cell).astype(np.int64),axis=0,return_index=True)
    rows=rows[np.sort(unique)]
    fields='x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'.split()
    header=['ply','format binary_little_endian 1.0',f'element vertex {len(rows)}',
            *['property float '+key for key in fields],'end_header','']
    with Path(output).open('wb') as stream:
        stream.write('\n'.join(header).encode('ascii'))
        stream.write(rows.astype('<f4').tobytes())
    return dict(points=len(rows),source_frames=[int(s[0]) for s in samples],verified_people_masks=outlines,
                cast_depth_views=len(guards),method='multiview_rgb_depth')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('shot_id')
    parser.add_argument('output',type=Path)
    parser.add_argument('--cast',type=Path)
    args=parser.parse_args()
    print(json.dumps(build(args.manifest,args.shot_id,args.output,args.cast)))
