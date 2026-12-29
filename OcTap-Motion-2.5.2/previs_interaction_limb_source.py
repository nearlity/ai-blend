"""Read exposed limbs when two performers share a 2D body detection."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def _anchor(tracks, independent, last, scale, fps):
    stable = np.flatnonzero(independent)
    candidates = []
    for frame in stable[(stable > last) & (stable <= last+3*fps)]:
        groups = []
        for track in tracks:
            body = track[frame, [5,6,7,8,11,12,13,14,15,16]]
            groups.append(body[body[:,2]>.5,:2]*scale)
        if min(map(len,groups)) < 6:
            continue
        distance = np.linalg.norm(groups[0][:,None]-groups[1],axis=2)
        apart = [distance.min(1), distance.min(0)]
        hints = [xy[gap>12] for xy,gap in zip(groups,apart)]
        if min(map(len,hints)) >= 4:
            candidates.append((min(np.percentile(g,40) for g in apart),int(frame),hints))
    return max(candidates,key=lambda item:item[0]) if candidates else None


def _segment(video, wanted, anchor, hints, component, frames_dir, size, cancel, device, heads, garments=None):
    import cv2
    import torch
    for name in ('deps','deps-warp','sam2'):
        location = str(component/name)
        if location not in sys.path:
            sys.path.insert(0,location)
    from sam2.build_sam import build_sam2_video_predictor
    first = min(wanted)
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES,int(first)):
            return {}
        last = max([anchor, *garments[0]]) if garments else anchor
        for f in range(first,last+1):
            cancel()
            ok,image = cap.read()
            if not ok:
                if f > anchor:
                    break
                return {}
            ok,encoded = cv2.imencode('.jpg',cv2.resize(image,size,interpolation=cv2.INTER_AREA))
            if not ok:
                return {}
            encoded.tofile(str(frames_dir/f'{f-first:05}.jpg'))
    finally:
        cap.release()
    predictor = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_b+.yaml',
        str(component/'models/sam2.pt'),device=device,hydra_overrides_extra=['++model.fill_hole_area=0'])
    predictor.fill_hole_area=0
    masks={}
    with torch.inference_mode():
        state=predictor.init_state(str(frames_dir),offload_video_to_cpu=True,offload_state_to_cpu=True)
        for j,pos in enumerate(hints):
            neg=hints[1-j]
            predictor.add_new_points_or_box(state,frame_idx=anchor-first,obj_id=j+1,
                points=np.concatenate((pos,neg)).astype('float32'),
                labels=np.r_[np.ones(len(pos)),np.zeros(len(neg))].astype('int32'))
        for t,_,logits in predictor.propagate_in_video(state,start_frame_idx=anchor-first,reverse=True):
            cancel()
            f=t+first
            if f in wanted:
                values=logits[:,0].float().cpu().numpy()
                masks[f]=((values>0)&(values==values.max(0)), None)
        if garments:
            keys, tracks, targets, source_size, observations = garments
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            try:
                from .previs_interaction_garment_source import measure
            except ImportError:
                from previs_interaction_garment_source import measure
            try:
                sampler = SAM2ImagePredictor(predictor)
                remaining = set(keys)
                for reverse in (False, True):
                    if not remaining:
                        break
                    for t, _, logits in predictor.propagate_in_video(state, start_frame_idx=anchor-first, reverse=reverse):
                        cancel()
                        f = first+t
                        if f not in remaining:
                            continue
                        values = logits[:,0].float().cpu().numpy()
                        pair = (values>0) & (values==values.max(0))
                        frame = cv2.imdecode(np.fromfile(str(frames_dir/f'{t:05}.jpg'),np.uint8),cv2.IMREAD_COLOR)
                        if frame is not None:
                            found = measure(sampler,frame,pair,tracks[:,f],targets[f],source_size)
                            if found is not None:
                                observations[f] = found
                        remaining.remove(f)
                        if not remaining:
                            break
            except (OSError, ValueError, RuntimeError) as error:
                # The independently measured inverted limbs remain usable when
                # source pixels or memory for the secondary shirt query run out.
                observations.clear()
                print('Optional garment observation unavailable:', error, flush=True)
            finally:
                if 'sampler' in locals():
                    del sampler

        del state
        if heads is not None:
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            image_model = SAM2ImagePredictor(predictor)
            for f, (body, _) in list(masks.items()):
                prompts = heads[f]
                if (not np.isfinite(prompts).all() or np.any(prompts < 0) or np.any(prompts >= size)
                        or np.linalg.norm(prompts[0]-prompts[1]) < max(7., .04*size[1])):
                    continue
                cancel()
                encoded = np.fromfile(str(frames_dir/f'{f-first:05}.jpg'), dtype=np.uint8)
                frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                image_model.set_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                upper, _, _ = image_model.predict(point_coords=prompts.astype('float32'),
                    point_labels=np.array([1, 0]), multimask_output=True)
                masks[f] = (body, upper.astype(bool))
    return masks


def _views(image, own, other, head):
    import cv2
    y,x=np.where(own)
    xy=np.column_stack((x,y))
    direction=head-np.median(xy,axis=0)
    orientation=np.degrees(np.arctan2(direction[1],direction[0]))+90.
    lo,hi=np.minimum(xy.min(0),head),np.maximum(xy.max(0),head)
    padding=max(15.,.13*max(hi-lo))
    lo-=padding
    hi+=padding
    side=int(np.ceil(np.linalg.norm(hi-lo)))+4
    center=(lo+hi)/2
    shield=cv2.dilate(other.astype('uint8'),np.ones((3,3),'uint8')).astype(bool)
    contrasted=image.copy()
    smooth=cv2.GaussianBlur(image,(0,0),12)
    contrasted[shield]=(.15*image[shield]+.20*smooth[shield]+.65*95).astype('uint8')
    # Head-to-mask direction is a cue to roll, but foreshortened thighs can
    # rotate the principal axis far away from the actual torso. Read both sides.
    for angle in orientation + np.array([0.,-20.,20.,-30.,30.,-40.,40.]):
        mat=cv2.getRotationMatrix2D(tuple(center),float(angle),1.)
        mat[:,2]+=side/2-center
        rotated=xy@mat[:,:2].T+mat[:,2]
        face=head@mat[:,:2].T+mat[:,2]
        box=np.r_[np.minimum(face,rotated.min(0))-.5*padding,
                  np.maximum(face,rotated.max(0))+.5*padding]
        for view,source in enumerate((image,contrasted)):
            patch=cv2.warpAffine(source,mat,(side,side),borderValue=(95,95,95))
            yield view,patch,box,cv2.invertAffineTransform(mat)


def _read_pose(image, masks, head, model, cancel, rows=None):
    import cv2
    import torch
    from gvhmr.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
    from gvhmr.utils.preproc.vitfeat_extractor import get_batch
    own,other=masks
    allowed=cv2.dilate(own.astype('uint8'),np.ones((5,5),'uint8')).astype(bool)&~other
    samples=[[] for _ in range(4)]
    for view,patch,box,inv in _views(image,own,other,head):
        cancel()
        roi=get_bbx_xys_from_xyxy(torch.tensor(box[None],dtype=torch.float32),base_enlarge=1.15)
        imgs,info=get_batch(patch[None,...,::-1].copy(),roi,img_ds=1,path_type='np')
        pose=model.extract(imgs,info,img_ds=1).cpu().numpy()[0]
        xy=pose[:,:2]@inv[:,:2].T+inv[:,2]
        if np.linalg.norm(np.median(xy[:5],axis=0)-head)>max(8.,.03*image.shape[0]):
            continue
        if rows is not None:
            rows.append((view, np.column_stack((xy, pose[:,2]))))
        for j,(pt,score) in enumerate(zip(xy[13:17],pose[13:17,2])):
            if not np.isfinite(pt).all() or not score>=.42:
                continue
            x,y=np.rint(pt).astype(int)
            if 0<=x<allowed.shape[1] and 0<=y<allowed.shape[0] and allowed[y,x]:
                samples[j].append((view,pt,float(score)))
    result=np.zeros((4,3),dtype=np.float32)
    for j,rows in enumerate(samples):
        if not rows:continue
        positions=np.array([r[1] for r in rows])
        gap=np.linalg.norm(positions[:,None]-positions,axis=2)
        tolerance=max(3.,.014*image.shape[0])
        for i in np.argsort(-(gap<tolerance).sum(1)):
            group=np.flatnonzero(gap[i]<tolerance)
            if {rows[k][0] for k in group}!={0,1}:continue
            far=np.flatnonzero(gap[i]>2*tolerance)
            if len(far)>=len(group):break
            result[j,:2]=np.median(positions[group],axis=0)
            result[j,2]=np.median([rows[k][2] for k in group])
            break
    return result


def _measure(video, fps, size, tracks, independent, faces, output, other_faces=None, garment_targets=None, garment_direct=None, peer_crop=None):
    import cv2
    import torch
    try:
        from . import interaction_runtime as runtime
        from .storage import file_hash
    except ImportError:
        import interaction_runtime as runtime
        from storage import file_hash
    wanted=set(np.flatnonzero(np.isfinite(faces).all(1)).tolist())
    if len(wanted)<3:
        return {}
    try:
        component=runtime.locate()
    except (OSError,ValueError,IndexError):
        return {}
    checkpoint=runtime.pose_model()
    garments = None
    garment_witness = {}
    if garment_targets is not None:
        try:
            from .previs_interaction_garment_source import sample_frames
        except ImportError:
            from previs_interaction_garment_source import sample_frames
        keys = sample_frames(fps, independent, garment_targets, garment_direct, peer_crop)
        if len(keys) >= 2:
            garments = (keys, np.asarray(tracks), garment_targets, size, garment_witness)
    gpu=torch.cuda.is_available()
    if checkpoint is None or (gpu and torch.cuda.mem_get_info()[0] < 4*1024**3):
        return {}
    cap=cv2.VideoCapture(str(video))
    try:
        native=np.asarray([int(cap.get(3)),int(cap.get(4))])
        if (native<=1).any() or abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.01:
            return {}
    finally:
        cap.release()
    if abs(native[0]/native[1]-size[0]/size[1])*native[1]>2:
        return {}
    width=min(768,int(native[0]))
    work=(width,max(2,2*round(width*native[1]/native[0]/2)))
    scale=np.asarray(work)/np.asarray(size)
    seed=_anchor(tracks,independent,max(wanted),scale,fps)
    if not seed or seed[1]-min(wanted)>min(120,4*fps) or file_hash(checkpoint)!=runtime.POSE_SHA256:
        return {}
    manifest=runtime.validate_manifest(component)
    if file_hash(component/'models/sam2.pt')!=manifest['files']['models/sam2.pt']['sha256']:
        return {}
    from gvhmr.utils.preproc.vitpose import VitPoseExtractor
    result=np.zeros((len(faces),4,3),dtype=np.float32)
    arms=np.zeros((len(faces),3,3),dtype=np.float32)
    arm_sides=np.full(len(faces),-1,dtype=np.int8)
    silhouettes=np.zeros((len(faces),max(2,round(work[1]/4)),max(2,round(work[0]/4))),dtype=bool)
    def cancel():
        # The parent polls cancellation and owns this isolated process.
        return None
    try:
        with tempfile.TemporaryDirectory(dir=output,prefix='separated-') as temp:
            directory=Path(temp)
            heads = None if other_faces is None else np.stack((faces,other_faces), axis=1)*scale
            masks=_segment(video,wanted,seed[1],seed[2],component,directory,work,cancel,'cuda' if gpu else 'cpu',heads,garments)
            torch.cuda.empty_cache()
            model=None
            for f,(pair,upper) in sorted(masks.items()):
                if any(m.sum()<70 or m.mean()>.65 for m in pair):
                    continue
                face=faces[f]*scale
                x,y=np.rint(face).astype(int)
                if not (0<=x<work[0] and 0<=y<work[1]) or pair[1,y,x]:
                    continue
                if model is None:
                    model=VitPoseExtractor(ckpt_path=str(checkpoint),batch_size=1,tqdm_leave=False)
                image=cv2.imdecode(np.fromfile(str(directory/f'{f-min(wanted):05}.jpg'),np.uint8),cv2.IMREAD_COLOR)
                if image is None:continue
                readings = [] if upper is not None else None
                result[f]=_read_pose(image,pair,face,model,cancel,readings)
                if upper is not None:
                    try:
                        from .previs_interaction_arms import observe
                    except ImportError:
                        from previs_interaction_arms import observe
                    arms[f], arm_sides[f] = observe(image,upper,pair[1],face,readings)
                silhouettes[f]=cv2.resize(pair[0].astype('uint8'),(silhouettes.shape[2],silhouettes.shape[1]),interpolation=cv2.INTER_NEAREST)>0
            del model
    except torch.cuda.OutOfMemoryError:
        return {}
    finally:
        torch.cuda.empty_cache()
    # A measured joint must survive at least one adjacent exposure and stay
    # on this performer's exposed surface. Do not fill a missing limb by interpolation.
    seen=result[:,:,2]>0
    close=np.linalg.norm(np.diff(result[:,:,:2],axis=0),axis=2)<.11*work[1]
    pairs=seen[:-1]&seen[1:]&close
    valid=np.vstack([pairs,np.zeros((1,4),bool)])|np.vstack([np.zeros((1,4),bool),pairs])
    result[~valid]=0.
    result[:,:,:2]/=scale
    output_data = dict(lower_limb_points=result,lower_mask=silhouettes,lower_mask_size=np.asarray(size))
    if len(garment_witness) >= 2:
        ids = sorted(garment_witness)
        output_data.update(garment_frames=np.asarray(ids), garment_mask=np.stack([garment_witness[f]['mask'] for f in ids]),
                           garment_origin=np.stack([garment_witness[f]['origin'] for f in ids]),
                           garment_spacing=garment_witness[ids[0]]['spacing'])
    if np.any(arms[:,:,2] > 0):
        arms[:,:,:2] /= scale
        try:
            from .previs_interaction_arms import extend
        except ImportError:
            from previs_interaction_arms import extend
        arms, arm_sides = extend(video, fps, size, arms, arm_sides)
        output_data.update(upper_limb_points=arms, upper_limb_side=arm_sides)
    return output_data


def read_lower_limbs(video, fps, size, tracks, independent, faces, output, cancel, *, other_faces=None, garment=None):
    """Run the optional segmentation stack in isolation from the body and camera workers."""
    if np.isfinite(faces).all(1).sum()<3 or not np.any(independent):
        return {}
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output,prefix='limb-source-') as temp:
        temp=Path(temp)
        source=temp/'source.npz'
        result=temp/'observations.npz'
        extra = {} if other_faces is None else dict(other_faces=other_faces)
        if garment is not None:
            extra.update(garment_targets=garment[0], garment_direct=garment[1], peer_crop=garment[2])
        np.savez_compressed(source,fps=fps,size=size,tracks=tracks,independent=independent,faces=faces,**extra)
        with (output/'limb-source.log').open('ab') as log:
            process=subprocess.Popen([sys.executable,'-E','-s','-B',str(Path(__file__).resolve()),
                str(video),str(source),str(result)],cwd=temp,stdout=log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:
                while process.poll() is None:
                    cancel()
                    try:process.wait(timeout=.4)
                    except subprocess.TimeoutExpired:pass
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        if process.returncode or not result.is_file():
            return {}
        with np.load(result,allow_pickle=False) as data:
            return {key:data[key] for key in data.files}


if __name__=='__main__':
    import torch
    import cv2
    torch.set_num_threads(min(4,torch.get_num_threads()))
    cv2.setNumThreads(1)
    with np.load(sys.argv[2],allow_pickle=False) as inputs:
        data=_measure(Path(sys.argv[1]),float(inputs['fps']),inputs['size'],inputs['tracks'],
                      inputs['independent'],inputs['faces'],Path(sys.argv[3]).parent,inputs.get('other_faces'),
                      inputs.get('garment_targets'), inputs.get('garment_direct'), inputs.get('peer_crop'))
    if data:
        np.savez_compressed(sys.argv[3],**data)
