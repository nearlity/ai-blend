"""Floor-relative placement in continuous walking and running shots.

The shot solver may bridge an occlusion to keep a consistent identity. Keep
that association, but don't show the interpolated body through a foreground
obstacle. Work in the camera's coordinate system and apply one shared height
correction per exposure, never a separate ground plane per character.
"""
import json
import re
from pathlib import Path

import numpy as np


def _travel(shot, context, fps):
    if shot['end']-shot['first'] < 3*fps or shot.get('fixed_support'):
        return False
    layouts = [v.get('layout') or {} for v in (context, context.get('video_check') or {})]
    if not any(v.get('camera') in ('tracking', 'handheld', 'following', 'dolly') for v in layouts):
        return False
    words = set(re.findall('[a-z]+', str(context.get('subjects', [])).lower()))
    if words & {'jump','jumping','hanging','sitting','seated','swimming','diving','flying','swinging'}:
        return False
    # Require either real interruptions or multiple independent long routes.
    actors = shot.get('actors', ())
    return bool(any((v.get('gap_frames') or 0) > fps*.55 for v in actors)
                or (len(actors)>1 and words & {'chasing','running','walking','sprinting'}))


def _anchor(box, pose, width, height):
    left, top, right, bottom = np.array(box, dtype=float)
    size = bottom-top
    if size < .1*height or right-left < .025*width:
        return
    tall = size
    cx = .5*(left+right)
    cy = top+.085*size
    if pose is not None:
        shoulders = pose[5:7]
        hips = pose[11:13]
        if min(shoulders[:,2]) > .36:
            sx, sy = shoulders[:,:2].mean(axis=0)
            # A torso can be truncated by foreground scenery as well as
            # by the frame. Losing both ankles does not mean the actor
            # has instantly receded by the length of their legs.
            legs_visible = np.count_nonzero(pose[13:17,2]>.40)>=3
            covered = bottom>height*.93 or (size>.27*height and not legs_visible)
            if min(hips[:,2]) > .29 and covered:
                spine = np.linalg.norm(hips[:,:2].mean(axis=0)-[sx,sy])
                tall = np.clip(spine/.31, size, min(2.8*size, 2.4*height))
            elif covered:
                tall = max(size,min(2.1*size,abs(shoulders[0,0]-shoulders[1,0])/.21))
            cx = sx
            cy = max(top+.055*tall if top>height*.035 else -.12*tall, sy-.115*tall)
        face = pose[:5]
        mask = (face[:,2]>.42)&(face[:,1]<top+.45*size)
        if np.any(mask):
            fx,fy = np.median(face[mask,:2],axis=0)
            cx = .25*cx+.75*fx
            cy = .3*cy+.7*fy
    return [float(np.clip(cx,left,right)/width),float(cy/height),float(tall/height)]


def _observe(actor, tracks, root, info, start, last):
    points = {}
    for tid in actor.get('source_person_ids', ()):
        track = tracks.get(str(tid))
        if not track:
            continue
        source = root/f'person-{int(tid)}-source-pose.npz'
        poses = None
        if source.exists():
            with np.load(source, allow_pickle=False) as src:
                poses = src['keypoints']
        for run in track['runs']:
            for i, box in enumerate(run['boxes'],int(run['first'])):
                if not start<=i<=last:
                    continue
                pose = poses[i] if poses is not None and 0<=i<len(poses) else None
                point = _anchor(box,pose,info['width'],info['height'])
                if point is not None and np.isfinite(point).all():
                    points[i] = point
    return points


def _ranges(points, fps, exits=()):
    # A short detector drop can be interpolated. Do not interpolate across
    # prolonged loss of the foreground track.
    ticks = sorted(points)
    if not ticks:
        return
    exits = {last for _,last in exits}
    gaps = [i for i in range(1,len(ticks)) if ticks[i-1] in exits or
            ticks[i]-ticks[i-1]>max(3,round(fps*.55))]
    for times in np.split(np.asarray(ticks),gaps):
        if len(times) < 4:
            continue
        times = times.tolist()
        values = np.array([points[t] for t in times])
        frames = np.arange(times[0],times[-1]+1)
        dense = np.stack([np.interp(frames,times,col) for col in values.T],1)
        smooth = []
        for j, row in enumerate(dense):
            window = dense[max(0,j-2):j+3]
            # Robust to the occasional nose tracking a neighbour instead.
            aim = .7*np.median(window,0)+.3*row
            aim[2] = np.median(dense[max(0,j-4):j+5,2])
            smooth.append(aim)
        samples = np.asarray(smooth)
        samples[:,2] = _continuous_scale(samples[:,2],fps)
        yield frames.tolist(),samples


def _continuous_scale(values, fps):
    """Limit changes in apparent size, in both directions, around crop transitions."""
    # Largest reliable, neighbouring measurement is a lower bound when
    # limbs have left the image. Farther away the constraint decays.
    scale = np.log(np.maximum(.08, np.asarray(values, dtype=float)))
    step = 1.62 / max(1., fps)
    for i in range(1, len(scale)):
        scale[i] = max(scale[i],scale[i-1]-step)
    for i in range(len(scale)-2,-1,-1):
        scale[i] = max(scale[i],scale[i+1]-step)
    radius = max(1,round(.13*fps))
    kernel = np.hanning(2*radius+3)[1:-1]
    return np.exp(np.convolve(np.pad(scale,radius,mode='edge'),kernel/kernel.sum(),mode='valid'))


def _duck(values, fps):
    """Find a quick loss of lower-body coverage under a falling, then rising head."""
    y,h = values[:,1],values[:,2].copy()
    result = np.zeros(len(y))
    radius = max(4,round(fps*.55))
    for i in range(3,len(y)-3):
        if y[i]<.4 or y[i]+h[i]<1.1:
            continue
        left = slice(max(0,i-radius),i)
        right = slice(i+1,min(len(y),i+radius+1))
        # Both shoulders of the dip must support a near, cropped performer.
        if min(max(h[left]),max(h[right]))<1.08:
            continue
        drop = y[i]-max(min(y[left]),min(y[right]))
        if drop<.26:
            continue
        nearest = min(np.percentile(h[left],85),np.percentile(h[right],85))
        if h[i]>.88*nearest:
            continue
        weight = np.clip((drop-.18)*3.6,0.,1.)
        window = slice(max(0,i-radius),min(len(y),i+radius+1))
        offset = np.arange(len(y))[window]-i
        support = np.maximum(0.,1.-abs(offset)/(.39*fps))
        support = support**2*(3.-2.*support)
        result[window] = np.maximum(result[window],support*weight)
        values[window,2] = np.maximum(values[window,2],nearest*(.52+.46*support))
    return result


def _carry_stride(scene, rig, row, fps):
    """Keep moving through supported route extensions, not the last held pose.

    Only consider moving subjects of modest apparent size whose source rig
    actually shows knee flexion. Never write over an observed pose.
    """
    from mathutils import Quaternion
    bones = rig.pose.bones
    sides = ('left_', 'right_')
    names = ['spine'] + [side + part for side in sides for part in
                         ('thigh', 'shin', 'shoulder', 'upper_arm', 'forearm')]
    if any(k not in bones or bones[k].rotation_mode != 'QUATERNION' or
           bones[k].constraints for k in names):
        return
    first, last = row['first'], row['last']
    edits = []
    for run in row['runs']:
        for bound, direction in ((first,-1), (last,1)):
            outside = [r for r in run if (r[0]-bound)*direction>0]
            reveal = [run[0][0],run[-1][0]] in row.get('reveals',())
            if len(outside)<.29*fps and not (reveal and outside):
                continue
            track = np.asarray(outside)
            if np.median(track[:,3])>1.04 or (not reveal and max(np.ptp(track[:,1:3],axis=0))<.095):
                continue
            isolated = min(abs(track[:,0]-bound))>.45*fps
            scene.frame_set(bound)
            bend = [bones[side+'shin'].rotation_quaternion.angle for side in sides]
            if not isolated and max(bend)<.30:
                continue
            phase = 0. if bend[0]>bend[1] else np.pi
            for f in [bound]+[r[0] for r in outside]:
                scene.frame_set(f)
                weight = min(1., abs(f-bound)/max(2., .21*fps))
                angles = {'spine': .24 if isolated else .10}
                for sign, side in zip((1,-1), sides):
                    swing = sign*np.cos(phase+(f-bound)*2.*np.pi*1.52/fps)
                    angles[side+'thigh'] = -.26+.42*swing
                    angles[side+'shin'] = .19+.65*max(0.,swing)
                    angles[side+'shoulder'] = 0.
                    angles[side+'upper_arm'] = -.34*swing
                    angles[side+'forearm'] = -.85
                for name, angle in angles.items():
                    b = bones[name]
                    current = b.rotation_quaternion.copy()
                    rest = b.bone.matrix_local.to_quaternion()
                    target = rest.inverted() @ Quaternion((1.,0.,0.),angle) @ rest
                    target.make_compatible(current)
                    edits.append((b, f, current.slerp(target, weight)))
    for b,f,q in edits:
        b.rotation_quaternion = q
        b.keyframe_insert('rotation_quaternion',frame=f)


def _turn_away(scene, camera, rig, row, fps):
    """Turn a departing extension toward the vanishing side of the route."""
    from mathutils import Quaternion, Vector
    from .previs_prop_posture import _record, _local
    hips,chest = (rig.pose.bones.get(name) for name in ('hips','chest'))
    if not hips or not chest or not hips.parent or hips.constraints or hips.rotation_mode!='QUATERNION':
        return
    last = row['last']
    for index,run in enumerate(row['runs']):
        if index and run[0][0]>last and [run[0][0],run[-1][0]] in row.get('reveals',()):
            shift = run[0][1]-row['runs'][index-1][-1][1]
            if abs(shift)<.23:
                continue
            frames = [p[0] for p in run]
            isolated = True
        elif run[0][0]<=last<run[-1][0]-.75*fps:
            segment = np.asarray(run[last-run[0][0]:])
            near = segment[0]
            far = segment[np.argmin(segment[:,3])]
            shift = far[1]-near[1]
            if abs(shift)<.14 or near[3]>1.04 or far[3]>.78*near[3] or far[0]-last<.45*fps:
                continue
            frames = list(range(last,run[-1][0]+1))
            isolated = False
        else:
            continue
        turns = []
        for f in frames:
            scene.frame_set(f)
            heading = (rig.matrix_world@chest.matrix@chest.bone.matrix_local.inverted()).to_quaternion()
            front = camera.matrix_world.to_quaternion().inverted()@heading@Vector((0.,-1.,0.))
            # The last frame's facing is reliable only until it is held.
            # Preserve the side of the observed turn as depth increases.
            if not isolated and f==last and (front.x*shift<=0 or front.z<.1):
                break
            angle = np.sign(shift)*(np.pi-.64)
            delta = (angle-np.arctan2(front.x,front.z)+np.pi)%(2*np.pi)-np.pi
            u = min(1.,(f-last)/(.64*fps))
            root = (rig.matrix_world@hips.matrix@hips.bone.matrix_local.inverted()).to_quaternion()
            world = Quaternion((0.,0.,1.),float(delta*u*u*(3.-2.*u)))@root
            turns.append(_local(hips,world,rig))
        if turns:
            _record(rig,hips,frames,turns)


def _guide_limb(scene, camera, rig, side, names, keys):
    """Aim the FK chain relative to the camera, blending at both boundaries."""
    from mathutils import Vector
    from .previs_table_dialogue import _aim
    from .previs_prop_posture import _record
    bones = [rig.pose.bones.get(side+k) for k in names]
    if len(keys)<2 or any(not b or b.constraints or b.rotation_mode!='QUATERNION' for b in bones):
        return
    rotations = [[] for _ in bones]
    for f,weight,vectors in keys:
        scene.frame_set(f)
        view = camera.matrix_world.to_quaternion()
        directions = [view@Vector(v) for v in vectors]
        for dest,b,q in zip(rotations,bones,_aim(bones,directions,rig)):
            current = b.rotation_quaternion.copy()
            q.make_compatible(current)
            dest.append(current.slerp(q,float(weight)))
    frames = [r[0] for r in keys]
    for bone,values in zip(bones,rotations):
        _record(rig,bone,frames,values)


def _raised_knee(scene, camera, rig, cue, fps):
    center = cue['frame']
    radius = max(2,round(.23*fps))
    dx,dy = cue['direction']
    # The other leg remains the support. Allow for foreshortening as the
    # moving knee overlaps the torso in a frontal camera.
    vectors = [(dx,dy,-.64),(-.54*dx,-1.,.48)]
    keys = [(f,.36*(1.+np.cos(np.pi*(f-center)/radius)),vectors)
            for f in range(max(scene.frame_start,center-radius),min(scene.frame_end,center+radius)+1)]
    _guide_limb(scene,camera,rig,cue['side'],('_thigh','_shin'),keys)


def _edge_arm(scene, camera, rig, row, fps):
    """Carry the measured extension of a reaching arm into its tracked lead-in."""
    first = row['first']
    reach = row['reach']
    start = max(first-round(.35*fps),row['runs'][0][0][0])
    end = min(first+round(.14*fps),row['last'])
    keys = []
    for f in range(start,end+1):
        lead = (first-f)/fps
        slope = np.clip(reach['slope']-reach['change']*(lead+.08),-.38,.85)
        vectors = [(reach['sign'],-float(slope)-bias,z) for bias,z in ((.12,-.44),(-.12,.26))]
        weight = min(1.,(end-f)/(.11*fps),(f-start)/(.14*fps))
        keys.append((f,weight,vectors))
    _guide_limb(scene,camera,rig,reach['side'],('_upper_arm','_forearm'),keys)


def _guard_exit(scene, camera, rig, first, last, lift=None):
    """Keep the final reliable body pose when a residual mask flips its base."""
    from .previs_prop_posture import _record
    bones = [b for b in rig.pose.bones if b.rotation_mode=='QUATERNION' and not b.constraints]
    if not {'hips','head'}.issubset({b.name for b in bones}):
        return
    frames = list(range(first-1,last+2))
    values = []
    axes = []
    for f in frames:
        scene.frame_set(f)
        values.append([b.rotation_quaternion.copy() for b in bones])
        axes.append((rig.pose.bones['head'].head-rig.pose.bones['hips'].head).normalized())
    for i in range(1,len(axes)-1):
        if axes[i-1].angle(axes[i],0.)<.48 or axes[i].angle(axes[i+1],0.)<.48:
            continue
        if axes[i-1].angle(axes[i+1],0.)>.38:
            continue
        # Keep the next exposure's original pose outside the trimmed run.
        for j,bone in enumerate(bones):
            stable = values[i-1][j]
            _record(rig,bone,frames[i-1:],[stable.copy() for _ in frames[i-1:-1]]+[values[-1][j]])
        if lift:
            aim = [(lift['slope'],1.,-.23)]
            keys = [(f,np.clip(1.-(lift['peak']-f)*.5,0.,1.) if f<=last else 0.,aim)
                    for f in frames]
            _guide_limb(scene,camera,rig,lift['side'],('_forearm',),keys)
        break


def _bend(scene, rig, rows):
    """Preserve world-facing direction and solve the compression above the planted foot."""
    from mathutils import Quaternion
    bones = rig.pose.bones
    targets = {'left_thigh':-1.04,'right_thigh':-1.04,
               'left_shin':.98,'right_shin':.98,'spine':.40}
    if not rows or any(k not in bones or bones[k].rotation_mode!='QUATERNION' or bones[k].constraints
                       for k in targets):
        return
    values = {f:v for f,v in rows}
    exposure = sorted({t for f in values for t in (f-1,f,f+1) if scene.frame_start<=t<=scene.frame_end})
    edits = []
    for f in exposure:
        scene.frame_set(f)
        weight = values.get(f,0.)
        for name,angle in targets.items():
            b = bones[name]
            current = b.rotation_quaternion.copy()
            # Relative shin flexion follows the thigh; turn the trunk only
            # at the waist. Preserve lateral swing and the source turn.
            parent = targets.get(b.parent.name if b.parent else None,0.)
            rest = b.bone.matrix_local.to_quaternion()
            desired = rest.inverted() @ Quaternion((1.,0.,0.),angle-parent) @ rest
            desired.make_compatible(current)
            edits.append((b,f,current.slerp(desired,float(weight))))
    for b,f,q in edits:
        b.rotation_quaternion = q
        b.keyframe_insert('rotation_quaternion',frame=f)


def _departures(samples, identities, raw, width, height, fps):
    """Detect a cropped near actor retreating until only a limb is visible."""
    if not samples or min(samples)<0 or max(samples)>=len(raw):
        return []
    exits = []
    for side in (-1,1):
        masks = {}
        for t in sorted(samples):
            for item in raw[t]:
                if str(item['id']) not in identities or item.get('recovery')!='source_mask_continuation':
                    continue
                left,top,right,bottom = item['box']
                if (width-right if side>0 else left)<.02*width:
                    masks[t] = (right-left)/width
        for t in masks:
            if t-1 in masks or t-1 not in samples:
                continue
            end = t
            while end+1 in masks:
                end+=1
            if not 3<=end-t<.55*fps or masks[end]>.24 or masks[t]-masks[end]<.17:
                continue
            if any(i in samples for i in range(end+1,end+1+round(.17*fps))):
                continue
            x,y,z = samples[t-1]
            x = .5+side*max((x-.5)*side,(samples[t][0]-.5)*side)
            z = np.median([samples[i][2] for i in range(t-max(1,round(.2*fps)),t) if i in samples])
            if z<1.02 or (x-.5)*side<.13 or y>.25:
                continue
            # When the face has left the frame, use the retreating inner
            # edge of the mask. A shrinking arm is not a receding full body.
            for i in range(t,end+1):
                delta = max(0.,masks[t]-masks[i])
                sx,sy,sz = samples[i]
                samples[i] = [.5+side*max((sx-.5)*side,(x-.5)*side+delta),
                              min(y+.02,sy),max(z*.86,sz)]
            exits.append((t,end))
    return exits


def _partial_tracks(samples, identities, raw, width, height, fps):
    """A mask continuation can contain just an arm or the visible side of a leg."""
    if not samples or min(samples)<0 or max(samples)>=len(raw):
        return
    ticks = sorted(samples)
    masks = {}
    for t in ticks:
        matching = [q for q in raw[t] if str(q['id']) in identities]
        if len(matching)==1 and matching[0].get('recovery')=='source_mask_continuation':
            masks[t] = matching[0]['box']
    partial = set()
    for t in sorted(masks):
        left,top,right,bottom = masks[t]
        if (top<.13*height and bottom-top>.76*height and right-left>.24*width
                and (left<.01*width or right>.99*width)):
            partial.add(t)
    for t in sorted(partial):
        earlier = [i for i in ticks if i<t]
        if earlier and t-earlier[-1]<fps*.65:
            continue
        side = 1 if masks[t][2]>.99*width else -1
        end=t
        while end+1 in partial and end-t<fps*.60:
            end+=1
        if end-t<2:
            continue
        # Through the first part of a border entry the full body centre
        # is outside the picture. Do not fit a small standing character in
        # the bounding rectangle of the visible arm.
        for i in range(t,end+1):
            progress = (i-t)/(end-t+1)
            x,y,size = samples[i]
            x0=.5+side*(.59-.07*progress)
            mix = min(1.,progress**2)
            samples[i] = [x0*(1.-mix)+x*mix, min(y,.04),max(size,2.0-.26*progress)]
    # Keep an actor's size through a short central occlusion if both
    # sides have reliable, continuous head support.
    valid = [t for t in ticks if t not in masks and
             any(str(q['id']) in identities for q in raw[t])]
    for left,right in zip(valid,valid[1:]):
        gap = right-left
        if not .19*fps<gap<1.05*fps or sum(t in masks for t in range(left+1,right))<max(3,gap*.42):
            continue
        a,b = np.array(samples[left]),np.array(samples[right])
        if np.linalg.norm(a[:2]-b[:2])>.22 or max(a[2],b[2])>min(a[2],b[2])*1.45:
            continue
        for t in range(left+1,right):
            samples[t] = (a+(b-a)*((t-left)/gap)).tolist()


def _follow(frames, t, point, direction, limit):
    """Extend a measured head/torso using local, contrast-normalized image patches."""
    import cv2
    x,y,h = point
    height,width = frames[t].shape
    a = frames[t]
    cx,cy,hh = x*width,y*height,h*height
    if hh < .22*height:
        return {}
    out = {}
    for j in range(1,limit+1):
        tick = t+direction*j
        if tick not in frames:
            break
        b = frames[tick]
        half = min(max(8,round(.069*hh)),47)
        x1,y1 = max(0,int(cx)-half),max(0,int(cy)-half)
        x2,y2 = min(width,int(cx)+half),min(height,int(cy)+2*half)
        if x2-x1<9 or y2-y1<10:
            break
        patch=a[y1:y2,x1:x2]
        if patch.std()<3.5:
            break
        radius=max(16,min(42,round(.15*hh)))
        xx,yy=max(0,x1-radius),max(0,y1-radius)
        lookup=b[yy:y2+radius,xx:x2+radius]
        score=cv2.matchTemplate(lookup,patch,cv2.TM_CCOEFF_NORMED)
        _,confidence,_,(u,v)=cv2.minMaxLoc(score)
        dx,dy=u+xx-x1,v+yy-y1
        if confidence < .45 or np.hypot(dx,dy)>.094*width:
            break
        # Do not lock on to a static patch after a passing person disappears.
        if j>4 and not dx and not dy and all(np.linalg.norm(np.subtract(q[:2],[cx/width,cy/height]))<.004
                                               for q in list(out.values())[-4:]):
            break
        cx+=dx
        cy+=dy
        if not (-.04*width<cx<1.04*width and -.18*height<cy<.94*height):
            break
        out[tick] = [float(cx/width),float(cy/height),h]
        a = b
    return out


def _source_edges(root, rows, fps, cancel):
    """Join scattered source detections to the closest matching route.

    Work after cast resolution so a weak raw candidate cannot invent a new
    person. Borrow the endpoint pose only where the source supports motion.
    """
    import cv2
    path = root/'input.mp4'
    file = root/'people-detections.json'
    if not path.exists() or not file.exists() or len(rows)<2:
        return
    raw = json.loads(file.read_bytes())
    length = len(raw)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened() or not length:
        cap.release()
        return
    if any(min(r["samples"])<0 or max(r["samples"])>=length for r in rows):
        cap.release()
        return
    w,h = cap.get(3),cap.get(4)
    if min(w,h)<=0:
        cap.release()
        return
    ignore = set()
    owned = {}
    for row in rows:
        _partial_tracks(row['samples'],row['source_ids'],raw,w,h,fps)
        row['exits'] = _departures(row['samples'],row['source_ids'],raw,w,h,fps)
        ignore.update(row['source_ids'])
        for t in row['samples']:
            owned.setdefault(row['actor'],set()).add(t)
    fragments = {}
    for t,items in enumerate(raw):
        for item in items:
            tag = str(item['id'])
            box = item['box']
            if tag in ignore or box[3]-box[1]<.24*h or box[2]-box[0]<.05*w:
                continue
            fragments.setdefault(tag,{})[t]=item
    for track in fragments.values():
        a,b = min(track),max(track)
        if (len(track)<4 or b-a>.42*fps or b-a+1>1.55*len(track)
                or max(o['confidence'] for o in track.values())<.50):
            continue
        mid = (a+b)//2
        x,y,z = np.median([_anchor(o['box'],None,w,h) for o in track.values()],0)
        matches = []
        for row in rows:
            samples = row['samples']
            if not samples or owned[row['actor']].intersection(range(a,b+1)):
                continue
            tick = min(samples,key=lambda t:abs(t-mid))
            delta = abs(tick-mid)/fps
            prev = samples[tick]
            # Only settle an ambiguous fragment if a matching exposure of
            # the same already cast person returns nearby in space and time.
            if delta>1.8 or not .56*z<prev[2]<1.65*z or max(z,prev[2])>1.05:
                continue
            if abs(prev[0]-x)>.32 or abs(prev[1]-y)>.32:
                continue
            if len(track)<6 and not any(0<(t-mid)*np.sign(mid-tick)<2.35*fps for t in owned[row['actor']]):
                if delta>1.38 or x>.19 and x<.81:
                    continue
            score=delta*.08+np.hypot(x-prev[0],y-prev[1])+.22*abs(np.log(prev[2]/z))
            matches.append((score,row))
        if not matches:
            continue
        matches.sort(key=lambda p:p[0])
        if len(matches)>1 and matches[1][0]-matches[0][0]<.055 and matches[0][1]['actor']!=matches[1][1]['actor']:
            continue
        row=matches[0][1]
        ticks = list(row['samples'])
        previous = max((i for i in ticks if i<a), default=None)
        if (previous is not None and .55*fps<a-previous<1.3*fps
                and not owned[row['actor']].intersection(range(previous+1,a))):
            # Interpolate the measured far-subject route rather than
            # drifting with an unrelated foreground patch.
            p1=np.asarray(row['samples'][previous])
            p2=np.asarray(_anchor(track[a]['box'],None,w,h))
            if abs(p1[0]-p2[0])<.3 and max(p1[2],p2[2])<.95:
                for i in range(previous+1,a):
                    row['samples'][i]=(p1+(p2-p1)*((i-previous)/(a-previous))).tolist()
                    owned[row['actor']].add(i)
        for t,item in track.items():
            row['samples'][t]=_anchor(item['box'],None,w,h)
            owned[row['actor']].add(t)
    spans=[]
    needed=set()
    for row in rows:
        points=row['samples']
        for times,_ in _ranges(points,fps):
            for direction,t in [(-1,times[0]),(1,times[-1])]:
                gap=min((abs(j-t) for j in owned[row['actor']] if (j-t)*direction>0),default=length)
                if gap<.38*fps:
                    continue
                clipped = points[t][2]>=.88 or points[t][1]<.12
                # Large, cropped torsos produce many ambiguous patch matches.
                # Allow a longer window for a distant subject, particularly
                # on re-entering after a period behind an obstacle.
                secs = (.76 if direction<0 else .38) if not clipped else .28
                if len(times)<.3*fps and direction>0:
                    secs=.29
                if any(k.get('recovery')=='source_mask_continuation'
                                   and str(k['id']) in row['source_ids'] for k in raw[t]):
                    if points[t][0]>.66:continue
                    secs=.24
                limit=min(round(fps*secs),max(1,gap//2))
                spans.append((row,t,direction,limit))
                needed.update(i for i in range(t,t+direction*(limit+1),direction) if 0<=i<length)
    gap = min(min(r['samples']) for r in rows)
    if .19*fps<gap<fps:
        needed.update(range(gap))
    gray={}
    try:
        for i in sorted(needed):
            cancel()
            if int(cap.get(1))!=i:
                cap.set(1,i)
            ok,im=cap.read()
            if ok:
                image=cv2.resize(im,(480,round(480*h/w)),interpolation=cv2.INTER_AREA)
                gray[i]=cv2.createCLAHE(clipLimit=3.,tileGridSize=(5,4)).apply(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    if gap<fps and all(t in gray for t in range(gap)):
        _opening_subject(gray,rows,fps)
    for row,t,direction,limit in spans:
        if t not in gray:
            continue
        cancel()
        result=_follow(gray,t,row['samples'][t],direction,limit)
        border=[q['box'] for q in raw[t] if str(q['id']) in row['source_ids']
                and q.get('recovery')=='source_mask_continuation']
        if direction<0 and border and border[0][0]<.02*w and border[0][3]-border[0][1]>.8*h:
            # Verify the dark peripheral silhouette in the original frames.
            for i in range(1,limit+1):
                tick=t-i
                if tick not in gray:
                    break
                H,W=gray[tick].shape
                side=gray[tick][:,:W//8]
                if np.median(side)>.69*np.mean(gray[tick]) or np.std(side)<5.:
                    break
                result[tick]=[-.09+.01*(1.-i/limit),.05,2.]

        for i,p in sorted(result.items(),key=lambda r:abs(r[0]-t)):
            if i in owned[row['actor']]:
                break
            if any(other is not row and i in other['samples'] and
                   np.hypot(p[0]-other['samples'][i][0],p[1]-other['samples'][i][1])<.075
                   for other in rows):
                break
            row['samples'][i]=p
            owned[row['actor']].add(i)


def _knee_evidence(actor, root, stop, base, fps):
    """A repeated, high-confidence knee above the hip survives a lower-leg crop."""
    for tid in actor.get('source_person_ids',()):
        path = root/f'person-{int(tid)}-source-pose.npz'
        if not path.exists():
            continue
        start = max(0,stop-base-round(.23*fps))
        with np.load(path,allow_pickle=False) as src:
            kp = src['keypoints'][start:stop-base+1]
        for side,name in enumerate(('left','right')):
            hip,knee = kp[:,11+side],kp[:,13+side]
            spine = np.maximum(1.,hip[:,1]-kp[:,5+side,1])
            delta = (knee[:,:2]-hip[:,:2])/spine[:,None]
            ok = ((hip[:,2]>.43)&(knee[:,2]>.53)&(kp[:,5+side,2]>.42)&
                  (delta[:,1]<-.14)&(abs(delta[:,0])>.19)&(np.linalg.norm(delta,axis=1)<.97))
            for i in np.flatnonzero(ok[1:]&ok[:-1]):
                mean = np.mean(delta[i:i+2],axis=0)
                if abs(mean[0])>.18:
                    return dict(frame=int(start+base+i),side=name,direction=[float(mean[0]),float(-mean[1])])


def _lateral_lift(actor,root,first,last,base,height,fps):
    """A foreshortened thigh can rise sideways without clearing the hip in 2D."""
    reach = max(2,round(.17*fps))
    for tid in actor.get('source_person_ids',()):
        path = root/f'person-{int(tid)}-source-pose.npz'
        if not path.is_file():
            continue
        with np.load(path,allow_pickle=False) as src:
            kp = src['keypoints'][first-base:last-base+1]
        for i,name in enumerate(('left','right')):
            hip,knee,other,shoulder = kp[:,11+i],kp[:,13+i],kp[:,14-i],kp[:,5+i]
            spine = np.maximum(1.,hip[:,1]-shoulder[:,1])
            dx,dy = ((knee[:,:2]-hip[:,:2])/spine[:,None]).T
            measured = np.min(kp[:,[11,12,13,14,5+i],2],axis=1) > .57
            raised = (measured&(knee[:,1] > .69*height)&(spine > .32*height)&
                    ((other[:,1]-knee[:,1]) > .2*spine)&(np.abs(dx) > .39)&(dy > .1)&(dy < .46))
            for j in np.flatnonzero(raised[1:]&raised[:-1]):
                if (j < reach or j+reach >= len(kp)
                        or min(dy[j-reach],dy[j+reach]) < .55 or dx[j]*dx[j+1] < 0):
                    continue
                return dict(frame=int(first+j+1),side=name,
                            direction=[float(dx[j]),float(-dy[j]*.45)])


def _exit_lift(actor, root, start, end, base, height):
    """The elbow and wrist of a visible sleeve may survive the trunk crop."""
    for tid in actor.get('source_person_ids',()):
        path = root/f'person-{int(tid)}-source-pose.npz'
        if not path.exists():
            continue
        with np.load(path,allow_pickle=False) as src:
            poses = src['keypoints'][start:end+1]
        for i,pose in enumerate(poses):
            for side,name in enumerate(('left','right')):
                elbow,wrist = pose[[7+side,9+side]]
                dx,dy = wrist[:2]-elbow[:2]
                if min(wrist[2],elbow[2])>.48 and dy<-.25*height and abs(dx)<-.48*dy:
                    return dict(peak=start+i+base,side=name,slope=float(dx/-dy))


def _edge_reach(actor, root, first, fps):
    """Read an outstretched arm from successive poses at a detector entrance."""
    for tid in actor.get('source_person_ids',()):
        path = root/f'person-{int(tid)}-source-pose.npz'
        if not path.exists():
            continue
        with np.load(path,allow_pickle=False) as src:
            poses = src['keypoints'][first:first+3]
        if len(poses)<3:
            continue
        for side,name in enumerate(('left','right')):
            chain = poses[:,[5+side,7+side,9+side]]
            if np.min(chain[:,:,2])<.51 or np.min(poses[:,11:13,2])<.46:
                continue
            segments = np.diff(chain[:,:,:2],axis=1)
            reach = np.sum(segments,axis=1)
            length = np.linalg.norm(poses[:,11:13,:2].mean(1)-poses[:,5:7,:2].mean(1),axis=1)
            if (not np.all(segments[:,:,0]*reach[0,0]>0) or
                    np.min(abs(reach[:,0]))<.61*np.max(length) or
                    np.max(abs(reach[:,1]))>.85*np.min(abs(reach[:,0]))):
                continue
            slopes = reach[:,1]/abs(reach[:,0])
            return dict(side=name, sign=int(np.sign(reach[0,0])), slope=float(slopes[0]),
                        change=float(np.clip((slopes[-1]-slopes[0])*.5*fps,-2.4,2.4)))


def collect(data, folder, cancel, retake=None):
    continuity = data.get('scene_continuity') or {}
    context = {str(r['shot']):r for r in (continuity.get('performance_candidates') or {}).get('shots',())}
    fps = data['fps']
    for shot in data.get('shots',()):
        sid = str(shot['id'])
        if retake is not None and sid!=str(retake):
            continue
        if not _travel(shot,context.get(sid,{}),fps):
            continue
        root = Path(folder)/f'shot-{int(sid):02d}'
        if not (root/'people.json').exists():
            continue
        info = json.loads((root/'people.json').read_bytes())
        if abs(info['fps']-fps)>.05 or abs(info['frames']-(shot['end']-shot['first']))>1:
            continue
        tracks = {str(t['id']):t for t in info['tracks']}
        rows = []
        candidates = []
        base = int(shot['first'])+1
        for actor in shot['actors']:
            cancel()
            if not actor.get('data') or actor.get('schematic'):
                continue
            with np.load(actor['data'],allow_pickle=False) as motion:
                ticks = motion['indices']
            first,last = int(ticks[0]),int(ticks[-1])
            points = _observe(actor,tracks,root,info,first,last)
            if points:
                ids = [str(v) for tid in actor.get('source_person_ids',())
                       for v in tracks.get(str(tid),{}).get('source_ids',[tid])]
                candidates.append(dict(actor=actor['id'],first=first+base,last=last+base,
                                       samples=points,source_ids=ids,source=actor,
                                       observed_ends=[t[-1]+base for t,_ in _ranges(points,fps)]))
        _source_edges(root,candidates,fps,cancel)
        for candidate in candidates:
            runs,bends = [],[]
            exits = candidate.get('exits',())
            for times, aims in _ranges(candidate['samples'],fps,exits):
                flexion = _duck(aims, fps)
                if flexion.any():
                    bends.extend([[f+base,round(float(v),4)] for f,v in zip(times,flexion) if v>.001])
                    aims[:,2] = _continuous_scale(aims[:,2],fps)
                runs.append([[t+base,*p] for t,p in zip(times,aims.round(5).tolist())])
            if runs:
                rows.append(dict(actor=candidate['actor'],first=candidate['first'],
                                 last=candidate['last'],runs=runs,bends=bends,
                                 observed_ends=candidate['observed_ends'],
                                 exits=[[a+base,b+base] for a,b in exits]))
                first = candidate['first']
                for stop in candidate['observed_ends']:
                    if stop+.5*fps<candidate['last']:
                        cue = _knee_evidence(candidate['source'],root,stop,base,fps)
                        if cue:
                            rows[-1].setdefault('knees',[]).append(cue)
                # Before a measured duck the full knee may still be visible.
                if bends:
                    cue=_lateral_lift(candidate['source'],root,first,candidate['last'],base,info['height'],fps)
                    if cue and not any(abs(cue['frame']-c['frame'])<.45*fps for c in rows[-1].get('knees',())):
                        rows[-1].setdefault('knees',[]).append(cue)
                if len(exits)==1:
                    lift = _exit_lift(candidate['source'],root,*exits[0],base,info['height'])
                    if lift:
                        rows[-1]['lift'] = lift
                if any(run[0][0]+.2*fps<first<=run[-1][0] for run in runs):
                    reach = _edge_reach(candidate['source'],root,first-base,fps)
                    if reach:
                        rows[-1]['reach'] = reach
        if rows:
            shot['travel_observations'] = rows


def _shirt_axis(images, run, stop):
    """Stable colour of the upper torso before loss, with brightness removed."""
    signatures = []
    for f,x,y,z in run:
        if f>stop or f not in images:
            continue
        im = images[f]
        h,w = im.shape[:2]
        patch = im[max(0,round(h*(y+.08*z))):round(h*(y+.33*z)),
                   max(0,round(w*x-.082*h*z)):round(w*x+.082*h*z)]
        if patch.size<90:
            continue
        pixels = patch.reshape(-1,3).astype(float)
        chroma = pixels-pixels.mean(axis=1)[:,None]
        strength = np.linalg.norm(chroma,axis=1)
        signatures.append(np.median(chroma[strength>=np.percentile(strength,80)],axis=0))
    if len(signatures)>=3:
        axis = np.median(signatures,axis=0)
        if np.linalg.norm(axis)>23:
            return axis/np.linalg.norm(axis)


def _heads(image, axis):
    """Head silhouettes against a lighter background. Require a matching
    patch below the head when the last sighting is too old to give a bearing.
    """
    import cv2
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    h,w = gray.shape
    marks = []
    for threshold in (12,18,26,38):
        stats = cv2.connectedComponentsWithStats(np.uint8(gray<threshold))[2]
        for a,b,u,v,area in stats[1:]:
            if not (.05*h<u<.14*h and .49*u<v<1.65*u and area>.5*u*v
                    and .11*h<b<.49*h and u<a<w-2*u):
                continue
            if np.median(gray[b-u//2:b,a:a+u])<threshold+12:
                continue
            x,y = (a+u*.5)/w,(b+min(u,v)*.55)/h
            if any(np.hypot(x-p,y-q)<.04 for p,q,_ in marks):
                continue
            if axis is not None:
                cloth = image[b+v:b+v+2*u,a-u:a+2*u].reshape(-1,3).astype(float)
                color = cloth-cloth.mean(axis=1)[:,None]
                dot = color@axis
                if np.count_nonzero((dot>5)&(dot>.80*np.linalg.norm(color,axis=1)))<.018*u*u:
                    continue
            marks.append((x,y,u/(h*.12)))
    return marks


def _motion_agrees(gray, points):
    """Require motion in a majority of adjacent bidirectional optical flows."""
    import cv2
    ticks = sorted(points)
    h,w = gray[ticks[0]].shape
    scale = np.array([w,h])
    if np.linalg.norm(np.subtract(points[ticks[0]][:2],points[ticks[-1]][:2])*scale)<.015*h:
        return False
    matches = 0
    for a,b in zip(ticks,ticks[1:]):
        x,y,z = points[a]
        center = np.array([x,y])*scale
        radius = .095*z*h
        sample = np.float32(center+np.mgrid[-1:1:5j,-1:1:5j].reshape(2,-1).T*radius)
        dest,ok,_ = cv2.calcOpticalFlowPyrLK(gray[a],gray[b],sample,None)
        back,valid,_ = cv2.calcOpticalFlowPyrLK(gray[b],gray[a],dest,None)
        keep = ((ok*valid).ravel()!=0)&(np.linalg.norm(back-sample,axis=1)<1.7)
        shift = points[b][:2]*scale-center
        if np.count_nonzero(keep&(np.linalg.norm(dest-sample-shift,axis=1)<.035*h))>=10:
            matches+=1
    return matches>.5*(len(ticks)-1)


def _reveals(images, bars, peers, run, stop, end, fps, cancel):
    import cv2
    x,y,z = next(row[1:] for row in run if row[0]==stop)
    axis = _shirt_axis(images,run,stop)
    paths = []
    for f,columns in bars.items():
        if not stop<f<end or f not in images or len(peers.get(f,()))!=1:
            continue
        cancel()
        close = f-stop<.72*fps
        if not close and axis is None:
            continue
        opponent = peers[f][0]
        for p,q,tall in _heads(images[f],None if close else axis):
            if not (.57*z<tall<1.6*z and abs(q-y)<.17 and abs(p-opponent)>.16):
                continue
            if close and abs(p-x)>.095:
                continue
            if not any(min(p,opponent)<c<max(p,opponent) or
                       close and abs(c-opponent)<.09 for c in columns):
                continue
            match = next((k for k in reversed(paths) if f-max(k) in (1,2) and
                          np.linalg.norm(np.subtract(k[max(k)][:2],[p,q]))<.068),None)
            if match is None:
                match = {}
                paths.append(match)
            match[f] = [p,q,tall]
    paths = [k for k in paths if len(k)>=max(4,round(.14*fps))]
    for points in paths:
        a,b=min(points),max(points)
        tail = round(.11*fps)
        if any(min(k)<=b+tail and max(k)>=a-tail for k in paths if k is not points):
            continue
        gray = {}
        clahe = cv2.createCLAHE(clipLimit=3.,tileGridSize=(5,4))
        for f in range(a,min(end,b+1+tail)):
            if f in images:
                gray[f] = clahe.apply(cv2.cvtColor(images[f],cv2.COLOR_BGR2GRAY))
        if not _motion_agrees(gray,points):
            continue
        size = float(np.median([r[2] for r in points.values()]))
        for v in points.values():
            v[2]=size
        for i,p in _follow(gray,b,points[b],1,tail).items():
            if np.linalg.norm(np.subtract(p[:2],points[b][:2]))>min(.085,.13*size):
                break
            points[i]=p
        for times,aims in _ranges(points,fps):
            yield [[f,*p] for f,p in zip(times,aims.round(5).tolist())]


def _edge_arrivals(cast, observations, fps):
    """Probe the crop only where another performer is already in close-up."""
    for actor, segments in cast.items():
        prev = 0
        for start,run,row in sorted(segments,key=lambda item:item[0]):
            f,x,y,z = run[0]
            if (f-prev > .28*fps and min(x,1.-x) < .18 and y < .22 and z > 1.6
                    and any(a != actor and scale > 1. for a,_,scale in observations.get(f,()))):
                yield run,max(prev+1,f-round(1.05*fps)),f,row
            prev = run[-1][0]


def _crop_entry(images, run, low, start, observed, fps):
    """Trace the onset of a dark near silhouette against a brighter border.

    Occupancy is a proxy for the exposed width only while the head is
    outside the crop. Ignore a perpetually dark wall or unchanging border.
    """
    import cv2
    _,x,y,z = run[0]
    side = 1 if x > .5 else -1
    samples = []
    for f in range(start,low-1,-1):
        if f not in images:
            return
        gray = cv2.cvtColor(images[f],cv2.COLOR_BGR2GRAY)
        h,w = gray.shape
        band = gray[:round(.37*h),::(-side)][:,:round(.125*w)]
        fill = float(np.mean(band < min(100.,.69*gray.mean())))
        if fill < .18:
            break
        samples.append((f,fill))
    else:
        return
    if len(samples) < 3 or samples[0][1] < .64 or samples[0][1]-samples[-1][1] < .36:
        return
    prefix = []
    limit = side*.215*z+(.5+.5*side)
    exposure = 0.
    for i,(f,fill) in enumerate(reversed(samples[1:])):
        age = i/(len(samples)-1)
        exposure = max(exposure,.33*age+.67*min(1.,max(0.,(fill-.18)/.78)))
        prefix.append([f,round(limit+(x-limit)*exposure,5),y,z])
    # If the whole near edge fills in before the first measured pose,
    # the shoulder, not just the hand, has entered. Converge to the edge
    # rather than holding a clipped, off-screen centre until detection.
    if observed > start and len(samples) > .35*fps and side*(x-.5) > .5:
        count = min(len(run),observed-start)
        for i,item in enumerate(prefix+run[:count]):
            fill = samples[-1-i][1] if i < len(samples) else samples[0][1]
            delta = np.clip((fill-.64)/.32,0.,1.)
            item[1] = round(float(item[1]+(.5+.5*side-x)*delta),5)
    run[:0] = prefix
    if observed > start:
        values = np.array([p[1] for p in run])
        for i,point in enumerate(run):
            if point[0] > observed+.25*fps:
                break
            point[1] = round(float(np.mean(values[max(0,i-2):i+3])),5)
    filled = next((f for f,fill in reversed(samples) if fill > .80),start)
    return [prefix[0][0],filled,start,-side]


def _crossing(images,bars,peers,run,following,until,fps,cancel):
    """Join two moving head silhouettes across a measured foreground post.

    Use only when an existing actor is expected on the far side. An isolated
    dark blob or a background valve without consistent flow is insufficient.
    """
    import cv2
    end,x,y,z = following[0]
    size = run[-1][3]
    if until <= end or min(x,1.-x) > .18 or size > 1. or not .55*size < z < 1.85*size:
        return
    direction = 1 if x > .5 else -1
    paths = []
    gray = {}
    for f in range(max(run[-1][0]+1,end-round(1.35*fps)),min(until,end+round(.25*fps))):
        if f not in images or len(peers.get(f,())) != 1:
            continue
        cancel()
        gray[f] = cv2.cvtColor(images[f],cv2.COLOR_BGR2GRAY)
        for p,q,r in _heads(images[f],None):
            if not (.66*size < r < 1.32*size and abs(q-y) < .16 and abs(peers[f][0]-p) > .13):
                continue
            candidates = []
            for path in paths:
                a = max(path)
                if not 0 < f-a <= 2:
                    continue
                u,v,w = path[a]
                if -.025 < (p-u)*direction < .12 and abs(v-q) < .09 and abs(r-w) < .21:
                    candidates.append((abs(u-p)+abs(v-q)+.18*abs(r-w),path))
            if candidates:
                segment = min(candidates,key=lambda item:item[0])[1]
            else:
                segment = {}
                paths.append(segment)
            segment[f] = [p,q,r]
    legs = [k for k in paths if len(k) >= max(4,.16*fps) and
          direction*(k[max(k)][0]-k[min(k)][0]) > .07 and _motion_agrees(gray,k)]
    possible = []
    for first in legs:
        a,b = min(first),max(first)
        if (x-first[a][0])*direction < .65 or min(first[a][0],1-first[a][0]) > .16:
            continue
        for last in legs:
            c,d = min(last),max(last)
            if not (1 < c-b <= .5*fps and abs(last[d][0]-x) < .26 and d >= end-.15*fps):
                continue
            if not .02 < direction*(last[c][0]-first[b][0]) < .4:
                continue
            if any(min(last[c][0],first[b][0]) < post < max(last[c][0],first[b][0])
                   for j in range(b,c+1) for post in bars.get(j,())):
                possible.append((first,last))
    if len(possible) != 1:
        return
    a,b = possible[0]
    marks = {**a,**b}
    start = min(marks)
    _,u,v = marks[start]
    scale = float(np.median([p[2] for p in marks.values()]))
    for m in marks.values():
        m[2] = scale
    # Start with the leading arm crossing the frame boundary. Blend the
    # departure to the next observed approach, keeping all detector keys.
    edge = .5-direction*(.5+.22*scale)
    first = max(run[-1][0]+1,start-round(.28*fps))
    marks[first] = [edge,u,scale]
    resume = min(until,max(marks)+round(.32*fps))
    if resume <= max(marks):
        return
    tail = [s for s in following if s[0] >= resume]
    if not tail:
        return
    marks[tail[0][0]] = tail[0][1:]
    rows = list(_ranges(marks,fps))
    if len(rows) == 1:
        times,aims = rows[0]
        following[:] = [[f,*p] for f,p in zip(times[:-1],aims[:-1].round(5).tolist())]+tail
        return first,tail[0][0]


def _behind_peer(images,run,peers,fps):
    """Follow a receding subject until covered by an approaching foreground body."""
    end,x,y,z = run[-1]
    if len(run) < max(2,.5*fps) or z > .9 or len(peers.get(end,())) != 1:
        return
    neighbor,scale = peers[end][0]
    delta = neighbor-x
    slope = x-run[-max(2,round(.27*fps))][1]
    if not (scale > 1.45*z and .04 < abs(delta) < .19 and delta*slope > .004):
        return
    known = []
    for f in range(end+1,end+1+round(.27*fps)):
        if f not in images:
            break
        nearby = [(p,q)for p,q,r in _heads(images[f],None)
                if abs(p-x) < .09 and abs(q-y) < .16 and .65*z < r < 1.35*z]
        if len(nearby) == 1:
            known.append((f,*nearby[0]))
    if len(known) < 2:
        return
    stop = known[-1][0]+round(.15*fps)
    if len(peers.get(stop,())) != 1:
        return
    target = peers[stop][0][0]
    if (target-x)*delta <= 0 or abs(target-x) > .23:
        return
    ft,fx,fy = np.array([(end,x,y),*known,(stop,target,known[-1][2])]).T
    for f in range(end+1,stop+1):
        run.append([f,round(float(np.interp(f,ft,fx)),5),round(float(np.interp(f,ft,fy)),5),z])
    return [end,stop]


def _post_cover(path,bars,images,fps):
    """End a brief reveal behind the nearer measured occluder."""
    if path[-1][0]-path[0][0] > .45*fps:
        return
    for direction in (-1,1):
        f,x,y,z = path[0 if direction < 0 else -1]
        if not bars.get(f):
            continue
        post = min(bars[f],key=lambda p:abs(p-x))
        if not .065 < abs(post-x) < .23:
            continue
        length = max(1,round(.27*fps))
        edge = f+direction*length
        if not bars.get(edge) or f not in images:
            continue
        dest = min(bars[edge],key=lambda p:abs(p-post))
        if abs(dest-post) > .13:
            continue
        patch = images[f]
        h,w = patch.shape[:2]
        base = patch[round((y+.45*z)*h):round((y+.9*z)*h),max(0,round((x-.05)*w)):round((x+.05)*w)]
        if not base.size or np.mean(base) > 45:
            continue
        for i in range(1,length+1):
            s = i/length
            p = round(x+(dest-x)*s*s*(3.-2*s),5)
            point = [f+direction*i,p,y,z]
            if direction > 0:
                path.append(point)
            else:
                path.insert(0,point)


def _torso_exit(images, run, axis, neighbors, fps):
    """A final dark edge is often a sleeve. Follow the moving shirt behind it."""
    import cv2
    f, x, y, z = run[-1]
    cover = [p for p,scale in neighbors.get(f,()) if scale > 2.*z and abs(p-x) < .31]
    if axis is None or len(cover) != 1:
        return
    target = cover[0]
    points = []
    for i,(tick,u,v,size) in enumerate(run):
        if tick not in images or tick < f-.40*fps:
            continue
        image = images[tick]
        h,w = image.shape[:2]
        patch = image[max(0,round((v+.02*size)*h)):round((v+.48*size)*h)]
        if not patch.size:
            continue
        chroma = patch.astype(np.float32)
        chroma -= chroma.mean(axis=2,keepdims=True)
        dot = chroma @ axis
        mask = np.uint8((dot > 18.) & (dot > .84*np.linalg.norm(chroma,axis=2)))
        components = cv2.connectedComponentsWithStats(mask)[2][1:]
        marks = [(area,(a+.5*b)/w) for a,_,b,_,area in components
                 if area > .006*(h*size)**2 and abs((a+.5*b)/w-u) < .13]
        if marks:
            points.append((i,*max(marks)))
    if len(points) < max(5,.2*fps) or points[-1][0] != len(run)-2:
        return
    ticks, areas, positions = np.asarray(points).T
    movement = positions[-1]-positions[0]
    if (np.max(np.diff(ticks)) > 2 or movement*(target-x) < .015
            or areas[-1] > .55*areas[0] or abs(positions[-1]-target) > .18
            or np.max(abs(np.diff(positions))) > .075):
        return
    # Preserve the head/torso offset from the unoccluded exposures.
    offset = np.median([run[i][1]-p for i,_,p in points[:3]])
    for i,_,p in points:
        run[i][1] = round(float(.72*(p+offset)+.28*run[i][1]),5)
    speed = float(np.median(np.diff(positions)/np.diff(ticks)))
    run[-1][1] = round(float(positions[-1]+offset+speed),5)


def _pass_post(run, bars, fps):
    """Redistribute a late head-track snap within the passage of a post."""
    length = max(2,round(.13*fps))
    for i in range(length,len(run)-1):
        f,x,y,z = run[i]
        old = run[i-1][1]
        change = x-old
        if not .065 < abs(change) < .16 or abs(x-run[i+1][1]) > .03 or z > 1.3:
            continue
        if not bars.get(f-1) or not bars.get(f):
            continue
        front = min(bars[f-1],key=lambda p:abs(p-old))
        after = min(bars[f],key=lambda p:abs(p-front))
        start = run[i-length][1]
        if (abs(old-front) > .14 or abs(x-after) < .18 or (after-front)*change >= 0
                or (x-start)*change <= 0 or abs(x-start) > .2):
            continue
        for k in range(1,length):
            run[i-length+k][1] = round(start+(x-start)*k/length,5)


def _through_gap(run, path, bars, fps):
    """Maintain a short continuous path into, and back out of, a measured post."""
    f,x,y,z = run[-1]
    g,u,v,h = path[0]
    if not 1 < g-f <= .25*fps or abs(x-u) > .11 or abs(h-z) > .16:
        return
    if not all(any(abs(x-c) < .12 for c in bars.get(j,())) for j in range(f,g)):
        return
    path[:0] = [[j,*[round(a+(b-a)*(j-f)/(g-f),5) for a,b in ((x,u),(y,v),(z,h))]]
                for j in range(f+1,g)]
    f,x,y,z = path[-1]
    end = f+round(.14*fps)
    if not (any(abs(x-c) < .12 for c in bars.get(f,())) and
            any(abs(x-c) < .09 for c in bars.get(end,()))):
        return
    for j in range(f+1,end+1):
        cover = min(bars.get(j,[x]),key=lambda p:abs(x-p))
        path.append([j,round(float(x+.58*np.clip(cover-x,-.07,.07)),5),y,z])


def _occluded_routes(shot, cap, fps, cancel):
    """A passing column may briefly uncover a previously tracked cast member.
    Work only within gaps bracketed by detections of that same identity.
    """
    import cv2
    cast, observations, bars = {},{},{}
    for row in shot.get('travel_observations',()):
        for run in row['runs']:
            cast.setdefault(row['actor'],[]).append((run[0][0],run,row))
            for f,x,y,z in run:
                observations.setdefault(f,[]).append((row['actor'],x,z))
    for rec in shot.get('industrial_set',()):
        if rec['kind'] != 'riser':
            continue
        t,x,_ = np.array(rec['observations']).T
        for f in range(*rec['frames']):
            bars.setdefault(f,[]).append(float(np.interp(f,t,x)))
    if not bars or len(cast) < 2:
        return
    bars = dict(sorted(bars.items()))
    jobs, needed = [],set()
    crops = list(_edge_arrivals(cast,observations,fps))
    for run,low,start,row in crops:
        needed.update(range(max(int(shot["first"])+1,low),start+1))
    tails = []
    for row in shot['travel_observations']:
        for prior, run in zip(row['runs'], row['runs'][1:]):
            last, x, _, z = run[-1]
            if (run[0][0] <= row['last'] or not prior[0][0] <= row['last'] <= prior[-1][0]
                    or not any(a != row['actor'] and scale > 2.*z and abs(p-x) < .31
                               for a,p,scale in observations.get(last,()))):
                continue
            needed.update(range(max(prior[0][0],row['last']-round(.5*fps)), row['last']+1, 2))
            needed.update(range(max(run[0][0],last-round(.40*fps)),last+1))
            tails.append((row,prior,run))
    for actor,segments in cast.items():
        segments.sort(key=lambda q:q[0])
        for (_,run,row),(end,following,next_row) in zip(segments,segments[1:]):
            if end-run[-1][0] < .7*fps or len(run) < .52*fps:
                continue
            stop = max((i for i in row.get('observed_ends',()) if run[0][0] <= i <= run[-1][0]),default=None)
            if stop is None or run[-1][0]-stop > 2*fps or end-stop > 8*fps:
                continue
            ticks = [i for i in bars if stop < i < end]
            if len(ticks) < .3*fps:
                continue
            needed.update(range(max(run[0][0],stop-round(.5*fps)),stop+1,3))
            needed.update(ticks)
            needed.update(range(run[-1][0]+1,min(end,run[-1][0]+1+round(.27*fps))))
            needed.update(range(max(run[-1][0]+1,end-round(1.35*fps)),
                                min(next_row['first'],end+round(.25*fps))))
            jobs.append((actor,run,row,stop,end,following,next_row))
    if not needed:
        return
    images = {}
    cap.set(1,min(needed)-1)
    for f in range(min(needed),max(needed)+1):
        cancel()
        if not cap.grab():
            break
        if f in needed:
            ok,im = cap.retrieve()
            if ok:
                h,w = im.shape[:2]
                images[f] = cv2.resize(im,(480,round(480*h/w)),interpolation=cv2.INTER_AREA)
    for run,low,start,row in crops:
        arrival = _crop_entry(images,run,low,start,row["first"],fps)
        if arrival:
            row.setdefault('arrivals',[]).append(arrival)
    for row in shot['travel_observations']:
        for run in row['runs']:
            _pass_post(run,bars,fps)
    for row,prior,run in tails:
        neighbors = {f:[(x,z) for a,x,z in obs if a != row['actor']] for f,obs in observations.items()}
        _torso_exit(images,run,_shirt_axis(images,prior,row['last']),neighbors,fps)
    for actor,run,row,stop,end,following,next_row in jobs:
        neighbors = {f:[(x,z) for a,x,z in obs if a != actor] for f,obs in observations.items()}
        peers = {f:[x for x,_ in obs] for f,obs in neighbors.items()}
        crossing = _crossing(images,bars,peers,run,following,next_row['first'],fps,cancel)
        if crossing:
            next_row.setdefault('crossings',[]).append(list(crossing))
            end = crossing[0]
        paths = list(_reveals(images,bars,peers,run,stop,end,fps,cancel))
        for i,path in enumerate(paths):
            if path[0][0] <= run[-1][0]+1:
                # Trim the unsupported patch extension as it begins to
                # follow the passing foreground object. Keep all detections.
                cut = next((i for i,(f,x,y,z) in enumerate(run) if f > stop and
                            (f >= path[0][0]-1 or abs(x-path[0][1]) > .06)),len(run))
                del run[cut:]
            row.setdefault('reveals',[]).append([path[0][0],path[-1][0]])
            # Do not grow a padded reveal into another confirmed sighting.
            prev = paths[i-1][-1][0] if i else run[-1][0]
            following_start = paths[i+1][0][0] if i+1 < len(paths) else end
            if path[0][0]-prev > .6*fps and following_start-path[-1][0] > .6*fps:
                cover = _behind_peer(images,run,neighbors,fps) if i == 0 else None
                if cover:
                    row.setdefault('occlusions',[]).append(cover)
                _post_cover(path,bars,images,fps)
            elif i == 0 and following_start-path[-1][0] > .6*fps:
                _through_gap(run,path,bars,fps)
            row['runs'].append(path)
        row['runs'].sort(key=lambda r:r[0][0])


def _interrupt(rig, first, last):
    from .previs_stage_scene import _curves
    for obj in (rig,*rig.children_recursive):
        for c in _curves(obj):
            if c.data_path not in ('hide_render','hide_viewport'):
                continue
            boundary = [(f,c.evaluate(f)) for f in (first-1,last+1)]
            for key in reversed(list(c.keyframe_points)):
                if first<=key.co.x<=last:
                    c.keyframe_points.remove(key,fast=True)
            for f,v in (boundary[0],(first,1.),boundary[1]):
                p = c.keyframe_points.insert(float(f),float(v),options={'FAST'})
                p.interpolation = 'CONSTANT'
            c.update()


def _key(obj, rows, eps):
    from .previs_stage_scene import _curves,_simple_keys
    if len(rows)<2:
        return
    first,last = rows[0][0], rows[-1][0]
    for curve in _curves(obj):
        if curve.data_path=='location':
            for k in reversed(list(curve.keyframe_points)):
                if first<=k.co.x<=last:
                    curve.keyframe_points.remove(k,fast=True)
            curve.update()
    for index in _simple_keys(rows,eps):
        frame,*pos = rows[index]
        obj.location = pos
        obj.keyframe_insert('location',frame=frame,group='跟拍站位')
    for curve in _curves(obj):
        if curve.data_path=='location':
            for k in curve.keyframe_points:
                if first<=k.co.x<=last:
                    k.interpolation = 'LINEAR'


def _leading_arm(scene,camera,rig,row,fps):
    """Guide a reaching silhouette only before a cropped actor's first pose."""
    from mathutils import Vector
    for begin,full,start,sign in row.get('arrivals',()):
        stop = row['first']
        if start >= stop or full-begin < .1*fps or stop-start > .48*fps or row.get("reach"):
            continue
        scene.frame_set(stop)
        right = camera.matrix_world.to_quaternion() @ Vector((float(sign),0.,0.))
        sides = []
        for side in ('left','right'):
            arm = rig.pose.bones.get(side+'_upper_arm')
            hand = rig.pose.bones.get(side+'_forearm')
            if arm and hand:
                extent = (rig.matrix_world.to_3x3()@(hand.tail-arm.head)).dot(right)
                sides.append((extent,side))
        if not sides or max(sides)[0] < .28:
            continue
        lead = max(sides)[1]
        keys = []
        finish = min(row['last'],stop+round(.26*fps))
        for f in range(begin,finish+1):
            reach = np.clip((f-full+.11*fps)/(.28*fps),0.,1.)
            fold = reach*reach*(3.-2.*reach)
            weight = np.clip((finish-f)/(.26*fps),0.,1.)
            guard = np.clip((f-start+.24*fps)/(.31*fps),0.,1.)
            vectors = [(sign*(1.-.55*guard),.45-.78*fold,-.24-.35*guard),
                     (sign*(1.-.79*fold),.28+.13*fold-guard*.02,-.12+.18*fold+.56*guard)]
            keys.append((f,weight,vectors))
        _guide_limb(scene,camera,rig,lead,('_upper_arm','_forearm'),keys)


def _smooth_separation(distances, penalties, fps):
    """Choose clearances jointly. Avoid jumping to the other side of a partner."""
    change = np.subtract.outer(distances, distances)
    transition = (change * fps / 6.) ** 2
    travel = distances ** 2
    cost = penalties[0] + 2. * travel
    previous = []
    for frame_cost in penalties[1:]:
        paths = cost[:, None] + transition
        previous.append(np.argmin(paths, axis=0))
        cost = paths.min(axis=0) + frame_cost + travel
    sequence = [int(np.argmin(cost + travel))]
    for back in reversed(previous):
        sequence.append(back[sequence[-1]])
    return distances[sequence[::-1]]


def _space_closeups(scene, camera, bindings, bodies, shifts, fps):
    """Find continuous clear sightline offsets on the posed meshes.

    The near performer moves very little because a change of the same
    distance would have a larger effect on apparent size. Neither performer
    moves vertically. A small margin protects subsequent key reduction.
    """
    import bpy
    from mathutils.bvhtree import BVHTree
    from .previs_stage_scene import _head
    from mathutils import Vector
    ticks = {f for _, row in bindings for begin, _, end, _ in row.get('arrivals', ())
             for f in range(begin, end + round(1.1*fps))}
    if not ticks:
        return
    active = {}
    for rig, row in bindings:
        if rig in shifts:
            for run in row['runs']:
                for f,x,y,z in run:
                    if f in ticks and z > 1.:
                        active.setdefault(f, []).append((rig,x))

    def surface(rig, graph):
        vertices, faces = [], []
        for skin in bodies[rig]:
            obj = skin.evaluated_get(graph)
            offset = len(vertices)
            vertices.extend(obj.matrix_world @ v.co for v in obj.data.vertices)
            faces.extend([i+offset for i in p.vertices] for p in obj.data.polygons)
        ray = _head(rig) - camera.matrix_world.translation
        ray.z = 0.
        return vertices, faces, ray.normalized()

    distances = np.linspace(-.60, .60, 31)
    groups = []
    for f, pair in sorted(active.items()):
        if len(pair) != 2 or abs(pair[0][1]-pair[1][1]) > 1.:
            continue
        rigs = tuple(rig for rig, _ in pair)
        if not groups or groups[-1][0] != rigs or groups[-1][1][-1][0]+1 != f:
            groups.append((rigs, []))
        scene.frame_set(f)
        graph = bpy.context.evaluated_depsgraph_get()
        a, faces, left = surface(rigs[0], graph)
        b, other, right = surface(rigs[1], graph)
        # Keep the solve bounded even when a custom mesh accidentally
        # carries a reference tag. It must not be shifted by a white-model fit.
        if not a or not b or len(a)+len(b)>12000:
            if not groups[-1][1]:
                groups.pop()
            continue
        fixed = BVHTree.FromPolygons(b, other, epsilon=.005)
        penalties = []
        for d in distances:
            delta = left*float(d*(.18 if d<0 else .82)) + right*float(d*(.82 if d<0 else .18))
            moved = BVHTree.FromPolygons([v+delta for v in a], faces, epsilon=.005)
            cost = min(len(moved.overlap(fixed)), 500)
            penalties.append(100. * cost)
        groups[-1][1].append((f, left, right, penalties))
    positions = {rig: {p[0]:p for p in rows} for rig,rows in shifts.items()}
    changed = set()
    for rigs, frames in groups:
        offsets = _smooth_separation(distances, [row[3] for row in frames], fps)
        for (f, left, right, _), d in zip(frames, offsets):
            if abs(d) < .001:
                continue
            for rig, ray, amount in ((rigs[0], left, d), (rigs[1], right, -d)):
                row = positions[rig].get(f)
                if row is not None:
                    row[1:] = list(Vector(row[1:]) + ray * float(amount*(.18 if amount<0 else .82)))
                    changed.add(rig)
    for rig in changed:
        _key(rig, shifts[rig], .003)


def _solve(scene, data, shot, camera, bindings, floor):
    import bpy
    from .previs_stage_scene import _head,_ray,_pixel_focal,_visible
    from .previs_prop_scene import _skins
    height, width = data['height'], data['width']
    times, bodies, gaps, folds = {},{},[],{}
    for rig, row in bindings:
        bodies[rig] = _skins(rig)
        if not bodies[rig]:
            continue
        # A cast identity may own several disjoint rigs. Extend only
        # the one whose source segment supplied the matching observation.
        if row['runs'][0][0][0]<row['first'] or row['runs'][-1][-1][0]>row['last']:
            _visible(rig,row['runs'][0][0][0],row['runs'][-1][-1][0])
            _carry_stride(scene,rig,row,data['fps'])
            _turn_away(scene,camera,rig,row,data['fps'])
            if row.get('reach'):
                _edge_arm(scene,camera,rig,row,data['fps'])
        _leading_arm(scene,camera,rig,row,data['fps'])
        for cue in row.get('knees',()):
            _raised_knee(scene,camera,rig,cue,data['fps'])
        for first,last in row.get('exits',()):
            _guard_exit(scene,camera,rig,first,last,row.get('lift'))
        _bend(scene,rig,row.get('bends',()))
        folds[rig] = dict(row.get('bends',()))
        for run in row['runs']:
            for f,x,y,size in run:
                times.setdefault(f,[]).append((rig,x,y,size))
        for a,b in zip(row['runs'],row['runs'][1:]):
            if b[0][0]>a[-1][0]+1:
                gaps.append((rig,a[-1][0]+1,b[0][0]-1))
    _fit_pitch(scene,camera,times,width,height,floor,data['fps'])
    # Cache the original evaluated geometry before writing any keys.
    observed = {}
    for frame, entries in sorted(times.items()):
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        focal = _pixel_focal(scene,camera,width)
        for rig,x,y,size in entries:
            if rig.hide_render:
                continue
            skins = [o.evaluated_get(graph) for o in bodies[rig] if not o.hide_render]
            if not skins:
                continue
            bottom = min((o.matrix_world@v.co).z for o in skins for v in o.data.vertices)
            head = _head(rig)
            span = head.z-bottom
            if not .6<span<2.8:
                continue
            upright = span+folds[rig].get(frame,0.)*.45
            dist = np.clip(focal*(upright+.12)/(size*height),.72,25.)
            ray = _ray(scene,camera,x,y)
            eye = floor+span-dist*ray.z
            observed.setdefault(frame,[]).append((rig,head,ray,dist,span,eye,rig.location.copy(),camera.matrix_world.translation.copy(),camera.delta_location.copy()))
    if len(observed)<4:
        return
    ticks = sorted(observed)
    levels = []
    # Reduce the influence of a near performer entering or leaving the
    # crop, so the entire distant cast does not leap on the same exposure.
    visible = {rig:set() for rig in bodies}
    for frame,rows in observed.items():
        for r in rows:
            visible[r[0]].add(frame)
    edge = max(2,round(data['fps']*.35))
    for frame in ticks:
        rows = observed[frame]
        weights = []
        for r in rows:
            at_edge = min((i for i in range(1,edge+1) if (frame-i not in visible[r[0]]
                                                            or frame+i not in visible[r[0]])),default=edge)
            weights.append((at_edge/edge)**2/r[3])
        levels.append(np.clip(np.average([r[5] for r in rows],weights=weights),floor+.45,floor+2.7))
    cams, shifts = [],{}
    for i,frame in enumerate(ticks):
        rows = observed[frame]
        pos = rows[0][-2].copy()
        nearby = np.arange(max(0,i-edge),min(i+edge+1,len(ticks)))
        offsets = np.take(ticks,nearby)-frame
        window = np.exp(-.5*(offsets/(.41*edge))**2)
        pos.z = float(np.average(np.take(levels,nearby),weights=window))
        cams.append([frame,*(pos-rows[0][-1])])
        for rig,head,ray,dist,span,_,base,_,_ in rows:
            if abs(ray.z)>.07:
                plane = (floor+span-pos.z)/ray.z
                if plane>0:
                    # A soft bound instead of an all-or-nothing offset.
                    dist += .18*np.clip(plane-dist,-.24*dist,.24*dist)
            target = pos+float(dist)*ray
            target.z = floor+span
            shifts.setdefault(rig,[]).append([frame,*(base+target-head)])
    for rig,first,last in gaps:
        if rig in shifts:
            _interrupt(rig,first,last)
    _key(camera,cams,.007)
    for rig,rows in shifts.items():
        _key(rig,rows,.0035)
        rig['octap_travel_floor'] = float(floor)
    _space_closeups(scene,camera,bindings,bodies,shifts,data['fps'])
    return dict(actors=len(shifts),observed=len(ticks),interruptions=[[a,b]for _,a,b in gaps])


def install(scene, data, retake=None):
    from .previs_prop_scene import _camera,_locked
    from .previs_stage_scene import _curves,_ground
    saved, sub = scene.frame_current, scene.frame_subframe
    changes = {}
    try:
        for shot in data.get('shots',()):
            sid = str(shot['id'])
            if not shot.get('travel_observations') or (retake is not None and str(retake)!=sid):
                continue
            scene.frame_set(shot['first']+1)
            try:
                cam = _camera(scene,shot)
            except ValueError:
                continue
            if cam.parent or _locked(cam) or cam.get('octap_travel_solve'):
                continue
            _,deck = _ground(scene,sid)
            if deck is None:
                continue
            rigs = [o for o in scene.objects if o.type=='ARMATURE' and not o.parent and
                    str(o.get('octap_previs_shot_id'))==sid and o.get('octap_block_preset')=='REFERENCE']
            if any(_locked(o) or o.get('octap_custom_character') for o in rigs):
                continue
            bindings = []
            for row in shot['travel_observations']:
                mid = (row['first']+row['last'])//2
                matches = [o for o in rigs if str(o.get('octap_previs_actor'))==str(row['actor'])
                           and all(c.evaluate(mid)<.5 for c in _curves(o) if c.data_path=='hide_render')]
                if len(matches)==1:
                    bindings.append((matches[0],row))
            if bindings:
                _level(scene,shot,cam)
            result = _solve(scene,data,shot,cam,bindings,deck)
            if result:
                changes[sid] = result
                cam['octap_travel_solve'] = True
    finally:
        scene.frame_set(saved,subframe=sub)
    return changes


def _overlap(a,b):
    a,b = np.asarray(a),np.asarray(b)
    return np.maximum(0.,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()/max(
        1.,min(np.prod(a[2:]-a[:2]),np.prod(b[2:]-b[:2])))


def _lead_in(cap, run, limit, width, height, cancel):
    """Trace the core of a short detection back through blur, never past a cut."""
    import cv2
    first = run['first']
    if not cap.isOpened() or first<=limit:
        return {}
    frames = []
    cap.set(1,int(limit))
    for i in range(limit,first+1):
        cancel()
        ok,image = cap.read()
        if not ok:
            return {}
        frames.append(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
    box = np.array(run['boxes'][0],float)
    scale = np.tile([width,height],2)
    centers = {}
    for j in range(len(frames)-1,0,-1):
        a,b = frames[j],frames[j-1]
        w,h = box[2:]-box[:2]
        if w<.055*width or h<.25*height:
            break
        # Use the inside of the person. Points near the outline move with
        # the background when the actor passes a column or the frame edge.
        x,y,X,Y = np.clip(box+[.18*w,.12*h,-.18*w,-.24*h],0,scale).astype(int)
        mask = np.zeros_like(a)
        mask[y:Y,x:X] = 255
        points = cv2.goodFeaturesToTrack(a,85,.006,4,mask=mask)
        if points is None or len(points)<10:
            break
        target,valid,_ = cv2.calcOpticalFlowPyrLK(a,b,points,None)
        back,ok,_ = cv2.calcOpticalFlowPyrLK(b,a,target,None)
        keep = ((valid*ok).ravel()!=0)&(np.linalg.norm((back-points).reshape(-1,2),axis=1)<1.8)
        if keep.sum()<max(8,.52*len(keep)):
            break
        shifts = (target-points).reshape(-1,2)[keep]
        step = np.median(shifts,axis=0)
        consistent = np.linalg.norm(shifts-step,axis=1)<max(4,.06*w)
        if consistent.mean()<.53 or np.linalg.norm(step)>max(.55*w,.085*width):
            break
        box += np.tile(step,2)
        clipped = np.clip(box,0,scale)
        if np.prod(clipped[2:]-clipped[:2])<.55*w*h:
            break
        centers[limit+j-1] = clipped.tolist()
    return centers


def recover_fragments(video, people, history, width, height, fps, cancel):
    """Promote short, independently confirmed observations *before* pose
    inference. Never interpolate the body through a long offscreen interval.
    """
    import cv2
    if __package__:
        from .person_tracking import visible_runs
    else:
        from person_tracking import visible_runs
    if len(people)<2 or len(history)<fps*4 or any(v.get('role_type') for v in people):
        return []
    cast = {str(x):p for p in people for x in p.get('source_ids',[p['id']])}
    used = {}
    for p in people:
        for run in p['runs']:
            for t,bb in enumerate(run['boxes'],run['first']):
                used.setdefault(t,[]).append(bb)
    candidates = {}
    for t,rows in enumerate(history):
        for item in rows:
            box,tid = item['box'],str(item['id'])
            owner = cast.get(tid)
            if owner and any(r['first']<=t<r['end'] for r in owner['runs']):
                continue
            if box[3]-box[1]<.27*height or box[2]-box[0]<.052*width:
                continue
            if max((_overlap(box,b) for b in used.get(t,())),default=0.)>.85:
                continue
            candidates.setdefault(tid,{})[t] = item
    evidence = []
    cap = cv2.VideoCapture(str(video))
    try:
        for tid,seen in candidates.items():
            owner = cast.get(tid)
            for run in visible_runs({i:v['box'] for i,v in seen.items()},max_gap=3,min_frames=5):
                lo,hi = run['first'],run['end']
                conf = [seen[t]['confidence'] for t in range(lo,hi) if t in seen]
                if len(conf)<5 or len(conf)<.58*(hi-lo):
                    continue
                recipient = owner
                # A low-confidence fragment can precede a new detector ID
                # immediately after a pass behind an obstacle.
                if not recipient and sum(v>=.5 for v in conf)>=2:
                    nearby = []
                    for p in people:
                        start = p['runs'][0]
                        a = np.array(run['boxes'][-1])
                        b = np.array(start['boxes'][0])
                        if (0<=start['first']-hi<=.33*fps and _overlap(a,b)>.51
                                and np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])*.5)<.18*width):
                            nearby.append(p)
                    if len(nearby)==1:
                        recipient = nearby[0]
                if recipient:
                    if sum(v>=.5 for v in conf)<2 or any(lo<r['end'] and hi>r['first'] for r in recipient['runs']):
                        continue
                    if min(min(abs(lo-r['end']),abs(hi-r['first'])) for r in recipient['runs'])>fps:
                        continue
                elif len(conf)<.26*fps or np.median(conf)<.65 or np.mean(
                        [t in used for t in range(lo,hi)])<.55:
                    continue
                earlier = [r['end'] for r in recipient['runs'] if r['end']<=lo] if recipient else []
                limit = max([0,lo-round(fps*(.20 if recipient else .95)),*earlier])
                prefix = _lead_in(cap,run,limit,width,height,cancel)
                boxes = {t:seen[t]['box'] for t in seen if lo<=t<hi}
                boxes.update(prefix)
                if not recipient:
                    if len(boxes)<round(fps*.4):
                        continue
                    recipient = dict(id=tid,source_ids=[tid],runs=[])
                    people.append(recipient)
                    cast[tid] = recipient
                origins = recipient.setdefault('source_ids',[str(recipient['id'])])
                if tid not in set(map(str,origins)):
                    origins.append(tid)
                joined = []
                # Preserve all source labels and boxes of long runs.
                # Flow frames have a checked forward/backward correspondence
                # in the decoded source. Preserve their provenance separately
                # from the linearly interpolated holes between detections.
                ticks = set(boxes)
                for t,bb in prefix.items():
                    if not any(str(r['id'])==tid for r in history[t]):
                        history[t].append(dict(id=int(tid),box=bb,confidence=float(min(conf)),
                                               recovery='verified_optical_flow'))
                for other in recipient['runs']:
                    if other['first']-hi>.34*fps or min(boxes)-other['end']>.34*fps:
                        joined.append(other)
                        continue
                    for i,bb in enumerate(other['boxes'],other['first']):
                        boxes[i] = bb
                        if not other.get('observed') or other['observed'][i-other['first']]:
                            ticks.add(i)
                for block in visible_runs(boxes,max_gap=round(.34*fps),min_frames=4):
                    block['observed'] = [i in ticks for i in range(block['first'],block['end'])]
                    joined.append(block)
                recipient['runs'] = sorted(joined,key=lambda v:v['first'])
                recipient.update(first=min(o['first'] for o in joined),end=max(o['end'] for o in joined),
                                 observed_frames=sum(sum(o['observed']) for o in joined))
                evidence.append(dict(source=tid,first=lo,end=hi,confirmed=len(conf),flow=len(prefix)))
    finally:
        cap.release()
    return evidence


def _verticals(gray):
    """Roll from background verticals distributed across the image."""
    import cv2
    h,w = gray.shape
    edges = cv2.Canny(gray,42,110)
    lines = cv2.HoughLinesP(edges,1,np.pi/360,threshold=max(20,int(h*.105)),
                            minLineLength=round(h*.21),maxLineGap=round(h*.026))
    if lines is None:
        return
    x,y,X,Y = lines[:,0].astype(float).T
    keep = abs(X-x)<.46*abs(Y-y)
    if keep.sum()<4:
        return
    slopes = np.arctan((x[keep]-X[keep])/(Y[keep]-y[keep]))
    centers = (x[keep]+X[keep])*.5
    near = abs(slopes-np.median(slopes))<.09
    if near.sum()>=3 and np.ptp(centers[near])>.2*w:
        return float(np.median(slopes[near]))


def _level(scene, shot, camera):
    import math
    from mathutils import Quaternion
    from .previs_stage_scene import _curves
    measurements = shot.get('travel_verticals')
    if not measurements or camera.rotation_mode!='QUATERNION' or camera.constraints:
        return
    ticks,angles = np.array(measurements).T
    if len(ticks)<6 or np.ptp(ticks)<.38*(shot['end']-shot['first']):
        return
    original = []
    for f in range(shot['first']+1,shot['end']+1):
        scene.frame_set(f)
        axis = camera.matrix_world[2]
        current = math.atan2(axis[0],axis[1])
        expected = np.interp(f,ticks,angles)
        original.append((f,current,expected,camera.rotation_quaternion.copy()))
    error = np.array([expected-current for _,current,expected,_ in original])
    if np.percentile(abs(error),80)<.085 or np.max(abs(error))>.95:
        return
    curves = [c for c in _curves(camera) if c.data_path=='rotation_quaternion']
    if len(curves)!=4:
        return
    for c in curves:
        for k in reversed(list(c.keyframe_points)):
            if shot['first']<k.co.x<=shot['end']:
                c.keyframe_points.remove(k,fast=True)
        c.update()
    prev = None
    for i,(f,_,_,q) in enumerate(original):
        # Remove sustained roll drift while preserving short camera motion.
        bias = np.median(error[max(0,i-7):i+8])
        result = q @ Quaternion((0.,0.,1.),float(bias))
        if prev is not None:
            result.make_compatible(prev)
        prev = result
        camera.rotation_quaternion = result
        camera.keyframe_insert('rotation_quaternion',frame=f)
    for c in curves:
        for k in c.keyframe_points:
            if shot['first']<k.co.x<=shot['end']:
                k.interpolation = 'LINEAR'
    camera['octap_vertical_samples'] = len(ticks)


def _opening_subject(frames, rows, fps):
    """A short, backlit silhouette may precede the first full-body detection.

    Require a distinct dark head above a shoulder, sustained motion to the
    border, then an unambiguous cast member coming in again at that border.
    """
    import cv2
    if 0 not in frames or not rows:
        return
    gap = min(min(r['samples']) for r in rows)
    if not .19*fps<gap<fps:
        return
    start=frames[0]
    h,w=start.shape
    threshold=min(58.,float(np.percentile(start,14)))
    labels=cv2.connectedComponentsWithStats(np.uint8(start<threshold))
    found=[]
    for left,top,width,height,area in labels[2][1:]:
        if not (.13*h<top<.68*h and .065*h<height<.20*h and .68<width/height<1.4
                and area>.43*width*height and width<left<w-2*width):
            continue
        crop=start[top:top+height,left-width:left+2*width]
        shoulder=start[top+height:top+2*height,left-width:left+2*width]
        if np.percentile(crop,90)<threshold+78 or np.mean(shoulder<threshold+25)<.18:
            continue
        x=(left+width*.5)/w
        y=(top+height*.5)/h
        length=height/(h*.155)
        path={0:[x,y,length]}
        for t in range(1,gap):
            a=frames[t]
            aa = cv2.GaussianBlur(a,(5,5),.0)
            radius=.13*w
            x0,y0=max(0,round(x*w-radius)),max(0,round(y*h-.105*h))
            local=aa[y0:round(y*h+.12*h),x0:round(x*w+radius)]
            if local.size<9:
                break
            _,_,(u,v),_=cv2.minMaxLoc(local)
            if local[v,u]>threshold+4:
                break
            x,y=(x0+u)/w,(y0+v)/h
            path[t]=[x,y,length]
            if x<.04 or x>.96:
                break
        if len(path)<max(4,gap*.5) or not (x<.08 or x>.92):
            continue
        if abs(x-path[0][0])<.2:
            continue
        valid=[]
        for r in rows:
            k=min(r['samples'])
            if k<3.5*fps and abs(r['samples'][k][0]-x)<.18:
                valid.append(r)
        if len(valid)==1:
            found.append((valid[0],path))
    if len(found)==1:
        row,path=found[0]
        row['samples'].update(path)


def _fit_pitch(scene, camera, times, width, height, floor, fps):
    """Disentangle a slow camera drift from an actor walking up a wall.

    Each observation implies one eye height. In a group, solve for the
    small pitch change that makes these heights agree. In single-person
    views constrain only extreme inferred heights. Smooth the residual
    rather than smoothing the camera move itself.
    """
    from mathutils import Quaternion, Vector
    if camera.parent or camera.constraints or camera.rotation_mode!='QUATERNION':
        return
    from .previs_stage_scene import _ray, _pixel_focal
    keys=[]
    for f,actors in sorted(times.items()):
        scene.frame_set(f)
        q=camera.rotation_quaternion.copy()
        ahead=q@Vector((0.,0.,-1.))
        if abs(ahead.z)>.61:
            continue
        focal=_pixel_focal(scene,camera,width)
        levels=[];slopes=[]
        for rig,x,y,size in actors:
            ray=_ray(scene,camera,x,y)
            distance=float(np.clip(focal*1.62/(size*height),.72,25.))
            levels.append(1.5-distance*ray.z)
            slopes.append(distance*(q@Vector((1.,0.,0.))).cross(ray).z)
        h=np.asarray(levels)
        d=np.asarray(slopes)
        # The average prior is deliberately weak when both foreground
        # and distant people give independent constraints.
        eye=np.clip(h,.85,1.94)
        reliable=np.ptp(d)>.8
        regularizer=.12 if reliable else .8
        residual=h-h.mean()
        relative=d-d.mean()
        num=relative@residual+regularizer*(d@(h-eye))
        denom=relative@relative+regularizer*(d@d)+.35
        keys.append((f,q,float(np.clip(num/denom,-.35,.35)),reliable))
    if not keys or max(abs(r[2]) for r in keys)<.055:
        return
    axis=np.array([k[0] for k in keys])
    angle=np.array([k[2] for k in keys])
    confidence=np.array([2.5 if k[3] else 1. for k in keys])
    prior=None
    radius=max(1,round(fps*.58))
    for i,(f,q,_,_) in enumerate(keys):
        local=slice(max(0,i-radius),i+radius+1)
        weight=confidence[local]*np.exp(-.5*((axis[local]-f)/(.215*fps))**2)
        delta=float(np.average(angle[local],weights=weight))
        result=q@Quaternion((1.,0.,0.),delta)
        if prior is not None:
            result.make_compatible(prior)
        camera.rotation_quaternion=result
        camera.keyframe_insert('rotation_quaternion',frame=f)
        prior=result
