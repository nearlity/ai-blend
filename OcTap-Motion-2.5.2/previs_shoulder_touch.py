"""Recover contact in a cropped portrait when a body tracker borrows two other hands.

The worker confirms individual palms with the optional offline hand model. No
new tracked identity, body or armature is introduced when only fingers appear.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _crop_witnesses(shot, folder, width, height):
    if __package__:
        from .previs_prop_observation import _people
    else:
        from previs_prop_observation import _people
    stage = shot.get('stage_roles') or {}
    cast = stage.get('actors') or ()
    if (stage.get('kind') not in ('ring','platform') or stage.get('view')!='portrait' or stage.get('status')!='ok'
            or any(a.get('role') not in ('principal','occluder') for a in cast)):
        return
    selected = [a for a in cast if a.get('role')=='principal']
    if len(selected)!=1 or len(cast)>2:
        return
    focus = selected[0]
    if (focus.get('support')!='seat' or len(focus.get('keys',()))<4
            or len(focus.get('evidence',{}).get('face_frames',()))<3
            or focus.get('first')!=shot['first']+1 or focus.get('last')!=shot['end']
            or any(str(p.get('actor'))==focus.get('actor') for p in shot.get('held_props',()))):
        return
    keys = np.asarray(focus['keys'],float)
    if np.median(keys[:,3])<.46*height:
        return
    poses = {int(row['segment']):row['pose'] for row in _people(shot,folder,(width,height))}
    pose = poses.get(focus['segment'])
    if pose is None or len(pose)<6:
        return
    ticks = np.arange(shot['first']+1,shot['end']+1)
    x,y,d = [np.interp(ticks,keys[:,0],col) for col in keys.T[1:4]]
    sides = [_witness(pose,sign,x,y,d) for sign in (-1,1)]
    if any(np.mean(side)<.34 for side in sides) or np.mean(sides[0]&sides[1])<.22:
        return
    out = dict(segment=focus['segment'],actor=focus['actor'],first=int(ticks[0]),last=int(ticks[-1]),
               side_frames=[[int(t) for t in ticks[ok]] for ok in sides])
    samples = np.column_stack([ticks,x,y,d])
    for (joint,sign),mask in zip(((10,-1),(9,1)),sides):
        wrist = np.asarray([np.interp(ticks,ticks[mask],v[mask]) for v in pose[:,joint,:2].T]).T
        samples = np.column_stack((samples,wrist))
    out['probes'] = samples.round(2).tolist()
    for a in cast:
        if a.get('role')!='occluder' or len(a.get('evidence',{}).get('face_frames',()))>=2:
            continue
        pose = poses.get(a['segment'])
        if pose is not None:
            side = -1 if a['box'][0]<a['box'][2]*.25 else 1
            trail = _edge_wrist(pose,ticks,x,y,d,side)
            if trail:
                out['guest'] = dict(segment=a['segment'],side=side,trail=trail)
    if len(cast)>1 and 'guest' not in out:
        return
    return out


def _witness(pose,sign,x,y,d):
    # Screen-left is the visible actor's anatomical right. Never reinterpret
    # a clearly tracked elbow-to-wrist chain, or a hand entering from below.
    j = 10 if sign<0 else 9
    shoulder,elbow,wrist = [pose[:,i] for i in (j-4,j-2,j)]
    side = sign*(wrist[:,0]-x)/d
    return ((shoulder[:,2]>.42)&(wrist[:,2]>.46)&(elbow[:,2]<.43)
            &(wrist[:,2]>elbow[:,2]+.14)&(side>.33)&(side<1.23)
            &(wrist[:,1]-y>.31*d)&(wrist[:,1]-y<.99*d)
            &(np.linalg.norm(shoulder[:,:2]-wrist[:,:2],axis=1)<.56*d))


def _edge_wrist(pose,ticks,x,y,d,side):
    # A separate tracked sleeve enters from the crop. Stop at the last
    # exterior evidence; the tracker can subsequently move to a different hand.
    rows = []
    for i,(f,points) in enumerate(zip(ticks,pose)):
        eligible = [p for p in points[9:11] if p[2]>.4 and side*(p[0]-x[i])>1.21*d[i]
                    and .22*d[i]<p[1]-y[i]<1.13*d[i]]
        if eligible:
            p = max(eligible,key=lambda v:v[2])
            rows.append([int(f),round(float(p[0]),2),round(float(p[1]),2)])
    return rows if len(rows)>=max(4,len(ticks)*.30) else []


def _detect(video, model, jobs):
    import cv2
    import mediapipe as mp
    from dataclasses import replace
    from finger_worker import hand_landmarker_options, hand_model_buffer, offline
    cv2.setNumThreads(2)
    options = replace(hand_landmarker_options(mp, hand_model_buffer(model)),num_hands=3,
                      min_hand_detection_confidence=.32,min_hand_presence_confidence=.35)
    gamma = np.uint8(255*(np.arange(256)/255.)**.58)
    cap = cv2.VideoCapture(str(video))
    results = {}
    try:
        with offline(),mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            for sid,job in jobs.items():
                cap.set(cv2.CAP_PROP_POS_FRAMES,job[0][0]-1)
                frame = job[0][0]-1
                hits = []
                for f,anchors in job:
                    while frame<f:
                        if not cap.grab():
                            return {}
                        frame += 1
                    ok,image = cap.retrieve()
                    if not ok:
                        continue
                    h,w = image.shape[:2]
                    for x,y,d in anchors:
                        a,b = max(0,int(x-.66*d)),min(w,int(x+.66*d))
                        c,k = max(0,int(y-.76*d)),min(h,int(y+.48*d))
                        if min(b-a,k-c)<40:
                            continue
                        tile = cv2.copyMakeBorder(image[c:k,a:b],0,max(0,int(y+.48*d)-k),0,0,
                                                  cv2.BORDER_CONSTANT,value=(24,24,24))
                        for rgb in (tile,cv2.LUT(tile,gamma)):
                            rgb = cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)
                            found = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
                            for hand,label in zip(found.hand_landmarks,found.handedness):
                                if label[0].score<.70:
                                    continue
                                pts = np.array([[p.x*rgb.shape[1]+a,p.y*rgb.shape[0]+c] for p in hand])
                                hits.append([f,round(float(label[0].score),3),pts.round(2).tolist()])
                results[sid] = hits
    finally:
        cap.release()
    return results


def _jobs(cases,fps):
    result = {}
    for sid,case in cases.items():
        gap = max(1,round(fps/9.))
        probes = case['probes']
        rows = []
        for f,x,y,d,lx,ly,rx,ry in probes[::gap]+([probes[-1]] if (len(probes)-1)%gap else []):
            anchors = [[lx,ly,d],[rx,ry,d],[lx+.14*d,ly-.14*d,.78*d],[rx-.14*d,ry-.14*d,.78*d]]
            guest = case.get('guest')
            if guest:
                track = np.asarray(guest['trail'])
                edge = float(np.interp(f,track[:,0],track[:,1]))
                anchors.append([edge-guest['side']*.3*d,ly if guest['side']<0 else ry,d])
            rows.append([int(f),anchors])
        result[sid] = rows
    return result


def _measure(video, jobs, folder, cancel):
    """The detector stays in the separately installed hands environment."""
    import os
    import subprocess
    import tempfile
    if __package__:
        from . import hand_runtime as runtime
    else:
        import hand_runtime as runtime
    python,model = runtime.python_path(),runtime.model_path()
    if not python.is_file() or not model.is_file() or not jobs:
        return {}
    with tempfile.TemporaryDirectory(prefix='contact-',dir=folder) as tmp:
        root = Path(tmp)
        job,result = root/'job.json',root/'hits.json'
        job.write_text(json.dumps(dict(video=str(video),model=str(model),jobs=jobs)),'utf8')
        env = dict(os.environ,TEMP=tmp,TMP=tmp,CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2')
        with (root/'worker.log').open('wb') as log:
            task = subprocess.Popen([str(python),'-E','-s','-B',str(Path(__file__).resolve()),str(job),str(result)],
                        cwd=tmp,env=env,stdout=log,stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:
                while task.poll() is None:
                    cancel()
                    try:
                        task.wait(timeout=.25)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if task.poll() is None:
                    task.kill()
                    task.wait()
        if task.returncode or not result.exists():
            return {}
        return json.loads(result.read_bytes())


if __name__=='__main__':
    import sys
    spec = json.loads(Path(sys.argv[1]).read_bytes())
    found = _detect(spec['video'],spec['model'],spec['jobs'])
    Path(sys.argv[2]).write_text(json.dumps(found),'utf8')

def _associate(case, hits, fps):
    """Reject isolated hands, upturned fingertips and one-sided self-touch."""
    first,last = case['first'],case['last']
    tracks = {-1:{},1:{}}
    edge_hits = {}
    guest = case.get('guest')
    for f,confidence,points in hits:
        if not first<=f<=last or confidence<.78:
            continue
        _,x,y,d,lx,ly,rx,ry = case['probes'][f-first]
        p = np.asarray(points,float)
        if p.shape!=(21,2) or not np.isfinite(p).all():
            continue
        knuckle = p[[5,9,13,17]].mean(0)
        tip = p[[8,12,16,20]].mean(0)
        width = np.linalg.norm(p[5]-p[17])/d
        side = -1 if knuckle[0]<x else 1
        guide = np.array([lx,ly] if side<0 else [rx,ry])
        distance = float(np.linalg.norm(tip-guide)/d)
        drop = float((tip[1]-knuckle[1])/d)
        if guest and guest['side']==side and side*(p[0,0]-x)>d and .045<drop<.38 and .05<width<.39:
            track = np.asarray(guest['trail'])
            ref = np.array([np.interp(f,track[:,0],col) for col in track[:,1:].T])
            if np.linalg.norm(ref-p[0])<.53*d and side*(p[0,0]-tip[0])>.16*d:
                edge_hits[f] = knuckle
        if not (.35<abs(knuckle[0]-x)/d<1.21 and .29<(knuckle[1]-y)/d<.91
                and .035<width<.42 and .045<drop<.38 and distance<.54
                and (tip[0]-knuckle[0])*side<.16*d):
            continue
        score = confidence-.33*distance
        if score>tracks[side].get(f,[-1])[0]:
            tracks[side][f] = (score,knuckle.tolist(),tip.tolist(),round(confidence,3))
    witnesses = []
    for side,record in tracks.items():
        times = sorted(record)
        if (len(times)<3 or times[-1]-times[0]<min(.40*fps,.37*(last-first))
                or times[0]-first>.56*fps or last-times[-1]>.62*fps
                or np.max(np.diff(times))>max(.72*fps,.49*(last-first))):
            return
        witnesses.append(dict(edge='left' if side<0 else 'right',
                  palms=[[f,*record[f][1],*record[f][2],record[f][3]] for f in times]))
    # Require independent crops close in time on both sides. Detections in
    # alternate halves of a cut cannot justify simultaneous contact.
    pair_counts = [sum(min(abs(t-u) for u in tracks[-sign])<=.19*fps for t in tracks[sign])
                   for sign in (-1,1)]
    if min(pair_counts)<2:
        return
    if guest:
        # A third hand from the side needs its own palm, distinct from the
        # two rear hands. A second person bounding box alone proves nothing.
        if len(edge_hits)<2 or not any(f in edge_hits and
           np.linalg.norm(np.array(p[1])-edge_hits[f])>.26*case['probes'][f-first][3]
           for f,p in tracks[guest['side']].items()):
            return
        guest = dict(guest,palm_frames=sorted(edge_hits))
    # Both hand tracks point down at the collar. The protagonist's arm chain
    # ends outside the crop. Keep exact source landmarks and gap information.
    return dict(segment=case['segment'],actor=case['actor'],first=first,last=last,
                source='paired_palms_over_clipped_elbows',sides=witnesses,
                wrist_frames=case['side_frames'],guest=guest)


def prepare(data,folder,cancel,retake=None):
    """Run after stage recognition. Never mark a cast member absent."""
    if any(data.get('cast_signature') or ()) or not data.get('source'):
        return []
    cases = {}
    for shot in data.get('shots',()):
        sid = str(shot['id'])
        if (retake is not None and str(retake)!=sid) or not sid.isdigit():
            continue
        cancel()
        state = shot.get('stage_roles') or {}
        state.pop('shoulder_contact',None)
        try:
            case = _crop_witnesses(shot,Path(folder)/f'shot-{int(sid):02d}',data['width'],data['height'])
        except (OSError,KeyError,IndexError,TypeError,ValueError):
            continue
        if case:
            cases[sid] = case
    if not cases:
        return []
    try:
        found = _measure(data['source'],_jobs(cases,data['fps']),folder,cancel)
    except (OSError,json.JSONDecodeError):
        return []
    results = []
    for shot in data['shots']:
        sid = str(shot['id'])
        if sid not in cases:
            continue
        contact = _associate(cases[sid],found.get(sid,()),data['fps'])
        if contact:
            shot['stage_roles']['shoulder_contact'] = contact
            results.append(sid)
    return results


def _write(obj, path, values, tol, group):
    from .previs_stage_scene import _curves,_simple_keys
    driver = obj.id_data
    full = obj.path_from_id(path) if driver!=obj else path
    for c in _curves(driver):
        if c.data_path==full:
            c.keyframe_points.clear()
    for i in _simple_keys(values,tol):
        f,*v = values[i]
        setattr(obj,path,v)
        obj.keyframe_insert(path,frame=int(f),group=group)
    for c in _curves(driver):
        if c.data_path==full:
            for k in c.keyframe_points:
                k.interpolation='LINEAR'


def _relax(scene,lead,cam,frames,only=None):
    """Give the cropped actor a low elbow. Do not borrow the rear attendant's wrists."""
    from mathutils import Vector,Quaternion
    bones = lead.pose.bones
    channels = ('upper_arm','forearm','hand') if only else ('shoulder','upper_arm','forearm','hand')
    links = [[bones[name+'_'+key] for key in channels] for name in ('right','left')]
    curves = {b.name:[] for arm in links for b in arm}
    for f in frames:
        scene.frame_set(f)
        view = cam.matrix_world.to_quaternion() @ Quaternion((1.,0.,0.),-np.pi*.5)
        basis = lead.matrix_world.to_quaternion().inverted() @ view
        for sign,arm in zip((-1.,1.),links):
            if only and only!=sign:
                continue
            previous = arm[0].parent.matrix.copy()
            clavicle = view.inverted() @ lead.matrix_world.to_quaternion() @ (arm[0].tail-arm[0].head)
            clavicle.z = 0.
            clavicle.normalize()
            clavicle.z = -.075
            directions = [clavicle,(sign,.20,-.44),(.56*sign,-.67,-.61),(.42*sign,-.8,-.49)]
            if only:
                directions = [(.26*sign,.14,-1.),(.60*sign,.08,-.80),(.40*sign,-.15,-.80)]
            for bone,direction in zip(arm,directions):
                rest = bone.bone.matrix_local
                axis = bone.bone.tail_local-bone.bone.head_local
                aim = axis.rotation_difference(basis@Vector(direction))
                target = aim.to_matrix().to_4x4() @ rest
                target.translation = bone.head
                local = bone.bone.convert_local_to_pose(target,rest,invert=True,
                            parent_matrix=previous,parent_matrix_local=bone.parent.bone.matrix_local)
                q = local.to_quaternion()
                samples = curves[bone.name]
                if samples:
                    q.make_compatible(Quaternion(samples[-1][1:]))
                samples.append([f,*q])
                previous = target
    for name,samples in curves.items():
        if samples:
            _write(bones[name],'rotation_quaternion',samples,.002,name)


def _near_arm(scene,actor,lead,camera,trail,frames,width,height,shot,body):
    """The existing outer actor owns the distinct close sleeve and its withdrawal."""
    from .previs_stage_scene import _ray,_curves
    from mathutils import Vector,Quaternion
    sign = int(trail['side'])
    points = np.asarray(trail['trail'],float)
    curves = [c for c in _curves(actor) if c.data_path=='location']
    if len(curves)!=3 or len(points)<3:
        return False
    edge = width if sign>0 else 0
    shape = _geometry(-sign,True)
    values,palms,angles = [],[],[]
    last = points[-1,0]
    span = max(1.,last-points[-3,0])
    speed = (points[-1,1]-points[-3,1])/span
    withdraw = abs(points[-1,1]-edge)<.065*width and speed*sign>.012*width
    hand = actor.pose.bones['right_hand' if sign>0 else 'left_hand']
    shoulder = lead.pose.bones['left_upper_arm' if sign>0 else 'right_upper_arm']
    for f in frames:
        scene.frame_set(f)
        x,y = [np.interp(f,points[:,0],v) for v in points.T[1:]]
        if withdraw and f>last:
            x += speed*(f-last)*1.64
            y += abs(speed)*(f-last)*.22
        anchor = lead.matrix_world @ shoulder.head
        depth = -(camera.matrix_world.inverted()@anchor).z-.087
        source = camera.matrix_world.translation+_ray(scene,camera,x/width,y/height)*depth
        view = camera.matrix_world.to_quaternion() @ Quaternion((1.,0.,0.),-np.pi*.5)
        across = view @ Vector((1.,0.,0.))
        up = Vector((0.,0.,1.))
        wrist = actor.matrix_world@hand.head
        goal = source+across*(.019*sign)+up*.004
        # Reference blocks have a single sleeve ending beyond the hand bone.
        palm = goal+view @ Vector((-.151*sign,.018,-.010))
        distance = (palm-anchor).dot(across)*sign
        q = view @ Quaternion((0.,1.,0.),.32*sign) @ Quaternion((0.,0.,1.),-sign*1.16)
        desired = palm+across*sign*max(0.,.148-distance)
        seated = _land(_body_support(body),shape,desired,q)
        if withdraw and f>last and palms:
            target = palms[-1][3]-.009
            if seated is not None:
                target = max(target,seated.z)
            seated = palm+up*(target-palm.z)
        if seated is not None:
            shift = seated-palm
            if distance>.215 and f<=last:
                shift += up*float(np.clip((distance-.215)*.22,0.,.018))
            palm += shift
            goal += shift
        values.append([int(f),*(actor.location+goal-wrist)])
        palms.append([int(f),*palm])
        angles.append([int(f),*q])
    _write(actor,'location',values,.001,'按肩位置')
    return dict(segment=int(trail['segment']),side=-sign,locations=palms,rotations=angles)


def _geometry(side,outer=False):
    vertices,faces = [],[]
    def strip(path):
        start = len(vertices)
        for x,y,z,width,height in path:
            for u,v in ((-.78,-1.),(.78,-1.),(1.,-.62),(1.,.62),(.78,1.),(-.78,1.),(-1.,.62),(-1.,-.62)):
                vertices.append((x+u*width*.5,y,z+v*height*.5))
        faces.append(tuple(start+i for i in reversed(range(8))))
        for k in range(1,len(path)):
            prev = start+8*(k-1)
            for i in range(8):
                a,b = prev+i,prev+(i+1)%8
                faces.append((a,b,b+8,a+8))
        faces.append(tuple(len(vertices)-8+i for i in range(8)))
    if outer:
        strip([(0.,.111,.006,.059,.025),(0.,.071,.021,.071,.033),
               (0.,.043,.024,.084,.038),(0.,-.011,.025,.091,.039),(0.,-.028,.023,.087,.034)])
        for i,(length,spread) in enumerate(((.061,.008),(.071,.003),(.065,-.003),(.050,-.008))):
            x = side*(i-1.5)*.022
            strip([(x,-.016,.022,.023,.030),(x,-.038,.022,.022,.029),
                   (x-side*spread,-.024-.79*length,.014,.020,.026),
                   (x-side*spread,-.024-length,.008,.017,.021)])
        strip([(-side*.030,.056,.023,.023,.027),(-side*.042,.023,.018,.024,.025),
               (-side*.043,-.021,.011,.020,.020)])
    else:
        strip([(0.,.112,.009,.055,.017),(0.,.063,.020,.070,.034),
               (0.,.032,.022,.082,.038),(0.,-.020,.019,.082,.033)])
        for i,length in enumerate((.050,.058,.055,.045)):
            x = side*(i-1.5)*.020
            strip([(x,-.014,.019,.021,.029),(x,-.038,.017,.021,.029),
                   (x,-.018-.78*length,.005,.019,.025),
                   (x,-.018-length,-.008,.018,.020)])
        strip([(-side*.029,.054,.021,.021,.027),(-side*.039,.021,.016,.021,.025),
               (-side*.040,-.019,.010,.020,.022)])
    return vertices,faces


def _mesh(scene,shot,label,material,side,outer=False):
    """Only the portion of the contact hand visible in the crop."""
    import bpy
    from .previs_scene import _visibility
    vertices,faces = _geometry(side,outer)
    mesh = bpy.data.meshes.new(label)
    mesh.from_pydata(vertices,[],faces)
    mesh.update()
    obj = bpy.data.objects.new(label,mesh)
    scene.collection.objects.link(obj)
    mesh.materials.append(material)
    obj['octap_previs_shot_id'] = str(shot['id'])
    obj['octap_blockout_shot'] = str(shot['id'])
    obj['octap_stage_part'] = 'shoulder_contact'
    obj['octap_scene_part_kind'] = 'shoulder_contact'
    obj['octap_observed_detail'] = 'partial_hand'
    obj.rotation_mode = 'QUATERNION'
    _visibility([obj],shot['first']+1,shot['end']+1)
    return obj


def _body_support(body):
    import bpy
    from mathutils.bvhtree import BVHTree
    allowed = {'chest','upper_chest','spine','left_upper_arm','right_upper_arm','left_shoulder','right_shoulder'}
    keep = {v.index for v in body.data.vertices if v.groups
            and body.vertex_groups[max(v.groups,key=lambda x:x.weight).group].name in allowed}
    faces = [p.vertices[:] for p in body.data.polygons if all(i in keep for i in p.vertices)]
    if not faces:
        return
    skin = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return BVHTree.FromPolygons([skin.matrix_world@v.co for v in skin.data.vertices],faces)


def _land(tree, shape, offset, rotation):
    """Approach the real sleeve from above and keep a submillimetre contact margin."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    points,faces = shape
    if tree is None:
        return None
    pole = Vector((0.,0.,1.))
    p = [rotation @ Vector(v)+offset for v in points]
    z = []
    for v in p[::8]+p[1::8]:
        hit = tree.ray_cast(v+pole*.18,-pole,.34)[0]
        if hit is not None:
            z.append(hit.z-v.z)
    if not z:
        return
    def crossing(step):
        shift = pole*step
        candidate = BVHTree.FromPolygons([v+shift for v in p],faces)
        return bool(tree.overlap(candidate))
    low = max(z)-.0008
    high = low+.002
    while high<.13 and crossing(high):
        low = high
        high += .006
    if high>=.13:
        return
    for i in range(4):
        t = (low+high)*.5
        if crossing(t):
            low=t
        else:
            high=t
    return offset+pole*(high+.0015)

def _shoulder_frames(scene,lead,camera,body,record,side,frames):
    from mathutils import Vector,Quaternion
    from .previs_stage_scene import _head
    item = record['sides'][0 if side<0 else 1]
    palms = np.asarray(item['palms'],float)
    label = 'right_upper_arm' if side<0 else 'left_upper_arm'
    shoulder = lead.pose.bones[label]
    locations,rotations = [],[]
    shape = _geometry(side)
    for f in frames:
        scene.frame_set(f)
        anchor = lead.matrix_world @ shoulder.head
        view = camera.matrix_world.to_quaternion() @ Quaternion((1.,0.,0.),-np.pi*.5)
        right = view @ Vector((1.,0.,0.))
        back = view @ Vector((0.,1.,0.))
        tree = _body_support(body)
        if tree is None:
            return
        shoulder_top = anchor-right*side*.026
        margin = side*(shoulder_top-_head(lead)).dot(right)
        shoulder_top += right*side*max(0.,.175-margin)
        fronts = [tree.ray_cast(shoulder_top-back*.40+right*u,back,.65)[0] for u in (-.028,0.,.028)]
        spans = [(pt-shoulder_top).dot(back) for pt in fronts if pt is not None]
        if spans:
            shoulder_top += back*(min(spans)+.042)
        shoulder_top.z += .072
        m = palms[:,0]
        dx = np.interp(f,m,palms[:,3]-palms[:,1])
        dy = np.interp(f,m,palms[:,4]-palms[:,2])
        yaw = float(np.clip(np.arctan2(dx,max(1.,dy))*.37,-.43,.43))
        q = view @ Quaternion((0.,1.,0.),.07*side) @ Quaternion((0.,0.,1.),yaw*.52)
        shoulder_top = _land(tree,shape,shoulder_top,q)
        if shoulder_top is None:
            return
        if rotations:
            q.make_compatible(Quaternion(rotations[-1][1:]))
        locations.append([f,*shoulder_top])
        rotations.append([f,*q])
    return locations,rotations


def _apply(scene,shot,stage,actors,cam,w,h,fps):
    """Run once on new BLOCK characters after support and camera placement."""
    record = stage.get('shoulder_contact')
    if not record or cam.get('octap_shoulder_contact'):
        return
    lead = next((r for r,a in actors if a['segment']==record['segment'] and a['role']=='principal'),None)
    if lead is None or lead.get('octap_manual_lock') or lead.get('octap_agent_locked'):
        return
    arm = [lead.pose.bones.get(s+'_'+k) for s in ('left','right') for k in ('shoulder','upper_arm','forearm','hand')]
    if any(not b or b.rotation_mode!='QUATERNION' or b.constraints for b in arm):
        return
    body = next((m for m in lead.children if m.type=='MESH' and m.find_armature()==lead),None)
    if body is None:
        return
    full = range(record['first'],record['last']+1)
    frames = list(full[::max(1,round(fps/12))])
    if frames[-1]!=full[-1]:
        frames.append(full[-1])
    _relax(scene,lead,cam,frames)
    near = False
    extra = record.get('guest')
    if extra:
        actor = next((r for r,a in actors if a['segment']==extra['segment'] and a['role']=='occluder'),None)
        if actor is not None:
            near = _near_arm(scene,actor,lead,cam,extra,full,w,h,shot,body)
            if near:
                _relax(scene,actor,cam,frames,only=extra['side'])
        if not near:
            return
    solved = [_shoulder_frames(scene,lead,cam,body,record,sign,full) for sign in (-1,1)]
    if not all(solved):
        return
    # A contact is evidence for a pose, not an instruction to create more limbs.
    # Store only the measured transforms, so an explicit assistant request can
    # preview them later without running the pose solver on a user's Action.
    tracks = [dict(side=side,locations=loc,rotations=rot)
              for (loc,rot),side in zip(solved,(-1,1))]
    if near:
        tracks.append(near)
    cam['octap_contact_hand_tracks'] = json.dumps(tracks,allow_nan=False,separators=(',',':'))
    cam['octap_shoulder_contact'] = True
    return dict(partial_hands=0,available_hands=len(tracks),tracked_forearm=bool(near))


def install(scene,shot,stage,actors,cam,w,h,fps):
    """Stage on private Actions, restoring the original cast intact on any incomplete fit."""
    import bpy
    from .previs_sparse import EDIT, RAW
    contact = stage.get('shoulder_contact')
    if (not contact or cam.get('octap_shoulder_contact') or stage.get('view')!='portrait'
            or contact.get('source')!='paired_palms_over_clipped_elbows'
            or contact.get('first')!=shot['first']+1 or contact.get('last')!=shot['end']
            or len(contact.get('sides',()))!=2
            or any(len(v.get('palms',()))<3 for v in contact['sides'])):
        return
    guest = contact.get('guest')
    expected = {contact.get('segment')}
    if guest:
        if len(guest.get('palm_frames',()))<2:
            return
        expected.add(guest['segment'])
    if {a['segment'] for _,a in actors}!=expected or len(actors)!=len(expected):
        return
    for rig,row in actors:
        if (rig.library or rig.override_library or rig.parent or rig.constraints or len(rig.users_scene)!=1
                or rig.get('octap_manual_lock') or rig.get('octap_agent_locked')
                or rig.get('octap_stage_locked') or not rig.animation_data or not rig.animation_data.action
                or rig.animation_data.nla_tracks or rig.animation_data.action.library
                or (rig.get(EDIT) and rig.animation_data.action!=rig.get(EDIT))
                or rig.animation_data.action==rig.get(RAW)):
            return
    originals = []
    before = set(scene.objects)
    time = scene.frame_current,scene.frame_subframe
    success = False
    try:
        for rig,row in actors:
            anim = rig.animation_data
            old,slot = anim.action,anim.action_slot
            clone = old.copy()
            originals.append((rig,anim,old,slot,clone))
            clone.use_fake_user = False
            anim.action = clone
            if slot is not None:
                anim.action_slot = next(s for s in clone.slots if s.identifier==slot.identifier)
        result = _apply(scene,shot,stage,actors,cam,w,h,fps)
        if result:
            for rig,anim,old,slot,clone in originals:
                if rig.get(EDIT)==old:
                    rig[EDIT] = clone
            success = True
        return result or dict(partial_hands=0,reason='no_reliable_surface')
    except (ValueError,TypeError,RuntimeError,KeyError,IndexError,ArithmeticError,StopIteration,AttributeError) as exc:
        return dict(partial_hands=0,reason='contact_skipped',detail=str(exc)[:150])
    finally:
        if not success:
            for rig,anim,old,slot,clone in originals:
                if rig.get(EDIT)==clone:
                    rig[EDIT] = old
                anim.action = old
                if slot is not None:
                    anim.action_slot = slot
                if clone.users==0:
                    bpy.data.actions.remove(clone)
            for obj in set(scene.objects)-before:
                if obj.get('octap_observed_detail')!='partial_hand':
                    continue
                mesh = obj.data
                mats = list(mesh.materials)
                action = obj.animation_data.action if obj.animation_data else None
                bpy.data.objects.remove(obj,do_unlink=True)
                if action and action.users==0:
                    bpy.data.actions.remove(action)
                if mesh.users==0:
                    bpy.data.meshes.remove(mesh)
                for mat in mats:
                    if mat and mat.users==0:
                        bpy.data.materials.remove(mat)
        scene.frame_set(time[0],subframe=time[1])
