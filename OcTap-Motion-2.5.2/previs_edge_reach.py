"""Restore a cropped companion's reaching sleeve when the full-body tracker drops it."""
import json
from pathlib import Path
import numpy as np


def _gap(data,index):
    if not 0<index<len(data['shots'])-1:return
    before,shot,after=data['shots'][index-1:index+2]
    if not (.26*data['fps'] <= shot['end']-shot['first'] <= data['fps']):return
    if (len(shot['actors'])!=1 or any(shot.get(key) for key in
           ('upright_palm','partials','hand_detail','footwear_detail','held_props','vehicle_view'))):return
    def ids(item):
        return {str(a.get('color_id') or a.get('id')) for a in item['actors'] if not
                (a.get('presence') or a.get('schematic') or a.get('role_type'))}
    pair=ids(before)
    present=ids(shot)
    if len(pair)!=2 or pair!=ids(after) or len(present)!=1 or not present<pair:return
    who=next(iter(pair-present))
    if who not in ('None','0'):return who


def _candidate(manifest,history,count,fps):
    used={str(key) for t in manifest['tracks'] for key in t.get('source_ids',[t['id']])}
    scale=np.tile([manifest['width'],manifest['height']],2)
    rate=manifest['fps']
    runs={}
    for frame,rows in enumerate(history[:int(np.ceil(count*rate/fps))]):
        at=min(count-1,round(frame*fps/rate))
        owners=[r['box'] for r in rows if str(r['id']) in used and r.get('confidence',0)>.62]
        if len(owners)!=1:continue
        for r in rows:
            if str(r['id']) in used or r.get('confidence',0)<.73:continue
            box,other=np.array([r['box'],owners[0]])/scale
            if not (.38 < box[2]-box[0]<.84 and box[3]-box[1]>.49):continue
            for flip in (False,True):
                a,b,c,d= (box[0],box[2],other[0],other[2]) if not flip else (
                    1-box[2],1-box[0],1-other[2],1-other[0])
                if a<.03 and c>.31 and .08<b-c<.36 and d-b>.16:
                    runs.setdefault((r['id'],flip),{})[at]=b
    possible=[(flip,float(np.median(list(values.values())))) for (_,flip),values in runs.items()
              if len(values)>=max(5,.55*count) and np.ptp(list(values.values()))<.088]
    if len(possible)==1:return possible[0]


def _stroke(images,reach,depth,indices):
    import cv2
    if __package__:from . import previs_cropped_sleeve as sleeve
    else:import previs_cropped_sleeve as sleeve
    h,w=images[0].shape[:2]
    depths=[]
    for plane in depth:
        dh,dw=plane.shape
        def region(l,t,r,b):
            return np.median(plane[int(t*dh):int(b*dh),int(l*dw):int(r*dw)])
        # Repeated near-depth path from the cropped edge to a far torso.
        near=region(.035,.65,.23,.80)
        back=region(.18,.30,.37,.5)
        body=region(reach+.04,.57,min(reach+.17,.98),.8)
        bridge=region(.25,.70,reach-.05,.81)
        depths.append(0<near<.93*body and near<.77*back and bridge<body)
    if np.mean(depths)<.58:return
    rows=[]
    for i,im in enumerate(images):
        patch=im[int(.67*h):int(.82*h),int(.09*w):int(.34*w)]
        hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
        tone=hsv[:,:,0][(hsv[:,:,1]>38)&(hsv[:,:,2]>35)]
        if len(tone)<.16*patch.shape[0]*patch.shape[1]:continue
        sample=sleeve._axis_sample(im,float(np.median(tone)))
        if not sample:continue
        area,_,tip,along,breadth=sample
        x,y=tip/[w,h]
        if not (.055<area<.38 and reach-.22<x<reach+.035 and .23<y<.88 and along[0]>.8):continue
        rows.append([i,x,y,along[0],along[1],breadth/h])
    if len(rows)<max(5,.5*len(images)):return
    t,x,y,dx,dy,breadth=np.array(rows).T
    if t[0]>1 or t[-1]<len(images)-2 or max(np.diff(t))>len(images)*.46:return
    if np.ptp(y)<.12 or np.ptp(x)>.28:return
    # Complete the swing with the source depth front, rather than locking
    # onto the background person's wrist on withdrawal.
    for i,plane in zip(indices,depth):
        if i>=len(images) or i<t[-1]-.24*len(images):continue
        dh,dw=plane.shape
        near=plane[int(.15*dh):int(.80*dh),int(.22*dw):int(reach*dw)]
        yy,xx=np.where(near<np.percentile(near,8))
        if len(xx)<20:continue
        j=np.argmin(abs(t-i))
        if abs(t[j]-i)>1:continue
        u=(np.median(xx)+int(.22*dw))/dw
        v=(np.median(yy)+int(.15*dh))/dh
        if v<np.median(y[:3])-.13 and u<x[j]-.04:
            x[j]=u
            y[j]=v
    # A wide shoulder gives a misleadingly steep colour contour. Use the
    # centre of the near-depth band at the entrance to estimate its slope.
    edge=[]
    for f,plane in zip(indices,depth):
        dh,dw=plane.shape
        yy=np.where(plane[int(.14*dh):int(.90*dh),:int(.16*dw)]<np.percentile(plane,30))[0]
        if len(yy)>.01*dh*dw:
            edge.append((f,(np.percentile(yy,35)+int(.14*dh))/dh))
    if len(edge)<3:return
    epochs,row=np.array(edge).T
    slope=(y-np.interp(t,epochs,row))*h/(np.maximum(x-.08,.2)*w)
    dy=np.clip(.18*dy+.82*slope,-.55,.55)
    dx=np.sqrt(1.-dy*dy)
    grid=np.arange(len(images))
    a=np.column_stack([np.interp(grid,t,field) for field in (x,y,dx,dy,breadth)])
    a[1:-1]=.2*a[:-2]+.6*a[1:-1]+.2*a[2:]
    return a


def collect(data,cancel,retake=None):
    if (data.get('block_model')!='REFERENCE' or data.get('motion_profile')!='SIMPLIFIED'
            or data.get('people_focus')!='ALL' or any(data.get('cast_signature',()))):return
    import cv2
    for index,shot in enumerate(data['shots']):
        if retake and str(shot['id'])!=str(retake):continue
        shot.pop('edge_reach',None)
        owner=_gap(data,index)
        if not owner or not shot.get('camera'):continue
        folder=Path(shot['camera']).parent.parent
        n=shot['end']-shot['first']
        def read(key):return json.loads((folder/key).read_bytes())
        try:
            candidate=_candidate(read('people.json'),read('people-detections.json'),n,data['fps'])
            if candidate is None:continue
            flip,reach=candidate
            with np.load(folder/'da3-raw.npz',allow_pickle=False) as file:
                depth,indices=file['depth'],file['indices']
        except (OSError,TypeError,IndexError,KeyError,ValueError):continue
        frames=[]
        cap=cv2.VideoCapture(str(folder/'input.mp4'))
        try:
            for _ in range(n):
                cancel()
                ok,im=cap.read()
                if not ok:break
                if flip:im=cv2.flip(im,1)
                frames.append(cv2.resize(im,(480,max(96,round(im.shape[0]*480/im.shape[1]))),interpolation=cv2.INTER_AREA))
        finally:cap.release()
        if len(frames)!=n or len(depth)<4:continue
        stroke=_stroke(frames,reach,depth[:,:,::-1] if flip else depth,indices)
        if stroke is None:continue
        if flip:
            stroke[:,0]=1.-stroke[:,0]
            stroke[:,2]*=-1.
        w,h=data['width'],data['height']
        stroke[:,[0,1]]*=[w,h]
        stroke[:,4]=h*np.clip(stroke[:,4],.105,.26)
        shot['edge_reach']=dict(owner=owner,torso_edge='right' if flip else 'left',
                                first=0,side='right' if flip else 'left',stroke=stroke.round(4).tolist(),
                                evidence='edge_detection_depth_and_sleeve',side_inferred=True)


def add(context,cam,shot,data):
    from . import base_bodies,previs_project,previs_characters,previs_cropped_sleeve
    from .previs_scene import bake,_visibility
    scene=context.scene
    plan=shot['edge_reach']
    identity=plan['owner']
    actual=shot['actors'][0]
    if str(actual.get('display_color_id') or actual.get('color_id') or actual['id'])==identity:return
    frames=np.arange(shot['first']+1,shot['end']+1)
    view=[]
    for f in frames:
        scene.frame_set(int(f))
        view.append(np.array(cam.matrix_world))
    w,h=data['width'],data['height']
    focal=w*cam.data.lens/cam.data.sensor_width
    intrinsics=np.tile(np.array([[focal,0.,w*.5],[0.,focal,h*.5],[0.,0.,1.]]),(len(frames),1,1))
    made=previs_characters.create(context,'BLOCK','BASE_1',identity,preset='REFERENCE')
    rig=made['armature']
    rig.name=f"镜头 {shot['id']} · 人物 {identity} · 前景手臂"
    rig['octap_previs_actor']=rig['octap_previs_identity']=identity
    rig['octap_previs_character_model']='BASE_1'
    rig['octap_previs_detail_role']='edge_reach'
    rig[previs_project.PROFILE]=scene[previs_project.PROFILE]
    # Keep the complete factory rig and arm skin. Crop only the unobserved body.
    names={base_bodies.NAMES[k+(plan['side']=='right')] for k in (16,18,20,22)}
    for mesh in made['objects']:
        if mesh.type!='MESH':continue
        ids={g.index for g in mesh.vertex_groups if g.name in names}
        use=[v.index for v in mesh.data.vertices if sum(g.weight for g in v.groups if g.group in ids)>.5]
        group=mesh.vertex_groups.new(name='取景内手臂')
        group.add(use,1.,'REPLACE')
        mesh.modifiers.new('保留实拍手臂','MASK').vertex_group=group.name
    rotations=np.tile(np.eye(3),(len(frames),24,1,1))
    roots=np.zeros((len(frames),3))
    rotations,roots=previs_cropped_sleeve.fit(rig,{'cropped_sleeve':plan},np.arange(len(frames)),
                                               rotations,roots,np.array(view),intrinsics,w)
    from .previs_detail_hand import _rig_points
    from .previs_deck_contact import _positions
    rest,vertices,weights=_rig_points(made)
    elbow=18+int(plan['side']=='right')
    part=vertices[weights[:,elbow]>.9]
    cap=part[np.argsort(part[:,1])[:4]].mean(0)
    ends=_positions(rotations,roots,rest)[:,elbow]+rotations[:,elbow]@(cap-rest[elbow])
    for i,(xy,world) in enumerate(zip(plan['stroke'],view)):
        z=world[:3,2]@(world[:3,3]-ends[i])
        roots[i]+=world[:3,3]+world[:3,:3]@np.array([(xy[0]-w*.5)*z/focal,(h*.5-xy[1])*z/focal,-z])-ends[i]
    bake(context,rig,rotations,roots,frames)
    _visibility(made['objects'],int(frames[0]),int(frames[-1])+1)
    rig.show_in_front=False


def _respond(scene,cam,rig,shot,data,frames,body):
    from .previs_guard_contact import _bind_arm
    from .previs_tiered_portraits import _root
    from .previs_acro_support import _unit
    plan=shot['edge_reach']
    sign=-1 if plan['torso_edge']=='left' else 1
    poses=[]
    w,h=data['width'],data['height']
    for f,row in zip(frames,plan['stroke']):
        scene.frame_set(f)
        if rig.hide_render:return
        mat=np.array(cam.matrix_world)
        right,up,front=mat[:3,:3].T
        starts=[np.array(rig.matrix_world@rig.pose.bones[k+'_upper_arm'].head) for k in ('left','right')]
        mid=np.mean(starts,axis=0)
        depth=(mat[:3,3]-mid)@front
        if depth<.6 or depth>2.7:return
        focal=w*cam.data.lens/cam.data.sensor_width
        guard=_root(mat,row[:2],depth-.33,focal,w,h)
        prior=poses[-1][1] if poses else {}
        parts={}
        for side,start in zip(('left_','right_'),starts):
            lateral=(start-mid)@right
            if abs(lateral)<.055:return
            if sign*lateral>0:
                aim=guard+(.06*sign)*right+.015*up
                aim+=sign*max(0.,.07-sign*((aim-mid)@right))*right
                goal=start+_unit(aim-start)*np.clip(np.linalg.norm(aim-start),.24,.48)
            else:
                goal=mid+.31*front-.12*up-.088*sign*right
            bend=start-.26*up+np.sign(lateral)*.34*right+.16*front
            _bind_arm(body,side,start,bend,goal,prior,parts)
        poses.append((None,parts))
    return poses


def _clearance(context,cam,rig,shot,data):
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from .compat import action_curves
    from .previs_prop_scene import _locked
    scene=context.scene
    frames=list(range(shot['first']+1,shot['end']+1))
    scene.frame_set(frames[0])
    visible=[r for r in scene.objects if r.type=='ARMATURE' and not r.hide_render and
             r.get('octap_previs_detail_role')=='edge_reach' and r.visible_get()]
    if len(visible)!=1:return
    arm=visible[0]
    if (_locked(arm) or arm.parent or arm.constraints or not arm.animation_data
            or not arm.animation_data.action or arm.animation_data.action.users>1
            or arm.animation_data.drivers or arm.animation_data.nla_tracks):return
    action=arm.animation_data.action
    if any(c.data_path=='delta_location' for c in action_curves(action,arm.animation_data.action_slot)):return
    def parts(actor,graph):
        meshes=[obj.evaluated_get(graph) for obj in actor.children if obj.type=='MESH' and obj.visible_get()]
        if len(meshes)!=1:return
        obj=meshes[0]
        return ([obj.matrix_world@v.co for v in obj.data.vertices],[f.vertices[:] for f in obj.data.polygons])
    shifts=[]
    for f,row in zip(frames,shot['edge_reach']['stroke']):
        scene.frame_set(f)
        graph=context.evaluated_depsgraph_get()
        body,near=parts(rig,graph),parts(arm,graph)
        if not body or not near or len(near[0])<8:return
        far=BVHTree.FromPolygons(*body,epsilon=.002)
        mat=cam.matrix_world.to_3x3()
        focal=data['width']*cam.data.lens/cam.data.sensor_width
        ray=mat@Vector(((data['width']*.5-row[0])/focal,(row[1]-data['height']*.5)/focal,1.))
        lens=mat@Vector((0.,0.,1.))
        plane=max(v.dot(lens) for v in body[0])
        limit=max(0.,plane-min(v.dot(lens) for v in near[0])+.009)
        # Search from the camera side. Stop at the first actual skin contact.
        def clear(d):
            test=BVHTree.FromPolygons([v+ray*d for v in near[0]],near[1],epsilon=.002)
            return not far.overlap(test)
        good=limit
        if not clear(0.):
            for trial in np.linspace(limit,0.,max(3,min(96,int(limit/.008)+2))):
                if not clear(trial):break
                good=trial
        else:good=0.
        shifts.append((good,ray))
    if not any(d>0 for d,_ in shifts):return
    for f,(d,ray) in zip(frames,shifts):
        arm.delta_location=ray*d
        arm.keyframe_insert('delta_location',frame=f,group='前景避让')
    for c in action_curves(action,arm.animation_data.action_slot):
        if c.data_path=='delta_location':
            for k in c.keyframe_points:k.interpolation='LINEAR'


def install(context,data,retake=None):
    from . import previs_acro_support as ac,previs_finish_collision as collision
    from .previs_finish_ground import _GroundActionTrials
    from .previs_prop_scene import _locked
    from .previs_acceptance import current_cast
    scene=context.scene
    old,sub=scene.frame_current,scene.frame_subframe
    changed=[]
    try:
        for row in current_cast(scene,data):
            cam,rig,shot,actor=row
            key=str(shot['id'])
            if not shot.get('edge_reach') or (retake and key!=str(retake)):continue
            if (len(shot['actors'])!=1 or shot.get('held_props') or _locked(rig) or rig.parent
                    or rig.constraints or not rig.animation_data or not rig.animation_data.action
                    or rig.get('octap_block_preset')!='REFERENCE' or rig.get('octap_custom_character')
                    or any(rig.pose.bones[name].constraints for name in
                           ('left_upper_arm','left_forearm','right_upper_arm','right_forearm'))):
                continue
            body=ac._geometry(rig)
            if not body:continue
            subset=dict(data,shots=[shot])
            try:
                before=collision.scan(context,[row],subset).get(key,{})
                if not any(hit['kind']=='self' for hit in before.get('contacts',())):continue
                frames=range(shot['first']+1,shot['end']+1)
                poses=_respond(scene,cam,rig,shot,data,frames,body[0])
                if not poses:continue
                with _GroundActionTrials(scene,rig,list(rig.pose.bones)) as trial:
                    action=trial.copy(trial.original)
                    trial.bind(action)
                    if not ac._bind(scene,rig,poses,frames,move_root=False):continue
                    after=collision.scan(context,[row],subset).get(key)
                    if not after or after.get('contacts') or after.get('unmeasured'):continue
                    trial.commit(action)
                    changed.append(key)
            finally:
                _clearance(context,cam,rig,shot,data)
    finally:
        scene.frame_set(old,subframe=sub)
    return changed
