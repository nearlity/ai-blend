"""Fit the ambiguous depth of an observed door to the final editable cast."""
import math
import numpy as np


def _envelopes(context, shot, start, end):
    scene = context.scene
    rigs = [o for o in scene.objects if o.type == 'ARMATURE' and
            str(o.get('octap_previs_shot_id', '')) == shot and o.get('octap_previs_actor')]
    parts = [(rig, ob) for rig in rigs for ob in rig.children_recursive if ob.type == 'MESH' and ob.vertex_groups]
    # Most extrema of a limb lie on its projected convex outline. Compress
    # each actual posed mesh to a small set of horizontal support vertices.
    theta = np.arange(24) * (2 * np.pi / 24)
    directions = np.array([np.cos(theta), np.sin(theta)])
    tracks = {}
    for f in range(start, end + 1, max(1, round((end-start)/150))):
        scene.frame_set(f)
        graph = context.evaluated_depsgraph_get()
        for rig, ob in parts:
            if ob.hide_render:
                continue
            mesh = ob.evaluated_get(graph)
            verts = mesh.data.vertices
            if not len(verts):
                continue
            if len(verts)>2048:
                # Avoid copying a custom character's high-resolution evaluated
                # mesh per frame. Its evaluated bounds enclose the posed skin.
                xyz = np.asarray(mesh.bound_box)
            else:
                coords = np.empty(len(verts)*3, dtype='f')
                verts.foreach_get('co', coords)
                xyz = coords.reshape(-1,3)
            m = np.asarray(mesh.matrix_world)
            xy = xyz @ m[:2,:3].T + m[:2,3]
            extreme = xy[np.argmax(xy @ directions,axis=0)]
            tracks.setdefault(rig.name,[]).append((f,extreme))
    return tracks


def _swing(door,camera,center,axis,width,toward):
    old = np.asarray(door['location'][:2])
    old_axis = np.array([math.cos(door['rotation'][2]),math.sin(door['rotation'][2])])
    width0 = door['size'][0]*door['opening'][0]
    sign = 1 if door['swing']['side']=='RIGHT' else -1
    angles=np.radians(np.arange(0.,100.01,.25))
    # Retain the measured image path while trying the two possible swing
    # directions. The reference camera is fixed by this shot's detector.
    def edge(c,a,size,angle,direction):
        n=np.array([-a[1],a[0]])
        return c+sign*a*size/2+size*(-sign*np.cos(angle)[:,None]*a+direction*np.sin(angle)[:,None]*n)
    def screen(p):
        d=p-camera[:2,3]
        return (d@camera[:2,0])/np.maximum(.01,d@(-camera[:2,2]))
    oldkeys=np.asarray(door['swing']['keys'])
    targets=screen(edge(old,old_axis,width0,np.radians(oldkeys[:,1]),-1 if door['swing'].get('toward') else 1))
    path=sign*screen(edge(center,axis,width,angles,-1 if toward else 1))
    if np.max(sign*targets)>path.max()+.015:
        return None
    radians=np.interp(sign*targets,np.maximum.accumulate(path),angles)
    return [[int(f),round(float(np.degrees(v)),2)] for f,v in zip(oldkeys[:,0],radians)]


def _leaf_overlaps(samples,hinge,axis,width,keys,toward,side):
    f=np.array([i for i,_ in samples]);p=np.array([cloud for _,cloud in samples])
    direction=-1 if side=='RIGHT' else 1
    angle=np.radians(np.interp(f,*np.asarray(keys).T))
    normal=np.array([-axis[1],axis[0]])
    line=direction*np.cos(angle)[:,None]*axis+(-1 if toward else 1)*np.sin(angle)[:,None]*normal
    delta=p-hinge
    along=np.einsum('tpi,ti->tp',delta,line);across=np.einsum('tpi,ti->tp',delta,line[:,::-1]*[-1,1])
    pad=.045*width
    hit=(across.min(1)<pad)&(across.max(1)>-pad)&(along.max(1)>-pad)&(along.min(1)<width+pad)
    return int(hit.sum())


def _fit(door,tracks,camera,closed):
    near=[row for track in tracks.values() if track[0][0]<closed-5 for row in track]
    far=[row for track in tracks.values() if track[0][0]>=closed-5 for row in track]
    if not near or not far:
        return None
    front=np.concatenate([v for _,v in near]);back=np.concatenate([v for _,v in far])
    axis0=np.array([math.cos(door['rotation'][2]),math.sin(door['rotation'][2])]);room=np.array([-axis0[1],axis0[0]])
    width0=door['size'][0]*door['opening'][0];old=np.asarray(door['location'][:2])
    eye=camera[:2,3]; rays=old+np.array([[-.5],[.5]])*width0*axis0-eye
    side = door['swing']['side']
    hinge = old + (1 if side=='RIGHT' else -1)*.5*width0*axis0
    samples = near+far
    if (old@room - (front@room).max() >= .13*width0 and
            (back@room).min() - old@room >= .30*width0 and
            not _leaf_overlaps(samples,hinge,axis0,width0,door['swing']['keys'],door['swing'].get('toward',False),side)):
        return None
    best=None
    for tilt in np.arange(-24,25,2):
        a=math.radians(tilt);axis=math.cos(a)*axis0+math.sin(a)*room;n=np.array([-axis[1],axis[0]])
        den=rays@n
        if min(den)<=.1:continue
        lo=(front@n).max();hi=(back@n).min()
        if hi<lo+.12*width0:continue
        # Leave enough space for the jamb thickness on both sides.
        margin=min(.14*width0,(hi-lo)/2)
        for offset in np.linspace(lo+min(.07*width0,margin),hi-min(.07*width0,margin),5):
            jamb=eye+rays*((offset-eye@n)/den)[:,None]
            width=np.linalg.norm(jamb[1]-jamb[0]);c=jamb.mean(0)
            if not .55*width0<width<1.45*width0:continue
            for toward in (False,True):
                keys=_swing(door,camera,c,axis,width,toward)
                if keys is None:continue
                hinge=jamb[1 if door['swing']['side']=='RIGHT' else 0]
                collisions=_leaf_overlaps(samples,hinge,axis,width,keys,toward,side)
                safety=min(offset-lo,hi-offset)
                # Rank feasible wall separation, estimated collision frequency
                # in tenths, then the smallest change to the observed plane.
                score=(max(0, .075*width0-safety), round(collisions/len(samples)*10), abs(tilt)*.018+abs(offset-old@n))

                if best is None or score<best[0]:best=(score,c,axis,width,keys,toward,safety)
    return best


def _apply(rows,door,fit,camera):
    _,center,axis,width,keys,toward,clearance=fit
    original=np.asarray(door['location']);old_axis=np.array([math.cos(door['rotation'][2]),math.sin(door['rotation'][2])])
    room=np.array([-axis[1],axis[0]]);old_room=np.array([-old_axis[1],old_axis[0]])
    ratio=width/(door['size'][0]*door['opening'][0])
    floor=original[2]-door['size'][2]/2
    eye=camera[:3,3]
    old_ray=max(.1,(original[:2]-eye[:2])@old_room)
    scale=(center-eye[:2])@old_room/old_ray
    for row in rows:
        if row['name'] not in {'室内木门','门侧墙','门洞进深','门套压边','门下挡板','挡板顶沿'}:continue
        p=np.asarray(row['location']);size=np.asarray(row['size'],float)
        local=p[:2]-original[:2]
        along=(local@old_axis)*ratio;depth=(local@old_room)*ratio
        sz=size*ratio
        if row['name']=='门洞进深':
            sz[1]=min(sz[1],clearance*.75);depth=sz[1]/2
        pos=center+axis*along+room*depth
        top=eye[2]+(p[2]+size[2]/2-eye[2])*scale
        bottom=p[2]-size[2]/2
        if abs(bottom-floor)>.03:bottom=eye[2]+(bottom-eye[2])*scale
        sz[2]=max(.01,top-bottom)
        row.update(location=[*pos.tolist(),float((top+bottom)/2)],size=sz.tolist(),rotation=[0.,0.,math.atan2(axis[1],axis[0])])
    door['swing'].update(keys=keys,toward=toward)


def fit_observed_doors(context,spec,retake=None):
    # An explicit evidence marker scopes this to the reconstructed moving
    # door. Authored doors, old projects and other detector modes stay intact.
    reports=[r for r in spec.get('reports',[]) if isinstance(r.get('structures'),dict) and r['structures'].get('moving_edge_score')]
    if not reports:return
    scene=context.scene;saved=scene.frame_current
    try:
        for report in reports:
            shot=str(report['shot_id'])
            if retake and shot!=str(retake):continue
            rows=[r for r in spec['objects'] if str(r.get('shot_id',''))==shot]
            door=next((r for r in rows if r['kind']=='DOOR' and r.get('swing')),None)
            if not door:continue
            start,end=door['frames'];keys=door['swing']['keys']
            first_motion=next((i for i,(_,angle) in enumerate(keys) if angle>1),None)
            if first_motion is None:continue
            closed=keys[max(0,first_motion-1)][0]
            frame=start+report['structures']['frame']
            scene.frame_set(frame)
            if not scene.camera:continue
            camera=np.array(scene.camera.matrix_world)
            tracks=_envelopes(context,shot,start,end-1)
            fit=_fit(door,tracks,camera,closed)
            if fit:
                _apply(rows,door,fit,camera)
                report['structures']['cast_clearance_m']=round(float(fit[-1]),3)
                report['structures']['swing_toward_camera']=fit[-2]
    finally:
        scene.frame_set(saved)
