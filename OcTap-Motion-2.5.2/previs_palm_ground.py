"""Settle only a source-confirmed stationary load-bearing palm against the native floor."""
import numpy as np
from . import previs_deck_contact as deck


def _observed_runs(samples,side,size,fps):
    h=size[1];w=size[0];sh,el,wr,hip=5+side,7+side,9+side,11+side
    spacing=max(2,round(fps/6));anchors=[]
    for i in range(0,len(samples),spacing):
        pts=samples[i];hand=pts[wr]
        feet=pts[15:17]
        if (not np.isfinite(pts[[sh,wr,hip]]).all() or hand[2]<.55 or pts[sh,2]<.52 or pts[hip,2]<.44
                or not np.any((feet[:,2]>.44)&(abs(feet[:,1]-hand[1])<.19*h)&(abs(feet[:,0]-hand[0])>.24*w))):continue
        if hand[1]-pts[sh,1]<.085*h or hand[1]-pts[hip,1]<.045*h:continue
        if not (0<hand[0]<w and 0<hand[1]<h):continue
        anchors.append((i,hand[:2].copy(),pts[el,:].copy(),pts[sh,:].copy()))
    groups=[]
    for row in anchors:
        if (not groups or row[0]-groups[-1][-1][0]>2*spacing
                or np.linalg.norm(row[1]-groups[-1][-1][1])>.052*h):
            groups.append([])
        groups[-1].append(row)
    trimmed=[]
    for g in groups:
        centre=np.median([row[1] for row in g],axis=0)
        sub=[]
        for row in g:
            if np.linalg.norm(row[1]-centre)>.028*h:continue
            if not sub or row[0]-sub[-1][-1][0]>2*spacing:sub.append([])
            sub[-1].append(row)
        trimmed.extend(sub)
    return [g for g in trimmed if len(g)>=4 and g[-1][0]-g[0][0]>=.40*fps]


def _project(points,camera,K):
    local=(points-camera[:3,3])@camera[:3,:3]
    if np.any(local[:,2]>=-.08):return None
    return np.column_stack((K[0,2]+K[0,0]*local[:,0]/-local[:,2],K[1,2]-K[1,1]*local[:,1]/-local[:,2]))



def _bounded_fit(residual, initial, limits):
    x=np.clip(initial,-limits,limits)
    for _ in range(45):
        current=residual(x)
        derivative=np.column_stack([(residual(x+step)-current)/.0007
                                     for step in np.eye(len(x))*.0007])
        scale=np.maximum(np.linalg.norm(derivative,axis=0),1.)
        jacobian=derivative/scale
        dz=np.linalg.lstsq(np.vstack((jacobian,np.diag(1.5/scale))),np.r_[-current,np.zeros(len(x))],rcond=None)[0]
        step=dz/scale
        norm=np.linalg.norm(step)
        if norm<.0002:break
        step*=min(1.,.45/norm)
        for factor in (1.,.5,.25,.125,.0625):
            proposal=np.clip(x+factor*step,-limits,limits)
            following=residual(proposal)
            if following@following<current@current-.00001:
                x=proposal
                break
        else:break
    return x


def _arm_pose(arm,skin,faces,camera,K,guide,previous,height):
    shoulder,elbow,wrist=arm[1:];clavicle=arm[0]
    gap=float(deck.clearance(skin[None],faces)[0])
    if not .0025<gap<.14:return
    existing=_project(arm[[3,2,1]],camera,K)
    if existing is None:return
    target=np.array([guide[:2],guide[2:4] if guide[4]>.65 else existing[1],
                     guide[5:7] if guide[7]>.65 else existing[2]])
    old_error=np.linalg.norm(existing-target,axis=1)
    # A wrist already within the localization tolerance has less room to move.
    wrist_weight=2.55+2.*max(0.,1.-old_error[0]/max(1.,.03*height))
    segments=np.diff(arm,axis=0)
    length=np.linalg.norm(segments,axis=1)
    if min(length)<.035:return
    directions=segments/length[:,None]
    horizontal=np.cross(directions,[0,0,1])
    norm=np.linalg.norm(horizontal,axis=1)
    if min(norm)<.01:return
    horizontal/=norm[:,None]
    vertical=np.cross(directions,horizontal)

    # The distal skin is an asymmetric rigid sleeve. For each admissible FK
    # pose, intersect its corners with the measured plane by rotating the
    # forearm about its horizontal pitch axis, independently of screen fitting.
    if len(faces)!=1:return
    plane,normal=faces[0]
    normal=normal/normal[2]
    lower=segments[2]/length[2]
    lower_cross=np.array([[0.,-lower[2],lower[1]],[lower[2],0.,-lower[0]],[-lower[1],lower[0],0.]])
    clearance_goal=.001
    def predict(x):
        upper=directions[:2]+horizontal[:2]*x[:4:2,None]+vertical[:2]*x[1:4:2,None]
        upper/=np.linalg.norm(upper,axis=1)[:,None]
        chain=clavicle+np.cumsum(upper*length[:2,None],axis=0)
        yaw,roll=x[4],x[5]
        cy,sy=np.cos(yaw),np.sin(yaw)
        azimuth=np.array([[cy,-sy,0.],[sy,cy,0.],[0.,0.,1.]])
        twist=np.eye(3)+np.sin(roll)*lower_cross+(1-np.cos(roll))*(lower_cross@lower_cross)
        orient=azimuth@twist
        axis=azimuth@horizontal[2]
        cross=np.array([[0.,-axis[2],axis[1]],[axis[2],0.,-axis[0]],[-axis[1],axis[0],0.]])
        corners=(skin-elbow)@orient.T
        along=(corners@axis)[:,None]*axis
        A=(corners-along)@normal
        B=(corners@cross.T)@normal
        offset=(chain[1]-plane[0]+along)@normal-clearance_goal
        radius=np.hypot(A,B)
        ok=abs(offset)<radius
        if not np.any(ok):return
        angle=np.arctan2(B[ok],A[ok]);arc=np.arccos(np.clip(-offset[ok]/radius[ok],-1,1))
        angles=(np.r_[angle+arc,angle-arc]+np.pi)%(2*np.pi)-np.pi
        angles=angles[abs(angles)<1.05]
        if not len(angles):return
        remaining=offset+np.cos(angles)[:,None]*A+np.sin(angles)[:,None]*B
        valid=angles[np.min(remaining,axis=1)>=-.00005]
        if not len(valid):return
        pitch=valid[np.argmin(abs(valid))]
        lower_rotation=(np.eye(3)+np.sin(pitch)*cross+(1-np.cos(pitch))*(cross@cross))@orient
        end=chain[1]+lower_rotation@segments[2]
        pixels=_project(np.vstack((end,chain[::-1])),camera,K)
        if pixels is None:return
        return pixels,[deck._rotate(a,b,np.pi) for a,b in zip(directions[:2],upper)]+[lower_rotation],pitch
    def residual(x):
        result=predict(x)
        if result is None:return np.full(19,1e4)
        points,_,pitch=result
        xy=(points-target)*np.array([[wrist_weight],[.72],[.70]])
        prior=np.zeros(6) if previous is None else 5.*(x-previous)
        return np.r_[xy.ravel(),pitch*4.,x*np.array([5.,5.,4.,4.,4.,3.]),prior]
    limits=np.array([.7,.7,1.15,1.15,1.1,1.1])
    seeds=[np.array([lean,0.,0.,.10,0.,roll]) for lean in (.12,.36) for roll in (.7,-.7)]
    if previous is not None:seeds=[previous,np.array([.4,.1,0.,.05,0.,np.copysign(.7,previous[-1])])]
    tolerance=max(3.,.02*height)
    for clearance_goal in (.001,.004,.008,.012,.016,.020):
        if clearance_goal>=gap-.0008:break
        options=[_bounded_fit(residual,seed,limits) for seed in seeds if predict(seed) is not None]
        if not options:continue
        x=min(options,key=lambda y:np.linalg.norm(residual(y)))
        result=predict(x)
        if result is None:continue
        projected,rotations,_=result
        centre=clavicle+rotations[0]@segments[0]+rotations[1]@segments[1]
        after=float(deck.clearance(((skin-elbow)@rotations[2].T+centre)[None],faces)[0])
        if not -.0003<=after<clearance_goal+.0008:continue
        new_error=np.linalg.norm(projected-target,axis=1)
        if np.any(new_error>np.maximum(tolerance,old_error+.8)):continue
        if previous is not None and np.linalg.norm(x-previous)>.58:continue
        # A wrist already registered to its source ray has priority over closing
        # the last millimetres of an ambiguous rigid palm outline.
        if old_error[0]<tolerance and new_error[0]>old_error[0]+.5:
            seeds=[x]
            continue
        return rotations,x


def _skin_vertices(scene,rig,side):
    names={side+'_'+part for part in ('forearm','hand','palm')}
    meshes=[]
    for obj in rig.children:
        if obj.type!='MESH':continue
        groups={g.index for g in obj.vertex_groups if g.name in names}
        ids=[v.index for v in obj.data.vertices if sum(w.weight for w in v.groups if w.group in groups)>.95]
        if len(ids)>=3:meshes.append((obj,ids))
    return meshes


def _surfaces(scene,shot_id):
    surfaces=[]
    for o in scene.objects:
        if (o.type!='MESH' or not o.name.startswith('地面') or
                str(o.get('octap_blockout_shot',''))!=str(shot_id) or o.hide_render):continue
        for poly in o.data.polygons:
            points=np.array([o.matrix_world@o.data.vertices[i].co for i in poly.vertices])
            normal=np.cross(points[1]-points[0],points[2]-points[0])
            if normal[2]>1.e-7 and np.linalg.norm(normal[:2])<.65*normal[2]:
                surfaces.append((points,normal))
    return surfaces


def _snapshot(scene,camera,rig,side,meshes,size):
    import bpy
    from .agent_screen_pose import Projection
    dep=bpy.context.evaluated_depsgraph_get()
    names=[side+'_'+part for part in ('shoulder','upper_arm','forearm','hand')]
    chain=[rig.pose.bones[n] for n in names]
    arm=np.array([rig.matrix_world@b.head for b in chain])
    coords=[]
    for obj,indices in meshes:
        if obj.hide_render:continue
        posed=obj.evaluated_get(dep)
        coords.extend([tuple(posed.matrix_world@posed.data.vertices[i].co) for i in indices])
    if not coords:return None
    coords=np.array(coords);length=np.linalg.norm(arm[3]-arm[2])
    distal=coords[np.linalg.norm(coords-arm[3],axis=1)<.68*length]
    if len(distal)<2:return None
    cam=Projection(scene,camera)
    if cam.unit is None:return None
    w,h=size
    K=np.array([[w*cam.unit/cam.span_x,0.,-w*cam.left/cam.span_x],
                [0.,h*cam.unit/cam.span_y,h*cam.top/cam.span_y],[0.,0.,1.]])
    poses=[(b.rotation_quaternion.copy(),(rig.matrix_world@b.matrix).to_quaternion()) for b in chain[:3]]
    return arm,distal,np.asarray(cam.world),K,poses


def contact(scene,camera,rig,shot,actor,samples,first,size,fps):
    if (len(shot.get('actors',()))!=1 or len(actor.get('source_person_ids',()))!=1
            or any(shot.get(k) for k in ('near_seats','cabin_partition','hand_detail','detail_proxy','partials','pavement_support'))
            or any(actor.get(k) for k in ('schematic','support','complete_partial','hand_supports'))
            or len(samples)<max(10,.45*fps) or rig.get('octap_custom_character')
            or rig.get('octap_block_preset')!='REFERENCE'):return
    groups=[(s,g) for s in (0,1) for g in _observed_runs(samples,s,size,fps)]
    if len(groups)!=1:return
    side,group=groups[0];label=('left','right')[side];anchors=np.array([r[0] for r in group])
    scene.frame_set(first+int(anchors[len(anchors)//2]))
    surfaces=_surfaces(scene,shot['id'])
    if not surfaces:return
    meshes=_skin_vertices(scene,rig,label)
    if not meshes:return
    domain=np.arange(anchors[0],anchors[-1]+1)
    points=np.array([np.r_[hand,elbow,shoulder] for _,hand,elbow,shoulder in group])
    guides=np.array([np.interp(domain,anchors,row) for row in points.T]).T
    edits={};baseline={};previous=None
    from mathutils import Matrix
    for i,guide in zip(domain,guides):
        frame=first+int(i);scene.frame_set(frame)
        head=rig.matrix_world@rig.pose.bones['head'].head
        hip=rig.matrix_world@rig.pose.bones['hips'].head
        if rig.hide_render or abs(head.z-hip.z)>.39:continue
        info=_snapshot(scene,camera,rig,label,meshes,size)
        if info is None:continue
        arm,skin,cam,K,poses=info
        proposal=_arm_pose(arm,skin,surfaces,cam,K,guide,previous,size[1])
        if proposal is None:continue
        turns,previous=proposal
        clav,upper,lower=[Matrix(v.tolist()).to_quaternion() for v in turns]
        for part,(old,basis),delta in zip(('shoulder','upper_arm','forearm'),poses,(clav,clav.inverted()@upper,upper.inverted()@lower)):
            value=(old@(basis.inverted()@delta@basis)).normalized()
            if old.dot(value)<0:value.negate()
            edits.setdefault(label+'_'+part,{})[frame]=(tuple(old),tuple(value))
        baseline[frame]=float(deck.clearance(skin[None],surfaces)[0])
    if len(baseline)<max(4,.20*fps):return
    from . import previs_pose_constraints as fitting
    original,candidate,slot=fitting._save_curve_samples(rig,edits)
    confirmed={}
    keep=False
    try:
        for frame,gap in baseline.items():
            scene.frame_set(frame)
            evaluated=_snapshot(scene,camera,rig,label,meshes,size)
            if evaluated is None:return
            after=float(deck.clearance(evaluated[1][None],surfaces)[0])
            if not -.001<=after<=.021 or after>=gap:return
            confirmed[frame]=round(after*1000,2)
        keep=True
    finally:
        if not keep:fitting._restore(rig,original,candidate,slot)
    original.use_fake_user=True
    candidate.name=rig.name+' · 实测掌沿接地'
    rig['octap_source_palm_support_side']=label
    rig['octap_source_palm_support_anchors']=[first+int(i) for i in anchors]
    rig['octap_source_palm_support_frames']=list(confirmed)
    return dict(side=label,source_anchors=[first+int(i) for i in anchors],frames=list(confirmed),
                max_skin_clearance_mm=max(confirmed.values()))
