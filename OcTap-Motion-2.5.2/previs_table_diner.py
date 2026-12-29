"""Keep a distant seated diner's folded forearms clear of the torso and table."""
import numpy as np

from . import previs_assembly_motion as motion
from . import previs_finish_hinges as hinges


def _unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-9)


def _project(p,clip,size):
    v = clip[:,:,:3] @ p.swapaxes(1,2) + clip[:,:,3:]
    return (.5+.5*v[:,:2].swapaxes(1,2)/np.maximum(1.e-6,v[:,3:, :].swapaxes(1,2))*(1.,-1.))*size


def _observed(source,edge,size,independent):
    """A persistent, low elbow and wrist at the far rim, opposite side occluded."""
    if (source.shape != (len(independent),17,3) or len(edge) != 4
            or independent.sum() < 12 or not np.isfinite(source).all()
            or np.mean(source[:,15:17,2].max(1) > .55) > .12):
        return
    for s in (0,1):
        arm = source[:,[5+s,7+s,9+s]]
        ok = ((arm[:,:,2]>.55).all(1) & independent
              & ((arm[:,:,:2]>=0.) & (arm[:,:,:2]<size)).all(axis=(1,2)))
        if ok.sum() < .50*independent.sum() or np.mean(source[:,10-s,2]>.55) > .10:
            continue
        sh,el,wr = arm[ok,:,:2].transpose(1,0,2)/size
        if (np.ptp(wr[:,0]) > .14 or np.ptp(el[:,0]) > .09 or np.ptp(sh[:,0]) > .09
                or np.ptp(wr[:,1]) > .085 or np.ptp(sh[:,1]) > .085
                or np.median(abs(wr[:,1]-edge[1])) > .065
                or np.median(abs(el[:,1]-wr[:,1])) > .05
                or np.median(el[:,1]-sh[:,1]) < .075
                or np.median((1-2*s)*(el[:,0]-wr[:,0])) < .01):
            continue
        return s


def _basis(a,b):
    v = _unit(a)
    n = _unit(np.cross(v,b))
    return np.stack((v,np.cross(n,v),n),axis=-1)


def _around_z(angle):
    c,s = np.cos(angle),np.sin(angle)
    result = np.tile(np.eye(3),(len(c),1,1))
    result[:,0,0] = result[:,1,1] = c
    result[:,0,1],result[:,1,0] = -s,s
    return result


def _wrist_arc(elbow,dz,lower,x,clip,size,right,toward,smooth):
    """Intersect the wrist's image column with a horizontal reach circle."""
    radius = np.sqrt(np.maximum(0.,lower**2-dz**2))
    origin = elbow + dz[:,None]*(0.,0.,1.)
    line = clip[:,0]-(2.*x/size[0]-1.)[:,None]*clip[:,3]
    a = (right*line[:,:3]).sum(1)
    b = (toward*line[:,:3]).sum(1)
    c = (origin*line[:,:3]).sum(1)+line[:,3]
    angle = np.arcsin(np.clip(-c/np.maximum(1.e-8,radius*np.hypot(a,b)),-1.,1.))-np.arctan2(b,a)
    heading = smooth(np.clip(angle,-1.15,1.15))[:,None]
    return origin+radius[:,None]*(right*np.sin(heading)+toward*np.cos(heading))


def _solve(p,r,clip,cam,source,observed,independent,size,fps,table,forward):
    up = np.array([0.,0.,1.])
    toward = _unit(np.cross(cam[:,:3,0],up))
    right = np.cross(up,toward)
    lateral = _unit((p[:,16]-p[:,17])*(1.,1.,0.))
    if ((right*lateral).sum(1).min()<.68 or np.min(cam[:,2,1])<.93
            or np.ptp(cam,axis=0).max()>.03):
        return
    frames = np.arange(len(p))
    margin = max(1,round(.13*fps))
    kernel = np.hanning(2*margin+3)[1:-1]/(margin+1)
    def smooth(v):
        return np.convolve(np.pad(v,margin,'edge'),kernel,'valid')
    pixels = _project(p,clip,size)
    def target(j):
        valid = (source[:,j,2]>.55) & independent
        fitted = smooth(pixels[:,j+11,0])
        if (j-5)%2 != observed:
            return fitted
        x = smooth(np.interp(frames,frames[valid],source[valid,j,0]))
        return x if j<9 else .85*x+.15*fitted
    # A yawed trunk carries the visible shoulder back behind the table.
    # Undo that protraction deficit without moving the chest or the seat.
    skew = -(1-2*observed)*(lateral*toward).sum(1)
    if np.min(skew)<.18 or np.max(skew)>.72:
        return
    angle = smooth(np.degrees(np.arcsin(skew)))
    extra = np.clip((angle-25.)/15.,0.,1.)
    result = {}
    for s,sign in enumerate((1,-1)):
        seen = s==observed
        root,shoulder,elbow,wrist = p[:,[13+s,16+s,18+s,20+s]].transpose(1,0,2)
        upper = np.linalg.norm(elbow-shoulder,axis=1)
        lower = np.linalg.norm(wrist-elbow,axis=1)
        if (min(upper.min(),lower.min()) < .18 or max(upper.max(),lower.max()) > .43
                or np.median(((wrist-elbow)*toward).sum(1)) < .40*np.median(lower)):
            return
        if seen and np.median(((elbow-shoulder)*toward).sum(1)) > -.12*np.median(upper):
            return
        # Existing motion, rather than the visible partner, supplies horizontal
        # coordinates for the hidden arm. Do not infer a hand or a grasp.
        yaw = (36.+19.5*extra) if seen else np.full(len(p),12.)
        turn = _around_z(-sign*np.deg2rad(yaw))
        start = root+(turn@(shoulder-root)[:,:,None])[:,:,0]
        reach = upper*(.26+.115*extra if seen else .515)
        base = start+reach[:,None]*toward
        xs = _project(np.stack([base,base+.1*right],axis=1),clip,size)[:,:,0]
        if np.min(xs[:,1]-xs[:,0]) < 1.:
            return
        spread = sign*(target(7+s)-xs[:,0])*.1/(xs[:,1]-xs[:,0])
        spread = np.clip(spread,upper*(.38+.20*extra if seen else .23),upper*(.68 if seen else .42))
        # Limit the hidden elbow's drop near the tabletop using the stock
        # sleeve radius. Bring it forward on the upper-arm sphere instead.
        if not seen:
            drop_limit = start[:,2]-table[2]-.26*upper
            if np.min(drop_limit) < .4*np.min(upper):
                return
            reach = np.maximum(reach,np.sqrt(np.maximum(0.,upper**2-spread**2-drop_limit**2)))
        base = start+reach[:,None]*toward
        drop = np.sqrt(upper**2-reach**2-spread**2)
        middle = base+sign*spread[:,None]*right-drop[:,None]*up
        # Aim the end of the stock sleeve, which extends past the wrist,
        # above the top. The mesh trial below checks the full cross section.
        dz = np.clip((table[2]+.27*upper-middle[:,2])*.70,-.45*lower,.37*lower)
        end = _wrist_arc(middle,dz,lower,target(9+s),clip,size,right,toward,smooth)
        result[13+s] = turn
        result[16+s] = _basis(middle-start,end-middle)@_basis(
            elbow-shoulder,r[:,16+s]@forward[s]).swapaxes(1,2)
        result[18+s] = _basis(end-middle,up)@_basis(wrist-elbow,up).swapaxes(1,2)
    if all(np.isfinite(t).all() and np.abs(np.linalg.det(t)-1.).max()<1.e-5 for t in result.values()):
        return result

def _conflicts(context,rig,mesh):
    from .agent_restore_animation import _ContactExposure,_contacts
    from . import previs_finish_collision as col
    exposure = _ContactExposure(context)
    hits = _contacts(context,rig,exposure=exposure)
    surface,bones = exposure.contact_surface(mesh,rig)
    if surface is None or bones is None:
        return
    sides = set()
    for name,i,other,j in hits:
        if name != mesh.name:
            continue
        a = bones[i]
        if other != name:
            if col._arm_side(a):
                sides.add('external')
            continue
        b = bones[j]
        if col._arm_side(a) and col._arm_side(b) and col._arm_side(a)!=col._arm_side(b):
            sides.add('cross')
        for x,y,u,v in ((a,b,i,j),(b,a,j,i)):
            side = col._arm_side(x)
            if side and col._torso(y) and side not in sides:
                faces = [[surface[1][k] for k in surface[3][index]] for index in (u,v)]
                if col._distal_arm_hit(rig,side,x,y,*faces):
                    sides.add(side)
    return sides


def _sample(context,rig,bones,frames,cam,size,mesh):
    positions,rotation,matrices,world,contacts = [],[],[],[],[]
    for f in frames:
        context.scene.frame_set(int(f))
        if rig.hide_render or not rig.visible_get():
            return
        m = rig.matrix_world
        positions.append([(m@b.head)[:] for b in bones])
        rotation.append([(m@b.matrix).to_3x3().normalized() for b in bones])
        camera = cam.calc_matrix_camera(context.evaluated_depsgraph_get(),x=size[0],y=size[1])
        matrices.append(np.asarray(camera@cam.matrix_world.inverted()))
        world.append(np.array(cam.matrix_world))
        try:
            hits = _conflicts(context,rig,mesh)
        except ValueError:
            return
        if hits is None:
            return
        contacts.append(hits)
    arrays = tuple(map(np.asarray,(positions,rotation,matrices,world)))
    if all(np.isfinite(a).all() for a in arrays):
        return (*arrays,contacts)


def _write(scene,rig,bones,frames,correction):
    from .previs_sole_guard import _local_quaternions
    from .previs_finish_ground import _insert
    keys,previous = [],{}
    for i,f in enumerate(frames):
        scene.frame_set(int(f))
        values = []
        for s in (0,1):
            chain = [bones[j+s] for j in (13,16,18,20)]
            turns = [correction[j+s][i] for j in (13,16,18)]
            for b,q in zip(chain,_local_quaternions(rig,chain,turns)):
                q.make_compatible(previous.get(b.name,b.rotation_quaternion))
                previous[b.name] = q
                values.append((b,q))
        keys.append((int(f),None,values))
    _insert(rig,keys,write_root=False)


def _verify(before,after,observed,forward,source,size,fps,frames):
    p,r,clip,_,old = before
    q,t,_,_,conflicts = after
    if (any(conflicts) or np.max(abs(q[:,:16]-p[:,:16]))>1.e-5
            or np.max(abs(t[:,20:22]-r[:,20:22]))>1.e-5):
        return
    for s in (0,1):
        angles,bad = hinges.readings(q[:,[16+s,18+s,20+s]],t[:,16+s]@forward[s],1.)
        if bad.any() or angles.min()<30. or angles.max()>135.:
            return
    indices = [16,17,18,19]
    rapid = motion.source_rapid(frames,source,size,fps)[:,indices]
    shake = lambda a:motion.jitter(a[:,indices],p[:,0],frames,rapid)[0]
    if np.any(shake(t)>shake(r)+1.e-5):
        return
    screen = [_project(x,clip,size) for x in (p,q)]
    errors = []
    for j in (5+observed,7+observed,9+observed):
        valid = source[:,j,2]>.55
        distances = [np.linalg.norm(x[valid,j+11]-source[valid,j,:2],axis=1) for x in screen]
        a,b = map(np.median,distances)
        if (b>a+(.02*min(size) if j<7 else 0.) or (j>=9 and b>.8*a)
                or (j>=7 and np.max(distances[1]-distances[0])>.04*min(size))):
            return
        errors.append([float(a),float(b)])
    hidden = 21-observed
    if np.max(abs(screen[1][:,hidden,0]-screen[0][:,hidden,0]))>.045*min(size):
        return
    return dict(visible_side=('left','right')[observed],errors_px=errors,
                recovered_frames=sum(bool(c) for c in old))


def refine(scene,shot,camera,rig,sample,frames,wh,center,width,length,yaw):
    """Trial for the primary seated diner after both other table roles are placed."""
    import bpy
    from .base_bodies import NAMES
    from . import previs_finish_collision as collision,previs_finish_ground as ground
    from .previs_source_joints import observations
    from .previs_table_dialogue import _stock

    context = bpy.context
    if (context.scene != scene or not camera or camera.data.type != 'PERSP'
            or rig.get('octap_block_preset')!='REFERENCE'
            or rig.get('octap_previs_character_family')!='BLOCK'
            or not collision._editable(rig) or rig.mode!='OBJECT' or rig.data.library
            or rig.data.animation_data or not rig.animation_data or not rig.animation_data.action_slot
            or any(shot.get(k) for k in ('held_props','contact_groups','grasp_segments','fixed_support'))
            or sample.get('segment') is None or _stock(scene,shot,sample)!=rig
            or any(sample.get(k,{}).get('segment')==sample['segment'] for k in ('guest','reaching'))):
        return
    actor = shot['actors'][sample['segment']]
    bones = [rig.pose.bones.get(name) for name in NAMES]
    meshes = [o for o in rig.children_recursive if o.type=='MESH' and o.find_armature()==rig]
    if (len(actor.get('source_person_ids',()))!=1 or len(meshes)!=1
            or any(actor.get(k) for k in ('hand_supports','support','presence','raw_segments'))
            or any(not b or b.constraints or b.rotation_mode!='QUATERNION' for b in bones)):
        return
    fps = scene.render.fps/scene.render.fps_base
    frames = np.asarray(frames)
    if not 12<=fps<=120 or len(frames)<fps or len(frames)!=shot['end']-shot['first']:
        return
    source = observations(shot,actor,wh,fps)
    distinct = ~np.isin(np.arange(len(frames)),shot.get('repeated_exposures',()))
    observed = _observed(source,sample['edge'],wh,distinct)
    if observed is None:
        return
    saved = scene.frame_current,scene.frame_subframe
    mapping = {k:k for k in ('left_thigh','right_thigh')}
    forward = [np.asarray(hinges._rest_direction(rig,bones[16+s],mapping)) for s in (0,1)]
    capture = lambda:_sample(context,rig,bones,frames,camera,wh,meshes[0])
    try:
        before = capture()
        if before is None:
            return
        p,r,clip,cam,hits = before
        if any(np.mean([s in c for c in hits])<.5 for s in ('left','right')):
            return
        # Behind the far edge, within its width and facing the camera.
        table = np.asarray(center)
        waist = p[:,9]-table
        along = np.array([-np.sin(yaw),np.cos(yaw),0.])
        across = np.array([np.cos(yaw),np.sin(yaw),0.])
        if ((waist@along).max()>-.5*length or abs(waist@across).max()>.55*width
                or not .10<np.median(waist[:,2])<.48):
            return
        correction = _solve(p,r,clip,cam,source,observed,distinct,wh,fps,table,forward)
        if correction is None:
            return
        with ground._GroundActionTrials(scene,rig,rig.pose.bones) as trial:
            candidate = trial.copy(trial.original)
            trial.bind(candidate)
            _write(scene,rig,bones,frames,correction)
            after = capture()
            if after is None:
                return
            report = _verify(before,after,observed,forward,source,wh,fps,frames)
            if report:
                trial.commit(candidate)
                return report
    finally:
        scene.frame_set(saved[0],subframe=saved[1])
