"""Follow the source palm on a stationary prop, preserving the rest of the action."""
import numpy as np


def _pose(context, rig, view, chain, aim, elbow, size, depth, weight, bend):
    from . import agent_screen_pose as pose
    old = [bone.rotation_quaternion.copy() for bone in chain[:2]]
    wrist0 = view.project(rig.matrix_world @ chain[2].head)[0]*size
    elbow0 = view.project(rig.matrix_world @ chain[1].head)[0]*size
    try:
        target = pose._pose_target(rig, view, chain, aim/size, depth)
        pose._solve(context, rig, chain, target-chain[2].head)
        if elbow is not None:
            goal = elbow0+weight*(elbow-elbow0)
            bend = pose._fit_bend(context, rig, view, chain, goal/size, size, bend)
        wrist1 = view.project(rig.matrix_world @ chain[2].head)[0]*size
        elbow1 = view.project(rig.matrix_world @ chain[1].head)[0]*size
        values = []
        for bone, initial in zip(chain[:2],old):
            value = bone.rotation_quaternion.copy()
            value.make_compatible(initial)
            values.append((tuple(initial),tuple(value)))
        return wrist0, wrist1, elbow0, elbow1, values, bend
    finally:
        for bone, value in zip(chain,old):
            bone.rotation_quaternion = value
        context.view_layer.update()


def _apply(scene, camera, rig, shot, section, path, evidence, size, fps, geometry):
    import bpy
    from mathutils import Vector
    from . import agent_screen_pose as pose, previs_pose_constraints as fitting
    side = 'left' if section['joint'] == 9 else 'right'
    chain = [rig.pose.bones[name] for name in pose.CHAINS[side+'_hand']]
    axis, _ = geometry
    anchors = path['anchors']
    ratio = [r['relative_depth'][0] for r in section['views']]
    edits, before, after = {}, [], []
    original_frame, subframe = scene.frame_current, scene.frame_subframe
    try:
        # A drifted arm may be nearly a palm-span away at entry. A fixed
        # four-frame blend would introduce a fast swing on a stationary hand.
        goal = np.asarray(path['wrist'])
        start = shot['first']+path['first']+1
        projected = []
        for index in range(-2,len(goal)+2):
            scene.frame_set(max(shot['first']+1,min(shot['end'],start+index)))
            view = pose.Projection(scene,camera)
            xy = view.project(rig.matrix_world @ chain[2].head)[0]*size
            projected.append(xy)
        projected = np.asarray(projected)
        error = np.linalg.norm(projected[[2,-3]]-goal[[0,-1]],axis=1)
        fades = np.maximum(max(2,round(.10*fps)),np.ceil(error/max(2.,.34*size[1]/fps)))
        i = np.arange(len(goal))
        weights = np.minimum(1.,np.minimum((i+1)/(fades[0]+1),(len(goal)-i)/(fades[1]+1)))
        weights = weights**2*(3.-2.*weights)
        residual = projected[2:-2]-goal
        # Smooth only the portion inherited from the unconstrained pose. True
        # source movement at the center is left intact.
        border = np.vstack((projected[:2]-goal[0], residual*(1.-weights[:,None]), projected[-2:]-goal[-1]))
        offset = sum(part*border[j:j+len(goal)] for j,part in enumerate((1/9,2/9,3/9,2/9,1/9)))
        desired = goal+offset
        bend = 0.
        for index, wrist in enumerate(goal):
            tick = path['first']+index
            frame = shot['first']+tick+1
            scene.frame_set(frame)
            if scene.camera != camera or rig.hide_render:
                return None
            view = pose.Projection(scene,camera)
            depth = view.project(Vector(axis[0]))[1]/np.interp(tick, anchors, ratio)
            elbow = evidence[tick,section['joint']-2]
            elbow = elbow[:2] if np.isfinite(elbow).all() and elbow[2]>=.65 else None
            # Ease the ends inside the proven interval. An isolated palm entry
            # cannot change a pose on the other side of an occlusion.
            a,b,c,d,values,bend = _pose(bpy.context,rig,view,chain,desired[index],elbow,size,depth,weights[index],bend)
            if elbow is not None:
                prior = np.linalg.norm(c-elbow)
                limit = max(2.,.0045*size[1])
                if np.linalg.norm(d-elbow) > max(prior+limit,.015*size[1]):
                    return None
            before.append(a-wrist)
            after.append(b-wrist)
            for bone, rotations in zip(chain,values):
                edits.setdefault(bone.name,{})[frame] = rotations
        before, after = np.asarray(before), np.asarray(after)
        old = np.linalg.norm(before,axis=1)
        new = np.linalg.norm(after,axis=1)
        sides = [projected[1]-goal[0],projected[-2]-goal[-1]]
        velocity = np.linalg.norm(np.diff(np.vstack((sides[0],after,sides[1])),axis=0),axis=1)
        baseline = np.linalg.norm(np.diff(np.vstack((sides[0],before,sides[1])),axis=0),axis=1)
        if (np.median(old) < max(4., .008*size[1]) or np.median(new) > .75*np.median(old)
                or np.percentile(new,90) >= np.percentile(old,90)
                or np.percentile(velocity,95) > np.percentile(baseline,95)+.0015*size[1]
                or velocity.max() > baseline.max()+.0015*size[1]):
            return None
        original, candidate, slot = fitting._save_curve_samples(rig,edits)
        keep = False
        try:
            for offset, expected in enumerate(after):
                scene.frame_set(shot['first']+1+path['first']+offset)
                view = pose.Projection(scene,camera)
                actual = view.project(rig.matrix_world @ chain[2].head)[0]*size
                if np.linalg.norm(actual-path['wrist'][offset]-expected) > 1.:
                    return None
            keep = True
        finally:
            if not keep:
                fitting._restore(rig,original,candidate,slot)
        original.use_fake_user = True
        candidate.name = rig.name+' · 原片握持'
        return dict(side=side, first=shot['first']+1+path['first'], frames=len(new),
                    wrist_before_px=round(float(np.median(old)),2),
                    wrist_after_px=round(float(np.median(new)),2))
    finally:
        scene.frame_set(original_frame,subframe=subframe)


def refine(scene, camera, rig, shot, actor, evidence, size, fps):
    if not shot.get('grasp_paths') or rig.get('octap_block_preset') != 'REFERENCE':
        return []
    from . import previs_grasp_mesh as mesh
    measures = []
    for section, path in mesh._sections(shot):
        if path is None or len(path['wrist']) < max(6, .25*fps):
            continue
        track = section['track']
        owners = [a for a in shot['actors'] if str(track) in {str(k) for k in a.get('source_person_ids', ())}]
        if len(owners) != 1 or owners[0] is not actor:
            continue
        fit = mesh._fit(scene,camera,rig,shot,section,size)
        if fit is None or not mesh._path_visible(scene,camera,rig,shot,path,fit[0],size):
            continue
        try:
            result = _apply(scene,camera,rig,shot,section,path,evidence,size,fps,fit)
        except ValueError:
            # The source hand may enter from behind the near plane during an
            # otherwise valid observation of the prop.
            continue
        if result:
            # The wrist correction must not move the independently fitted object.
            path['fixed_axis'] = fit[0].tolist()
            path['fixed_radius'] = fit[1]
            measures.append(result)
    return measures
