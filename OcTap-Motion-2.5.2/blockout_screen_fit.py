"""Place camera-measured scenery with the final Blender camera of its shot."""
import numpy as np


def _upper_rim(polygon, x):
    """First solid contour underneath a hand along the image's vertical axis."""
    first, second = polygon, np.roll(polygon, -1, axis=0)
    hit = ((first[:, 0] <= x) & (x < second[:, 0])) | ((second[:, 0] <= x) & (x < first[:, 0]))
    if not hit.any():
        return None
    a, b = first[hit], second[hit]
    t = (x - a[:, 0]) / (b[:, 0] - a[:, 0])
    return float(np.min(a[:, 1] + t * (b[:, 1] - a[:, 1])))


def _palm_tips(context, rig):
    """Actual lowest hand/forearm surface near each wrist of the selected rig."""
    deps=context.evaluated_depsgraph_get()
    points=[]
    for side in ('left','right'):
        wrist=rig.pose.bones.get(side+'_hand')
        elbow=rig.pose.bones.get(side+'_forearm')
        if wrist is None or elbow is None:return []
        hand=np.asarray(rig.matrix_world@wrist.head)
        reach=np.linalg.norm(hand-np.asarray(rig.matrix_world@elbow.head))
        nearby=[]
        for mesh in rig.children:
            if mesh.type!='MESH':continue
            groups={g.index for g in mesh.vertex_groups if g.name in {side+'_forearm',side+'_hand',side+'_palm'}}
            ids=[v.index for v in mesh.data.vertices if any(a.group in groups and a.weight>.52 for a in v.groups)]
            if not ids:continue
            evaluated=mesh.evaluated_get(deps)
            if len(evaluated.data.vertices)!=len(mesh.data.vertices):continue
            xyz=np.array([evaluated.matrix_world@evaluated.data.vertices[i].co for i in ids])
            nearby.extend(xyz[np.linalg.norm(xyz-hand,axis=1)<.52*reach])
        if not nearby:return []
        points.append(min(nearby,key=lambda v:v[2]))
    return points


def _contact_ledge(context,rig,mark,shot,rows,size,native,bounds):
    profile=np.asarray(mark.get('rim',()),float)
    if len(profile)<4 or len(mark.get('contact_frames',()))<3:return None
    tips=_palm_tips(context,rig)
    if len(tips)!=2:return None
    left,bottom=bounds.min(0)
    right,top=bounds.max(0)
    local=(np.array(tips)-native[:3,3])@native[:3,:3]
    tip_uv=(local[:,:2]/-local[:,2:3]-[left,top])/[right-left,bottom-top]
    order=np.argsort(tip_uv[:,0]);tip_uv,local=tip_uv[order],local[order]
    reference=np.asarray(mark['pixels'])/size
    if np.max(abs(tip_uv-reference))>.16:return None
    profile/=size
    # Register the two observed contacts to the final retargeted mesh. Keep the
    # measured edge around them and interpolate exactly through both palm tips.
    u=np.interp(profile[:,0],reference[:,0],tip_uv[:,0]-reference[:,0])+profile[:,0]
    v=np.interp(profile[:,0],reference[:,0],tip_uv[:,1]-reference[:,1])+profile[:,1]
    d=np.interp(u,tip_uv[:,0],-local[:,2])
    rim=np.column_stack(((left+u*(right-left))*d,(top-v*(top-bottom))*d,-d))
    world=rim@native[:3,:3].T+native[:3,3]
    forward=native[:3,2].copy();forward[2]=0
    norm=np.linalg.norm(forward)
    if norm<.01:return None
    forward/=norm
    span=np.linalg.norm(np.asarray(tips[1])-tips[0])
    across=world[-1]-world[0];across[2]=0
    across/=max(.001,np.linalg.norm(across))
    # Close each end below the last observed edge, so the supporting rock
    # has a sloping outer face rather than a vertical cut at the hand.
    world=np.vstack((world[0]-.40*span*across-[0,0,.15*span],world,
                     world[-1]+.39*span*across-[0,0,.20*span]))
    front=world+forward*.33*span
    back=world-forward*.51*span
    n=len(front)
    floor=next((r for r in rows if r.get('name')=='地面'),None)
    low=min(world[:,2])-.8
    if floor:
        low=min(low,float(floor['location'][2])+.5*floor.get('size',[0,0,0])[2])
    foot=front.copy();foot[:,2]=np.minimum(foot[:,2]-.1,low)
    heel=back.copy();heel[:,2]=foot[:,2]
    foot[0]-=.42*span*across;heel[0]-=.42*span*across
    foot[-1]+=.38*span*across;heel[-1]+=.38*span*across
    points=np.vstack((front,back,foot,heel))
    faces=[]
    for i in range(n-1):
        j=i+1
        faces.extend(([i,j,j+n,i+n],[j,i,i+2*n,j+2*n],[i+n,j+n,j+3*n,i+3*n],[i+2*n,i+3*n,j+3*n,j+2*n]))
    faces.extend(([0,n,3*n,2*n],[n-1,3*n-1,4*n-1,2*n-1]))
    centre=points.mean(0)
    return dict(kind='HULL',name='承重岩沿',id=f"shot-{shot['id']}-hand-ledge-{mark['frame']}",
                shot_id=str(shot['id']),frames=[shot['first']+1,shot['end']+1],size=[1,1,1],rotation=[0,0,0],
                location=centre.tolist(),vertices=(points-centre).tolist(),faces=faces,color=[.077,.08,.073])


def _fit_hand_supports(context, rows, shot, size):
    """Fit the existing static rock face to a measured wrist at a visible rim."""
    from bpy_extras.object_utils import world_to_camera_view
    scene = context.scene
    fitted = set()
    for actor in shot.get('actors', ()):
        marks = actor.get('hand_supports') or ()
        if not marks:
            continue
        scene.frame_set(shot['first'] + marks[0]['frame'] + 1)
        context.view_layer.update()
        camera = scene.camera
        rig = next((o for o in scene.objects if o.type == 'ARMATURE' and not o.hide_render
                    and str(o.get('octap_previs_actor')) == str(actor['id'])), None)
        if camera is None or rig is None or camera.data.type != 'PERSP':
            continue
        wrists = []
        for name in ('left_hand', 'right_hand'):
            bone = rig.pose.bones.get(name)
            if bone is not None:
                v = world_to_camera_view(scene, camera, rig.matrix_world @ bone.head)
                wrists.append((v.x, 1-v.y, v.z))
        if len(wrists) != 2:
            continue
        native = np.asarray(camera.matrix_world)
        corners = np.asarray([list(v) for v in camera.data.view_frame(scene=scene)])
        bounds = corners[:, :2] / -corners[:, 2:3]
        left, bottom = bounds.min(0)
        right, top = bounds.max(0)
        # Sample the same actor in this shot before moving any static geometry.
        # A rock under the palm must also leave a face visible later in the take.
        reference_frame = scene.frame_current
        interval = actor.get('presence', {}).get('visible_range', ())
        head = rig.pose.bones.get('head')
        later = []
        if len(interval) == 2 and interval[1] > marks[0]['frame'] and head is not None:
            last = shot['first'] + interval[1]
            for frame in np.linspace(reference_frame, last, min(16, last-reference_frame+1)).round().astype(int):
                scene.frame_set(int(frame))
                if rig.hide_render:
                    continue
                local_head = (np.asarray(rig.matrix_world @ head.head) - native[:3, 3]) @ native[:3, :3]
                z = -local_head[2]
                if z > 0:
                    x, y = local_head[:2] / z
                    later.append(((x-left)/(right-left), (top-y)/(top-bottom), z))
            scene.frame_set(reference_frame)
            context.view_layer.update()
        marks_uv = np.array(marks[0]['pixels']) / size
        observed_surface=False
        for (u, v), wrist in zip(sorted(marks_uv.tolist()), sorted(wrists)):
            if wrist[2] <= 0 or np.linalg.norm(np.array([u, v])-wrist[:2]) > .12:
                continue
            candidates = []
            for row in rows:
                if row['id'] in fitted or row.get('name') != '岩壁轮廓':
                    continue
                if not row['frames'][0] <= scene.frame_current < row['frames'][1]:
                    continue
                points = np.asarray(row['vertices']) + row['location']
                local = (points - native[:3, 3]) @ native[:3, :3]
                depth = -local[:, 2:3]
                if depth.min() <= 0:
                    continue
                xy = local[:, :2] / depth
                uv = (xy - [left, top]) / [right-left, bottom-top]
                face = row['faces'][0]
                rim = _upper_rim(uv[face], u)
                if rim is not None and abs(rim-v) < .13:
                    hull = uv[face]
                    protected_depth = 0.
                    for hx, hy, hz in later:
                        upper = _upper_rim(hull, hx)
                        if upper is not None and upper <= hy <= hull[:, 1].max():
                            protected_depth = max(protected_depth, hz)
                    candidates.append((abs(rim-v), rim, row, local, float(np.min(depth[face])), protected_depth))
            if not candidates:
                continue
            observed_surface=True
            closest = min(item[0] for item in candidates)
            for error, rim, row, local, front_depth, protected_depth in candidates:
                if error > closest + .028 or front_depth <= wrist[2] * 1.15:
                    continue
                # A relief layer and its base keep their relative depth order.
                # Preserve front-to-back order of the visible hand and face
                # as the body turns past the front edge of a thick rock.
                target_depth = max(wrist[2]+.025, protected_depth+.06)
                ratio = min(1., (target_depth + .004 * front_depth) / front_depth)
                local *= ratio
                local[:, 1] += (rim-v) * (top-bottom) * wrist[2]
                world = local @ native[:3, :3].T + native[:3, 3]
                center = world.mean(0)
                row['location'] = center.tolist()
                row['vertices'] = (world-center).tolist()
                fitted.add(row['id'])
        if not observed_surface and marks[0].get('rim'):
            ledge=_contact_ledge(context,rig,marks[0],shot,rows,size,native,bounds)
            if ledge and all(r.get('id')!=ledge['id'] for r in rows):
                rows.append(ledge)


def align(context, spec, retake=None, previs=None):
    scene=context.scene
    original=scene.frame_current
    try:
        for report in spec.get('reports',[]):
            shot=str(report['shot_id'])
            if retake and shot!=str(retake):
                continue
            structure=report.get('structures',{})
            for reference in structure.get('screen_fits',[structure.get('screen_fit')]):
                if not reference:
                    continue
                rows=[row for row in spec['objects'] if str(row.get('shot_id'))==shot and row['id'] in reference['objects']]
                if not rows:
                    continue
                scene.frame_set(rows[0]['frames'][0]+reference['frame'])
                context.view_layer.update()
                camera=scene.camera
                if camera is None or camera.data.type!='PERSP':
                    continue
                corners=np.asarray([list(v) for v in camera.data.view_frame(scene=scene)])
                unit=corners[:,:2]/-corners[:,2,None]
                left,bottom=unit.min(0);right,top=unit.max(0)
                raw=np.asarray(reference['world'])
                intrinsics=np.asarray(reference['intrinsics'])
                size=np.asarray(reference['size'])
                native=np.asarray(camera.matrix_world)
                for row in rows:
                    if row.get('seat_model') and row.get('seat_observation'):
                        from . import blockout_seat
                        obs=row['seat_observation']
                        front=obs['facing']*native[:3,0]-.22*native[:3,2] if obs['view']=='SIDE' else native[:3,2]
                        facing=blockout_seat.basis(front)[:2,1].tolist()
                        hinge=blockout_seat.grounded_hinge(native,np.array([[left,bottom],[right,top]]),
                                                          obs['rect'],row['seat_model'],front,row['seat_floor_z'])
                        level=blockout_seat.ground_level(spec,shot,hinge[:2])
                        if level is not None:
                            hinge[2]=level+row['seat_model']['base']
                            row.update(location=hinge.tolist(),seat_origin=hinge.tolist(),seat_facing=facing,seat_floor_z=level)
                            row['vertices'],row['faces']=blockout_seat.hull_geometry(row['seat_model'],facing)
                        continue
                    points=np.asarray(row['vertices'])+np.asarray(row['location'])
                    local=(points-raw[:3,3])@raw[:3,:3]
                    depth=-local[:,2]
                    if np.any(depth<=.01):
                        continue
                    image=(local*[1,-1,-1])@intrinsics.T
                    uv=image[:,:2]/image[:,2,None]/size
                    rays=np.column_stack([left+uv[:,0]*(right-left),top-uv[:,1]*(top-bottom),-np.ones(len(uv))])
                    fitted=(rays*depth[:,None])@native[:3,:3].T+native[:3,3]
                    center=fitted.mean(0)
                    row['location']=center.tolist()
                    row['vertices']=(fitted-center).tolist()
            if structure.get('kind') == 'DARK_ROCK_VOLUMES' and previs:
                record = next((s for s in previs['shots'] if str(s['id']) == shot), None)
                if record:
                    surfaces = [r for r in spec['objects'] if str(r.get('shot_id')) == shot]
                    existing=len(surfaces)
                    _fit_hand_supports(context, surfaces, record, np.array([previs['width'],previs['height']]))
                    capacity=max(0,300-len(spec['objects']))
                    spec['objects'].extend(surfaces[existing:existing+capacity])
    finally:
        scene.frame_set(original)
        context.view_layer.update()
