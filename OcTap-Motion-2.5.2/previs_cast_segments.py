"""Assemble verified non-overlapping runs into one editable shot action."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .compat import action_curves, new_action_channelbag
from .previs_tracks import playback_groups
from .storage import read_json


SEGMENTS = 'octap_previs_actor_segments'
VISIBILITY = {'hide_viewport', 'hide_render'}
ENABLED = True
VISIBLE_GAP_SECONDS = 1.


def bindings(rig):
    """Expose source segment intervals while accepting older single-run rigs."""
    try:
        rows = json.loads(rig.get(SEGMENTS, '[]'))
        if isinstance(rows,list) and all(len(row)==3 and all(type(q) is int for q in row) for row in rows):
            return rows
    except (TypeError,ValueError):
        pass
    return []


def _curves(obj):
    ad = obj.animation_data
    if not ad or not ad.action or ad.drivers or ad.nla_tracks:
        return {}
    curves = list(action_curves(ad.action,ad.action_slot,require_slot=True))
    if any(c.mute or c.modifiers or c.sampled_points or c.extrapolation!='CONSTANT' for c in curves):
        return {}
    result = {(c.data_path,c.array_index): c for c in curves}
    return result if len(result)==len(curves) else {}


def _visibility(curves, first, last):
    hide = [curves.get((path,0)) for path in sorted(VISIBILITY)]
    if any(c is None or any(k.interpolation!='CONSTANT' for k in c.keyframe_points) for c in hide):
        return None
    frames = [frame for frame in range(first,last+1) if hide[0].evaluate(frame)<.5]
    if not frames or len(frames) != frames[-1]-frames[0]+1:
        return None
    if any((hide[1].evaluate(frame)<.5) != (frames[0]<=frame<=frames[-1]) for frame in range(first,last+1)):
        return None
    return frames[0],frames[-1]


def _piece(curve, first, last):
    keys = sorted(curve.keyframe_points,key=lambda key: key.co.x)
    if not keys or any(k.interpolation not in {'LINEAR','CONSTANT','BEZIER'} for k in keys):
        return None
    existing = {k.co.x for k in keys}
    if any(keys[0].co.x < f < keys[-1].co.x and f not in existing for f in (first,last)):
        return None
    result = [(tuple(k.co),tuple(k.handle_left),tuple(k.handle_right),k.interpolation,k.type)
              for k in keys if first<=k.co.x<=last]
    for f in sorted({first,last}-existing):
        position = (f,curve.evaluate(f))
        result.append((position,position,position,'CONSTANT','KEYFRAME'))
    return sorted(result)


def _signature(rig, mesh):
    # The generated reference mesh has ordinary armature deformation and
    # matching rest transforms. Other props stay attached to their own run.
    return (rig.rotation_mode, tuple(rig.rotation_euler), tuple(rig.rotation_quaternion),
            tuple(rig.rotation_axis_angle), tuple(rig.scale), tuple(rig.delta_scale),
            tuple(rig.delta_rotation_euler), tuple(rig.delta_rotation_quaternion),
            [(b.name,b.parent.name if b.parent else '',tuple(b.matrix_local))
             for b in rig.data.bones],
            tuple(mesh.matrix_basis),
            [tuple(v.co) for v in mesh.data.vertices],
            [tuple(face.vertices) for face in mesh.data.polygons],
            [tuple(material.diffuse_color) if material else None for material in mesh.data.materials])


def _write_curve(bag, channel, keys, *, group=None):
    path,index = channel
    curve = bag.fcurves.new(path,index=index)
    if group is not None:
        curve.group = bag.groups.get(group) or bag.groups.new(group)
    curve.keyframe_points.add(len(keys))
    for key,(point,left,right,lerp,kind) in zip(curve.keyframe_points,keys):
        key.co = point
        key.type = kind
        key.interpolation = lerp
        key.handle_left_type = key.handle_right_type = 'FREE'
        key.handle_left = left
        key.handle_right = right
    curve.update()


def _merge_plan(chain, fps):
    """Validate and assemble channels before touching the scene or either take."""
    if any(signature != chain[0][5] for *_,signature in chain):
        return False
    motion = [{k:v for k,v in rig_curves.items() if k[0] not in VISIBILITY}
              for _,_,rig_curves,*_ in chain]
    if not motion[0] or any(set(curves) != set(motion[0]) for curves in motion[1:]):
        return False
    members = [(segment,first,last) for segment,_,_,first,last,_ in chain]
    short_gaps = [b[1]-a[2]-1 <= VISIBLE_GAP_SECONDS*fps for a,b in zip(members,members[1:])]
    ranges = []
    for i,(_,first,last) in enumerate(members):
        if i and short_gaps[i-1]:
            ranges[-1] = ranges[-1][0],last
        else:
            ranges.append((first,last))
    pieces = {}
    for channel in motion[0]:
        combined = []
        sign = 1
        for i, (_,first,last) in enumerate(members):
            rows = _piece(motion[i][channel],first,last)
            if not rows:
                return False
            if motion[i][channel].data_path.endswith('rotation_quaternion') and i:
                # Independently generated clips may use opposite quaternion
                # signs. Keep interpolation in a short visible gap well-defined.
                path = channel[0]
                before = [motion[i-1][path,j].evaluate(members[i-1][2]) for j in range(4)]
                after = [motion[i][path,j].evaluate(first) for j in range(4)]
                sign = -1 if short_gaps[i-1] and sign*np.dot(before,after)<0 else 1
                if sign<0:
                    rows=[((x,-y),(lx,-ly),(rx,-ry),method,kind) for (x,y),(lx,ly),(rx,ry),method,kind in rows]
            time,left,right,_,kind = rows[-1]
            lerp = 'LINEAR' if i<len(short_gaps) and short_gaps[i] else 'CONSTANT'
            rows[-1] = time,left,right,lerp,kind
            combined.extend(rows)
        pieces[channel] = combined
    # Some assembly passes offset an unkeyed object axis per run. Promote
    # differing constants to the merged action without adding redundant keys.
    for path in ('location','delta_location'):
        for axis in range(3):
            channel = path,axis
            if channel in pieces:
                continue
            values = [float(getattr(rig,path)[axis]) for _,(rig,_),*rest in chain]
            if len(set(values)) == 1:
                continue
            rows = []
            for i,((_,first,last),value) in enumerate(zip(members,values)):
                short = i<len(short_gaps) and short_gaps[i]
                for f in sorted({first,last}):
                    point = f,value
                    rows.append((point,point,point,'LINEAR' if f==last and short else 'CONSTANT','KEYFRAME'))
            pieces[channel] = rows
    return pieces, motion[0], ranges, members


def _bind_plan(rig, mesh, plan):
    import bpy
    pieces, originals, ranges, members = plan
    action = bpy.data.actions.new('OcTap · 分段镜头动作')
    _, bag = new_action_channelbag(action,rig)
    for channel, keys in pieces.items():
        original = originals.get(channel)
        group = original.group if original else None
        _write_curve(bag,channel,keys,group=group.name if group else None)
    _, mesh_bag = new_action_channelbag(bpy.data.actions.new('OcTap · 分段显隐'),mesh)
    visible = [(0,1.)]
    for first,last in ranges:
        visible.extend([(first,0.),(last+1,1.)])
    for holder in (bag,mesh_bag):
        for path in sorted(VISIBILITY):
            _write_curve(holder,(path,0),[(item,item,item,'CONSTANT','KEYFRAME') for item in visible])
    rig[SEGMENTS] = json.dumps(members,separators=(',',':'))


def _merge_chain(chain, fps):
    import bpy
    plan = _merge_plan(chain, fps)
    if not plan:
        return False
    _bind_plan(*chain[0][1], plan)
    for _,(other,child),*rest in chain[1:]:
        bpy.data.objects.remove(child,do_unlink=True)
        bpy.data.objects.remove(other,do_unlink=True)
    return True


def merge(cast, job, fps):
    """Keep per-run solving and key reduction upstream of the native merge."""
    evidence = read_json(Path(job).parent/'cast-evidence.json',{})
    if not ENABLED or not evidence:
        return []
    fragments = Counter((str(shot['id']),str(actor['id'])) for _,_,shot,actor in cast)
    by_shot = {}
    for _,rig,shot,actor in cast:
        if fragments[str(shot['id']),str(actor['id'])]<2:
            continue
        if rig.get('octap_custom_character') or rig.parent or rig.constraints or any(
                actor.get(key) for key in ('schematic','support','hand_supports','complete_partial')):
            continue
        children = rig.children_recursive
        if len(children)!=1 or children[0].type!='MESH' or children[0].find_armature()!=rig:
            continue
        mesh = children[0]
        rig_curves, mesh_curves = _curves(rig),_curves(mesh)
        if set(mesh_curves) != {(path,0) for path in VISIBILITY}:
            continue
        span = _visibility(rig_curves,shot['first']+1,shot['end'])
        if span is None or _visibility(mesh_curves,shot['first']+1,shot['end'])!=span:
            continue
        first,last = span
        with np.load(actor['data'],allow_pickle=False) as pose:
            indices, roots = pose['indices'],pose['root_positions']
            if not np.array_equal(indices[[0,-1]]+shot['first']+1,span):
                continue
            endpoints = roots[[0,-1]].copy()
        with np.load(shot['camera'],allow_pickle=False) as camera:
            views = camera['camera_to_world'][[first-shot['first']-1,last-shot['first']-1]]
        depth = ((views[:,:3,3]-endpoints)*views[:,:3,2]).sum(1)
        if not np.isfinite(depth).all() or np.any(depth<=.001):
            continue
        segment = int(rig['octap_previs_actor_segment'])
        planned,native = by_shot.setdefault(str(shot['id']),([],{}))
        planned.append((segment,actor,first,last,*endpoints))
        native[segment] = segment,(rig,mesh),rig_curves,first,last,_signature(rig,mesh)
    merged = []
    for shot,(planned,native) in by_shot.items():
        for group in playback_groups(shot,planned,evidence,fps):
            chain = [native[i] for i in group]
            if _merge_chain(chain,fps):
                merged.append(dict(shot=shot,segments=group,rig=chain[0][1][0].name))
    return merged
