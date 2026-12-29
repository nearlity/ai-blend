"""Closed components of the native FK bind meshes used for contact trials."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from .base_bodies import MODEL_TO_BODY, NAMES

ARMS = ({16, 18, 20, 22}, {17, 19, 21, 23})
_DIRECTIONS = ((1., .071, .039), (.033, 1., .091), (.047, .109, 1.))


def _components(faces):
    links = defaultdict(set)
    for face in faces:
        for a, b in zip(face, (*face[1:], face[0])):
            links[a].add(b)
            links[b].add(a)
    part = {}
    for i in links:
        if i in part:
            continue
        group = i
        part[i] = group
        queue = [i]
        while queue:
            for j in links[queue.pop()]:
                if j not in part:
                    part[j] = group
                    queue.append(j)
    topology = defaultdict(list)
    for f in faces:
        topology[part[f[0]]].append(f)
    for subset in topology.values():
        edge_counts = Counter(tuple(sorted((a, b))) for f in subset for a, b in zip(f, (*f[1:], f[0])))
        indices = sorted({i for poly in subset for i in poly})
        local = {i: j for j, i in enumerate(indices)}
        polygons = [tuple(local[i] for i in face) for face in subset]
        yield indices, polygons, set(edge_counts.values()) == {2}


def bind(rig, rest):
    """Keep source polygons and all native skin weights, including the arm caps."""
    result = []
    for mesh in getattr(rig, 'children', ()):
        if mesh.type != 'MESH' or mesh.find_armature() != rig:
            continue
        groups = {vg.index: NAMES.index(vg.name) for vg in mesh.vertex_groups if vg.name in NAMES}
        vertices = mesh.data.vertices
        faces = [tuple(face.vertices) for face in mesh.data.polygons]
        transform = getattr(mesh, 'matrix_local', None)
        coords = np.asarray([tuple(transform @ v.co if transform is not None else v.co)
                             for v in vertices]) @ MODEL_TO_BODY
        weights = np.zeros((len(vertices), len(NAMES)))
        for v in vertices:
            for item in v.groups:
                if item.group in groups:
                    weights[v.index, groups[item.group]] = item.weight
        for ix, topology, closed in _components(faces):
            w = weights[ix]
            if not np.all(w.sum(axis=1) > 1.e-6):
                continue
            w /= w.sum(axis=1, keepdims=True)
            bone = int(w.sum(axis=0).argmax())
            used = np.flatnonzero(w.sum(axis=0) > 1.e-7)
            side = next((i for i, bones in enumerate(ARMS) if bone in bones), None)
            edges = sorted({tuple(sorted((a, b))) for face in topology
                            for a, b in zip(face, (*face[1:], face[0]))})
            result.append(dict(bone=bone, side=side, topology=topology, closed=closed, edges=edges,
                               weights=w[:, used], bones=used,
                               offsets=coords[np.array(ix), None] - rest[used][None]))
    return result


def skin(binding, rotations, joints):
    """Evaluate the same linear skin transforms used by the bound FK mesh."""
    result = []
    for part in binding:
        bones = part['bones']
        corners = np.einsum('kij,vkj->vki', rotations[bones], part['offsets']) + joints[bones]
        vertices = (corners * part['weights'][..., None]).sum(axis=1)
        result.append(dict(part, vertices=vertices, bounds=np.stack((vertices.min(0), vertices.max(0)))))
    return result


def _tree(part):
    from mathutils.bvhtree import BVHTree

    if 'tree' not in part:
        part['tree'] = BVHTree.FromPolygons(part['vertices'].tolist(), part['topology'])
    return part['tree']


def _inside(tree, point):
    from mathutils import Vector

    for axis in _DIRECTIONS:
        direction = Vector(axis).normalized()
        cursor = Vector(point)
        hits = 0
        for _ in range(128):
            hit, _, _, _ = tree.ray_cast(cursor, direction)
            if hit is None:
                break
            hits += 1
            cursor = hit + direction * 2.e-5
        if hits % 2 == 0:
            return False
    return True


def _bounds_intersect(first, second):
    low = np.maximum(first['bounds'][0], second['bounds'][0])
    high = np.minimum(first['bounds'][1], second['bounds'][1])
    return bool((high > low + 1.e-6).all())


def _samples(part):
    if 'samples' not in part:
        p = part['vertices']
        edge_mid = p[np.asarray(part['edges'])].mean(axis=1)
        centers = np.asarray([p[list(face)].mean(axis=0) for face in part['topology']])
        part['samples'] = np.concatenate((p, edge_mid, centers))
    return part['samples']


_BLOCK_TRIANGLES = np.asarray(list(combinations(range(8),3)),int)


def _arm_planes(part):
    """Convex arm blocks allow an inexpensive interior check over whole faces."""
    if 'arm_planes' not in part:
        vertices = part['vertices']
        # Tapered, mildly twisted blocks may have concave face diagonals.
        # Use supporting planes of their hull as a conservative envelope.
        a,b,c = vertices[_BLOCK_TRIANGLES].transpose(1,0,2)
        axes = np.cross(b-a,c-a)
        norm = np.linalg.norm(axes,axis=1)
        axes /= np.maximum(1.e-9,norm)[:,None]
        axes[(axes*(vertices.mean(0)-a)).sum(1)>0.] *= -1.
        limits = (axes*a).sum(1)
        valid = ((vertices@axes.T-limits).max(0) <= 1.e-7) & (norm>1.e-9)
        part['arm_planes'] = (axes[valid],limits[valid]) if valid.any() else None
    return part['arm_planes']


_FACE_GRID = np.asarray([(a,b,8-a-b) for a in range(9) for b in range(9-a)],float)/8.


def block_arm_depth(left,right):
    """Supplement sparse BVH witnesses. Never replace the existing test."""
    if any(not part['closed'] or len(part['vertices'])!=8 for part in (left,right)):
        return 0.
    if not _bounds_intersect(left,right):
        return 0.
    peak = 0.
    for source,target in ((left,right),(right,left)):
        planes = _arm_planes(target)
        if planes is None:
            continue
        if 'arm_interior_grid' not in source:
            tris = [(f[0],f[i],f[i+1]) for f in source['topology'] for i in range(1,len(f)-1)]
            source['arm_interior_grid'] = (_FACE_GRID @ source['vertices'][tris]).reshape(-1,3)
        normals,distances = planes
        depths = distances-source['arm_interior_grid']@normals.T
        peak = max(peak,float(np.max(np.min(depths,axis=1))))
    return peak


def deepest(first, second, *, seam=None):
    """Confirm interior samples with three rays across a closed component."""
    if not _bounds_intersect(first, second):
        return 0.
    result = 0.
    for own, other in ((first, second), (second, first)):
        if not other['closed']:
            # Accessories with an open topology cannot define an interior.
            continue
        points = _samples(own)
        within = ((points >= other['bounds'][0]) & (points <= other['bounds'][1])).all(axis=1)
        if seam is not None:
            center, radius = seam
            within &= np.linalg.norm(points - center, axis=1) > radius
        if not within.any():
            continue
        other_tree = _tree(other)
        for point in points[within]:
            near, _, _, distance = other_tree.find_nearest(point.tolist())
            if near is not None and distance > max(result, 1.e-5) and _inside(other_tree, point.tolist()):
                result = float(distance)
    return result


def arm_depth(body, peer, side, shoulder, seam_radius):
    """Measure a hand and both connecting limbs against both full characters."""
    checks = []
    for part in body:
        if part['side'] != side:
            continue
        for other in peer:
            depth = deepest(part, other)
            if depth > 0.:
                checks.append((depth, 'peer', part['bone'], other['bone']))
        for other in body:
            if other['side'] == side:
                continue
            torso_socket = (part['bone'] == 16 + side and other['bone'] in (0, 3, 6, 9, 13, 14))
            seam = (shoulder, seam_radius) if torso_socket else None
            depth = deepest(part, other, seam=seam)
            if depth > 0.:
                checks.append((depth, 'self', part['bone'], other['bone']))
    return max(checks, default=(0., '', -1, -1))

