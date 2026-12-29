"""Open a supported vessel mouth and build its inner wall in an owned CPU stage."""
import math
import bpy
import bmesh
import numpy as np
from mathutils import Vector


def open_vessel(source, material_count, cavity):
    try:
        from . import native_mesh, mesh_asset
    except ImportError:
        import native_mesh, mesh_asset
    obj = native_mesh.object_from_mesh(source, material_count)
    cutter = None
    height = cavity['top']-cavity['bottom']
    cx, cz = cavity['center']
    origin = Vector((cx, cavity['top']+height, cz))
    direction = Vector((0, -1, 0))
    try:
        hit, location, *_ = obj.ray_cast(origin, direction)
        if not hit or location.y < cavity['top']-height*.35:
            return source, dict(applied=False, reason='existing open interior')
        floor = cavity['bottom']+max(cavity['wall']*1.5, height*.08)
        t = np.linspace(floor, cavity['top'], 48)
        radii = np.interp(t, cavity['levels'], cavity['radii'])-cavity['wall']
        radii = np.minimum(radii, cavity['rim_radius']*.85)
        if radii.min() < height*.035:
            return source, dict(applied=False, reason='insufficient wall clearance')
        # Extend the cutter above every decorative lip. Its bottom closes the
        # vessel, not the mouth. Original exterior detail remains outside it.
        t = np.r_[t, cavity['top']+height*.4]
        radii = np.r_[radii, radii[-1]]
        count = 128
        angle = np.linspace(0, 2*math.pi, count, endpoint=False)
        vertices = [(cx+r*math.cos(a), y, cz+r*math.sin(a)) for y,r in zip(t,radii) for a in angle]
        faces = []
        for row in range(len(t)-1):
            for i in range(count):
                a=row*count+i; b=row*count+(i+1)%count
                faces.append((a,b,b+count,a+count))
        faces.extend([tuple(range(count-1,-1,-1)),tuple(range((len(t)-1)*count,len(t)*count))])
        data=bpy.data.meshes.new('ISB Cavity Cutter');data.from_pydata(vertices,[],faces);data.update()
        cutter=bpy.data.objects.new('ISB Cavity Cutter',data);bpy.context.collection.objects.link(cutter)
        bm=bmesh.new()
        try:
            bm.from_mesh(data);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(data)
        finally:bm.free()
        # A separate owned material keeps generated inner faces independent of
        # an exterior photo/UV. The following appearance stage bakes the result.
        for material in obj.data.materials:data.materials.append(material)
        inner=bpy.data.materials.new('ISB Vessel Interior')
        data.materials.append(inner);obj.data.materials.append(inner)
        data.polygons.foreach_set('material_index',np.full(len(data.polygons),material_count,dtype=np.int32))
        for selected in bpy.context.selected_objects:selected.select_set(False)
        obj.select_set(True);bpy.context.view_layer.objects.active=obj
        modifier=obj.modifiers.new('ISB Vessel Cavity','BOOLEAN')
        modifier.operation='DIFFERENCE';modifier.solver='EXACT';modifier.object=cutter
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        triangulate=obj.modifiers.new('ISB Cavity Triangles','TRIANGULATE')
        bpy.ops.object.modifier_apply(modifier=triangulate.name)
        obj.data.validate(clean_customdata=False);obj.data.update()
        if len(obj.data.polygons)>mesh_asset.SOURCE_FACES or len(obj.data.vertices)>mesh_asset.SOURCE_VERTICES:
            raise ValueError('罐体内壁超过源网格预算')
        hit, location, *_ = obj.ray_cast(origin, direction)
        if not hit or location.y > cavity['top']-height*.35 or location.y < cavity['bottom']:
            raise ValueError('罐口校验未通过')
        # Verify several rays, not just one point at the centre of the lid.
        depths=[]
        for dx,dz in [(0,0),(.3,0),(-.3,0),(0,.3),(0,-.3)]:
            start=origin+Vector((dx*radii[-1],0,dz*radii[-1]))
            ok,at,*_=obj.ray_cast(start,direction)
            if not ok or at.y > cavity['top']-height*.3:
                raise ValueError('罐口内部仍有封面')
            depths.append(float(cavity['top']-at.y))
        result=native_mesh.mesh_from_object(obj)
        result.pop('normals',None)
        return result, dict(applied=True, method='owned-mesh-cavity', wall=cavity['wall'],
            floor=float(location.y), ray_depths=depths, added_inner_faces=int(np.sum(result['material_indices']==material_count)))
    finally:
        for item in (cutter,obj):
            if item is not None:
                data=item.data;bpy.data.objects.remove(item,do_unlink=True)
                if data.users==0:bpy.data.meshes.remove(data)
