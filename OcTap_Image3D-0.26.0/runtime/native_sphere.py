"""Owned cutaway repair, leaving the photographed opening and detail in place."""
import numpy as np
import bpy
import bmesh


def _orientation(p,faces,transform):
    """The original surface and warp Jacobian are invariant during repair."""
    expected=np.empty((len(faces),3),np.float64);folded=np.empty(len(faces),bool)
    eps=max(np.ptp(p,axis=0))*1e-5
    for start in range(0,len(faces),65536):
        tri=faces[start:start+65536];a=p[tri]
        old=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
        center=a.mean(1);der=[]
        for axis in range(3):
            delta=np.zeros(3);delta[axis]=eps
            der.append((transform(center+delta)-transform(center-delta))/(2*eps))
        dx,dy,dz=der;cross=np.cross(dy,dz)
        expected[start:start+len(tri)]=old[:,0,None]*cross+old[:,1,None]*np.cross(dz,dx)+old[:,2,None]*np.cross(dx,dy)
        folded[start:start+len(tri)]=np.einsum('ij,ij->i',dx,cross)<=.02
    return expected,folded


def _invalid(p,faces,transform,result,orientation=None):
    expected,folded=orientation if orientation is not None else _orientation(p,faces,transform)
    failures=[]
    for start in range(0,len(faces),65536):
        tri=faces[start:start+65536];b=result[tri]
        new=np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0])
        bad=folded[start:start+len(tri)]|(np.einsum('ij,ij->i',expected[start:start+len(tri)],new)<=0)
        failures.extend((np.flatnonzero(bad)+start).tolist())
    return failures


def deform(source,material_count,core,strength):
    try:
        from . import spherical_parts
    except ImportError:
        import spherical_parts
    transform,report=spherical_parts.mapping(source['vertices'].astype(float),core)
    if transform is None:return None
    fun=lambda p:p+(transform(p)-p)*strength
    p=source['vertices'].astype(float);f=source['faces'];new=fun(p);desired=new.copy()
    orientation=_orientation(p,f,fun)
    epsilon=max(np.ptp(p,axis=0))*1e-5
    for iteration in range(32):
        new=new.astype('<f4').astype(float)
        bad=_invalid(p,f,fun,new,orientation)
        if not bad:break
        tri=f[bad];a=p[tri];b=new[tri];center=a.mean(1);der=[]
        old=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
        for axis in range(3):
            delta=np.zeros(3);delta[axis]=epsilon
            der.append((fun(center+delta)-fun(center-delta))/(2*epsilon))
        dx,dy,dz=der
        expected=old[:,0,None]*np.cross(dy,dz)+old[:,1,None]*np.cross(dz,dx)+old[:,2,None]*np.cross(dx,dy)
        lengths=np.linalg.norm(expected,axis=1);expected/=np.maximum(lengths[:,None],1e-20)
        x1,y1=(b[:,1,:2]-b[:,0,:2]).T;x2,y2=(b[:,2,:2]-b[:,0,:2]).T
        ex,ey,ez=expected.T
        coefficient=np.stack((ex*(y2-y1)+ey*(x1-x2),ey*x2-ex*y2,ex*y1-ey*x1),axis=1)
        actual=np.einsum('ij,ij->i',expected,np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0]))
        margin=np.maximum(lengths*1e-7,np.sum(abs(coefficient),axis=1)*max(np.ptp(p,axis=0))*2e-7)
        step=(margin-actual)/np.maximum(np.sum(coefficient**2,axis=1),1e-20)
        correction=step[:,None]*coefficient
        change=np.zeros(len(p));count=np.zeros(len(p))
        np.add.at(change,tri.ravel(),correction.ravel());np.add.at(count,tri.ravel(),1)
        new[:,2]+=change/np.maximum(count,1)
        if np.max(abs(new-desired))>max(np.ptp(p,axis=0))*.005:return None
    else:return None
    value=dict(source,vertices=new.astype('<f4'));value.pop('normals',None)
    report.update(applied=True,resolved='SPHERE',effective_strength=strength,topology_preserved=True,
                  local_guard_iterations=iteration,local_adjustment=float(np.max(abs(new-desired))),
                  dimensions_before=np.ptp(p,axis=0).tolist(),dimensions_after=np.ptp(new,axis=0).tolist())
    return value,report


def correct_core(source,core,strength):
    """Correct the core after the independently guarded shell deformation."""
    try:
        from . import spherical_parts
    except ImportError:
        import spherical_parts
    p=source['vertices'].astype(float);faces=source['faces']
    mapping,report=spherical_parts.front_core_mapping(p,core)
    if mapping is None:return source,report
    fun=lambda v:v+(mapping(v)-v)*strength
    desired=fun(p);new=desired.copy();span=max(np.ptp(p,axis=0));epsilon=span*1e-5
    orientation=_orientation(p,faces,fun)
    for iteration in range(32):
        new=new.astype('<f4').astype(float)
        bad=_invalid(p,faces,fun,new,orientation)
        if not bad:break
        tri=faces[bad];a=p[tri];b=new[tri];center=a.mean(1)
        old=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);der=[]
        for axis in range(3):
            delta=np.zeros(3);delta[axis]=epsilon
            der.append((fun(center+delta)-fun(center-delta))/(2*epsilon))
        dx,dy,dz=der
        expected=old[:,0,None]*np.cross(dy,dz)+old[:,1,None]*np.cross(dz,dx)+old[:,2,None]*np.cross(dx,dy)
        lengths=np.linalg.norm(expected,axis=1);expected/=np.maximum(lengths[:,None],1e-20)
        x1,y1=(b[:,1,:2]-b[:,0,:2]).T;x2,y2=(b[:,2,:2]-b[:,0,:2]).T
        ex,ey,ez=expected.T
        coefficient=np.stack((ex*(y2-y1)+ey*(x1-x2),ey*x2-ex*y2,ex*y1-ey*x1),axis=1)
        actual=np.einsum('ij,ij->i',expected,np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0]))
        margin=np.maximum(lengths*1e-7,np.sum(abs(coefficient),axis=1)*span*2e-7)
        step=(margin-actual)/np.maximum(np.sum(coefficient**2,axis=1),1e-20)
        change=np.zeros(len(p));count=np.zeros(len(p))
        np.add.at(change,tri.ravel(),(step[:,None]*coefficient).ravel());np.add.at(count,tri.ravel(),1)
        new[:,2]+=change/np.maximum(count,1)
        if np.max(abs(new-desired))>span*.005:
            return source,dict(report,applied=False,reason='core local foldover guard')
    else:return source,dict(report,applied=False,reason='core local guard did not converge')
    result=dict(source,vertices=new.astype('<f4'));result.pop('normals',None)
    report.update(applied=True,effective_strength=strength,local_guard_iterations=iteration,
                  local_adjustment=float(np.max(abs(new-desired))))
    return result,report


def core_clearance(source,material_count,core,core_report):
    """Separate a photographed core from a narrow inferred front bridge.

    This changes topology. Call only for an evidenced cutaway cavity, never
    for arbitrary spherical objects or characters.
    """
    try:
        from . import native_mesh,mesh_asset
    except ImportError:
        import native_mesh,mesh_asset
    cx,cy,r=map(float,core);equator=float(core_report['center'][2])
    bottom=equator-r*1.1;top=float(source['vertices'][:,2].max()+r)
    inner=r*.98;outer=r*1.08;count=192
    vertices=[];faces=[]
    for radius,z in ((outer,bottom),(outer,top),(inner,bottom),(inner,top)):
        for angle in np.linspace(0,2*np.pi,count,endpoint=False):
            vertices.append((cx+radius*np.cos(angle),cy+radius*np.sin(angle),z))
    for i in range(count):
        j=(i+1)%count
        faces.extend(((i,j,count+j,count+i),(2*count+i,3*count+i,3*count+j,2*count+j),
                      (i,2*count+i,2*count+j,j),(count+i,count+j,3*count+j,3*count+i)))
    obj=native_mesh.object_from_mesh(source,material_count);cutter=None;ball=None;core_obj=None
    try:
        # Keep the measured core inside its spherical envelope. Remove the
        # old fused floor separately; a tube alone leaves a disc on the ball.
        core_obj=native_mesh.object_from_mesh(source,material_count)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=128,ring_count=64,radius=inner,location=(cx,cy,equator))
        ball=bpy.context.object
        for selected in bpy.context.selected_objects:selected.select_set(False)
        core_obj.select_set(True);bpy.context.view_layer.objects.active=core_obj
        modifier=core_obj.modifiers.new('ISB Core Envelope','BOOLEAN');modifier.operation='INTERSECT'
        modifier.solver='EXACT';modifier.object=ball
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        modifier=core_obj.modifiers.new('ISB Core Triangles','TRIANGULATE');bpy.ops.object.modifier_apply(modifier=modifier.name)
        isolated=native_mesh.mesh_from_object(core_obj)
        if len(isolated['faces'])<500:raise ValueError('无法可靠分离内球')
        maximum=float(np.linalg.norm(isolated['vertices']-(cx,cy,equator),axis=1).max())
        if maximum>inner+r*.005:raise ValueError('分离后内球超出圆度约束')
        # Solid cylinder removes old bridges in the photographed core area.
        vertices=vertices[:2*count]
        faces=[(i,(i+1)%count,count+(i+1)%count,count+i) for i in range(count)]
        faces.extend((tuple(range(count-1,-1,-1)),tuple(range(count,2*count))))
        data=bpy.data.meshes.new('ISB Core Clearance');data.from_pydata(vertices,[],faces);data.update()
        cutter=bpy.data.objects.new('ISB Core Clearance',data);bpy.context.collection.objects.link(cutter)
        for selected in bpy.context.selected_objects:selected.select_set(False)
        obj.select_set(True);bpy.context.view_layer.objects.active=obj
        modifier=obj.modifiers.new('ISB Core Clearance','BOOLEAN');modifier.operation='DIFFERENCE'
        modifier.solver='EXACT';modifier.object=cutter
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        modifier=obj.modifiers.new('ISB Core Triangles','TRIANGULATE');bpy.ops.object.modifier_apply(modifier=modifier.name)
        if len(obj.data.polygons)>mesh_asset.SOURCE_FACES:raise ValueError('内球间隙处理超过源网格预算')
        shell=native_mesh.mesh_from_object(obj)
        value=dict(vertices=np.concatenate((shell['vertices'],isolated['vertices'])),
                   faces=np.concatenate((shell['faces'],isolated['faces']+len(shell['vertices']))),
                   material_indices=np.concatenate((shell['material_indices'],isolated['material_indices'])),
                   uv_sets={key:np.concatenate((shell['uv_sets'][key],isolated['uv_sets'][key]))
                            for key in shell['uv_sets'].keys() & isolated['uv_sets'].keys()})
        if 'colors' in shell and 'colors' in isolated:value['colors']=np.concatenate((shell['colors'],isolated['colors']))
        if len(value['faces'])>mesh_asset.SOURCE_FACES:raise ValueError('内球分离超过源网格预算')
        p=source['vertices'];q=value['vertices']
        # The rear wall is outside the cutter. Do not silently sacrifice it.
        protected=p[p[:,2]<bottom-r*.02]
        before=set(map(tuple,np.round(protected,6)))
        after=set(map(tuple,np.round(q[q[:,2]<bottom-r*.02],6)))
        if not before.issubset(after):raise ValueError('内球分离改变了保护后壁')
        from mathutils import Vector
        hit,location,*_=core_obj.ray_cast(Vector((cx,cy,top+r)),Vector((0,0,-1)))
        if not hit or location.z<equator+r*.5:raise ValueError('内球分离未保留内球正面')
        return value,dict(applied=True,method='measured core clipped to sphere; local bridge clearance',
                          inferred_geometry=True,topology_preserved=False,inner_radius=inner,
                          outer_radius=outer,depth_interval=[bottom,top],rear_vertices_preserved=True,
                          maximum_core_radius=maximum,core_and_shell_vertices_separate=True)
    finally:
        for item in (cutter,ball,core_obj,obj):
            if item:
                data=item.data;bpy.data.objects.remove(item,do_unlink=True);bpy.data.meshes.remove(data)


def rear_shell(source,material_count,report,surface_tile=None):
    """Fill only a missing rear cavity; a sphere with an existing back is untouched."""
    try:
        from . import native_mesh,mesh_asset
    except ImportError:
        import native_mesh,mesh_asset
    from mathutils import Vector
    cx,cy=report['center'];radius=report['radius'];obj=native_mesh.object_from_mesh(source,material_count);cap=None
    try:
        # Above the inner core, a cutaway should expose the rear inner wall.
        sample=Vector((cx,cy+radius*.3,-radius*2))
        hit,location,*_=obj.ray_cast(sample,Vector((0,0,1)))
        if hit and location.z < -radius*.65:return source,dict(applied=False,reason='rear wall already present')
        rings=48;count=192;vertices=[];faces=[]
        # Rear cap overlaps the inner edge of the surviving shell. It stops well
        # behind the photographed front rim and never covers the core.
        outer=radius*.985;inner=outer-radius*.11;edge=radius*.78
        for rad in (outer,inner):
            for rho in np.linspace(0,edge,rings):
                for angle in np.linspace(0,2*np.pi,count,endpoint=False):
                    vertices.append((cx+rho*np.cos(angle),cy+rho*np.sin(angle),-np.sqrt(rad*rad-rho*rho)))
        layer=rings*count
        try:
            from . import native_surface
        except ImportError:
            import native_surface
        vertices=np.asarray(vertices)
        vertices[:layer],detail=native_surface.rear_relief(vertices[:layer],report,surface_tile)
        for side in range(2):
            for row in range(rings-1):
                for i in range(count):
                    a=side*layer+row*count+i;b=side*layer+row*count+(i+1)%count
                    face=(a,b,b+count,a+count);faces.append(face if side==0 else face[::-1])
        for i in range(count):
            a=(rings-1)*count+i;b=(rings-1)*count+(i+1)%count
            faces.append((a,a+layer,b+layer,b))
        data=bpy.data.meshes.new('ISB Rear Shell');data.from_pydata(vertices,[],faces);data.update()
        cap=bpy.data.objects.new('ISB Rear Shell',data);bpy.context.collection.objects.link(cap)
        bm=bmesh.new()
        try:
            bm.from_mesh(data);bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=radius*1e-6)
            bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(data)
        finally:bm.free()
        for selected in bpy.context.selected_objects:selected.select_set(False)
        obj.select_set(True);bpy.context.view_layer.objects.active=obj
        modifier=obj.modifiers.new('ISB Rear Shell','BOOLEAN');modifier.operation='UNION';modifier.solver='EXACT';modifier.object=cap
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        modifier=obj.modifiers.new('ISB Rear Triangles','TRIANGULATE');bpy.ops.object.modifier_apply(modifier=modifier.name)
        if len(obj.data.polygons)>mesh_asset.SOURCE_FACES:raise ValueError('球壳修正超过源网格预算')
        value=native_mesh.mesh_from_object(obj);value.pop('normals',None)
        original_front=np.unique(source['vertices'][source['vertices'][:,2]>=0],axis=0)
        final_front=np.unique(value['vertices'][value['vertices'][:,2]>=0],axis=0)
        if not np.array_equal(original_front,final_front):raise ValueError('球壳后侧处理改变了正面切口')
        hit,location,*_=obj.ray_cast(sample,Vector((0,0,1)))
        if not hit or location.z>-radius*.65:raise ValueError('球壳后侧校验失败')
        return value,dict(applied=True,method='missing rear spherical shell',wall=radius*.11,
                          rear_depth=float(location.z),inferred_geometry=True,front_vertices_preserved=True,detail=detail)
    finally:
        for item in (cap,obj):
            if item:
                data=item.data;bpy.data.objects.remove(item,do_unlink=True);bpy.data.meshes.remove(data)
