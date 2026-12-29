"""Finish a marked pickup using the stock body and its original tyre positions."""
import math


def apply(mesh, dimensions, quarter_turn=0):
    import bmesh
    from .compat import solid_material
    from .set_parts import catalog

    asset = catalog()['vehicle.pickup']
    if (mesh.get('octap_patrol_pickup') or len(mesh.vertices) != sum(
            len(piece['vertices']) for piece in asset['meshes'])):
        return
    width, length, height = dimensions
    if quarter_turn % 2:
        width, length = length, width
    angle = math.pi * quarter_turn / 2
    c, s = math.cos(angle), math.sin(angle)

    def local(point):
        x, y, z = point
        return (c*x*width-s*y*length, s*x*width+c*y*length, (z-.5)*height)

    def material(name, rgb, metal=0.):
        mat = solid_material('皮卡 · '+name, (*rgb,1.), metallic=metal)
        mesh.materials.append(mat)
        return len(mesh.materials)-1

    paint = material('白色车漆', (.66,.68,.69), .22)
    dark = material('窗框与踏板', (.035,.042,.050))
    alloy = material('轮毂', (.38,.41,.44), .68)
    marker = material('高位刹车灯', (.50,.018,.012))
    lens = material('尾灯透镜', (.39,.011,.012), .16)
    reverse_light = material('倒车灯', (.65,.68,.64), .20)
    editor = bmesh.new()
    try:
        editor.from_mesh(mesh)
        editor.verts.ensure_lookup_table()
        editor.faces.ensure_lookup_table()
        # Retain the catalog mesh, narrowing the lower body slightly to clear
        # the tyre sidewalls. Incline the windscreen and move the back of the
        # cab forward of the bed. Vertex order is supplied by the stock mesh.
        zmid = asset['dimensions'][2]/2
        offset = face_offset = 0
        for i, part in enumerate(asset['meshes']):
            for j, (x,y,z) in enumerate(part['vertices']):
                if i == 0:
                    editor.verts[offset+j].co = local((x/1.95*.94, y/5.3, z/(2*zmid)))
                elif i == 1:
                    high = z > 1.3
                    front = y > 1.1
                    yfrac = (.155 if high else .283) if front else (-.105 if high else -.129)
                    editor.verts[offset+j].co = local((math.copysign(.426 if high else .486,x),
                                                        yfrac,.988 if high else .536))
            for face in list(editor.faces)[face_offset:face_offset+len(part['faces'])]:
                if i < 5 and face.material_index == 0:
                    face.material_index = paint
            offset += len(part['vertices'])
            face_offset += len(part['faces'])

        def solid(points, faces, slot):
            verts = [editor.verts.new(local(p)) for p in points]
            for face in faces:
                editor.faces.new([verts[k] for k in face]).material_index = slot

        cube_faces = ((0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7))
        def box(x,y,z,dx,dy,dz,slot):
            pts=[(x+a*dx/2,y+b*dy/2,z+h*dz/2) for h in (-1,1)
                 for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))]
            solid(pts,cube_faces,slot)

        # The stock tailgate is recessed. Continue its painted panel to the
        # rear lamps and bumper, retaining an open bed above the top edge.
        box(0,-.473,.551,.952,.054,.32,paint)
        box(0,-.501,.675,.11,.008,.025,dark)
        box(0,-.500,.495,.16,.009,.058,alloy)
        box(0,.351,.493,.93,.255,.084,paint)
        box(0,.490,.439,.46,.028,.082,dark)
        box(0,-.100,.981,.12,.022,.033,marker)
        for side in (-1,1):
            # The bed flank meets the cab belt line, above the wheel arches.
            box(side*.475,-.30,.607,.027,.368,.205,paint)
            box(side*.482,-.455,.561,.014,.078,.271,dark)
            box(side*.491,-.450,.583,.012,.066,.202,lens)
            box(side*.491,-.451,.455,.012,.060,.029,reverse_light)
            # The visible strip of painted sheet below the window spans the
            # wheel-free part of the side. Leave the wheel contact silhouette open.
            box(side*.477,.027,.552,.023,.438,.084,paint)
            box(side*.49,.063,.365,.029,.408,.030,dark)
            box(side*.486,.004,.576,.013,.042,.017,dark)
            box(side*.486,.195,.576,.013,.041,.017,dark)
            # Link the side mirror to the A-pillar at both ends.
            solid([(side*x,y+dy,z+dz) for x,y,z in ((.44,.205,.719),(.543,.210,.795))
                   for dy,dz in ((-.009,-.014),(.009,-.014),(.009,.014),(-.009,.014))],
                  cube_faces,dark)
            for lower,upper in ((-.123,-.104),(.059,.050),(.269,.151)):
                ywidth=.015 if lower<.2 else .013
                corners=[(side*(x+.002),y,z) for x,y,z in (
                    (.484,lower-ywidth,.560),(.484,lower+ywidth,.560),
                    (.426,upper+ywidth,.979),(.426,upper-ywidth,.979))]
                solid(corners,[(0,1,2,3)],paint if lower<0 else dark)
            # Rack and cab rails follow the same body in front, side and rear views.
            box(side*.365,.022,1.008,.018,.228,.027,dark)
            for axle in (-.32,.32):
                # Hub centres come directly from the stock wheel bounds.
                points=[]
                for x in (side*.498,side*.507):
                    for k in range(20):
                        t=2*math.pi*k/20
                        points.append((x,axle+.217*height/length*.57*math.cos(t),
                                       .39/asset['dimensions'][2]+.217*.57*math.sin(t)))
                faces=[tuple(range(20)),tuple(reversed(range(20,40)))]
                faces.extend((k,(k+1)%20,(k+1)%20+20,k+20) for k in range(20))
                solid(points,faces,alloy)
                for k in range(6):
                    t=k*math.pi/3
                    cy=axle+.067*height/length*math.cos(t)
                    cz=.39/asset['dimensions'][2]+.067*math.sin(t)
                    pts=[(side*.508,cy+.026*height/length*math.cos(t+a),cz+.026*math.sin(t+a))
                         for a in (0,1.26,2.51,3.77,5.03)]
                    solid(pts,[(0,1,2,3,4)],dark)
        for y in (-.067,.106):
            box(0,y,1.017,.76,.011,.019,dark)
        editor.normal_update()
        editor.to_mesh(mesh)
        mesh.update()
        mesh['octap_patrol_pickup'] = True
    finally:
        editor.free()
