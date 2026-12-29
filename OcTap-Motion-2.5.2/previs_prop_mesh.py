"""Editable, metric prop templates. Local +Z points from grip to observed tip."""
from math import cos, sin, pi, tau
import bpy
from mathutils import Vector

HUB_Z = .74
RADIUS = .545
SPOKES = 8
SECTORS = 7
RINGS = (0., .10, .20, .325, .45, .54, .60, .65, .74, .825, .915, 1.)


def _linear(rgb):
    x = [float(int(rgb[i:i+2], 16))/255 for i in (0, 2, 4)]
    return tuple(v / 12.92 if v <= .04045 else ((v+.055)/1.055)**2.4 for v in x) + (1.,)


def _material(key, rgb, roughness=.52, metallic=0.):
    label = "M_Held_" + key + "_" + rgb
    mat = bpy.data.materials.get(label)
    if mat and mat.get('octap_prop_surface') == 1:
        return mat
    mat = bpy.data.materials.new(label)
    mat['octap_prop_surface'] = 1
    mat.diffuse_color = _linear(rgb)
    mat.roughness = roughness
    mat.metallic = metallic
    mat.use_nodes = True
    shader = next(node for node in mat.node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
    shader.inputs['Base Color'].default_value = mat.diffuse_color
    shader.inputs['Metallic'].default_value = metallic
    shader.inputs['Roughness'].default_value = roughness
    if key.startswith('Cloth') and shader.inputs.get('Sheen Weight'):
        shader.inputs['Sheen Weight'].default_value = .14
    return mat


class _Geometry:
    def __init__(self):
        self.verts, self.faces, self.slots, self.smooth = [], [], [], []

    def point(self, p):
        self.verts.append(tuple(p))
        return len(self.verts)-1

    def face(self, ids, material=0, smooth=True):
        self.faces.append(tuple(ids))
        self.slots.append(material)
        self.smooth.append(smooth)

    def sweep(self, coords, radius, sides=8, *, material=0):
        """Parallel-transport a round profile along a planar rib or hook."""
        path = [Vector(p) for p in coords]
        axes = [(b-a).normalized() for a,b in zip(path, path[1:])]
        tangents = [axes[0]] + [(a+b).normalized() for a,b in zip(axes, axes[1:])] + [axes[-1]]
        u = tangents[0].orthogonal().normalized()
        previous = None
        for k,(p,t) in enumerate(zip(path, tangents)):
            u = (u-t*t.dot(u)).normalized()
            v = t.cross(u)
            r = radius[k] if isinstance(radius,(tuple,list)) else radius
            row = [self.point(p + r*(cos(tau*i/sides)*u + sin(tau*i/sides)*v)) for i in range(sides)]
            if previous is None:
                self.face(row[::-1],material,False)
            else:
                for i in range(sides):
                    self.face((previous[i-1],previous[i],row[i],row[i-1]),material)
            previous = row
        self.face(previous,material,False)

    def post(self, z, radius, sides=16, material=0):
        self.sweep([(0.,0.,p) for p in z],radius,sides,material=material)

    def attach(self, collection, root, title, *materials):
        label = 'SM_' + title + '_' + root.name
        mesh = bpy.data.meshes.new(label)
        mesh.from_pydata(self.verts,[],self.faces)
        for mat in materials:
            mesh.materials.append(mat)
        for poly,slot,flag in zip(mesh.polygons,self.slots,self.smooth):
            poly.material_index = slot
            poly.use_smooth = flag
        mesh.update()
        ob = bpy.data.objects.new(label,mesh)
        collection.objects.link(ob)
        ob.parent = root
        ob.color = materials[0].diffuse_color
        ob['octap_prop_part'] = title
        return ob


def _gore(i, t, fraction=0., *, folding):
    a = (i+.5)*tau/SPOKES
    b = a + tau/SPOKES
    x = (1.-fraction)*cos(a)+fraction*cos(b)
    y = (1.-fraction)*sin(a)+fraction*sin(b)
    bow = sin(pi*fraction)
    hem = RADIUS*t - .006*bow*t**5
    curve = (.081*t+.049*t*t+.244*max(t-.60,0.)) if folding else (.068*t+.173*t*t)
    height = HUB_Z+.008-curve+.010*bow*sin(t*pi)
    return Vector((hem*x,hem*y,height))



def _tint(color, factor=1.):
    return ''.join(f'{max(0, min(255, round(v*255*factor))):02X}' for v in color[:3])


def _root(collection, name):
    root = bpy.data.objects.new(name, None)
    collection.objects.link(root)
    root.empty_display_type = 'PLAIN_AXES'
    root.empty_display_size = .065
    return root


def _umbrella(collection, name, color, folding):
    cloth = _material('Cloth', _tint(color, 1.18), .68)
    lining = _material('Cloth', _tint(color, 1.14), .68)
    seam = _material('Binding', _tint(color, .82), .52)
    metal = _material('Hardware', '292838' if folding else '191B20', .39,.52)
    trim = _material('Trim', '6C6874' if folding else 'AC7D3D',.30,.6)
    lacquer = _material('Grip', '302C36' if folding else 'C4924E', .36)
    shaftmat = _material('Stick', '38363F' if folding else 'C69650', .40,.23 if folding else .0)
    root = _root(collection, name)
    root['umbrella_variant'] = 'folding' if folding else 'walking'
    root['grip_to_hub_m'] = HUB_Z
    root['canopy_radius_m'] = RADIUS
    root['rig_notes'] = '握点位于原点，局部 Z 轴指向伞顶。'
    canopy, seams, ribs, struts, sockets = [_Geometry() for _ in range(5)]
    apex = canopy.point((0.,0.,HUB_Z+.008))
    rows = []
    for t in RINGS[1:]:
        row = [canopy.point(_gore(i,t,j/SECTORS,folding=folding)) for i in range(SPOKES) for j in range(SECTORS)]
        for j in range(len(row)):
            ids = (apex, row[j-1],row[j]) if not rows else (rows[-1][j-1],row[j-1],row[j],rows[-1][j])
            canopy.face(ids, ((j-1)//SECTORS)%2)
        rows.append(row)
    cloth_ob = canopy.attach(collection,root,'布面',cloth,lining)
    crease=set()
    for i in range(SPOKES):
        column = [apex] + [row[i*SECTORS] for row in rows]
        crease.update(tuple(sorted((u,v))) for u,v in zip(column,column[1:]))
    for ed in cloth_ob.data.edges:
        if tuple(sorted(ed.vertices)) in crease:
            ed.use_edge_sharp = True
    thick = cloth_ob.modifiers.new('伞布厚度','SOLIDIFY')
    thick.thickness = .0013
    thick.offset = -1.
    thick.use_even_offset = True
    # Use an inner pivot and a high runner. On a short shaft a long,
    # low stretcher crosses the head even when every rib clears it.
    hinge = 3
    runner_z = .614 if folding else .626
    for i in range(SPOKES):
        ridge = [_gore(i,t,folding=folding) for t in RINGS]
        rib = [p-Vector((0.,0.,.007)) for p in ridge]
        rib[0] = Vector((0.,0.,HUB_Z))
        ribs.sweep(rib,.00355 if folding else .00415)
        seams.sweep([p+Vector((0,0,.0005)) for p in ridge],.00152,6)
        seams.sweep([_gore(i,1.,j/SECTORS,folding=folding) for j in range(SECTORS+1)],.0023,6)
        axis = (rib[1] - rib[0]).xy.normalized().to_3d()
        slot = rib[hinge]-Vector((0.,0.,.003))
        struts.sweep([axis*.012+Vector((0.,0.,runner_z)),slot],.0034)
        if folding:
            struts.sweep([slot-Vector((0.,0.,.003)),rib[6]-Vector((0.,0.,.004))],.0024)
        end = (rib[-1]-rib[-2]).normalized()
        sockets.sweep([rib[-1]+end*t for t in (-.014,-.010,.003,.006)],(.0044,.0054,.0054,.0031),8)
        for j in ((hinge,6) if folding else (hinge,)):
            pin = (rib[j+1]-rib[j-1]).normalized()
            sockets.sweep([rib[j]-.009*pin,rib[j]+.009*pin],.0055,8)
    seams.attach(collection,root,'拼缝包边',seam)
    ribs.attach(collection,root,'弧形主骨',metal)
    struts.attach(collection,root,'斜撑',metal)
    sockets.attach(collection,root,'接头及伞珠',metal)
    shaft, hub, hook, details = [_Geometry() for _ in range(4)]
    shaft.post((.034,HUB_Z), .0069 if folding else .0105)
    shaft.attach(collection,root,'伞杆',shaftmat)
    hub.post((runner_z-.040,runner_z-.037,runner_z-.012,runner_z-.006,runner_z+.006,runner_z+.009),
             (.0125,.014,.014,.020,.020,.013))
    hub.post((HUB_Z-.028,HUB_Z-.019,HUB_Z-.009,HUB_Z,HUB_Z+.005),(.012,.014,.024,.024,.015))
    hub.post((HUB_Z+.005,HUB_Z+.011,HUB_Z+.016,HUB_Z+.019),(.025,.026,.018,.011))
    if not folding:
        hub.post((HUB_Z+.018,HUB_Z+.075,HUB_Z+.086),(.009,.006,.004))
    hub.attach(collection,root,'伞帽与滑套',metal)
    # A folding two-handed grip is a slim straight sleeve. The lower
    # hand covers its base; a protruding hook implies a different grasp.
    r = .013 if folding else .015
    if folding:
        hook.post((-.085,-.081,-.075,.049,.057),(.009,.014,.015,.015,.012))
        hook.attach(collection,root,'直柄',lacquer)
    else:
        rad,foot = .029,-.039
        hook_path = [(0.,0.,.059),(0.,0.,.056),(0.,0.,.05)]
        hook_path += [(rad*(1-cos(pi*i/20)),0.,foot-rad*sin(pi*i/20)) for i in range(21)]
        hook_path += [(2*rad,0.,z) for z in (.004,.009,.013,.015)]
        hook.sweep(hook_path,[.79*r, .98*r,r]+[r]*21+[r,.92*r,.66*r,.34*r],16)
        hook.attach(collection,root,'弯柄',lacquer)
    details.post((.049,.051,.057,.059),(r,r+.0008,r+.0008,r*.84))
    details.post((runner_z-.035,runner_z-.031),.0145)
    details.attach(collection,root,'饰环',trim)
    return root


def _box(col, root, name, mat, size, center=(0.,0.,0.), bevel=.004):
    geo = _Geometry()
    for i in range(8):
        geo.point([p + (.5 if i & 1 << k else -.5)*size[k] for k,p in enumerate(center)])
    for ids in ((0,2,3,1),(4,5,7,6),(0,1,5,4),(1,3,7,5),(3,2,6,7),(2,0,4,6)):
        geo.face(ids, smooth=False)
    obj = geo.attach(col,root,name,mat)
    rounded = obj.modifiers.new('倒角','BEVEL')
    rounded.width = bevel
    rounded.segments = 3
    return obj


def _towel(collection, root, mat, border, length):
    geo = _Geometry()
    strips = []
    for i in range(21):
        u = i/20.
        row = []
        for j in range(11):
            v = j/10.-.5
            row.append(geo.point((v*(.103 + min(.196,length*.61)*u**.6), .019*sin(tau*(2*v+u))+.024*u*u+.067*sin(.5*tau*u),
                                  -length*u + .02*v*sin(tau*u) + .014*sin(tau*v))))
        if i:
            for j in range(10):
                geo.face((strips[-1][j],row[j],row[j+1],strips[-1][j+1]),int(i in (2,18,20)))
        strips.append(row)
    cloth = geo.attach(collection,root,'柔软织物',mat,border)
    for group, side in [('垂边',0),('另一端',10)]:
        point = geo.verts[strips[-1][side]]
        ctrl = _root(collection, group+' · '+root.name)
        ctrl.parent = root
        ctrl.location = point
        ctrl.empty_display_size = .025
        ctrl['octap_prop_part'] = group
        weights = cloth.vertex_groups.new(name=group)
        for i, strip in enumerate(strips):
            for j, index in enumerate(strip):
                weights.add([index], (i/20.)**1.4*(1.-abs(j-side)/10.), 'REPLACE')
        hook = cloth.modifiers.new(group,'HOOK')
        hook.object = ctrl
        hook.vertex_group = weights.name
        hook.matrix_inverse = ctrl.matrix_basis.inverted()
    thickness = cloth.modifiers.new('布厚','SOLIDIFY')
    thickness.thickness = .005


def create(collection, name, row):
    color = [max(.09,min(.96,float(c))) for c in row.get('color', (.72,.77,.79))[:3]]
    kind = row['kind']
    if kind == 'umbrella':
        # A single-hand cane and a short, two-hand folding grip share the hub coordinate.
        folding = row.get('variant') == 'folding' or (not row.get('variant') and len(row['hands']) > 1)
        return _umbrella(collection, name, color, folding)
    root = _root(collection,name)
    geo = _Geometry()
    base = _material('Surface',_tint(color))
    trim = _material('Trim',_tint(color,.69))
    if kind == 'shaft':
        length = float(row['length'])
        radius = .034*length
        geo.post([z*length for z in (0.,.035,.115,.185,.205,.92,.971,1.)],
                 [r*radius for r in (.48,.87,1.17,1.17,.95,.95,1.31,1.31)],20)
        geo.post((.163*length,.177*length),1.22*radius,20,1)
        geo.post((.947*length,.962*length),1.21*radius,20,1)
        geo.attach(collection,root,'管身与端口',base,trim)
    elif kind == 'bottle':
        geo.post((-.105,-.099,-.087,-.05,-.045,.055,.064,.082,.094,.128),
                 (.027,.034,.035,.035,.032,.032,.035,.031,.015,.014),24)
        geo.post((.118,.123,.138,.142),(.015,.017,.017,.015),24,1)
        geo.post((-.039,.049),.0326,24,1)
        geo.attach(collection,root,'瓶身与瓶盖',base,trim)
    elif kind == 'round':
        geo.post((-.006,.001,.016,.035,.052,.068,.077,.081),
                 (.007,.022,.035,.043,.040,.030,.017,.004),24)
        geo.attach(collection,root,'圆形手持物',base,trim)
    elif kind == 'cup':
        # Revolve a closed section so the rim and the open mouth read from above.
        rings = []
        for r,z in ((.03,-.065),(.035,-.061),(.044,.066),(.046,.069),(.044,.072),
                    (.041,.07),(.031,-.055)):
            ring = [geo.point((r*cos(tau*i/32), r*sin(tau*i/32), z)) for i in range(32)]
            if not rings:
                geo.face(ring[::-1],smooth=False)
            else:
                for i in range(len(ring)):
                    geo.face((rings[-1][i-1],rings[-1][i],ring[i],ring[i-1]),int(z>=.069))
            rings.append(ring)
        geo.face(ring,smooth=False)
        geo.attach(collection,root,'杯口与杯底',base,trim)
    elif kind == 'phone':
        _box(collection,root,'外壳',base,(.079,.014,.157),bevel=.006)
        _box(collection,root,'屏幕',_material('Glass','1A2530',.24),(.074,.003,.148),(0,.007,0),.0015)
        _box(collection,root,'镜组',trim,(.03,.005,.034),(.018,-.007,.053),.002)
    elif kind == 'fan':
        base = _material('Paper',_tint(color,1.20))
        trim = _material('Pleat',_tint(color,.99))
        apex = geo.point((0,0,-.034))
        previous = None
        for i in range(31):
            a = (i/30.-.5)*2.36
            tip = geo.point((.327*sin(a), .014*(-1)**i, .327*cos(a)))
            if previous is not None:
                geo.face((apex,previous,tip),int(i%2==0),False)
            previous = tip
            if i%3 == 0:
                geo.sweep([(0,0,-.041),geo.verts[tip]],.004,6,material=1)
        fan = geo.attach(collection,root,'扇面与扇骨',base,trim)
        fan.modifiers.new('纸厚','SOLIDIFY').thickness = .0007
        if row.get('opening'):
            fan.shape_key_add(name='展开')
            closed = fan.shape_key_add(name='合扇')
            for vertex in closed.data:
                x,y,z = vertex.co
                if z>0.:
                    vertex.co = (x*.055,y*.72,(x*x+z*z)**.5)
            for frame,opening in row['opening']:
                closed.value = max(0.,min(1.,1.-float(opening)))
                closed.keyframe_insert('value',frame=frame)
    elif kind == 'towel':
        _towel(collection,root,base,trim,row.get('length',.51))
    elif kind == 'bag':
        _box(collection,root,'包身',base,(.35,.156,.25),(0,0,-.264),.02)
        for y in (-.057,.057):
            geo.sweep([(.114*cos(pi*i/18),y*(1.-.85*sin(pi*i/18)),.15*sin(pi*i/18)-.15)
                       for i in range(19)],.011)
        geo.attach(collection,root,'提带',trim)
    else:
        _box(collection,root,'道具代理',base,(.09,.074,.17),bevel=.01)
        root['octap_prop_proxy'] = True
    return root

def cuff(rig, hands):
    """The stock eight-corner arm combines palm and sleeve into a 12 cm overhang.
    End the existing box just beyond the wrist. Keep its width and topology.
    Only the freshly generated block mesh may change. No rig or user Action edits.
    """
    from .previs_characters import simplified_block
    if not simplified_block(rig) or rig.get('octap_custom_character'):
        return
    obj = next((o for o in rig.children if o.type=='MESH' and o.find_armature()==rig),None)
    if obj is None or obj.data.shape_keys or obj.library or obj.data.library:
        return
    corrections = {}
    for side in hands:
        name = side+'_forearm'
        group = obj.vertex_groups.get(name)
        palm = obj.vertex_groups.get(side+'_hand')
        if not group or (palm and any(g.group==palm.index and g.weight>.1 for v in obj.data.vertices for g in v.groups)):
            continue
        bone = rig.data.bones[name]
        verts = [v for v in obj.data.vertices if any(g.group==group.index and g.weight>.97 for g in v.groups)]
        if len(verts)!=8:
            continue
        local = bone.matrix_local.inverted() @ rig.matrix_world.inverted() @ obj.matrix_world
        points = [(v.index,local @ v.co) for v in verts]
        end = [(i,p) for i,p in points if .075 < p.y-bone.length < .19]
        if len(end)!=4:
            continue
        ids = {v.index for v in verts}
        face = next((p for p in obj.data.polygons if all(i in ids for i in p.vertices)),None)
        if face is None or face.material_index>=len(obj.material_slots):
            continue
        material = obj.material_slots[face.material_index].material
        if not material:
            continue
        for i,p in end:
            p.y = bone.length+(.039 if len(hands)==2 else .019)
            corrections[i] = local.inverted() @ p
    if corrections:
        if obj.data.users>1:
            obj.data=obj.data.copy()
        for i,p in corrections.items():
            obj.data.vertices[i].co = p
        obj.data.update()
        obj['octap_cuff_vertices'] = len(corrections)

def mitt(root, target, material):
    """Faceted, hollow grip for a BLOCK sleeve without independent fingers."""
    geo = _Geometry()
    loops = []
    z = target.location.z
    bore = .0134 if root.get('umbrella_variant')=='folding' else .0156
    if root.get('octap_prop_kind') in ('bottle','cup'):
        item = next(c for c in root.children if c.get('octap_prop_role')=='piece0')
        bore = (.048 if root['octap_prop_kind']=='cup' else .039)*item.scale.x
    radius = max(.052,bore+.018)
    section = ((bore,-.036),(radius-.010,-.036),(radius,-.027),
               (radius,.026),(radius-.010,.036),(bore,.036))
    for radius,h in section:
        loops.append([geo.point((radius*cos((i+.5)*tau/8),radius*sin((i+.5)*tau/8),h+z))
                      for i in range(8)])
    for j,loop in enumerate(loops):
        for i in range(8):
            geo.face((loops[j-1][i-1],loops[j-1][i],loop[i],loop[i-1]),smooth=False)
    title = '左手握持' if target['octap_prop_side']=='left' else '右手握持'
    return geo.attach(root.users_collection[0],root,title,material)
