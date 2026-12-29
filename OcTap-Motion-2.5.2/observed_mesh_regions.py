"""Keep generated assemblies editable at both object and measured-component scale."""
import json


def _ranges(parts, count, frames):
    if (not isinstance(parts,(list,tuple)) or not 1<=len(parts)<=48
            or not isinstance(frames,(tuple,list)) or len(frames)!=2
            or not all(type(f) is int for f in frames) or not 0<frames[0]<frames[1]):
        return
    rows=[]
    offset=0
    for entry in parts:
        if not isinstance(entry,(tuple,list)) or len(entry)!=3:
            return
        name,length,exposures=entry
        if (not isinstance(name,str) or not 0<len(name)<=20 or type(length) is not int
                or not 3<=length<=count or not isinstance(exposures,(tuple,list))
                or any(type(i) is not int or not 0<=i<frames[1]-frames[0] for i in exposures)):
            return
        seen=sorted({i+frames[0] for i in exposures})
        if len(seen)<2:
            return
        rows.append(dict(group=name,first=offset,count=length,source_frames=seen))
        offset+=length
    if offset==count:
        return rows


def _attach(obj,source,regions,reference=None):
    from .agent_scene_mesh import _geometry_revision
    for row in regions:
        group=obj.vertex_groups.new(name=row['group'])
        group.add(list(range(row['first'],row['first']+row['count'])),1.,'REPLACE')
        row['group']=group.name
    obj['octap_mesh_regions']=json.dumps(dict(source=source,regions=regions,reference=reference,
        geometry=_geometry_revision(obj.data)),ensure_ascii=False,separators=(',',':'))


def measured(obj,row):
    """Only the generated hull. Never add groups to a library part or proxy."""
    if (not row.get('edit_regions') or row.get('kind')!='HULL'
            or row.get('source') not in ('measured_room_opening','open_canopy',
                                         'observed_open_street','observed_wall_grille')
            or not row.get('set_asset') or row.get('seat_model') or row.get('sample_range')
            or obj.parent or obj.vertex_groups or obj.data.users!=1
            or len(obj.data.vertices)!=len(row.get('vertices',()))
            or len(obj.data.polygons)!=len(row.get('faces',()))):
        return
    regions=_ranges(row['edit_regions'],len(obj.data.vertices),row.get('frames'))
    if regions:
        _attach(obj,row['source'],regions)


def describe(obj,revision):
    """Original index ranges are not valid edit targets after a manual mesh change."""
    raw=obj.get('octap_mesh_regions')
    if not isinstance(raw,str):
        return
    try:
        record=json.loads(raw)
        if (not isinstance(record,dict) or not isinstance(record.get('regions'),list)
                or not 1<=len(record['regions'])<=48):
            return
        current=record.get('geometry')==revision
        for row in record['regions']:
            if not current:
                break
            group=obj.vertex_groups.get(row['group'])
            current=bool(group and type(row['first']) is int and type(row['count']) is int
                         and 0<=row['first']<row['first']+row['count']<=len(obj.data.vertices))
            if current:
                expected=list(range(row['first'],row['first']+row['count']))
                actual=[v.index for v in obj.data.vertices if any(
                    g.group==group.index and g.weight>.99 for g in v.groups)]
                current=expected==actual
        return dict(source=record.get('source'),original_geometry=bool(current),
                    reference=record.get('reference'),groups=record['regions'] if current else [])
    except (ValueError,TypeError,KeyError,AttributeError):
        return


def assemble(obj,label,parts,source,*,reference=None):
    """Append local parts to a new generated solid in the same coordinate system.
    Keep materials and expose each solid via an independent vertex group.
    """
    import bmesh
    if (obj.type!='MESH' or obj.parent or obj.data.users!=1 or obj.vertex_groups
            or obj.modifiers or obj.data.shape_keys or not parts):
        raise ValueError('组装需要全新的独立静态网格')
    mesh=obj.data
    builder=bmesh.new()
    groups=[dict(group=label,first=0,count=len(mesh.vertices))]
    try:
        builder.from_mesh(mesh)
        for name,center,size,material,round_edge in parts:
            count=len(builder.verts)
            if round_edge:
                piece=bmesh.ops.create_cone(builder,segments=16,radius1=.5,radius2=.5,
                                            depth=1.,cap_ends=True)
            else:
                piece=bmesh.ops.create_cube(builder,size=1.)
            if mesh.materials.find(material.name)<0:
                mesh.materials.append(material)
            index=mesh.materials.find(material.name)
            for v in piece['verts']:
                for k in range(3):
                    v.co[k]=v.co[k]*size[k]+center[k]
                for face in v.link_faces:
                    face.material_index=index
            groups.append(dict(group=name,first=count,count=len(piece['verts'])))
        builder.to_mesh(mesh)
        mesh.update()
    finally:
        builder.free()
    _attach(obj,source,groups,reference)
    return obj
