"""Small, versioned scene-proxy contract shared by UI, workers and agents."""
import copy
import math
import uuid

SCHEMA = 'octap-blockout-1'
KINDS = ('BOX', 'WEDGE', 'DOOR', 'MIRROR', 'CAR', 'HULL')


def vector(value, n, label, limit=10000):
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise ValueError(label + ' 数量无效')
    if any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) or abs(x) > limit for x in value):
        raise ValueError(label + ' 包含无效数值')
    return [float(x) for x in value]


def validate(value):
    value = copy.deepcopy(value)
    if value.get('schema') != SCHEMA or not isinstance(value.get('objects'), list) or not 1 <= len(value['objects']) <= 300:
        raise ValueError('白模描述无效（最多 300 个物体）')
    ids = set()
    for obj in value['objects']:
        ident = obj.get('id')
        if not isinstance(ident, str) or not ident or len(ident) > 100 or ident in ids:
            raise ValueError('白模物体编号无效或重复')
        ids.add(ident)
        if obj.get('kind') not in KINDS: raise ValueError('不支持的白模形状')
        obj['name'] = str(obj.get('name', obj['kind']))[:100]
        obj['location'] = vector(obj.get('location', [0, 0, 0]), 3, '位置')
        obj['rotation'] = vector(obj.get('rotation', [0, 0, 0]), 3, '旋转')
        if 'indoor_light_eye' in obj:
            obj['indoor_light_eye']=vector(obj['indoor_light_eye'],3,'室内相机位置')
        obj['size'] = vector(obj.get('size', [1, 1, 1]), 3, '尺寸')
        if min(obj['size']) <= .001: raise ValueError('尺寸必须大于零')
        if 'set_part' in obj:
            part = obj['set_part']
            if (obj['kind'] != 'BOX' or not isinstance(part, dict)
                    or not isinstance(part.get('id'), str) or len(part['id']) > 100
                    or type(part.get('quarter_turn')) is not int or not 0 <= part['quarter_turn'] <= 3):
                raise ValueError('布景零件引用无效')
        if 'backlit' in obj and type(obj['backlit']) is not bool:
            raise ValueError('背光标记无效')
        color_limit = 16 if obj.get('backlit') else 1
        obj['color'] = vector(obj.get('color', [.55, .57, .6]), 3, '颜色', color_limit)
        if min(obj['color']) < 0: raise ValueError('颜色无效')
        frames = obj.get('frames')
        if frames is not None:
            if len(frames) != 2 or any(type(f) is not int for f in frames) or not 0 <= frames[0] < frames[1] <= 10000000:
                raise ValueError('显示帧范围无效')
        if obj['kind'] in {'DOOR','MIRROR'}:
            obj['opening'] = vector(obj.get('opening', [.7, .85]), 2, '门洞比例', 1)
            if not all(.1 <= x <= .98 for x in obj['opening']): raise ValueError('门洞比例无效')
        for channel in ('vehicle_locations','vehicle_headings'):
            if channel not in obj:continue
            keys=obj[channel]
            vehicle=obj['kind']=='BOX' and obj.get('set_part') or obj['kind']=='HULL' and obj.get('source')=='stock_pickup_trim'
            if not frames or not isinstance(keys,list) or not 2<=len(keys)<=10000 or not vehicle:
                raise ValueError('车辆位置关键帧无效')
            previous=frames[0]-1
            for key in keys:
                if not isinstance(key,(list,tuple)) or len(key)!=2 or type(key[0]) is not int or not previous<key[0]<frames[1]:
                    raise ValueError('车辆位置关键帧超出范围')
                if channel=='vehicle_locations':
                    vector(key[1],3,'车辆位置')
                else:
                    vector([key[1]],1,'车辆朝向',100)
                previous=key[0]
        if 'color_keys' in obj:
            keys=obj['color_keys']
            if not frames or not isinstance(keys,list) or not 2<=len(keys)<=32:
                raise ValueError('白模颜色关键帧无效')
            previous=frames[0]-1
            for key in keys:
                if not isinstance(key,(list,tuple)) or len(key)!=2 or type(key[0]) is not int or not previous<key[0]<frames[1]:
                    raise ValueError('白模颜色关键帧超出范围')
                if min(vector(key[1],3,'白模颜色',color_limit))<0:raise ValueError('白模颜色无效')
                previous=key[0]
        if 'swing' in obj:
            swing=obj['swing']
            if obj['kind']!='DOOR' or not isinstance(swing,dict) or swing.get('side') not in ('LEFT','RIGHT'):
                raise ValueError('门轴方向无效')
            if 'toward' in swing and type(swing['toward']) is not bool:
                raise ValueError('门扇朝向无效')
            if 'grip' in swing:
                reach,height=vector(swing['grip'],2,'把手位置',1)
                if not .65 <= reach <= .97 or not .25 <= height <= .68:
                    raise ValueError('把手超出门扇')
            keys=swing.get('keys')
            if not isinstance(keys,list) or not 2<=len(keys)<=64 or not frames:
                raise ValueError('门扇关键帧无效')
            previous=frames[0]-1
            for key in keys:
                vector(key,2,'门扇关键帧',10000000)
                if type(key[0]) is not int or not previous<key[0]<frames[1] or not 0<=key[1]<=100:
                    raise ValueError('门扇关键帧超出范围')
                previous=key[0]
        if obj['kind'] == 'HULL':
            if 'vehicle_door_angles' in obj:
                keys=obj['vehicle_door_angles']
                if not frames or not isinstance(keys,list) or not 2<=len(keys)<=10000:
                    raise ValueError('车门关键帧无效')
                last=frames[0]-1
                for key in keys:
                    vector(key,2,'车门关键帧',10000000)
                    if type(key[0]) is not int or not last<key[0]<frames[1] or abs(key[1])>8:
                        raise ValueError('车门角度或帧范围无效')
                    last=key[0]
            verts = obj.get('vertices', [])
            faces = obj.get('faces', [])
            if not 4 <= len(verts) <= 128 or not 1 <= len(faces) <= 256: raise ValueError('简模顶点或面数无效')
            obj['vertices'] = [vector(v, 3, '顶点') for v in verts]
            for face in faces:
                if not 3 <= len(face) <= 16 or any(type(i) is not int or not 0 <= i < len(verts) for i in face):
                    raise ValueError('简模面索引无效')
    return value


def primitive(kind, name='', **kwargs):
    return dict(id=uuid.uuid4().hex, kind=kind, name=name or kind, **kwargs)


def mesh_parts(obj, *, part_status=None):
    """Return low-poly parts without bpy; opening stays truly empty."""
    cube = [(-.5,-.5,-.5),(.5,-.5,-.5),(.5,.5,-.5),(-.5,.5,-.5),
            (-.5,-.5,.5),(.5,-.5,.5),(.5,.5,.5),(-.5,.5,.5)]
    faces = [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    def box(name, size, offset=(0,0,0)):
        return name, [[v[i]*size[i]+offset[i] for i in range(3)] for v in cube], faces
    size = obj['size']; kind = obj['kind']
    if kind == 'HULL': return [('', obj['vertices'], obj['faces'])]
    if kind == 'BOX' and obj.get('set_part'):
        try:from .set_parts import geometry
        except ImportError:from set_parts import geometry
        part = obj['set_part']
        shape = geometry(part['id'], size, part['quarter_turn'])
        if part_status is not None:
            part_status['resolved'] = shape is not None
        if shape is not None:
            return [('', *shape)]
    if kind == 'BOX': return [box('', size)]
    if kind == 'WEDGE':
        verts = [(x*size[0],y*size[1],z*size[2]) for x,y,z in
                 [(-.5,-.5,-.5),(.5,-.5,-.5),(.5,.5,-.5),(-.5,.5,-.5),(-.5,.5,.5),(.5,.5,.5)]]
        return [('',verts,[(0,3,2,1),(0,1,5,4),(3,4,5,2),(0,4,3),(1,2,5)])]
    if kind in {'DOOR','MIRROR'}:
        w,d,h = size; ow,oh = obj['opening']; side=w*(1-ow)/2; top=h*(1-oh)
        parts = [box('左框',(side,d,h),(-(w-side)/2,0,0)),
                box('右框',(side,d,h),((w-side)/2,0,0)),
                box('门楣',(w*ow,d,top),(0,0,(h-top)/2))]
        if kind=='MIRROR':parts.append(box('镜面',(w*ow,d*.08,h*oh),(0,d*.46,-top/2)))
        if 'swing' in obj:
            leaf_width=w*ow*.99
            _,verts,polygons=box('门扇',(leaf_width,d*.36,h*oh*.995),(0,0,-top/2))
            # A single low-poly handle makes a closed slab readable. Keep it
            # in the leaf mesh so editing the hinge moves both together.
            free_edge=-1 if obj['swing']['side']=='RIGHT' else 1
            reach,height=obj['swing'].get('grip',[.84,.45])
            length=min(.16,1.98*(1-reach))*leaf_width
            _,handle,quads=box('',(length,d*.55,h*.018),
                               (free_edge*(reach-.5)*leaf_width,-d*.40,(height-.5)*h))
            parts.append(('门扇',verts+handle,polygons+[tuple(i+len(verts) for i in q) for q in quads]))
        return parts
    # Vehicle silhouette: bonnet/body and narrower roof, no detailed modelling.
    w,l,h=size
    return [box('车身',(w,l,h*.55),(0,0,-h*.225)),
            box('车顶',(w*.82,l*.5,h*.45),(0,-l*.06,h*.275))]
