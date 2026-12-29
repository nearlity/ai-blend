"""Rigid passenger seats. Local +Y faces the occupant, +Z is world up."""
import numpy as np
from functools import lru_cache


@lru_cache(maxsize=1)
def _character_height():
    from pathlib import Path
    # The video worker and Blender use the same shipped metric starter actor.
    with np.load(Path(__file__).with_name('base-bodies.npz'),allow_pickle=False) as bodies:
        return float(np.ptp(bodies['vertices'][0,:,2]))


def standard_model():
    h=_character_height()
    return dict(width=.30*h,height=.51*h,reach=.275*h,thickness=.07*h,
                recline=float(np.radians(13.)),base=.275*h)


def fabric_mask(image, blue):
    """A colour is a candidate upholstery material only where it recurs in separate bands."""
    import cv2
    if blue.mean() > .095:
        return blue
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    hue,sat,val=hsv.transpose(2,0,1)
    usable=(val>27)&(val<183)&(sat>31)&(sat<200)
    if usable.mean()<.13:
        return blue
    hist=np.bincount((hue[usable]//10).astype(int),minlength=18)
    peak=int(np.argmax(hist))*10+5
    distance=abs(hue.astype(int)-peak)
    cloth=(np.minimum(distance,180-distance)<15)&usable
    h,w=cloth.shape
    line=cloth[round(.12*h):round(.82*h)].mean(0)>.43
    line=cv2.morphologyEx(line.astype('uint8')[None],cv2.MORPH_CLOSE,
                          np.ones((1,max(3,round(.012*w))),'uint8'))[0]
    boundaries=np.diff(np.r_[0,line.astype(int),0])
    bands=[(l,r) for l,r in zip(np.flatnonzero(boundaries==1),np.flatnonzero(boundaries==-1))
           if .032*w<r-l<.39*w]
    if len(bands)<2 or bands[-1][0]-bands[0][0]<.20*w:
        return blue
    return blue|cloth


def _ring(half_width, rear, front, z, bevel):
    x = half_width
    b = min(bevel, x*.4, (front-rear)*.35)
    return [(-x+b,rear,z),(x-b,rear,z),(x,rear+b,z),(x,front-b,z),
            (x-b,front,z),(-x+b,front,z),(-x,front-b,z),(-x,rear+b,z)]


def _loft(label, rings):
    size = len(rings[0])
    top = (len(rings)-1)*size
    faces = [tuple(reversed(range(size))), tuple(range(top,top+size))]
    for level in range(len(rings)-1):
        for i in range(size):
            a=level*size+i
            b=level*size+(i+1)%size
            faces.append((a,b,b+size,a+size))
    return label, np.asarray(rings).reshape(-1,3), faces


def seat_parts(width, height, reach, thickness, recline, base=0.):
    """A bevelled shell, horizontal cushion, head pad and optional under-seat mount."""
    slope = np.tan(recline)
    rings = []
    for t, span, depth in ((0.,.90,.80),(.11,1.,1.),(.66,1.,1.),(.90,.97,.88),(1.,.82,.67)):
        hinge = -slope*t*height
        rings.append(_ring(span*width*.5, hinge-depth*thickness*.5,
                           hinge+depth*thickness*.5,t*height,.19*thickness))
    back = _loft('back', rings)
    pad = .12*height
    cushion = _loft('cushion', [
        _ring(.46*width,-.28*thickness,.97*reach,-pad,.12*width),
        _ring(.49*width,-.31*thickness,reach,-.63*pad,.12*width),
        _ring(.48*width,-.28*thickness,.97*reach,0.,.12*width)])
    pads = []
    for t, span in ((.71,.78),(.76,.88),(.93,.86),(.975,.73)):
        face = -slope*t*height+.43*thickness
        pads.append(_ring(span*width*.5,face-.12*thickness,face+.26*thickness,t*height,.08*width))
    parts = [back,cushion,_loft('headrest',pads)]
    if base > pad:
        parts.append(_loft('support',[
            _ring(.29*width,.12*reach,.67*reach,-base,.04*width),
            _ring(.23*width,.20*reach,.57*reach,-pad,.04*width)]))
    return parts


def build_seat_mesh(mesh, width, height, reach, thickness, recline, base=0.):
    vertices, faces, materials = [], [], []
    for slot, (_, verts, polys) in enumerate(seat_parts(width,height,reach,thickness,recline,base)):
        offset = len(vertices)
        vertices.extend(verts.tolist())
        faces.extend(tuple(offset+i for i in poly) for poly in polys)
        materials.extend([slot]*len(polys))
    mesh.from_pydata(vertices,[],faces)
    for poly, slot in zip(mesh.polygons,materials):
        poly.material_index=slot
    mesh.update()


def basis(front):
    front=np.asarray(front,dtype=float).copy()
    front[2]=0.
    front/=max(np.linalg.norm(front),1.e-8)
    up=np.array([0.,0.,1.])
    return np.column_stack((np.cross(front,up),front,up))


def hull_geometry(model, facing):
    """Local metre vertices, world-oriented about the horizontal seat/back hinge."""
    axes=basis([*facing[:2],0.])
    vertices=[];faces=[]
    for _,part,indices in seat_parts(**model):
        offset=len(vertices)
        vertices.extend((part@axes.T).tolist())
        faces.extend([[offset+j for j in face] for face in indices])
    return vertices,faces


def view_depth(rect,bounds,model,front_view):
    """A metric seat's angular height measures distance, never its dimensions."""
    x,y,xx,yy=rect
    gate=np.ptp(bounds,axis=0)
    height=model['height']
    hdepth=height/max(gate[1]*(yy-y),.0001)
    if not front_view or x<=.005 or xx>=.995:
        return hdepth
    wdepth=model['width']/max(gate[0]*(xx-x),.0001)
    # Adjacent backs often partly overlap; the horizontal span then
    # underestimates width. Only intact sides can constrain this second axis.
    if y<=.005 or yy>=.995:
        return min(hdepth,wdepth) if y<=.005 and yy>=.995 else min(hdepth,1.25*wdepth)
    return .82*hdepth+.18*np.clip(wdepth,.6*hdepth,1.6*hdepth)


def grounded_hinge(matrix,bounds,rect,model,front,floor,depth=None):
    """Intersect the mid-back bearing with a depth measured from the metric outline."""
    x,y,xx,yy=rect
    orient=basis(front)
    u=(x+xx)*.5;v=(y+yy)*.5
    if depth is None:
        front_view=abs(orient[:,1]@matrix[:3,2])>.64
        depth=view_depth(rect,bounds,model,front_view)
    ray=matrix[:3,:3]@np.array([bounds[0,0]+u*np.ptp(bounds[:,0]),
                                 bounds[1,1]-v*np.ptp(bounds[:,1]),-1.])
    point=matrix[:3,3]+ray*depth
    point+=orient[:,1]*(model['height']*.5*np.tan(model['recline']))
    point[2]=floor+model['base']
    return point


def ground_level(blockout, shot_id, xy):
    # Cabin floors are flat slabs. Use their actual upper face and finite
    # footprint, including when loaded as a standalone video-worker module.
    for row in blockout.get('objects',[]):
        if (str(row.get('shot_id'))==str(shot_id) and row.get('name')=='地面'
                and row.get('kind')=='BOX' and not any(row.get('rotation',()))):
            center=np.asarray(row['location']);half=np.asarray(row['size'])*.5
            if np.all(abs(xy-center[:2])<=half[:2]+1e-6):
                return float(center[2]+half[2])
    # Non-flat support meshes are used by the native scene builder. Its
    # common shot-ground sampler also handles rotated boxes and clipped hulls.
    if not __package__:return None
    from . import previs_floor_contact
    from .previs_deck_contact import clearance
    faces=previs_floor_contact.ground_faces(blockout,shot_id)
    gap=float(clearance(np.array([[[xy[0],xy[1],0.]]]),faces)[0]) if faces else np.inf
    return -gap if np.isfinite(gap) else None


def covered_observation(observation, tracks):
    x,y,xx,yy=observation['rect']
    if y>.24 or yy<.73 or yy-y<.67:
        return False
    t=observation['tick']
    for track in tracks:
        ticks=track['indices']
        if not ticks[0]<=t<=ticks[-1]:continue
        center=np.interp(t,ticks,track['centers'])
        left,right=np.median(np.asarray(track['outline'])[2:7],axis=0)+center
        left=max(0.,left);right=min(1.,right)
        overlap=max(0.,min(xx,right)-max(x,left))
        union=max(xx,right)-min(x,left)
        if union>0 and overlap/union>.57:
            return True
    return False


def without_installed_seats(spec, scene):
    """Suppress only measured duplicates when a near chair actually exists in this scene."""
    import json
    if not any('seat_observation' in row for row in spec['objects']):
        return spec
    tracks={}
    for obj in scene.objects:
        ident=obj.get('octap_previs_seat_id','')
        encoded=obj.get('octap_previs_seat_track')
        if not encoded or not ident.startswith('shot:'):continue
        tracks.setdefault(ident.split(':')[1],[]).append(json.loads(encoded))
    if not tracks:return spec
    keep=[row for row in spec['objects'] if row.get('seat_occupant') or 'seat_observation' not in row or not
          covered_observation(row['seat_observation'],tracks.get(str(row.get('shot_id')),()))]
    return dict(spec,objects=keep) if len(keep)!=len(spec['objects']) else spec
