"""Fixed frontal character diagram; viewport edits use the live pose."""
import numpy as np
import gpu
from gpu_extras.batch import batch_for_shader


def _figure():
    """Build a front-facing picker from the bundled human mesh, never the live pose."""
    from . import base_bodies

    # Do not load expression offsets or create objects for this small UI preview.
    root = base_bodies.resource_record('BASE_1')
    with np.load(root['path'], allow_pickle=False) as asset:
        xyz = asset['vertices'].mean(axis=0).astype(float)
        joints = asset['joints'].mean(axis=0).astype(float)
        weights = asset['weights']
        tri = asset['faces'].astype(int)
    # A relaxed A pose leaves room between the hands, thighs and torso. Blend
    # both sides with skin weights, and move their controls in the same basis.
    original = xyz.copy()
    for i, sign in enumerate((1., -1.)):
        for chain, degrees in (((16,18,20,22),34.), ((1,4,7,10),-8.)):
            ids = np.array(chain)+i
            pivot = joints[ids[0]].copy()
            angle = np.radians(degrees)*sign
            c,s = np.cos(angle),np.sin(angle)
            rotation = np.array([[c,0,s],[0,1,0],[-s,0,c]])
            xyz += ((original-pivot) @ (rotation-np.eye(3)).T)*weights[:,ids].sum(1)[:,None]
            joints[ids] = (joints[ids]-pivot)@rotation.T+pivot
        # Turn the feet out gently, so the ankle and toe read separately in front.
        ankle, toe = 7+i, 10+i
        pivot = joints[ankle].copy()
        angle = np.radians(26.)*sign
        c,s = np.cos(angle),np.sin(angle)
        yaw = np.array([[c,-s,0],[s,c,0],[0,0,1]])
        xyz += ((xyz-pivot) @ (yaw-np.eye(3)).T)*weights[:,[ankle,toe]].sum(1)[:,None]
        joints[toe] = (joints[toe]-pivot)@yaw.T+pivot
    marks = dict(zip(base_bodies.NAMES,joints))
    marks['head'] = (xyz[weights[:,15]>.5].max(0)+xyz[weights[:,15]>.5].min(0))*.5
    marks['hips'] = (marks['left_thigh']+marks['right_thigh'])*.5
    marks['hips'][2] += .05
    marks['upper_chest'] = joints[9].copy()
    marks['upper_chest'][2] += .042
    # Space the small handles on the reference instead of using overlapping bone heads.
    marks['chest'] = (marks['spine']+marks['upper_chest'])*.5
    for side, sign in [('left_',1.),('right_',-1.)]:
        marks[side+'foot'][2] += .028
        marks[side+'toe'][0] += sign*.017
        marks[side+'upper_arm'][0] += sign*.021
        marks[side+'shoulder'][2] += .014
    return xyz,tri,marks


class FrontMap:
    def __init__(self, scene, rig, names):
        self.rig = rig
        bones = sorted(rig.data.bones, key=lambda b:len(b.parent_recursive))
        self.index = {bone.name:i for i,bone in enumerate(bones)}
        self.parents = [self.index[b.parent.name] if b.parent else -1 for b in bones]
        self.rest = np.array([b.matrix_local for b in bones])
        # Use the rest skeleton's anatomical axes, including FBX rigs whose
        # object-local vertical axis differs from Blender's world Z.
        self.axes = np.eye(3)
        landmarks = ('left_upper_arm', 'right_upper_arm', 'head', 'left_foot', 'right_foot')
        if all(names.get(n) in self.index for n in landmarks):
            left, right, head, lf, rf = [self.rest[self.index[names[n]], :3, 3] for n in landmarks]
            up = head - (lf + rf) * .5
            up /= max(np.linalg.norm(up), 1e-9)
            across = left - right
            across -= up * np.dot(across, up)
            if np.linalg.norm(across) > 1e-6:
                across /= np.linalg.norm(across)
                self.axes = np.column_stack((across, np.cross(up, across), up))
        self.baselines = {}
        self.segment_offsets = {}
        if rig.get('octap_previs_character_family') == 'BLOCK':
            for side in ('left_', 'right_'):
                for segment, tip in (('upper_arm','forearm'), ('forearm','hand'),
                                     ('thigh','shin'), ('shin','foot')):
                    key = side + segment
                    start = self.index.get(names.get(key))
                    end = self.index.get(names.get(side + tip))
                    if start is not None and end is not None:
                        # Put the handle on the moving block. FK still rotates at the joint.
                        local_tip = np.linalg.solve(self.rest[start], self.rest[end, :, 3])
                        self.segment_offsets[key] = local_tip[:3] * .5
        # The control diagram marks the pelvis between the thighs. The hips
        # bone's head on some rigs is higher, at the base of the spine.
        self.pelvis_offset = None
        if all(names.get(n) in self.index for n in ('hips','left_thigh','right_thigh')):
            hip, left, right = [self.rest[self.index[names[n]]] for n in ('hips','left_thigh','right_thigh')]
            middle=(left[:3,3]+right[:3,3])*.5
            point=middle-self.axes[:,2]*(np.linalg.norm(left[:3,3]-right[:3,3])/3.)
            self.pelvis_offset=np.linalg.solve(hip,np.append(point,1.))[:3]
        self.layout_key = None
        self.parts = []
        coords = []
        from .previs_cast import source_parts
        self.anatomical = rig.get('octap_previs_character_family') != 'BLOCK'
        if self.anatomical:
            xyz,tri,self.landmarks = _figure()
            self.parts.append((xyz,{},tri,np.zeros(len(tri),bool),np.ones(len(tri),bool)))
            coords.append(xyz)
        for obj in (() if self.anatomical else source_parts(scene,rig)):
            mesh = obj.data
            if not mesh.vertices or not mesh.polygons:continue
            matrix = np.asarray(rig.matrix_world.inverted_safe() @ obj.matrix_world)
            xyz = np.array([v.co[:] for v in mesh.vertices]) @ matrix[:3,:3].T + matrix[:3,3]
            skin = {}
            groups = {g.index:self.index.get(g.name) for g in obj.vertex_groups}
            for v in mesh.vertices:
                for g in v.groups:
                    j=groups.get(g.group)
                    if j is not None and g.weight>0:
                        ids,ws=skin.setdefault(j,([],[]));ids.append(v.index);ws.append(g.weight)
            skin={j:(np.array(ids),np.array(ws)[:,None]) for j,(ids,ws) in skin.items()}
            mesh.calc_loop_triangles()
            tri=np.array([t.vertices[:] for t in mesh.loop_triangles],dtype=int)
            if not len(tri):continue
            silver=np.array([t.material_index==1 for t in mesh.loop_triangles])
            smooth=np.array([mesh.polygons[t.polygon_index].use_smooth for t in mesh.loop_triangles])
            xyz = xyz @ self.axes
            self.parts.append((xyz,skin,tri,silver,smooth));coords.append(xyz)
        self.extent=np.concatenate(coords) if coords else self.rest[:,:3,3] @ self.axes
        lo,hi=self.extent.min(0),self.extent.max(0)
        self.center=(lo+hi)*.5
        self.factor=min(492/max(hi[2]-lo[2],.001),350/max(hi[0]-lo[0],.001))

    def local(self, world):
        result=world.copy()
        for i,p in enumerate(self.parents):
            if p>=0:
                try:result[i]=np.linalg.solve(world[p],world[i])
                except np.linalg.LinAlgError:result[i]=np.linalg.pinv(world[p]) @ world[i]
        return result

    def matrices(self, frame):
        if frame in self.baselines:return
        now=self.local(np.array([self.rig.pose.bones[name].matrix for name in self.index]))
        self.baselines[frame]=now

    def project(self, xyz):
        return (xyz[:,[0,2]]-self.center[[0,2]])*self.factor+[200,354]

    def marker(self,key,bone_matrix):
        if key in self.segment_offsets:
            return bone_matrix[:3,:3] @ self.segment_offsets[key] + bone_matrix[:3,3]
        if key=='hips' and self.pelvis_offset is not None:
            return bone_matrix[:3,:3]@self.pelvis_offset+bone_matrix[:3,3]
        return bone_matrix[:3,3]

    def batch(self, board, frame):
        self.matrices(frame)
        layout_key=(board.grid.map_w,board.grid.map_h,board.scale,tuple(board.map_position(200,353)))
        if self.layout_key==layout_key:
            board.points=self.hotspots
            board.leaders=self.leaders
            return self.drawing
        zoom=min(board.grid.map_w/376,board.grid.map_h/532)
        span=self.extent.max(0)-self.extent.min(0)
        self.factor=min((board.grid.map_w-30)/max(span[0],.001),(board.grid.map_h-24)/max(span[2],.001))/zoom
        coords=[];colors=[];depths=[]
        warm=board.rig.get('octap_previs_character_family')=='BLOCK'
        anchor={key:self.marker(key,self.rest[self.index[board.s.names[key]]]) @ self.axes for key in board.available()}
        if self.anatomical:
            anchor = {key:self.landmarks[key].copy() for key in board.available()}
        if warm and {'hips','neck','spine'} <= anchor.keys():
            # One waist handle sits between the neck and the crotch.
            anchor['spine'] = (anchor['hips'] + anchor['neck']) * .5
        head_parts = []
        foot_parts = {}
        for points,skin,tri,silver,smooth in self.parts:
            for key in ('head', 'left_foot', 'right_foot', 'left_toe', 'right_toe'):
                if key not in anchor:continue
                group = skin.get(self.index[board.s.names[key]])
                if group is None:continue
                ids, weights = group
                region = points[ids[weights[:, 0] > .35]]
                if not len(region):continue
                if key == 'head':head_parts.append(region)
                else:foot_parts.setdefault(key, []).append(region)
            triangles=points[tri]
            face=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
            normals=np.zeros_like(points)
            for k in range(3):np.add.at(normals,tri[:,k],face)
            normals/=np.maximum(1.e-9,np.linalg.norm(normals,axis=1,keepdims=True))
            face/=np.maximum(1.e-9,np.linalg.norm(face,axis=1,keepdims=True))
            lighting=np.where(smooth[:,None,None],normals[tri],face[:,None,:])
            if warm:
                rgb=np.array([177,90,77])+lighting@np.array([[25,26,23],[-28,-24,-22],[24,32,34]])
                if silver.any():
                    level=165+lighting[silver]@np.array([20,-26,27])
                    rgb[silver]=level[:,:,None]+[0,0,1]
            else:
                light=np.clip(lighting@np.array([-.39,-.74,.55]),-1,1)
                rgb=(139+80*light[:,:,None])*np.array([.91,.965,1.])
            color=np.ones((*rgb.shape[:2],4));color[:,:,:3]=np.clip(rgb/255,0,1)
            coords.append(self.project(points)[tri]);colors.append(color);depths.append(triangles[:,:,1].mean(1))
        if head_parts:
            head = np.concatenate(head_parts)
            anchor['head'] = (head.min(0) + head.max(0)) * .5
        for key, regions in foot_parts.items():
            foot = np.concatenate(regions)
            if key.endswith('toe'):
                anchor[key] = np.median(foot, axis=0)
                anchor[key][2] = np.quantile(foot[:, 2], .30)
            else:
                anchor[key][0] = np.median(foot[:, 0])
                anchor[key][2] = max(anchor[key][2], np.quantile(foot[:, 2], .83))
        board.points = {name:self.project(point[None])[0] for name,point in anchor.items()}
        board.leaders = []
        if not warm:
            self.space_controls(board,zoom,12.0)
        if not coords:return None
        order=np.argsort(-np.concatenate(depths))
        raw=np.concatenate(coords)[order]
        zoom=min(board.grid.map_w/376,board.grid.map_h/532)*board.scale
        xy=(raw-[200,353])*zoom+board.map_position(200,353)
        shader=gpu.shader.from_builtin('SMOOTH_COLOR')
        batch=batch_for_shader(shader,'TRIS',{'pos':xy.reshape(-1,2).tolist(),
                               'color':np.concatenate(colors)[order].reshape(-1,4).tolist()})
        self.layout_key=layout_key
        self.hotspots=board.points
        self.leaders=board.leaders
        self.drawing=(shader,batch)
        return self.drawing

    @staticmethod
    def space_controls(board,zoom,min_gap=14.):
        """Move crowded projected handles, keeping a leader to each true pivot."""
        # A toe and ankle can have identical X/Z, especially on flat shoes.
        # Work in diagram pixels so dot separation also holds on short displays.
        center=np.array([200.,353.])
        half=np.array([board.grid.map_w,board.grid.map_h])*.5-11.
        angles=np.arange(16)*np.pi/8.
        ring=np.column_stack((np.cos(angles),np.sin(angles)))
        occupied=[]
        for name,point in board.points.items():
            start=(point-center)*zoom
            sign=1 if name.startswith('left_') else -1 if name.startswith('right_') else 0
            chosen=None
            for distance in (0.,7.,14.,21.,28.,35.,42.,56.,70.):
                options=np.clip(start+ring*distance,-half,half)
                if occupied:
                    delta=options[:,None,:]-np.asarray(occupied)[None,:,:]
                    options=options[np.min(np.sum(delta*delta,axis=2),axis=1)>=min_gap**2]
                if not len(options):continue
                score=np.sum((options-start)**2,axis=1)-sign*options[:,0]
                chosen=options[int(np.argmin(score))]
                break
            if chosen is None:chosen=np.clip(start,-half,half)
            occupied.append(chosen)
            if np.linalg.norm(chosen-start)>.01:
                board.points[name]=center+chosen/zoom
                board.leaders.append((center+np.clip(start,-half,half)/zoom,board.points[name]))
