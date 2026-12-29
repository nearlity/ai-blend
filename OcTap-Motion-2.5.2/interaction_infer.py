"""Pinned CloseInt pair inference with independent component resources."""
import os,sys,json,gc,time,hashlib
import ast
from typing import Tuple
from pathlib import Path
import numpy as np
import cv2,torch
torch.set_num_threads(4)
from interaction_runtime import paths
ROOT, COMPONENT, RUNTIME = paths()
SRC=COMPONENT/'source'
os.environ['GVHMR_CHECKPOINTS']=str(RUNTIME/'models/checkpoints')
from gvhmr.network.hmr2 import load_hmr2
from gvhmr.utils.net_utils import skip_torch_init
from gvhmr.utils.imgcrop import get_batch
from demo_module.CloseInt.model.interhuman_diffusion import interhuman_diffusion
from demo_module.CloseInt.utils.rotation_conversions import matrix_to_axis_angle,matrix_to_rotation_6d,axis_angle_to_matrix
from smplx.lbs import lbs
from interaction_track import read_frame
BACKBONE=json.loads((ROOT/'tracking.json').read_text(encoding='utf8'))['feature_backbone']

def load_backbone(checkpoint):
    if BACKBONE=='a':return load_hmr2(checkpoint)
    import gvhmr.network.hmr2 as api
    cfg=api.get_config(str(Path(api.__file__).parent/'configs/model_config.yaml'))
    model=api.HMR2(cfg)
    # Downloaded from the current official 4D-Humans author URL; the old
    # checkpoint includes OmegaConf metadata. Nothing is loaded from customers.
    state=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)['state_dict']
    state={k:v for k,v in state.items() if k.split('.')[0] in ['backbone','smpl_head']}
    model.load_state_dict(state,strict=True)
    return model

def upstream_crop(path,boxes,pixels=None):
    # Execute only the pinned upstream's five crop helpers, keeping its exact
    # half-pixel convention and Gaussian antialiasing without importing renderers.
    from skimage.filters import gaussian
    ns=dict(np=np,cv2=cv2,torch=torch,gaussian=gaussian,Tuple=Tuple)
    text=(SRC/'demo_module/hmr2/datasets/utils.py').read_text()
    names={'rotate_2d','gen_trans_from_patch_cv','generate_image_patch_cv2','convert_cvimg_to_tensor','expand_to_aspect_ratio'}
    nodes=[n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name in names]
    text=(SRC/'demo_module/hmr2/hmr2_core.py').read_text()
    helper=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='prepare_human4d_data')
    if pixels is not None:
        helper.body[0]=ast.parse('img_cv2 = img_path.copy()').body[0]
        ast.fix_missing_locations(helper)
    nodes.append(helper)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'pinned_upstream_crop','exec'),ns)
    values=ns['prepare_human4d_data'](pixels if pixels is not None else str(path),boxes,[192,256],256,255*np.array([.485,.456,.406]),255*np.array([.229,.224,.225]))
    return torch.as_tensor(np.array(values[0]),dtype=torch.float32)

class LocalSMPL(torch.nn.Module):
    """Same neutral SMPL tensors already present in the user's HMR2 checkpoint."""
    def __init__(self):
        super().__init__()
        state=torch.load(RUNTIME/'models/checkpoints/hmr2/epoch=10-step=25000.ckpt',map_location='cpu',weights_only=False,mmap=True)['state_dict']
        self.body={k[5:]:v.to('cuda') for k,v in state.items() if k.startswith('smpl.')}
        self.halpe=torch.from_numpy(np.load(SRC/'data/smpl/J_regressor_halpe.npy')).float().cuda()
        self.register_parameter('pose',torch.nn.Parameter(torch.zeros(72,device='cuda')))
        self.register_parameter('shape',torch.nn.Parameter(torch.zeros(10,device='cuda')))
        self.register_buffer('name',self.body['shapedirs'].clone()) # upstream checkpoint's buffer name
        self.faces=self.body['faces_tensor'].cpu().numpy()
    def forward(self,betas,pose,trans,halpe=True):
        s=self.body
        vertices,_=lbs(betas,pose,s['v_template'],s['shapedirs'],s['posedirs'],s['J_regressor'],s['parents'],s['lbs_weights'])
        vertices=vertices+trans[:,None]
        return vertices,self.halpe@vertices

def features(case):
    dest=ROOT/f'{case}-features{("-"+BACKBONE if BACKBONE!="a" else "")}.npz'
    if dest.exists():
        arrays=dict(np.load(dest));arrays['focal_length']=np.sqrt(arrays['img_w']**2+arrays['img_h']**2);return arrays
    tracking_path=ROOT/'tracking.json'
    tracking=json.loads(tracking_path.read_text(encoding='utf8'))
    checkpoint=COMPONENT/'models/hmr2b.ckpt'
    with skip_torch_init():model=load_backbone(checkpoint).cuda().eval()
    arrays={k:[] for k in ['features','init_pose','center','scale','img_w','img_h','focal_length','hmr_shape','hmr_cam']}
    masks=np.load(Path(tracking['masks']))['packed'] if BACKBONE=='b-mask' else None
    from people_worker import cancelled
    for frame in range(tracking['frames']):
        cancelled(ROOT.parent)
        path=Path(tracking['frames_path'])/f'{frame:05}.jpg'
        img=read_frame(path)
        boxes=np.array([t[frame]['box'] for t in tracking['tracks']],dtype=np.float32)
        centers=(boxes[:,:2]+boxes[:,2:])/2
        # Exact demo bbox aspect ratio; CloseInt's 1.1 expansion applies to its scale only.
        sizes=np.maximum((boxes[:,2]-boxes[:,0])*256/192,boxes[:,3]-boxes[:,1])
        xys=torch.from_numpy(np.column_stack([centers,sizes]))
        if masks is not None:
            visible=np.unpackbits(masks[frame],axis=1,count=img.shape[0]*img.shape[1]).reshape(2,*img.shape[:2]).astype(bool)
            crops=[]
            for person in range(2):
                pixels=img.copy();pixels[visible[1-person]&~visible[person]]=32
                crops.append(upstream_crop(path,[boxes[person]],pixels=pixels)[0])
            crops=torch.stack(crops)
        elif BACKBONE=='b':crops=upstream_crop(path,boxes,pixels=img)
        else:crops,_=get_batch(np.repeat(img[None,...,::-1].copy(),2,axis=0),xys,img_ds=1,path_type='np')
        with torch.inference_mode():
            # FP32 baseline; no feature approximation from reduced precision.
            feats=model.backbone(crops.cuda()[:,:,:,32:-32])
            smpl,cam,_,token=model.smpl_head(feats,only_return_token_out=False)
            rot=torch.cat([smpl['global_orient'],smpl['body_pose']],dim=1)
            pose=matrix_to_axis_angle(rot).flatten(1)
        values=dict(features=token.cpu().numpy(),init_pose=pose.cpu().numpy(),center=centers,
                    scale=sizes/200*1.1,img_w=np.full(2,img.shape[1]),img_h=np.full(2,img.shape[0]),
                    focal_length=np.full(2,np.hypot(*img.shape[:2])),
                    hmr_shape=smpl['betas'].cpu().numpy(),hmr_cam=cam.cpu().numpy())
        for k,v in values.items():arrays[k].append(v)
        if frame%30==0:print('features',case,frame,flush=True)
    arrays={k:np.asarray(v,dtype=np.float32) for k,v in arrays.items()}
    np.savez_compressed(dest,**arrays)
    used_tracking=tracking_path
    dest.with_suffix('.json').write_text(json.dumps(dict(case=case,feature_backbone=BACKBONE,tracking_report=str(used_tracking),tracking_sha256=hashlib.sha256(used_tracking.read_bytes()).hexdigest(),frames=len(arrays['features']),people=2,feature_sha256=hashlib.sha256(dest.read_bytes()).hexdigest()),indent=2),encoding='utf8')
    del model;gc.collect();torch.cuda.empty_cache()
    return arrays

def recover(case,arrays):
    smpl=LocalSMPL()
    model=interhuman_diffusion(smpl,frame_length=16).cuda().eval()
    state=torch.load(COMPONENT/'models/closeint.pt',map_location='cuda',weights_only=False)['model']
    assert set(state)==set(model.state_dict()),(set(state)-set(model.state_dict()),set(model.state_dict())-set(state))
    max_shape_delta=(state['smpl.name']-smpl.body['shapedirs']).abs().max().item()
    model.load_state_dict(state,strict=True)
    n=len(arrays['features']); outputs={};torch.manual_seed(20261114)
    # Same 16-frame non-overlap + final overlapping tail as upstream demo, serial on 12GB.
    from people_worker import cancelled
    for start in range(0,n,16):
        cancelled(ROOT.parent)
        idx=np.arange(start,min(start+16,n));count=len(idx)
        if count<16:idx=np.arange(n-16,n)
        data={k:torch.as_tensor(v[idx],dtype=torch.float32,device='cuda')[None] for k,v in arrays.items() if k not in ['hmr_shape','hmr_cam']}
        data['init_pose_6d']=matrix_to_rotation_6d(axis_angle_to_matrix(data['init_pose'].reshape(-1,3))).reshape(1,16,2,144)
        for k in ['center','scale','img_w','img_h','focal_length']:data[k]=data[k].reshape((-1,2) if k=='center' else (-1,))
        # Disabled projection guidance does not use 2D keypoints; no invented observations.
        data['keypoints']=torch.zeros(32,26,3,device='cuda');data['pred_keypoints']=data['keypoints']
        data['single_person']=torch.zeros(1,16,device='cuda')
        with torch.inference_mode():pred=model(data)
        for k,v in pred.items():
            if k in ['pred_pose','pred_shape','pred_cam_t','pred_verts','pred_joints','pred_rotmat']:
                outputs.setdefault(k,[]).append(v.reshape(16,2,*v.shape[1:]).cpu().numpy()[-count:])
        print('recover',case,start,flush=True)
    outputs={k:np.concatenate(v) for k,v in outputs.items()}
    outputs['faces']=smpl.faces;outputs['focal_length']=arrays['focal_length']
    assert all(np.isfinite(v).all() for v in outputs.values())
    outputs['img_w']=arrays['img_w'];outputs['img_h']=arrays['img_h']
    np.savez_compressed(ROOT/f'{case}-closeint-{BACKBONE}.npz',**outputs)
    raw={k:outputs[k] for k in ['faces','focal_length','img_w','img_h']}
    raw.update(pred_pose=arrays['init_pose'],pred_shape=arrays['hmr_shape'])
    cam=arrays['hmr_cam'];size=arrays['scale']*200/1.1
    z=2*arrays['focal_length']/(size*cam[:,:,0]+1e-9)
    xy=cam[:,:,1:]+2*(arrays['center']-np.stack([arrays['img_w'],arrays['img_h']],axis=-1)/2)/(size*cam[:,:,0])[...,None]
    raw['pred_cam_t']=np.concatenate([xy,z[...,None]],axis=-1)
    meshes=[]
    for start in range(0,n,16):
        with torch.inference_mode():
            v,_=smpl(torch.as_tensor(arrays['hmr_shape'][start:start+16].reshape(-1,10),device='cuda'),torch.as_tensor(arrays['init_pose'][start:start+16].reshape(-1,72),device='cuda'),torch.zeros(min(n-start,16)*2,3,device='cuda'))
        meshes.append(v.reshape(-1,2,6890,3).cpu().numpy())
    raw['pred_verts']=np.concatenate(meshes)
    np.savez_compressed(ROOT/f'{case}-hmr-{BACKBONE}.npz',**raw)
    (ROOT/f'{case}-inference-{BACKBONE}.json').write_text(json.dumps({'frames':n,'people':2,'fps':json.loads((ROOT/'tracking.json').read_text())['fps'],'strict_weights':True,'smpl_shape_max_delta':max_shape_delta,'feature_backbone':f'HMR2.0{BACKBONE}','method':'non-physics CloseInt checkpoint, original 16-frame chunks','seed':20261114,'finite':True,'focal':'image diagonal as upstream demo.py'},indent=2))
    del model,smpl;gc.collect();torch.cuda.empty_cache()

