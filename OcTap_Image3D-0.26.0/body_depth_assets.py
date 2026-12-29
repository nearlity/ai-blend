"""Small, lossless packed depth records for repeatable body parameter rebuilds."""
import base64
import hashlib
import json
import zlib

import numpy as np

MAX_SIDE=512
MAX_TEXT=4*1024*1024


def compact_payload(payload):
    raw=np.asarray(payload['raw_z'],dtype=np.float32)
    valid=np.asarray(payload['valid'],dtype=bool)
    if raw.ndim!=2 or raw.shape!=valid.shape or not raw.size or raw.size>16777216:
        raise ValueError('原始深度尺寸无效')
    valid=valid & np.isfinite(raw) & (raw>0)
    if not valid.any():raise ValueError('没有有效深度点')
    height,width=raw.shape
    ratio=min(1.,MAX_SIDE/max(height,width))
    out_h,out_w=max(1,round(height*ratio)),max(1,round(width*ratio))
    ys=np.minimum(height-1,((np.arange(out_h)+.5)*height/out_h).astype(int))
    xs=np.minimum(width-1,((np.arange(out_w)+.5)*width/out_w).astype(int))
    valid=valid[ys[:,None],xs[None,:]]
    raw=np.where(valid,raw[ys[:,None],xs[None,:]],0.).astype('<f4')
    if not valid.any():raise ValueError('深度采样后没有有效点')
    crop=np.asarray(payload.get('crop_uv',(0,0,1,1)),dtype=float)
    if (crop.shape!=(4,) or not np.isfinite(crop).all() or np.any(crop[:2]<0)
            or np.any(crop[2:]<=0) or np.any(crop[:2]+crop[2:]>1.000001)):
        raise ValueError('深度范围无效')
    intrinsic=payload.get('intrinsics')
    if intrinsic is not None:
        from .geometry.camera import validate_intrinsics
        intrinsic=validate_intrinsics(intrinsic)
    return dict(raw_z=raw,valid=valid,intrinsics=intrinsic,crop_uv=tuple(crop))


def encode_payload(payload):
    payload=compact_payload(payload)
    raw,valid=payload['raw_z'],payload['valid']
    binary=raw.tobytes()+valid.astype(np.uint8).tobytes()
    encoded=base64.b85encode(zlib.compress(binary)).decode('ascii')
    record={'schema':1,'height':raw.shape[0],'width':raw.shape[1],
        'intrinsics':payload['intrinsics'].tolist() if payload['intrinsics'] is not None else None,
        'crop_uv':list(payload['crop_uv']),'sha256':hashlib.sha256(binary).hexdigest(),
        'data':[encoded[start:start+1024] for start in range(0,len(encoded),1024)]}
    # Blender Text computes cursor offsets on insertion. A megabyte single
    # line is quadratic; short JSON lines keep packing below the UI budget.
    return json.dumps(record,ensure_ascii=True,indent=1)


def decode_payload(text):
    if not isinstance(text,str) or len(text)>MAX_TEXT:raise ValueError('深度记录超出预算')
    record=json.loads(text)
    if not isinstance(record,dict) or record.get('schema')!=1:raise ValueError('深度记录版本不符')
    height,width=record['height'],record['width']
    if type(height)is not int or type(width)is not int or not 1<=min(height,width)<=max(height,width)<=MAX_SIDE:
        raise ValueError('深度记录尺寸无效')
    size=height*width
    stream=zlib.decompressobj()
    encoded=record['data']
    if isinstance(encoded,list):
        if not all(isinstance(chunk,str) and len(chunk)<=1024 for chunk in encoded):
            raise ValueError('深度记录分块无效')
        encoded=''.join(encoded)
    if not isinstance(encoded,str):raise ValueError('深度记录内容无效')
    data=stream.decompress(base64.b85decode(encoded),size*5+1)
    if len(data)!=size*5 or not stream.eof or stream.unused_data or hashlib.sha256(data).hexdigest()!=record['sha256']:
        raise ValueError('深度记录校验失败')
    raw=np.frombuffer(data[:size*4],dtype='<f4').reshape(height,width)
    valid=np.frombuffer(data[size*4:],dtype=np.uint8).reshape(height,width)
    if np.any(valid>1):raise ValueError('有效区域标记无效')
    return compact_payload(dict(raw_z=raw,valid=valid.astype(bool),
        intrinsics=record['intrinsics'],crop_uv=record['crop_uv']))


def store_payload(payload):
    import bpy
    encoded=encode_payload(payload)
    digest=hashlib.sha256(encoded.encode()).hexdigest()
    existing=next((text for text in bpy.data.texts if text.get('isb_depth_sha')==digest
        and hashlib.sha256(text.as_string().encode()).hexdigest()==digest),None)
    if existing is not None:return existing
    text=bpy.data.texts.new('ISB 深度数据')
    text.from_string(encoded)
    text['isb_depth_sha']=digest
    text['isb_owned_depth']=True
    return text


def load_payload(obj):
    import bpy
    text=obj.get('isb_depth_asset')
    if not isinstance(text,bpy.types.Text):raise ValueError('请先重新取深度')
    return decode_payload(text.as_string())
