"""Bound an unusually dense shape before constructing the portable asset."""
import numpy as np
try:
    from . import mesh_asset
except ImportError:
    import mesh_asset


def constrain(vertices,faces,*,cancel=lambda:False,progress=lambda *_:None):
    vertices=np.asarray(vertices,dtype=np.float64);faces=np.asarray(faces,dtype=np.int32)
    report=dict(applied=False,raw_faces=len(faces),raw_vertices=len(vertices))
    if len(faces)<=mesh_asset.SOURCE_FACES and len(vertices)<=mesh_asset.SOURCE_VERTICES:
        return vertices,faces,report
    # The model extraction is already resident. Do not accept arbitrarily large
    # inputs or increase the persisted asset limits to work around a failure.
    if len(faces)>mesh_asset.SOURCE_FACES*3 or len(vertices)>mesh_asset.SOURCE_VERTICES*3:
        raise ValueError('源网格超过可自动简化的安全预算，请降低质量')
    if cancel():raise InterruptedError('源网格简化已取消')
    import pymeshlab
    target=int(mesh_asset.SOURCE_FACES*.75)
    progress('extract_mesh',dict(detail='源网格较密，自动简化至安全预算',raw_faces=len(faces),target_faces=target))
    mesh=pymeshlab.Mesh(vertex_matrix=vertices,face_matrix=faces)
    meshes=pymeshlab.MeshSet();meshes.add_mesh(mesh)
    meshes.meshing_decimation_quadric_edge_collapse(targetfacenum=target,preserveboundary=True,
        preservenormal=True,preservetopology=True,optimalplacement=True,autoclean=True)
    if cancel():raise InterruptedError('源网格简化已取消')
    result=meshes.current_mesh();p=result.vertex_matrix().copy();f=result.face_matrix().astype(np.int32,copy=True)
    if len(f)>mesh_asset.SOURCE_FACES or len(p)>mesh_asset.SOURCE_VERTICES or not len(f):
        raise ValueError('保留孔洞后仍超过源网格预算，请降低质量')
    span=max(float(np.ptp(vertices,axis=0).max()),1e-8)
    bounds_error=float(np.max(np.abs(np.asarray([vertices.min(0),vertices.max(0)])-np.asarray([p.min(0),p.max(0)])))/span)
    if not np.isfinite(p).all() or bounds_error>.02:raise ValueError('源网格简化超出轮廓保护范围')
    report.update(applied=True,method='topology-preserving quadric simplification',target_faces=target,
                  faces=len(f),vertices=len(p),bounds_error=bounds_error)
    return p,f,report
