"""Register original front detail and balance overlapping generated views.

Only images are refined. The original inference frames, mesh and UV remain
unchanged, so retrying a bake never compounds a previous correction.
"""
import time
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter
try:
    from . import view_projection as projection
except ImportError:
    import view_projection as projection


def reference_canvas(image, size=512):
    image=image.convert('RGBA');bbox=image.getchannel('A').getbbox()
    if not bbox:raise ValueError('Empty front reference')
    crop=image.crop(bbox);small=crop.copy();small.thumbnail((460,460),Image.Resampling.LANCZOS)
    ratio=size/512
    canvas=Image.new('RGBA',(size,size),(0,0,0,0))
    canvas.alpha_composite(crop.resize((round(small.width*ratio),round(small.height*ratio)),Image.Resampling.LANCZOS),
                           (round(((512-small.width)//2)*ratio),round(((512-small.height)//2)*ratio)))
    return np.asarray(canvas,np.float32)/255


def low_color(rgb,mask,sigma):
    support=gaussian_filter(mask.astype(np.float32),sigma)
    return gaussian_filter(rgb*mask[:,:,None],(sigma,sigma,0))/np.maximum(support[:,:,None],1e-6)


def _silhouette_similarity(source_alpha,target_mask):
    """Scale/translation taking target pixels to source pixels from mask moments.

    The photo canvas is framed by its 2D bounds while Paint frames follow the 3D
    bounding sphere; long tails or depth make their scales differ by 10-60%.
    Removing that global difference first leaves optical flow only the local
    residual, so eyes are not dragged by a whole-body offset.
    """
    ys,xs=np.nonzero(source_alpha>.5);yt,xt=np.nonzero(target_mask)
    if len(xs)<256 or len(xt)<256:return None
    spread=lambda x,y:float(np.sqrt(np.var(x)+np.var(y)))
    scale=spread(xs,ys)/max(spread(xt,yt),1e-6)
    if not .6<=scale<=1.6:return None
    return np.array([[scale,0,xs.mean()-scale*xt.mean()],[0,scale,ys.mean()-scale*yt.mean()]],np.float32)


def _coherent_features(confidence,photo,generated,guard):
    """Small features (iris, pupil, nostril, button) use one source, never a mix.

    A partially accepted eye blends the photo iris with the generated one and
    reads as a double or half pupil. Each small high-contrast component takes
    its majority decision; large textured areas keep the per-pixel confidence.
    """
    import cv2
    from scipy import ndimage
    luma=np.array([.299,.587,.114],np.float32)
    feature=np.zeros(confidence.shape,bool)
    for rgb in (photo,generated):
        grey=gaussian_filter(rgb@luma,2)
        feature|=np.abs(grey-gaussian_filter(grey,10))>.07
    feature&=guard>0
    labels,count=ndimage.label(cv2.dilate(np.uint8(feature),np.ones((5,5),np.uint8)))
    if not count:return confidence,0
    index=np.arange(1,count+1)
    area=ndimage.sum(np.ones_like(confidence),labels,index)
    mean=ndimage.mean(confidence,labels,index)
    small=area<max(64.,.02*float((guard>0).sum()))
    keep=np.zeros(count+1,np.int32);keep[1:]=np.where(small,index,0)
    chosen=keep[labels]
    grown=ndimage.grey_dilation(chosen,size=(5,5))
    decision=np.zeros(count+1,np.float32);decision[1:]=(mean>=.75).astype(np.float32)
    hard=np.where(grown>0,decision[grown],confidence)
    # Hard inside each component; only its outer two-pixel ring is softened.
    soft=gaussian_filter(hard,1.)
    result=np.where(chosen>0,hard,np.where(grown>0,soft,confidence))*guard
    return result.astype(np.float32),int(small.sum())


def register_front(reference,target,mask,strength):
    """Bounded target-to-photo flow with reverse consistency and alpha guards."""
    try:
        import cv2
    except ImportError:
        return target,mask,dict(applied=False,reason='OpenCV unavailable; retain generated Paint')
    if target.shape!=(512,512,3) or mask.shape!=(512,512) or mask.sum()<256:
        return target,mask,dict(applied=False,reason='unsupported control size or insufficient foreground')
    source=reference_canvas(reference)
    prealign=_silhouette_similarity(source[:,:,3],mask)
    if prealign is not None:
        source=cv2.warpAffine(source,prealign,(512,512),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT)
    photo=source[:,:,:3]*source[:,:,3:4]+.5*(1-source[:,:,3:4])
    dest=np.where(mask[:,:,None],target,.5)
    grey=lambda x:cv2.GaussianBlur(cv2.cvtColor(np.uint8(np.clip(x,0,1)*255),cv2.COLOR_RGB2GRAY),(0,0),2)
    engine=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    engine.setUseSpatialPropagation(True)
    flow=engine.calc(grey(dest),grey(photo),None)
    reverse=engine.calc(grey(photo),grey(dest),None)
    # Align broad shape, not each generated button/freckle independently: fine
    # diffusion inventions must not collapse or duplicate original details.
    # After silhouette pre-alignment only a residual remains, so a lighter
    # field keeps eyes on their own local correspondence.
    flow=gaussian_filter(flow,(3,3,0))
    reverse=gaussian_filter(reverse,(3,3,0))
    yy,xx=np.mgrid[:512,:512].astype(np.float32)
    mx,my=xx+flow[:,:,0],yy+flow[:,:,1]
    warped=cv2.remap(source,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    backward=cv2.remap(reverse,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    error=np.linalg.norm(flow+backward,axis=2);magnitude=np.linalg.norm(flow,axis=2)
    confidence=np.clip((3-error)/2,0,1)
    # Small missing details in diffusion (buttons, freckles) are not a reason
    # to paste a blurred generated island inside an otherwise registered photo.
    # Bridge only small enclosed confidence gaps, retaining displacement/alpha
    # guards and large uncertain regions.
    confidence=cv2.morphologyEx(confidence,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21)))
    limit=24 if prealign is not None else 40
    guard=(mask*(warped[:,:,3]>.98)).astype(np.float32)
    confidence*=np.clip((limit-magnitude)/16,0,1)*guard
    confidence*=np.clip(cv2.distanceTransform(np.uint8(confidence>.1),cv2.DIST_L2,5)/5,0,1)
    warped_photo=warped[:,:,:3]*warped[:,:,3:4]+.5*(1-warped[:,:,3:4])
    confidence,features=_coherent_features(confidence,warped_photo,dest,guard)
    report=dict(applied=True,method='silhouette pre-alignment; bounded bidirectional residual registration; '
                'coherent small features; original high-resolution front; scalar lighting',
                accepted_fraction=float(np.mean(confidence[mask]>.5)),flow_median=float(np.median(magnitude[mask])),
                flow_p95=float(np.percentile(magnitude[mask],95)),consistency_median=float(np.median(error[mask])),
                max_displacement_pixels=limit,registration_size=512,detail_size=1024,coherent_features=features,
                prealign=None if prealign is None else dict(scale=float(prealign[0,0]),
                    shift=[float(prealign[0,2]),float(prealign[1,2])]))
    if report['accepted_fraction']<.2:
        return target,mask,dict(report,applied=False,reason='insufficient reliable correspondence; retain generated Paint')
    # Sample real source pixels at higher resolution; do not upscale the
    # low-resolution diffusion output and label that as restored source detail.
    source2=reference_canvas(reference,1024)
    if prealign is not None:
        high=prealign.copy();high[:,2]*=2
        source2=cv2.warpAffine(source2,high,(1024,1024),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT)
    y2,x2=np.mgrid[:1024,:1024].astype(np.float32)
    flow2=cv2.resize(flow,(1024,1024),interpolation=cv2.INTER_LINEAR)*2
    warped=cv2.remap(source2,x2+flow2[:,:,0],y2+flow2[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    confidence=cv2.resize(confidence,(1024,1024),interpolation=cv2.INTER_LINEAR)*(warped[:,:,3]>.98)*strength
    mask2=cv2.resize(mask.astype(np.uint8),(1024,1024),interpolation=cv2.INTER_NEAREST).astype(bool)
    target2=cv2.resize(target,(1024,1024),interpolation=cv2.INTER_LINEAR)
    original=projection.linear_rgb(warped[:,:,:3]);generated=projection.linear_rgb(target2)
    original_low=low_color(original,warped[:,:,3]*mask2,14);generated_low=low_color(generated,mask2,14)
    luma=np.array([.2126,.7152,.0722],np.float32)
    # Only soften exposure toward the generated frame. The former 0.75-1.5
    # range saturated on every sample and rebased the photo on the generated
    # (often darker, delit) luminance: faces came back tanned or grey.
    raw=(generated_low@luma+.02)/(original_low@luma+.02)
    gain=np.clip(raw,.85,1.18)
    support=mask2&(confidence>.5)
    report['front_gain']=dict(range=[.85,1.18],clipped_fraction=float(np.mean((raw[support]<.85)|(raw[support]>1.18)))
                              if support.any() else 0.,median=float(np.median(raw[support])) if support.any() else 1.)
    candidate=np.clip(original*gain[:,:,None],0,1)
    value=generated*(1-confidence[:,:,None])+candidate*confidence[:,:,None]
    return np.clip(projection.srgb(value),0,1),mask2,report


def project_reference(info,manifest,record,size=1024,*,view_name='front'):
    """Put observed photo pixels into the control camera before image registration.

    The saved projection camera is bound to the reference hash. Depth tests use
    the source surface, so a front photo cannot color a back or hidden collar.
    No old atlas (including its inferred fill) is used.
    """
    camera=((info['provenance'].get('bake_report') or {}).get('projection') or {}).get('views',{}).get(view_name)
    ref=info['provenance'].get('views',{}).get(view_name,{}).get('resource')
    if not camera or not camera.get('used') or not ref:return None
    if camera.get('input_sha256')!=info['resources'][ref]['sha256']:return None
    rgba=np.asarray(Image.open(manifest.parent/info['resources'][ref]['file']).convert('RGBA'),np.float32)[::-1]/255
    mesh=info['working'];vertices,faces=mesh['vertices'],mesh['faces'];corner=mesh.get('normals')
    if corner is None:return None
    # Occlusion is tested on the same working surface that is sampled. A
    # high-poly source depth sits slightly in front of decimated points on
    # noses and hair tips and rejected them as a bright ring.
    depth=projection.depth_buffer(vertices,faces,camera,(768,768))
    target=record['camera'];uv,z=projection.project(vertices,target)
    target_depth=projection.depth_buffer(vertices,faces,target,(size,size)).ravel()
    result=np.zeros((size*size,4),np.float32)
    tolerance=float(np.linalg.norm(np.ptp(vertices,axis=0)))*.0025
    for pixels,ids,bary in projection.raster_batches(uv,faces,(size,size)):
        visible=np.einsum('ij,ij->i',bary,z[faces[ids]])<=target_depth[pixels]+1e-7
        pixels,ids,bary=pixels[visible],ids[visible],bary[visible]
        points=np.einsum('ij,ijk->ik',bary,vertices[faces[ids]])
        normals=np.einsum('ij,ijk->ik',bary,corner[ids]);normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-8)
        value,weight=projection.project_samples(points,normals,rgba,camera,depth,tolerance)
        confidence=np.clip((np.cbrt(weight)-.25)/.35,0,1)
        result[pixels,:3]=projection.srgb(value);result[pixels,3]=confidence
    return result.reshape(size,size,4)


def restore_microdetail(image,observed,strength):
    """Transfer only photographed fine luminance, not edges or inferred fill.

    Diffusion can omit weave while optical flow is uncertain on an otherwise
    uniform garment. A small scale-separated residual restores those fibers
    without copying a second mouth, collar outline, or colored fringe.
    """
    import cv2
    size=observed.shape[0]
    rgb=cv2.resize(image,(size,size),interpolation=cv2.INTER_LINEAR)
    alpha=observed[:,:,3]
    source=projection.linear_rgb(observed[:,:,:3])
    luma=np.array([.2126,.7152,.0722],np.float32)
    log=np.log(np.maximum(source@luma,.025))
    # Missing projected pixels carry no photographed luminance. Including
    # their black RGB in the blur creates bright rings inside valid skin.
    support=(alpha>.98).astype(np.float32)
    def observed_low(sigma):
        weight=gaussian_filter(support,sigma)
        return gaussian_filter(log*support,sigma)/np.maximum(weight,1e-6)
    small=observed_low(2.4);broad=observed_low(7)
    detail=np.clip(log-small,-.32,.32)
    # Strong boundaries and narrow visibility gaps are not material texture.
    safe=cv2.erode(np.uint8(alpha>.98),np.ones((7,7),np.uint8)).astype(np.float32)
    edge=np.clip(1-np.abs(small-broad)/.18,0,1)
    amount=safe*edge*float(strength)
    linear=projection.linear_rgb(rgb)
    current=np.log(np.maximum(linear@luma,.025))
    existing=current-gaussian_filter(current,2.4)
    source_energy=gaussian_filter(detail*detail,3)
    existing_energy=gaussian_filter(existing*existing,3)
    missing=np.clip(1-np.sqrt(existing_energy/np.maximum(source_energy,1e-8)),0,1)
    amount*=missing
    result=np.clip(projection.srgb(linear*np.exp(detail*amount)[:,:,None]),0,1)
    return result,dict(applied=bool(np.any(amount>.1)),method='observed fine luminance only; normalized visibility support; edge guarded',
                       affected_fraction=float(np.mean(amount>.1)),max_log_gain=.32)


def align_observation(observed,image):
    """Register camera-projected observations without trusting their missing pixels.

    Silhouette agreement is insufficient for eyes and mouths. The camera can
    fit the body while a small image-to-mesh offset moves the iris. Bound and
    reverse-check the remaining image correspondence before compositing.
    """
    import cv2
    size=observed.shape[0]
    dest=cv2.resize(image,(size,size),interpolation=cv2.INTER_LINEAR)
    alpha=observed[:,:,3]
    source=observed[:,:,:3]*alpha[:,:,None]+dest*(1-alpha[:,:,None])
    def grey(rgb):
        small=cv2.resize(rgb,(512,512),interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(cv2.cvtColor(np.uint8(np.clip(small,0,1)*255),cv2.COLOR_RGB2GRAY),(0,0),2)
    engine=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    a,b=grey(source),grey(dest)
    flow=gaussian_filter(engine.calc(b,a,None),(2,2,0))
    reverse=gaussian_filter(engine.calc(a,b,None),(2,2,0))
    yy,xx=np.mgrid[:512,:512].astype(np.float32)
    backward=cv2.remap(reverse,xx+flow[:,:,0],yy+flow[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    error=np.linalg.norm(flow+backward,axis=2);magnitude=np.linalg.norm(flow,axis=2)
    confidence=np.clip((2.5-error)/1.5,0,1)*np.clip((24-magnitude)/8,0,1)
    field=cv2.resize(flow,(size,size),interpolation=cv2.INTER_LINEAR)*(size/512)
    yy,xx=np.mgrid[:size,:size].astype(np.float32)
    warped=cv2.remap(observed,xx+field[:,:,0],yy+field[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    warped[:,:,3]*=cv2.resize(confidence,(size,size),interpolation=cv2.INTER_LINEAR)
    return warped,dict(method='bounded source-camera correspondence with reverse check',
        max_displacement_pixels=24,registration_size=512,flow_median=float(np.median(magnitude)),
        consistent_fraction=float(np.mean(confidence>.5)))


def observed_fallback(image,observed,camera,strength,*,coherent_features=True):
    """Keep well-aligned observed surfaces when diffusion cannot be registered.

    Unlike mixing the old atlas this contains only depth-tested source pixels;
    boundaries and grazing observations fade to the generated view.
    """
    import cv2
    alignment=camera.get('interior_alignment',{}).get('selected_agreement',0.)
    if camera.get('silhouette_iou',0)<.7 or alignment<.4:
        return image,dict(applied=False,reason='source camera evidence too weak')
    size=observed.shape[0]
    rgb=cv2.resize(image,(size,size),interpolation=cv2.INTER_LINEAR)
    mask=observed[:,:,3]>(.98 if coherent_features else .05)
    if np.count_nonzero(mask)<64:
        return rgb,dict(applied=False,reason='insufficient aligned observed surface')
    alpha=np.clip(cv2.distanceTransform(np.uint8(mask),cv2.DIST_L2,5)/(12 if coherent_features else 3),0,1)*strength
    if not coherent_features:alpha*=np.clip((observed[:,:,3]-.05)/.65,0,1)
    generated=projection.linear_rgb(rgb);source=projection.linear_rgb(observed[:,:,:3])
    luma=np.array([.2126,.7152,.0722],np.float32)
    old=low_color(source,mask,24)@luma;new=low_color(generated,mask,24)@luma
    gain=np.clip((new+.02)/(old+.02),.85,1.18)
    # Incomplete support must not splice half an iris or a second tooth into
    # the generated feature. Reject its neighbourhood as one coherent region.
    if coherent_features:
        source_luma=source@luma;generated_luma=generated@luma
        sl=gaussian_filter(source_luma,3);dl=gaussian_filter(generated_luma,3)
        feature=np.maximum(np.abs(sl-gaussian_filter(sl,14)),np.abs(dl-gaussian_filter(dl,14)))>.08
        uncertain=(observed[:,:,3]<.9)&feature
        _,labels=cv2.connectedComponents(cv2.dilate(np.uint8(feature),np.ones((5,5),np.uint8)))
        affected=np.unique(labels[uncertain]);affected=affected[affected!=0]
        reject=maximum_filter(np.isin(labels,affected).astype(np.float32),size=41)
        alpha*=1-gaussian_filter(reject,5)
    candidate=source*gain[:,:,None]
    # Preserve observed texture, but match broad colour before feathering.
    # Otherwise changing visibility paints broad dark/bright islands on fur.
    if coherent_features:
        old_color=low_color(candidate,mask,16);new_color=low_color(generated,mask,16)
        correction=new_color-old_color
        # Keep the global reference hue. Only local deviations correct seams.
        correction-=np.median(correction[mask],axis=0)
        candidate=np.clip(candidate+np.clip(correction,-.08,.08),0,1)
    result=generated*(1-alpha[:,:,None])+candidate*alpha[:,:,None]
    return np.clip(projection.srgb(result),0,1),dict(applied=True,
        method='depth-tested source camera fallback; no atlas fill; feathered observed surfaces',
        observed_fraction=float(np.mean(alpha>.5)),silhouette_iou=camera['silhouette_iou'],interior_agreement=alignment,
        coherent_feature_guard=coherent_features,broad_color_matched=coherent_features)


def balance_views(mesh,images,masks,depths,records,*,anchors=(0,)):
    """Use the same surface points to correct broad color across view borders."""
    if max(max(image.shape[:2]) for image in images)>512:
        # Solve only broad colour at control resolution. Upsample its additive
        # linear-light correction, never the generated detail itself.
        import cv2
        small=[cv2.resize(image,(512,512),interpolation=cv2.INTER_AREA) for image in images]
        small_masks=[cv2.resize(mask.astype(np.uint8),(512,512),interpolation=cv2.INTER_NEAREST).astype(bool)
                     for mask in masks]
        balanced,report=balance_views(mesh,small,small_masks,depths,records,anchors=anchors)
        result=[]
        for index,(image,before,after,mask) in enumerate(zip(images,small,balanced,masks)):
            if index in anchors:
                result.append(image.copy());continue
            delta=projection.linear_rgb(after)-projection.linear_rgb(before)
            delta=cv2.resize(delta,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_LINEAR)
            result.append(np.clip(projection.srgb(projection.linear_rgb(image)+delta*mask[:,:,None]),0,1))
        report['balance_resolution']=512
        report['generated_detail_retained']=True
        return result,report
    vertices,faces=mesh['vertices'],mesh['faces']
    corner=mesh.get('normals')
    points=vertices[faces].mean(1)
    if corner is None:
        tri=vertices[faces];normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    else:normals=corner.mean(1)
    normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-8)
    # Bound CPU and memory for high-face-count imported assets.
    stride=max(1,len(points)//100000);points=points[::stride];normals=normals[::stride]
    tolerance=np.linalg.norm(np.ptp(vertices,axis=0))*.003
    weights=[];uvs=[]
    for image,mask,depth,record in zip(images,masks,depths,records):
        _,weight=projection.project_samples(points,normals,np.dstack((image,mask)),record['camera'],depth,tolerance)
        weights.append(weight);uvs.append(projection.project(points,record['camera'])[0])
    weights=np.asarray(weights)
    for index in anchors:weights[index]*=4
    values_rgb=[projection.linear_rgb(image) for image in images];errors=[]
    for _ in range(4):
        lows=[low_color(image,mask,image.shape[0]/64) for image,mask in zip(values_rgb,masks)]
        values=np.asarray([projection.sample(image,uv) for image,uv in zip(lows,uvs)])
        accum=(values*weights[:,:,None]).sum(0);total=weights.sum(0);iteration=[]
        for index in range(1,len(images)):
            if index in anchors:continue
            height,width=images[index].shape[:2]
            others=total-weights[index];use=(weights[index]>.025)&(others>.1)
            if use.sum()<32:continue
            delta=(accum[use]-values[index,use]*weights[index,use,None])/others[use,None]-values[index,use]
            confidence=np.minimum(weights[index,use],others[use])
            iteration.append(float(np.average(np.linalg.norm(delta,axis=1),weights=confidence)))
            xy=np.clip((uvs[index][use]*[width,height]).astype(int),[0,0],[width-1,height-1]);flat=xy[:,1]*width+xy[:,0]
            numerator=np.zeros((height*width,3),np.float32);denominator=np.zeros(height*width,np.float32)
            np.add.at(numerator,flat,delta*confidence[:,None]);np.add.at(denominator,flat,confidence)
            support=gaussian_filter(denominator.reshape(height,width),16)
            correction=gaussian_filter(numerator.reshape(height,width,3),(16,16,0))/np.maximum(support[:,:,None],.001)
            values_rgb[index]=np.clip(values_rgb[index]+np.clip(correction,-.12,.12)*.7*masks[index][:,:,None],0,1)
        errors.append(iteration)
    result=[np.clip(projection.srgb(image),0,1) for image in values_rgb]
    return result,dict(applied=any(errors),method='surface-overlap low-frequency RGB correction; anchored observations',
                       anchored_views=list(anchors),
                       iterations=4,overlap_errors=errors,sampled_faces=len(points))


def calibrate_palette(images, masks, observed):
    """One bounded colour transform for all views; never copy photo pixels.

    The source camera supplies robust colour samples, not a detail layer. A
    colour gets the same correction on the front and back, preserving the
    model's eye positions and patterns even when the photo is misregistered.
    """
    if observed is None:
        return images, dict(applied=False, reason='no verified source camera')
    try:
        from . import palette_transfer
    except ImportError:
        import palette_transfer
    size=observed.shape[0]
    small=np.asarray(Image.fromarray(np.uint8(np.clip(images[0],0,1)*255)).resize((size,size),Image.Resampling.LANCZOS),np.float32)/255
    mask=np.asarray(Image.fromarray(masks[0]).resize((size,size),Image.Resampling.NEAREST))
    generated=projection.linear_rgb(small)
    target=projection.linear_rgb(observed[:,:,:3])
    luma=target@np.array([.2126,.7152,.0722],np.float32)
    valid=mask&(observed[:,:,3]>.98)&(luma>.004)&(luma<.8)
    model=palette_transfer.fit(generated[valid],target[valid])
    if model is None:
        return images, dict(applied=False, reason='too few reliable colour samples')
    # Bound lighting baked into the photo. Do not amplify small colour clusters
    # or fit individual freckles, iris edges or nostrils.
    limits=np.array([.08,.06,.06])
    model['destination']=model['source']+.7*np.clip(model['destination']-model['source'],-limits,limits)
    model['scale']=1+.7*(np.clip(model['scale'],.9,1.15)-1)
    result=[]
    for image in images:
        corrected=palette_transfer.apply(model,projection.linear_rgb(image).reshape(-1,3))
        result.append(projection.srgb(corrected).reshape(image.shape).astype(np.float32))
    # This measures only paired palette samples, not overall image fidelity.
    before=palette_transfer.oklab(generated[valid]);reference=palette_transfer.oklab(target[valid])
    after=palette_transfer.oklab(palette_transfer.apply(model,generated[valid]))
    return result, dict(applied=True, method='bounded colour-only OKLab palette; identical transform across all views',
        pairs=int(valid.sum()), photo_overlay=False, strength=.7, max_lab_shift=(limits*.7).tolist(),
        paired_median_error_before=float(np.median(np.linalg.norm(before-reference,axis=1))),
        paired_median_error_after=float(np.median(np.linalg.norm(after-reference,axis=1))))


def prepare(info,manifest,directory,records,strength,*,preserve_views=False):
    started=time.monotonic();images=[];masks=[];depths=[]
    for record in records:
        index=record['index'];path=directory/f'super-paint-{index}.png'
        if not path.is_file():path=directory/f'paint-{index}.png'
        image=np.asarray(Image.open(path).convert('RGB'),np.float32)/255
        depth=np.load(directory/f'depth-{index}.npy',allow_pickle=False)
        mask=np.asarray(Image.fromarray(np.isfinite(depth)).resize((image.shape[1],image.shape[0]),Image.Resampling.NEAREST))
        images.append(image);masks.append(mask);depths.append(depth)
    ref=info['provenance'].get('views',{}).get('front',{}).get('resource')
    registration=dict(applied=False,reason='front detail preservation disabled')
    if strength>0 and ref:
        reference=Image.open(manifest.parent/info['resources'][ref]['file']).convert('RGBA')
        projected=project_reference(info,manifest,records[0])
        images[0],masks[0],registration=register_front(reference,images[0],masks[0],strength)
        if projected is not None:
            Image.fromarray(np.uint8(np.clip(projected,0,1)*255)).save(directory/'projected-reference.png')
            if not registration.get('applied'):
                projected,alignment=align_observation(projected,images[0])
                registration['source_camera_alignment']=alignment
                camera=info['provenance']['bake_report']['projection']['views']['front']
                images[0],fallback=observed_fallback(images[0],projected,camera,strength)
                registration['observed_surface_fallback']=fallback
            else:
                # The successful colour warp does not move the camera-projected
                # microdetail layer. Register it too, or an old eyebrow/nose
                # edge becomes a bright wrinkle on the newly aligned skin.
                projected,alignment=align_observation(projected,images[0])
                registration['microdetail_alignment']=alignment
            images[0],detail=restore_microdetail(images[0],projected,strength)
            masks[0]=np.asarray(Image.fromarray(masks[0]).resize((1024,1024),Image.Resampling.NEAREST))
            registration['observed_microdetail']=detail
    anchors=[0];additional={}
    if preserve_views and strength>0:
        cameras=((info['provenance'].get('bake_report') or {}).get('projection') or {}).get('views',{})
        for view in ('back','left','right'):
            camera=cameras.get(view)
            if not camera or not camera.get('used'):continue
            direction=np.asarray(camera['basis'])[2]
            scores=[float(np.asarray(record['camera']['basis'])[2]@direction) for record in records]
            index=int(np.argmax(scores))
            if index==0 or index in anchors or scores[index]<.8:continue
            observed=project_reference(info,manifest,records[index],view_name=view)
            if observed is None:continue
            # The fitted camera binds observations to the mesh, not to invented markings.
            alignment=dict(method='fixed source-camera projection; no warp toward generated texture')
            # A connected scale/fur pattern can span the entire side or back.
            # The front iris guard must not reject it all for touching a silhouette.
            value,transfer=observed_fallback(images[index],observed,camera,strength,coherent_features=False)
            additional[view]=dict(control_index=index,alignment=alignment,transfer=transfer)
            if not transfer.get('applied'):continue
            value,detail=restore_microdetail(value,observed,strength)
            images[index]=value
            masks[index]=np.asarray(Image.fromarray(masks[index]).resize((value.shape[1],value.shape[0]),Image.Resampling.NEAREST))
            additional[view]['microdetail']=detail
            Image.fromarray(np.uint8(np.clip(observed,0,1)*255)).save(directory/f'projected-{view}.png')
            anchors.append(index)
    images,balance=balance_views(info['working'],images,masks,depths,records,anchors=tuple(anchors))
    palette=dict(applied=False,reason='legacy photo fusion requested')
    if strength<=0:
        observed=project_reference(info,manifest,records[0],size=512)
        images,palette=calibrate_palette(images,masks,observed)
    prepared=[]
    for image,mask,depth,record in zip(images,masks,depths,records):
        # Preserve all raw Paint frames for deterministic retry and diagnosis.
        path=directory/f'refined-{record["index"]}.png'
        quantized=np.uint8(np.clip(image,0,1)*255);Image.fromarray(quantized).save(path)
        prepared.append((np.dstack((quantized.astype(np.float32)/255,mask)),record['camera'],depth))
    return prepared,dict(registration=registration,balance=balance,palette=palette,seconds=time.monotonic()-started,
                         additional_references=additional,anchored_views=anchors,preserve_views=bool(preserve_views),
                         original_frames_unchanged=True,photo_reference_available=bool(ref)),not bool(ref)
