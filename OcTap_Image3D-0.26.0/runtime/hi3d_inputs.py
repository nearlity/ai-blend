"""Choose immutable Hi3D inputs and frame the original photo once.

U2Net follows its released RGB/ImageNet normalization and min/max mask.
The final transparent composite matches rembg's default naive cutout; the
Hi3D pipeline itself subsequently applies its own 1.2 subject padding.
"""
from pathlib import Path


def select(info, manifest):
    surface = 'source' if info.get('source') is not None else 'working'
    view = info['provenance']['views']['front']
    resource = view.get('original_resource') or view['resource']
    if resource not in info['resources']:
        resource = view['resource']
    image = Path(manifest).parent/info['resources'][resource]['file']
    return info[surface], image, dict(input_surface=surface, image_resource=resource,
                                    original_image=resource == view.get('original_resource'))


def image_for_pipeline(info, manifest, runtime):
    import hashlib
    import numpy as np
    from PIL import Image, ImageOps
    _, path, report = select(info, manifest)
    image = ImageOps.exif_transpose(Image.open(path)).convert('RGBA')
    if not report['original_image']:
        report['background'] = 'legacy_cached_foreground'
        return image, report
    model = Path(runtime)/'models/u2net/u2net.onnx'
    if not model.is_file():
        # Existing 10 v1 remains usable without network access. Its cached
        # foreground image is a compatibility path, explicitly recorded.
        view = info['provenance']['views']['front']
        prepared = Path(manifest).parent/info['resources'][view['resource']]['file']
        report.update(background='legacy_prepared_fallback', original_image=False,
                      image_resource=view['resource'])
        return Image.open(prepared).copy(), report
    digest = hashlib.md5()
    with model.open('rb') as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    if digest.hexdigest() != '60024c5c889badc19c04ad937298a77b':
        raise ValueError('Hi3D 去背景模型校验失败')
    import onnxruntime as ort
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
    pixels = np.asarray(image.convert('RGB').resize((320, 320), Image.Resampling.LANCZOS))
    pixels = pixels/max(float(pixels.max()), 1e-6)
    normalized = (pixels-np.array([.485, .456, .406]))/np.array([.229, .224, .225])
    tensor = normalized.transpose(2, 0, 1)[None].astype(np.float32)
    prediction = session.run(None, {session.get_inputs()[0].name: tensor})[0][0, 0]
    low, high = float(prediction.min()), float(prediction.max())
    if high-low < 1e-8:
        raise ValueError('Hi3D 去背景没有识别到有效主体')
    mask = Image.fromarray(np.uint8(np.clip((prediction-low)/(high-low), 0, 1)*255))
    mask = mask.resize(image.size, Image.Resampling.LANCZOS)
    result = Image.composite(image, Image.new('RGBA', image.size, 0), mask)
    report.update(background='u2net_original', prepared_size=list(result.size),
                  alpha_bbox=result.getchannel('A').getbbox(), image_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return result, report
