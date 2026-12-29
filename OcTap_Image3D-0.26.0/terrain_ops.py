"""One-click terrain chains; background and geometry keep separate undo steps."""
import math

import bpy
import numpy as np
from bpy.props import FloatProperty, StringProperty

from . import ai_jobs
from .error_reporting import report_error

DEFAULT_DENSITY = 1 / 128


def needs_background(alpha, has_background=False):
    values = np.asarray(alpha)
    if values.ndim != 2 or not values.size:
        raise ValueError('图片透明度无效')
    # image_pixels uses 8-bit alpha; slightly antialiased edges count as transparency.
    return not has_background and np.count_nonzero(values < 255) / values.size < .01


def depth_settings_snapshot(*, explicit=False):
    """Freeze routing identity without changing preferences or creating a worker."""
    prefs = ai_jobs.preferences()
    if explicit:
        from .request_policy import action_preferences
        prefs = action_preferences(prefs, 'depth', explicit=True)
    backend, root = ai_jobs.runtime_route(prefs, 'depth')
    state = ai_jobs._runtime_state(root, backend)
    choice = ai_jobs.depth_model_choice(prefs)
    if choice == 'auto':
        choice = 'high' if state.get('high_depth') else 'standard'
    params = {'depth_model':choice, 'max_side':int(prefs.ai_max_side),
              'num_tokens':int(prefs.ai_num_tokens), 'accelerator':'auto' if prefs.ai_use_gpu else 'cpu'}
    return {'backend':backend, 'root':str(root), 'quality':prefs.ai_depth_quality,
            'params':params, 'model':ai_jobs._model_snapshot(root, backend, 'depth', params)}


def validate_chain_settings(request):
    if request.get('terrain_chain'):
        if request.get('chain_epoch') != ai_jobs._epoch:
            raise ValueError('已撤销或切换工程，地形任务已过期')
        if request.get('terrain_depth_settings') != depth_settings_snapshot():
            raise ValueError('深度档或参数已改变，请重新生成地形')


def start_terrain(reference, density, *, closure=False):
    from .licensing import require_active
    require_active()
    from .reference_ai import FULL_PATH, discard_speculative
    from .shape_ops import image_pixels, reference_frame
    from .background_threshold import current_threshold
    reference_frame(reference)
    density = float(density)
    if not math.isfinite(density) or not .0001 <= density <= .2:
        raise ValueError('地形密度超出范围')
    prefs = ai_jobs.preferences()
    frozen = depth_settings_snapshot()
    alpha = image_pixels(reference.data)['alpha']
    operation = 'background' if needs_background(alpha, current_threshold(reference) is not None) else 'depth'
    discard_speculative(reference)
    request = {'path_uv':[list(p) for p in FULL_PATH], 'shape':'FLAT',
               'edge_length':prefs.edge_length, 'alpha_threshold':prefs.alpha_threshold,
               'fine_outline':prefs.fine_outline, 'thickness':.06,
               'terrain':True, 'terrain_density':density, 'terrain_chain':True,
               'closure':bool(closure),
               'chain_epoch':ai_jobs._epoch, 'terrain_depth_settings':frozen}
    return ai_jobs.enqueue(operation, reference, auto_request=request)


def continue_terrain(context, job, reference):
    """Called only after background commit; a failure must retain that undo step."""
    request = job.get('auto_request', {})
    if not request.get('terrain_chain') or job['operation'] != 'background':
        return None
    if job.get('terrain_followup_job'):
        return ai_jobs.find_job(job['terrain_followup_job'])
    validate_chain_settings(request)
    if context.scene.session_uid != request['scene_session_uid']:
        raise ValueError('工程场景已改变，地形任务已过期')
    # capture() replaces input/image/target identity with the new alpha result.
    followup = ai_jobs.enqueue('depth', reference, auto_request=dict(request))
    job['terrain_followup_job'] = followup['job_id']
    ai_jobs.save_record(job)
    return followup


class ISB_OT_terrain(bpy.types.Operator):
    bl_idname = 'isb.terrain'
    bl_label = '地形'
    bl_description = '按需去背景，再生成深度地形；分别撤销网格和去背景'
    reference_name: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    density: FloatProperty(name='地形间距', default=DEFAULT_DENSITY,
        min=.0001, max=.2, soft_min=.002, soft_max=.02, precision=4, options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def execute(self, context):
        try:
            reference = bpy.data.objects.get(self.reference_name) if self.reference_name else context.active_object
            density = self.density if self.properties.is_property_set('density') else ai_jobs.preferences().terrain_density
            from .cutout_controls import settings
            start_terrain(reference, density, closure=bool(settings(context).closure))
        except Exception as exc:
            report_error(self, exc)
            return {'CANCELLED'}
        return {'FINISHED'}


CLASSES = (ISB_OT_terrain,)
