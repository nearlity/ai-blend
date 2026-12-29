"""Build a separate real-time presentation of an exposure-indexed editable scene."""
from fractions import Fraction
import math


def build(scene, clock):
    import bpy
    try:
        from .compat import action_curves
        from .previs_exposure_clock import playback_rate
    except ImportError:
        from compat import action_curves
        from previs_exposure_clock import playback_rate
    existing=next((s for s in bpy.data.scenes if s.get('octap_exposure_edit_scene')==scene),None)
    if existing is not None:return existing
    rate=playback_rate(clock);tick=Fraction(*clock['time_base'])
    count=math.ceil(rate*tick*clock['end_tick'])
    max_rate=scene.render.bl_rna.properties['fps'].hard_max
    max_frame=scene.bl_rna.properties['frame_end'].hard_max
    if rate>max_rate or count>max_frame:
        scene['octap_exposure_playback_note']='源时码保留；输出的逐曝光时钟超出 Blender 帧范围'
        return None
    playback=bpy.data.scenes.new(scene.name+' · 原曝光时码')
    try:
        playback.render.engine=scene.render.engine
        playback.render.resolution_x=scene.render.resolution_x;playback.render.resolution_y=scene.render.resolution_y
        playback.render.resolution_percentage=scene.render.resolution_percentage
        playback.render.fps=rate;playback.render.fps_base=1.
        playback.frame_start=1;playback.frame_end=count
        editor=playback.sequence_editor_create()
        original=editor.strips.new_scene('原始曝光序号',scene,channel=1,frame_start=1)
        original.scene_input='CAMERA'
        original.frame_final_duration=count
        speed=editor.strips.new_effect('原片显示时长',type='SPEED',channel=2,frame_start=1,input1=original)
        speed.speed_control='FRAME_NUMBER';speed.use_frame_interpolate=False
        for i,at in enumerate(clock['pts_ticks']):
            speed.speed_frame_number=i
            speed.keyframe_insert('speed_frame_number',frame=float(1+at*tick*rate))
        for curve in action_curves(playback.animation_data.action,playback.animation_data.action_slot):
            for k in curve.keyframe_points:k.interpolation='CONSTANT'
        speed.speed_frame_number=0.
        playback.frame_set(1)
        playback['octap_exposure_edit_scene']=scene
        scene['octap_exposure_playback_scene']=playback
        scene['octap_exposure_editing_mode']='每一编辑帧对应一张原始曝光，原片实际时长可在原曝光时码场景查看'
        return playback
    except BaseException:
        bpy.data.scenes.remove(playback)
        raise

