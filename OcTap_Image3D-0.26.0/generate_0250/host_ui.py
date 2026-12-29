"""Cutout and account controls for the single Image3D card.

Layout lives here; actions keep using the host's existing operators and RNA.
Drawing reads cached account/job state and never starts a network request.
"""
import bpy
from . import card_style


def show_resources(context, account=False):
    from . import card
    from .. import settings_page
    settings_page.state(context)['open'] = False
    context.scene.isb_generation.sidebar_mode = 'GENERATE'
    card._state.update(tab='dl', scroll=0.)
    if account:
        card._state['open'].add('account')
    if context.area:
        context.area.tag_redraw()


def cutout_busy():
    from .. import ai_jobs
    return any(j['status'] not in ai_jobs.TERMINAL for j in ai_jobs.JOBS)


def cutout(context, ui):
    from .. import ai_jobs, cutout_controls, cutout_tool, sidebar_sections
    from ..clipboard_ops import image_reference
    from ..perspective_retry import available
    prefs = ai_jobs.preferences()
    state = cutout_controls.settings(context)
    ref = image_reference(context)
    put, field, choices, note, begin, end, buttons, dropdown = ui
    opened, panel = begin('cut_image', '图像', 'image')
    if opened:
        image = ref.data if ref else None
        path = bpy.path.abspath(image.filepath) if image and image.filepath else ''
        put('vslot', card_style.IMAGE_HEIGHT, path=path, image_data=image, ex='',
            text='参考图', placeholder='添加图片', big=True, slot='CUTOUT',
            remove_action=('op','isb_gen250.clear_cutout_image'),
            act=('sidebar', 'cut:import'))
    end(panel)
    active = cutout_tool.tool_active(context)
    put('run', card_style.PRIMARY_ACTION_HEIGHT, text='退出剪出' if active else '剪出 / 调整', icon='cut',
        act=('sidebar', 'cut:start') if context.mode == 'OBJECT' else None)
    opened, panel = begin('cut_settings', '剪出设置', 'tune')
    if opened:
        note('深度质量')
        buttons([(label, ('sidebar', 'depth:'+key), prefs.ai_depth_quality == key)
                 for key, label, _ in cutout_controls.DEPTH_PRESETS])
        field('边长', prefs, 'edge_length', .005, .1, decimals=3, tip='edge_length')
        for label, prop in [('透视 · P', 'perspective'), ('补面 · L', 'closure')]:
            put('switch', 26., gap=4., text=label, on=getattr(state, prop), act=('prop', (state, prop)))
    end(panel)
    opened, panel = begin('cut_outline', '选区与轮廓', 'eye')
    if opened:
        items=[(i.name, i.identifier) for i in state.bl_rna.properties['drawing_mode'].enum_items]
        choices(state, 'drawing_mode', items, h=28.)
        put('switch', 26., text='精细轮廓', on=prefs.fine_outline, act=('prop', (prefs, 'fine_outline')))
        field('透明度阈值', prefs, 'alpha_threshold', 0., 1., decimals=2)
    end(panel)
    opened, panel = begin('cut_tools', '调整工具', 'cut')
    if opened:
        put('btn', 30., text='正对图片 · W', act=('sidebar', 'cut:view') if active and cutout_tool.target(context) else None)
        choices(prefs, 'paste_mode', [('参考图', 'REFERENCE'), ('图片平面', 'PLANE')], h=30.)
        enabled = ref is not None and prefs.ai_depth_quality != 'FREE' and not cutout_busy()
        buttons([('高清 2×', ('sidebar', 'cut:upscale2') if enabled else None),
                 ('高清 4×', ('sidebar', 'cut:upscale4') if enabled else None)])
        put('btn', 28., text='地形', act=('sidebar', 'cut:terrain') if enabled else None)
        if ref and ref.get('isb_original_image'):
            put('btn', 28., text='恢复原图', act=('sidebar', 'cut:restore'))
        if available(context):
            put('btn', 28., text='补算深度后重试', act=('sidebar', 'cut:retry'))
    end(panel)
    # Shared history/material/task actions keep their existing implementation.
    rows=[]
    sidebar_sections.common(rows, 270., 0., context)
    if rows:
        opened, panel = begin('cut_result', '对象与结果', 'cube')
        if opened:
            for row in rows:
                key, text = row.get('key'), row['text']
                text=text.replace('MATERIAL', '材质')
                if not key:
                    note(text)
                else:
                    put('btn', 27., text=text,
                        act=('sidebar', key) if row.get('enabled', True) else None)
        end(panel)


def account(context, ui):
    from . import card
    from .. import licensing, license_ui
    put, field, choices, note, begin, end, buttons, dropdown = ui
    state=licensing.get_state()
    opened, panel=begin('account', '授权与设备', 'gear')
    if opened:
        busy=bool(state.get('busy'))
        manage = ('管理设备', ('op','isb.manage_license_devices') if state.get('management_available') and not busy else None)
        unbind = ('解绑本机', ('op','isb.deactivate_license_device') if license_ui.can_unbind_current(state) else None)
        if state.get('active'):
            note('%s · 设备 %s/%s · 永久授权' % (
                license_ui._PLANS.get(state.get('plan'), ''),
                state.get('devices_used', 0), state.get('max_devices', 0)))
            buttons([manage, unbind])
        else:
            owner=context.window_manager
            put('entry', 30., text='输入激活码', owner=owner, prop='isb_activation_code', password=True,
                act=None if busy else ('string', (owner, 'isb_activation_code')))
            actions = [('激活', None if busy else ('call',('isb.activate_license',{}))), unbind]
            if state.get('management_available'):
                actions.append(manage)
            buttons(actions)
        if state.get('management_available'):
            if context.window_manager.isb_devices_expanded:
                for device in state.get('devices',()):
                    if device.get('is_current'):
                        note(device['name']+' · 本机')
                    else:
                        buttons([(device['name'],None),('解绑', None if busy else
                            ('call',('isb.deactivate_license_device',{'device_id':device['id']})))])
                buttons([('刷新设备',None if busy else ('op','isb_gen250.refresh_devices'))])
                if not state.get('active'):
                    buttons([('激活本机',None if busy else ('op','isb.retry_license_activation'))])
        if state.get('message') and license_ui._last_error:
            note(state['message'])
        put('btn', 32., text='客服vx：octaptor', trailing_icon='copy', tip='support_copy', act=('call', ('isb.copy_support_contact', {})))
    end(panel)


def cutout_resources(context, ui):
    from . import installation_view
    put, field, choices, note, begin, end, buttons, dropdown = ui
    view = installation_view()
    for key,label in [('base','Cutout3D · 基础'),('pro','Cutout3D · Pro')]:
        installed = view['cutout'][key]
        note(label, (0.91,0.91,0.925,1.))
        note('已安装' if installed else '未安装')
        idle = not view['busy'] and not cutout_busy()
        buttons([('已安装' if installed else '安装', None if installed or not idle else ('op','isb.choose_ai_folder')),
                 ('校验文件', ('call',('isb.settings_action',{'action':'settings:check:'+key})) if idle and installed else None),
                 ('手动下载', ('call',('isb_gen250.cutout_downloads',{'feature':key})))])


def cutout_model_parts(feature):
    """Read the same pinned catalog and destinations as the existing installer."""
    from pathlib import Path
    from .. import ai_jobs, settings_page
    from ..runtime import prepare, moge3_prepare
    import json
    root = Path(settings_page.roots(ai_jobs.preferences())[feature])
    if feature == 'pro':
        data = json.loads((Path(moge3_prepare.__file__).parent/'moge3_catalog.json').read_text(encoding='utf8'))
        return [(moge3_prepare._model_path(root,data),data['model'])]
    data = json.loads((Path(prepare.__file__).parent/'catalog.json').read_text(encoding='utf8'))
    parts = [(prepare._model_path(root,data,key),data[key]) for key in ('model','background_model')]
    for key in ('depth_high','upscale'):
        if key in prepare.extras():
            parts.append(prepare._extra_path(root,data,key))
    return parts


class ISB250_OT_cutout_downloads(bpy.types.Operator):
    bl_idname = 'isb_gen250.cutout_downloads'
    bl_label = 'Cutout3D 手动下载'
    feature: bpy.props.EnumProperty(items=[('base','基础',''),('pro','Pro','')])

    def invoke(self, context, event):
        return context.window_manager.invoke_popup(self, width=560)

    def draw(self, context):
        lay = self.layout
        lay.label(text='完整离线包使用“选择资源包自动安装”；已有环境可单独补模型。')
        for path, spec in cutout_model_parts(self.feature):
            box = lay.box()
            box.label(text=spec['id'])
            row = box.row(align=True)
            row.operator('isb_gen250.dl_open',text='下载模型',icon='URL').url=spec['url']
            row.operator('isb_gen250.dl_open',text='打开目录',icon='FILE_FOLDER').folder=str(path.parent)
            box.label(text='文件名：'+path.name)
            box.label(text=str(path.parent))
        lay.operator('isb.settings_action',text='校验文件',icon='CHECKMARK').action='settings:check:'+self.feature

    def execute(self, context):
        return {'FINISHED'}


class ISB250_OT_refresh_devices(bpy.types.Operator):
    bl_idname='isb_gen250.refresh_devices'
    bl_label='刷新设备'
    bl_options={'INTERNAL'}
    def execute(self, context):
        from .. import licensing, license_ui
        return license_ui._request(self, licensing.list_devices)


class ISB250_OT_restore_card(bpy.types.Operator):
    bl_idname='isb_gen250.restore_card'
    bl_label='恢复面板'
    bl_options={'INTERNAL'}
    def execute(self,context):
        from . import card
        card._state['failed']=False
        card.register_draw()
        card._keep_alive()
        if context.area:context.area.tag_redraw()
        return {'FINISHED'}


CLASSES=(ISB250_OT_refresh_devices,ISB250_OT_restore_card,ISB250_OT_cutout_downloads)
