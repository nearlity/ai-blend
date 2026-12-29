"""Read-only, responsive viewport hints for the active image cutout tool."""
from __future__ import annotations

import math
import json
from pathlib import Path
from functools import lru_cache


_handler = None
_FONT = 0
_DRAWING = {'LASSO': '套索', 'POLYLINE': '折线', 'RECTANGLE': '矩形',
            'CIRCLE': '圆', 'ELLIPSE': '椭圆'}
_SHAPE = {'FLAT': '平面', 'SOLID': '加厚', 'BALLOON': '鼓起',
          'DEPTH_SOLID': '深度加厚', 'DEPTH_SYMMETRIC': '深度对称'}


@lru_cache(maxsize=1)
def interaction_contract():
    """Generated from docs/交互状态表.md; shipped beside this module."""
    return json.loads(Path(__file__).with_name('interaction.json').read_text(encoding='utf-8'))


def _fit_text(text, width, measure):
    if measure(text) <= width:
        return text
    if measure('…') > width:
        return ''
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if measure(text[:middle] + '…') <= width:
            low = middle
        else:
            high = middle - 1
    return text[:low] + '…'


def _unit_width(unit, measure):
    return measure(unit[0]) + measure(unit[1])


def _fit_unit(unit, width, measure):
    label, value, role = unit
    if _unit_width(unit, measure) <= width:
        return unit
    if measure(label) < width:
        return label, _fit_text(value, width - measure(label), measure), role
    return _fit_text(label + value, width, measure), '', role


def _pack_units(units, width, gap, measure):
    lines, line, used = [], [], 0.
    for unit in units:
        unit = _fit_unit(unit, width, measure)
        item_width = _unit_width(unit, measure)
        if line and used + gap + item_width > width:
            lines.append(line)
            line, used = [], 0.
        used += (gap if line else 0.) + item_width
        line.append(unit)
    if line:
        lines.append(line)
    return lines


def _progress_unit(progress):
    if not progress:
        return None
    percent = progress.get('percent')
    if not isinstance(percent, int) or not 0 <= percent <= 100:
        return None
    message = progress.get('message', '')
    label = progress.get('label') or '体块'
    if not progress.get('active') and percent < 100 and message:
        return (f'{label}未完成 · ', str(message), 'help')
    if not progress.get('active') and percent == 100:
        return ('', '已生成', 'status')
    return (f'{label} {percent}% · ', str(progress.get('stage', '')), 'value')


def build_progress_layout(width, height, *, scale=1., left=0., right=0., bottom=0., progress=None, measure=None):
    """Body work remains visible when edited outside the cutout tool."""
    unit = _progress_unit(progress)
    if unit is None:
        return None
    measure = measure or (lambda text: sum(7 if ord(char) < 128 else 13 for char in text) * scale)
    margin = 18 * scale
    available = width - left - right - 2 * margin
    if available < 100 * scale or height - bottom < 55 * scale:
        return None
    unit = _fit_unit(unit, available, measure)
    x = width-right-margin-_unit_width(unit, measure)
    rows = []
    for text, role in ((unit[0], 'status'), (unit[1], unit[2])):
        if text:
            rows.append(dict(text=text, role=role, group='progress', x=x, y=bottom+21*scale))
            x += measure(text)
    return dict(rows=rows, font_size=13*scale)


def build_layout(width, height, *, scale=1., left=0., right=0., bottom=0., expanded=True,
                 status=('绘制 矩形', '形状 鼓起', '下次厚度 0.060'), background_value=None,
                 depth_label=None, body_label=None, draft_phase=None, perspective=False, closure=False, progress=None, result_text=None, selected=False, measure=None):
    """Return separate top/bottom text groups, or None for a tiny viewport.

    Pixel coordinates are relative to the WINDOW region. ``left``/``right``
    describe toolbar/sidebar overlap inside that region, not their whole widths
    when Blender has already excluded them. ``measure`` returns text width in
    the active font size; the fallback exists for deterministic layout tests.
    """
    values = (width, height, scale, left, right, bottom)
    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
        return None
    if width <= 0 or height <= 0 or scale <= 0:
        return None
    scale = min(4., max(.5, scale))
    measure = measure or (lambda text: sum(7 if ord(char) < 128 else 13 for char in text) * scale)
    margin, line_height, gap = 18 * scale, 22 * scale, 24 * scale
    start_x, end_x = max(0., left) + margin, width - max(0., right) - margin
    available = end_x - start_x
    if available < 160 * scale or height - max(0., bottom) < 130 * scale:
        return None
    if len(status) != 3:
        return None
    drawing = status[0].partition(' ')[2]
    thickness_label, _, thickness = status[2].partition(' ')
    top_units = [('[Shift Q] 绘制: ', drawing, 'value'),
                 ('成形: ', '自动', 'value')]
    if perspective:
        top_units[1] = ('[P] 模式: ', '单面透视', 'value')
    if depth_label:
        top_units.append(('[J] ', depth_label, 'value'))
    top_lines = _pack_units(top_units, available, gap, measure)
    font_size = 13 * scale
    # WINDOW includes the overlapping tool-settings header. Leave it and the
    # native view labels above us, even when that header is visible.
    top_y = height - (76 if available >= 480 * scale else 100) * scale - font_size
    bottom_y = max(0., bottom) + margin + 3 * scale
    rows = []

    def add_line(units, x, y, group, label_role='help'):
        for index, (label, value, role) in enumerate(units):
            if index:
                x += gap
            if label:
                rows.append({'text': label, 'role': label_role, 'group': group, 'x': x, 'y': y})
                x += measure(label)
            if value:
                rows.append({'text': value, 'role': role, 'group': group, 'x': x, 'y': y})
                x += measure(value)

    for index, line in enumerate(top_lines):
        length = sum(_unit_width(unit, measure) for unit in line) + gap * (len(line) - 1)
        add_line(line, start_x + (available - length) / 2, top_y - index * line_height, 'top', 'status')

    # Retain the familiar short key legend; omit only verbose phase guidance.
    left_units = []
    if expanded:
        left_units = [(f'[{key}] ', name, 'value' if drawing == name else 'help')
                      for key, name in ((1, '套索'), (2, '矩形'), (3, '折线'), (4, '圆'), (5, '椭圆'))]
        if background_value is not None:
            left_units.append(('[V] 去背景: ', f'{background_value:.3f}', 'value'))
        else:
            left_units.append(('[V] ', '去背景阈值', 'help'))
        left_units.append((f'[F] {thickness_label}: ', thickness, 'value'))
        for index, unit in enumerate(left_units):
            add_line([_fit_unit(unit, min(240 * scale, available), measure)], start_x,
                     bottom_y + (len(left_units) - 1 - index) * line_height, 'left')
    right_units = [('[P] 单面透视: ', '开' if perspective else '关', 'value' if perspective else 'help'),
                   ('[L] 补面: ', '不适用' if closure is None else '开' if closure else '关', 'value' if closure else 'help')]
    if expanded:
        right_units.append(('[K] ', '恢复默认', 'help'))
    right_units.append(('[H] ', '收起提示' if expanded else '展开提示', 'toggle'))
    if expanded:
        right_units.append(('[Esc / Shift E] ', '退出', 'help'))
    # The last line is anchored to the bottom right in every drawing phase.
    # A successful scheduler completion and its result are the same event.
    progress_unit = _progress_unit(progress)
    has_result = bool((progress and progress.get('active') and progress_unit) or result_text or progress_unit)
    if progress and progress.get('active') and progress_unit:
        right_units.append(progress_unit)
    elif result_text:
        right_units.append(('', str(result_text), 'status'))
    elif progress_unit:
        right_units.append(progress_unit)
    right_units = [_fit_unit(unit, min(420 * scale, available), measure) for unit in right_units]
    if expanded:
        middle = ('[W] ', '正对图片', 'help')
        lw = max(_unit_width(unit, measure) for unit in left_units)
        rw = max(_unit_width(unit, measure) for unit in right_units)
        mw = _unit_width(middle, measure)
        if available >= lw + mw + rw + 2 * gap:
            middle_x = max(start_x + lw + gap,
                           min(start_x + (available - mw) / 2, end_x - rw - gap - mw))
            add_line([middle], middle_x, bottom_y, 'middle')
    right_lines = len(right_units) + (0 if has_result else 1)
    for index, unit in enumerate(right_units):
        add_line([unit], end_x - _unit_width(unit, measure),
                 bottom_y + (right_lines - 1 - index) * line_height, 'right')
    bottom_lines = max(right_lines, len(left_units))

    lowest_top = top_y - (len(top_lines) - 1) * line_height
    highest_bottom = bottom_y + (bottom_lines - 1) * line_height + font_size
    if lowest_top - highest_bottom < 48 * scale or (expanded and available < 720 * scale):
        if expanded:
            compact=build_layout(width,height,scale=scale,left=left,right=right,bottom=bottom,
                expanded=False,status=status,background_value=background_value,depth_label=depth_label,
                body_label=body_label,draft_phase=draft_phase,perspective=perspective,closure=closure,progress=progress,result_text=result_text,selected=selected,measure=measure)
            if compact is not None:compact['auto_collapsed']=True
            return compact
        return None
    return {'panel': None, 'rows': rows, 'font_size': font_size, 'scale': scale,
            'expanded': bool(expanded), 'help_rows': bottom_lines if expanded else 0,
            'top_lines': len(top_lines), 'bottom_lines': bottom_lines,
            'visible_bounds': (start_x, end_x), 'top_bottom_gap': lowest_top - highest_bottom,
            'bottom_overlap': max(0.,bottom), 'auto_collapsed': False}


def _overlap(context):
    region = context.region
    left = right = bottom = 0.
    for other in context.area.regions:
        if other.type not in {'TOOLS', 'UI','ASSET_SHELF','ASSET_SHELF_HEADER'} or other.width <= 1 or other.height <= 1:
            continue
        if other.y >= region.y + region.height or other.y + other.height <= region.y:
            continue
        start = max(0., other.x - region.x)
        end = min(float(region.width), other.x + other.width - region.x)
        if end <= start:
            continue
        if other.type in {'ASSET_SHELF','ASSET_SHELF_HEADER'}:
            # Account only for pixels inside WINDOW: some Blender layouts
            # already subtract the entire shelf from the window region.
            bottom=max(bottom,min(float(region.height),other.y+other.height-region.y))
            continue
        if other.type == 'TOOLS' and start <= 1:
            left = max(left, end)
        elif other.type == 'UI' and end >= region.width - 1:
            right = max(right, region.width - start)
    return left, right, bottom


def _state(context):
    from .cutout_controls import settings, thickness_control
    state = settings(context)
    drawing = _DRAWING.get(state.drawing_mode, '矩形')
    shape = _SHAPE.get(state.shape_mode, '鼓起')
    try:
        control = thickness_control(context)
        thickness, source = control['value'], control['label']
    except (AttributeError, ReferenceError, RuntimeError, ValueError):
        thickness, source = state.thickness, '下次厚度'
    return (f'绘制 {drawing}', f'形状 {shape}', f'{source} {thickness:.3f}'), bool(getattr(state, 'show_help', True))


def is_visible(context):
    """Visibility gate shared by the draw callback and GUI acceptance checks."""
    from .cutout_tool import tool_active
    return bool(context.mode == 'OBJECT' and context.area is not None
                and context.area.type == 'VIEW_3D' and context.region is not None
                and context.region.type == 'WINDOW' and tool_active(context))


def draw_hud():
    """POST_PIXEL callback: no operators, scene writes or AI work."""
    import bpy
    import blf
    context = bpy.context
    if (context.mode != 'OBJECT' or context.area is None or context.area.type != 'VIEW_3D'
            or context.region is None or context.region.type != 'WINDOW'):
        return
    try:
        from . import body_progress, closure_ops, feedback
        progress = body_progress.snapshot()
        show_tool = is_visible(context)
        if not show_tool and not progress:
            return
        ui_scale = float(context.preferences.system.ui_scale)
        scale = min(4., max(.5, ui_scale))
        blf.size(_FONT, 13 * scale)
        left, right, bottom = _overlap(context)
        measure = lambda text: blf.dimensions(_FONT, text)[0]
        if show_tool:
            status, expanded = _state(context)
            from .background_threshold import current_threshold
            from .cutout_tool import target, draft_status
            from .cutout_controls import depth_quality_label, body_label, settings
            draft=draft_status(context)
            layout = build_layout(context.region.width, context.region.height, scale=scale,
                              left=left, right=right, bottom=bottom, expanded=expanded, status=status,
                              background_value=current_threshold(target(context)),
                              depth_label=depth_quality_label(),
                              body_label=body_label(context),
                              perspective=settings(context).perspective,
                              closure=settings(context).closure,
                              selected=bool(context.active_object and context.active_object.type == 'MESH'),
                              result_text=(feedback.snapshot() or {}).get('message'),
                              draft_phase=draft[0] if draft else None,
                              progress=progress, measure=measure)
        else:
            layout = build_progress_layout(context.region.width, context.region.height, scale=scale,
                              left=left, right=right, bottom=bottom, progress=progress, measure=measure)
        if layout is None:
            return
        # Text only: a soft shadow without a panel, border or other geometry.
        blf.enable(_FONT, blf.SHADOW)
        blf.shadow(_FONT, 3, 0., 0., 0., .55)
        blf.shadow_offset(_FONT, 1, -1)
        try:
            for row in layout['rows']:
                color = ((.32, .87, .92, 1.) if row['role'] == 'value' else
                         (.87, .89, .92, 1.) if row['role'] == 'status' else (.74, .78, .82, 1.))
                blf.color(_FONT, *color)
                blf.position(_FONT, row['x'], row['y'], 0)
                blf.draw(_FONT, row['text'])
        finally:
            blf.disable(_FONT, blf.SHADOW)
    except (AttributeError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError):
        # Context/RNA may disappear during undo, area changes or add-on teardown.
        # The next redraw re-reads live state; drawing must never interrupt edits.
        return


def register_hud():
    global _handler
    if _handler is None:
        import bpy
        _handler = bpy.types.SpaceView3D.draw_handler_add(draw_hud, (), 'WINDOW', 'POST_PIXEL')


def unregister_hud():
    global _handler
    if _handler is not None:
        import bpy
        handle, _handler = _handler, None
        try:
            bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
        except (ReferenceError, RuntimeError, ValueError):
            pass
