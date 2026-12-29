"""Small, event-driven notifications in the current scene's 3D views.

The draw callback only reads RNA and measures short text. Message expiry and
redraw requests are owned by ui_state; this module has no timer or asset I/O.
"""
from functools import lru_cache

_handle = None


def messages(settings):
    if settings is None:
        return ()
    if settings.busy:
        return ((str(settings.status).strip() or '处理中',False),)
    result = []
    status = str(settings.status).strip()
    library = str(settings.library_status).strip()
    if status:
        result.append((status, bool(settings.status_error)))
    if library and library != status:
        result.append((library, False))
    return tuple(result)


def content_rect(area, region, space, scale=1., *, sidebar_full=False):
    """Anchor to the viewport footer, above the shelf and inside sidebar tabs."""
    left, bottom, right, top = 0., 0., float(region.width), float(region.height)
    rx, ry = region.x, region.y
    vertical = {'HEADER', 'TOOL_HEADER', 'ASSET_SHELF', 'ASSET_SHELF_HEADER'}
    for other in area.regions:
        kind = other.type
        if kind not in vertical | {'UI', 'TOOLS'} or other.width <= 1 or other.height <= 1:
            continue
        if kind == 'UI' and not getattr(space, 'show_region_ui', True):
            continue
        if kind == 'TOOLS' and not getattr(space, 'show_region_toolbar', True):
            continue
        if kind.startswith('ASSET_SHELF') and not getattr(space, 'show_region_asset_shelf', True):
            continue
        x0, y0 = other.x - rx, other.y - ry
        x1, y1 = x0 + other.width, y0 + other.height
        if x1 <= left or x0 >= right or y1 <= bottom or y0 >= top:
            continue
        if kind == 'UI' and x1 >= right:
            # The sidebar's transparent footer can show text. Reserve only its
            # edge tabs instead of shifting the notice left by the entire panel.
            right = max(left, x0 if sidebar_full else right - min(24 * scale, other.width))
        elif kind == 'TOOLS' and x0 <= left:
            left = min(right, x1)
        elif kind in vertical:
            if kind.startswith('ASSET_SHELF') or y0 <= bottom:
                bottom = min(top, y1)
            elif y1 >= top:
                top = max(bottom, y0)
    return left, bottom, right, top


def binding_toolbar_rects(area,region,space,scale=1.,*,show_hint=True):
    """Bottom-centred rig controls inside current viewport chrome, wrapping on resize."""
    import math
    left,bottom,right,top=content_rect(area,region,space,scale,sidebar_full=True)
    width=max(0,min(714*scale,right-left-24*scale))
    if width<120*scale or top-bottom<90*scale:return None
    padding=10*scale;gap=5*scale
    columns=max(1,min(7,int((width-2*padding+gap)/(89*scale))))
    rows=math.ceil(7/columns)
    height=((34 if show_hint else 15)+29*rows)*scale
    if height>top-bottom-16*scale:return None
    # Match the 3D WINDOW centre (where the model is framed), not the app or
    # the asymmetric free space left after reserving the sidebar.
    x=max(left+12*scale,min((region.width-width)/2,right-12*scale-width));y=bottom+12*scale
    cell=(width-2*padding-gap*(columns-1))/columns
    slots=list(range(7))
    if columns>1 and 7%columns==1:
        slots[-2:]=[6,7]
    buttons=[(x+padding+(i%columns)*(cell+gap),y+padding+(rows-1-i//columns)*29*scale,cell,24*scale) for i in slots]
    return (x,y,width,height),(x+padding,y+height-27*scale,width-2*padding,20*scale),buttons


def wrap_text(text, width, measure, max_lines=3):
    """Bounded Unicode wrapping; do not truncate the visible line mid-glyph."""
    remaining = ' '.join(text.split())[:1024]
    lines = []
    while remaining and len(lines) < max_lines:
        low, high = 1, len(remaining)
        while low < high:
            mid = (low + high + 1) // 2
            if measure(remaining[:mid]) <= width:
                low = mid
            else:
                high = mid - 1
        count = low
        if count < len(remaining):
            boundary = remaining.rfind(' ', 0, count + 1)
            if boundary > count // 2:
                count = boundary
        line = remaining[:count].rstrip()
        remaining = remaining[count:].lstrip()
        if remaining and len(lines) == max_lines - 1:
            while line and measure(line + '…') > width:
                line = line[:-1]
            line += '…'
        lines.append(line)
    return tuple(lines)


@lru_cache(maxsize=64)
def _text_lines(text, width, font_size):
    import blf
    blf.size(0, font_size)
    measure = lambda line: blf.dimensions(0, line)[0]
    lines = wrap_text(text, width, measure)
    return tuple((line, measure(line)) for line in lines)


def _draw():
    import bpy
    context = bpy.context
    region, area = context.region, context.area
    if area is None or area.type != 'VIEW_3D' or region is None or region.type != 'WINDOW':
        return
    notices = messages(getattr(context.scene, 'octap_motion', None))
    if not notices:
        return
    import blf
    scale = max(.75, float(context.preferences.system.ui_scale))
    window = next((r for r in area.regions if r.type == 'WINDOW'), None)
    if window is None:
        return
    left, bottom, right, top = content_rect(area, window, context.space_data, scale,sidebar_full=True)
    margin, line_height = 18 * scale, 16 * scale
    width = min(360 * scale, right - left - 2 * margin)
    if width < 80 * scale or top - bottom < 40 * scale:
        return
    font_size = max(9, round(11 * scale))
    blocks = [(error, _text_lines(text, int(width), font_size))
              for text, error in notices]
    # Follow the 3D WINDOW centre; clamp actual text inside visible space on resize.
    text_width=max((w for _error,lines in blocks for _line,w in lines),default=0)
    center=max(left+margin+text_width/2,min(window.width/2,right-margin-text_width/2))
    blf.size(0, font_size)
    # A one-pixel glyph shadow stays legible on light geometry without a box.
    blf.enable(0, blf.SHADOW)
    blf.shadow(0, 3, 0., 0., 0., .65)
    blf.shadow_offset(0, 1, -1)
    try:
        y = bottom + 22 * scale
        # Main status stays lowest; a separate library result sits above it.
        for error, lines in blocks:
            height = len(lines) * line_height
            if y + height > top - margin:
                break
            blf.color(0, *((1., .63, .52, 1.) if error else (.9, .9, .9, 1.)))
            for index, (line, text_width) in enumerate(lines):
                blf.position(0, center - text_width/2,
                             y + (len(lines) - index - 1) * line_height, 0)
                blf.draw(0, line)
            y += height + 6 * scale
    finally:
        blf.disable(0, blf.SHADOW)


def _load_pre(_unused=None):
    _text_lines.cache_clear()


def register():
    global _handle
    import bpy
    if bpy.app.background:
        return
    if _handle is None:
        _handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW', 'POST_PIXEL')
    if _load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.persistent(_load_pre)
        bpy.app.handlers.load_pre.append(_load_pre)


def unregister():
    global _handle
    import bpy
    for handle, region_type in ((_handle, 'WINDOW'),):
        if handle is None:
            continue
        try:
            bpy.types.SpaceView3D.draw_handler_remove(handle, region_type)
        except (ReferenceError, RuntimeError, ValueError):
            pass
    _handle = None
    if _load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_load_pre)
    _load_pre()
