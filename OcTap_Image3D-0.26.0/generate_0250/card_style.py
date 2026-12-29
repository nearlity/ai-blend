"""Shared appearance and in-card menus for the OcTap rounded panel."""
IMAGE_HEIGHT = 150.0
PRIMARY_ACTION_HEIGHT = 44.0

PALETTE = {
    'GOLD': ('金橙', (239/255, 180/255, 62/255)),
    'BLUE': ('浅蓝', (128/255, 189/255, 230/255)),
    'GREEN': ('青绿', (131/255, 198/255, 176/255)),
    'PURPLE': ('淡紫', (183/255, 160/255, 231/255)),
}


def appearance(prefs, ui):
    put, field, choices, note, begin, end, buttons, dropdown = ui
    opened, panel = begin('ui', '界面外观', 'tune')
    if opened:
        field('字号', prefs, 'ui_font', 12, 17, suffix=' px', save=True, tip='ui_font')
        note('间距')
        choices(prefs, 'ui_density', [('标准', 'STANDARD'), ('紧凑', 'COMPACT')], h=32.)
        note('强调色')
        row = put('palette', 36.)
        row.update(owner=prefs, prop='ui_accent', options=PALETTE)
        field('圆角', prefs, 'corner', 0., 16., 1, save=True, tip='corner')
        put('btn', 32., text='恢复默认', act=('appearance_reset', None), tip='ui_reset')
    end(panel)


def usage_color(fraction):
    """Continuous gold-to-red load scale, independent of decorative themes."""
    stops = [(0., (239, 180, 62)), (.5, (239, 180, 62)),
             (.75, (240, 135, 55)), (1., (232, 77, 73))]
    fraction = max(0., min(1., float(fraction)))
    for (lo, a), (hi, b) in zip(stops, stops[1:]):
        if fraction <= hi:
            t = (fraction-lo)/(hi-lo)
            return tuple((x+(y-x)*t)/255 for x,y in zip(a,b))+(1.,)
    return tuple(v/255 for v in stops[-1][1])+(1.,)


def layout_palettes(widgets):
    for row in list(widgets):
        if row['kind'] != 'palette':
            continue
        x,y,width,height = row['rect']
        options=list(row['options'].items())
        size=min(44.,(width-24.)/len(options))
        gap=(width-size*len(options))/max(1,len(options)-1)
        controls=[dict(kind='swatch',rect=(x+i*(size+gap),y,size,height),color=rgb,
                       on=getattr(row['owner'],row['prop'])==key,
                       tip='ui_color_'+key,act=('enum',(row['owner'],row['prop'],key)))
                  for i,(key,(name,rgb)) in enumerate(options)]
        index=widgets.index(row)
        widgets[index:index+1]=controls


def menu_widgets(widgets, state, card):
    key = state.get('menu')
    trigger = next((w for w in widgets if w.get('menu_key') == key), None) if key else None
    if trigger is None:
        state['menu'] = None
        return
    x, y, width, height = trigger['rect']
    cx, cy, cw, ch = card
    if y + height < cy or y > cy + ch:
        state['menu'] = None
        return
    options = trigger['options']
    row = 32.
    menu_height = len(options) * row + 8.
    top = y - 4.
    if top - menu_height < cy + 4.:
        top = min(cy + ch - 4., y + height + 4. + menu_height)
    top = max(cy + menu_height + 4., top)
    widgets.append(dict(kind='menu_bg', rect=(x, top-menu_height, width, menu_height)))
    selected = state.get('menu_index', next((i for i, op in enumerate(options) if op[2]), 0))
    for index, (text, action, on, tip) in enumerate(options):
        widgets.append(dict(kind='menu_option', rect=(x+4., top-4.-(index+1)*row, width-8., row),
            text=text, on=on, focus=index == selected, tip=tip,
            act=('menu_choose', action)))


def draw_menu(card, shader, widgets, hover, scale):
    for i, item in enumerate(widgets):
        if item['kind'] not in {'menu_bg', 'menu_option'}:
            continue
        x, y, w, h = item['rect']
        if item['kind'] == 'menu_bg':
            card._fill(shader, x*scale, y*scale, w*scale, h*scale, card.R_CTL*scale, card.PANEL_EDGE)
            card._fill(shader, (x+1)*scale, (y+1)*scale, (w-2)*scale, (h-2)*scale, max(0,card.R_CTL-1)*scale, card.PANEL_TOP)
        else:
            if item['on'] or item.get('focus') or i == hover:
                color = card.PICKED_TOP if item['on'] else card.CTRL_TOP_HOVER
                card._fill(shader, x*scale, y*scale, w*scale, h*scale, card.R_BOX*scale, color)
            size = card._fit(item['text'], w-36, 12, scale)
            card._text(item['text'], (x+10)*scale, (y+10)*scale, size, card.TEXT, scale)
            if item['on']:
                card._text('✓', 0, (y+10)*scale, 12, card.ACCENT, scale, right=(x+w-10)*scale)


def menu_event(card, context, event, widgets, over):
    """Handle a menu before underlying controls; outside clicks only dismiss it."""
    if not card._state.get('menu'):
        return False
    options = [w for w in widgets if w['kind'] == 'menu_option']
    if event.value == 'PRESS' and event.type in {'ESC', 'RIGHTMOUSE'}:
        card._state['menu'] = None
    elif event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'TRACKPADPAN', 'MIDDLEMOUSE'}:
        card._state['menu'] = None
        return False
    elif event.value == 'PRESS' and event.type in {'UP_ARROW', 'DOWN_ARROW', 'HOME', 'END'} and options:
        index = card._state.get('menu_index', next((i for i,w in enumerate(options) if w['on']), 0))
        card._state['menu_index'] = (0 if event.type == 'HOME' else len(options)-1 if event.type == 'END'
            else (index + (1 if event.type == 'DOWN_ARROW' else -1)) % len(options))
    elif event.value == 'PRESS' and event.type in {'RET', 'NUMPAD_ENTER'} and options:
        index = card._state.get('menu_index', next((i for i,w in enumerate(options) if w['on']), 0))
        card._fire(context, options[index % len(options)], 0)
    elif event.type == 'LEFTMOUSE' and event.value == 'PRESS':
        item = widgets[over] if over is not None else None
        if item and item['kind'] == 'menu_option':
            card._fire(context, item, 0)
        else:
            card._state['menu'] = None
    else:
        return False
    card._redraw(context, context.area)
    return True
