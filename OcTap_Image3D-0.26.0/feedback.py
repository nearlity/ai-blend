"""Short viewport results and per-object diagnostics; no retained RNA handles."""
import json
import time

_last = None


def clear():
    global _last
    _last = None


def snapshot(now=None):
    if _last is None or (time.monotonic() if now is None else now) >= _last['expires']:
        return None
    return dict(_last)


def publish(message, obj=None, *, outcome='ok', details=None):
    global _last
    message = ' '.join(str(message).split())[:240]
    record = {'message': message, 'outcome': outcome, 'details': details or {}}
    _last = dict(record, expires=time.monotonic() + 4.)
    if obj is not None and not getattr(obj, 'library', None):
        obj['isb_result'] = json.dumps(record, ensure_ascii=False, default=str)
    try:
        import bpy
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()
        if not bpy.app.timers.is_registered(_expire):
            bpy.app.timers.register(_expire, first_interval=.2)
    except (ImportError, AttributeError, ReferenceError, RuntimeError):
        pass
    return record


def _expire():
    import bpy
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()
    return .2 if snapshot() else None


def generated(obj, *, kind=None, seconds=None):
    labels = {'PROFILE': '轮廓体块', 'SURFACE': '起伏表面', 'ORGANIC': '局部鼓起', 'COMPONENTS': '罐体与附件'}
    strategy = obj.get('isb_auto_strategy', '')
    label = labels.get(strategy, kind or getattr(obj, 'name', '模型').removeprefix('ISB '))
    if strategy == 'PARTS':
        names = {'SPHERE': '球体', 'CYLINDER': '柱体', 'ROUND': '罐体'}
        label = names.get(obj.get('isb_body_resolved_kind'), '体块')
        try:
            items = json.loads(obj.get('isb_body_parts', '{}')).get('items', [])
            if any(item.get('status') == 'preserved' for item in items):
                label += ' · 保留附件'
        except (TypeError, ValueError):
            pass
    reason = obj.get('isb_auto_reason', '')
    score = obj.get('isb_auto_confidence', obj.get('isb_perspective_confidence'))
    try:
        plan = json.loads(obj.get('isb_perspective_plan', '{}'))
        manual = isinstance(plan, dict) and plan.get('source') == 'corners'
    except (TypeError, ValueError):
        manual = False
    if manual:
        score = None

    requested = obj.get('isb_body_requested_kind')
    fallback = obj.get('isb_body_fallback')
    if fallback and requested not in {None, 'AUTO', 'FREE'}:
        names = {'CYLINDER': '柱体', 'CONE': '锥体', 'ROUND': '罐体', 'SPHERE': '球',
                 'SQUARE': '方柱', 'PRISM': '多棱柱', 'HOUSE': '房屋'}
        return publish(names.get(requested, '体块') + '未成立 · 已保留轮廓', obj,
                       outcome='fallback', details={'requested_kind': requested,
                           'reason': fallback, 'seconds': seconds})
    message = '已生成：' + str(label)
    if manual:
        message += ' · 四角指定'
    if isinstance(score, (int, float)):
        message += f' · 把握 {score:.2f}'
    return publish(message, obj, details={'strategy': strategy, 'reason': reason,
                   'confidence': score, 'seconds': seconds})


def unregister():
    clear()
    try:
        import bpy
        if bpy.app.timers.is_registered(_expire):
            bpy.app.timers.unregister(_expire)
    except (ImportError, AttributeError, RuntimeError):
        pass
