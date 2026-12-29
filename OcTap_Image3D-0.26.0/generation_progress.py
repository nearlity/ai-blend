"""Monotone workflow progress from observed stages, never elapsed-time guesses."""
import math


def counted(metadata):
    done,total=metadata.get('completed'),metadata.get('total')
    if type(done) in (int,float) and type(total) in (int,float) and math.isfinite(done) and math.isfinite(total) and total>0:
        return max(0.,min(1.,done/total))
    return 0.


def part(job):
    status=job.get('status');progress=job.get('progress',{});meta=progress.get('metadata',{})
    if status=='SUCCEEDED':return 1.
    if status=='READY_TO_IMPORT':return .98
    stage=progress.get('stage','');detail=meta.get('detail','')
    fraction=counted(meta)
    if job.get('operation')=='generate':
        steps={'verify_runtime':0,'load_model':1,'infer_generate':2,'extract_mesh':3,'mesh_uv':4,'appearance':5,'validate':6}
        index=steps.get(stage,0)
        if meta.get('state')=='SUCCEEDED':fraction=1.
        return min(.98,(index+fraction)/7)
    if job.get('operation')=='asset_appearance':
        if job.get('params',{}).get('method')=='FLUX':
            phase=meta.get('flux_phase','').split()
            name=phase[0] if phase else ''
            value=0.
            if len(phase)>1 and '/' in phase[1]:
                done,total=phase[1].split('/')
                if done.isdigit() and total.isdigit() and int(total):value=int(done)/int(total)
            return min(.98,{'render':.05,'load':.1,'edit':.2+.5*value,'delight':.7+.2*value,'bake':.95}.get(name,.1))

        if job.get('params',{}).get('method')=='PAINT':
            index={'verify':0,'delight':1,'load':2,'infer':3,'bake':4}.get(meta.get('paint_phase'),0)
        else:
            index=next((i for text,i in [('对齐',0),('展开',1),('投射',2),('接缝',3),('法线',4),('保存',5)] if text in detail),0)
        return min(.98,(index+fraction)/6)
    if job.get('operation')=='asset_refine':
        if stage=='refine':
            index={'verify':0,'load':1,'infer':2,'align':3}.get(meta.get('refine_phase'),2)
        else:
            index={'mesh_uv':4,'appearance':5}.get(stage,2)
        return min(.98,(index+fraction)/5)
    return min(.98,{'verify_runtime':0,'load_model':.2,'infer_background':.5,'write_asset':.9}.get(stage,0)+fraction*.1)


def fraction(state,job):
    current=part(job)
    chained=bool(state.get('request',{}).get('enhance'))
    if state.get('chained_refine'):
        # Generate 40%, then real geometry, source projection and optional Paint.
        texture=state['request']['enhance']['texture']
        paint=bool(state['request'].get('paint_settings'))
        if job.get('operation')=='asset_refine':current=.4+(.35 if texture else .6)*current
        elif state.get('pending_paint') is not None:current=.75+.10*current
        else:current=(.85+.15*current) if paint else (.75+.25*current)
    elif state.get('refine_chain'):
        # Geometry 60%, explicit texture preparation 20%, repaint 20%.
        if job.get('operation')=='asset_refine':current*=.6
        elif state.get('pending_paint') is not None:current=.6+current*.2
        else:current=.8+current*.2
    elif state.get('task_kind')=='refine':
        pass
    elif state.get('task_kind')=='texture':
        if state.get('texture_base'):
            current=(int(state.get('pending_paint') is None)+current)/2
    else:
        background=state.get('background_total',0)
        paint=6 if state.get('request',{}).get('paint_settings') else 0
        total=background+7+paint
        if state.get('phase')=='paint':current=(background+7+current*6)/total
        elif job.get('operation')=='background':current=(background-len(state.get('pending',[]))-1+current)/total
        else:current=(background+current*7)/total
        if chained:current*=.4
    current=max(state.get('_display_fraction',0.),min(.99,max(0.,current)))
    state['_display_fraction']=current
    return current
