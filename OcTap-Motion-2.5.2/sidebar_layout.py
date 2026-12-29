"""Layout adapter: existing Motion UI logic, uniformly drawn sidebar controls."""
from types import SimpleNamespace
import bpy


class Layout:
    def __init__(self,kind='column',parent=None,context=None,**kw):
        self.kind=kind;self.parent=parent;self.context=context or (parent.context if parent else bpy.context)
        self.children=[];self.enabled=True;self.active=True;self.alert=False
        self.scale_y=1.;self.scale_x=1.;self.operator_context=None;self.factor=kw.get('factor',.5)

    def child(self,kind,**kw):
        node=Layout(kind,self,**kw);self.children.append(node);return node
    def row(self,**kw):return self.child('row',**kw)
    def column(self,**kw):return self.child('column',**kw)
    def box(self):return self.child('box')
    def split(self,**kw):return self.child('split',**kw)
    def column_flow(self,**kw):return self.child('column')

    def leaf(self,kind,**kw):
        node=dict(kind=kind,parent=self,**kw);self.children.append(node);return node
    def label(self,**kw):self.leaf('label',**kw)
    def separator(self,**kw):self.leaf('separator',**kw)
    def progress(self,**kw):self.leaf('progress',**kw)
    def template_icon(self,**kw):self.leaf('image',**kw)
    def slider_track(self,data,prop):
        low,high,_=numeric_range(data,prop)
        self.leaf('slider',data=data,prop=prop,text='',low=low,high=high)
    def operator(self,identifier,**kw):
        if kw.get('text')=='' and 'swatch' not in kw:kw['fixed_width']=26
        elif str(kw.get('text','')).isdigit():kw['fixed_width']=30
        props=SimpleNamespace();self.leaf('operator',operator=identifier,props=props,**kw);return props
    def menu(self,identifier,**kw):
        if kw.get('text')=='':kw['fixed_width']=26
        self.leaf('menu',menu=identifier,**kw)
    def prop_search(self,data,prop,search_data,search_prop,**kw):
        self.leaf('property',data=data,prop=prop,search_data=search_data,search_prop=search_prop,**kw)
    def prop(self,data,prop,**kw):
        meta=data.bl_rna.properties[prop]
        if meta.type in {'FLOAT','INT'} and not meta.is_array and kw.get('text',meta.name):
            column=self.column();row=column.row()
            row.leaf('label',text=kw.pop('text',meta.name),numeric_label=True)
            _,_,suffix=numeric_range(data,prop)
            row.leaf('property',data=data,prop=prop,text='',fixed_width=76,suffix=suffix,compact=True,**kw)
            column.slider_track(data,prop)
            return
        if kw.pop('expand',False) and meta.type=='ENUM':
            row=self.row()
            for item in meta.enum_items:
                if item.identifier:row.leaf('choice',data=data,prop=prop,value=item.identifier,text=item.name)
            return
        kind='text' if meta.type=='STRING' and meta.subtype not in {'FILE_PATH','DIR_PATH'} else 'property'
        self.leaf(kind,data=data,prop=prop,**kw)

    def __getattr__(self,name):
        if name=='textbox':
            return lambda data,prop,**kw:self.leaf('text',data=data,prop=prop,multiline=True,text='',**kw)
        raise AttributeError(name)

    def template_list(self,listtype,list_id,data,prop,active_data,active_prop,*,rows=5,maxrows=None,**kw):
        collection=getattr(data,prop);selected=getattr(active_data,active_prop)
        count=max(1,int(rows));start=max(0,min(max(0,len(collection)-count),selected-count//2))
        box=self.box()
        cls=getattr(bpy.types,listtype,None)
        for index in range(start,min(len(collection),start+count)):
            item=collection[index];row=box.row()
            row.leaf('choice',data=active_data,prop=active_prop,value=index,text=str(index+1),fixed_width=30,plain_number=listtype=='OM_UL_TextSegments')
            cell=row.column()
            if cls:cls.draw_item(None,self.context,cell,data,item,0,active_data,active_prop,index)
            else:cell.label(text=getattr(item,'name',str(index+1)))
        if not collection:box.label(text='暂无内容')
        if len(collection)>count:
            row=box.row()
            row.leaf('choice',data=active_data,prop=active_prop,value=max(0,selected-count),text='上一页')
            row.leaf('choice',data=active_data,prop=active_prop,value=min(len(collection)-1,selected+count),text='下一页')


def ancestors(node):
    parent=node['parent'] if isinstance(node,dict) else node
    while parent:
        yield parent;parent=parent.parent


def numeric_range(data,prop):
    """Comfortable slider limits; direct entry retains the RNA hard limits."""
    import math
    meta=data.bl_rna.properties[prop];value=float(getattr(data,prop))
    low,high=float(meta.soft_min),float(meta.soft_max);suffix=''
    if prop in {'start_seconds','end_seconds'}:
        low,high=0,max(1,float(data.video_duration) or 30);suffix='s'
    elif prop in {'frame_start','frame_end'}:
        low,high=0,max(250,int(data.frame_end));suffix='帧'
    elif meta.subtype=='ANGLE':
        if high-low>100:low,high=-math.pi,math.pi
        suffix='°'
    else:
        if low < -1e10:low=-10
        if high > 1e10:high=10000 if meta.type=='INT' else 10
        if prop in {'duration','time','transition'}:suffix='s'
        elif prop in {'trim_start','trim_end'}:suffix='%'
    return min(low,value),max(high,value,low+.001),suffix


def enabled(node):return all(p.enabled and p.active for p in ancestors(node))


def label(node):
    if 'text' in node and node['text']!='':return str(node['text'])
    kind=node['kind']
    if kind in {'property','text'}:
        return '' if 'text' in node else node['data'].bl_rna.properties[node['prop']].name
    if kind=='operator' and 'text' not in node:
        module,op=node['operator'].split('.');return getattr(getattr(bpy.ops,module),op).get_rna_type().name
    return ''


def mask_text(node, value):
    meta=node['data'].bl_rna.properties[node['prop']]
    return '•'*len(value) if meta.type=='STRING' and meta.subtype=='PASSWORD' else value


def edit_value(node):
    # Display masks are presentation only, never the editable RNA value.
    meta=node['data'].bl_rna.properties[node['prop']]
    if meta.type=='STRING':return str(getattr(node['data'],node['prop']))
    return display(node)


def display(node):
    data,prop=node['data'],node['prop'];value=getattr(data,prop);meta=data.bl_rna.properties[prop]
    if meta.type=='BOOLEAN':return '✓' if value else ''
    if meta.type=='ENUM':
        item=meta.enum_items.get(str(value))
        if item:return item.name
        if prop=='video_gpu':
            from .compute_devices import items
            return next((name for key,name,_ in items() if key==value),str(value))
    if meta.type=='POINTER':return getattr(value,'name','选择…') if value else '选择…'
    if meta.type=='FLOAT':
        if meta.subtype=='ANGLE' and not meta.is_array:
            import math
            return f'{math.degrees(value):.2f}'.rstrip('0').rstrip('.')
        if meta.is_array:return ', '.join(f'{v:g}' for v in value)
        return f'{value:.3f}'.rstrip('0').rstrip('.')
    return mask_text(node,str(value))


def height(node):
    if isinstance(node,dict):
        kind=node['kind']
        base=max(96, 16*node.get('initial_visible_lines',6)+16) if node.get('multiline') else 26
        if kind in {'text','property'} and label(node) and not node.get('multiline') and (kind=='text' or node['data'].bl_rna.properties[node['prop']].type in {'FLOAT','INT'}):base=44
        if kind=='label':base=26 if node.get('numeric_label') else 19
        elif kind=='separator':base=7*node.get('factor',1)
        elif kind=='progress':base=19
        elif kind=='image':base=20*node.get('scale',4)
        elif kind=='slider':base=16
        elif kind=='media':base=156
        scale=1.
        for parent in ancestors(node):scale*=parent.scale_y
        return base*scale
    if not node.children:return 0
    values=[height(c) for c in node.children]
    if node.kind in {'row','split'}:return max(values)
    return sum(values)+5*max(0,len(values)-1)+(12 if node.kind=='box' else 0)


def arrange(node,x,y,width,rows):
    if isinstance(node,dict):
        node['rect']=(x,y,width,height(node));rows.append(node)
        if node['kind']=='media' and getattr(node['data'],node['prop']):
            rows.append(dict(kind='operator',operator='octap_motion.media_input',props=SimpleNamespace(action='CLEAR'),
                             text='',icon='X',emboss=False,parent=node['parent'],media_remove=node,
                             rect=(x+width-30,y+6,24,24)))
        return
    if not node.children:return
    if node.kind=='box':
        rows.append(dict(kind='section',rect=(x,y,width,height(node)),parent=node))
        x+=6;y+=6;width-=12
    if node.kind in {'row','split'}:
        count=len(node.children);gap=5;available=width-gap*(count-1)
        if node.kind=='split' and count==2:weights=[node.factor,1-node.factor]
        else:
            weights=[child.get('weight',1.) if isinstance(child,dict) else 1. for child in node.children]
            weights=[v/sum(weights) for v in weights]
        fixed=[child.get('fixed_width',0) if isinstance(child,dict) else getattr(child,'ui_units_x',0)*20 for child in node.children]
        free=max(0,available-sum(fixed));flex_weight=sum(w for f,w in zip(fixed,weights) if not f)
        for child,weight,size in zip(node.children,weights,fixed):
            cell=size if size else free*weight/max(flex_weight,.0001)
            arrange(child,x,y,cell,rows);x+=cell+gap
    else:
        for child in node.children:
            arrange(child,x,y,width,rows);y+=height(child)+5
