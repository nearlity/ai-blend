"""Inline text editing shared by the themed sidebar; no Blender dependencies."""


def lines(text, width, measure):
    result=[];start=0;cursor=0
    while cursor<len(text):
        if text[cursor]=='\n':
            result.append((start,cursor,text[start:cursor]));cursor+=1;start=cursor;continue
        if cursor>start and measure(text[start:cursor+1])>width:
            space=text.rfind(' ',start,cursor)
            if space>start:
                end=space+1;result.append((start,end,text[start:end]));start=end;cursor=end;continue
            result.append((start,cursor,text[start:cursor]));start=cursor
        cursor+=1
    result.append((start,len(text),text[start:]))
    return result


class Editor:
    def __init__(self,text,multiline=False):
        self.original=text;self.text=text;self.cursor=len(text);self.anchor=self.cursor
        self.multiline=multiline;self.undo=[];self.redo=[];self.scroll=0;self.offset=0
        self.ensure_visible=True

    def remember(self):
        self.undo.append((self.text,self.cursor,self.anchor));self.undo=self.undo[-100:];self.redo=[]

    @property
    def selection(self):return min(self.cursor,self.anchor),max(self.cursor,self.anchor)

    def insert(self,text):
        self.ensure_visible=True
        text=text.replace('\r\n','\n').replace('\r','\n')
        if not self.multiline:text=text.replace('\n',' ')
        self.remember();a,b=self.selection
        self.text=self.text[:a]+text+self.text[b:];self.cursor=a+len(text);self.anchor=self.cursor

    def move(self,position,select=False):
        self.ensure_visible=True
        self.cursor=max(0,min(len(self.text),position))
        if not select:self.anchor=self.cursor

    def delete(self,backward=True):
        self.ensure_visible=True
        a,b=self.selection
        if a==b:
            if backward:a=max(0,a-1)
            else:b=min(len(self.text),b+1)
        if a==b:return
        self.remember();self.text=self.text[:a]+self.text[b:];self.cursor=a;self.anchor=a

    def history(self,redo=False):
        self.ensure_visible=True
        source,dest=(self.redo,self.undo) if redo else (self.undo,self.redo)
        if source:
            dest.append((self.text,self.cursor,self.anchor));self.text,self.cursor,self.anchor=source.pop()

    def word(self,direction):
        position=self.cursor
        if direction<0:
            while position and self.text[position-1].isspace():position-=1
            while position and not self.text[position-1].isspace():position-=1
        else:
            while position<len(self.text) and not self.text[position].isspace():position+=1
            while position<len(self.text) and self.text[position].isspace():position+=1
        return position
