"""Experimental typed operation dispatcher, not a complete cognitive ISA."""
GROUPS=("FRAME","OBSERVE","TRANSFORM","RELATE","GENERATE","VERIFY","EXPLORE","META")

class VM:
    def __init__(self):
        self.ops={}
    def register(self,name,group,input_type,output_type,fn):
        if not isinstance(name,str) or not name or name in self.ops:
            raise ValueError("invalid or duplicate operation")
        if group not in GROUPS or not isinstance(input_type,type) or not isinstance(output_type,type) or not callable(fn):
            raise ValueError("invalid operation signature")
        self.ops[name]=(group,input_type,output_type,fn)
    def execute(self,value,program,budget=64):
        if type(budget) is not int or budget<0:
            raise ValueError("invalid budget")
        if not isinstance(program,(list,tuple)) or len(program)>budget:
            raise ValueError("program exceeds budget")
        plan=[]
        current=type(value)
        for name in program:
            group,src,dst,fn=self.ops[name]
            if current is not src:
                raise TypeError("incompatible operation: "+name)
            plan.append((name,dst,fn))
            current=dst
        trace=[]
        for name,dst,fn in plan:
            value=fn(value)
            if type(value) is not dst:
                raise TypeError("invalid output: "+name)
            trace.append(name)
        return value,tuple(trace)

class Frame:
    __slots__=("position","frame","layer","role","speaker","subject","target","authority")
    def __init__(self,position,frame,layer,role,speaker,subject,target,authority):
        for k,v in zip(self.__slots__,(position,frame,layer,role,speaker,subject,target,authority)):
            if not isinstance(v,str):
                raise TypeError("frame fields must be strings")
            object.__setattr__(self,k,v)
    def __setattr__(self,k,v):
        raise AttributeError("immutable frame")
    def __delattr__(self,k):
        raise AttributeError("immutable frame")
    def move(self,*,position=None,frame=None,layer=None,role=None):
        changes=dict(position=position,frame=frame,layer=layer,role=role)
        return Frame(*(changes[k] if k in changes and changes[k] is not None else getattr(self,k) for k in self.__slots__))

if __name__=="__main__":
    vm=VM()
    vm.register("count","OBSERVE",tuple,int,len)
    vm.register("double","TRANSFORM",int,int,lambda n:n*2)
    assert vm.execute((1,2,3),["count","double"])==(6,("count","double"))
    for program in (["double","count"],["count","count"]):
        try:
            vm.execute((1,),program)
        except TypeError:
            pass
        else:
            raise AssertionError("type mismatch accepted")
    f=Frame("A","world","0","observer","B","C","D","none")
    g=f.move(position="D",role="reviewer")
    assert (g.speaker,g.subject,g.target,g.authority)==("B","C","D","none")
    print("cognitive VM self-test PASS")

