"""CCE active structural kernel. No seeded knowledge, no fixed answer strings.
Candidate generation and evidence approval are independent operations.
"""
from __future__ import annotations
from collections import defaultdict, deque
import hashlib
from pathlib import Path
import sys
BOARD = Path(__file__).resolve().parent / 'engines' / 'original-semantic-board'
sys.path.insert(0, str(BOARD))
import board  # unmodified original 117-cell board
import semantic_board as r3  # unmodified Git A2.5-R3 board

def board_locate(name):
    return [f"R3:{y}:{x}" for y,x in r3.locate(name)]+board.locate(name)

def occurrences(text, term, cap=64):
    if not term: return []
    out=[]; pos=0
    while len(out)<cap:
        i=text.find(term,pos)
        if i<0: break
        out.append((i,i+len(term)));pos=i+1
    return out

def vertex(kind, value, perspective=None): return (kind,str(value),perspective)
def visible(v): return {'kind':v[0],'id':v[1],'perspective':v[2]}
def key(v): return str(v)

class Crystal:
    def __init__(self,cce,scope_engine,context,perspective,doc_loader=None):
        self.cce=cce;self.scope_engine=scope_engine;self.context=context;self.p=perspective
        self.doc_loader=doc_loader;self.adj=defaultdict(list);self.vertices={};self.edges=[]
        self.patterns=[];self.pattern_issues=[];self.edge_keys=set()
        self.by_name=defaultdict(list)
        for n in cce.nodes.values():
            for p in n['perspectives']:
                if perspective!='*' and p!=perspective: continue
                v=vertex('concept',n['id'],p)
                self.add(v,n['name'],node=n)
                self.by_name[(p,n['name'])].append(v)
        # The board has its own coordinate namespace. Equality of spelling is a
        # candidate alignment, not identity or evidential support.
        for cell,name in board.CELLS.items(): self.add(vertex('board',cell),name)
        # R3 is the actual deployed 9x9 toroidal geometry. The older board
        # prototype stays in its own coordinate namespace; they are not merged.
        for y,row in enumerate(r3.BOARD):
            for x,name in enumerate(row):
                self.add(vertex('board',f'R3:{y}:{x}'),name,board='R3',
                         coordinate=[y,x],row_slot=r3.ROWS[y])
        for y,row in enumerate(r3.BOARD):
            for x,_ in enumerate(row):
                a=vertex('board',f'R3:{y}:{x}')
                for dy,dx in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                    yy,xx=r3.step((y,x),dy,dx)
                    self.link(a,vertex('board',f'R3:{yy}:{xx}'),'board_step','N',
                              origin='r3_board_geometry',delta=[dy,dx],row_slot=r3.ROWS[yy])
        cells=list(board.CELLS)
        for i,a in enumerate(cells):
            for b in cells[i+1:]:
                rel=board.relations(a,b)
                if rel:
                    self.link(vertex('board',a),vertex('board',b),
                              'board_geometry','N',origin='original_board',
                              features=rel, bidirectional=True)
        for v,meta in list(self.vertices.items()):
            if v[0]!='concept':continue
            for c in board_locate(meta['name']):
                self.link(v,vertex('board',c),'surface_alignment','N',origin='exact_label',bidirectional=True)
        for e in cce.edges.values():
            p=e['perspective']; a=vertex('concept',e['source'],p); b=vertex('concept',e['target'],p)
            if a not in self.vertices or b not in self.vertices: continue
            old=scope_engine(p).edge(e['source'],e['relation'],e['target'])
            state=old.state.name if old else 'N'
            self.link(a,b,e['relation'],state,origin='cce_relation',edge_id=e['id'],
                      weight=e['weight'],source_ref=e['source_ref'],
                      evidence=list(old.provenance) if old else [],
                      slots=self.slots(a,b,e),bidirectional=True)
            self.learn_pattern(e,a,b)
        # Boundary pairs become navigable contrast coordinates. They are not
        # silently equated with negation, truth values, or existing node IDs.
        self.boundaries=[]
        for v,meta in list(self.vertices.items()):
            if v[0]!='concept':continue
            for i,pair in enumerate(meta['node'].get('boundaries',[])):
                ends=[]
                for side,term in enumerate(pair):
                    b=vertex('boundary',f'{v[1]}:{i}:{side}',v[2])
                    self.add(b,term,owner=visible(v),pair=i,side=side)
                    self.link(v,b,'boundary_side','N',origin='declared_boundary',
                              pair=i,side=side,bidirectional=True)
                    for x in self.by_name.get((v[2],term),[]):
                        self.link(b,x,'boundary_alignment','N',origin='exact_label',bidirectional=True)
                    for cell in board_locate(term):
                        self.link(b,vertex('board',cell),'boundary_alignment','N',
                                  origin='exact_label',bidirectional=True)
                    ends.append(b)
                self.link(ends[0],ends[1],'boundary_contrast','N',
                          origin='declared_boundary',pair=i,bidirectional=True)
                self.boundaries.append({'owner':visible(v),'sides':[visible(b) for b in ends],'labels':pair})
        if perspective=='*':
            by_id=defaultdict(list)
            for v in self.vertices:
                if v[0]=='concept':by_id[v[1]].append(v)
            for group in by_id.values():
                for i,a in enumerate(group):
                    for b in group[i+1:]:
                        self.link(a,b,'perspective_change','N',origin='shared_concept_id',
                                  bidirectional=True)
    def add(self,v,name,**kw):
        self.vertices.setdefault(v,{'name':name,**kw});return v
    def link(self,a,b,r,state,*,origin,bidirectional=False,**kw):
        if a not in self.vertices or b not in self.vertices: raise ValueError('unknown endpoint')
        e={'from':visible(a),'to':visible(b),'relation':r,'state':state,
           'origin':origin,**kw}
        signature=(a,b,r,state,origin,str(kw))
        if signature in self.edge_keys:return
        self.edge_keys.add(signature)
        i=len(self.edges);self.edges.append(e)
        self.adj[a].append((b,i,'forward'))
        if bidirectional:self.adj[b].append((a,i,'reverse'))
    def slots(self,a,b,e):
        # The original directions are slots, not universal grammatical roles.
        # Actual directed edges bind start/end; a storage slot is kept as a
        # distinct reference and never conflated with either endpoint.
        out={}
        for role,v,original in [('source',a,'始点'),('target',b,'終点')]:
            n=self.vertices[v]['node'];ds=n.get('directions',[])
            ps=n.get('particles',[])
            out[role]={'bound_direction':original if original in ds else None,
                       'direction_choices':ds,'particle_choices':ps,
                       'storage_slot':'保存点' if '保存点' in ds else None}
            binding=e.get('bindings',{}).get(role,{})
            if isinstance(binding,dict):
                for k,allowed in [('direction',ds),('particle',ps)]:
                    if k in binding:
                        if binding[k] not in allowed:raise ValueError(f'invalid {role} {k} binding')
                        out[role]['bound_'+k]=binding[k]
        return out
    def learn_pattern(self,e,a,b):
        # Learn literal context with two variable concept slots from actual
        # saved provenance, not from a list of predefined sentence templates.
        ref=e.get('source_ref','')
        if not self.doc_loader or not ref.startswith('doc:'):return
        parts=ref.split(':')
        if len(parts) not in (2,4):return
        try:
            _,raw,_=self.doc_loader(parts[1]); text=raw.decode('utf8')
            lo,hi=(0,len(text)) if len(parts)==2 else (int(parts[2]),int(parts[3]))
            text=text[lo:hi]
        except (ValueError,KeyError,IndexError,OSError):return
        if not text or len(text)>4096:return
        sa=self.vertices[a]['name'];ta=self.vertices[b]['name']
        ss=occurrences(text,sa,8);ts=occurrences(text,ta,8)
        for s in ss:
            for t in ts:
                if s[1]<=t[0]:first,second,order=s,t,['source','target']
                elif t[1]<=s[0]:first,second,order=t,s,['target','source']
                else:continue
                middle=text[first[1]:second[0]]
                if not middle:continue
                tail={'source':text[s[1]:t[0]] if s[1]<=t[0] else text[s[1]:],
                      'target':text[t[1]:s[0]] if t[1]<=s[0] else text[t[1]:]}
                observed_particles={}
                for role,v in [('source',a),('target',b)]:
                    observed_particles[role]=[p for p in self.vertices[v]['node'].get('particles',[])
                                              if tail[role].startswith(p)]
                self.patterns.append({'prefix':text[:first[0]],'between':middle,
                     'suffix':text[second[1]:],'order':order,'relation':e['relation'],
                     'perspective':e['perspective'],'edge_id':e['id'],'source_ref':ref,
                     'source_span':[lo+s[0],lo+s[1]],'target_span':[lo+t[0],lo+t[1]],
                     'observed_particles':observed_particles})
    def realize(self,edge_id,source=None,target=None):
        # Structured token assembly, with evidence-learned surface realizations
        # for an edge if present. No built-in relation-to-answer dictionary.
        e=next((x for x in self.edges if x.get('edge_id')==edge_id),None)
        if e is None:raise ValueError('unknown CCE edge')
        a=vertex('concept',e['from']['id'],e['from']['perspective'])
        b=vertex('concept',e['to']['id'],e['to']['perspective'])
        vals={'source':self.vertices[a]['name'] if source is None else source,
              'target':self.vertices[b]['name'] if target is None else target}
        generated=[]
        for pat in self.patterns:
            if pat['relation']!=e['relation'] or pat['perspective']!=e['from']['perspective']:continue
            x,y=pat['order']
            literals={x:pat['between'],y:pat['suffix']}
            unresolved=[]
            for role in (x,y):
                wanted=e['slots'][role].get('bound_particle')
                if not wanted:continue
                known=pat['observed_particles'][role]
                if len(known)==1 and literals[role].startswith(known[0]):
                    literals[role]=wanted+literals[role][len(known[0]):]
                else:unresolved.append(role)
            generated.append({'text':pat['prefix']+vals[x]+literals[x]+vals[y]+literals[y],
                              'pattern_source':pat['source_ref'],'pattern_edge':pat['edge_id'],
                              'observed_particles':pat['observed_particles'],
                              'unresolved_bindings':unresolved,'state':'N'})
        # Explicit slots are actually combined as alternatives. Unbound slots
        # remain alternatives; a choice is not a claim about language.
        variants=[]
        def options(role):
            s=e['slots'][role]
            ps=[s['bound_particle']] if s.get('bound_particle') else s['particle_choices'] or [None]
            return ps
        for pa in options('source'):
            for pb in options('target'):
                variants.append({'source':{'surface':vals['source'],'particle':pa,
                                             'direction':e['slots']['source']['bound_direction']},
                    'relation':e['relation'],
                    'target':{'surface':vals['target'],'particle':pb,
                              'direction':e['slots']['target']['bound_direction']},
                    'state':'N'})
                if len(variants)>=128:break
            if len(variants)>=128:break
        return {'edge':e,'structural_propositions':variants,'learned_surface_forms':generated,
                'variants_truncated':len(options('source'))*len(options('target'))>128}
    def add_input(self,text,units):
        # Keep complete utterances, plus all actual surface alignments.
        # No mandatory token split or forced meaning label.
        seeds=[]
        # Raw Intake partitions punctuation into its own units. Preserve that
        # partition but also expose whole-document and delimiter-inclusive
        # windows for learned patterns. No forced single segmentation.
        windows={(u['span']['start'],u['span']['end']) for u in units}
        if len(text)<=4096:windows.add((0,len(text)))
        for i,u in enumerate(units):
            if u.get('kind')!='content':continue
            a,b=u['span']['start'],u['span']['end']
            j=i+1
            while j<len(units) and units[j].get('kind') in ('delimiter','scope_close') and b-a<=4096:
                b=units[j]['span']['end']; windows.add((a,b));j+=1
        for lo,hi in sorted(windows):
            u={'span':{'start':lo,'end':hi}}
            lo,hi=u['span']['start'],u['span']['end'];s=text[lo:hi]
            if not s.strip():continue
            root=vertex('input',f'{lo}:{hi}')
            self.add(root,s,span=[lo,hi]);seeds.append(root)
            labels=defaultdict(list)
            for v,m in self.vertices.items():
                if v[0] in ('concept','board','boundary'):labels[m['name']].append(v)
            links=0;matched=[]
            for term,vs in labels.items():
                for i,j in occurrences(s,term):
                    if links>=256:break
                    x=vertex('span',f'{lo+i}:{lo+j}')
                    self.add(x,term,span=[lo+i,lo+j]);matched.append((i,j))
                    self.link(root,x,'span','N',origin='literal_occurrence',bidirectional=True)
                    for v in vs:
                        self.link(x,v,'surface_alignment','N',origin='exact_label',bidirectional=True)
                    links+=1
                if links>=256:break
            # Remaining spans are preserved as provisional candidates, not
            # imposed as one unique tokenization or dropped.
            covered=[False]*len(s)
            for i,j in matched:
                covered[i:j]=[True]*(j-i)
            i=0
            while i<len(s):
                if covered[i] or s[i].isspace():i+=1;continue
                j=i+1
                while j<len(s) and not covered[j] and not s[j].isspace():j+=1
                x=vertex('span',f'{lo+i}:{lo+j}')
                self.add(x,s[i:j],span=[lo+i,lo+j])
                self.link(root,x,'unresolved_span','N',origin='complement_span',bidirectional=True)
                i=j
            # Transfer learned relationship context to arbitrary new terms.
            # All split candidates are retained, with their source provenance.
            for pat in self.patterns:
                if len(s)>4096 or not s.startswith(pat['prefix']) or not s.endswith(pat['suffix']):continue
                l=len(pat['prefix']);r=len(s)-len(pat['suffix'])
                if r<=l:continue
                for i,j in occurrences(s[l:r],pat['between'],32):
                    x=s[l:l+i];y=s[l+j:r]
                    if not x.strip() or not y.strip():continue
                    spans=[(l,l+i),(l+j,r)]
                    vv=[]
                    for m,n in spans:
                        v=vertex('span',f'{lo+m}:{lo+n}')
                        self.add(v,s[m:n],span=[lo+m,lo+n])
                        self.link(root,v,'pattern_span','N',origin='learned_context',bidirectional=True);vv.append(v)
                    a,b=(vv if pat['order']==['source','target'] else vv[::-1])
                    self.link(a,b,pat['relation'],'N',origin='learned_context',
                              pattern_edge=pat['edge_id'],source_ref=pat['source_ref'],
                              perspective=pat['perspective'],bidirectional=True)
        return seeds
    def explore(self,seeds,hops=3,budget=256):
        if type(hops)!=int or not 1<=hops<=8 or type(budget)!=int or not 1<=budget<=4096:
            raise ValueError('hops 1..8, budget 1..4096')
        queue=deque((s,[s],[]) for s in seeds if s in self.vertices)
        paths=[];examined=0
        # Breadth-first, with explicit types rather than truth-filtering.
        # Prioritize CCE edges over high-degree board geometry at the same node.
        priority={'cce_relation':0,'learned_context':0,'declared_boundary':1,
                  'shared_concept_id':2,'exact_label':3,'literal_occurrence':4,
                  'complement_span':4,'r3_board_geometry':5,'original_board':6}
        while queue and examined<budget:
            v,seen,steps=queue.popleft()
            if len(steps)>=hops:continue
            for nxt,i,travel in sorted(self.adj[v],key=lambda x:(priority.get(self.edges[x[1]]['origin'],4),-self.edges[x[1]].get('weight',0),x[1])):
                examined+=1
                if nxt not in seen:
                    e=self.edges[i]; step={**e,'travel':travel}
                    p=steps+[step]
                    paths.append({'nodes':[{'ref':visible(x),'name':self.vertices[x]['name']} for x in seen+[nxt]],
                                  'steps':p,'state':'N','weights':[x['weight'] for x in p if 'weight' in x]})
                    queue.append((nxt,seen+[nxt],p))
                if examined>=budget:break
        edge_ids=list(dict.fromkeys(s['edge_id'] for p in paths for s in p['steps'] if s.get('edge_id')))
        return {'paths':paths,'examined':examined,'truncated':examined>=budget,
                'patterns':self.patterns,'boundaries':self.boundaries,
                'propositions':[self.realize(i) for i in edge_ids[:32]],
                'propositions_truncated':len(edge_ids)>32}
    def project(self,i,source_p,target_p):
        a=vertex('concept',i,source_p);b=vertex('concept',i,target_p)
        if a not in self.vertices or b not in self.vertices:raise ValueError('concept absent in one perspective')
        def rows(v):
            out=defaultdict(list)
            for e in self.edges:
                if e['origin']=='cce_relation' and e['from']==visible(v):
                    out[(e['relation'],e['to']['id'])].append(e)
            return out
        x,y=rows(a),rows(b)
        return {'concept_id':i,'from':visible(a),'to':visible(b),
                'retained_reference':i,
                'source_storage_slot':'保存点' in self.vertices[a]['node'].get('directions',[]),
                'target_storage_slot':'保存点' in self.vertices[b]['node'].get('directions',[]),
                'common':[{'before':x[k],'after':y[k]} for k in sorted(x.keys()&y.keys())],
                'only_source':[e for k in sorted(x.keys()-y.keys()) for e in x[k]],
                'only_target':[e for k in sorted(y.keys()-x.keys()) for e in y[k]],
                'state':'N'}
    def analogies(self,seeds,budget=256):
        # Discover reusable two-relation shapes even with N premises. These are
        # graph analogies, not automatically adopted rules or truth assertions.
        adj=defaultdict(list);direct=defaultdict(list)
        for e in self.edges:
            if e['origin']!='cce_relation':continue
            a=vertex('concept',e['from']['id'],e['from']['perspective'])
            b=vertex('concept',e['to']['id'],e['to']['perspective'])
            adj[a].append((b,e));direct[(a,b)].append(e)
        shapes=defaultdict(list);examples=0;cap=4096
        for a in adj:
            for b,e in adj[a]:
                for c,f in adj.get(b,[]):
                    if len({a,b,c})<3:continue
                    for g in direct.get((a,c),[]):
                        shapes[(a[2],e['relation'],f['relation'])].append(g)
                    examples+=1
                    if examples>=cap:break
                if examples>=cap:break
            if examples>=cap:break
        out=[]
        for a in seeds:
            for b,e in adj.get(a,[]):
                for c,f in adj.get(b,[]):
                    if len({a,b,c})<3:continue
                    for g in shapes.get((a[2],e['relation'],f['relation']),[]):
                        if any(x['relation']==g['relation'] for x in direct.get((a,c),[])):continue
                        out.append({'source':visible(a),'via':visible(b),'target':visible(c),
                            'relation':g['relation'],'state':'N','premises':[e,f],
                            'analogy_source':g,'candidate_only':True})
                        if len(out)>=budget:return out
        return out
