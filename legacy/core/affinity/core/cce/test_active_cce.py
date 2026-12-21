import json,tempfile,unittest
from pathlib import Path
from mate import Mate
from active_cce import r3,board

class Integration(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory()
        self.path=Path(self.t.name)/'state.json'
        self.m=Mate(self.path)
    def tearDown(self):self.t.cleanup()
    def doc(self,s):return self.m.capture(s.encode(),'example')['document']
    def node(self,i,s=None):self.m.node(i,s or i)
    def edge(self,i,a,r,b,ref='synthetic:fixture'):self.m.edge(i,a,r,b,ref)
    def jfile(self,name,v):
        p=Path(self.t.name)/name;p.write_text(json.dumps(v,ensure_ascii=False));return str(p)
    def test_no_knowledge_still_r3(self):
        x=self.m.capture('恐怖！！？'.encode(),'fixture')
        self.assertEqual(x['text'],'恐怖！！？')
        p=x['active_cce']['active']['paths']
        self.assertTrue(any(n['ref']['id']=='R3:3:8' for q in p for n in q['nodes']))
        self.assertEqual(self.m.status()['rules'],[])
    def test_r3_wrap_and_proto_distinct(self):
        x=self.m.active_explore('R3:0:0',1,64)
        self.assertTrue(any(p['nodes'][-1]['ref']['id']=='R3:8:8' for p in x['paths']))
        self.assertEqual(r3.locate('恐怖'),((3,8),))
        self.assertEqual(len(board.CELLS),117)
        self.assertTrue(self.m.active_explore('L:3:2',1,128)['paths'])
    def test_n_edge_and_reverse(self):
        self.node('a');self.node('b');self.edge('x','a','任意演算','b')
        f=self.m.active_explore('a',1,64)['paths']
        r=self.m.active_explore('b',1,64)['paths']
        self.assertTrue(any(p['steps'][0]['relation']=='任意演算' and p['steps'][0]['state']=='N' for p in f))
        back=next(p['steps'][0] for p in r if p['steps'][0]['relation']=='任意演算')
        self.assertEqual(back['travel'],'reverse');self.assertEqual(back['from']['id'],'a')
        self.assertEqual(self.m.status()['rules'],[])
    def test_arbitrary_shape_composition_n(self):
        for k in ('a','b','c','x','y','z'):self.node(k)
        for e in [('e1','a','r','b'),('e2','b','s','c'),('e3','a','q','c'),('e4','x','r','y'),('e5','y','s','z')]:self.edge(*e)
        x=self.m.operation('infer',{'id':'x','hops':3,'budget':128})
        self.assertEqual(x['candidates'],[]) # strict original verifier unchanged
        a=x['active_cce']['analogical_candidates']
        self.assertTrue(any(c['relation']=='q' and c['target']['id']=='z' and c['state']=='N' for c in a))
    def test_pattern_transfer_unseen_words(self):
        h=self.doc('月は海に届く。')
        self.node('moon','月');self.node('sea','海');self.edge('e','moon','到達','sea','doc:'+h)
        x=self.m.capture('星は森に届く。'.encode(),'fixture')['active_cce']
        q=x['input_relation_candidates'];self.assertEqual(len(q),1)
        self.assertEqual(q[0]['relation'],'到達')
        self.assertEqual(q[0]['from']['id'],'0:1');self.assertEqual(q[0]['to']['id'],'2:3')
        self.assertEqual(q[0]['state'],'N')
        self.assertEqual(self.m.crystal().realize('e','星','森')['learned_surface_forms'][0]['text'],'星は森に届く。')
        self.assertNotIn('星',[n['name'] for n in self.m._doc()['nodes']])
    def test_non_japanese_reverse_pattern(self):
        h=self.doc('target <- source!')
        self.node('a','source');self.node('b','target');self.edge('e','a','arbitrary','b','doc:'+h)
        q=self.m.capture('night <- day!'.encode(),'fixture')['active_cce']['input_relation_candidates']
        self.assertTrue(any(x['from']['id']=='9:12' and x['to']['id']=='0:5' for x in q))
    def test_particles_boundary_direction(self):
        self.node('a','林');self.node('b','水')
        self.m.node_slots('a',self.jfile('a.json',{'particles':['は','が'],'directions':['始点','保存点'],'boundaries':[['枯渇','過剰']]}))
        self.m.node_slots('b',self.jfile('b.json',{'particles':['へ','に'],'directions':['終点']}))
        self.edge('e','a','r','b')
        self.m.bind_edge('e',self.jfile('binding.json',{'source':{'particle':'が'},'target':{'particle':'へ'}}))
        x=self.m.crystal().realize('e')
        self.assertEqual(len(x['structural_propositions']),1)
        self.assertEqual(x['structural_propositions'][0]['source']['direction'],'始点')
        self.assertEqual(x['structural_propositions'][0]['target']['particle'],'へ')
        p=self.m.active_explore('a',2,128)
        self.assertTrue(any(s['relation']=='boundary_contrast' for x in p['paths'] for s in x['steps']))
    def test_perspectives(self):
        self.node('a','同じ結晶');self.node('b');self.edge('v1','a','r','b')
        self.m.perspective='second';self.node('a','同じ結晶');self.node('c');self.edge('v2','a','s','c')
        x=self.m.active_explore('a',1,64)
        self.assertFalse(any(s['relation']=='r' for p in x['paths'] for s in p['steps']))
        y=self.m.active_explore('a',2,128,'*')
        self.assertTrue(any(s['relation']=='perspective_change' for p in y['paths'] for s in p['steps']))
        self.assertTrue(any(s['relation']=='r' for p in y['paths'] for s in p['steps']))
    def test_weight_and_f_b_kept(self):
        self.node('a');self.node('b');self.edge('e','a','x','b')
        self.m.review('r1','e','F','fixture','a')
        x=self.m.active_explore('a',1,64)
        self.assertTrue(any(s['relation']=='x' and s['state']=='F' for p in x['paths'] for s in p['steps']))
        self.m.review('r2','e','T','fixture','b')
        m=Mate(self.path)
        x=m.active_explore('a',1,64)
        self.assertTrue(any(s['relation']=='x' and s['state']=='B' for p in x['paths'] for s in p['steps']))
        self.assertTrue(all(p['state']=='N' for p in x['paths']))
    def test_flow_and_no_writes(self):
        self.node('a');self.node('b');self.edge('e','a','x','b')
        before=self.path.read_bytes()
        x=self.m.flow([{'id':'a','op':'explore','args':{'id':'a','hops':1}},
                       {'id':'b','op':'realize','args':{'edge':'e','source':'novel','target':'other'}}])
        self.assertFalse(x['writes']);self.assertEqual(before,self.path.read_bytes())
        self.assertEqual(x['results']['b']['structural_propositions'][0]['source']['surface'],'novel')
    def test_weight_priority(self):
        for k in ('a','b','c'):self.node(k)
        self.m.edge('low','a','r','b','fixture',0.1)
        self.m.edge('high','a','r','c','fixture',0.9)
        x=self.m.active_explore('a',1,2)['paths']
        self.assertEqual([q['steps'][0]['edge_id'] for q in x],['high','low'])
        self.assertEqual([q['steps'][0]['weight'] for q in x],[0.9,0.1])
    def test_particle_changes_generated_text(self):
        h=self.doc('月は海に届く。')
        self.node('a','月');self.node('b','海')
        self.m.node_slots('a',self.jfile('a.json',{'particles':['は','が']}))
        self.m.node_slots('b',self.jfile('b.json',{'particles':['に','へ']}))
        self.edge('e','a','arbitrary','b','doc:'+h)
        self.m.bind_edge('e',self.jfile('bind.json',{'source':{'particle':'が'},'target':{'particle':'へ'}}))
        x=self.m.crystal().realize('e','星','森')['learned_surface_forms'][0]
        self.assertEqual(x['text'],'星が森へ届く。')
        self.assertEqual(x['unresolved_bindings'],[])
    def test_projection(self):
        for k in ('a','b','c'):self.node(k)
        self.edge('r1','a','r','b');self.edge('r2','a','s','c')
        self.m.perspective='other'
        for k in ('a','b','c'):self.node(k)
        self.edge('r3','a','r','b');self.edge('r4','a','t','c')
        before=self.path.read_bytes()
        x=self.m.command('project a observer other')
        self.assertEqual(len(x['common']),1)
        self.assertEqual(x['only_source'][0]['relation'],'s')
        self.assertEqual(x['only_target'][0]['relation'],'t')
        self.assertEqual(before,self.path.read_bytes())
if __name__=='__main__':unittest.main()
