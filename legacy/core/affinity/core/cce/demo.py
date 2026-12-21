"""Isolated live example; production state is not touched."""
import tempfile,json
from pathlib import Path
from mate import Mate

with tempfile.TemporaryDirectory() as d:
    p=Path(d)
    m=Mate(p/'state.json')
    h=m.capture('月は海に届く。'.encode(),'demo')['document']
    m.node('a','月');m.node('b','海')
    for i,v in [('a',{'particles':['は','が'],'directions':['始点','保存点']}),
                ('b',{'particles':['に','へ'],'directions':['終点']})]:
        f=p/(i+'.json');f.write_text(json.dumps(v,ensure_ascii=False));m.node_slots(i,str(f))
    m.edge('e','a','到達','b','doc:'+h,0.7)
    c=m.capture('星は森に届く。'.encode(),'demo')['active_cce']['input_relation_candidates']
    print('原文からの新規関係候補:',json.dumps(c[0],ensure_ascii=False))
    f=p/'bind.json';f.write_text(json.dumps({'source':{'particle':'が'},'target':{'particle':'へ'}},ensure_ascii=False))
    m.bind_edge('e',str(f))
    print('助詞と未知語を変更:',m.crystal().realize('e','星','森')['learned_surface_forms'][0]['text'])
    x=m.active_explore('R3:0:0',1,64)
    print('R3循環移動:',[(q['nodes'][-1]['ref']['id'],q['nodes'][-1]['name']) for q in x['paths']])
    print('確認済み規則:',m.status()['rules'])
