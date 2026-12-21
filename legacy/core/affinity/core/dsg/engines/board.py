import json
from collections import Counter
from pathlib import Path
SMALL = [s.split() for s in '''未知 概念 意味 本質 真実 現象
感情 激情 不安 混乱 驚愕 恐怖
解析 思索 想像 構築 推理 観測
行動 表現 交流 提示 披露 確認
結果 感動 安心 定義 解決 対処
保存 芸術 文学 論文 記録 法則'''.splitlines()]
LARGE = [s.split() for s in '''混沌 矛盾 崩壊 現象 構造 本質 概念 意味 真実
戦争 捜査 裁判 分野 哲学 数学 芸術 文学 科学
敗北 証拠 判決 記録 命題 公式 作品 論文 法則
破壊 疑惑 恐怖 変化 思索 感情 創造 理解 感動
汚染 欺瞞 拘束 固定 整理 保存 保護 教育 継承
侵害 推理 対処 分析 構築 定義 観測 想像 発見
抵抗 確認 解決 交流 提示 表現 挑戦 証明 協力
略奪 利用 取引 伝達 学習 評価 開発 設計 応用
終焉 克服 安堵 安定 成熟 成果 発展 進歩 完成'''.splitlines()]
BOARDS={'S':SMALL,'L':LARGE}
ROWS={'S':None,'L':'がある として となった した された する しよう つかう できた'.split()}
COLS={'S':None,'L':[(v,p) for v in ['悪','中立','善'] for p in ['現象','解析','結果']]}
CELLS={f'{b}:{y}:{x}':w for b,grid in BOARDS.items() for y,row in enumerate(grid) for x,w in enumerate(row)}
def locate(word): return [k for k,v in CELLS.items() if v==word]
def relations(a,b):
    ba,ya,xa=a.split(':'); bb,yb,xb=b.split(':'); ya,xa,yb,xb=map(int,(ya,xa,yb,xb)); out=[]
    if a==b:return ['same_cell']
    if CELLS[a]==CELLS[b]:out.append('same_word')
    if ba==bb:
        if ya==yb:out.append('row')
        if xa==xb:out.append('column')
        if abs(ya-yb)+abs(xa-xb)==1:out.append('adjacent')
        if ba=='L' and (ya//3,xa//3)==(yb//3,xb//3):out.append('region')
        if ba=='L' and (ya%3,xa%3)==(yb%3,xb%3):out.append('local_position')
    return out
class Engine:
    def __init__(self):self.counts=Counter()
    def learn(self,trace):
        # Only explicitly validated paths enter this store.
        if not trace.get('validated') or not trace.get('source') or not trace.get('original'):raise ValueError('validated, source, original required')
        path=trace['path']
        if len(path)<2 or any(k not in CELLS for k in path):raise ValueError('invalid path')
        self.counts.update(zip(path,path[1:]))
    def candidates(self,cell):
        if cell not in CELLS:raise ValueError('unknown cell')
        return sorted([{'cell':b,'word':CELLS[b],'count':n,'relations':relations(cell,b)} for (a,b),n in self.counts.items() if a==cell],key=lambda v:(-v['count'],v['cell']))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('word');p.add_argument('--traces',type=Path);a=p.parse_args();e=Engine()
    if a.traces:
        for line in a.traces.read_text(encoding='utf8').splitlines():
            if line.strip():e.learn(json.loads(line))
    print(json.dumps([{'cell':k,'word':CELLS[k],'learned':e.candidates(k),'structural':[{ 'cell':b,'word':w,'relations':relations(k,b)} for b,w in CELLS.items() if b!=k and relations(k,b)]} for k in locate(a.word)],ensure_ascii=False,indent=2))
