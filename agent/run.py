"""Offline evidence search, replay, and optional online discovery; no remote LLM required."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
if __package__:
    from .search import tokens, search, save
    from .review import render
else:
    from search import tokens, search, save
    from review import render

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SEEDS=['sEMG hand force estimation pressure', 'flow matching generative mean velocity',
       'bad channel EMG fault reconstruction', 'diffusion cache feature reuse']
TOPICS=['force estimation', 'flow generative', 'channel fault', 'cache reuse', 'noise simulation']

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

def explore(rows, seeds=SEEDS, budget=8):
    """Choose a new search branch by evidence yield and topic coverage."""
    index={r[0]:tokens(r[1]+' '+r[3]) for r in rows}
    if len(index)!=len(rows):raise ValueError('duplicate source ID')
    pending=[(q,0,'draft') for q in seeds]
    log=[];seen=set();tried=set()
    while len(log)<budget:
        if pending:
            q,parent,action=pending.pop(0)
        else:
            # Try a short repair after a dead end, otherwise expand the most productive node.
            parents=sorted(log,key=lambda s:(s['score'],s['id']),reverse=True)
            if not log[-1]['new']:parents.insert(0,log[-1])
            proposal=None
            if not log[-1]['new']:
                # A missed topic can be partly covered (e.g. video noise but no simulation).
                covered=set().union(*(index[k] for k in seen))
                for topic in TOPICS:
                    if tokens(topic)-covered and frozenset(tokens(topic)) not in tried:
                        proposal=(topic,log[-1]['id'],'repair')
                        break
            for node in ([] if proposal else parents):
                old=tokens(node['query'])
                for key,_ in node['hits']:
                    add=index[key]-old
                    if not add:continue
                    query=' '.join(sorted(add)[:4]+sorted(old & index[key])[:2])
                    if frozenset(tokens(query)) not in tried:
                        proposal=(query,node['id'],'refine' if node['new'] else 'repair')
                        break
                if proposal:break
            if not proposal:break
            q,parent,action=proposal
        query=tokens(q)
        if not query or frozenset(query) in tried:continue
        tried.add(frozenset(query))
        scores=[(key,round(len(query&t)/(len(query)*max(1,len(t)))**.5,5)) for key,t in index.items()]
        hits=sorted((pair for pair in scores if pair[1]>=.12),key=lambda v:(-v[1],v[0]))[:6]
        fresh=[key for key,_ in hits if key not in seen]
        seen.update(fresh)
        coverage=sum(any(tokens(t)&index[key] for key in fresh) for t in TOPICS)
        score=2*len(fresh)+coverage
        log.append(dict(id=len(log)+1,parent=parent,action=action,query=q,hits=[list(h) for h in hits],
                        new=fresh,coverage=coverage,score=score))
    return dict(seeds=seeds,budget=budget,sources=rows,steps=log)

def main():
    cli=ArgumentParser()
    modes=cli.add_mutually_exclusive_group()
    modes.add_argument('--replay',action='store_true')
    modes.add_argument('--online',action='store_true',help='Search Crossref and Europe PMC')
    modes.add_argument('--synthesize',action='store_true',help='Render checked response JSON')
    cli.add_argument('--query',default='sEMG hand force estimation channel fault')
    cli.add_argument('--budget',type=int,choices=range(1,21),default=8)
    cli.add_argument('--ollama',help='optional local model tag for extra query suggestions')
    cli.add_argument('--out',type=Path,default=ROOT/'results/agent')
    cli.add_argument('--response',type=Path,default=HERE/'response.json')
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.online:
        if not tokens(args.query):cli.error('Empty search terms')
        result=search(args.query,args.budget,['europepmc','crossref'],args.ollama)
        save(result,args.out/'online')
        print('New titles:',len(result['fetched']),'errors:',sum(len(s['errors']) for s in result['steps']))
        print(args.out/'online/results.md')
        return
    rows=read(HERE/'sources.json')+read(HERE/'extra.json')
    if args.replay or args.synthesize:
        trace=read(HERE/'trace.json')
        if explore(rows,trace['seeds'],trace['budget'])!=trace:sys.exit('FAIL: search trace differs')
    else:
        trace=explore(rows,SEEDS if args.query==cli.get_default('query') else [args.query]+SEEDS,args.budget)
        write(args.out/'trace.json',trace)
    for s in trace['steps']:
        print(f"{s['id']} <- {s['parent']} {s['action']:7} score={s['score']:2}  new={','.join(s['new']) or '-'}")
    if not args.replay and not args.synthesize:
        print('Trace:',args.out/'trace.json')
        return
    result=render(read(args.response),trace).encode('utf8')
    dest=args.out/('replay.md' if args.replay else 'review.md')
    dest.write_bytes(result)
    if args.replay:
        if result!=(ROOT/'related_work.md').read_bytes():sys.exit('FAIL: related_work.md differs')
        print('PASS: search tree, source IDs, and exact review bytes')
    print(dest.relative_to(ROOT) if dest.is_relative_to(ROOT) else dest)

if __name__=='__main__':main()
