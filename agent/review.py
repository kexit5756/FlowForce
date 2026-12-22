"""Render a reviewed outline with citations grounded in the recorded search."""
def render(answer, trace):
    records = {r[0]: r for r in trace['sources']}
    hits = {key for step in trace['steps'] for key, score in step['hits']}
    used = []
    lines = ['# ' + answer['title'], '', answer['intro'], '']
    for i, section in enumerate(answer['sections'], 1):
        lines += [f"## {i}　{section['title']}", '']
        for p in section['paragraphs']:
            if not p['text'].strip() or not p['refs']:
                raise ValueError('Each paragraph requires text and evidence')
            refs=[]
            for key in p['refs']:
                if key not in hits or not records[key][4] or key.startswith('L'):
                    raise ValueError(f'Unreviewed or missing source: {key}')
                if key not in used:
                    used.append(key)
                refs.append(f"[{used.index(key)+1}]({records[key][2]})")
            lines += [p['text']+'〔'+'，'.join(refs)+'〕','']
    lines += ['## 参考文献','']
    for i,key in enumerate(used,1):
        r=records[key]
        lines.append(f'{i}. [{r[1]}]({r[2]})。')
    return '\n'.join(lines)+'\n'
