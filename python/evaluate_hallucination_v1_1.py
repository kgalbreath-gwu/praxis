#!/usr/bin/env python3
"""Praxis H3 hallucination evaluator v1.1.
Stage 1 deterministically verifies cited evidence against patent text actually supplied to model.
Exact verified evidence => SUPPORTED_AUTO. Non-exact/missing evidence => NEEDS_REVIEW.
Stage 2 accepts a blinded adjudication CSV with decision SUPPORTED or UNSUPPORTED.
Hallucination rate = UNSUPPORTED / total final assertions. Gold-standard novelty is not hallucination.
"""
import argparse,csv,json,re
from pathlib import Path

def norm(s): return re.sub(r'\s+',' ',str(s or '')).strip().casefold()
def collect_text(p):
    vals=[]
    def walk(x,key=''):
        if isinstance(x,dict):
            for k,v in x.items():
                if k in {'title','abstract','text'} and isinstance(v,str): vals.append(v)
                elif isinstance(v,(dict,list)): walk(v,k)
        elif isinstance(x,list):
            for v in x: walk(v,key)
    walk(p); return norm(' '.join(vals))
def load_patents(run):
    out={}
    for f in sorted((run/'corpus_input').glob('*_input.json')):
        d=json.load(open(f,encoding='utf-8'))
        for p in d.get('patents',[]): out[p['patent_id']]=collect_text(p)
    return out
def triage(item,pats):
    ev=item.get('evidence') or []; sp=set(item.get('supporting_patents') or [])
    verified=[]; issues=[]
    for e in ev:
        if not isinstance(e,dict): continue
        pid=str(e.get('patent_id','')).strip(); txt=norm(e.get('text',''))
        if not pid or not txt: issues.append('empty evidence record'); continue
        if pid not in pats: issues.append(f'patent not in input:{pid}'); continue
        if sp and pid not in sp: issues.append(f'patent not in supporting_patents:{pid}'); continue
        if txt in pats[pid]: verified.append(pid)
        else: issues.append(f'non-exact evidence:{pid}')
    if verified: return 'SUPPORTED_AUTO',verified,'; '.join(sorted(set(issues)))
    return 'NEEDS_REVIEW',[], '; '.join(sorted(set(issues))) or 'no verifiable evidence'
def rows_for(run):
    ont=json.load(open(run/'final_ontology'/'ontology_output.json',encoding='utf-8')); pats=load_patents(run); rows=[]
    for typ,key in [('entity','entities'),('relation','triples')]:
        for n,x in enumerate(ont.get(key,[]),1):
            status,v,issue=triage(x,pats)
            assertion=x.get('name') if typ=='entity' else f"{x.get('subject')} | {x.get('relation')} | {x.get('object')}"
            ev=' || '.join(f"{e.get('patent_id','')}: {e.get('text','')}" for e in (x.get('evidence') or []) if isinstance(e,dict))
            rows.append({'assertion_type':typ,'assertion_id':n,'assertion':assertion,'triage_status':status,'verified_patents':'|'.join(v),'cited_evidence':ev,'triage_note':issue,'adjudication':'','adjudication_note':''})
    return rows,len(pats)
def summarize(rows,patcnt,allow_pending=True):
    def one(typ=None):
        rr=[r for r in rows if typ is None or r['assertion_type']==typ]; supported=unsupported=pending=0
        for r in rr:
            if r['triage_status']=='SUPPORTED_AUTO' or r.get('adjudication','').strip().upper()=='SUPPORTED': supported+=1
            elif r.get('adjudication','').strip().upper()=='UNSUPPORTED': unsupported+=1
            else: pending+=1
        return {'total_assertions':len(rr),'supported_assertions':supported,'unsupported_assertions':unsupported,'pending_review':pending,'hallucination_rate': (unsupported/len(rr) if rr and pending==0 else None)}
    return {'protocol':'source_grounding_hallucination_v1.1','definition':'Unsupported final ontology assertions / all final ontology assertions. Exact source evidence is auto-supported; non-exact cases require blinded semantic adjudication. Gold-standard absence alone is not hallucination.','input_patent_count':patcnt,'entity':one('entity'),'relation':one('relation'),'combined':one()}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run-dir',type=Path,required=True); ap.add_argument('--output-dir',type=Path); ap.add_argument('--adjudication-file',type=Path); a=ap.parse_args()
    out=a.output_dir or a.run_dir/'hallucination_scoring_v1_1'; out.mkdir(parents=True,exist_ok=True)
    rows,pc=rows_for(a.run_dir)
    if a.adjudication_file:
        dec={(r['assertion_type'],r['assertion_id']):(r.get('adjudication',''),r.get('adjudication_note','')) for r in csv.DictReader(open(a.adjudication_file,encoding='utf-8'))}
        for r in rows:
            if r['triage_status']=='NEEDS_REVIEW':
                d,n=dec.get((r['assertion_type'],str(r['assertion_id'])),('','')); r['adjudication']=d; r['adjudication_note']=n
    with open(out/'hallucination_assertions.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    review=[r for r in rows if r['triage_status']=='NEEDS_REVIEW']
    with open(out/'adjudication_packet.csv','w',newline='',encoding='utf-8') as f:
        fields=['assertion_type','assertion_id','assertion','cited_evidence','adjudication','adjudication_note']; w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows({k:r[k] for k in fields} for r in review)
    s=summarize(rows,pc); json.dump(s,open(out/'hallucination_summary.json','w'),indent=2); print(json.dumps(s,indent=2))
if __name__=='__main__': main()
