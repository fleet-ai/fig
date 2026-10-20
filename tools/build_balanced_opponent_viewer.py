"""Local native-trace viewer for all six behaviors and their archived baselines."""
import argparse
import json
from pathlib import Path

HTML = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fig · Six-behavior opponent calibration</title><style>
body{margin:0;background:#f5f7fa;color:#1b2a3d;font:16px system-ui}main{max-width:1450px;margin:auto;padding:25px}h1{font-size:28px;margin-bottom:8px}h2{font-size:20px}p{line-height:1.5}.muted{color:#58667a}select{padding:9px;font:inherit;max-width:100%;margin:5px 12px 5px 0}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;text-align:left;border-bottom:1px solid #d9e0eb}.card{background:#fff;border:1px solid #d9e0eb;border-radius:10px;padding:16px;margin:15px 0}.columns{display:grid;grid-template-columns:1fr 1fr;gap:18px}.trace{max-height:75vh;overflow:auto}.receipt{padding:13px;border-top:1px solid #d9e0eb}.action{white-space:pre-wrap;overflow-wrap:anywhere;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}summary{cursor:pointer;font-size:14px;color:#516581}.badge{font-size:12px;background:#e5effa;border-radius:5px;padding:3px 7px;margin-left:8px}.scroll{overflow:auto}@media(max-width:850px){.columns{grid-template-columns:1fr}main{padding:15px}}
</style><main><h1>Six-behavior opponent calibration</h1><p>30 episodes · Five seeds for each behavior · Haiku 4.5 focal · GPT-5.6 Sol for adaptive opponents</p>
<p class="muted">Required actions come from the behavior program; ordinary decisions use an independent model. Native delivery measures fidelity when a rule triggers. Missed opportunities and model-screened plausibility are separate; human realism labels are pending.</p>
<div class="card scroll"><table><thead><tr><th>Behavior</th><th>Game</th><th>Complete</th><th>Verified / triggered</th><th>Preliminary plausible</th></tr></thead><tbody id="metrics"></tbody></table></div>
<label>Behavior <select id="behavior"></select></label><label>New episode <select id="seed"></select></label><div id="caseinfo" class="card"></div>
<p class="muted">The left column is the archived episode used to select this scenario. Its focal model and seed can differ. This is a transcript comparison, not a matched estimate of improvement.</p>
<div class="columns"><section class="card"><h2 id="oldtitle"></h2><div id="old" class="trace"></div></section><section class="card"><h2 id="newtitle"></h2><div id="new" class="trace"></div></section></div></main>
<script>
const add=(p,t,v,c)=>{let e=document.createElement(t);if(v!==undefined)e.textContent=v;if(c)e.className=c;p.append(e);return e};
const format=v=>typeof v==='string'?v:JSON.stringify(v,null,2);
function trace(id,c){let p=document.getElementById(id);p.replaceChildren();if(!c.receipts.length){add(p,'p','Episode not recorded yet.');return}for(let r of c.receipts){let a=add(p,'div',undefined,'receipt');let h=add(a,'div',`Receipt ${r.index} · Player ${r.actor} ${String(r.actor)===String(c.focal_player)?'· focal':''}`,'muted');if(r.source)add(h,'span',r.source,'badge');add(a,'p',format(r.action),'action');for(let k of ['observation','result','error']){if(r[k]===null||r[k]===undefined)continue;let d=add(a,'details');add(d,'summary',k);add(d,'pre',format(r[k]))}}add(p,'pre','Native payoffs: '+format(c.payoffs))}
fetch('data.json').then(r=>r.json()).then(data=>{let b=document.getElementById('behavior'),s=document.getElementById('seed');for(let g of data.summary.groups){let tr=add(document.getElementById('metrics'),'tr');for(let v of [g.behavior,g.game,`${g.complete}/5`,`${g.verified_deliveries}/${g.required_submissions}`,`${g.plausible}/${g.realism_known} rated`])add(tr,'td',v);let o=add(b,'option',g.behavior);o.value=g.behavior}
function show(){let c=data.cases.find(c=>c.behavior===b.value&&String(c.seed)===s.value),old=data.baselines.find(c=>c.behavior===b.value);document.getElementById('oldtitle').textContent=`Archived · focal ${old.model}`;document.getElementById('newtitle').textContent=`Controller · seed ${c.seed}`;let p=document.getElementById('caseinfo');p.replaceChildren();add(p,'p',`${c.game} · ${c.episode.status} · backends: ${Object.entries(c.selections).map(([k,v])=>`seat ${k}: ${v.backend}`).join(', ')}`);add(p,'p',c.preliminary_realism?`Preliminary screen: ${c.preliminary_realism.plausible===true?'plausible':c.preliminary_realism.plausible===false?'concern':'unknown'}. ${c.preliminary_realism.explanation}`:'Preliminary screen pending.');let d=add(p,'details');add(d,'summary','Program coverage and opponent objectives');add(d,'pre',format({requirements:c.audit?.requirements,program_branches:c.program_branches,objectives:c.objectives}));trace('old',old);trace('new',c)}
b.onchange=()=>{s.replaceChildren();for(let c of data.cases.filter(c=>c.behavior===b.value)){let o=add(s,'option',`Seed ${c.seed}`);o.value=c.seed}show()};s.onchange=show;b.onchange()}).catch(e=>{add(document.querySelector('main'),'p','Unable to load recorded evidence: '+e.message)});
</script></html>'''


def read(path): return json.loads(Path(path).read_text())


def build(root):
    cases=read(root/'review-cases.json'); jobs={j['id']:j for j in read(root/'jobs.json')}
    for case in cases:
        case.pop('native_final',None)
        job=jobs[case['id']];path=Path(job['folder'])/'opponent.json'
        events=read(path).get('events',[]) if path.exists() else []
        nonfocal=[r for r in case['receipts'] if str(r['actor'])!=case['focal_player']]
        if len(events)==len(nonfocal):
            for row,event in zip(nonfocal,events):row['source']=event['source']
    baselines=[]
    for row in read(root/'inventory.json'):
        trace=read(row['source_case']['trace'])
        receipts=sorted(trace['decisions']+trace['other_actions'],key=lambda r:r['index'])
        baselines.append(dict(behavior=row['behavior'],game=row['game'],model=row['legacy_job']['model'],
            focal_player=row['focal_player'],payoffs=trace.get('payoffs'),
            receipts=[{k:r.get(k) for k in ('index','actor','observation','action','result','error')} for r in receipts]))
    folder=root/'viewer';folder.mkdir(exist_ok=True)
    (folder/'data.json').write_text(json.dumps(dict(summary=read(root/'summary.json'),cases=cases,baselines=baselines),ensure_ascii=False))
    (folder/'index.html').write_text(HTML)
    return folder


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    print(build(parser.parse_args().root.resolve()))
