"""Render public result tables as mean +/- sample SD, retaining seed counts."""
import json
from pathlib import Path
from export_results_snapshot import METRICS, ALIASES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results'

def read(name):
    return json.loads((OUT/name).read_text(encoding='utf-8'))

def values(metrics):
    result=[]
    for m in METRICS:
        v=metrics.get(m)
        result.append('—' if not v else f"{v['mean']:.6f} ± "+(f"{v['sd']:.6f}" if v.get('sd') is not None else '—'))
    return result

def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+['| '+' | '.join(map(str,r))+' |' for r in rows])

def main():
    snapshot=read('ALL_COMPLETED_TEST_RESULTS.json')
    groups=snapshot['summary']
    final=[s for s in groups if s['family']=='ebg_cpr_final_runs']
    native=[s for s in groups if s['family']=='native_ebg_cpr_runs']
    from build_research_readme import main as build_readme
    build_readme()
    ab=read('ALL_ABLATIONS_SUMMARY_TEST.json');lines=['# SeqCPR Ablation Study','', '모든 성능: 평균 ± 표본 표준편차. n은 완료 시드 수. full은 최종 실행 결과 재사용.','']
    for ds, data in ab.items():
        rows=[]
        for variant, stats in data['variants'].items():
            policies=stats if ds=='kuairand' else {'catalog':stats}
            for policy, m in policies.items():
                m={ALIASES.get(k,k):v for k,v in m.items()}
                n=m.get('n',next((v.get('n') for v in m.values() if isinstance(v,dict) and 'n' in v),None))
                rows.append([variant,policy,n,*values(m)])
        lines+=['## '+ds,'',table(['변형','평가','n',*METRICS],rows),'']
    (OUT/'PAPER_ABLATION_TABLE.md').write_text('\n'.join(lines),encoding='utf-8')
    kpos=read('KPOS_SENSITIVITY_SUMMARY_TEST.json')
    rows=[[r['k_pos'],r['NDCG@10']['n'],*values(r)] for r in kpos['rows']]
    (OUT/'KPOS_SENSITIVITY_TABLE.md').write_text('# Yelp k_pos 민감도\n\n모든 성능: 평균 ± 표본 표준편차.\n\n'+table(['k_pos','n',*METRICS],rows)+'\n',encoding='utf-8')

if __name__=='__main__':
    main()
