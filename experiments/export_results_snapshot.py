"""Export metric-only research evidence; never starts or modifies training."""
import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from statistics import mean, stdev

FAMILIES = (
    'ebg_cpr_final_runs', 'native_ebg_cpr_runs', 'ebg_cpr_ablation_runs',
    'ebg_cpr_kpos_runs', 'pmixer_runs', 'pmixer_ssl_alpha9_runs',
    'native_category_cpr_runs', 'native_category_extension_runs',
    'native_catalog_item_main_runs', 'native_kuairand_cpr_sweep_runs',
    'native_sh_cpr_v3_runs', 'sh_cpr_runs', 'uc_cpr_v4_runs',
    'uc_cpr_v5_runs', 'dgsr_v6_runs', 'mt_cpr_runs',
)
METRICS = ('AUC', 'MRR', 'NDCG@5', 'NDCG@10', 'Hit@5', 'Hit@10')
ALIASES = dict(zip(('auc', 'mrr', 'ndcg5', 'ndcg10', 'hit5', 'hit10'), METRICS))
ALIASES.update({'hr5': 'Hit@5', 'hr10': 'Hit@10'})

def metric_nodes(obj, route=''):
    if not isinstance(obj, dict):
        return
    metrics = {ALIASES.get(k, k): v for k, v in obj.items()
               if ALIASES.get(k, k) in METRICS and isinstance(v, (int, float))}
    if 'NDCG@10' in metrics:
        assert all(math.isfinite(v) and 0 <= v <= 1 for v in metrics.values()), route
        yield route, metrics
    else:
        for k, v in obj.items():
            if isinstance(v, dict):
                yield from metric_nodes(v, route + '/' + k)

def write_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, required=True, help='.official-baselines directory')
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    out = repo / 'results'
    rows, manifest, skipped = [], [], []
    now = datetime.now(timezone(timedelta(hours=9))).isoformat(timespec='seconds')
    hr_file = args.source/'ebg_cpr_final_runs/kuairand/ordinary_hr/HR_TEST_RESULT.json'
    hr = json.loads(hr_file.read_text(encoding='utf-8')) if hr_file.exists() else None
    for family in FAMILIES:
        for p in sorted((args.source / family).rglob('TEST_RESULT.json')):
            rel = p.relative_to(args.source).as_posix()
            data_bytes = p.read_bytes()
            try:
                data = json.loads(data_bytes)
            except (ValueError, UnicodeError):
                skipped.append(rel)
                continue
            seed = data.get('seed')
            if seed is None:
                m = re.search(r'seed-(\d+)', rel)
                seed = int(m[1]) if m else None
            ds = data.get('dataset', next((x for x in p.parts if x in ('ml1m','sports','beauty','yelp','kuairand')), 'unknown'))
            backbone = data.get('backbone', 'sasrec')
            method = data.get('arm', data.get('variant', p.parent.parent.name))
            found = []
            for section in ('metrics', 'policies'):
                for route, metrics in metric_nodes(data.get(section), '/' + section):
                    policy = next((x for x in ('randomized', 'ordinary') if x in route), 'catalog')
                    if hr and ds == 'kuairand' and policy == 'ordinary' and family in ('ebg_cpr_final_runs','pmixer_runs'):
                        extra = hr.get('per_seed', {}).get(method, {}).get(str(seed))
                        if extra and all(abs(metrics[m]-extra[k]) < 1e-7 for m,k in (('AUC','auc'),('MRR','mrr'),('NDCG@10','ndcg10'))):
                            metrics.update({'Hit@5':extra['hr5'],'Hit@10':extra['hr10']})
                    config = {k: data[k] for k in ('alpha','tau','alpha_uc','beta_intra','k_pos','gauge_mode','pair_mode','agg_mode','beta_temp','learning_rate') if k in data}
                    row = dict(family=family, dataset=ds, backbone=backbone, method=method,
                               policy=policy, seed=seed, best_epoch=data.get('best_epoch'),
                               config=config, source=rel, metric_path=route, **metrics)
                    rows.append(row)
                    found.append(row)
            if not found:
                skipped.append(rel)
            # TEST files contain aggregate metrics/config/hash receipts, not model weights or interaction logs.
            target = out / 'evidence' / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data_bytes)
            manifest.append({'source': rel, 'sha256': hashlib.sha256(data_bytes).hexdigest(), 'bytes': len(data_bytes)})
    groups = defaultdict(list)
    for row in rows:
        # Preserve experiment directory and metric path: never pool alpha/protocol variants.
        key = (re.sub(r'seed-\d+', 'seed-*', row['source']), row['metric_path'])
        groups[key].append(row)
    summaries = []
    for key, group in sorted(groups.items()):
        seeds = [r['seed'] for r in group]
        assert len(seeds) == len(set(seeds)), key
        first = group[0]
        summary = {k: first[k] for k in ('family','dataset','backbone','method','policy','config')}
        summary.update(n=len(group), seeds=seeds, source_pattern=key[0], metric_path=key[1])
        summary['metrics'] = {}
        for m in METRICS:
            vals = [r[m] for r in group if m in r]
            if vals:
                summary['metrics'][m] = dict(mean=mean(vals), sd=stdev(vals) if len(vals)>1 else None, n=len(vals))
        summaries.append(summary)
    write_json(out/'ALL_COMPLETED_TEST_RESULTS.json', {'updated_at_kst':now,'per_seed':rows,'summary':summaries})
    write_json(out/'RESULTS_MANIFEST.json', {'updated_at_kst':now,'source_root':'.official-baselines','files':manifest,'unparsed_or_unavailable_metrics':skipped})
    with (out/'ALL_COMPLETED_TEST_RESULTS.csv').open('w',encoding='utf-8-sig',newline='') as f:
        cols=['family','dataset','backbone','method','policy','seed','best_epoch','config',*METRICS,'source','metric_path']
        writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader()
        for row in rows:
            writer.writerow(dict(row,config=json.dumps(row['config'],ensure_ascii=False,sort_keys=True)))
    intro = [
        '# 전체 완료 TEST 성능 기록', '', f'갱신: {now}', '',
        f'원본 TEST 파일 {len(manifest)}개 / 정책별 시드 결과 {len(rows)}행 / 조건별 집계 {len(summaries)}행.', '',
        '- 수치는 0–1 척도, ±는 시드 간 표본 표준편차입니다. 1시드는 표준편차를 표시하지 않습니다.',
        '- n=1/2는 중간 결과이며 3시드 확정 결과와 구분합니다. 없는 결과는 대시로 남깁니다.',
        '- 같은 데이터셋이라도 후보 목록, 백본, 원래 손실, 설정 탐색 범위가 다르면 직접 비교하지 않습니다.',
        '- pmixer 비교군은 공통 SASRec에 이식한 objective/adapted 실험입니다. 공식 전체 모델 재현으로 표기하지 않습니다.',
        '- α 확장 실험은 기존 결과와 별도 표시합니다. 미완료 실험을 Base 결과로 대체하지 않습니다.',
        '- TEST를 반복 열람하며 방법을 개발했으므로 파일명의 sealed는 미사용 독립 평가를 보증하지 않습니다.',
        '- 원본 값과 해시는 evidence/ 및 RESULTS_MANIFEST.json에서 확인할 수 있습니다.',
        '- 이 문서는 현재 스냅샷입니다. GPU 학습 종료 시 GitHub에 자동 업로드되지는 않습니다.', '',
    ]
    def table(items):
        lines=['| 데이터셋 | 백본 | 방법 | 평가 | n | 설정 | '+' | '.join(METRICS)+' |',
               '|---|---|---|---|---:|---|'+'---:|'*len(METRICS)]
        for s in items:
            vals=[]
            for m in METRICS:
                v=s['metrics'].get(m)
                vals.append('—' if not v else f"{v['mean']:.6f}"+(f" ± {v['sd']:.6f}" if v['sd'] is not None else ' ± —'))
            label='SeqCPR' if s['family'] in ('ebg_cpr_final_runs','native_ebg_cpr_runs') else s['method']
            config=', '.join(f'{k}={v}' for k,v in s['config'].items() if v is not None)
            lines.append('| '+' | '.join([s['dataset'],s['backbone'],label,s['policy'],str(s['n']),config,*vals])+' |')
        return lines
    full=list(intro)
    if hr:
        full += ['## KuaiRand Ordinary: HR 보완 평가','',
                 '기존 일반 노출 후보 목록, 지표 ×100. HR은 상위 K개에 양성이 하나 이상 있는 목록 비율이며 Recall과 다릅니다.','',
                 '| 방법 | AUC | MRR | NDCG@5 | NDCG@10 | HR@5 | HR@10 |',
                 '|---|---:|---:|---:|---:|---:|---:|']
        for arm, vals in hr['summary'].items():
            full.append('| '+arm+' | '+' | '.join(f"{vals[k]['mean']*100:.3f} ± {vals[k].get('sd',vals[k].get('seed_sd',0))*100:.3f}" for k in ('auc','mrr','ndcg5','ndcg10','hr5','hr10'))+' |')
        full.append('')
    for family in FAMILIES:
        items=[s for s in summaries if s['family']==family]
        full += ['## '+family,''] + table(items) + ['']
    (out/'ALL_RESULTS_KO.md').write_text('\n'.join(full),encoding='utf-8')
    native_families={'native_ebg_cpr_runs','native_category_cpr_runs','native_category_extension_runs','native_catalog_item_main_runs','native_kuairand_cpr_sweep_runs'}
    native=list(intro[:2])+['# 공식 손실 백본 및 SeqCPR 전이','',f'갱신: {now}','',
        '각 출처별 집계입니다. 서로 다른 출처의 시드를 합치지 않았습니다. n=1은 표준편차 미정입니다.',
        'Base·Item CPR·EBG의 완료 시드가 다르면 같은 시드끼리 비교해야 합니다.','']
    for family in FAMILIES:
        if family in native_families:
            native += ['## '+family,'']+table([s for s in summaries if s['family']==family])+['']
    (out/'PAPER_BACKBONE_TABLE.md').write_text('\n'.join(native),encoding='utf-8')
    tex=['% Snapshot: '+now, '% See PAPER_BACKBONE_TABLE.md for protocol and seed-count caveats.', '\\begin{tabular}{llllr'+'r'*len(METRICS)+'}',
         'Dataset & Backbone & Method & Policy & n & AUC & MRR & N@5 & N@10 & HR@5 & HR@10 \\\\']
    for s in summaries:
        if s['family'] not in native_families:
            continue
        values=[]
        for m in METRICS:
            v=s['metrics'].get(m)
            values.append('--' if v is None else f"{v['mean']:.6f}"+(f" $\\pm$ {v['sd']:.6f}" if v['sd'] is not None else ' $\\pm$ --'))
        method='SeqCPR' if s['family']=='native_ebg_cpr_runs' else s['method'].replace('_',r'\_')
        tex.append(' & '.join([s['dataset'],s['backbone'],method,s['policy'],str(s['n']),*values])+r' \\')
    tex.append(r'\end{tabular}')
    (out/'PAPER_BACKBONE_TABLE.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
    # Update original result artifacts too, preserving their original schema.
    for family, names in {
        'ebg_cpr_final_runs':['ALL_DATASETS_SUMMARY_TEST.json'],
        'ebg_cpr_ablation_runs':['ALL_ABLATIONS_SUMMARY_TEST.json','PAPER_ABLATION_TABLE.md','PAPER_ABLATION_TABLE.tex'],
        'ebg_cpr_kpos_runs':['KPOS_SENSITIVITY_SUMMARY_TEST.json','KPOS_SENSITIVITY_TABLE.md','KPOS_SENSITIVITY_TABLE.tex'],
        'native_ebg_cpr_runs':['ALL_BACKBONES_SUMMARY_TEST.json'],
    }.items():
        for name in names:
            matches=list((args.source/family).rglob(name))
            if len(matches)==1:
                shutil.copy2(matches[0],out/name)
    extras=[args.source/'ebg_cpr_final_runs/kuairand/ordinary_hr/HR_TEST_RESULT.json',
            args.source/'pmixer_runs/kuairand/EIGHT_METHOD_POLICIES_RESULT.json']
    for p in extras:
        if p.exists():
            shutil.copy2(p,out/p.name)
    print(json.dumps({'files':len(manifest),'rows':len(rows),'groups':len(summaries),'unparsed':skipped,'native_ebg_seeds':sum(s['n'] for s in summaries if s['family']=='native_ebg_cpr_runs' and s['policy']!='ordinary')},ensure_ascii=False))

if __name__=='__main__':
    main()
