"""Build the submission README from the archived result snapshot."""
import json
from statistics import mean, stdev
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('AUC','MRR','NDCG@5','NDCG@10','Hit@5','Hit@10')
DATASETS = [('sports','Sports'),('beauty','Beauty'),('yelp','Yelp'),('ml1m','ML-1M')]

def load(name):
    return json.loads((ROOT/'results'/name).read_text(encoding='utf-8'))

def fmt(v):
    if not v:
        return '—'
    sd=v.get('sd',v.get('seed_sd'))
    return f"{v['mean']:.5f} ± {sd:.5f}" if sd is not None else f"{v['mean']:.5f} ± —"

def table(headers, rows, best_columns=(), group_by=()):
    rows=[list(r) for r in rows]
    maxima={}
    counts={}
    for row in rows:
        group=tuple(row[i] for i in group_by)
        for col in best_columns:
            cell=str(row[col])
            if ' ± ' in cell:
                value=float(cell.split(' ± ')[0])
                key=(group,col)
                maxima[key]=max(value,maxima.get(key,float('-inf')))
                counts[key]=counts.get(key,0)+1
    for row in rows:
        group=tuple(row[i] for i in group_by)
        for col in best_columns:
            cell=str(row[col])
            if ' ± ' in cell and counts[(group,col)]>1 and float(cell.split(' ± ')[0])==maxima[(group,col)]:
                row[col]='**'+cell+'**'
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+['| '+' | '.join(map(str,r))+' |' for r in rows])

def transfer_table(snapshot):
    summaries=snapshot['summary']
    def seeds_for(s):
        return {r['seed']:r for r in snapshot['per_seed']
                if r['source'] in [s['source_pattern'].replace('seed-*','seed-'+str(seed)) for seed in s['seeds']]
                and r['metric_path']==s['metric_path']}
    def metric_cells(records):
        cells=[]
        for m in METRICS[:4]:
            vals=[r[m] for r in records]
            cells.append(fmt({'mean':mean(vals),'sd':stdev(vals) if len(vals)>1 else None}))
        return cells
    rows=[]; audit=[]
    for ebg in [s for s in summaries if s['family']=='native_ebg_cpr_runs']:
        ds,b,policy=ebg['dataset'],ebg['backbone'],ebg['policy']
        base_family='native_kuairand_cpr_sweep_runs' if ds=='kuairand' else ('native_category_extension_runs' if ds in ('sports','yelp') else 'native_category_cpr_runs')
        main_family='native_kuairand_cpr_sweep_runs' if ds=='kuairand' else ('native_category_extension_runs' if ds in ('sports','yelp') else 'native_catalog_item_main_runs')
        def find(family,method):
            matches=[s for s in summaries if s['family']==family and s['dataset']==ds and s['backbone']==b and s['policy']==policy and s['method']==method]
            assert len(matches)<=1,(family,ds,b,method)
            return matches[0] if matches else None
        entries=[('Base',find(base_family,'base')),('Item CPR Main',find(main_family,'item_cpr')),('+ SeqCPR',ebg)]
        available=[(label,seeds_for(s)) for label,s in entries if s]
        common=sorted(set.intersection(*(set(rs) for _,rs in available)))
        if not common:
            continue
        for label,rs in available:
            records=[rs[seed] for seed in common]
            rows.append([ds,b,policy,label,f'{len(common)}/3',*metric_cells(records)])
            audit.append({'dataset':ds,'backbone':b,'policy':policy,'method':label,'paired_seeds':common,'sources':[r['source'] for r in records]})
        rows.append([ds,b,policy,'Item CPR Aux（원래 손실）','0/3',*['—']*4])
    text='동일 데이터셋·백본·평가 조건에서 Base, Item CPR Main, Item CPR Aux, SeqCPR을 비교한다. 완료된 방법은 **공통 완료 시드**를 사용했다. Item CPR Main은 주 추천 손실을 교체하고, SeqCPR은 백본의 원래 추천 손실에 보조 손실을 추가한다. 본문은 Train 카탈로그 평가를 보고하며, 노출 목록 기반 전이는 별도 부록에 보존했다. 표준편차는 시드 간 표본 표준편차이며, 1시드는 대시로 표시했다.\n\n'
    dataset_names={'ml1m':'MovieLens-1M','sports':'Amazon Sports & Outdoors','beauty':'Amazon Beauty','yelp':'Yelp','kuairand':'KuaiRand-Pure'}
    policy_names={'catalog':'Train 카탈로그 전체 순위 평가','randomized':'무작위 노출','ordinary':'일반 노출'}
    groups=sorted({(r[0],r[2]) for r in rows},key=lambda k: (list(dataset_names).index(k[0]), {'catalog':0,'randomized':1,'ordinary':2}.get(k[1],3)))
    sections=[]
    exposure='# 노출 목록 기반 백본 전이 부록\n\n동일 백본·평가 조건의 공통 완료 시드 기준이다. 1~2시드 결과는 중간 결과다.\n\n'
    for ds,policy in groups:
        title=dataset_names[ds]+' — '+policy_names.get(policy,policy)
        data=[[r[1],*r[3:]] for r in rows if (r[0],r[2])==(ds,policy)]
        data.sort(key=lambda r: (r[0], 0 if r[1]=='Base' else 1 if r[1]=='Item CPR Main' else 2 if r[1].startswith('Item CPR Aux') else 3))
        if policy!='catalog':
            exposure+='## '+title+'\n\n'+table(['백본','방법','공통 시드','AUC','MRR','NDCG@5','NDCG@10'],data,best_columns=range(3,7),group_by=(0,))+'\n\n'
            continue
        text+='#### '+title+'\n\n'
        text+=table(['백본','방법','공통 시드','AUC','MRR','NDCG@5','NDCG@10'],data,best_columns=range(3,7),group_by=(0,))+'\n\n'
        sections.append((title,data))
    (ROOT/'results/EXPOSURE_BACKBONE_APPENDIX.md').write_text(exposure,encoding='utf-8')
    (ROOT/'results/PAIRED_BACKBONE_TABLE.md').write_text('# 동일 백본 비교\n\n'+text+'\n',encoding='utf-8')
    (ROOT/'results/PAPER_BACKBONE_TABLE.md').write_text('# 동일 백본 비교\n\n'+text+'\n',encoding='utf-8')
    tex=['% Paired completed seeds; native-loss catalog evaluation.']
    for title,data in sections:
        tex.append('% '+title)
        header=['Backbone','Method','n','AUC','MRR','N@5','N@10']
        tex.append(r'\begin{tabular}{'+'l'*len(header)+'}')
        tex.append(' & '.join(header)+r' \\')
        for row in data:
            cells=[str(c).replace('_',r'\_').replace(' ± ',r' $\pm$ ').replace('—','--') for c in row]
            tex.append(' & '.join(cells)+r' \\')
        tex.append(r'\end{tabular}')
    (ROOT/'results/PAPER_BACKBONE_TABLE.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
    (ROOT/'results/PAIRED_BACKBONE_SOURCES.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return text

def main():
    summary=load('ALL_DATASETS_SUMMARY_TEST.json')
    aux=load('ITEM_CPR_AUX_SUMMARY.json')
    for ds, completed in aux.items():
        if ds != 'kuairand':
            summary[ds]['leaderboard']['item_aux'] = completed['policies']['catalog']
    ab=load('ALL_ABLATIONS_SUMMARY_TEST.json')
    snapshot=load('ALL_COMPLETED_TEST_RESULTS.json')
    kpos=load('KPOS_SENSITIVITY_SUMMARY_TEST.json')
    text=r'''# SeqCPR: Multi-Step Cross-Pairwise Ranking for Sequential Recommendation

**SeqCPR: 순차 추천을 위한 다중 시점 교차 쌍 순위 학습**

## 연구 개요

SeqCPR은 기존 Cross Pairwise Ranking(CPR)을 순차 추천(Sequential Recommendation) 환경으로 확장한 보조 손실함수이다. 사용자 행동 이력의 여러 시점에서 다음 아이템을 예측하고, 서로 다른 사용자의 실제 선택 아이템과 교환된 아이템 간의 순위 관계를 학습한다.

다중 시점 학습, 범주 조건부 LogSumExp 집계, 아이템 빈도 적응 정규화를 결합한다. 기존 추천 모델의 학습 목적함수를 유지하며 추가 학습 파라미터 없이 적용한다. 보조 손실은 학습에만 사용하므로 추론 경로와 계산량을 유지한다.

## 주요 연구 기여점

1. **Multi-step Sequential Supervision — 다중 시점 순차 학습:** 현재 표적과 과거 전이를 함께 학습한다. 단일 시점 대조보다 네 데이터셋에서 NDCG@10 평균이 높았다.
2. **Joint LogSumExp Exchange Aggregation — 교환 쌍 공동 집계:** 여러 교환 마진을 함께 최적화한다. 쌍별 Softplus 대조보다 네 데이터셋에서 NDCG@10 평균이 높았다.
3. **Category-conditioned Exchange — 범주 조건부 교환 학습:** 동일 범주와 타 범주 쌍을 함께 구성하고 동일 범주 쌍의 비중을 조절한다. 효과는 데이터셋에 따라 달랐다.
4. **Frequency-adaptive Normalization — 빈도 적응 정규화:** 학습 빈도에 따라 임베딩 노름의 보존 정도를 조절한다. 경험적 베이즈 수축에서 착안한 정규화 설계(Empirical Bayes-inspired shrinkage)다.

## 기존 방법: Cross Pairwise Ranking

CPR은 관측된 상호작용에 포함된 사용자·아이템 노출 성향의 영향을 줄이기 위해 제안된 순위 학습 방법이다. 두 관측 쌍 $(u_1,x_1)$, $(u_2,x_2)$를 선택하고, 교환한 $(u_1,x_2)$, $(u_2,x_1)$가 미관측 쌍인 표본을 구성한다. 실제 조합의 점수 합이 교환 조합보다 커지도록 학습한다. [Wan et al., WWW 2022](https://doi.org/10.1145/3485447.3512010)

$$
\Delta=s(u_1,x_1)+s(u_2,x_2)-s(u_1,x_2)-s(u_2,x_1),
\qquad
\mathcal L_{\mathrm{CPR}}=-\log\sigma\left(\frac{\Delta}{2}\right).
$$

원 논문은 노출 확률의 분해 가정 아래 사용자·아이템 성향이 교차 비교에서 상쇄됨을 보였다. 두 쌍을 넘어서는 순환 교환과 어려운 표본을 우선 선택하는 동적 샘플링도 제안했다. [CPR, §3](https://arxiv.org/html/2204.12176#S3)

### Item CPR Main과 보조 손실 확장

**Item CPR Main**은 저자 공식 저장소 [Qcactus/CPR](https://github.com/Qcactus/CPR)의 `cpr_loss` 구현을 공통 추천 백본에 이식한 비교군이다. 공식 손실 연산을 사용하며, 데이터 입력·표본 구성·백본·학습 루프는 공통 실험 어댑터로 연결했다.

**Item CPR Aux**는 이 아이템 수준 CPR을 보조 손실로 확장한 조건이다. 백본의 원래 추천 손실을 유지하면서 CPR 손실을 가중합한다.

$$
\mathcal L_{\mathrm{Main}}=\mathcal L_{\mathrm{Item\ CPR}},\qquad
\mathcal L_{\mathrm{Aux}}=\mathcal L_{\mathrm{backbone}}+\alpha\mathcal L_{\mathrm{Item\ CPR}}.
$$

SeqCPR은 이 보조 학습 구성을 바탕으로 빈도 적응 정규화, 범주 조건부 교환 집계, 다중 시점 학습을 결합한 방법이다.

### 연구의 출발점

**합산 마진과 개별 추천 신호.** CPR은 두 사용자의 마진 합을 높인다. 한 사용자의 마진이 $+4$, 다른 사용자의 마진이 $-3$이면 합은 양수지만 두 번째 사용자의 순위는 여전히 반대다. 원 논문도 이를 완화된 최적화 목표로 설명한다. SeqCPR은 백본의 원래 추천 손실을 유지하면서 교환 손실을 보조 항으로 결합해, 개별 추천 학습과 교차 사용자 학습을 함께 수행한다. [CPR, §4.1](https://arxiv.org/html/2204.12176#S4.SS1)

**순차 추천에서 관찰한 성능 차이.** 공통 SASRec 실험에서 Item CPR Main의 ML-1M NDCG@10은 $0.04735\pm0.00815$로 Base의 $0.07878\pm0.00278$보다 낮았다. 반면 Item CPR Aux는 $0.09052\pm0.00028$이었다. SeqCPR은 주 손실을 유지하면서 교환 학습의 표적과 집계 방식을 확장한다.

### 관찰한 문제와 개선 설계

| 연구 질문 | 실험에서 관찰한 결과 | SeqCPR 설계 |
|---|---|---|
| 어떤 시점의 선호를 학습할 것인가? | 단일 시점 변형은 다중 시점보다 네 데이터셋에서 NDCG@10 평균이 낮았다. | 현재 표적과 과거 전이를 함께 사용하고 각 시점 이전 이력으로 사용자 상태를 구성한다. |
| 범주가 같은 후보도 충분히 구별하는가? | 동일 범주 교환 쌍을 제거하면 Sports·Beauty·Yelp·ML-1M의 성능이 낮아졌다. | 동일 범주와 다른 범주 쌍을 함께 구성하고 동일 범주 쌍에 가중치를 부여한다. |
| 여러 교환 쌍을 어떻게 집계할 것인가? | 쌍별 Softplus 평균보다 LogSumExp 집계의 NDCG@10 평균이 네 데이터셋에서 높았다. | 한 사용자 상태에 대한 여러 교환 마진을 단일 LogSumExp로 집계한다. |
| 모든 아이템에 같은 정규화를 적용할 것인가? | 고정 구면·비정규화의 우위가 데이터셋마다 달랐고, ML-1M은 VALID에서 비정규화를 선택했다. | Train 빈도와 VALID에서 선택한 수축 강도로 아이템별 정규화 지수를 계산한다. |

### CPR에서 SeqCPR로의 확장

| 구성 | CPR 원 논문 | SeqCPR |
|---|---|---|
| 학습 단위 | 사용자–아이템 상호작용 | 접두 이력의 사용자 상태–다음 아이템 전이 |
| 교환 표본 | 관측 쌍에서 구성한 미관측 교환 조합 | 서로 다른 사용자·표적의 배치 내 전이 쌍 |
| 손실 구성 | 교차 순위 손실로 추천 학습 | 백본 추천 손실 + 교환 보조 손실 |
| 후보 강조 | 어려운 표본의 동적 선택 | 범주 가중치와 LogSumExp 내부 마진 가중 |
| 표현 변환 | 백본의 추천 점수 사용 | 아이템 빈도에 따른 노름 변환 후 보조 점수 계산 |
| 순차 학습 신호 | 상호작용 표본의 교환 | 한 이력의 여러 시점에서 전이 추출 |

SeqCPR은 CPR의 교차 마진을 계승하고, 이를 순차 사용자 표현의 보조 학습으로 확장했다. 실험에서는 다중 시점과 공동 집계의 기여가 일관됐으며, 범주 가중치와 빈도 적응의 효과는 데이터셋에 따라 달랐다.

## 방법

### 빈도 적응 정규화

경험적 베이즈 수축(Empirical Bayes-inspired shrinkage)에서 착안하여 아이템의 학습 빈도에 따라 임베딩 정규화 강도를 조절한다. 학습 데이터에서 아이템 빈도를 계산하고, 수축 강도 $\tau$는 검증 데이터에서 선택한다.

Train 학습 표적에서 측정한 아이템 빈도를 $n_x$라 할 때 정규화 지수는 다음과 같다.

$$
\gamma_x=\frac{\tau}{\tau+n_x},\qquad
\bar\gamma_h=\frac{\sum_{x\ge1}n_x\gamma_x}{\sum_{x\ge1}n_x}.
$$

사용자 상태 $h_i$와 표적 아이템 임베딩 $e_x$를 변환한다.

$$
\tilde h_i=s^{\bar\gamma_h/2}\frac{h_i}{\max(\lVert h_i\rVert_2,\epsilon)^{\bar\gamma_h}},\qquad
\tilde e_x=s^{\gamma_x/2}\frac{e_x}{\max(\lVert e_x\rVert_2,\epsilon)^{\gamma_x}}.
$$

$\tau=0$이면 원래 내적 공간을 유지한다. $\tau$가 커질수록 노름을 정규화하며, 같은 $\tau$에서는 빈도가 낮은 아이템에 더 큰 정규화 지수를 적용한다. 사용자 상태에는 학습 빈도로 가중 평균한 공통 지수를 사용한다.

### 범주 조건부 교환 손실

$S_{ij}=\tilde h_i^\top\tilde e_{x_j}$에 대해 교환 조합과 관측 조합의 차이를 정의한다.

$$
m_{ij}=S_{ij}+S_{ji}-S_{ii}-S_{jj}.
$$

서로 다른 사용자와 서로 다른 표적 아이템을 가진 쌍만 사용한다. 동일 범주 쌍의 집합을 $\mathcal I(i)$, 다른 범주 쌍을 $\mathcal C(i)$라 하면 보조 손실은 다음과 같다.

$$
\mathcal L_{\mathrm{SeqCPR}}=
\frac{1}{|V|}\sum_{i\in V}
\log\left(1+
\beta\sum_{j\in\mathcal I(i)}\exp(m_{ij})+
\sum_{j\in\mathcal C(i)}\exp(m_{ij})\right).
$$

$V$는 유효한 교환 쌍을 가진 상태의 집합이다. $\beta$는 동일 범주 내 구별에 부여하는 가중치다. 점수에 가산항 $a_i+b_{x_j}$가 더해져도 교환 마진에서 상쇄된다.

### 다중 시점 학습

각 학습 이력에서 현재 표적과 최대 7개의 과거 전이를 추출한다. 시점 $t$의 상태는 $[x_1,\ldots,x_t]$로 만들고 $x_{t+1}$을 예측하며, 표적 이후의 정보를 입력하지 않는다.

$$
\mathcal L_{\mathrm{total}}=\mathcal L_{\mathrm{backbone}}+\alpha\mathcal L_{\mathrm{SeqCPR}}.
$$

SASRec에서는 인과 마스크가 적용된 한 번의 인코딩에서 시점별 상태를 재사용한다. 보조 항은 학습에만 사용하며 추론 경로는 유지한다.

## 실험 설정

| 항목 | 설정 |
|---|---|
| 데이터셋 | Amazon Sports & Outdoors, Amazon Beauty, Yelp, MovieLens-1M |
| 주 백본 | pmixer SASRec |
| 학습 및 선택 | 5에폭 학습 후 최고 VALID NDCG@10 체크포인트 평가 |
| 반복 평가 | 3개 학습 시드 |
| 학습률 | 0.001 |
| SeqCPR · SASRec 후속 탐색 범위 | $\tau\in\lbrace 0,20,50,150\rbrace$ → $\alpha\in\lbrace 0.025,0.075,0.1,0.125,0.25,0.5,1.0,1.5,2.0\rbrace$ → $\beta\in\lbrace 1,2\rbrace$ |
| 비교군 α 탐색 범위 | $\alpha\in\lbrace 0.025,0.075,0.1,0.125,0.25,0.5,1.0,1.5,2.0\rbrace$ |
| 고정 설정 | $s=4.5$, $k_{\mathrm{pos}}=8$ |


Base, Item CPR Main, Item CPR Aux, S³-Rec MAP, CL4SRec, DuoRec, ICLRec을 비교했다. 모든 비교 기법은 동일한 SASRec 백본에 각 기법의 목적함수를 적용하여 평가하였다. Item CPR Main은 주 추천 손실을 교체하고, Aux와 SeqCPR은 주 손실에 보조 항을 추가한다.

성능은 **평균 ± 표본 표준편차**, 지표는 0–1 척도다. 주 비교는 3개 학습 시드를 사용한다. 하이퍼파라미터와 체크포인트는 VALID로 선택했다. 보고한 TEST는 개발 중 반복 확인한 연구용 평가 결과다.

## 성능 비교

### 공통 SASRec의 NDCG@10

'''
    main_datasets=[(ds, 'KuaiRand-Pure (무작위 노출)' if ds=='kuairand' else label) for ds,label in DATASETS if label!='KuaiRand-O']
    arms=[('base','Base'),('item_cpr','Item CPR Main'),('item_aux','Item CPR Aux'),('s3rec_map','S³-Rec MAP'),('cl4srec','CL4SRec'),('duorec','DuoRec'),('iclrec','ICLRec'),('ebg_cpr_final','SeqCPR')]
    rows=[]
    for arm,label in arms:
        vals=[]
        for ds,dslabel in main_datasets:
            d=summary[ds]
            if ds=='kuairand':
                policy='ordinary' if dslabel.endswith('-O') else 'randomized'
                m=d[policy] if arm=='ebg_cpr_final' else d['baselines'][policy].get(arm,{})
                stat=m.get('ndcg10')
            else:
                stat=d['leaderboard'].get(arm,{}).get('NDCG@10')
            vals.append(fmt(stat))
        rows.append([label,*vals])
    text+=table(['방법',*[label for _,label in main_datasets]],rows,best_columns=range(1,len(main_datasets)+1))
    names={'sports':'Amazon Sports & Outdoors','beauty':'Amazon Beauty','yelp':'Yelp','ml1m':'MovieLens-1M'}
    metric_keys={'AUC':'auc','MRR':'mrr','NDCG@5':'ndcg5','NDCG@10':'ndcg10'}
    text+='\n\n### 데이터셋별 네 지표 비교\n\n공통 pmixer SASRec 백본, 평균 ± 표본 표준편차. 각 평가 조건에서 지표별 최고 평균을 굵게 표시했다.\n\n'
    for ds,dslabel in main_datasets:
        d=summary[ds]
        if ds=='kuairand':
            policy='ordinary' if dslabel.endswith('-O') else 'randomized'
            title='KuaiRand-Pure — '+('일반 노출' if policy=='ordinary' else '무작위 노출')
        else:
            title=names[ds]
        detail=[]
        for arm,label in arms:
            if ds=='kuairand':
                metrics=d[policy] if arm=='ebg_cpr_final' else d['baselines'][policy].get(arm,{})
                cells=[fmt(metrics.get(metric_keys[k])) for k in METRICS[:4]]
            else:
                metrics=d['leaderboard'].get(arm,{})
                cells=[fmt(metrics.get(k)) for k in METRICS[:4]]
            detail.append([label,*cells])
        text+='#### '+title+'\n\n'+table(['방법',*METRICS[:4]],detail,best_columns=range(1,5))+'\n\n'

    text+='\n\n미완료 실험은 대시(—)로 표시하였다.\n\n'
    text+='### 백본 전이\n\n'
    text+=transfer_table(snapshot)
    text+='\n\n## Ablation Study\n\n최종 설정을 고정한 상태에서 각 요소를 변경했다. 구성요소를 제거한 변형별 하이퍼파라미터 재탐색은 수행하지 않았다. 따라서 이 실험은 선택된 설정에서의 기여를 측정한다. NDCG@10을 보고한다. 각 셀의 괄호는 8개 변형 중 원본 정밀도 NDCG@10 평균 기준 순위이며, ML-1M의 동일 모델 동점($\\tau=0$, 3종)은 공동 1위로 집계했다.\n\n'
    variants=[('ebg_cpr_full','SeqCPR'),('ab_uniform_mean_gamma','공통 평균 정규화 지수'),('ab_fixed_spherical','고정 구면 정규화'),('ab_fixed_euclidean','정규화 제거'),('ab_no_cat_tilt','동일 범주 가중치 제거'),('ab_cross_cat_only','동일 범주 교환 쌍 제거'),('ab_single_step','단일 시점'),('ab_pairwise_softplus','쌍별 Softplus 집계')]
    values=[]
    stats=[]
    for variant,label in variants:
        row=[]
        for ds,dslabel in DATASETS:
            m=ab[ds]['variants'][variant]
            row.append(m['ordinary' if dslabel.endswith('-O') else 'randomized']['ndcg10'] if ds=='kuairand' else m['NDCG@10'])
        stats.append(row)
        values.append([v['mean'] for v in row])
    ranks=[[1+sum(other[c]>row[c]+1e-12 for other in values) for c in range(len(DATASETS))] for row in values]
    averages=[mean(r) for r in ranks]
    rows=[]
    for i in sorted(range(len(variants)),key=lambda i:averages[i]):
        rank=1+sum(v<averages[i]-1e-12 for v in averages)
        cells=[('**'+fmt(v)+'**' if ranks[i][c]==1 else fmt(v))+f' ({ranks[i][c]})' for c,v in enumerate(stats[i])]
        overall=f'{rank}위'
        label=variants[i][1]
        avg=f'{averages[i]:.2f}'
        if rank==1:
            overall,label,avg=['**'+x+'**' for x in (overall,label,avg)]
        rows.append([label,*cells,avg])
    text+=table(['변형',*[label for _,label in DATASETS],'평균 순위'],rows)
    text+=f'\n\nSeqCPR은 네 데이터셋에서 평균 순위 {averages[0]:.2f}를 기록하며 {len(variants)}개 실험 조건 중 가장 높은 종합 순위를 보였다.'
    text+='''

**다중 시점 학습과 집계 방식.** 단일 시점으로 제한하거나 LogSumExp를 쌍별 Softplus 평균으로 바꾸면 네 데이터셋의 NDCG@10 평균이 모두 낮아졌다. Yelp의 단일 시점 하락폭이 특히 컸다. 이 결과는 학습 표적의 다양성과 교환 쌍의 공동 집계가 현재 구성에서 중요한 역할을 한다는 근거다.

**동일 범주 구별.** 동일 범주 교환 쌍을 제거하면 Sports·Beauty·Yelp·ML-1M의 성능이 낮아졌다. 동일 범주 가중치의 기여 역시 데이터셋별로 달랐다.

**빈도 적응 정규화.** 공통 평균 지수 대비 Sports·Yelp에서 개선됐지만 Beauty에서는 차이가 작았다. Beauty에서는 정규화 제거가 더 높았다. ML-1M은 VALID에서 $\\tau=0$이 선택됐으므로 최종 모델과 정규화 제거가 동일하다.

## 다중 시점 수 민감도

Yelp에서 나머지 설정을 고정하고 $k_{\\mathrm{pos}}$를 변경했다.

'''
    text+=table(['k_pos','MRR','NDCG@5','NDCG@10','Hit@10'],[[r['k_pos'],*[fmt(r[k]) for k in ('MRR','NDCG@5','NDCG@10','Hit@10')]] for r in kpos['rows']],best_columns=range(1,5))
    text+='''

시험한 후보 중 $k_{\\mathrm{pos}}=8$의 NDCG@10 평균이 가장 높았다. 12·16으로 늘리면 추가 이득이 나타나지 않았다.

## 주요 결과

본 연구에서 가장 일관된 실험 근거는 다중 시점 전이와 LogSumExp 교환 집계의 기여다. 빈도 적응 정규화와 동일 범주 가중치는 데이터 조건에 따라 효과가 달라졌다.

SeqCPR은 추가 학습 파라미터 없이 보조 손실을 계산하며, 추론에서는 기존 백본의 점수 계산을 유지한다.

'''
    def part(start,end):
        return text.split(start,1)[1].split(end,1)[0].strip()
    opening=text.split('## 연구 개요',1)[0].strip()
    overview=part('## 연구 개요','## 주요 연구 기여점')
    contributions=part('## 주요 연구 기여점','## 기존 방법: Cross Pairwise Ranking')
    motivation=part('## 기존 방법: Cross Pairwise Ranking','## 방법')
    methods=part('## 방법','## 실험 설정')
    setup=part('## 실험 설정','## 성능 비교')
    performance=part('## 성능 비교','## Ablation Study')
    core,transfer=performance.split('### 백본 전이',1)
    ablation=part('## Ablation Study','## 다중 시점 수 민감도')
    sensitivity=part('## 다중 시점 수 민감도','## 주요 결과')
    # Put causal supervision first; define transformations before exchange scores.
    freq=methods.split('### 빈도 적응 정규화',1)[1].split('### 범주 조건부 교환 손실',1)[0]
    exchange=methods.split('### 범주 조건부 교환 손실',1)[1].split('### 다중 시점 학습',1)[0]
    temporal=methods.split('### 다중 시점 학습',1)[1]
    methods='### 다중 시점 순차 학습\n\n'+temporal.strip()+'\n\n### 빈도 적응 정규화\n\n'+freq.strip()+'\n\n### 범주 조건부 교환과 공동 LogSumExp 집계\n\n'+exchange.strip()
    limitations="""- 빈도 적응 정규화와 범주 가중치의 효과는 데이터셋에 따라 달랐다. ML-1M은 정규화를 적용하지 않는 설정을 선택했다.
- Ablation 평균 순위는 통계적 유의성 검정과 별개이며, 변형별 하이퍼파라미터 재탐색은 수행하지 않았다.
- 공통 백본에 목적함수를 이식한 비교이며, 각 원 논문의 전체 학습 파이프라인 재현과 구분한다."""
    references="""- Wan et al. **Cross Pairwise Ranking for Unbiased Item Recommendation.** WWW 2022. [논문](https://doi.org/10.1145/3485447.3512010) · [공식 구현](https://github.com/Qcactus/CPR)
- Kang and McAuley. **Self-Attentive Sequential Recommendation.** ICDM 2018. [논문](https://arxiv.org/abs/1808.09781) · [사용한 PyTorch 백본](https://github.com/pmixer/SASRec.pytorch)
- 비교 목적함수 구현 출처: [S³-Rec](https://github.com/RUCAIBox/CIKM2020-S3Rec), [CL4SRec·DuoRec](https://github.com/RuihongQiu/DuoRec), [ICLRec](https://github.com/salesforce/ICLRec)."""
    blocks=[opening,'## 연구 개요\n\n'+overview,'## 주요 연구 기여점\n\n'+contributions,
            '## 핵심 성능 비교표\n\n'+core.strip(),'## 기존 CPR 및 연구 동기\n\n'+motivation,
            '## 제안 방법 및 수식\n\n'+methods,'## 실험 설정\n\n'+setup,
            '## Ablation Study\n\n'+ablation,'## 민감도 분석\n\n'+sensitivity,
            '## 한계점\n\n'+limitations,'## References\n\n'+references]
    text='\n\n'.join(blocks)+'\n'
    (ROOT/'README.md').write_text(text.replace(chr(92)*2,chr(92)),encoding='utf-8')

if __name__=='__main__':
    main()
