#!/usr/bin/env python3
"""Обработка сохранённых данных. Исполняемые файлы ns-3 не используются."""
import argparse
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
METRICS = ('loss', 'retries', 'q_mean', 'util')
DIST = {'exp': 'Exp', 'uniform': 'Uniform'}
COLORS = {'exp': '#24618E', 'uniform': '#C26032'}
EXPECTED_RAW_SHA256 = '23d9b91b14c8bbd2a0c391683bfe99ae09c15df94d119e51cd59c4b5477bb569'


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def estimate(rows, metric, tail=.01):
    x = np.array([r[metric] for r in rows], dtype=float)
    mean = float(np.mean(x))
    variance = float(np.var(x, ddof=1)) if len(x) > 1 else None
    se = math.sqrt(variance / len(x)) if variance is not None else None
    half = float(t.isf(tail / 2, len(x)-1) * se) if mean > 0 and se is not None else None
    return dict(mean=mean, variance=variance, se=se, half=half,
                low=max(0., mean-half) if half is not None else None,
                high=mean+half if half is not None else None,
                relative=half/mean if half is not None else None,
                precise=half/mean <= .05 if half is not None else None)


def summarize(rows):
    count = len(rows)
    j = max(0, math.ceil(math.log2(max(count, 32)/32)))
    tail = .01/(5*(j+1)*(j+2))
    loss_runs = sum(r['lost'] > 0 for r in rows)
    return dict(runs=count, pilot_runs=sum(r['phase']=='pilot' for r in rows),
                measure_runs=sum(r['phase']=='measure' for r in rows),
                lost=sum(r['lost'] for r in rows), generated=sum(r['generated'] for r in rows),
                queue_drops=sum(r['queue_drops'] for r in rows),
                phy_drops=sum(r['phy_drops'] for r in rows), loss_runs=loss_runs,
                q_max=max(r['q_max'] for r in rows),
                zero_loss_run_upper_99=-math.expm1(math.log(.01)/count) if loss_runs == 0 else None,
                ci={m: estimate(rows, m) for m in METRICS}, adjusted_tail=tail,
                adjusted={m: estimate(rows, m, tail) for m in METRICS})


def validate(config, rows):
    seen = set(); counts = collections.Counter()
    for index, r in enumerate(rows, 2):
        key = r['dist'], r['alpha'], r['n'], r['phase']
        assert r['dist'] in DIST and r['alpha'] in (10,50,100) and r['phase'] in ('pilot','measure'), index
        assert (r['seed'], r['run']) not in seen, ('duplicate', index)
        seen.add((r['seed'], r['run']))
        assert r['run'] == r['n']*1000000 + counts[key]+1, ('sequence',index)
        counts[key] += 1
        expected_seed = config['seed'] + 2*((0 if r['dist']=='exp' else 1)*3+[10,50,100].index(r['alpha']))
        assert r['seed'] == expected_seed+(r['phase']=='measure'), ('seed',index)
        assert all(isinstance(r[m], (int,float)) and math.isfinite(r[m]) for m in METRICS), index
        assert r['generated'] == r['lost'] + r['tx_end'], ('balance',index)
        assert r['lost'] == r['queue_drops'] + r['phy_drops'], index
        assert r['admitted'] == r['generated'] - r['queue_drops'], index
        assert 0 <= r['q_mean'] <= r['q_max'] <= 20 and 0 <= r['util'] <= 1, index
        assert r['queued_at_10'] <= r['unfinished_at_10'] <= r['generated']-r['tx_end_at_10'], index
        assert 0 <= r['tx_end_at_10'] <= r['tx_end'] and r['drain_end_s'] >= 10, index
        assert 0 <= r['backoffs'] <= 1000*r['admitted'], index
        assert abs(r['util'] - r['tx_end_at_10']*.00012159/10) <= .00012159/10 + 1e-9, index
        for metric, value in [('loss',r['lost']/r['generated']),('retries',r['backoffs']/r['admitted'])]:
            assert math.isclose(r[metric],value,rel_tol=1e-12,abs_tol=1e-14), index
    assert len(rows) == 30632
    assert collections.Counter(r['phase'] for r in rows) == {'pilot':904,'measure':29728}
    assert hashlib.sha256((ROOT/'csma-v3.cc').read_bytes()).hexdigest() == config['model_sha256']


def plots(out, summaries, groups, cases, prefix):
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.build'/'matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,
                         'figure.facecolor':'white','axes.titleweight':'bold','savefig.dpi':190})
    figs=out/'figures'; figs.mkdir(exist_ok=True)
    for alpha in (10,50,100):
        fig, axes = plt.subplots(2,2,figsize=(10,6.4),layout='constrained')
        for d in DIST:
            c=next(c for c in cases if c['dist']==d and c['alpha']==alpha)
            specs=[('loss',c['loss_n']-6,c['loss_n']+5,1e6),
                   ('retries',c['retry_point_n']-3,c['retry_point_n']+3,1),
                   ('q_mean',c['loss_n']-6,c['loss_n']+5,1),
                   ('util',0,int(c['loss_n']*1.06),100)]
            for ax,(metric,lo,hi,scale) in zip(axes.flat,specs):
                points=sorted((n,s) for (dd,a,n),s in summaries.items() if dd==d and a==alpha and lo<=n<=hi)
                ns=[p[0] for p in points]; means=[p[1]['ci'][metric]['mean']*scale for p in points]
                ax.plot(ns,means,'o-',ms=4,lw=1.15,label=DIST[d],color=COLORS[d])
                for n,s in points:
                    ci=s['ci'][metric]
                    if ci['half'] is not None:
                        ax.errorbar(n,ci['mean']*scale,yerr=[[scale*(ci['mean']-ci['low'])],[scale*(ci['high']-ci['mean'])]],
                                    fmt='none',ecolor=COLORS[d],capsize=2,lw=.8)
                    else:
                        ax.plot(n,0,'o',mfc='white',mec=COLORS[d],ms=4)
                if metric in ('loss','q_mean'):
                    ax.axvline(c['loss_n'],color=COLORS[d],ls=':',lw=1)
                if metric=='retries':
                    ax.axvline(c['retry_point_n'],color=COLORS[d],ls=':',lw=1)
        for ax,title,ylabel in zip(axes.flat,
                ['Потери в окрестности первого порога','Повторы в окрестности второго порога',
                 'Очередь в окрестности первого порога','Занятость при увеличении числа хостов'],
                ['Потерянных на 10⁶ созданных','Повторов на принятый пакет','Средняя очередь, пакеты','Занятость, %']):
            ax.set(title=title,xlabel='Число хостов N',ylabel=ylabel)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=6))
            ax.legend(fontsize=9,loc='best')
        axes[0,1].axhline(2,color='#444444',ls='--',lw=1)
        fig.suptitle(f'α = {alpha} пакетов/с на хост · средние и номинальные 99%-е ДИ',fontsize=12)
        fig.savefig(figs/f'alpha-{alpha}.png'); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(10,3.15),layout='constrained')
    for ax,a in zip(axes,(10,50,100)):
        for d in DIST:
            rr=[r for r in prefix if r['alpha']==a and r['dist']==d]
            ax.plot([r['prefix_runs'] for r in rr],[r['max_zero_loss_n'] for r in rr],
                    'o-',label=DIST[d],color=COLORS[d],lw=1.5)
        ax.set(xscale='log',xticks=[8,16,32,64,128],xticklabels=['8','16','32','64','128'],
               title=f'α = {a} пакетов/с',xlabel='Прогонов на каждое N',ylabel='Наибольшее N без потерь')
        ax.yaxis.set_major_locator(MaxNLocator(integer=True)); ax.legend(fontsize=9)
    fig.savefig(figs/'prefix-boundaries.png'); plt.close(fig)


def finalize(args=None):
    out = Path(args.out).resolve() if args is not None else ROOT/'results'
    assert out.is_relative_to(ROOT), 'Результаты обработки должны оставаться внутри submission'
    assert getattr(args,'loss_trials',128) == 128, 'Для сдачи зафиксирован префикс 128'
    raw_path=out/'raw.jsonl'; raw=raw_path.read_bytes()
    checksum=hashlib.sha256(raw).hexdigest()
    assert checksum == EXPECTED_RAW_SHA256, 'Контрольная сумма исходных измерений изменилась'
    lines=raw.splitlines(); config=json.loads(lines[0]); rows=[json.loads(x) for x in lines[1:]]
    validate(config,rows)
    groups=collections.defaultdict(list); phase_groups=collections.defaultdict(list)
    for r in rows:
        key=r['dist'],r['alpha'],r['n']; groups[key].append(r); phase_groups[(*key,r['phase'])].append(r)
    summaries={k:summarize(v) for k,v in groups.items()}
    summary_rows=[]
    for k,s in sorted(summaries.items()):
        for m in METRICS:
            ci=s['ci'][m]; adj=s['adjusted'][m]
            summary_rows.append(dict(dist=k[0],alpha=k[1],n=k[2],runs=s['runs'],pilot_runs=s['pilot_runs'],
                measure_runs=s['measure_runs'],metric=m,**ci,adjusted_low=adj['low'],adjusted_high=adj['high'],
                adjusted_relative=adj['relative'],lost=s['lost'],queue_drops=s['queue_drops'],phy_drops=s['phy_drops'],
                q_max=s['q_max'],zero_loss_run_upper_99=s['zero_loss_run_upper_99']))
    write_csv(out/'summary.csv',summary_rows)
    phase_rows=[]
    for k,rr in sorted(phase_groups.items()):
        for m in METRICS:
            phase_rows.append(dict(dist=k[0],alpha=k[1],n=k[2],phase=k[3],runs=len(rr),metric=m,**estimate(rr,m)))
    write_csv(out/'by-phase.csv',phase_rows)
    cases=[]; fixed=[]; prefix=[]; extended=[]
    for a in (10,50,100):
        for d in DIST:
            support=sorted(k[2] for k,v in phase_groups.items() if k[0]==d and k[1]==a and k[3]=='measure' and len(v)>=128)
            for n in support:
                rr=phase_groups[d,a,n,'measure'][:128]
                fixed.append(dict(dist=d,alpha=a,n=n,runs=128,lost=sum(r['lost'] for r in rr),
                                  loss_runs=sum(r['lost']>0 for r in rr),**estimate(rr,'loss')))
            for R in (8,16,32,64,128):
                good=[n for n in support if not any(r['lost'] for r in phase_groups[d,a,n,'measure'][:R])]
                prefix.append(dict(dist=d,alpha=a,prefix_runs=R,support_size=len(support),
                                   support_min=min(support),support_max=max(support),max_zero_loss_n=max(good) if good else None))
            loss_n=next(r['max_zero_loss_n'] for r in prefix if r['dist']==d and r['alpha']==a and r['prefix_runs']==128)
            # Неполные дальние серии не могут дать ещё одну нулевую серию.
            assert all(any(r['lost'] for r in rr[:128]) for (dd,aa,n,p),rr in phase_groups.items()
                       if dd==d and aa==a and p=='measure' and n>loss_n)
            ss={n:s for (dd,aa,n),s in summaries.items() if dd==d and aa==a}
            retry=max(n for n,s in ss.items() if s['ci']['retries']['mean']<=2)
            confirmed=max(n for n,s in ss.items() if s['adjusted']['retries']['high'] is not None and s['adjusted']['retries']['high']<=2)
            rejected=min(n for n,s in ss.items() if n>confirmed and s['adjusted']['retries']['low'] is not None and s['adjusted']['retries']['low']>2)
            sr=ss[retry]; ci=sr['ci']['retries']; adj=sr['adjusted']['retries']
            cases.append(dict(alpha=a,dist=d,loss_n=loss_n,loss_next_n=loss_n+1,retry_point_n=retry,
                 retry_confirmed_n=confirmed,retry_rejected_n=rejected,retry_runs=sr['runs'],retry_mean=ci['mean'],
                 retry_low_99=ci['low'],retry_high_99=ci['high'],retry_low_adjusted=adj['low'],retry_high_adjusted=adj['high'],
                 q_max_at_retry_point=sr['q_max']))
    for d in DIST:
        support=sorted(n for (dd,a,n,p),rr in phase_groups.items() if dd==d and a==10 and p=='measure' and n>700 and len(rr)>=256)
        for R in (32,64,128,256):
            good=[n for n in support if not any(r['lost'] for r in phase_groups[d,10,n,'measure'][:R])]
            extended.append(dict(dist=d,alpha=10,prefix_runs=R,support=';'.join(map(str,support)),max_zero_loss_n=max(good) if good else None))
    selected=[]
    for c in cases:
        points=[('loss',c['loss_n']),('retries',c['retry_point_n'])]
        if c['retry_confirmed_n'] != c['retry_point_n']:points.append(('confirmed',c['retry_confirmed_n']))
        for role,n in points:
            s=summaries[c['dist'],c['alpha'],n]
            selected.append(dict(alpha=c['alpha'],dist=c['dist'],role=role,n=n,**s))
    selected_csv=[]
    for s in selected:
        for m in METRICS:
            selected_csv.append(dict(alpha=s['alpha'],dist=s['dist'],role=s['role'],n=s['n'],runs=s['runs'],
                pilot_runs=s['pilot_runs'],measure_runs=s['measure_runs'],q_max=s['q_max'],metric=m,**s['ci'][m]))
    write_csv(out/'selected-points.csv',selected_csv)
    write_csv(out/'final-summary.csv',cases); write_csv(out/'loss-prefix-128.csv',fixed)
    write_csv(out/'prefix-study.csv',prefix); write_csv(out/'prefix-study-extended.csv',extended)
    rare=[]
    for c in cases:
        d,a,n=c['dist'],c['alpha'],c['loss_n']; rr=phase_groups[d,a,n,'measure']
        rare.append(dict(dist=d,alpha=a,n=n,measure_runs=len(rr),
             first_loss_measure_run=next((i for i,r in enumerate(rr,1) if r['lost']),None),
             lost_first128=sum(r['lost'] for r in rr[:128]),lost_after128=sum(r['lost'] for r in rr[128:]),
             pilot_lost=sum(r['lost'] for r in phase_groups.get((d,a,n,'pilot'),[])),
             queue_drops=sum(r['queue_drops'] for r in rr),phy_drops=sum(r['phy_drops'] for r in rr)))
    write_csv(out/'rare-losses.csv',rare)
    payload=dict(config=config,raw_sha256=checksum,run_count=len(rows),phase_counts=dict(collections.Counter(r['phase'] for r in rows)),
                 point_count=len(groups),measure_point_count=sum(k[-1]=='measure' for k in phase_groups),cases=cases,
                 selected=selected,prefix_study=prefix,prefix_study_extended=extended,rare_losses=rare)
    (out/'summary.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    plots(out,summaries,phase_groups,cases,prefix)
    assert raw_path.read_bytes()==raw
    (out/'finalized.json').write_text(json.dumps({'status':'closed','new_simulations_allowed':False,
               'records':len(rows),'raw_sha256':checksum},indent=2)+'\n')
    print(json.dumps({'runs':len(rows),'points':len(groups),'sha256':checksum,'final':cases},ensure_ascii=False,indent=2))
    return payload


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--loss-trials',type=int,default=128)
    finalize(parser.parse_args())
