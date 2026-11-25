"""Data-grounded replacement figures and per-panel publication exports."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from ml_publication_style import configure_publication_style,style_axis,numeric_ticks,save_figure_with_subfigures
from scientific_palettes import get_palette
configure_publication_style()
plt.rcParams.update({'font.size':9,'axes.labelsize':10,'axes.labelweight':'normal','axes.titleweight':'normal','axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'axes.linewidth':.8,'xtick.major.width':.8,'ytick.major.width':.8,'xtick.major.size':3,'ytick.major.size':3,'mathtext.default':'regular'})
C=get_palette('nature_new');TC=C[0];TN=C[1];INK='#263238'
NEW=ROOT/'tables/evidence_revision_20260912';OLD=ROOT/'tables/revision_20260905'
OUT=ROOT/'figures/current';OUT.mkdir(parents=True,exist_ok=True)
MODELS=['XGBoost-common','XGBoost-augmented matched seed','Six-expert equal average','Expert ensemble','Independent gated','CompostGATE','Masked shared MLP','Masked low-rank linear MTL']
SHORT=['XGB common','XGB augmented','Equal experts','Learned experts','Independent gate','CompostGATE','Shared MLP','Low-rank MTL']
E=['CH4','CO2','N2O','NH3','TC','TN','GI']
ED=[r'CH$_4$',r'CO$_2$',r'N$_2$O',r'NH$_3$','TC','TN','GI']
# Endpoint colours shared with the revised Fig. 1 (25 Oct 2026); edges use neutral ink so colour encodes endpoints only.
EC={'TC':TC,'TN':TN,'CH4':C[6],'CO2':C[5],'N2O':C[4],'NH3':C[3],'GI':C[2]}
EDN={'CH4':r'CH$_4$-C','CO2':r'CO$_2$-C','N2O':r'N$_2$O-N','NH3':r'NH$_3$-N','TC':'TC','TN':'TN','GI':'GI'}
def finish(fig,axes,stem):
    for i,ax in enumerate(np.asarray(axes).flat):
        ax.text(-.16,1.07,chr(97+i),transform=ax.transAxes,fontsize=14,fontweight='bold',va='bottom')
    save_figure_with_subfigures(fig,OUT/stem,stem,dpi=600)
def axis(ax,numeric=True):
    style_axis(ax,tick_size=9,label_size=10)
    for label in ax.get_xticklabels()+ax.get_yticklabels()+[ax.xaxis.label,ax.yaxis.label]:label.set_fontweight('normal')
    for s in ax.spines.values():s.set_linewidth(.8)
    ax.tick_params(width=.8,length=3)
    if numeric:numeric_ticks(ax,n=4)
def fig3():
    p=pd.read_csv(NEW/'all_base_predictions.csv');m=pd.read_csv(NEW/'all_base_metrics.csv').merge(pd.read_csv(NEW/'base_r2_bootstrap.csv'),on=['endpoint','model'])
    fig,axes=plt.subplots(2,2,figsize=(7.2,7.2),layout='constrained',height_ratios=[1,1.25])
    for j,(e,c) in enumerate([('TC',TC),('TN',TN)]):
        ax=axes[0,j];g=p[(p.endpoint==e)&(p.model=='CompostGATE')]
        ax.plot([0,95],[0,95],ls='--',c=INK,lw=.8)
        ax.scatter(g.y_true,g.y_pred,s=17,c=c,alpha=.65,edgecolors=INK,linewidths=.2)
        ax.set(xlim=(0,95),ylim=(0,95),xlabel=f'Observed {e} loss (%)',ylabel=f'Predicted {e} loss (%)')
        v=m[(m.endpoint==e)&(m.model=='CompostGATE')].iloc[0]
        ax.text(.05,.95,f'$R^2$ = {v.r2:.3f}\nRMSE = {v.rmse:.3f} pp',transform=ax.transAxes,va='top')
        axis(ax)
        ax=axes[1,j];g=m[(m.endpoint==e)&m.model.isin(MODELS)].set_index('model').reindex(MODELS)
        for k,(name,v) in enumerate(g.iterrows()):
            ax.plot([v.ci_low,v.ci_high],[k,k],c=c,lw=2)
            ax.scatter(v.r2,k,c=c,s=37,edgecolors=INK,linewidths=.5,zorder=3)
        ax.set_yticks(range(8),SHORT);ax.invert_yaxis();ax.set(xlabel=f'{e}: out-of-fold $R^2$',xlim=(.10,.86));axis(ax,False);numeric_ticks(ax,x=True,y=False,n=4)
    finish(fig,axes,'Fig03_prediction_and_controls')
def fig4():
    weights=pd.read_csv(OLD/'compostgate_expert_weights.csv');graph=pd.read_csv(OLD/'compostgate_task_graph.csv');gates=pd.read_csv(OLD/'compostgate_transfer_gates.csv');fold=pd.read_csv(OLD/'compostgate_fold_metrics.csv')
    fig,axes=plt.subplots(2,2,figsize=(7.2,6.6),layout='constrained')
    ax=axes[0,0];order=['XGBoost-common','XGBoost-heterogeneous','LightGBM-common','LightGBM-heterogeneous','ExtraTrees-common','ExtraTrees-heterogeneous']
    w=weights.pivot_table(index='candidate',columns='endpoint',values='weight').reindex(index=order,columns=E)
    im=ax.imshow(w,cmap=LinearSegmentedColormap.from_list('w',['white','#9AA6AD']),vmin=0,vmax=.55,aspect='auto')
    ax.set_yticks(range(6),['XGB common','XGB augmented','LGBM common','LGBM augmented','ET common','ET augmented']);ax.set_xticks(range(7),[EDN[e] for e in E],rotation=40,ha='right',rotation_mode='anchor');ax.tick_params(length=0)
    for i in range(6):
        for j in range(7):ax.text(j,i,f'{w.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
    ax.set_title('Mean expert weights',pad=10)
    for s in ax.spines.values():s.set_visible(False)
    ax=axes[0,1];a=graph.pivot_table(index='source',columns='target',values='weight').reindex(index=E,columns=E)
    pos={'CH4':(-.8,.45),'CO2':(-.15,.9),'TC':(.65,.60),'TN':(.72,-.3),'NH3':(0,-.85),'N2O':(-.8,-.45),'GI':(-.15,.05)}
    for i,x in enumerate(E):
        for y in E[i+1:]:
            v=a.loc[x,y]
            if abs(v)>=.12:ax.plot([pos[x][0],pos[y][0]],[pos[x][1],pos[y][1]],c=INK if v>0 else '#8A969C',ls='-' if v>0 else (0,(3,2)),lw=.8+4*abs(v),alpha=.8,zorder=1)
    for i,e in enumerate(E):
        x,y=pos[e];ax.scatter(x,y,s=640 if e in ['TC','TN'] else 520,c=EC[e],edgecolors=INK,linewidths=.6,zorder=2);ax.text(x,y,EDN[e],ha='center',va='center',fontsize=7.5 if e not in ['TC','TN'] else 9,zorder=3)
    ax.set(xlim=(-1.05,1.1),ylim=(-1.12,1.08));ax.axis('off')
    ax.legend(handles=[Line2D([],[],color=INK,lw=2,label='Positive'),Line2D([],[],color='#8A969C',lw=2,ls=(0,(3,2)),label='Negative')],loc='lower center',bbox_to_anchor=(.5,-.08),ncol=2,fontsize=8)
    ax=axes[1,0];gg=[]
    for e,kind in [('TC','Independent'),('TN','Independent'),('TC','TaskGraph'),('TN','TaskGraph')]:gg.append(gates[(gates.endpoint==e)&(gates.calibrator==kind)].sort_values('outer_fold').gate.to_numpy())
    gg=np.array(gg);ax.imshow(gg,vmin=0,vmax=1,aspect='auto',cmap=LinearSegmentedColormap.from_list('gate',['white','#9AA6AD']))
    for i in range(4):
        for j in range(5):ax.text(j,i,f'{gg[i,j]:.3f}',ha='center',va='center',fontsize=9)
    ax.set_xticks(range(5),range(1,6));ax.set_yticks(range(4),['TC independent','TN independent','TC graph','TN graph']);ax.set_xlabel('Outer fold');ax.set_title('Residual gates',pad=10);ax.tick_params(length=0)
    for s in ax.spines.values():s.set_visible(False)
    ax=axes[1,1];base=fold[fold.model=='XGBoost-common'][['endpoint','outer_fold','rmse']].rename(columns={'rmse':'base'})
    f=fold.merge(base,on=['endpoint','outer_fold']);order=['XGBoost-common','Expert ensemble','Independent gated','CompostGATE']
    for i,m in enumerate(order):
        g=f[(f.model==m)&f.endpoint.isin(['TC','TN'])].sort_values(['endpoint','outer_fold']);v=g.rmse/g.base
        for k,(e,c) in enumerate([('TC',TC),('TN',TN)]):
            ve=v[g.endpoint==e];ax.scatter(ve,i+(k-.5)*.22+np.linspace(-.06,.06,len(ve)),s=24,c=c,edgecolors=INK,linewidths=.35,label=e if i==0 else None)
        ax.plot([np.median(v)-.012,np.median(v)+.012],[i,i],c=INK,lw=2)
    ax.axvline(1,c=INK,lw=.8,ls='--');ax.set_yticks(range(4),['XGB common','Learned experts','Independent gate','CompostGATE']);ax.invert_yaxis();ax.set_xlabel('Fold RMSE / XGB RMSE');axis(ax,False);numeric_ticks(ax,x=True,y=False,n=4)
    ax.legend(loc='upper left',frameon=False,fontsize=8,handletextpad=.2)
    finish(fig,axes,'Fig04_weights_and_gates')
def fig5():
    cov=pd.read_csv(NEW/'split_conformal/coverage_summary.csv');ints=pd.read_csv(NEW/'split_conformal/intervals.csv');ad=pd.read_csv(OLD/'primary_applicability_rows.csv');support=pd.read_csv(OLD/'primary_applicability_summary.csv')
    fig,axes=plt.subplots(2,2,figsize=(7.2,6),layout='constrained')
    ax=axes[0,0];ax.plot([.75,1],[.75,1],c=INK,ls='--',lw=.8)
    for e,c in [('TC',TC),('TN',TN)]:
        g=cov[(cov.endpoint==e)&(cov.model=='CompostGATE')].sort_values('level');ax.plot(g.level,g.row_coverage,'o-',color=c,lw=1.6,label=e,markeredgecolor=INK,markeredgewidth=.4)
    ax.set(xlim=(.75,1),ylim=(.75,1),xlabel='Nominal coverage',ylabel='Observed coverage');ax.legend(loc='lower right');axis(ax)
    ax=axes[0,1]
    for i,(e,c) in enumerate([('TC',TC),('TN',TN)]):
        g=ints[(ints.endpoint==e)&(ints.model=='CompostGATE')&(ints.level==.95)];v=g.groupby('outer_fold').half_width_pp.first()*2
        ax.scatter(np.arange(1,6)+(i-.5)*.1,v,s=35,c=c,edgecolors=INK,linewidths=.4,label=e)
        ax.axhline((g.half_width_pp*2).mean(),color=c,lw=1.3,ls='--')
    ax.set(xlabel='Outer fold',ylabel='95% interval width (pp)',ylim=(0,85));ax.set_xticks(range(1,6));ax.legend(loc='upper right',ncol=2);axis(ax,False)
    ax=axes[1,0]
    for e,c in [('TC',TC),('TN',TN)]:
        g=ad[ad.endpoint==e].copy();g['error']=g.absolute_error/g.y_true.std();g['bin']=pd.qcut(g.novelty_percentile.rank(method='first'),10,labels=False)
        ax.scatter(g.novelty_percentile,g.error,s=8,c=c,alpha=.25,edgecolors='none');v=g.groupby('bin').agg(x=('novelty_percentile','median'),y=('error','median'));ax.plot(v.x,v.y,c=c,lw=2,label=e)
    ax.set(xlabel='Configuration novelty percentile',ylabel='Absolute error / target SD');ax.legend(loc='upper left');axis(ax)
    ax=axes[1,1];x=np.arange(3)
    for i,(e,c) in enumerate([('TC',TC),('TN',TN)]):
        g=support[support.endpoint==e].set_index('support_bin').loc[['Core','Edge','Outside-like']];bars=ax.bar(x+(i-.5)*.33,g.mae,width=.31,color=c,edgecolor=INK,linewidth=.4,label=e)
        for b,n in zip(bars,g.n):ax.text(b.get_x()+b.get_width()/2,b.get_height()+.12,str(n),ha='center',fontsize=8)
    ax.set_xticks(x,['Core','Edge','Outside-like']);ax.set(ylabel='Mean absolute error (pp)',ylim=(0,10.5));ax.legend(loc='upper left',ncol=2);axis(ax,False)
    finish(fig,axes,'Fig05_independent_calibration')
def balance():
    d=pd.read_csv(NEW/'mass_balance_rows.csv');fig,axes=plt.subplots(1,2,figsize=(7.2,3.45),layout='constrained')
    for ax,element,e,c,gas in zip(axes,['carbon','nitrogen'],['TC','TN'],[TC,TN],[r'CO$_2$-C + CH$_4$-C (%)',r'NH$_3$-N + N$_2$O-N (%)']):
        g=d[d.element==element];bad=g.excess_pp>1e-9
        ax.plot([0,100],[0,100],c=INK,lw=.8,ls='--');ax.scatter(g.total_loss,g.gas_sum,c=c,s=24,edgecolors=INK,linewidths=.35)
        ax.scatter(g[bad].total_loss,g[bad].gas_sum,facecolors='none',edgecolors=INK,marker='s',s=65,lw=1)
        ax.set(xlim=(0,100 if e=='TC' else 90),ylim=(0,100 if e=='TC' else 90),xlabel=f'{e} loss (%)',ylabel=gas)
        ax.text(.04,.96,f'{(~bad).sum()}/{len(g)} satisfy balance\n{bad.sum()} '+('exceeds' if bad.sum()==1 else 'exceed')+' total loss',transform=ax.transAxes,va='top')
        axis(ax)
    finish(fig,axes,'FigS01_elemental_consistency')
def _draw_fig6_panel(ax,index,imp,curves,labels):
    """One source builder for combined and independently rendered panels."""
    j=index%2;e,c=[('TC',TC),('TN',TN)][j]
    if index<2:
        d=imp[imp.endpoint==e].nlargest(9,'mean_delta_nrmse').sort_values('mean_delta_nrmse')
        y=np.arange(len(d));ax.hlines(y,0,d.mean_delta_nrmse,color=c,lw=2);ax.scatter(d.mean_delta_nrmse,y,c=c,s=30,edgecolors=INK,linewidths=.4)
        ax.set_yticks(y,[labels.get(x,x) for x in d.feature]);ax.set_xlabel(f'{e}: permutation ΔnRMSE');axis(ax,False);numeric_ticks(ax,x=True,y=False,n=4)
    else:
        features=['Period (d)','Compost volume (m3)','Initial C/N (%)'] if e=='TC' else ['Period (d)','V5_Ventilation rate (L/min/kg iniDW)','Initial Moisture Content (%)']
        colors=[TC,C[6],C[3]] if e=='TC' else [TN,C[4],C[2]]
        for feature,color in zip(features,colors):
            d=curves[(curves.endpoint==e)&(curves.feature==feature)].groupby('grid_index').mean_prediction.agg(['mean','std'])
            x=np.linspace(0,1,len(d));yy=d['mean']-d['mean'].mean();ax.plot(x,yy,c=color,lw=1.6,label=labels[feature]);ax.fill_between(x,yy-d['std'],yy+d['std'],color=color,alpha=.2,lw=0)
        ax.axhline(0,c=INK,lw=.8);ax.set_xticks([0,.5,1],['P5','Midpoint','P95']);ax.set_xlabel('Observed predictor range');ax.set_ylabel(f'Centred {e} prediction (pp)');axis(ax,False)
        ax.set_yticks([-10,-5,0,5,10] if e=='TC' else [-4,-2,0,2,4,6])
        ax.legend(loc='upper left',bbox_to_anchor=(.025,.98),fontsize=8,ncol=1,borderaxespad=0,frameon=False)
    for tick in ax.get_xticklabels()+ax.get_yticklabels():tick.set_fontweight('bold')

def _align_fig6(fig,axes):
    """Align full visible footprints while retaining space for long labels.

    Adapted from figure_style.calibrate_panel_grid. The union of the initial
    column/row bounds is used so a long feature label cannot shrink its plot.
    Panel letters are added afterwards, at the resulting visual left edge.
    """
    from figure_style import _panel_visual_bounds,panel_grid_alignment_error
    fig.canvas.draw();fig.set_layout_engine('none')
    initial=_panel_visual_bounds(fig,axes)
    left=[min(initial[r][c].x0 for r in range(2)) for c in range(2)]
    right=[max(initial[r][c].x1 for r in range(2)) for c in range(2)]
    bottom=[min(initial[r][c].y0 for c in range(2)) for r in range(2)]
    top=[max(initial[r][c].y1 for c in range(2)) for r in range(2)]
    for _ in range(40):
        fig.canvas.draw();bounds=_panel_visual_bounds(fig,axes)
        delta=0
        for r in range(2):
            for c in range(2):
                ax=axes[r,c];p=ax.get_position();b=bounds[r][c]
                change=np.array([left[c]-b.x0,bottom[r]-b.y0,right[c]-b.x1,top[r]-b.y1])
                delta=max(delta,float(np.max(np.abs(change))))
                x0,y0,x1,y1=np.array([p.x0,p.y0,p.x1,p.y1])+change
                if x1<=x0 or y1<=y0:raise RuntimeError('Fig6 visual alignment collapsed a panel')
                ax.set_position([x0,y0,x1-x0,y1-y0])
        if delta<1e-7:break
    fig.canvas.draw();errors=panel_grid_alignment_error(fig,axes)
    if max(errors.values())>2e-5:raise RuntimeError(f'Fig6 alignment failed: {errors}')
    return errors

def _save_fig6_canvas(fig,axes,path,stem):
    """Publication helper adapted for independent, rather than cropped, panels."""
    from figure_style import _panel_visual_bbox
    fig.canvas.draw();fig.set_layout_engine('none');renderer=fig.canvas.get_renderer()
    for letter,ax in axes:
        box=_panel_visual_bbox(ax,renderer).transformed(fig.transFigure.inverted())
        fig.text(box.x0,box.y1+.045/fig.get_figheight(),letter,fontsize=14,fontweight='bold',va='bottom',ha='left')
    path.mkdir(parents=True,exist_ok=True)
    fig.savefig(path/f'{stem}.png',dpi=600,bbox_inches='tight',pad_inches=.045,facecolor='white')
    fig.savefig(path/f'{stem}.pdf',bbox_inches='tight',pad_inches=.045,facecolor='white')
    plt.close(fig)

def fig6():
    sys.path.insert(0,str(ROOT/'scripts'))
    from generate_figures_1_7 import DISPLAY_FEATURE
    labels=DISPLAY_FEATURE.copy();labels['Turning times']='Turning variable'
    imp=pd.read_csv(OLD/'process_permutation_importance_summary.csv');curves=pd.read_csv(OLD/'process_response_curves.csv')
    fig,axes=plt.subplots(2,2,figsize=(7.2,6.7),layout='constrained')
    fig.get_layout_engine().set(hspace=.13,wspace=.06)
    for i,ax in enumerate(axes.flat):_draw_fig6_panel(ax,i,imp,curves,labels)
    errors=_align_fig6(fig,axes)
    stem='Fig06_process_interpretation';folder=OUT/stem
    _save_fig6_canvas(fig,zip('abcd',axes.flat),folder,stem)
    for i,letter in enumerate('abcd'):
        panel,ax=plt.subplots(figsize=(4.2,3.7),layout='constrained')
        _draw_fig6_panel(ax,i,imp,curves,labels)
        _save_fig6_canvas(panel,[(letter,ax)],folder/'subfigures',f'{stem}_{letter}')
    (folder/'subfigures/README.md').write_text('# Subfigures\n\nEach panel is independently rendered on its own canvas from the same data and panel builder as the combined figure; no panel is cropped.\n',encoding='utf-8')
    print(f'{stem}: full visual-boundary alignment errors = {errors}')
def seeds():
    d=pd.read_csv(NEW/'repeated_metrics.csv');fig,axes=plt.subplots(1,2,figsize=(7.2,4.5),layout='constrained')
    for ax,e,c in zip(axes,['TC','TN'],[TC,TN]):
        for i,m in enumerate(MODELS[:6]):
            g=d[(d.endpoint==e)&(d.model==m)];ax.scatter(g.r2,i+np.linspace(-.15,.15,len(g)),s=25,c=c,edgecolors=INK,linewidths=.3);ax.plot([g.r2.mean()-.006,g.r2.mean()+.006],[i,i],c=INK,lw=2)
        ax.set_yticks(range(6),SHORT[:6]);ax.invert_yaxis();ax.set_xlabel(f'{e}: out-of-fold $R^2$');axis(ax,False);numeric_ticks(ax,x=True,y=False,n=4)
    finish(fig,axes,'FigS02_repeated_validation')
if __name__=='__main__':
    names=sys.argv[1:] or ['3','4','5','6','balance','seeds']
    for n in names:{'3':fig3,'4':fig4,'5':fig5,'6':fig6,'balance':balance,'seeds':seeds}[n]()
