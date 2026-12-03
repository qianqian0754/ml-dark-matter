"""Generate the scientific report only from a completed, locked evaluation."""
import csv
import html
from pathlib import Path
from .io import read_json
from .plots import LABELS

STYLE='body{max-width:1100px;margin:32px auto;padding:0 24px;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;color:#203044}h1,h2{color:#164c6f}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;border-bottom:1px solid #d8e2eb;text-align:left}th{background:#edf4f8}code{background:#eef2f6;padding:2px 5px}img{width:100%;height:auto}.note{padding:16px;background:#fff4d9;border-left:4px solid #df9d28}a{color:#126899}small{color:#5a6c7c}'

def build_report(out):
    out=Path(out); protocol=read_json(out/'protocol.json'); selection=read_json(out/'selection.json')
    evaluation=read_json(out/'test'/'evaluation.json')
    with (out/'test'/'summary.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    config=protocol['config']; content=[]
    if config['redshift']=='all':
        content.append('<p class="note">本次混合全部红移；分组单位为（红移，match_id）。跨红移晕谱系未知，结果仅为内部混合红移测试，不能证明对独立晕谱系的泛化。输入仍为 log(CDM) 与半径，未增加红移通道。</p>')
        content.append('<p><a href="summary_by_redshift.csv">按红移分别统计的测试指标</a></p>')
    if config['purpose']!='formal':
        content.append('<p class="note"><b>合成数据流程测试，不能用于项目效果结论。</b>下面数字只用于核验报告生成与全流程连通性。</p>')
    content.append('<p>同一批测试晕、同一输入、同一评价函数。三个截面分别计分；先平均同一晕的三个投影，再对晕等权平均。置信区间以晕为单位重采样 1000 次。</p>')
    content.append('<table><tr><th>方法</th><th>SIDM 截面</th><th>log10 MAE [dex]</th><th>逐像素 MAPE [%]</th><th>径向变化 MAE [百分点]</th></tr>')
    for name in LABELS:
        if not any(r['model']==name for r in rows): continue
        for sigma in (.1,.3,1.):
            cells=[]
            for metric in ('log10_mae','pixel_mape_pct','radial_change_mae_pp'):
                r=next(r for r in rows if r['model']==name and float(r['sigma'])==sigma and r['metric']==metric)
                cells.append(f'{float(r["mean"]):.4g} [{float(r["ci_low"]):.4g}, {float(r["ci_high"]):.4g}]')
            content.append('<tr>'+''.join(f'<td>{v}</td>' for v in [LABELS[name],str(sigma),*cells])+'</tr>')
    content.append('</table><p>方括号为 95% 晕 bootstrap 区间。正式配置中 U-Net、CNN、随机森林的主表采用三个固定种子的预测算术平均；各单种子结果也保存在 CSV，不能把集成收益归因于单个模型。</p>')
    content.append('<h2>验证集选择</h2><pre>'+html.escape(str(selection['choices']))+'</pre>')
    content.append('<p>本次候选学习目标：'+html.escape(str(config['target_representations']))+'；径向损失权重：'+html.escape(str(config['radial_weights']))+'；增强方式：'+html.escape(str(config.get('augmentation','legacy D4')))+'。选择由五折开发集决定；重训轮次取每个种子五折最佳轮次的中位数。</p>')
    for name,title in [('model_comparison','模型效果与区间'),('density_profiles','环平均与绝对径向误差'),('native_delta_profiles','原始单位的差值剖面'),('relative_changes','相对 CDM 变化与带符号残差'),('sector_errors','分方向误差'),('training_dynamics','训练与验证曲线'),('example_maps','预先固定样本的二维预测'),('example_signed_deltas','原始单位的 SIDM−CDM')]:
        content.append(f'<h2>{title}</h2><img src="figures/{name}.png" alt="{title}">')
    content.append('<h2>结论填写依据</h2><p>先根据主指标和 <a href="paired_differences.csv">配对差区间</a>判断模型是否优于 identity / simple function。若区间跨零，应写“差异未明确”。再检查中心、外围、方向扇区、差图相关性和负值修正比例，不能仅凭平均 profile 接近就声称模型物理正确。</p>')
    content.append('<p>这些图是包含重子的二维总质量投影图，半径以像素表示。未确认物理像素面积与中心定义，不能将其解释成三维密度或绝对物理表面密度。测试晕来自此前已多次分析的模拟数据，是重新划分的内部对照，并非全新的外部验证。</p>')
    content.append('<p><a href="summary.csv">全部指标</a> · <a href="per_map_metrics.csv">逐投影记录</a> · <a href="radial_profiles.csv">剖面数据</a> · <a href="../cv_comparison.csv">目标与损失消融</a></p>')
    document='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>统一暗物质预测实验报告</title><style>'+STYLE+'</style><body><h1>统一暗物质预测实验报告</h1>'+''.join(content)+'</body></html>'
    (out/'test'/'report.html').write_text(document,encoding='utf-8')
