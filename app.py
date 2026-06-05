from flask import Flask, render_template, jsonify
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.utils
import plotly.io as pio
import json
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import japanize_matplotlib  # noqa: F401  日本語フォント適用

app = Flask(__name__)
app.jinja_env.globals['enumerate'] = enumerate

df = pd.read_csv('data/premier_league_2324.csv')

def compute_stats():
    stats = {}
    stats['goal_diff'] = (df['goals_for'] - df['goals_against']).values.tolist()
    stats['ppg'] = (df['points'] / df['played']).round(2).values.tolist()
    stats['attack_strength'] = (df['goals_for'] / df['played']).round(2).values.tolist()
    stats['defense_strength'] = (df['goals_against'] / df['played']).round(2).values.tolist()
    stats['win_rate'] = ((df['won'] / df['played']) * 100).round(1).values.tolist()
    return stats

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

def _strip_bdata(obj):
    """plotly が生成する bdata 形式を通常のリストに戻す"""
    if isinstance(obj, dict):
        if 'bdata' in obj and 'dtype' in obj:
            import base64 as b64
            import struct
            dtype_map = {'i1': 'b', 'u1': 'B', 'i2': 'h', 'u2': 'H',
                         'i4': 'i', 'u4': 'I', 'f4': 'f', 'f8': 'd',
                         'i8': 'q', 'u8': 'Q'}
            raw = b64.b64decode(obj['bdata'])
            fmt_char = dtype_map.get(obj['dtype'], 'd')
            n = len(raw) // struct.calcsize(fmt_char)
            return list(struct.unpack(f'{n}{fmt_char}', raw))
        return {k: _strip_bdata(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip_bdata(v) for v in obj]
    return obj

def fig_to_json(fig):
    d = fig.to_dict()
    d = _strip_bdata(d)
    return json.dumps(d, cls=NumpyEncoder)

LIGHT = dict(
    template='plotly_white',
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#334155', family='Segoe UI, system-ui, sans-serif'),
)

def standings_chart():
    top10 = df.head(10).copy()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=top10['team'], y=top10['won'],   name='勝',   marker_color='#1d4ed8'))
    fig.add_trace(go.Bar(x=top10['team'], y=top10['drawn'], name='引分', marker_color='#93c5fd'))
    fig.add_trace(go.Bar(x=top10['team'], y=top10['lost'],  name='負',   marker_color='#fca5a5'))
    fig.update_layout(
        **LIGHT,
        barmode='stack',
        xaxis_tickangle=-30,
        legend=dict(orientation='h', y=1.08),
        margin=dict(t=40, b=10),
    )
    return fig_to_json(fig)

def goals_chart():
    fig = make_subplots(rows=1, cols=2,
        subplot_titles=('得点ランキング', '失点ランキング'))
    sorted_for = df.sort_values('goals_for', ascending=True).tail(10)
    sorted_against = df.sort_values('goals_against', ascending=False).tail(10)

    fig.add_trace(go.Bar(
        x=sorted_for['goals_for'], y=sorted_for['team'],
        orientation='h', marker_color='#10b981', name='得点'
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=sorted_against['goals_against'], y=sorted_against['team'],
        orientation='h', marker_color='#f43f5e', name='失点'
    ), row=1, col=2)
    fig.update_layout(
        **LIGHT,
        showlegend=False,
        height=420,
        margin=dict(t=40, b=10),
    )
    return fig_to_json(fig)

def scatter_chart():
    stats = compute_stats()
    fig = px.scatter(
        df,
        x='possession',
        y='points',
        size='goals_for',
        color='points',
        color_continuous_scale='Viridis',
        text='team',
        title='ポゼッション率 vs 勝点（バブルサイズ = 得点数）',
        labels={'possession': 'ポゼッション率 (%)', 'points': '勝点'}
    )
    corr = np.corrcoef(df['possession'], df['points'])[0, 1]
    fig.add_annotation(
        x=df['possession'].min() + 1, y=df['points'].max() - 2,
        text=f'相関係数 r = {corr:.3f}',
        showarrow=False,
        font=dict(size=13, color='#1d4ed8'),
        bgcolor='rgba(239,246,255,0.85)',
        bordercolor='#93c5fd',
        borderwidth=1,
    )
    m, b = np.polyfit(df['possession'], df['points'], 1)
    x_line = np.linspace(df['possession'].min(), df['possession'].max(), 100)
    fig.add_trace(go.Scatter(
        x=x_line, y=m * x_line + b,
        mode='lines', name='回帰直線',
        line=dict(color='#1d4ed8', dash='dash', width=2)
    ))
    fig.update_traces(textposition='top center', selector=dict(mode='markers+text'))
    fig.update_layout(
        **LIGHT,
        coloraxis_showscale=False,
        coloraxis_colorscale='Blues',
        height=500,
        margin=dict(t=40, b=10),
    )
    return fig_to_json(fig)

def radar_chart():
    top5 = df.head(5).copy()
    categories = ['勝点 (正規化)', '得点 (正規化)', '失点少 (正規化)',
                  'ポゼッション (正規化)', 'シュート数 (正規化)']

    def normalize(series):
        return ((series - series.min()) / (series.max() - series.min()) * 100).round(1)

    radar_df = pd.DataFrame({
        'team': top5['team'],
        '勝点 (正規化)': normalize(top5['points']),
        '得点 (正規化)': normalize(top5['goals_for']),
        '失点少 (正規化)': normalize(top5['goals_against'].max() - top5['goals_against']),
        'ポゼッション (正規化)': normalize(top5['possession']),
        'シュート数 (正規化)': normalize(top5['shots_per_game']),
    })

    colors = ['#1d4ed8', '#ef4444', '#16a34a', '#f59e0b', '#7c3aed']
    fig = go.Figure()
    for i, row in radar_df.iterrows():
        vals = [row[c] for c in categories]
        vals.append(vals[0])
        fig.add_trace(go.Scatterpolar(
            r=vals,
            theta=categories + [categories[0]],
            name=row['team'],
            line=dict(color=colors[i % len(colors)], width=2),
            fill='toself',
            fillcolor=colors[i % len(colors)].replace(')', ', 0.15)').replace('rgb', 'rgba') if 'rgb' in colors[i % len(colors)] else colors[i % len(colors)]
        ))
    fig.update_layout(
        **LIGHT,
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 110], gridcolor='#e2e8f0', color='#64748b'),
            angularaxis=dict(gridcolor='#e2e8f0', color='#334155'),
            bgcolor='rgba(0,0,0,0)',
        ),
        height=500,
        margin=dict(t=40, b=10),
    )
    return fig_to_json(fig)

def heatmap_chart():
    cols = ['points', 'goals_for', 'goals_against', 'possession',
            'shots_per_game', 'pass_accuracy']
    labels = ['勝点', '得点', '失点', 'ポゼッション', 'シュート数', 'パス精度']
    corr_matrix = df[cols].corr().round(2)

    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=labels, y=labels,
        colorscale='RdBu',
        zmid=0,
        text=corr_matrix.values,
        texttemplate='%{text}',
        textfont=dict(size=12),
        zmin=-1, zmax=1
    ))
    fig.update_layout(
        **LIGHT,
        height=450,
        margin=dict(t=40, b=10),
    )
    return fig_to_json(fig)

def matplotlib_chart():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor='#ffffff')
    fig.suptitle('得点・失点の分布', color='#1e293b', fontsize=13, fontweight='bold')

    for ax in axes:
        ax.set_facecolor('#f8fafc')
        ax.tick_params(colors='#475569')
        for spine in ax.spines.values():
            spine.set_color('#e2e8f0')

    axes[0].hist(df['goals_for'], bins=8, color='#1d4ed8', edgecolor='#1e40af', alpha=0.8)
    axes[0].axvline(df['goals_for'].mean(), color='#ef4444', linestyle='--', linewidth=2,
                    label=f'平均: {df["goals_for"].mean():.1f}')
    axes[0].set_title('得点数の分布', color='#1e293b')
    axes[0].set_xlabel('得点数', color='#475569')
    axes[0].set_ylabel('チーム数', color='#475569')
    axes[0].legend(facecolor='#fff', edgecolor='#e2e8f0', labelcolor='#334155')

    axes[1].hist(df['goals_against'], bins=8, color='#93c5fd', edgecolor='#1d4ed8', alpha=0.8)
    axes[1].axvline(df['goals_against'].mean(), color='#ef4444', linestyle='--', linewidth=2,
                    label=f'平均: {df["goals_against"].mean():.1f}')
    axes[1].set_title('失点数の分布', color='#1e293b')
    axes[1].set_xlabel('失点数', color='#475569')
    axes[1].set_ylabel('チーム数', color='#475569')
    axes[1].legend(facecolor='#fff', edgecolor='#e2e8f0', labelcolor='#334155')

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight', facecolor='#ffffff')
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    return img_b64

@app.route('/')
def index():
    stats = compute_stats()
    summary = {
        'total_goals': int(df['goals_for'].sum()),
        'avg_goals_per_game': round(df['goals_for'].sum() / (38 * 10), 2),
        'highest_scorer': df.loc[df['goals_for'].idxmax(), 'team'],
        'best_defense': df.loc[df['goals_against'].idxmin(), 'team'],
        'corr_possession_points': round(float(np.corrcoef(df['possession'], df['points'])[0, 1]), 3),
        'avg_possession': round(float(df['possession'].mean()), 1),
        'std_points': round(float(df['points'].std()), 1),
    }
    table_data = df[['team','played','won','drawn','lost',
                     'goals_for','goals_against','points']].to_dict('records')
    return render_template('index.html', summary=summary, table_data=table_data)

@app.route('/api/charts')
def charts():
    return jsonify({
        'standings': standings_chart(),
        'goals': goals_chart(),
        'scatter': scatter_chart(),
        'radar': radar_chart(),
        'heatmap': heatmap_chart(),
        'matplotlib': matplotlib_chart(),
    })

if __name__ == '__main__':
    app.run(debug=True, port=5050)
