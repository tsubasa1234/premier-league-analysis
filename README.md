# Premier League 2023-24 データ分析

プレミアリーグ 2023-24 シーズンの統計データを可視化・分析するWebダッシュボード。

## 機能

- 全20チームの勝敗内訳（スタックバー）
- 得点・失点比較（横棒グラフ）
- トップ5チームのレーダーチャート
- ポゼッション率 vs 勝点 散布図（NumPy回帰分析）
- 相関ヒートマップ（pandas corr）
- 最終順位表

## 使い方

```bash
pip install flask pandas numpy
python app.py
```

ブラウザで http://localhost:5050 を開く。

## 技術スタック

- Python / Flask
- pandas / NumPy
- Chart.js（フロントエンド可視化）
