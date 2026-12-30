# ThinkA-6600M RTX 4060 Laptop 実機確認 (2026-12-30)

- Model: `Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf` (6.4435 GiB, SHA-256 verified)
- Device: RTX 4060 Laptop 8,188MiB, baseline 463MiB, auto-powersave inactive, `-ub 64 --flash-attn on`, llama.cpp b13559
- **電源条件: quiet / powersave-bazzite**（再起動で戻っていた。速度は45W級。performanceではさらに上）

## VRAM & 速度スイープ（Offload=0）

| config | peak MiB | pp512 | tg128 | 判定 |
|---|---|---|---|---|
| 16384:q8_0 | 7,589 | 1,200.0 | 84.2 | PASS (cap 7,800内) |
| 12288:q8_0 | 7,539 | 1,068.4 | 78.4 | PASS |
| 8192:q8_0 | 7,497 | 1,156.6 | 78.0 | PASS |
| 16384:q4_0 | 7,447 | 1,126.5 | 79.1 | PASS |

16384:q8_0が余裕で収まるため `-ub 32` フォールバック確認は不要だった。

## Thinking ON スモーク (ctx4096, temp0.6/top-p0.95/min-p0.01/rp1.05, -n2048)

- Thinkingは完走して閉じる。日本語・Pythonサンプルは正常（下記）。
- 算術: 704÷64=商11余り0 正解。**704÷256は商2正解だが余り188と誤り（正192）**。seed 1/2/3/42/100で一貫して704-512=188と計算する系統的誤り。

### 日本語サンプル
<channel|>海ごみ問題に対し、学生プロジェクトとして取り組める具体的なアクションを3つ挙げます。

1.  **マイクロプラスチックの調査とデータ収集**
    *   海岸や河川でプラスチックごみを回収し、種類や量、成分を分類して記録する活動です。「どこに、何が、どれくらいあるのか」という現状のデータを集積することから始めます。

2.  **プラスチック代替品のプロモーション・啓発**
    *   使い捨てプラスチックを減らすための代替案（エコバッグや生分解性素材など）を提案し、学内や地域社会に広める活動です。製品の普及だけでなく、「なぜ今それが必要か」という理論的な根拠もセットで提示します。

3.  **ごみ回収システムのデザイン・実験**
    *   プラスチックが海へ流出するのを防ぐ仕組み（例：川のゴミ取り装置や、効率的な回収ルートの設計など）を考案・検証する活動です。技術的なアプローチや、社会的な運用ルールを提案します。<turn|> [end of text]




### Pythonサンプル
<channel|>以下のコードで実現できます。

```python
def remove_duplicates(lst):
    seen = set()
    result = []
    for item in lst:
        if item not in seen:
            result.append(item)
            seen.add(item)
    return result

# テスト用
data = [1, 2, 3, 1, 4, 2, 5]
print(remove_duplicates(data))  # [1, 2, 3, 4, 5]
```

**解説:**
`set` を使って既知の要素を記録しながら、リストを一度だけループすることで、順序を保ったまま重複を排除しています。<turn|> [end of text]




## Tool Call
8/8 正答 (ctx2048)。

## Ollama
- num_ctx 8192: 起動OK、peak 6,853MiB、704÷64正解
- num_ctx 16384: 起動OK、peak 6,853MiB、704÷64正解
