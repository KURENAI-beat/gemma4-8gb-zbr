# Plato Heretic、競合じゃなく部品として見る（2026-12-28確認）

出典: https://huggingface.co/smoothovalrock/Gemma-4-26B-A4B-Plato-v1-Heretic-Uncensored-GGUF （モデルカード、2026-12-27公開）

## 相手の数字（カード記載）
- 26B版最小は UD-IQ4_XS 12.79GiB（16GB VRAM向け）。8GB向けファイルなし。
- Carved 13B（128→56 experts）は 8.24GiB・12GB GPU向け。Combined Coding 9/16（26B Heretic版 13/16、stock 12/16）。
  → expertsを削ると coding が目に見えて落ちる。君の「26Bフルを8GB完全常駐」は品質面でも筋が通る。

## 借りられるかもしれない部品: Toggle LoRA 2.94MiB
- `Gemma-4-26B-A4B-Plato-v1-Heretic-Toggle-LoRA.gguf`（Rank-3、`--lora-scaled`）は
  「ANY Gemma-4-26B-A4B GGUF」向けと明記。
- 仕組み: routed experts 3,840個には一切触れず（0/3,840 touched）、
  共有trunk側の Q8_0 `ffn_down` と SWA `attn_output` に能動キャンセルを注入。
  理由は、受動的な直交化だけだと safety routed experts の拒否が残るため（カードの説明）。
- 君の Signed-Q2_0 は `ffn_down_exps`（experts側）が主戦場。LoRAの対象（共有trunk）とは
  テンソルが別系統の可能性が高く、+約3MiBで uncensored toggle を後付けできるかもしれない。
  君自身の oblique abliteration を置き換える話ではなく、比較ベースライン／保険として価値がある。

## 未確認（断定しない）
- 君の量子化GGUFに実際に適用できるか（テンソル名・形状・llama.cppのLoRA適用経路）は未検証。
- ライセンス条件はカード取得範囲では確認できていない。使うなら要確認＋クレジット（smoothovalrock）。
- 拒否率・KL（カード: Heretic版 KL=0.0673、compliance 93.8%/96.9%）は相手の測定条件での値。

## 試すなら（君のGGUFができてから、bazziteで）
1. ベースGGUF単体 vs `--lora-scaled` 併用で、拒否プロンプト30件／無害30件。
2. KLDと coding 小セットで劣化を見る。VRAM増分（LoRA分のみのはず）と tok/s。
3. 効けば「8GB完全常駐＋2.94MiB toggleで無検閲切替」が売り文句になる。効かなければ自前abliterationの根拠になる。
