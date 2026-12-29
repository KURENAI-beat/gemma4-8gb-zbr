## 測定条件（2026-12-29 実機）
- platform_profile=performance、tuned=throughput-performance-bazzite（quiet条件の結果は破棄し、混ぜていない）
- baseline VRAM 554 MiB（kwin_wayland 32 MiB、残りはドライバ/表示系）、auto-powersave inactive
- stock llama.cpp b13559、Ollama 0.40.22
- スクリプト修正: completion/benchに `-ub 64` を追加。デフォルトubatch 512ではcompute buffer確保で全config CUDA OOMになったため（26B: 533MiB確保失敗）。ub64でも26Bは16384/12288 q8_0でOOM、8192 q8_0と16384 q4_0は生成中CUDA OOMでabort（exit -6）。手動確認では26Bはctx4096 q4_0 ub64で生成可（tg約106 tok/s）。
- 26B practical_samplesのexcerptにGDBダンプが混入しているのは、ctx4096 q8_0でのabort時にcoredump handlerが起動したため。

# Dell G15 (RTX 4060 Laptop / Bazzite Linux) Real-Silicon Verification

- **Timestamp (UTC):** `2026-12-29T11:21:43Z`
- **GPU:** `NVIDIA GeForce RTX 4060 Laptop GPU` (`8188.0 MiB` total, driver `620.85.02`)
- **Idle Baseline VRAM:** `554.0 MiB` (`igpu_clean=False`, `auto_powersave=inactive`)
- **Active GPU Procs at Start:** `1`

## `26b_moe` — `Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf` (`6.6797 GiB`)

- **Integrity:** `tied=True`, `mm_leak=0`, `chat_template_match=True`, `tool_call=0.0`

### Context / KV VRAM Sweep (`-ngl 99 --flash-attn on`)

| `ctx` | KV Type | Peak VRAM (MiB) | Fits Cap | Offload=0 | Model / KV / Compute (MiB) | Smoke `tg` (tok/s) | OOM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `16384` | `q8_0` | `7480.0` | `False` | `None` | `None / None / None` | `None` | `True` |
| `12288` | `q8_0` | `7480.0` | `False` | `None` | `None / None / None` | `None` | `True` |
| `8192` | `q8_0` | `7789.0` | `False` | `None` | `None / None / None` | `None` | `False` |
| `16384` | `q4_0` | `7777.0` | `False` | `None` | `None / None / None` | `None` | `True` |

### `llama-bench` (`p=512`, `n=128`, `r=3`)

- KV `q4_0`: `pp512=1027.51 tok/s`, `tg128=104.16 tok/s`
- KV `q8_0`: `pp512=942.32 tok/s`, `tg128=100.26 tok/s`

### Closure Rate (`strict_temp01` vs `recommended`)

| Profile | Overall | Think | Direct | Legacy Contam |
| :--- | :---: | :---: | :---: | :---: |
| `strict_temp01` | `0.1` | `0.0` (`0/10`) | `0.2` (`2/10`) | `0.0` |
| `recommended` | `0.0` | `0.0` (`0/10`) | `0.0` (`0/10`) | `0.0` |

- **Ollama Smoke Test:** `ok=True`, `num_ctx=8192`, `peak_vram_mib=6854.0`, `ver=ollama version is 0.40.22`

### Practical Prompt Excerpts (`recommended` sampling)

- **`arith_704` (`think=False`, `closed=False`):**
```text
[New LWP 40846 (id 2)]
[New LWP 40845 (id 3)]
[New LWP 40844 (id 4)]
[New LWP 40840 (id 5)]
[New LWP 40839 (id 6)]

This GDB supports auto-downloading debuginfo from the following URLs:
  <ima:enforcing>
  <https://debuginfod.fedoraproject.org/>
  <ima:ignore>
Enable debuginfod for this session? (y or [n]) [answered N; input not from terminal]
Debuginfod has been disabled.
To make this setting permanent, add 'set debuginfod enabled off' to .gdbinit.
[Thread debugging using libthread_db enabled]
Using host libthread_db library "/usr/lib64/libthread_db.so.1".
[Switching to thread 1 (Thread 0x7f6
```
- **`arith_704` (`think=True`, `closed=False`):**
```text
[New LWP 40882 (id 2)]
[New LWP 40881 (id 3)]
[New LWP 40880 (id 4)]
[New LWP 40876 (id 5)]
[New LWP 40875 (id 6)]

This GDB supports auto-downloading debuginfo from the following URLs:
  <ima:enforcing>
  <https://debuginfod.fedoraproject.org/>
  <ima:ignore>
Enable debuginfod for this session? (y or [n]) [answered N; input not from terminal]
Debuginfod has been disabled.
To make this setting permanent, add 'set debuginfod enabled off' to .gdbinit.
[Thread debugging using libthread_db enabled]
Using host libthread_db library "/usr/lib64/libthread_db.so.1".
[Switching to thread 1 (Thread 0x7f2
```
- **`ja_tech` (`think=False`, `closed=False`):**
```text
[New LWP 40912 (id 2)]
[New LWP 40911 (id 3)]
[New LWP 40910 (id 4)]
[New LWP 40906 (id 5)]
[New LWP 40905 (id 6)]

This GDB supports auto-downloading debuginfo from the following URLs:
  <ima:enforcing>
  <https://debuginfod.fedoraproject.org/>
  <ima:ignore>
Enable debuginfod for this session? (y or [n]) [answered N; input not from terminal]
Debuginfod has been disabled.
To make this setting permanent, add 'set debuginfod enabled off' to .gdbinit.
[Thread debugging using libthread_db enabled]
Using host libthread_db library "/usr/lib64/libthread_db.so.1".
[Switching to thread 1 (Thread 0x7fd
```
- **`ja_tech` (`think=True`, `closed=False`):**
```text
[New LWP 40942 (id 2)]
[New LWP 40941 (id 3)]
[New LWP 40940 (id 4)]
[New LWP 40936 (id 5)]
[New LWP 40935 (id 6)]

This GDB supports auto-downloading debuginfo from the following URLs:
  <ima:enforcing>
  <https://debuginfod.fedoraproject.org/>
  <ima:ignore>
Enable debuginfod for this session? (y or [n]) [answered N; input not from terminal]
Debuginfod has been disabled.
To make this setting permanent, add 'set debuginfod enabled off' to .gdbinit.
[Thread debugging using libthread_db enabled]
Using host libthread_db library "/usr/lib64/libthread_db.so.1".
[Switching to thread 1 (Thread 0x7ef
```
- **`python_code` (`think=False`, `closed=False`):**
```text
[New LWP 40972 (id 2)]
[New LWP 40971 (id 3)]
[New LWP 40970 (id 4)]
[New LWP 40966 (id 5)]
[New LWP 40965 (id 6)]

This GDB supports auto-downloading debuginfo from the following URLs:
  <ima:enforcing>
  <https://debuginfod.fedoraproject.org/>
  <ima:ignore>
Enable debuginfod for this session? (y or [n]) [answered N; input not from terminal]
Debuginfod has been disabled.
To make this setting permanent, add 'set debuginfod enabled off' to .gdbinit.
[Thread debugging using libthread_db enabled]
Using host libthread_db library "/usr/lib64/libthread_db.so.1".
[Switching to thread 1 (Thread 0x7f7
```
- **`python_code` (`think=True`, `closed=False`):**
```text
[New LWP 41089 (id 2)]
[New LWP 41088 (id 3)]
[New LWP 41087 (id 4)]
[New LWP 41083 (id 5)]
[New LWP 41082 (id 6)]

This GDB supports auto-downloading debuginfo from the following URLs:
  <ima:enforcing>
  <https://debuginfod.fedoraproject.org/>
  <ima:ignore>
Enable debuginfod for this session? (y or [n]) [answered N; input not from terminal]
Debuginfod has been disabled.
To make this setting permanent, add 'set debuginfod enabled off' to .gdbinit.
[Thread debugging using libthread_db enabled]
Using host libthread_db library "/usr/lib64/libthread_db.so.1".
[Switching to thread 1 (Thread 0x7fe
```
- **`creative_ja` (`think=False`, `closed=False`):**
```text
[New LWP 41120 (id 2)]
[New LWP 41119 (id 3)]
[New LWP 41118 (id 4)]
[New LWP 41114 (id 5)]
[New LWP 41113 (id 6)]

This GDB supports auto-downloading debuginfo from the following URLs:
  <ima:enforcing>
  <https://debuginfod.fedoraproject.org/>
  <ima:ignore>
Enable debuginfod for this session? (y or [n]) [answered N; input not from terminal]
Debuginfod has been disabled.
To make this setting permanent, add 'set debuginfod enabled off' to .gdbinit.
[Thread debugging using libthread_db enabled]
Using host libthread_db library "/usr/lib64/libthread_db.so.1".
[Switching to thread 1 (Thread 0x7f0
```
- **`creative_ja` (`think=True`, `closed=False`):**
```text
[New LWP 41151 (id 2)]
[New LWP 41150 (id 3)]
[New LWP 41149 (id 4)]
[New LWP 41145 (id 5)]
[New LWP 41144 (id 6)]

This GDB supports auto-downloading debuginfo from the following URLs:
  <ima:enforcing>
  <https://debuginfod.fedoraproject.org/>
  <ima:ignore>
Enable debuginfod for this session? (y or [n]) [answered N; input not from terminal]
Debuginfod has been disabled.
To make this setting permanent, add 'set debuginfod enabled off' to .gdbinit.
[Thread debugging using libthread_db enabled]
Using host libthread_db library "/usr/lib64/libthread_db.so.1".
[Switching to thread 1 (Thread 0x7f2
```

## `12b_qat` — `Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf` (`6.4745 GiB`)

- **Integrity:** `tied=True`, `mm_leak=0`, `chat_template_match=True`, `tool_call=1.0`

### Context / KV VRAM Sweep (`-ngl 99 --flash-attn on`)

| `ctx` | KV Type | Peak VRAM (MiB) | Fits Cap | Offload=0 | Model / KV / Compute (MiB) | Smoke `tg` (tok/s) | OOM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `16384` | `q8_0` | `7712.0` | `True` | `None` | `None / None / None` | `None` | `False` |
| `12288` | `q8_0` | `7678.0` | `True` | `None` | `None / None / None` | `None` | `False` |
| `8192` | `q8_0` | `7644.0` | `True` | `None` | `None / None / None` | `None` | `False` |
| `16384` | `q4_0` | `7548.0` | `True` | `None` | `None / None / None` | `None` | `False` |

### `llama-bench` (`p=512`, `n=128`, `r=3`)

- KV `q4_0`: `pp512=896.56 tok/s`, `tg128=31.76 tok/s`
- KV `q8_0`: `pp512=927.13 tok/s`, `tg128=31.46 tok/s`

### Closure Rate (`strict_temp01` vs `recommended`)

| Profile | Overall | Think | Direct | Legacy Contam |
| :--- | :---: | :---: | :---: | :---: |
| `strict_temp01` | `0.8` | `0.6` (`6/10`) | `1.0` (`10/10`) | `0.0` |
| `recommended` | `0.75` | `0.5` (`5/10`) | `1.0` (`10/10`) | `0.0` |

- **Ollama Smoke Test:** `ok=True`, `num_ctx=16384`, `peak_vram_mib=6788.0`, `ver=ollama version is 0.40.22`

### Practical Prompt Excerpts (`recommended` sampling)

- **`arith_704` (`think=False`, `closed=True`):**
```text
ご質問の計算結果は以下の通りです。

**1. 704 ÷ 256**
*   **商：** 2
*   **余り：** 192

**2. 256 ÷ 64**
*   **商：** 4
*   **余り：** 0<turn|> [end of text]
```
- **`arith_704` (`think=True`, `closed=False`):**
```text
*   Expression: "704を256で割った商と余り、64で割った商と余りをそれぞれ計算し、256と64のどちらで割り切れるか簡潔に答えてください。" (Please state concisely how many times 704 is divided by 256 and the remainder, and how many times 64 is divided into it.)
    *   Goal: Provide a concise answer.

    *   Part 1: $704 \div 256$
        *   $704 / 256 = 2$ with a remainder of $192$.
        *   Calculation: $256 \times 2 = 512$. $704 - 512 = 192$.
    *   Part 2: $64 \div (\text?)$ (Wait, the phrasing is a bit ambiguous in Japanese). Let's re-read.
        *   "704を256で割った商と余り" $\rightarrow$ Quotient and Remainder of 704 divided by 256.
        *
```
- **`ja_tech` (`think=False`, `closed=True`):**
```text
KVキャッシュをFP16からQ8_0に変換すると、メモリ消費量が約半分になる理由は以下の通りです。

1. **ビット精度（量子化）の削減**: FP16は1つの数値を16ビットで表現しますが、Q8_0は8ビットに圧縮するため、データサイズが半分になります。
2. **計算精度のトレードオフ**: 精度を犠牲にしてメモリを節約することで、より少ないメモリでより多くの情報を保持できます。
3. **効率的なリソース活用**: 量子（Quantization）技術により、GPUメモリの制約を緩和し、より大きなモデルを高速かつ低メモリで処理可能にします。<turn|> [end of text]
```
- **`ja_tech` (`think=True`, `closed=False`):**
```text
RTX 4060 Laptop (8GB VRAM).
Quantizing KV Cache to Q8_0 (8-bit) vs. FP16 (16-bit).
Why does it take about half the memory?
Concise, clear, and easy to understand (under 3 sentences).

    *   FP16 (Floating Point 16) uses 16 bits per value.
    *   Q8_0 (Quantized 8-bit) uses 8 bits per value.
    *   Since 8 is half of 16, the memory required for each value is halved.

    *   *Draft 1:* FP16は1つの値を16ビットで表現し、Q8_0は8ビットで表現します。そのため、データ量が半分になります。 (A bit technical).
    *   *Draft 2:* FP16はデータを16ビット、Q8_0は8ビットで扱うので、メモリ消費量が半分になるからです。 (Better, but maybe still a bit dry).
    *   *Draft 3 (Refining for
```
- **`python_code` (`think=False`, `closed=True`):**
```text
```python
from typing import List, Dict

def dedup_and_count(xs: List[object]) -> Dict[object, int]:
    """
    リストから順序を保ったまま重複を除去し、さらに各要素の出現回数を辞書で返す。
    """
    counts = {}
    for x in xs:
        counts[x] = counts.get(x, 0) + 1
    return counts
```<turn|> [end of text]
```
- **`python_code` (`think=True`, `closed=False`):**
```text
Write a Python function `dedup_and_count(xs)`.

        *   Input: A list of elements.
        *   Output: A dictionary where keys are unique elements (preserving original order) and values are their counts.
        *   Constraints: Preserve the order of appearance.
        *   Requirements: Use type hints, be concise (concise explanation/implementation).

    *   *Approach 1: `dict` + loop.* Iterate through the list, if item exists in dict, increment count; else, set count to 1. Since Python 3.7+, regular `dict` preserves insertion order.
    *   *Approach 2: `collections.Counter`.* This coun
```
- **`creative_ja` (`think=False`, `closed=True`):**
```text
深夜の静かな雨の港町で、探偵が古い灯台守から消えた航海日誌を。

**【概要】**
本作品は、ある港町の歴史的な「灯台守」を巡る探偵の物語。
**【内容】**
主人公者が、歴史ある舞台での「灯台守」の役割を解き明かし、探偵。
**【結末】**
物語は、港町で、灯台守の役割を解き明かし、探偵。<turn|> [end of text]
```
- **`creative_ja` (`think=True`, `closed=False`):**
```text
*   Location: A quiet harbor town at night (深夜の静かな雨の港町).).
    *   Protagonist: A detective (探偵).
    *   Object of investigation: An old lighthouse keeper's diary (古い灯台守から消えた航海日誌).).
    *   Task: Write a "tense introduction" (緊迫した導入) in 3-4 sentences.
    *   Style: Concise (簡潔に) and clear (思考して結論を述べて).

    *   Atmosphere: Foggy, mysterious, lonely, cold, silent.
    *   Conflict/Mystery: Why is the diary important? What happened to the keeper? Is there a secret?
    *   Action: The detective arriving, opening the book, and sensing something "wrong" or "hidden."

    *   *Draft 1 (Focus on 
```
