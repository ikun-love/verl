# ロールアウト補正 (Rollout Correction)

**著者:** [Yingru Li](https://richardli.xyz/)

最終更新日: 2025/10/30.

---

> **📖 ドキュメントの構成**
> - **本ドキュメント** - 実用的な使用ガイド: 設定、プリセット、トラブルシューティング
> - **[数学的定式化](rollout_corr_math.md)** - 理論的基礎、導出、アルゴリズムの詳細
>
> 実装についてはここから開始し、理論と設計の根拠については数学ドキュメントを参照してください。

---

本ドキュメントは、`verl` におけるロールアウト補正 (Rollout Correction) の実装について包括的な概要を提供します。

**名称に関する注意点**: この機能は、Importance Sampling (IS) 重み付け、Rejection Sampling (RS)、および拒否 (Veto) 機構といった完全な機能性を反映するために「ロールアウト補正」と呼ばれています。内部変数 `rollout_is_weights` は、IS 重み付けのコンポーネントを具体的に指すため、その名前を保持します。

### BibTeX 引用

```bibtex
@misc{liu-li-2025,
  title = {When Speed Kills Stability: Demystifying RL Collapse from the Training-Inference Mismatch},
  url = {https://yingru.notion.site/When-Speed-Kills-Stability-Demystifying-RL-Collapse-from-the-Training-Inference-Mismatch-271211a558b7808d8b12d403fd15edda},
  author = {Jiacai Liu and Yingru Li and Yuqian Fu and Jiawei Wang and Qian Liu and Yu Shen},
  year = {2025},
  month = sep,
}
```

## 概要

ロールアウト補正は、強化学習 (RL) トレーニングにおける**一般的なオフポリシー問題**に対処するための統一されたフレームワークを提供します。データ収集の分布がトレーニングの分布と異なるあらゆるシナリオが、これらの手法から恩恵を受けることができます。

**一般的なオフポリシー・シナリオ:**

1. **ポリシーの不一致 (Policy Mismatch)** (実装の違い)
   - 異なる精度: FP8 対 FP16 対 BF16 対 FP32
   - 異なるバックエンド: vLLM 対 SGLang 対 FSDP 対 Megatron
   - 同一の重みであっても異なる実装

2. **時間的遅延 (Temporal Lag)** (モデルの陳腐化)
   - ロールアウトが古いチェックポイントを使用している間にトレーニングが進行する
   - パラメータが古くなった非同期ロールアウトワーカー
   - 分散/非同期 RL システムで一般的

3. **リプレイバッファ (Replay Buffers)**
   - 過去の時点の軌跡で学習する
   - 異なるポリシーバージョンからの経験再生
   - データ拡張またはリサンプリング戦略

4. **オフポリシー・アルゴリズム (Off-Policy Algorithms)**
   - エキスパートデモンストレーションからの行動模倣 (Behavioral Cloning)
   - DAPO (補助ポリシーからのデータ)
   - 異なるポリシーからの軌跡を使用するあらゆるアルゴリズム

5. **データ品質フィルタリング (Data Quality Filtering)**
   - 収集データの重み付け変更またはフィルタリング
   - 分布シフトが変更された嗜好学習 (Preference Learning)
   - 分布シフトを伴うカリキュラム学習

これらのオフポリシーのギャップは、トレーニングの不安定性やポリシーの崩壊 (Policy Collapse) を引き起こす可能性があります。ロールアウト補正は、データ収集とトレーニング間のあらゆる分布シフトを補正するために、Importance Sampling (IS) 重み付けと Rejection Sampling (RS) を使用します。

**一般的な実装ミスに関する重要な注意点:**

多くの LLM-RL 実装では、ロールアウトポリシー $\pi_{\text{rollout}}$ がトレーニング参照ポリシー $\pi_{\text{old}}$ と異なる場合（精度やバックエンドの違いにより LLM-RL では典型的）、**実際のロールアウトポリシー $\pi_{\text{rollout}}$ を無視し**、$\pi_{\text{old}}$ がビヘイビアポリシーであると誤って仮定して PPO を適用しています。

これは**PPO の欠点ではありません** ― PPO 自体は数学的に正しいです。問題は、ナイーブな実装において $\pi_{\text{old}} = \pi_{\text{rollout}}$ であるという誤った仮定です。

この RL トレーニング崩壊につながる重大な実装ミスは、ブログ記事 ["When Speed Kills Stability: Demystifying RL Collapse from the Training-Inference Mismatch"](https://yingru.notion.site/When-Speed-Kills-Stability-Demystifying-RL-Collapse-from-the-Training-Inference-Mismatch-271211a558b7808d8b12d403fd15edda) で特定され、このロールアウト補正フレームワークの開発を動機付けました。

**数学的に正しいアプローチ:**
- **分離モード (Decoupled mode)**: 3 つのポリシー ($\pi_{\text{rollout}}, \pi_{\text{old}}, \pi_{\theta}$)。$\pi_{\text{rollout}}$ から $\pi_{\text{old}}$ への IS 補正を使用。
- **バイパスモード (Bypass mode)**: 2 つのポリシー ($\pi_{\text{rollout}} = \pi_{\text{old}}, \pi_{\theta}$)。PPO アンカーとして実際のロールアウトポリシーを使用。
- **バイパス + 方策勾配モード (Bypass + Policy Gradient mode)**: 2 つのポリシー ($\pi_{\text{rollout}}, \pi_{\theta}$)。IS/RS 補正を使用し、PPO クリッピングは使用しない。

詳細は [数学的定式化](rollout_corr_math.md#38-common-implementation-mistake) を参照してください。

### 設計の重要な原則：IS 重みと Rejection Sampling の分離

実装は、次の 2 つの直交するメカニズムを明確に分離しています。

1. **IS 重み** (`rollout_is_weights`): 勾配補正のための連続的な重み付け
   - ポリシー比率: $\pi_{\text{old}}/\pi_{\text{rollout}}$ (分離モード) または $\pi_{\theta}/\pi_{\text{rollout}}$ (バイパスモード)
   - **安全境界 (Safety-bounded)**: オーバーフローを防ぐため $[\exp(-20), \exp(20)] \approx [2\text{e-}9, 5\text{e}8]$ にクランプされます
     * トークンレベル: トークンごとの比率に境界を設定
     * シーケンスレベル: 比率の積を境界設定（全トークンにブロードキャスト）
   - **打ち切り (Truncated)**: `.clamp(max=rollout_is_threshold)` によって上限がクランプされます (TIS: Truncated Importance Sampling)
   - **パディングでゼロ化**: `response_mask` と乗算され、パディング位置をゼロにします
   - 勾配の重み付けに使用されます (分散削減)

2. **Rejection Sampling** (`modified_response_mask`): 外れ値除外のためのバイナリフィルタリング
   - バイナリマスクを作成: 1 = 保持、0 = 拒否
   - IS 比率が $[\text{lower\_threshold}, \text{upper\_threshold}]$ の範囲外のトークン/シーケンスを拒否
   - **拒否機構 (Veto mechanism)**: 壊滅的なトークンを含むシーケンスを独立して拒否
   - 拒否されたサンプルがトレーニングから除外されるように `response_mask` を変更
   - 損失集計に使用されます（拒否されたサンプルは勾配計算や分母から除外されます）

この分離により、以下が保証されます。
- ✅ IS 重みは連続的な重み付けを提供します（分散を削減）
- ✅ Rejection Sampling は厳密なフィルタリングを提供します（極端な外れ値を削除）
- ✅ 両方のメカニズムは独立して、または組み合わせて有効にできます
- ✅ 正しい損失正規化（拒否されたサンプルはすべての計算から除外されます）
- ✅ すべてのケースで安全境界が数値オーバーフローを防ぎます

## クイックスタート：検証済みプリセットの使用

**NEW**: 一般的なシナリオ向けに、検証済みのプリセットを備えた型付き設定が利用可能になりました。これらのプリセットは、さまざまなモデルとトレーニングシナリオで数万 GPU 時間にわたって検証されています。

### Python API

```python
from verl.trainer.config.algorithm import RolloutCorrectionConfig

# トークンレベル IS を備えた分離モード
config = RolloutCorrectionConfig.decoupled_token_is()

# シーケンスレベル IS を備えた分離モード
config = RolloutCorrectionConfig.decoupled_seq_is()

# シーケンスレベル IS + rejection sampling を備えた分離モード
config = RolloutCorrectionConfig.decoupled_seq_is_rs()

# 幾何学的 RS + 拒否 (最大の外れ値感度) を備えた分離モード
config = RolloutCorrectionConfig.decoupled_geo_rs()

# パフォーマンスモード: バイパス付き PPO
config = RolloutCorrectionConfig.ppo_is_bypass()

# 高度: IS のみを使用した純粋な方策勾配
config = RolloutCorrectionConfig.pg_is()

# 高度: rejection sampling を使用した純粋な方策勾配 (バイパス + 純粋 + 幾何学的 RS)
config = RolloutCorrectionConfig.pg_rs()

# メトリクスのみ（補正なし）
config = RolloutCorrectionConfig.disabled()
```

### YAML 設定 (高度)

高度なカスタマイズまたは YAML ベースの設定の場合:

```yaml
algorithm:
  rollout_correction:
    rollout_is: token                      # IS 重み: "token", "sequence", または null
    rollout_is_threshold: 2.0              # IS 重みの上限しきい値
    rollout_is_batch_normalize: false      # IS 重みを平均=1.0 にバッチ正規化するかどうか
    rollout_rs: null                       # Rejection sampling: "token", "sequence", "geometric", または null
    rollout_rs_threshold: null             # RS 上限しきい値 (有効な場合は必須)
    rollout_rs_threshold_lower: null       # RS 下限しきい値 (null の場合は自動的に逆数)
    rollout_token_veto_threshold: null     # トークンごとの拒否しきい値 (null = 無効)
    bypass_mode: false  # old_log_prob 計算をスキップ
    use_policy_gradient: false     # 方策勾配損失を使用 (PPO 損失ではなく)

# 必須: log prob 計算を有効にする
actor_rollout_ref:
  rollout:
    calculate_log_probs: true
```

## ファイル構成

### **コア実装**

- `verl/trainer/ppo/rollout_corr_helper.py` - `compute_rollout_correction_and_rejection_mask()` および `compute_offpolicy_metrics()` を含む
- `verl/trainer/ppo/core_algos.py` - PPO と純粋な IS モード (`compute_policy_loss_with_rollout_correction()`) へのロールアウト補正の統合
- `verl/trainer/ppo/ray_trainer.py` - バイパスモードの実装 (`old_log_prob` 計算をスキップ)
- `verl/workers/actor/dp_actor.py` - モード選択ロジックとメトリクス収集

### **設定ファイル**

- `verl/trainer/config/algorithm.py` - `AlgoConfig` 内のロールアウト補正パラメータ
- `verl/workers/config/actor.py` - `ActorConfig` 内のロールアウト補正パラメータ
- `verl/trainer/config/actor/actor.yaml` - ロールアウト補正設定セクション
- `verl/trainer/config/ppo_trainer.yaml` - ロールアウト補正を含むアルゴリズム設定

### **ドキュメンテーション**

- `docs/examples/config.rst` - 設定パラメータの説明

### **サンプルスクリプト**

- `recipe/dapo/run_dapo_qwen2.5_32b_rollout_corr.sh` - ロールアウト補正を使用した DAPO の例
- `examples/rollout_correction/run_with_rollout_corr.sh` - 基本的な例

### **テスト**

- `tests/trainer/ppo/test_rollout_corr.py` - IS/RS メカニズムの単体テスト
- `tests/trainer/ppo/test_rollout_corr_integration.py` - 統合テスト

## 設定パラメータ

すべてのパラメータは `algorithm.rollout_correction` の下にあります。

### `rollout_is` (str または null)
Importance Sampling 重みの集約レベル:
- `null` = IS 重みは計算されない (メトリクスのみモード)
- `"token"`: トークンごとの IS 重み
  - **分離モード**: $\rho_t = \pi_{\text{old}}(t) / \pi_{\text{rollout}}(t)$
  - **バイパス/純粋 IS モード**: $\rho_t = \pi_{\theta}(t) / \pi_{\text{rollout}}(t)$
  - トークンごとに独立して切り捨てられます
  - 一般的なしきい値: 1.5 - 5.0
- `"sequence"`: シーケンスごとの重み $\rho_{\text{seq}} = \prod_t \rho_t$
  - シーケンス全体にわたる乗算集約
  - 一般的なしきい値: 2.0 - 10.0

すべての IS 重みは安全境界として $[\exp(-20), \exp(20)] \approx [2\text{e-}9, 5\text{e}8]$ に制限されます。

### `rollout_is_threshold` (float)
IS 重みの切り捨ての上限しきい値。デフォルト: `2.0`
- `.clamp(max=rollout_is_threshold)` により IS 重みを切り捨てます (TIS: Truncated Importance Sampling)
- 分散削減のために IS 重みに適用されます
- Rejection Sampling（`rollout_rs` パラメータによって制御）とは別です

### `rollout_rs` (str または null)
Rejection Sampling の集約レベル:
- `null` = Rejection Sampling なし
- `"token"`: 外れ値の比率を持つ個々のトークンを拒否
- `"sequence"`: 外れ値の比率を持つシーケンス全体を拒否
- `"geometric"`: 拒否のための幾何平均集約
  - 一般的なしきい値: 1.0002 - 1.001

### `rollout_rs_threshold` (float または null)
Rejection Sampling の上限しきい値。デフォルト: `null`
- `rollout_rs` が有効な場合は**必須**（明示的に設定する必要があります）
- しきい値を超える比率を持つトークン/シーケンスはマスクされます

### `rollout_rs_threshold_lower` (float または null)
Rejection Sampling の下限しきい値。デフォルト: `null`
- `null` の場合、上限しきい値の逆数 (1/上限) を使用します
- しきい値未満の比率を持つトークン/シーケンスはマスクされます

### `rollout_token_veto_threshold` (float または null)
壊滅的な外れ値に対するトークンごとの拒否 (Veto)。デフォルト: `null`
- **安全境界適用前の**クランプされていないトークンごとの比率をチェックします
- **いずれかの**トークンの比率がしきい値未満の場合、シーケンス全体が拒否されます
- `rollout_is` および `rollout_rs` の設定とは独立しています
- 有効な場合の一般的な値: `1e-4` から `1e-6`
- 例: `1e-4` は比率が 10,000 倍小さいトークンを検出します

### `rollout_is_batch_normalize` (bool)
IS 重みにバッチ正規化を適用するかどうか。デフォルト: `False`
- `True`: 各バッチ内で IS 重みを平均=1.0 に正規化します
  - **トークンレベル IS**: すべてのトークン重みにわたって正規化
  - **シーケンスレベル IS**: シーケンスの平均（シーケンスごとに 1 つの重み）に基づいて正規化
- `False`: 生の（切り詰められた）IS 重みを使用します
- バッチあたりの平均重みを 1.0 にすることで分散を減らします
- 切り捨てのセマンティクスを維持するために、切り捨て**後**に適用されます
- Rejection Sampling には影響しません

## フレームワークの理解：コンポーネントと組み合わせ

ロールアウト補正フレームワークは、柔軟に組み合わせることができる**直交するコンポーネント**から構築されています。これらのコンポーネントを理解することで、シナリオに合った設定を選択するのに役立ちます。

### 主要コンポーネント

1. **動作モード**（セクション: [動作モード](#operation-modes)）
   - **分離 (Decoupled)**: 3 つのポリシー ($\pi_{\text{rollout}}, \pi_{\text{old}}, \pi_{\theta}$) と、$\pi_{\text{old}}$ の別個の計算
   - **バイパス (Bypass)**: 2 つのポリシー ($\pi_{\text{rollout}} = \pi_{\text{old}}, \pi_{\theta}$)、$\pi_{\text{old}}$ の計算をスキップ

2. **損失関数**
   - **PPO**: クリッピング付き（標準的な RL トレーニング）
   - **純粋 IS (Pure IS)**: 方策勾配のみ（クリッピングなし）

3. **IS/RS の集約レベル**
   - **トークン (Token)**: トークンごとの IS 重み付け/拒否
   - **シーケンス (Sequence)**: シーケンスレベルの IS 重み付け/拒否
   - **幾何平均 (Geometric)**: 拒否のみに使用

4. **安全メカニズム**
   - **Veto (拒否)**: 壊滅的なトークンを含むシーケンスを拒否

詳細は [数学的定式化](rollout_corr_math.md#3-algorithmic-components-and-combinations) を参照してください。

---

## プリセット設定ガイド

このセクションでは、検証済みのプリセットの選択と使用に関する詳細なガイダンスを提供します。各プリセットは、一般的なシナリオに合わせて最適化されたコンポーネントの特定の組み合わせです。

### プリセットの理解

#### 利用可能なプリセットメソッド

| プリセットメソッド | モード | IS レベル | RS レベル | 特徴 |
|-------------------|--------|-------------|-------------|------------|
| `decoupled_token_is()` | 分離 | トークン | - | トークンごとの IS 重み |
| `decoupled_seq_is()` | 分離 | シーケンス | - | シーケンスレベルの IS 重み |
| `decoupled_seq_is_rs()` | 分離 | シーケンス | シーケンス | シーケンス IS + シーケンス RS |
| `decoupled_geo_rs()` | 分離 | - | 幾何平均 + Veto | 幾何平均 RS + Veto、IS 重みなし |
| `ppo_is_bypass()` | バイパス | - | - | バイパスモード、old_log_prob の計算をスキップ |
| `pg_rs()` | バイパス | - | 幾何平均 + Veto | RS を使用した方策勾配（IS 重みなし） |
| `pg_is()` | バイパス | シーケンス | - | IS を使用した方策勾配 |
| `disabled()` | - | - | - | メトリクスのみ、補正なし |

**注:** すべてのプリセットは PPO 損失を使用します。`pg_is()` および `pg_rs()` は方策勾配を使用します（両方とも `use_policy_gradient=True` が必要）。

#### その他サポートされている組み合わせ（手動設定が必要）

**プリセットメソッドとして公開されていないその他のサポートされている組み合わせ:**
- トークン IS + トークン RS: トークンレベルの IS 重み + トークンレベルの RS マスク
- 純粋トークン RS: IS 重みなしのトークンレベル RS のみ
- 純粋シーケンス RS: IS 重みなしのシーケンスレベル RS のみ

手動設定の詳細については、[以下の追加の便利な設定](#additional-useful-configurations-not-exposed-as-presets) を参照してください。

**主要な特性:**
- あらゆる集約レベル（トークン/シーケンス/幾何平均）は、分離モードまたはバイパスモードのいずれでも機能します
- すべての組み合わせが実装によって完全にサポートされています
- Rejection Sampling は IS 重み付けとは独立しています
- 純粋 RS (`pg_rs`) は、`use_policy_gradient=True` のバイパス + 幾何平均 RS を使用します（IS 重みなし）

---

### 1. トークンレベル Importance Sampling を備えた分離モード (`decoupled_token_is`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_token_is(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: トークンレベル
- **RS**: なし (別途追加可能)

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: token
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: false  # 分離モード
```

**特性:**
- トークンごとに独立した切り捨て
- シーケンスレベルよりも分散が低い（比率の積が個別に制限されるため）
- 一般的なしきい値: 1.5 - 5.0

**理論:** [rollout_corr_math.md §3.3.1](rollout_corr_math.md#331-token-level-aggregation) を参照

---

### 2. シーケンスレベル Importance Sampling を備えた分離モード (`decoupled_seq_is`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_seq_is(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: シーケンスレベル
- **RS**: なし (別途追加可能)

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: sequence
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: false  # 分離モード
```

**特性:**
- シーケンス全体にわたる乗算集約
- トークンレベルよりも外れ値に敏感
- 一般的なしきい値: 2.0 - 10.0 (トークンレベルよりも高い)

**理論:** [rollout_corr_math.md §3.3.2](rollout_corr_math.md#332-sequence-level-aggregation) を参照

---

### 3. シーケンスレベル IS + Rejection Sampling を備えた分離モード (`decoupled_seq_is_rs`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_seq_is_rs(is_threshold=2.0, rs_threshold=2.0)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: シーケンスレベル
- **RS**: シーケンスレベルの拒否

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: sequence
    rollout_is_threshold: 2.0
    rollout_rs: sequence
    rollout_rs_threshold: 2.0
    rollout_rs_threshold_lower: 0.5  # しきい値の逆数
    bypass_mode: false  # 分離モード
```

**特性:**
- 二重メカニズム: IS 重み付け + 拒否フィルタリング
- より低い実効サンプルサイズ（外れ値を拒否するため）
- 重度のオフポリシーギャップ向け

**理論:** [rollout_corr_math.md §3.4](rollout_corr_math.md#34-rejection-sampling-rs) を参照

---

### 4. 幾何学的 Rejection Sampling を備えた分離モード (`decoupled_geo_rs`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_geo_rs(rs_threshold=1.001, veto_threshold=1e-4)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: なし (純粋な拒否)
- **RS**: 幾何平均レベルの拒否
- **Veto**: 有効

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: null
    rollout_rs: geometric
    rollout_rs_threshold: 1.001
    rollout_rs_threshold_lower: 0.999
    rollout_token_veto_threshold: 1e-4
    bypass_mode: false  # 分離モード
```

**特性:**
- IS 重みなし（純粋な拒否）
- 算術積よりも敏感な幾何平均集約
- 一般的なしきい値: 1.0001 - 1.001 (シーケンス/トークンレベルよりも厳しい)
- トークンごとの比率の平均逸脱に基づいてシーケンスを拒否

**なぜしきい値が厳しいのか？** 幾何平均は非常に敏感です。各トークン比率が 1.01 の場合（100 トークン）:
- 積: $1.01^{100} \approx 2.7$
- 幾何平均: $1.01$

しきい値 1.001 は、平均トークンごとの逸脱が 0.1% を超えるシーケンスを拒否します。

**理論:** [rollout_corr_math.md §3.3.3](rollout_corr_math.md#333-geometric-aggregation) を参照

---

### 5. バイパスモード付き PPO (`ppo_is_bypass`)

**設定:**
```python
config = RolloutCorrectionConfig.ppo_is_bypass(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: バイパス (2 ポリシー: $\pi_{\text{rollout}} = \pi_{\text{old}}, \pi_{\theta}$)
- **損失**: クリッピング付き PPO
- **IS 集約**: 不要（$\pi_{\text{old}} = \pi_{\text{rollout}}$ のため）
- **RS**: なし

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: token  # メトリクス用のプレースホルダー
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: true  # バイパスモード
    use_policy_gradient: false
```

**特性:**
- `actor.compute_log_prob()` フォワードパスをスキップ
- PPO は $\pi_{\text{rollout}}$ に対してクリッピングします（ビヘイビアポリシー）
- $\pi_{\text{old}} = \pi_{\text{rollout}}$ と設定します（2 ポリシー設定）
- 近接ポリシーとビヘイビアポリシーを分離しません

**設定要件:**
- `actor_rollout_ref.rollout.calculate_log_probs: true` を設定する必要があります

**理論:** [rollout_corr_math.md §3.1.2](rollout_corr_math.md#312-bypass-mode-two-policies) を参照

---

### 6. IS 付き方策勾配 (`pg_is`)

**設定:**
```python
config = RolloutCorrectionConfig.pg_is(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: バイパス (2 ポリシー: $\pi_{\text{rollout}}, \pi_{\theta}$)
- **損失**: 純粋 IS（方策勾配のみ、PPO クリッピングなし）
- **IS 集約**: シーケンスレベル
- **RS**: なし

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: sequence
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: true  # 必須
    use_policy_gradient: true  # 方策勾配損失を使用 (PPO クリッピングなし)
```

**特性:**
- 方策勾配損失（PPO クリッピングなし）
- 単一のフォワードパス（old_log_prob 計算をスキップ）
- 損失関数内でオンザフライで IS 重みが計算されます

**理論:** [rollout_corr_math.md §3.2.2](rollout_corr_math.md#322-pure-is-loss-policy-gradient) を参照

---

### 7. Rejection Sampling 付き方策勾配 (`pg_rs`)

**設定:**
```python
config = RolloutCorrectionConfig.pg_rs(
    rs_threshold=1.001,
    veto_threshold=1e-4
)
```

**コンポーネント:**
- **動作モード**: バイパス (2 ポリシー: $\pi_{\text{rollout}}, \pi_{\theta}$)
- **損失**: 純粋な方策勾配（`use_policy_gradient=True` による PPO クリッピングなし）
- **IS 集約**: なし
- **RS**: 幾何平均レベルの拒否
- **Veto**: 有効

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: null
    rollout_rs: geometric
    rollout_rs_threshold: 1.001
    rollout_rs_threshold_lower: 0.999
    rollout_token_veto_threshold: 1e-4
    bypass_mode: true
    use_policy_gradient: true
```

**特性:**
- 純粋な幾何平均 RS（IS 重みなし、拒否のみ）
- `actor.compute_log_prob()` フォワードパスをスキップ（バイパスモード）
- Veto 機構が有効
- 一般的なしきい値: 1.0001 - 1.001（シーケンス/トークンレベルよりも厳しい）

**理論:** [§3.1.2 (Bypass)](rollout_corr_math.md#312-bypass-mode-two-policies) + [§3.3.3 (Geometric)](rollout_corr_math.md#333-geometric-aggregation)

---

## 追加の便利な設定（プリセットとして公開されていないもの）

これらの設定は**完全にサポートされています**が、利便性のためのプリセットメソッドはまだありません。

### 1. トークン IS + トークン RS (`token_is_rs`)
トークンレベルの IS 重みとトークンレベルの RS マスク。

**Python:**
```python
config = RolloutCorrectionConfig(
    rollout_is="token",
    rollout_is_threshold=2.0,
    rollout_rs="token",
    rollout_rs_threshold=2.0,
)
```

**特性:** トークンごとの IS 重み付け + トークンごとの RS マスク。

### 2. 純粋トークン RS (`token_rs`)
IS 重みなしのトークンレベル RS のみ。

**Python:**
```python
config = RolloutCorrectionConfig(
    rollout_is=None,
    rollout_rs="token",
    rollout_rs_threshold=2.0,
)
```

**特性:** トークンレベル RS マスク。IS 重み付けなし。

### 3. 純粋シーケンス RS (`seq_rs`)
IS 重みなしのシーケンスレベル RS のみ。

**Python:**
```python
config = RolloutCorrectionConfig(
    rollout_is=None,
    rollout_rs="sequence",
    rollout_rs_threshold=2.0,
)
```

**特性:** シーケンスレベル RS マスク。IS 重み付けなし。

---

### 概要：IS 重みの処理方法

IS 重み (`rollout_is_weights`) は、固定された処理パイプラインを経由します。

**ステージ 1: 安全境界 (オーバーフロー防止)**
- トークンレベル: $\exp(\text{clamp}(\log\_ratio, -20, 20))$ 各トークン $\rightarrow$ 各トークンを $[2\text{e-}9, 5\text{e}8]$ に制限
- シーケンスレベル: $\exp(\text{clamp}(\sum(\log\_ratio), -20, 20))$ $\rightarrow$ 積を $[2\text{e-}9, 5\text{e}8]$ に制限、全トークンにブロードキャスト

**ステージ 2: 打ち切り (分散削減)**
- `.clamp(max=rollout_is_threshold)` $\rightarrow$ 上限しきい値で重みをキャップします (TIS: Truncated Importance Sampling)
- 下限の切り捨てはありません（小さい重みに対してはバイアスなしを維持）

**ステージ 3: パディングゼロ化 (集約の補正)**
- `weights * response_mask` $\rightarrow$ パディング位置をゼロにします

**ステージ 4: オプションのバッチ正規化**
- `rollout_is_batch_normalize=True` の場合: バッチ内で IS 重みを平均=1.0 に正規化します
  - トークンレベル IS: すべてのトークン重みにわたって正規化
  - シーケンスレベル IS: シーケンス平均に基づいて正規化（シーケンスごとに 1 つの重み）
- `False`: 生の（切り詰められた）IS 重みを使用します
- 切り捨てのセマンティクスを維持するために、切り捨て**後**に適用されます

**Rejection Sampling (分離したメカニズム)**

Rejection Sampling は `response_mask` を変更します（重みではなく）、`compute_rollout_rejection_mask()` 経由で処理されます。
- 安全に境界設定された比率を独立して計算します
- バイナリマスクを作成: $[\text{lower\_threshold}, \text{upper\_threshold}]$ の範囲外のトークン/シーケンス $\rightarrow 0$（拒否）
- Veto: **クランプされていないトークンごとの比率**をチェックし、壊滅的なトークンを含むシーケンスを拒否します
- 損失集約には修正されたマスクが使用されます（拒否されたサンプルはトレーニングから除外されます）

## 動作モード (<a name="operation-modes"></a>)

フレームワークは、$\pi_{\text{old}}$ の計算方法に関して**2 つの動作モード**を提供し、これらを異なる損失関数と組み合わせることができます。

### 動作モードと設定

| 設定 | `bypass_mode` | `use_policy_gradient` | 動作モード | 損失関数 | 説明 |
|:---|:---|:---|:---|:---|:---|
| **分離** | `false` | `false` | 分離 | PPO | `actor.compute_log_prob()` を通じて `old_log_prob` を別途計算します |
| **バイパス** | `true` | `false` | バイパス | PPO | `old_log_prob = rollout_log_prob` と設定し、PPO はロールアウトポリシーに対してクリップします |
| **バイパス + PG** | `true` | `true` | バイパス | 方策勾配 | バイパスモード、方策勾配損失を使用（PPO クリッピングなし） |

### 動作モードの詳細

#### 分離モード (3 つのポリシー)

**ポリシー設定:**
- $\pi_{\text{rollout}}$: ビヘイビアポリシー（データ収集）
- $\pi_{\text{old}}$: 近似ポリシー（トレーニングエポック開始時に `actor.compute_log_prob()` 経由で計算）
- $\pi_{\theta}$: 更新中の現在のポリシー

**設定:** `bypass_mode = false`

**特性:**
- ✅ バッチサイズ不変性を達成
- ✅ Drfit 1 (rollout→old) と Drift 2 (old→current) の両方を個別に補正
- ✅ 効率的な古いデータの利用
- ❌ 追加のフォワードパスが必要 (`actor.compute_log_prob()`)

**理論:** [rollout_corr_math.md §3.1.1](rollout_corr_math.md#311-decoupled-mode-three-policies) を参照

#### バイパスモード (2 つのポリシー)

**ポリシー設定:**
- $\pi_{\text{rollout}}$: ビヘイビアポリシー（データ収集）
- $\pi_{\text{old}} = \pi_{\text{rollout}}$: 近似ポリシーがビヘイビアポリシーと等しい
- $\pi_{\theta}$: 更新中の現在のポリシー

**設定:** `bypass_mode = true`

**特性:**
- ✅ `actor.compute_log_prob()` 呼び出しをスキップ（高速化）
- ✅ IS/RS 経由でのオフポリシー補正に対応（IS/RS 付き方策勾配を使用する場合）
- ✅ 3 つではなく 2 つのポリシーを使用 ($\pi_{\text{rollout}} = \pi_{\text{old}}$)
- ⚠️ 近似ポリシーとビヘイビアポリシーを分離しない（分離モードとは異なる）

**理論:** [rollout_corr_math.md §3.1.2](rollout_corr_math.md#312-bypass-mode-two-policies) を参照

---

### IS/RS 集約レベル (動作モードとは独立)

集約レベルは、動作モードに関係なく**独立して**選択できます。あらゆる集約レベルが、分離モードまたはバイパスモードのいずれでも機能します。

| `rollout_is` | `rollout_rs` | 動作 |
|--------------|--------------|----------|
| `null` | `null` | **無効**: 計算なし、メトリクスなし、拒否なし |
| `null` | `"token"`, `"sequence"`, または `"geometric"` | **拒否のみ**: 重み補正なし、RS あり |
| `"token"` または `"sequence"` | `null` | **IS 重みのみ**: 重み補正有効、RS なし |
| `"token"` または `"sequence"` | `"token"`, `"sequence"`, または `"geometric"` | **完全な補正**: 重み補正と RS の両方が有効 |

### 主要な知見

- ✅ あらゆる IS/RS 集約レベル（トークン/シーケンス/幾何平均）は、分離モードまたはバイパスモードの**いずれでも**使用できます
- ✅ **RS のみ**を使用できます（`rollout_is=null, rollout_rs="token"`）
- ✅ **IS 重みのみ**を使用できます（`rollout_is="token", rollout_rs=null`）
- ✅ **両方**を組み合わせて使用できます（`rollout_is="token", rollout_rs="token"`）
- ✅ **メトリクスのみを監視**できます（両方を `null` に設定し、`rollout_log_probs` を提供する）

**Veto 拒否**（`rollout_token_veto_threshold` 経由で有効化）は、IS および RS の設定とは**独立して**適用されます。

**理論:** [rollout_corr_math.md §3.3](rollout_corr_math.md#33-isrs-aggregation-levels) を参照して、集約レベルの詳細を確認してください。

---

## プリセット設定ガイド

このセクションでは、検証済みのプリセットの選択と使用に関する詳細なガイダンスを提供します。各プリセットは、一般的なシナリオに合わせて最適化されたコンポーネントの特定の組み合わせです。

### プリセットの理解

#### 利用可能なプリセットメソッド

| プリセットメソッド | モード | IS レベル | RS レベル | 特徴 |
|-------------------|--------|-------------|-------------|------------|
| `decoupled_token_is()` | 分離 | トークン | - | トークンごとの IS 重み |
| `decoupled_seq_is()` | 分離 | シーケンス | - | シーケンスレベルの IS 重み |
| `decoupled_seq_is_rs()` | 分離 | シーケンス | シーケンス | シーケンス IS + シーケンス RS |
| `decoupled_geo_rs()` | 分離 | - | 幾何平均 + Veto | 幾何平均 RS + Veto、IS 重みなし |
| `ppo_is_bypass()` | バイパス | - | - | バイパスモード、old_log_prob の計算をスキップ |
| `pg_rs()` | バイパス | - | 幾何平均 + Veto | RS を使用した方策勾配（IS 重みなし） |
| `pg_is()` | バイパス | シーケンス | - | IS を使用した方策勾配 |
| `disabled()` | - | - | - | メトリクスのみ、補正なし |

**注:** すべてのプリセットは PPO 損失を使用します。`pg_is()` および `pg_rs()` は方策勾配を使用します（両方とも `use_policy_gradient=True` が必要）。

#### その他サポートされている組み合わせ（手動設定が必要）

**その他のサポートされている組み合わせ:**
- トークン IS + トークン RS: トークンレベルの IS 重み + トークンレベルの RS マスク
- 純粋トークン RS: IS 重みなしのトークンレベル RS のみ
- 純粋シーケンス RS: IS 重みなしのシーケンスレベル RS のみ

詳細は[手動設定の例](#additional-useful-configurations-not-exposed-as-presets)を参照してください。

**主要な特性:**
- あらゆる集約レベル（トークン/シーケンス/幾何平均）は、分離モードまたはバイパスモードのいずれでも機能します
- すべての組み合わせが実装によって完全にサポートされています
- Rejection Sampling は IS 重み付けとは独立しています
- 純粋 RS (`pg_rs`) は、`use_policy_gradient=True` のバイパス + 幾何平均 RS を使用します（IS 重みなし）

---

### 1. トークンレベル Importance Sampling を備えた分離モード (`decoupled_token_is`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_token_is(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: トークンレベル
- **RS**: なし (別途追加可能)

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: token
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: false  # 分離モード
```

**特性:**
- トークンごとに独立した切り捨て
- シーケンスレベルよりも分散が低い（比率の積が個別に制限されるため）
- 一般的なしきい値: 1.5 - 5.0

**理論:** [rollout_corr_math.md §3.3.1](rollout_corr_math.md#331-token-level-aggregation) を参照

---

### 2. シーケンスレベル Importance Sampling を備えた分離モード (`decoupled_seq_is`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_seq_is(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: シーケンスレベル
- **RS**: なし (別途追加可能)

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: sequence
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: false  # 分離モード
```

**特性:**
- シーケンス全体にわたる乗算集約
- トークンレベルよりも外れ値に敏感
- 一般的なしきい値: 2.0 - 10.0 (トークンレベルよりも高い)

**理論:** [rollout_corr_math.md §3.3.2](rollout_corr_math.md#332-sequence-level-aggregation) を参照

---

### 3. シーケンスレベル IS + Rejection Sampling を備えた分離モード (`decoupled_seq_is_rs`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_seq_is_rs(is_threshold=2.0, rs_threshold=2.0)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: シーケンスレベル
- **RS**: シーケンスレベルの拒否

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: sequence
    rollout_is_threshold: 2.0
    rollout_rs: sequence
    rollout_rs_threshold: 2.0
    rollout_rs_threshold_lower: 0.5  # しきい値の逆数
    bypass_mode: false  # 分離モード
```

**特性:**
- 二重メカニズム: IS 重み付け + 拒否フィルタリング
- より低い実効サンプルサイズ（外れ値を拒否するため）
- 重度のオフポリシーギャップ向け

**理論:** [rollout_corr_math.md §3.4](rollout_corr_math.md#34-rejection-sampling-rs) を参照

---

### 4. 幾何学的 Rejection Sampling を備えた分離モード (`decoupled_geo_rs`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_geo_rs(rs_threshold=1.001, veto_threshold=1e-4)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: なし (純粋な拒否)
- **RS**: 幾何平均レベルの拒否
- **Veto**: 有効

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: null
    rollout_rs: geometric
    rollout_rs_threshold: 1.001
    rollout_rs_threshold_lower: 0.999
    rollout_token_veto_threshold: 1e-4
    bypass_mode: false  # 分離モード
```

**特性:**
- IS 重みなし（純粋な拒否）
- 算術積よりも敏感な幾何平均集約
- 一般的なしきい値: 1.0001 - 1.001 (シーケンス/トークンレベルよりも厳しい)
- トークンごとの比率の平均逸脱に基づいてシーケンスを拒否

**なぜしきい値が厳しいのか？** 幾何平均は非常に敏感です。各トークン比率が 1.01 の場合（100 トークン）:
- 積: $1.01^{100} \approx 2.7$
- 幾何平均: $1.01$

しきい値 1.001 は、平均トークンごとの逸脱が 0.1% を超えるシーケンスを拒否します。

**理論:** [rollout_corr_math.md §3.3.3](rollout_corr_math.md#333-geometric-aggregation) を参照

---

### 5. バイパスモード付き PPO (`ppo_is_bypass`)

**設定:**
```python
config = RolloutCorrectionConfig.ppo_is_bypass(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: バイパス (2 ポリシー: $\pi_{\text{rollout}} = \pi_{\text{old}}, \pi_{\theta}$)
- **損失**: クリッピング付き PPO
- **IS 集約**: 不要（$\pi_{\text{old}} = \pi_{\text{rollout}}$ のため）
- **RS**: なし

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: token  # メトリクス用のプレースホルダー
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: true  # バイパスモード
    use_policy_gradient: false
```

**特性:**
- `actor.compute_log_prob()` フォワードパスをスキップ
- PPO は $\pi_{\text{rollout}}$ に対してクリッピングします（ビヘイビアポリシー）
- $\pi_{\text{old}} = \pi_{\text{rollout}}$ と設定します（2 ポリシー設定）
- 近似ポリシーとビヘイビアポリシーを分離しません

**設定要件:**
- `actor_rollout_ref.rollout.calculate_log_probs: true` を設定する必要があります

**理論:** [rollout_corr_math.md §3.1.2](rollout_corr_math.md#312-bypass-mode-two-policies) を参照

---

### 6. IS 付き方策勾配 (`pg_is`)

**設定:**
```python
config = RolloutCorrectionConfig.pg_is(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: バイパス (2 ポリシー: $\pi_{\text{rollout}}, \pi_{\theta}$)
- **損失**: 純粋 IS（方策勾配のみ、PPO クリッピングなし）
- **IS 集約**: シーケンスレベル
- **RS**: なし

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: sequence
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: true  # 必須
    use_policy_gradient: true  # 方策勾配損失を使用 (PPO クリッピングなし)
```

**特性:**
- 方策勾配損失（PPO クリッピングなし）
- 単一のフォワードパス（old_log_prob 計算をスキップ）
- 損失関数内でオンザフライで IS 重みが計算されます

**理論:** [rollout_corr_math.md §3.2.2](rollout_corr_math.md#322-pure-is-loss-policy-gradient) を参照

---

### 7. Rejection Sampling 付き方策勾配 (`pg_rs`)

**設定:**
```python
config = RolloutCorrectionConfig.pg_rs(
    rs_threshold=1.001,
    veto_threshold=1e-4
)
```

**コンポーネント:**
- **動作モード**: バイパス (2 ポリシー: $\pi_{\text{rollout}}, \pi_{\theta}$)
- **損失**: 純粋な方策勾配（`use_policy_gradient=True` による PPO クリッピングなし）
- **IS 集約**: なし
- **RS**: 幾何平均レベルの拒否
- **Veto**: 有効

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: null
    rollout_rs: geometric
    rollout_rs_threshold: 1.001
    rollout_rs_threshold_lower: 0.999
    rollout_token_veto_threshold: 1e-4
    bypass_mode: true
    use_policy_gradient: true
```

**特性:**
- 純粋な幾何平均 RS（IS 重みなし、拒否のみ）
- `actor.compute_log_prob()` フォワードパスをスキップ（バイパスモード）
- Veto 機構が有効
- 一般的なしきい値: 1.0001 - 1.001（シーケンス/トークンレベルよりも厳しい）

**理論:** [§3.1.2 (Bypass)](rollout_corr_math.md#312-bypass-mode-two-policies) + [§3.3.3 (Geometric)](rollout_corr_math.md#333-geometric-aggregation)

---

## 追加の便利な設定（プリセットとして公開されていないもの）<a name="additional-useful-configurations-not-exposed-as-presets"></a>

これらの設定は**完全にサポートされています**が、利便性のためのプリセットメソッドはまだありません。

### 1. トークン IS + トークン RS (`token_is_rs`)
トークンレベルの IS 重みとトークンレベルの RS マスク。

**Python:**
```python
config = RolloutCorrectionConfig(
    rollout_is="token",
    rollout_is_threshold=2.0,
    rollout_rs="token",
    rollout_rs_threshold=2.0,
)
```

**特性:** トークンごとの IS 重み付け + トークンごとの RS マスク。

### 2. 純粋トークン RS (`token_rs`)
IS 重みなしのトークンレベル RS のみ。

**Python:**
```python
config = RolloutCorrectionConfig(
    rollout_is=None,
    rollout_rs="token",
    rollout_rs_threshold=2.0,
)
```

**特性:** トークンレベル RS マスク。IS 重み付けなし。

### 3. 純粋シーケンス RS (`seq_rs`)
IS 重みなしのシーケンスレベル RS のみ。

**Python:**
```python
config = RolloutCorrectionConfig(
    rollout_is=None,
    rollout_rs="sequence",
    rollout_rs_threshold=2.0,
)
```

**特性:** シーケンスレベル RS マスク。IS 重み付けなし。

---

### 概要：IS 重みの処理方法

IS 重み (`rollout_is_weights`) は、固定された処理パイプラインを経由します。

**ステージ 1: 安全境界 (オーバーフロー防止)**
- トークンレベル: $\exp(\text{clamp}(\log\_ratio, -20, 20))$ 各トークン $\rightarrow$ 各トークンを $[2\text{e-}9, 5\text{e}8]$ に制限
- シーケンスレベル: $\exp(\text{clamp}(\sum(\log\_ratio), -20, 20))$ $\rightarrow$ 積を $[2\text{e-}9, 5\text{e}8]$ に制限、全トークンにブロードキャスト

**ステージ 2: 打ち切り (分散削減)**
- `.clamp(max=rollout_is_threshold)` $\rightarrow$ 上限しきい値で重みをキャップします (TIS: Truncated Importance Sampling)
- 下限の切り捨てはありません（小さい重みに対してはバイアスなしを維持）

**ステージ 3: パディングゼロ化 (集約の補正)**
- `weights * response_mask` $\rightarrow$ パディング位置をゼロにします

**ステージ 4: オプションのバッチ正規化**
- `rollout_is_batch_normalize=True` の場合: 各バッチ内で IS 重みを平均=1.0 に正規化します
  - トークンレベル IS: すべてのトークン重みにわたって正規化
  - シーケンスレベル IS: シーケンス平均に基づいて正規化（シーケンスごとに 1 つの重み）
- `False`: 生の（切り詰められた）IS 重みを使用します
- 切り捨てのセマンティクスを維持するために、切り捨て**後**に適用されます

**Rejection Sampling (分離したメカニズム)**

Rejection Sampling は `response_mask` を変更します（重みではなく）、`compute_rollout_rejection_mask()` 経由で処理されます。
- 安全に境界設定された比率を独立して計算します
- バイナリマスクを作成: $[\text{lower\_threshold}, \text{upper\_threshold}]$ の範囲外のトークン/シーケンス $\rightarrow 0$（拒否）
- Veto: **クランプされていないトークンごとの比率**をチェックし、壊滅的なトークンを含むシーケンスを拒否します
- 損失集約には修正されたマスクが使用されます（拒否されたサンプルはすべての計算から除外されます）

## 動作モード

フレームワークは**2 つの動作モード**を提供し、これらを異なる損失関数と組み合わせることができます。

### 動作モードと設定

| 設定 | `bypass_mode` | `use_policy_gradient` | 動作モード | 損失関数 | 説明|
|:---|:---|:---|:---|:---|:---|
| **分離** | `false` | `false` | 分離 | PPO | `actor.compute_log_prob()` を通じて `old_log_prob` を別途計算します |
| **バイパス** | `true` | `false` | バイパス | PPO | `old_log_prob = rollout_log_prob` と設定し、PPO はロールアウトポリシーに対してクリップします |
| **バイパス + PG** | `true` | `true` | バイパス | 方策勾配 | バイパスモード、方策勾配損失を使用（PPO クリッピングなし） |

### 動作モードの詳細

#### 分離モード (3 つのポリシー)

**ポリシー設定:**
- $\pi_{\text{rollout}}$: ビヘイビアポリシー（データ収集）
- $\pi_{\text{old}}$: 近似ポリシー（トレーニングエポック開始時に `actor.compute_log_prob()` 経由で計算）
- $\pi_{\theta}$: 更新中の現在のポリシー

**設定:** `bypass_mode = false`

**特性:**
- ✅ バッチサイズ不変性を達成
- ✅ Drift 1 (rollout→old) と Drift 2 (old→current) の両方を個別に補正
- ✅ 効率的な古いデータの利用
- ❌ 追加のフォワードパスが必要 (`actor.compute_log_prob()`)

**理論:** [rollout_corr_math.md §3.1.1](rollout_corr_math.md#311-decoupled-mode-three-policies) を参照

#### バイパスモード (2 つのポリシー)

**ポリシー設定:**
- $\pi_{\text{rollout}}$: ビヘイビアポリシー（データ収集）
- $\pi_{\text{old}} = \pi_{\text{rollout}}$: 近似ポリシーがビヘイビアポリシーと等しい
- $\pi_{\theta}$: 更新中の現在のポリシー

**設定:** `bypass_mode = true`

**特性:**
- ✅ `actor.compute_log_prob()` 呼び出しをスキップ（高速化）
- ✅ IS/RS 経由でのオフポリシー補正に対応（IS/RS 付き方策勾配を使用する場合）
- ✅ 3 つではなく 2 つのポリシーを使用 ($\pi_{\text{rollout}} = \pi_{\text{old}}$)
- ⚠️ 近似ポリシーとビヘイビアポリシーを分離しません（分離モードとは異なる）

**理論:** [rollout_corr_math.md §3.1.2](rollout_corr_math.md#312-bypass-mode-two-policies) を参照

---

### IS/RS 集約レベル (動作モードとは独立)

集約レベルは、動作モードに関係なく**独立して**選択できます。あらゆる集約レベルが、分離モードまたはバイパスモードのいずれでも機能します。

| `rollout_is` | `rollout_rs` | 動作 |
|--------------|--------------|----------|
| `null` | `null` | **無効**: 計算なし、メトリクスなし、拒否なし |
| `null` | `"token"`, `"sequence"`, または `"geometric"` | **拒否のみ**: メトリクスを計算、重み補正なし、RS あり |
| `"token"` または `"sequence"` | `null` | **IS 重みのみ**: 重み補正有効、RS なし |
| `"token"` または `"sequence"` | `"token"`, `"sequence"`, または `"geometric"` | **完全な補正**: 重み補正と RS の両方が有効 |

### 主要な知見

- ✅ あらゆる IS/RS 集約レベル（トークン/シーケンス/幾何平均）は、分離モードまたはバイパスモードの**いずれでも**使用できます
- ✅ **RS のみ**を使用できます（`rollout_is=null, rollout_rs="token"`）
- ✅ **IS 重みのみ**を使用できます（`rollout_is="token", rollout_rs=null`）
- ✅ **両方**を組み合わせて使用できます（`rollout_is="token", rollout_rs="token"`）
- ✅ **メトリクスのみを監視**できます（両方を `null` に設定し、`rollout_log_probs` を提供する）

**Veto 拒否**（`rollout_token_veto_threshold` 経由で有効化）は、IS および RS の設定とは**独立して**適用されます。

**理論:** [rollout_corr_math.md §3.3](rollout_corr_math.md#33-isrs-aggregation-levels) を参照して、集約レベルの詳細を確認してください。

---

## プリセット設定ガイド

このセクションでは、検証済みのプリセットの選択と使用に関する詳細なガイダンスを提供します。各プリセットは、一般的なシナリオに合わせて最適化されたコンポーネントの特定の組み合わせです。

### プリセットの理解

#### 利用可能なプリセットメソッド

| プリセットメソッド | モード | IS レベル | RS レベル | 特徴 |
|-------------------|--------|-------------|-------------|------------|
| `decoupled_token_is()` | 分離 | トークン | - | トークンごとの IS 重み |
| `decoupled_seq_is()` | 分離 | シーケンス | - | シーケンスレベルの IS 重み |
| `decoupled_seq_is_rs()` | 分離 | シーケンス | シーケンス | シーケンス IS + シーケンス RS |
| `decoupled_geo_rs()` | 分離 | - | 幾何平均 + Veto | 幾何平均 RS + Veto、IS 重みなし |
| `ppo_is_bypass()` | バイパス | - | - | バイパスモード、old_log_prob の計算をスキップ |
| `pg_rs()` | バイパス | - | 幾何平均 + Veto | RS を使用した方策勾配（IS 重みなし） |
| `pg_is()` | バイパス | シーケンス | - | IS を使用した方策勾配 |
| `disabled()` | - | - | - | メトリクスのみ、補正なし |

**注:** すべてのプリセットは PPO 損失を使用します。`pg_is()` および `pg_rs()` は方策勾配を使用します（両方とも `use_policy_gradient=True` が必要）。

#### その他サポートされている組み合わせ（手動設定が必要）

**その他のサポートされている組み合わせ:**
- トークン IS + トークン RS: トークンレベルの IS 重み + トークンレベルの RS マスク
- 純粋トークン RS: IS 重みなしのトークンレベル RS のみ
- 純粋シーケンス RS: IS 重みなしのシーケンスレベル RS のみ

詳細は[手動設定の例](#additional-useful-configurations-not-exposed-as-presets)を参照してください。

**主要な特性:**
- あらゆる集約レベル（トークン/シーケンス/幾何平均）は、分離モードまたはバイパスモードのいずれでも機能します
- すべての組み合わせが実装によって完全にサポートされています
- Rejection Sampling は IS 重み付けとは独立しています
- 純粋 RS (`pg_rs`) は、`use_policy_gradient=True` のバイパス + 幾何平均 RS を使用します（IS 重みなし）

---

### 1. トークンレベル Importance Sampling を備えた分離モード (`decoupled_token_is`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_token_is(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: トークンレベル
- **RS**: なし (別途追加可能)

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: token
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: false  # 分離モード
```

**特性:**
- トークンごとに独立した切り捨て
- シーケンスレベルよりも分散が低い（比率の積が個別に制限されるため）
- 一般的なしきい値: 1.5 - 5.0

**理論:** [rollout_corr_math.md §3.3.1](rollout_corr_math.md#331-token-level-aggregation) を参照

---

### 2. シーケンスレベル Importance Sampling を備えた分離モード (`decoupled_seq_is`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_seq_is(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: シーケンスレベル
- **RS**: なし (別途追加可能)

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: sequence
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: false  # 分離モード
```

**特性:**
- シーケンス全体にわたる乗算集約
- トークンレベルよりも外れ値に敏感
- 一般的なしきい値: 2.0 - 10.0 (トークンレベルよりも高い)

**理論:** [rollout_corr_math.md §3.3.2](rollout_corr_math.md#332-sequence-level-aggregation) を参照

---

### 3. シーケンスレベル IS + Rejection Sampling を備えた分離モード (`decoupled_seq_is_rs`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_seq_is_rs(is_threshold=2.0, rs_threshold=2.0)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: シーケンスレベル
- **RS**: シーケンスレベルの拒否

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: sequence
    rollout_is_threshold: 2.0
    rollout_rs: sequence
    rollout_rs_threshold: 2.0
    rollout_rs_threshold_lower: 0.5  # しきい値の逆数
    bypass_mode: false  # 分離モード
```

**特性:**
- 二重メカニズム: IS 重み付け + 拒否フィルタリング
- より低い実効サンプルサイズ（外れ値を拒否するため）
- 重度のオフポリシーギャップ向け

**理論:** [rollout_corr_math.md §3.4](rollout_corr_math.md#34-rejection-sampling-rs) を参照

---

### 4. 幾何学的 Rejection Sampling を備えた分離モード (`decoupled_geo_rs`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_geo_rs(rs_threshold=1.001, veto_threshold=1e-4)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: なし (純粋な拒否)
- **RS**: 幾何平均レベルの拒否
- **Veto**: 有効

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: null
    rollout_rs: geometric
    rollout_rs_threshold: 1.001
    rollout_rs_threshold_lower: 0.999
    rollout_token_veto_threshold: 1e-4
    bypass_mode: false  # 分離モード
```

**特性:**
- IS 重みなし（純粋な拒否）
- 算術積よりも敏感な幾何平均集約
- 一般的なしきい値: 1.0001 - 1.001 (シーケンス/トークンレベルよりも厳しい)
- トークンごとの比率の平均逸脱に基づいてシーケンスを拒否

**なぜしきい値が厳しいのか？** 幾何平均は非常に敏感です。各トークン比率が 1.01 の場合（100 トークン）:
- 積: $1.01^{100} \approx 2.7$
- 幾何平均: $1.01$

しきい値 1.001 は、平均トークンごとの逸脱が 0.1% を超えるシーケンスを拒否します。

**理論:** [rollout_corr_math.md §3.3.3](rollout_corr_math.md#333-geometric-aggregation) を参照

---

### 5. バイパスモード付き PPO (`ppo_is_bypass`)

**設定:**
```python
config = RolloutCorrectionConfig.ppo_is_bypass(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: バイパス (2 ポリシー: $\pi_{\text{rollout}} = \pi_{\text{old}}, \pi_{\theta}$)
- **損失**: クリッピング付き PPO
- **IS 集約**: 不要（$\pi_{\text{old}} = \pi_{\text{rollout}}$ のため）
- **RS**: なし

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: token  # メトリクス用のプレースホルダー
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: true  # バイパスモード
    use_policy_gradient: false
```

**特性:**
- `actor.compute_log_prob()` フォワードパスをスキップ
- PPO は $\pi_{\text{rollout}}$ に対してクリッピングします（ビヘイビアポリシー）
- $\pi_{\text{old}} = \pi_{\text{rollout}}$ と設定します（2 ポリシー設定）
- 近似ポリシーとビヘイビアポリシーを分離しません

**設定要件:**
- `actor_rollout_ref.rollout.calculate_log_probs: true` を設定する必要があります

**理論:** [rollout_corr_math.md §3.1.2](rollout_corr_math.md#312-bypass-mode-two-policies) を参照

---

### 6. IS 付き方策勾配 (`pg_is`)

**設定:**
```python
config = RolloutCorrectionConfig.pg_is(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: バイパス (2 ポリシー: $\pi_{\text{rollout}}, \pi_{\theta}$)
- **損失**: 純粋 IS（方策勾配のみ、PPO クリッピングなし）
- **IS 集約**: シーケンスレベル
- **RS**: なし

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: sequence
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: true  # 必須
    use_policy_gradient: true  # 方策勾配損失を使用 (PPO クリッピングなし)
```

**特性:**
- 方策勾配損失（PPO クリッピングなし）
- 単一のフォワードパス（old_log_prob 計算をスキップ）
- 損失関数内でオンザフライで IS 重みが計算されます

**理論:** [rollout_corr_math.md §3.2.2](rollout_corr_math.md#322-pure-is-loss-policy-gradient) を参照

---

### 7. Rejection Sampling 付き方策勾配 (`pg_rs`)

**設定:**
```python
config = RolloutCorrectionConfig.pg_rs(
    rs_threshold=1.001,
    veto_threshold=1e-4
)
```

**コンポーネント:**
- **動作モード**: バイパス (2 ポリシー: $\pi_{\text{rollout}}, \pi_{\theta}$)
- **損失**: 純粋な方策勾配（`use_policy_gradient=True` による PPO クリッピングなし）
- **IS 集約**: なし
- **RS**: 幾何平均レベルの拒否
- **Veto**: 有効

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: null
    rollout_rs: geometric
    rollout_rs_threshold: 1.001
    rollout_rs_threshold_lower: 0.999
    rollout_token_veto_threshold: 1e-4
    bypass_mode: true
    use_policy_gradient: true
```

**特性:**
- 純粋な幾何平均 RS（IS 重みなし、拒否のみ）
- `actor.compute_log_prob()` フォワードパスをスキップ（バイパスモード）
- Veto 機構が有効
- 一般的なしきい値: 1.0001 - 1.001（シーケンス/トークンレベルよりも厳しい）

**理論:** [§3.1.2 (Bypass)](rollout_corr_math.md#312-bypass-mode-two-policies) + [§3.3.3 (Geometric)](rollout_corr_math.md#333-geometric-aggregation)

---

## 追加の便利な設定（プリセットとして公開されていないもの）<a name="additional-useful-configurations-not-exposed-as-presets"></a>

これらの設定は**完全にサポートされています**が、利便性のためのプリセットメソッドはまだありません。

### 1. トークン IS + トークン RS (`token_is_rs`)
トークンレベルの IS 重みとトークンレベルの RS マスク。

**Python:**
```python
config = RolloutCorrectionConfig(
    rollout_is="token",
    rollout_is_threshold=2.0,
    rollout_rs="token",
    rollout_rs_threshold=2.0,
)
```

**特性:** トークンごとの IS 重み付け + トークンごとの RS マスク。

### 2. 純粋トークン RS (`token_rs`)
IS 重みなしのトークンレベル RS のみ。

**Python:**
```python
config = RolloutCorrectionConfig(
    rollout_is=None,
    rollout_rs="token",
    rollout_rs_threshold=2.0,
)
```

**特性:** トークンレベル RS マスク。IS 重み付けなし。

### 3. 純粋シーケンス RS (`seq_rs`)
IS 重みなしのシーケンスレベル RS のみ。

**Python:**
```python
config = RolloutCorrectionConfig(
    rollout_is=None,
    rollout_rs="sequence",
    rollout_rs_threshold=2.0,
)
```

**特性:** シーケンスレベル RS マスク。IS 重み付けなし。

---

### 概要：IS 重みの処理方法

IS 重み (`rollout_is_weights`) は、固定された処理パイプラインを経由します。

**ステージ 1: 安全境界 (オーバーフロー防止)**
- トークンレベル: $\exp(\text{clamp}(\log\_ratio, -20, 20))$ 各トークン $\rightarrow$ 各トークンを $[2\text{e-}9, 5\text{e}8]$ に制限
- シーケンスレベル: $\exp(\text{clamp}(\sum(\log\_ratio), -20, 20))$ $\rightarrow$ 積を $[2\text{e-}9, 5\text{e}8]$ に制限、全トークンにブロードキャスト

**ステージ 2: 打ち切り (分散削減)**
- `.clamp(max=rollout_is_threshold)` $\rightarrow$ 上限しきい値で重みをキャップします (TIS: Truncated Importance Sampling)
- 下限の切り捨てはありません（小さい重みに対してはバイアスなしを維持）

**ステージ 3: パディングゼロ化 (集約の補正)**
- `weights * response_mask` $\rightarrow$ パディング位置をゼロにします

**ステージ 4: オプションのバッチ正規化**
- `rollout_is_batch_normalize=True` の場合: 各バッチ内で IS 重みを平均=1.0 に正規化します
  - トークンレベル IS: すべてのトークン重みにわたって正規化
  - シーケンスレベル IS: シーケンス平均に基づいて正規化（シーケンスごとに 1 つの重み）
- `False`: 生の（切り詰められた）IS 重みを使用します
- 切り捨てのセマンティクスを維持するために、切り捨て**後**に適用されます

**Rejection Sampling (分離したメカニズム)**

Rejection Sampling は `response_mask` を変更します（重みではなく）、`compute_rollout_rejection_mask()` 経由で処理されます。
- 安全に境界設定された比率を独立して計算します
- バイナリマスクを作成: $[\text{lower\_threshold}, \text{upper\_threshold}]$ の範囲外のトークン/シーケンス $\rightarrow 0$（拒否）
- Veto: **クランプされていないトークンごとの比率**をチェックし、壊滅的なトークンを含むシーケンスを拒否します
- 損失集約には修正されたマスクが使用されます（拒否されたサンプルはすべての計算から除外されます）

## 動作モード

フレームワークは**2 つの動作モード**を提供し、これらを異なる損失関数と組み合わせることができます。

### 動作モードと設定

| 設定 | `bypass_mode` | `use_policy_gradient` | 動作モード | 損失関数 | 説明|
|:---|:---|:---|:---|:---|:---|
| **分離** | `false` | `false` | 分離 | PPO | `actor.compute_log_prob()` を通じて `old_log_prob` を別途計算します |
| **バイパス** | `true` | `false` | バイパス | PPO | `old_log_prob = rollout_log_prob` と設定し、PPO はロールアウトポリシーに対してクリップします |
| **バイパス + PG** | `true` | `true` | バイパス | 方策勾配 | バイパスモード、方策勾配損失を使用（PPO クリッピングなし） |

### 動作モードの詳細

#### 分離モード (3 つのポリシー)

**ポリシー設定:**
- $\pi_{\text{rollout}}$: ビヘイビアポリシー（データ収集）
- $\pi_{\text{old}}$: 近似ポリシー（トレーニングエポック開始時に `actor.compute_log_prob()` 経由で計算）
- $\pi_{\theta}$: 更新中の現在のポリシー

**設定:** `bypass_mode = false`

**特性:**
- ✅ バッチサイズ不変性を達成
- ✅ Drift 1 (rollout→old) と Drift 2 (old→current) の両方を個別に補正
- ✅ 効率的な古いデータの利用
- ❌ 追加のフォワードパスが必要 (`actor.compute_log_prob()`)

**理論:** [rollout_corr_math.md §3.1.1](rollout_corr_math.md#311-decoupled-mode-three-policies) を参照

#### バイパスモード (2 つのポリシー)

**ポリシー設定:**
- $\pi_{\text{rollout}}$: ビヘイビアポリシー（データ収集）
- $\pi_{\text{old}} = \pi_{\text{rollout}}$: 近似ポリシーがビヘイビアポリシーと等しい
- $\pi_{\theta}$: 更新中の現在のポリシー

**設定:** `bypass_mode = true`

**特性:**
- ✅ `actor.compute_log_prob()` 呼び出しをスキップ（高速化）
- ✅ IS/RS 経由でのオフポリシー補正に対応（IS/RS 付き方策勾配を使用する場合）
- ✅ 3 つではなく 2 つのポリシーを使用 ($\pi_{\text{rollout}} = \pi_{\text{old}}$)
- ⚠️ 近似ポリシーとビヘイビアポリシーを分離しません（分離モードとは異なる）

**理論:** [rollout_corr_math.md §3.1.2](rollout_corr_math.md#312-bypass-mode-two-policies) を参照

---

### IS/RS 集約レベル (動作モードとは独立)

集約レベルは、動作モードに関係なく**独立して**選択できます。あらゆる集約レベルが、分離モードまたはバイパスモードのいずれでも機能します。

| `rollout_is` | `rollout_rs` | 動作 |
|--------------|--------------|----------|
| `null` | `null` | **無効**: 計算なし、メトリクスなし、拒否なし |
| `null` | `"token"`, `"sequence"`, または `"geometric"` | **拒否のみ**: メトリクスを計算、重み補正なし、RS あり |
| `"token"` または `"sequence"` | `null` | **IS 重みのみ**: 重み補正有効、RS なし |
| `"token"` または `"sequence"` | `"token"`, `"sequence"`, または `"geometric"` | **完全な補正**: 重み補正と RS の両方が有効 |

### 主要な知見

- ✅ あらゆる IS/RS 集約レベル（トークン/シーケンス/幾何平均）は、分離モードまたはバイパスモードの**いずれでも**使用できます
- ✅ **RS のみ**を使用できます（`rollout_is=null, rollout_rs="token"`）
- ✅ **IS 重みのみ**を使用できます（`rollout_is="token", rollout_rs=null`）
- ✅ **両方**を組み合わせて使用できます（`rollout_is="token", rollout_rs="token"`）
- ✅ **メトリクスのみを監視**できます（両方を `null` に設定し、`rollout_log_probs` を提供する）

**Veto 拒否**（`rollout_token_veto_threshold` 経由で有効化）は、IS および RS の設定とは**独立して**適用されます。

**理論:** [rollout_corr_math.md §3.3](rollout_corr_math.md#33-isrs-aggregation-levels) を参照して、集約レベルの詳細を確認してください。

---

## プリセット設定ガイド

このセクションでは、検証済みのプリセットの選択と使用に関する詳細なガイダンスを提供します。各プリセットは、一般的なシナリオに合わせて最適化されたコンポーネントの特定の組み合わせです。

### プリセットの理解

#### 利用可能なプリセットメソッド

| プリセットメソッド | モード | IS レベル | RS レベル | 特徴 |
|-------------------|--------|-------------|-------------|------------|
| `decoupled_token_is()` | 分離 | トークン | - | トークンごとの IS 重み |
| `decoupled_seq_is()` | 分離 | シーケンス | - | シーケンスレベルの IS 重み |
| `decoupled_seq_is_rs()` | 分離 | シーケンス | シーケンス | シーケンス IS + シーケンス RS |
| `decoupled_geo_rs()` | 分離 | - | 幾何平均 + Veto | 幾何平均 RS + Veto、IS 重みなし |
| `ppo_is_bypass()` | バイパス | - | - | バイパスモード、old_log_prob の計算をスキップ |
| `pg_rs()` | バイパス | - | 幾何平均 + Veto | RS を使用した方策勾配（IS 重みなし） |
| `pg_is()` | バイパス | シーケンス | - | IS を使用した方策勾配 |
| `disabled()` | - | - | - | メトリクスのみ、補正なし |

**注:** すべてのプリセットは PPO 損失を使用します。`pg_is()` および `pg_rs()` は方策勾配を使用します（両方とも `use_policy_gradient=True` が必要）。

#### その他サポートされている組み合わせ（手動設定が必要）

**その他のサポートされている組み合わせ:**
- トークン IS + トークン RS: トークンレベルの IS 重み + トークンレベルの RS マスク
- 純粋トークン RS: IS 重みなしのトークンレベル RS のみ
- 純粋シーケンス RS: IS 重みなしのシーケンスレベル RS のみ

詳細は[手動設定の例](#additional-useful-configurations-not-exposed-as-presets)を参照してください。

**主要な特性:**
- あらゆる集約レベル（トークン/シーケンス/幾何平均）は、分離モードまたはバイパスモードのいずれでも機能します
- すべての組み合わせが実装によって完全にサポートされています
- Rejection Sampling は IS 重み付けとは独立しています
- 純粋 RS (`pg_rs`) は、`use_policy_gradient=True` のバイパス + 幾何平均 RS を使用します（IS 重みなし）

---

### 1. トークンレベル Importance Sampling を備えた分離モード (`decoupled_token_is`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_token_is(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: トークンレベル
- **RS**: なし (別途追加可能)

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: token
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: false  # 分離モード
```

**特性:**
- トークンごとに独立した切り捨て
- シーケンスレベルよりも分散が低い（比率の積が個別に制限されるため）
- 一般的なしきい値: 1.5 - 5.0

**理論:** [rollout_corr_math.md §3.3.1](rollout_corr_math.md#331-token-level-aggregation) を参照

---

### 2. シーケンスレベル Importance Sampling を備えた分離モード (`decoupled_seq_is`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_seq_is(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: シーケンスレベル
- **RS**: なし (別途追加可能)

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: sequence
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: false  # 分離モード
```

**特性:**
- シーケンス全体にわたる乗算集約
- トークンレベルよりも外れ値に敏感
- 一般的なしきい値: 2.0 - 10.0 (トークンレベルよりも高い)

**理論:** [rollout_corr_math.md §3.3.2](rollout_corr_math.md#332-sequence-level-aggregation) を参照

---

### 3. シーケンスレベル IS + Rejection Sampling を備えた分離モード (`decoupled_seq_is_rs`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_seq_is_rs(is_threshold=2.0, rs_threshold=2.0)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: シーケンスレベル
- **RS**: シーケンスレベルの拒否

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: sequence
    rollout_is_threshold: 2.0
    rollout_rs: sequence
    rollout_rs_threshold: 2.0
    rollout_rs_threshold_lower: 0.5  # しきい値の逆数
    bypass_mode: false  # 分離モード
```

**特性:**
- 二重メカニズム: IS 重み付け + 拒否フィルタリング
- より低い実効サンプルサイズ（外れ値を拒否するため）
- 重度のオフポリシーギャップ向け

**理論:** [rollout_corr_math.md §3.4](rollout_corr_math.md#34-rejection-sampling-rs) を参照

---

### 4. 幾何学的 Rejection Sampling を備えた分離モード (`decoupled_geo_rs`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_geo_rs(rs_threshold=1.001, veto_threshold=1e-4)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: なし (純粋な拒否)
- **RS**: 幾何平均レベルの拒否
- **Veto**: 有効

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: null
    rollout_rs: geometric
    rollout_rs_threshold: 1.001
    rollout_rs_threshold_lower: 0.999
    rollout_token_veto_threshold: 1e-4
    bypass_mode: false  # 分離モード
```

**特性:**
- IS 重みなし（純粋な拒否）
- 算術積よりも敏感な幾何平均集約
- 一般的なしきい値: 1.0001 - 1.001 (シーケンス/トークンレベルよりも厳しい)
- トークンごとの比率の平均逸脱に基づいてシーケンスを拒否

**なぜしきい値が厳しいのか？** 幾何平均は非常に敏感です。各トークン比率が 1.01 の場合（100 トークン）:
- 積: $1.01^{100} \approx 2.7$
- 幾何平均: $1.01$

しきい値 1.001 は、平均トークンごとの逸脱が 0.1% を超えるシーケンスを拒否します。

**理論:** [rollout_corr_math.md §3.3.3](rollout_corr_math.md#333-geometric-aggregation) を参照

---

### 5. バイパスモード付き PPO (`ppo_is_bypass`)

**設定:**
```python
config = RolloutCorrectionConfig.ppo_is_bypass(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: バイパス (2 ポリシー: $\pi_{\text{rollout}} = \pi_{\text{old}}, \pi_{\theta}$)
- **損失**: クリッピング付き PPO
- **IS 集約**: 不要（$\pi_{\text{old}} = \pi_{\text{rollout}}$ のため）
- **RS**: なし

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: token  # メトリクス用のプレースホルダー
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: true  # バイパスモード
    use_policy_gradient: false
```

**特性:**
- `actor.compute_log_prob()` フォワードパスをスキップ
- PPO は $\pi_{\text{rollout}}$ に対してクリッピングします（ビヘイビアポリシー）
- $\pi_{\text{old}} = \pi_{\text{rollout}}$ と設定します（2 ポリシー設定）
- 近似ポリシーとビヘイビアポリシーを分離しません

**設定要件:**
- `actor_rollout_ref.rollout.calculate_log_probs: true` を設定する必要があります

**理論:** [rollout_corr_math.md §3.1.2](rollout_corr_math.md#312-bypass-mode-two-policies) を参照

---

### 6. IS 付き方策勾配 (`pg_is`)

**設定:**
```python
config = RolloutCorrectionConfig.pg_is(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: バイパス (2 ポリシー: $\pi_{\text{rollout}}, \pi_{\theta}$)
- **損失**: 純粋 IS（方策勾配のみ、PPO クリッピングなし）
- **IS 集約**: シーケンスレベル
- **RS**: なし

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: sequence
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: true  # 必須
    use_policy_gradient: true  # 方策勾配損失を使用 (PPO クリッピングなし)
```

**特性:**
- 方策勾配損失（PPO クリッピングなし）
- 単一のフォワードパス（old_log_prob 計算をスキップ）
- 損失関数内でオンザフライで IS 重みが計算されます

**理論:** [rollout_corr_math.md §3.2.2](rollout_corr_math.md#322-pure-is-loss-policy-gradient) を参照

---

### 7. Rejection Sampling 付き方策勾配 (`pg_rs`)

**設定:**
```python
config = RolloutCorrectionConfig.pg_rs(
    rs_threshold=1.001,
    veto_threshold=1e-4
)
```

**コンポーネント:**
- **動作モード**: バイパス (2 ポリシー: $\pi_{\text{rollout}}, \pi_{\theta}$)
- **損失**: 純粋な方策勾配（`use_policy_gradient=True` による PPO クリッピングなし）
- **IS 集約**: なし
- **RS**: 幾何平均レベルの拒否
- **Veto**: 有効

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: null
    rollout_rs: geometric
    rollout_rs_threshold: 1.001
    rollout_rs_threshold_lower: 0.999
    rollout_token_veto_threshold: 1e-4
    bypass_mode: true
    use_policy_gradient: true
```

**特性:**
- 純粋な幾何平均 RS（IS 重みなし、拒否のみ）
- `actor.compute_log_prob()` フォワードパスをスキップ（バイパスモード）
- Veto 機構が有効
- 一般的なしきい値: 1.0001 - 1.001（シーケンス/トークンレベルよりも厳しい）

**理論:** [§3.1.2 (Bypass)](rollout_corr_math.md#312-bypass-mode-two-policies) + [§3.3.3 (Geometric)](rollout_corr_math.md#333-geometric-aggregation)

---

## 追加の便利な設定（プリセットとして公開されていないもの）<a name="additional-useful-configurations-not-exposed-as-presets"></a>

これらの設定は**完全にサポートされています**が、利便性のためのプリセットメソッドはまだありません。

### 1. トークン IS + トークン RS (`token_is_rs`)
トークンレベルの IS 重みとトークンレベルの RS マスク。

**Python:**
```python
config = RolloutCorrectionConfig(
    rollout_is="token",
    rollout_is_threshold=2.0,
    rollout_rs="token",
    rollout_rs_threshold=2.0,
)
```

**特性:** トークンごとの IS 重み付け + トークンごとの RS マスク。

### 2. 純粋トークン RS (`token_rs`)
IS 重みなしのトークンレベル RS のみ。

**Python:**
```python
config = RolloutCorrectionConfig(
    rollout_is=None,
    rollout_rs="token",
    rollout_rs_threshold=2.0,
)
```

**特性:** トークンレベル RS マスク。IS 重み付けなし。

### 3. 純粋シーケンス RS (`seq_rs`)
IS 重みなしのシーケンスレベル RS のみ。

**Python:**
```python
config = RolloutCorrectionConfig(
    rollout_is=None,
    rollout_rs="sequence",
    rollout_rs_threshold=2.0,
)
```

**特性:** シーケンスレベル RS マスク。IS 重み付けなし。

### 概要：IS 重みの処理方法

IS 重み (`rollout_is_weights`) は、固定された処理パイプラインを経由します。

**ステージ 1: 安全境界 (オーバーフロー防止)**
- トークンレベル: $\exp(\text{clamp}(\log\_ratio, -20, 20))$ 各トークン $\rightarrow$ 各トークンを $[2\text{e-}9, 5\text{e}8]$ に制限
- シーケンスレベル: $\exp(\text{clamp}(\sum(\log\_ratio), -20, 20))$ $\rightarrow$ 積を $[2\text{e-}9, 5\text{e}8]$ に制限、全トークンにブロードキャスト

**ステージ 2: 打ち切り (分散削減)**
- `.clamp(max=rollout_is_threshold)` $\rightarrow$ 上限しきい値で重みをキャップします (TIS: Truncated Importance Sampling)
- 下限の切り捨てはありません（小さい重みに対してはバイアスなしを維持）

**ステージ 3: パディングゼロ化 (集約の補正)**
- `weights * response_mask` $\rightarrow$ パディング位置をゼロにします

**ステージ 4: オプションのバッチ正規化**
- `rollout_is_batch_normalize=True` の場合: 各バッチ内で IS 重みを平均=1.0 に正規化します
  - トークンレベル IS: すべてのトークン重みにわたって正規化
  - シーケンスレベル IS: シーケンス平均に基づいて正規化（シーケンスごとに 1 つの重み）
- `False`: 生の（切り詰められた）IS 重みを使用します
- 切り捨てのセマンティクスを維持するために、切り捨て**後**に適用されます

**Rejection Sampling (分離したメカニズム)**

Rejection Sampling は `response_mask` を変更します（重みではなく）、`compute_rollout_rejection_mask()` 経由で処理されます。
- 安全に境界設定された比率を独立して計算します
- バイナリマスクを作成: $[\text{lower\_threshold}, \text{upper\_threshold}]$ の範囲外のトークン/シーケンス $\rightarrow 0$（拒否）
- Veto: **クランプされていないトークンごとの比率**をチェックし、壊滅的なトークンを含むシーケンスを拒否します
- 損失集約には修正されたマスクが使用されます（拒否されたサンプルはすべての計算から除外されます）

## 動作モード

フレームワークは**2 つの動作モード**を提供し、これらを異なる損失関数と組み合わせることができます。

### 動作モードと設定

| 設定 | `bypass_mode` | `use_policy_gradient` | 動作モード | 損失関数 | 説明|
|:---|:---|:---|:---|:---|:---|
| **分離** | `false` | `false` | 分離 | PPO | `actor.compute_log_prob()` を通じて `old_log_prob` を別途計算します |
| **バイパス** | `true` | `false` | バイパス | PPO | `old_log_prob = rollout_log_prob` と設定し、PPO はロールアウトポリシーに対してクリップします |
| **バイパス + PG** | `true` | `true` | バイパス | 方策勾配 | バイパスモード、方策勾配損失を使用（PPO クリッピングなし） |

### 動作モードの詳細

#### 分離モード (3 つのポリシー)

**ポリシー設定:**
- $\pi_{\text{rollout}}$: ビヘイビアポリシー（データ収集）
- $\pi_{\text{old}}$: 近似ポリシー（トレーニングエポック開始時に `actor.compute_log_prob()` 経由で計算）
- $\pi_{\theta}$: 更新中の現在のポリシー

**設定:** `bypass_mode = false`

**特性:**
- ✅ バッチサイズ不変性を達成
- ✅ Drift 1 (rollout→old) と Drift 2 (old→current) の両方を個別に補正
- ✅ 効率的な古いデータの利用
- ❌ 追加のフォワードパスが必要 (`actor.compute_log_prob()`)

**理論:** [rollout_corr_math.md §3.1.1](rollout_corr_math.md#311-decoupled-mode-three-policies) を参照

#### バイパスモード (2 つのポリシー)

**ポリシー設定:**
- $\pi_{\text{rollout}}$: ビヘイビアポリシー（データ収集）
- $\pi_{\text{old}} = \pi_{\text{rollout}}$: 近似ポリシーがビヘイビアポリシーと等しい
- $\pi_{\theta}$: 更新中の現在のポリシー

**設定:** `bypass_mode = true`

**特性:**
- ✅ `actor.compute_log_prob()` 呼び出しをスキップ（高速化）
- ✅ IS/RS 経由でのオフポリシー補正に対応（IS/RS 付き方策勾配を使用する場合）
- ✅ 3 つではなく 2 つのポリシーを使用 ($\pi_{\text{rollout}} = \pi_{\text{old}}$)
- ⚠️ 近似ポリシーとビヘイビアポリシーを分離しません（分離モードとは異なる）

**理論:** [rollout_corr_math.md §3.1.2](rollout_corr_math.md#312-bypass-mode-two-policies) を参照

---

### IS/RS 集約レベル (動作モードとは独立)

集約レベルは、動作モードに関係なく**独立して**選択できます。あらゆる集約レベルが、分離モードまたはバイパスモードのいずれでも機能します。

| `rollout_is` | `rollout_rs` | 動作 |
|--------------|--------------|----------|
| `null` | `null` | **無効**: 計算なし、メトリクスなし、拒否なし |
| `null` | `"token"`, `"sequence"`, または `"geometric"` | **拒否のみ**: メトリクスを計算、重み補正なし、RS あり |
| `"token"` または `"sequence"` | `null` | **IS 重みのみ**: 重み補正有効、RS なし |
| `"token"` または `"sequence"` | `"token"`, `"sequence"`, または `"geometric"` | **完全な補正**: 重み補正と RS の両方が有効 |

### 主要な知見

- ✅ あらゆる IS/RS 集約レベル（トークン/シーケンス/幾何平均）は、分離モードまたはバイパスモードの**いずれでも**使用できます
- ✅ **RS のみ**を使用できます（`rollout_is=null, rollout_rs="token"`）
- ✅ **IS 重みのみ**を使用できます（`rollout_is="token", rollout_rs=null`）
- ✅ **両方**を組み合わせて使用できます（`rollout_is="token", rollout_rs="token"`）
- ✅ **メトリクスのみを監視**できます（両方を `null` に設定し、`rollout_log_probs` を提供する）

**Veto 拒否**（`rollout_token_veto_threshold` 経由で有効化）は、IS および RS の設定とは**独立して**適用されます。

**理論:** [rollout_corr_math.md §3.3](rollout_corr_math.md#33-isrs-aggregation-levels) を参照して、集約レベルの詳細を確認してください。

---

## プリセット設定ガイド

このセクションでは、検証済みのプリセットの選択と使用に関する詳細なガイダンスを提供します。各プリセットは、一般的なシナリオに合わせて最適化されたコンポーネントの特定の組み合わせです。

### プリセットの理解

#### 利用可能なプリセットメソッド

| プリセットメソッド | モード | IS レベル | RS レベル | 特徴 |
|-------------------|--------|-------------|-------------|------------|
| `decoupled_token_is()` | 分離 | トークン | - | トークンごとの IS 重み |
| `decoupled_seq_is()` | 分離 | シーケンス | - | シーケンスレベルの IS 重み |
| `decoupled_seq_is_rs()` | 分離 | シーケンス | シーケンス | シーケンス IS + シーケンス RS |
| `decoupled_geo_rs()` | 分離 | - | 幾何平均 + Veto | 幾何平均 RS + Veto、IS 重みなし |
| `ppo_is_bypass()` | バイパス | - | - | バイパスモード、old_log_prob の計算をスキップ |
| `pg_rs()` | バイパス | - | 幾何平均 + Veto | RS を使用した方策勾配（IS 重みなし） |
| `pg_is()` | バイパス | シーケンス | - | IS を使用した方策勾配 |
| `disabled()` | - | - | - | メトリクスのみ、補正なし |

**注:** すべてのプリセットは PPO 損失を使用します。`pg_is()` および `pg_rs()` は方策勾配を使用します（両方とも `use_policy_gradient=True` が必要）。

#### その他サポートされている組み合わせ（手動設定が必要）

**その他のサポートされている組み合わせ:**
- トークン IS + トークン RS: トークンレベルの IS 重み + トークンレベルの RS マスク
- 純粋トークン RS: IS 重みなしのトークンレベル RS のみ
- 純粋シーケンス RS: IS 重みなしのシーケンスレベル RS のみ

詳細は[手動設定の例](#additional-useful-configurations-not-exposed-as-presets)を参照してください。

**主要な特性:**
- あらゆる集約レベル（トークン/シーケンス/幾何平均）は、分離モードまたはバイパスモードのいずれでも機能します
- すべての組み合わせが実装によって完全にサポートされています
- Rejection Sampling は IS 重み付けとは独立しています
- 純粋 RS (`pg_rs`) は、`use_policy_gradient=True` のバイパス + 幾何平均 RS を使用します（IS 重みなし）

---

### 1. トークンレベル Importance Sampling を備えた分離モード (`decoupled_token_is`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_token_is(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: トークンレベル
- **RS**: なし (別途追加可能)

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: token
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: false  # 分離モード
```

**特性:**
- トークンごとに独立した切り捨て
- シーケンスレベルよりも分散が低い（比率の積が個別に制限されるため）
- 一般的なしきい値: 1.5 - 5.0

**理論:** [rollout_corr_math.md §3.3.1](rollout_corr_math.md#331-token-level-aggregation) を参照

---

### 2. シーケンスレベル Importance Sampling を備えた分離モード (`decoupled_seq_is`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_seq_is(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: シーケンスレベル
- **RS**: なし (別途追加可能)

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: sequence
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: false  # 分離モード
```

**特性:**
- シーケンス全体にわたる乗算集約
- トークンレベルよりも外れ値に敏感
- 一般的なしきい値: 2.0 - 10.0 (トークンレベルよりも高い)

**理論:** [rollout_corr_math.md §3.3.2](rollout_corr_math.md#332-sequence-level-aggregation) を参照

---

### 3. シーケンスレベル IS + Rejection Sampling を備えた分離モード (`decoupled_seq_is_rs`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_seq_is_rs(is_threshold=2.0, rs_threshold=2.0)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: シーケンスレベル
- **RS**: シーケンスレベルの拒否

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: sequence
    rollout_is_threshold: 2.0
    rollout_rs: sequence
    rollout_rs_threshold: 2.0
    rollout_rs_threshold_lower: 0.5  # しきい値の逆数
    bypass_mode: false  # 分離モード
```

**特性:**
- 二重メカニズム: IS 重み付け + 拒否フィルタリング
- より低い実効サンプルサイズ（外れ値を拒否するため）
- 重度のオフポリシーギャップ向け

**理論:** [rollout_corr_math.md §3.4](rollout_corr_math.md#34-rejection-sampling-rs) を参照

---

### 4. 幾何学的 Rejection Sampling を備えた分離モード (`decoupled_geo_rs`)

**設定:**
```python
config = RolloutCorrectionConfig.decoupled_geo_rs(rs_threshold=1.001, veto_threshold=1e-4)
```

**コンポーネント:**
- **動作モード**: 分離 (3 ポリシー)
- **損失**: クリッピング付き PPO
- **IS 集約**: なし (純粋な拒否)
- **RS**: 幾何平均レベルの拒否
- **Veto**: 有効

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: null
    rollout_rs: geometric
    rollout_rs_threshold: 1.001
    rollout_rs_threshold_lower: 0.999
    rollout_token_veto_threshold: 1e-4
    bypass_mode: false  # 分離モード
```

**特性:**
- IS 重みなし（純粋な拒否）
- 算術積よりも敏感な幾何平均集約
- 一般的なしきい値: 1.0001 - 1.001 (シーケンス/トークンレベルよりも厳しい)
- トークンごとの比率の平均逸脱に基づいてシーケンスを拒否

**なぜしきい値が厳しいのか？** 幾何平均は非常に敏感です。各トークン比率が 1.01 の場合（100 トークン）:
- 積: $1.01^{100} \approx 2.7$
- 幾何平均: $1.01$

しきい値 1.001 は、平均トークンごとの逸脱が 0.1% を超えるシーケンスを拒否します。

**理論:** [rollout_corr_math.md §3.3.3](rollout_corr_math.md#333-geometric-aggregation) を参照

---

### 5. バイパスモード付き PPO (`ppo_is_bypass`)

**設定:**
```python
config = RolloutCorrectionConfig.ppo_is_bypass(threshold=2.0)
```

**コンポーネント:**
- **動作モード**: バイパス (2 ポリシー: $\pi_{\text{rollout}} = \pi_{\text{old}}, \pi_{\theta}$)
- **損失**: クリッピング付き PPO
- **IS 集約**: 不要（$\pi_{\text{old}} = \pi_{\text{rollout}}$ のため）
- **RS**: なし

**YAML 相当:**
```yaml
algorithm:
  rollout_correction:
    rollout_is: token  # メトリクス用のプレースホルダー
    rollout_is_threshold: 2.0
    rollout_rs: null
    bypass_mode: true  # バイパスモード
    use_policy_gradient: false
```

**特性:**
- `actor.compute_log_prob()` フォワードパスをスキップ
- PPO は $\pi_{\text{rollout}}$ に対してクリッピングします（ビヘイビアポリシー）
- $\pi_{\text{old}} = \pi_{\text{rollout}}$ と設定します（2 ポリシー設定）
- 近似ポリシーとビヘイビアポリシーを分離しません

**設定要件:**
- `actor_rollout_ref.rollout.calculate_log_probs: true` を設定する必要があります

**理論:** [rollout_corr_math.md §3.1.2](rollout_corr_math.md#312-bypass-mode-two-policies) を参照

---

### 6. IS 付き方策勾配 (`pg_is`)

**設定:**
```python
config = RolloutCorrectionConfig.pg_is(threshold=2.