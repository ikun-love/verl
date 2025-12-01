# `verl`におけるロールアウト補正手法の数学的定式化

**著者:** [Yingru Li](https://richardli.xyz)
**最終更新日:** 2025-11-04

---

> **📖 ドキュメント構成**
> - **本ドキュメント** - 数学的理論: 定式化、導出、およびアルゴリズムの基盤
> - **[ロールアウト補正の使用ガイド](rollout_corr.md)** - 実装: 設定、プリセット、トラブルシューティング
>
> 理論と設計思想についてはこちらを参照し、実装については使用ガイドを参照してください。

---

## 概要

本ドキュメントは、REINFORCEからPPO、そしてDecoupled PPOに至る自然な進展に従った、`verl`におけるロールアウト補正手法の決定的な数学的定式化を提供します。

ロールアウト補正は、RL学習における**一般的なオフポリシー問題**を処理するための一元化されたフレームワークを提供します。これは、データ収集分布が学習分布と異なるあらゆるシナリオを指します。

**適用可能なシナリオ:**
- **ポリシーの不一致**: 異なる精度（FP8 対 FP16 対 BF16 対 FP32）、異なるバックエンド（vLLM 対 SGLang 対 FSDP 対 Megatron）
- **時間的遅延**: モデルの陳腐化、非同期的なロールアウトワーカー
- **リプレイバッファ**: より古いポリシーバージョンの過去の軌道を利用した学習
- **オフポリシーアルゴリズム**: 行動クローニング（Behavioral Cloning）、DAPO、エキスパートデモンストレーション
- **データフィルタリング**: 重み付け変更、選好学習（Preference Learning）、カリキュラム学習

---

## 目次

1. [理論的基盤: REINFORCEからDecoupled PPOへ](#1-theoretical-foundation-from-reinforce-to-decoupled-ppo)
2. [`verl`における実装: 3ポリシーフレームワーク](#2-implementation-in-verl-the-three-policy-framework)
3. [アルゴリズムコンポーネントと組み合わせ](#3-algorithmic-components-and-combinations)
4. [オフポリシー診断メトリクス](#4-off-policy-diagnostic-metrics)
5. [要約と決定ガイド](#5-summary-and-decision-guide)
6. [実装リファレンス](#6-implementation-references)

---

## 1. 理論的基盤: REINFORCEからDecoupled PPOへ

このセクションでは、`verl`が実装する理論的な進展の道筋を確立します。

### 1.1 REINFORCE: 方策勾配のベースライン

REINFORCEアルゴリズム（[Williams, 1992](https://doi.org/10.1007/BF00992696)）は、方策勾配手法の基礎です。

**バニラREINFORCE（オンポリシー）**

現在のポリシー $\pi_\theta$ からサンプリングされた軌道 $\tau = (s_0, a_0, s_1, a_1, \ldots, s_T, a_T)$ について、方策勾配は以下の通りです:

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t|s_t) \cdot A_t \right]
$$

ここで $A_t$ はタイムステップ $t$ におけるアドバンテージ関数です。

**オフポリシーREINFORCE**

軌道が異なる行動ポリシー $\mu$ からサンプリングされる場合、**結合された軌道分布**に対して重要度サンプリングを適用します:

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \mu} \left[ \frac{P_{\pi_\theta}(\tau)}{P_\mu(\tau)} \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t|s_t) \cdot A_t \right]
$$

ここで、軌道レベルの重要度重みは次のようになります:

$$
\frac{P_{\pi_\theta}(\tau)}{P_\mu(\tau)} = \frac{p(s_0) \prod_{t=0}^T \pi_\theta(a_t|s_t) p(s_{t+1}|s_t, a_t)}{p(s_0) \prod_{t=0}^T \mu(a_t|s_t) p(s_{t+1}|s_t, a_t)} = \prod_{t=0}^T \frac{\pi_\theta(a_t|s_t)}{\mu(a_t|s_t)}
$$

遷移ダイナミクス $p(s_{t+1}|s_t, a_t)$ と初期状態 $p(s_0)$ は相殺され、各ステップのアクション確率比の積のみが残ります。

**主要な特性:**
- **オフポリシー対応**: 重要度サンプリングを介して任意の行動ポリシーから学習可能
- **信頼領域なし**: 方策更新に制約がない

**verlでの実装:** `pg_is` メソッドは、切り捨て（truncated）重要度サンプリングを使用したオフポリシーREINFORCEを実装します。

### 1.2 PPO: 信頼領域制御の追加

近接方策最適化（Proximal Policy Optimization、[Schulman et al., 2017](https://arxiv.org/abs/1707.06347)）は、クリッピングされた代理目的関数を追加します:

$$
L_{\text{PPO}}(\theta) = -\mathbb{E}_{(s,a) \sim \mu} \left[ \min\left( r_t(\theta) A_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) A_t \right) \right]
$$

ここで $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\mu(a_t|s_t)}$ であり、$\epsilon$ はクリップ範囲（通常 0.2）です。

**主要な特性:**
- **2つのポリシー**: クリッピングの参照となる $\mu$ と、更新対象の $\pi_\theta$
- **クリッピングによる信頼領域**: 比率 $r_t(\theta) = \frac{\pi_\theta}{\mu}$ により方策の更新規模を制限する

### 1.3 Decoupled PPO: バッチサイズ不変性の達成

Decoupled PPO（[Hilton et al., 2021](https://arxiv.org/abs/2110.00641)）は、**2つの役割を分離する**ことによって、PPOのバッチサイズへの感度を解決します:
1. **近接ポリシー（Proximal policy）** $\pi_{\text{prox}}$: PPOクリッピングのアンカーとなるポリシー（方策更新の規模を制御）
2. **行動ポリシー（Behavior policy）** $\mu$: データを収集したポリシー（重要度サンプリングによるオフポリシー補正用）

**問題点**: 標準のPPOは、更新するポリシー $\pi_\theta$ の比率として $\frac{\pi_\theta(a_t|s_t)}{\pi_{\text{old}}(a_t|s_t)}$ を制御しますが、ここでは $\pi_{\text{old}}$ が近接ポリシーと行動ポリシーの両方の役割を担うと仮定されます。この結合により、複数のワーカーからのデータ集約やリプレイバッファの使用によって実効的な行動ポリシーが変わると、アルゴリズムがバッチサイズに敏感になります。

**解決策**: これら2つの役割を分離し、**3ポリシー定式化**につながります:

$$
L_{\text{DecoupledPPO}}(\theta) = -\mathbb{E}_{(s,a) \sim \mu} \left[ w_t \cdot \min\left( r_t(\theta) A_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) A_t \right) \right]
$$

ここで:
- $w_t = \frac{\pi_{\text{prox}}(a_t|s_t)}{\mu(a_t|s_t)}$: 重要度サンプリングの重み（行動ポリシー $\mu$ を補正）。 $\pi_{\text{prox}}$ は学習中固定されるため、$w_t$ は定数となり（stopgrad演算子は不要）、$\mu$ は $\pi_{\text{prox}}$ と同じである必要がなくなります。
- $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\text{prox}}(a_t|s_t)}$: PPO比率（近接ポリシー $\pi_{\text{prox}}$ に対する方策更新の規模を制御）

**主要な特性**: 分離することにより、
- **バッチサイズ不変性**: 方策更新の制御（$\pi_{\text{prox}}$ による）がデータ集約から独立
- **柔軟な行動ポリシー**: 任意の $\mu$ を使用可能（異なるワーカー、リプレイバッファ、または陳腐化したチェックポイント）
- **陳腐なデータの活用**: より古い軌道も重要度サンプリングを通じて補正可能
- **クリッピングの維持**: $\pi_{\text{prox}}$ に対するクリッピングにより更新規模を制限

**これが、`verl`が3ポリシーフレームワークを通じて実装するアルゴリズムです。**

---

## 2. `verl`における実装: 3ポリシーフレームワーク

`verl`ライブラリは、特定の役割を持つ3つの異なるポリシーを使用して、Decoupled PPOを実装しています。

### 2.1 ポリシーの役割と表記法

**$\pi_{\text{rollout}}$ (行動ポリシー $\mu$)**
データ収集に使用されるポリシー。理論上の行動分布 $\mu$ です。

- **作成時**: ロールアウト/データ収集フェーズ中
- **目的**: 学習用の軌道を生成
- **一般的なソース:**
  - ポリシーの不一致: 同じ重み、異なる実装（精度、バックエンド）
  - 時間的遅延: 非同期ワーカーからの陳腐化したチェックポイント
  - リプレイバッファ: より古いイテレーションからの履歴データ
  - オフポリシーアルゴリズム: エキスパートデモンストレーション、補助ポリシー（DAPO）
  - データフィルタリング: 重み付け変更またはフィルタリングされたデータ
- **固定**: バッチ上の学習中は固定される

**$\pi_{\text{old}}$ (近接ポリシー $\pi_{\text{prox}}$)**
PPOクリッピングの参照ポリシー。Decoupled PPO理論における「近接ポリシー」です。

- **作成時:**
  - **Decoupledモード**: トレーニングエポック開始時に `actor.compute_log_prob()` で計算
  - **Bypassモード**: $\pi_{\text{rollout}}$ と等しく設定され、分離された計算をスキップ
- **目的:**
  - PPOクリッピングのアンカーポイント（方策更新の規模を制御）
  - $\pi_{\text{rollout}}$ から分離されている場合: バッチサイズ不変性を実現し、陳腐なデータを効率的に利用
- **固定**: 同じバッチ上のすべてのPPO更新エポックで固定される

**$\pi_{\theta}$ (現在のポリシー)**
学習中に積極的に最適化されているポリシー。

- **更新**: すべての勾配ステップで更新
- **目的**: 改善しようとしているポリシー

### 2.2 動作モード

3ポリシーフレームワークは2つのモードで動作します。

**Decoupled Mode（3ポリシー）**
- トレーニングエポックの開始時に $\pi_{\text{old}}$ を分離して計算
- **アルゴリズム**: 3ポリシーによる完全なDecoupled PPO（数学的に正しい）
- **特性**: バッチサイズ不変性を達成。Drift 1（rollout→old）とDrift 2（old→current）を個別に補正

**Bypass Mode（2ポリシー）**
- $\pi_{\text{old}} = \pi_{\text{rollout}}$ を設定（分離計算をスキップ）
- **アルゴリズム**: 行動ポリシーと近接ポリシーを同一として使用（数学的に正しい）
- **主な違い**: 近接ポリシーが行動ポリシーと等しいため、それらの間のIS補正は不要
- **特性**: 高速（`actor.compute_log_prob()` 呼び出しをスキップ）。バッチサイズ不変性は達成されない

### 2.3 2種類の分布シフト

3ポリシーフレームワークは、次の2種類の分布ドリフトを処理します。

**Drift 1: $\pi_{\text{rollout}} \to \pi_{\text{old}}$（オフポリシーギャップ）**

データ収集ポリシーと学習参照ポリシー間の分布シフトです。

- **性質**: 軽微（同じチェックポイント、わずかな違い）から深刻（リプレイバッファ、エキスパートデータ）まで変動
- **補正**: 重要度サンプリング重み $w_t = \frac{\pi_{\text{old}}(a_t|s_t)}{\pi_{\text{rollout}}(a_t|s_t)}$
- **オプション**: 軽微な場合は無視可能（バイパスモード）

**Drift 2: $\pi_{\text{old}} \to \pi_{\theta}$（方策更新ドリフト）**

学習中の勾配降下によるポリシーパラメータの更新から生じるドリフトです。

- **性質**: $\pi_\theta$ が勾配降下により更新される際に発生
- **補正**: 比率 $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\text{old}}(a_t|s_t)}$ に対するPPOクリッピング
- **普遍的**: オンポリシー学習、オフポリシー学習の両方に適用

### 2.4 表記法の要約

- $\pi_{\text{rollout}}$: 行動ポリシー（データ収集）
- $\pi_{\text{old}}$: 近接ポリシー（PPOアンカー）
- $\pi_{\theta}$: 現在のポリシー（更新対象）
- $\rho_t = \frac{\pi_{\text{old}}(a_t|s_t)}{\pi_{\text{rollout}}(a_t|s_t)}$: トークンごとのIS比率（Drift 1を補正）
- $r_t(\theta) = \frac{\pi_{\theta}(a_t|s_t)}{\pi_{\text{old}}(a_t|s_t)}$: PPO比率（Drift 2を補正）
- $A_t$: トークン $t$ におけるアドバンテージ
- $T$: シーケンス内の有効なトークンの集合
- $C_{\text{IS}}$: IS重みの上限しきい値（例: 2.0）
- $C_{\text{RS-upper}}$: RSマスクの上限しきい値（例: 2.0）
- $C_{\text{RS-lower}}$: RSマスクの下限しきい値（通常は $1/C_{\text{RS-upper}}$）
- $\epsilon$: PPOクリップ範囲（通常 0.2）

---

## 3. アルゴリズムコンポーネントと組み合わせ

`verl`におけるロールアウト補正フレームワークは、柔軟に組み合わせ可能な**直交するコンポーネント**から構築されています:

1. **動作モード**: $\pi_{\text{old}}$ の計算方法（Decoupled 対 Bypass）
2. **損失関数**: PPO（クリッピングあり） 対 Pure IS（方策勾配のみ）
3. **IS/RS の集約レベル**: トークン、シーケンス、または幾何平均
4. **安全機構**: 壊滅的な外れ値に対する拒否（Veto）

このセクションでは、各コンポーネントとその有効な組み合わせについて説明します。

### 3.1 動作モード: Decoupled 対 Bypass

動作モードは、近接ポリシー $\pi_{\text{old}}$ が計算される方法を決定します。

#### 3.1.1 Decoupled Mode（3ポリシー）

**設定:** `bypass_mode = false`

**ポリシー設定:**
- $\pi_{\text{rollout}}$: 行動ポリシー（データ収集）
- $\pi_{\text{old}}$: 近接ポリシー（トレーニングエポック開始時に `actor.compute_log_prob()` で計算）
- $\pi_{\theta}$: 現在のポリシー（更新対象）

**IS比率:** $\rho_t = \frac{\pi_{\text{old}}(a_t|s_t)}{\pi_{\text{rollout}}(a_t|s_t)}$ （Drift 1: rollout→old を補正）

**PPO比率:** $r_t(\theta) = \frac{\pi_{\theta}(a_t|s_t)}{\pi_{\text{old}}(a_t|s_t)}$ （Drift 2: old→current を補正）

**特性:**
- ✅ バッチサイズ不変性を達成
- ✅ 2種類の分布ドリフトを個別に補正
- ✅ 陳腐なデータの効率的な活用
- ❌ 追加の順伝播が必要 (`actor.compute_log_prob()` のため)

#### 3.1.2 Bypass Mode（2ポリシー）

**設定:** `bypass_mode = true`

**ポリシー設定:**
- $\pi_{\text{rollout}}$: 行動ポリシー（データ収集）
- $\pi_{\text{old}} = \pi_{\text{rollout}}$: 近接ポリシーが行動ポリシーと等しい
- $\pi_{\theta}$: 現在のポリシー（更新対象）

**比率:**
- **PPO損失付き** (`use_policy_gradient = false`): 追加のIS計算は不要。PPO比率 $r_t(\theta) = \frac{\pi_{\theta}(a_t|s_t)}{\pi_{\text{rollout}}(a_t|s_t)}$ がロールアウトポリシーに対してクリッピングされる
- **方策勾配損失付き** (`use_policy_gradient = true`): IS比率 $\rho_t = \frac{\pi_{\theta}(a_t|s_t)}{\pi_{\text{rollout}}(a_t|s_t)}$ が損失関数内でオンザフライで計算される

**特性:**
- ✅ `actor.compute_log_prob()` 呼び出しをスキップ（高速）
- ✅ IS/RSによるオフポリシー補正が可能（IS/RSを使用する方策勾配の場合）
- ✅ 3つではなく2つのポリシーを使用 ($\pi_{\text{rollout}} = \pi_{\text{old}}$)
- ⚠️ 近接ポリシーと行動ポリシーを分離しない（Decoupledモードとは異なる）

---

### 3.2 損失関数: PPO 対 方策勾配

#### 3.2.1 PPO損失（クリッピング付き）

**設定:** `use_policy_gradient = false`

**損失関数:**

$$
L_{\text{PPO}}(\theta) = -\mathbb{E}_t \left[ w_t \cdot \min\left( r_t(\theta) A_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) A_t \right) \right]
$$

ここで:
- $w_t$: IS重み（集約レベルに依存、3.3節参照）。Decoupledモードでは $w_t = \frac{\pi_{\text{old}}}{\pi_{\text{rollout}}}$ で $\pi_{\text{old}}$ は固定されるため、$w_t$ は定数であり（stopgrad不要）、$\pi_{\text{old}}$ は $\pi_{\text{rollout}}$ と異なる場合でも機能します。
- $r_t(\theta) = \frac{\pi_{\theta}(a_t|s_t)}{\pi_{\text{old}}(a_t|s_t)}$: PPO比率
- $\epsilon$: クリップ範囲（通常 0.2）

**特性:**
- クリッピングによる信頼領域制御
- 方策更新規模の制限
- RL学習における標準的な手法

**実装:** [core_algos.py](../../verl/trainer/ppo/core_algos.py#L812-L884) の `compute_policy_loss()`

#### 3.2.2 方策勾配損失（IS/RS補正付き）

**設定:** `use_policy_gradient = true` (要 `bypass_mode = true` が必要)

**損失関数**（シーケンスレベルISの例）:

$$
L_{\text{PG}}(\theta) = -\mathbb{E}_{(s,a) \sim \pi_{\text{rollout}}} \left[ \text{stopgrad}(w_{\text{seq}}(\theta)) \cdot \sum_{t \in T} \log \pi_{\theta}(a_t|s_t) \cdot A_t \right]
$$

ここで:
- $w_{\text{seq}}(\theta)$: サンプル重み（ISまたはRS、詳細は3.3-3.4項参照）
- ISの場合: $w_{\text{seq}}(\theta) = \min\left( \prod_{t \in T} \frac{\pi_{\theta}(a_t|s_t)}{\pi_{\text{rollout}}(a_t|s_t)}, C_{\text{IS}} \right)$
- RSの場合: $w_{\text{seq}}(\theta) \in \{0, 1\}$（二値拒否マスク）
- **stopgrad演算子**: $w_{\text{seq}}(\theta)$ は $\pi_\theta$ を使用して計算されますが、$\nabla_\theta L$ を計算する際には**定数係数**として扱われます。これは重要度サンプリングの正当性のためです（理論的根拠は以下参照）。

**実効勾配:**

$$
\nabla_\theta L_{\text{PG}} = -\mathbb{E}_{(s,a) \sim \pi_{\text{rollout}}} \left[ \text{stopgrad}(w_{\text{seq}}(\theta)) \cdot \sum_{t \in T} \nabla_\theta \log \pi_\theta(a_t|s_t) \cdot A_t \right]
$$

**stopgradの理論的根拠:**

stopgrad演算子は、重要度サンプリング理論により**数学的に必要**なものであり、実装上の詳細ではありません。その理由は以下の通りです:

**基本原理**: 重要度サンプリングは、**測度を変更する**（ある分布からのサンプルを別の分布の下での期待値として推定するために重み付けする）手法であり、再重み付け関数自体を最適化するものではありません。

**形式的導出**:

1. **元の目的**: $J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[\sum_t A_t]$ の最適化を目指す。

2. **オフポリシー設定**: $\pi_{\text{rollout}}$ からのサンプルしかないので、重要度サンプリングを使用:
   $$
   J(\theta) = \mathbb{E}_{\tau \sim \pi_{\text{rollout}}} \left[ \underbrace{\frac{P_{\pi_\theta}(\tau)}{P_{\pi_{\text{rollout}}}(\tau)}}_{w(\tau;\theta)} \sum_t A_t \right]
   $$

3. **方策勾配の計算**: 正しい勾配は、重要度サンプリング**前**のポリシー勾配定理を使用します:
   $$
   \begin{aligned}
   \nabla_\theta J(\theta) &= \nabla_\theta \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_t A_t\right] \\
   &= \mathbb{E}_{\tau \sim \pi_\theta} \left[\sum_t A_t \nabla_\theta \log \pi_\theta(a_t|s_t) \right] \quad \text{(方策勾配定理)} \\
   &= \mathbb{E}_{\tau \sim \pi_{\text{rollout}}} \left[ w(\tau;\theta) \sum_t A_t \nabla_\theta \log \pi_\theta(a_t|s_t) \right] \quad \text{(測度変換)}
   \end{aligned}
   $$

   最後の行では、$w(\tau;\theta)$ は測度の変換から生じる**乗法的係数**として現れ、それ自体を微分対象とはしません。

4. **stopgradがない場合の間違い**: 損失をナイーブに $\nabla_\theta \left[w(\theta) \log \pi_\theta \right]$ として計算すると:
   $$
   \nabla_\theta \left[w(\theta) \log \pi_\theta \right] = \underbrace{\log \pi_\theta \cdot \nabla_\theta w(\theta)}_{\text{誤り: バイアス項}} + \underbrace{w(\theta) \cdot \nabla_\theta \log \pi_\theta}_{\text{正しい: IS加重勾配}}
   $$

   最初の項 $\log \pi_\theta \cdot \nabla_\theta w(\theta)$ は、計算トリックの副産物であり、真の方策勾配の一部ではありません。これは勾配推定量にバイアスをかけ、本来の目的 $J(\theta)$ とは異なる目的を最適化してしまいます。

5. **実装要件**: PyTorchで2番目の項のみを計算するためには、以下を使用する必要があります:
   ```python
   loss = -advantages * log_prob * rollout_is_weights.detach()  # 重みにはstopgrad
   ```
   `.detach()` がないと、autogradは両方の項を計算し、誤った勾配を返します。

**直感**: IS重み $w(\theta)$ は「$\pi_\theta$ 下での勾配を推定するために、このサンプルをどれだけ信用するか」を示します。我々は再重み付けされた目的を最大化するために $\theta$ を更新しますが、重み自体を最大化するために $\theta$ を更新するわけではありません。これは循環論法（実際の目的ではなく、補正係数を最適化することになる）です。

**特性:**
- **アルゴリズム**: オフポリシーREINFORCE + IS/RS補正
- **PPOクリッピングなし**: 純粋な方策勾配
- **常にBypassモードを使用**: $\pi_\theta$ と $\pi_{\text{rollout}}$ の直接比較
- **高速**: 単一の順伝播

---

### 3.3 IS/RSの集約レベル

集約レベルは、トークンごとの確率比をIS重みおよび/または拒否マスクにどのように結合するかを決定します。この選択は**動作モードとは直交します** — どちらのモードでも任意の集約レベルを使用できます。

#### 3.3.1 トークンレベルの集約

**IS重み:** $w_t = \min(\rho_t, C_{\text{IS}})$ ただし $\rho_t = \frac{\pi_{\text{old}}(a_t|s_t)}{\pi_{\text{rollout}}(a_t|s_t)}$ (decoupled) または $\rho_t = \frac{\pi_{\theta}(a_t|s_t)}{\pi_{\text{rollout}}(a_t|s_t)}$ (bypass/pure IS)

**設定:**
```python
rollout_is = "token"  # IS重み
rollout_rs = "token"  # オプション: 拒否サンプリング
```

**特性:**
- トークンごとに独立した切り捨て
- シーケンスレベルよりも分散が低い（各比率が個別に制限されるため）
- 一般的なしきい値: 1.5 - 5.0
- オプションのバッチ正規化 (§3.6): すべてのトークン重みを正規化して $\mathbb{E}[\tilde{w}_t] = 1$ を確保（分散を低減）

**損失関数 (REINFORCE + トークンIS):**

$$
L_{\text{REINFORCE+TIS}}(\theta) = -\mathbb{E}_t \left[ \text{stopgrad}(w_t) \cdot \log \pi_\theta(a_t|s_t) \cdot A_t \right]
$$

ここで $w_t = \min(\rho_t, C_{\text{IS}})$ は切り捨てられたトークンレベルのIS重みです。stopgrad演算子は、$\nabla_\theta L$ を計算する際に重みを定数として扱うことを保証します（理論的根拠は§3.2.2参照）。この定式化は、PPOクリッピングと組み合わせることも可能です。

#### 3.3.2 シーケンスレベルの集約

**IS重み:** $w_{\text{seq}} = \min\left( \prod_{t \in T} \rho_t, C_{\text{IS}} \right) = \min\left( \exp\left(\sum_{t \in T} \log \rho_t\right), C_{\text{IS}} \right)$ （すべてのトークンにブロードキャスト）

**設定:**
```python
rollout_is = "sequence"  # IS重み
rollout_rs = "sequence"  # オプション: 拒否サンプリング
```

**特性:**
- シーケンス全体にわたる乗法的な集約
- トークンレベルよりも外れ値の影響を受けやすい
- 一般的なしきい値: 2.0 - 10.0
- オプションのバッチ正規化 (§3.6): シーケンス平均に基づいて正規化（重みは1つ/$シーケンス）

**損失関数 (REINFORCE + シーケンスIS):**

$$
L_{\text{REINFORCE+SeqIS}}(\theta) = -\mathbb{E}_t \left[ \text{stopgrad}(w_{\text{seq}}) \cdot \log \pi_\theta(a_t|s_t) \cdot A_t \right]
$$

ここで $w_{\text{seq}}$ はシーケンス内の全トークンにブロードキャストされます。stopgrad演算子は、正しいIS勾配計算を保証します（§3.2.2参照）。この定式化もPPOクリッピングと組み合わせ可能です。

#### 3.3.3 幾何平均集約

**IS重み（拒否のみに使用）:** $\rho_{\text{geo}} = \exp\left( \frac{1}{|T|} \sum_{t \in T} \log \rho_t \right) = \left(\prod_{t \in T} \rho_t\right)^{1/|T|}$ （すべてのトークンにブロードキャスト）

**設定:**
```python
rollout_is = null  # IS重みなし、純粋な拒否
rollout_rs = "geometric"  # 拒否サンプリングのみ
```

**特性:**
- トークンごとの比率の幾何平均
- 算術積（シーケンスレベル）よりも外れ値に敏感
- 一般的なしきい値: 1.0001 - 1.001（シーケンス/トークンレベルよりもタイト）
- **拒否サンプリング専用、IS重み付けには使用されない**

**タイトなしきい値の理由:**
トークン $\rho_t = 1.01$ が100個ある場合:
- 算術積: $\prod_{t=1}^{100} \rho_t = 1.01^{100} \approx 2.7$
- 幾何平均: $(1.01)^{1} = 1.01$

しきい値 1.001 は、平均トークン逸脱が0.1%を超えるシーケンスを拒否することを意味します。

**損失関数 (REINFORCE + 幾何RS):**

$$
L_{\text{GeoRS}}(\theta) = -\mathbb{E}_{(s,a) \mid \text{seq} \in \mathcal{A}_{\text{geo}}} \left[ \sum_{t \in T} \log \pi_\theta(a_t|s_t) \cdot A_t \right]
$$

ここで $\mathcal{A}_{\text{geo}} = \{ \text{seq} : C_{\text{RS-lower}} \leq \rho_{\text{geo}} \leq C_{\text{RS-upper}} \}$ は受理セット（拒否マスク）です。IS重みは使用されないため、stopgradは不要です。この定式化もPPOクリッピングと組み合わせ可能です。

---

### 3.4 拒否サンプリング（RS）

拒否サンプリングは、動作モードと集約レベルの**あらゆる組み合わせ**に追加できます。これは、外れ値の多いトークン/シーケンスを除外するために `response_mask` を変更します。

**設定:**
```python
rollout_rs = "token"  # または "sequence" または "geometric"
rollout_rs_threshold = 2.0  # 上限しきい値
rollout_rs_threshold_lower = 0.5  # 下限しきい値（nullの場合は自動的に逆数になる）
```

**受理セット:**
- **トークンレベル**: $\mathcal{A}_{\text{token}} = \{ t : C_{\text{RS-lower}} \leq \rho_t \leq C_{\text{RS-upper}} \}$
- **シーケンスレベル**: $\mathcal{A}_{\text{seq}} = \{ \text{seq} : C_{\text{RS-lower}} \leq \prod_{t \in T} \rho_t \leq C_{\text{RS-upper}} \}$
- **幾何平均**: $\mathcal{A}_{\text{geo}} = \{ \text{seq} : C_{\text{RS-lower}} \leq \rho_{\text{geo}} \leq C_{\text{RS-upper}} \}$

**特性:**
- IS重み付けとは独立（RSのみを使用してもよい）
- 実効的なサンプルサイズの減少
- 極端な外れ値のフィルタリング

**実装:** [rollout_corr_helper.py](../../verl/trainer/ppo/rollout_corr_helper.py#L80-L188) の `compute_rollout_rejection_mask()`

---

### 3.5 Veto機構

**壊滅的な外れ値**を持つシーケンスを拒否する**独立した**安全層です。

**設定:**
```python
rollout_token_veto_threshold = 1e-4  # null の場合は無効
```

**Veto条件:**

$$
\text{シーケンスを拒否} \iff \exists t \in T \text{ s.t. } \rho_t < C_{\text{veto}}
$$

**特性:**
- 確率がほぼゼロのトークンからの壊滅的な更新を防ぐ
- IS/RS設定とは**独立**（有効であれば常に適用される）
- **未クリップの**トークンごとの比率をチェックする

**実装:** [rollout_corr_helper.py](../../verl/trainer/ppo/rollout_corr_helper.py#L620-L640)

---

### 3.6 バッチ正規化

バッチ内のIS重みを平均1.0に正規化することにより分散を低減するオプションの技術です。

**設定:**
```python
rollout_is_batch_normalize = True  # デフォルト: False
```

**正規化の公式:**

**トークンレベルIS**（§3.3.1）の場合:

$$
\tilde{w}_t = \frac{w_t}{\frac{1}{\sum_{i,t} m_{i,t}} \sum_{i,t} w_{i,t} \cdot m_{i,t}}
$$

ここで $w_{i,t}$ は切り捨てられたトークンIS重み、$m_{i,t}$ は応答マスクであり、正規化は**すべてのトークン**にわたって行われます。

**シーケンスレベルIS**（§3.3.2）の場合:

$$
\tilde{w}_i = \frac{w_i}{\frac{1}{B}\sum_{j=1}^B \bar{w}_j}
$$

ここで $\bar{w}_j = \frac{1}{T_j}\sum_{t=1}^{T_j} w_{j,t} \cdot m_{j,t}$ はシーケンスごとの平均（シーケンス内の全トークンが同じ重みを持ちます）であり、正規化は**シーケンス**にわたって行われます。

**特性:**
- 切り捨ての後に適用され、切り捨てのセマンティクスを維持する
- 各バッチ内で $\mathbb{E}[\tilde{w}] = 1$ を保証
- **集約依存**: トークンレベルはトークン全体で正規化、シーケンスレベルはシーケンス全体で正規化
- マスクされた平均を使用してパディングトークンを尊重する

**メトリクス:**
- `rollout_is_batch_norm_factor`: 適用された正規化係数（正規化前のバッチ平均）

**実装:** [rollout_corr_helper.py](../../verl/trainer/ppo/rollout_corr_helper.py#L401-L421)

---

### 3.7 組み合わせマトリクス

#### 利用可能なプリセットメソッド

| メソッド | モード | ISレベル | RSレベル | 特性 |
|---|---|---|---|---|
| `decoupled_token_is()` | Decoupled | token | - | トークンごとのIS重み |
| `decoupled_seq_is()` | Decoupled | sequence | - | シーケンスレベルのIS重み |
| `decoupled_seq_is_rs()` | Decoupled | sequence | sequence | シーケンスIS + シーケンスRS |
| `decoupled_geo_rs()` | Decoupled | - | geometric + veto | 幾何RS + Veto、IS重みなし |
| `ppo_is_bypass()` | Bypass | - | - | Bypassモード、old_log_probをスキップ |
| `pg_rs()` | Bypass | - | geometric + veto | RS付き方策勾配（IS重みなし） |
| `pg_is()` | Bypass | sequence | - | IS付き方策勾配 |
| `disabled()` | - | - | - | メトリクスのみ、補正なし |

**注:** すべてのプリセットはPPO損失を使用します。`pg_is()` と `pg_rs()` のみの方策勾配（クリッピングなし）を使用します。これらは両方とも `use_policy_gradient=True` が必要です。

#### サポートされている追加の組み合わせ（手動設定）

以下の組み合わせは**完全にサポートされています**が、手動設定が必要です:

**1. トークン IS + トークン RS**
```python
config = RolloutCorrectionConfig(
    rollout_is="token",
    rollout_is_threshold=2.0,
    rollout_rs="token",
    rollout_rs_threshold=2.0,
)
```
**特性:** トークンレベルのIS重み + トークンレベルのRSマスク。

**2. 純粋なトークン RS**
```python
config = RolloutCorrectionConfig(
    rollout_is=None,
    rollout_rs="token",
    rollout_rs_threshold=2.0,
)
```
**特性:** トークンレベルのRSマスクのみ、IS重みなし。

**3. 純粋なシーケンス RS**
```python
config = RolloutCorrectionConfig(
    rollout_is=None,
    rollout_rs="sequence",
    rollout_rs_threshold=2.0,
)
```
**特性:** シーケンスレベルのRSマスクのみ、IS重みなし。

**主要な特性:**
- 任意のIS集約レベル（トークン/シーケンス）をDecoupledモードでもBypassモードでも使用可能
- 拒否サンプリングはいかなる組み合わせにも追加可能
- Vetoは独立しており、いかなる組み合わせにも追加可能
- 幾何平均集約は通常、RS専用（IS重み付けには使用されない）
- 純粋なRS (`pg_rs`) は、純粋な方策勾配（IS重みなし）のためにbypass + 幾何RSと `use_policy_gradient=True` を使用する

### 3.8 一般的な実装上の誤り

#### 不適切なLLM-RL実装（ロールアウト補正なしのPPO）

**理論**: $\pi_{\text{old}} = \pi_{\text{rollout}}$ であると**誤って仮定**し、ロールアウトポリシーを無視する、LLM-RLにおけるナイーブなPPO実装。

**注**: この誤った実装パターンは、[Liu, Li, et al. (2025)](https://yingru.notion.site/When-Speed-Kills-Stability-Demystifying-RL-Collapse-from-the-Training-Inference-Mismatch-271211a558b7808d8b12d403fd15edda) において、LLM-RLシステムにおける学習の不安定化の主な原因として特定され、本ロールアウト補正フレームワークの開発の動機となりました。

**損失関数:**

$$
L_{\text{PPO}}(\theta) = -\mathbb{E}_t \left[ \min\left( r_t(\theta) A_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) A_t \right) \right]
$$

ここで $r_t(\theta) = \frac{\pi_{\theta}(a_t|s_t)}{\pi_{\text{old}}(a_t|s_t)}$ （$\pi_{\text{rollout}}$ を無視している）

**間違いの理由:**
- **$\pi_{\text{rollout}}$ を無視**: 実際の行動ポリシー $\pi_{\text{rollout}}$ ではなく $\pi_{\text{old}}$ を行動ポリシーとして使用している
- **ポリシーの不一致**: LLM-RLでは、ロールアウトは通常、学習と異なる精度/バックエンド/チェックポイントを使用するため、モデルの重みが同じであっても $\pi_{\text{rollout}} \neq \pi_{\text{old}}$ となる
- **PPOのせいではない**: PPO自体は正しいが、仮定が誤っている

**正しい代替案:**
1. **Decoupledモード**: $\pi_{\text{rollout}}$ から $\pi_{\text{old}}$ へのIS補正を伴う3ポリシー
2. **Bypassモード**: $\pi_{\text{rollout}}$ を行動ポリシーと近接ポリシーの両方として使用する2ポリシー
3. **Bypass + 方策勾配モード**: IS/RS補正を伴う2ポリシー、PPOクリッピングなし

---

## 4. オフポリシー診断メトリクス

これらのメトリクスは、オフポリシーのドリフトの深刻度を定量化します。

**注記（表記法について）:** メトリクスでは $\rho_t = \frac{\pi_{\text{old}}(a_t|s_t)}{\pi_{\text{rollout}}(a_t|s_t)}$ を使用します。Bypassモードでは $\pi_{\text{old}} = \pi_{\text{rollout}}$ であるため、メトリクスは $\rho_t = \frac{\pi_{\theta}}{\pi_{\text{rollout}}}$ を使用し、rollout→currentのドリフトを測定します。

### 4.1 KLダイバージェンス

**直接KL推定量:**

$$
\text{KL}(\pi_{\text{rollout}} \| \pi_{\text{old}}) = \mathbb{E}_{t \sim \pi_{\text{rollout}}} \left[ \log \pi_{\text{rollout}}(a_t|s_t) - \log \pi_{\text{old}}(a_t|s_t) \right]
$$

**K3 KL推定量**（代替定式化）:

$$
\text{KL}_{\text{K3}} = \mathbb{E}_{t \sim \pi_{\text{rollout}}} \left[ \rho_t - \log \rho_t - 1 \right]
$$

ここで $\rho_t = \frac{\pi_{\text{old}}(a_t|s_t)}{\pi_{\text{rollout}}(a_t|s_t)}$ です。

### 4.2 パープレキシティ（Perplexity, PPL）

**旧ポリシーのパープレキシティ:**

$$
\text{PPL}_{\text{old}} = \exp\left( -\frac{1}{|T|} \sum_{t \in T} \log \pi_{\text{old}}(a_t|s_t) \right)
$$

**ロールアウトポリシーのパープレキシティ:**

$$
\text{PPL}_{\text{rollout}} = \exp\left( -\frac{1}{|T|} \sum_{t \in T} \log \pi_{\text{rollout}}(a_t|s_t) \right)
$$

**PPL比率**（幾何平均IS重みの逆数）:

$$
\text{PPL}_{\text{ratio}} = \frac{\text{PPL}_{\text{old}}}{\text{PPL}_{\text{rollout}}} = \exp\left( -\frac{1}{|T|} \sum_{t \in T} \log \rho_t \right) = \left(\prod_{t \in T} \rho_t\right)^{-1/|T|}
$$

**解釈:** 1より大きい値は、$\pi_{\text{old}}$ が $\pi_{\text{rollout}}$ よりも観測されたアクションに対して低い確率を割り当てていること（分布シフトが発生していること）を意味します。

### 4.2 カイ二乗ダイバージェンス

IS重み分布の二乗平均を測定します。

**トークンレベル:**

$$
\chi^2_{\text{token}} = \mathbb{E}_{t \sim \pi_{\text{rollout}}} \left[ \rho_t^2 \right] - 1
$$

**シーケンスレベル:**

$$
\chi^2_{\text{seq}} = \mathbb{E}_{\text{seq} \sim \pi_{\text{rollout}}} \left[ \left(\prod_{t \in T} \rho_t\right)^2 \right] - 1
$$

**解釈:**
- $\chi^2 = 0$: ポリシーは同一
- $\chi^2 > 0$: より大きな値は、より深刻なオフポリシー分布シフトを示唆します

**実装:** [rollout_corr_helper.py](../../verl/trainer/ppo/rollout_corr_helper.py#L670-L776) の `compute_offpolicy_metrics()`

---

## 5. 要約と決定ガイド

### 5.1 メソッドの要約表

| メソッド | 理論 | ポリシー数 | PPOクリップ | IS補正 | 正確性 | 速度 |
|--------|--------|----------|----------|---------------|-------------|-------|
| `pg_is` | オフポリシーREINFORCE | 2 ($\text{rollout}, \theta$) | ❌ | ✅ シーケンスレベル | ✅ 正しい | **高速** |
| `pg_rs` | 純粋PG + 幾何RS | 2 ($\text{rollout}, \theta$) | ❌ | 拒否のみ | ✅ 正しい | **高速** |
| ナイーブLLM-RL | 不正なPPO使用 | 2 ($\text{old}, \theta$) | ✅ | ❌ | ⚠️ 不正確 | 標準的 |
| `ppo_is_bypass` | PPO（rolloutをproxに） | 2 ($\text{rollout}, \theta$) | ✅ | ❌ | ✅ 正しい | **高速** |
| `decoupled_token_is` | Decoupled PPO | 3 ($\text{rollout}, \text{old}, \theta$) | ✅ | ✅ トークンレベル | ✅ 正しい | 標準的 |
| `decoupled_seq_is` | Decoupled PPO | 3 ($\text{rollout}, \text{old}, \theta$) | ✅ | ✅ シーケンスレベル | ✅ 正しい | 標準的 |
| `decoupled_seq_is_rs` | Decoupled PPO + RS | 3 ($\text{rollout}, \text{old}, \theta$) | ✅ | ✅ + 拒否 | ✅ 正しい | 標準的 |
| `decoupled_geo_rs` | Decoupled PPO + Geo RS | 3 ($\text{rollout}, \text{old}, \theta$) | ✅ | 拒否のみ | ✅ 正しい | 標準的 |

### 5.2 シナリオ別のメソッド特性

**オフポリシーの深刻度:**
- **軽微**（同じチェックポイント、わずかな違い）: `ppo_is_bypass` は $\pi_{\text{rollout}}$ を近接ポリシーとして使用（$\pi_{\text{rollout}} \neq \pi_{\text{old}}$ の場合にナイーブな実装は数学的に不正確だが、本フレームワークでは $\pi_{\text{old}} = \pi_{\text{rollout}}$ であり数学的に正しい）
- **中程度**（非同期ワーカー、わずかな陳腐化）: `decoupled_token_is` はトークンごとのIS補正と分離された近接ポリシーを提供
- **深刻**（リプレイバッファ、古いデータ）: `decoupled_seq_is` および `decoupled_seq_is_rs` は、オプションの拒否サンプリングを伴うシーケンスレベルのIS補正を提供

**アルゴリズムの特性:**
- **バッチサイズ不変性**: 3ポリシーを持つDecoupledモード（`decoupled_token_is`、`decoupled_seq_is`）が達成
- **計算効率**: Bypassモード (`ppo_is_bypass`) は `old_log_prob` の計算をスキップ
- **純粋な方策勾配**: `pg_is` はPPOクリッピングなしでオフポリシーREINFORCEを実装

### 5.3 Decoupled Mode 対 Bypass Mode

**Decoupled Mode**（`old_log_prob` を分離して計算）:
- 3ポリシーによる完全なDecoupled PPOを実装（数学的に正しい）
- Drift 1 (rollout→old) と Drift 2 (old→current) を分離して測定・補正
- バッチサイズ不変性を達成し、陳腐なデータを効率的に利用可能
- 正確なオフポリシーメトリクスの監視が可能

**Bypass Mode**（$\pi_{\text{old}} = \pi_{\text{rollout}}$ を設定）:
- $\pi_{\text{rollout}}$ を行動ポリシーおよび近接ポリシーとして使用（数学的に正しい）
- 計算効率: 追加の `old_log_prob` 計算をスキップ
- 近接ポリシーがデータ収集ポリシーに依存するため、バッチサイズ不変性は達成されない

---

## 6. 実装リファレンス

- **[ロールアウト補正の使用ガイド](rollout_corr.md)** - 実装とトラブルシューティングの実際の設定
- **Config:** [verl/trainer/config/algorithm.py](../../verl/trainer/config/algorithm.py)
- **IS/RSヘルパー:** [verl/trainer/ppo/rollout_corr_helper.py](../../verl/trainer/ppo/rollout_corr_helper.py)
- **PPO損失:** [verl/trainer/ppo/core_algos.py](../../verl/trainer/ppo/core_algos.py)
- **テスト:** [tests/trainer/ppo/test_rollout_corr.py](../../tests/trainer/ppo/test_rollout_corr.py)

---

## 参考文献

- **Williams, R. J. (1992).** "Simple statistical gradient-following algorithms for connectionist reinforcement learning." *Machine Learning*, 8(3-4), 229-256. https://doi.org/10.1007/BF00992696
- **Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017).** "Proximal policy optimization algorithms." *arXiv preprint arXiv:1707.06347.* https://arxiv.org/abs/1707.06347
- **Hilton, J., Cobbe, K., & Schulman, J. (2021).** "Batch size-invariance for policy optimization." *arXiv preprint arXiv:2110.00641.* https://arxiv.org/abs/2110.00641
  - Decoupled PPOを導入: 近接ポリシー（方策更新規模の制御用）と行動ポリシー（オフポリシー補正用）を分離し、バッチサイズ不変性を達成
- **Liu, J., Li, Y., et al. (2025).** "When Speed Kills Stability: Demystifying RL Collapse from the Training-Inference Mismatch"
  - ブログ記事: https://yingru.notion.site/When-Speed-Kills-Stability-Demystifying-RL-Collapse-from-the-Training-Inference-Mismatch-271211a558b7808d8b12d403fd15edda