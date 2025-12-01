# 近傍ポリシー最適化 (Proximal Policy Optimization, PPO)

最終更新日: 2025/06/19.

近傍ポリシー最適化 (PPO) は、強化学習におけるポリシー勾配法の一派であり、2017年に OpenAI によって提案されました。PPO は、シンプルさ、安定性、パフォーマンスのバランスを取っており、大規模言語モデルのファインチューニングを含む、現代の強化学習アプリケーションで最も広く使用されているアルゴリズムの 1 つです。

REINFORCE や Vanilla Policy Gradient などの従来のポリシー勾配法が抱える問題点:

- 高い分散とサンプル効率の低さ。
- 大きなポリシー更新による不安定性。

PPO は、2次導関数を必要とせずに大きな更新を回避するためのクリップされた代理目的関数 (clipped surrogate objective) を使用することで、この問題に対処します。

PPO に関する詳細な技術的情報については、[OpenAI spinning up チュートリアル](https://spinningup.openai.com/en/latest/algorithms/ppo.html)の導入部分と、論文 [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) を参照することをお勧めします。

## 主要コンポーネント

- アクター・クリティック・アーキテクチャ: PPO は、アクターモデル (ポリシー) とクリティックモデル (価値関数) の両方を必要とします。これは、クリティックモデルを必要としない GRPO や RLOO などの他のアルゴリズムとは異なります。

- 一般化アドバンテージ推定 (Generalized Advantage Estimation, GAE): PPO は、アドバンテージ値を計算するために GAE を使用します。これにより、バイアスを低く保ちながら、ポリシー勾配推定値の分散を低減するのに役立ちます。

- クリッピングされた代理目的関数: PPO の中核は、ポリシーの更新を制限するクリップされた代理目的関数を通じて実装されます。

## 設定 (Configuration)

`micro_batch_size` を含むすべての設定は、GPU の OOM (Out Of Memory) を回避するために、フォワードパスまたはバックワードパスごとの最大サンプル数またはトークン数を設定するために使用されます。この値は、アルゴリズムや収束の動作を変更すべきではありません。

ほとんどのクリティック設定はアクターの設定と似ています。クリティックモデルは以下の図では省略されています。

![image](https://github.com/user-attachments/assets/16aebad1-0da6-4eb3-806d-54a74e712c2d)

- `data.train_batch_size`: サンプルされた軌道/ロールアウトのセットを生成するために使用されるプロンプトのグローバルバッチサイズです。応答/軌道の数は `data.train_batch_size * actor_rollout.ref.rollout.n` となります。

- `actor_rollout_ref.actor.ppo_mini_batch_size`: サンプルされた軌道のセットは、PPO アクターの更新のために batch_size=`ppo_mini_batch_size` で複数のミニバッチに分割されます。`ppo_mini_batch_size` は、すべてのワーカーにわたるグローバルサイズです。

- `critic.ppo_mini_batch_size`: サンプルされた軌道のセットは、PPO クリティックの更新のために batch_size=`ppo_mini_batch_size` で複数のミニバッチに分割されます。`ppo_mini_batch_size` は、すべてのワーカーにわたるグローバルサイズです。

- `actor_rollout_ref.actor.clip_ratio`: PPO のクリップ範囲です。デフォルト値は 0.2 です。

- `actor_rollout_ref.actor.ppo_epochs`: アクターに対して、1 セットのサンプルされた軌道に対して実行される PPO 更新の回数 (エポック数) です。

- `critic.ppo_epochs`: クリティックに対して、1 セットのサンプルされた軌道に対して実行される PPO 更新の回数 (エポック数) です。デフォルトは `actor_rollout_ref.actor.ppo_epochs` です。

- `algorithm.gemma`: 割引係数 (discount factor)。

- `algorithm.lam`: GAE 推定器におけるバイアスと分散のトレードオフを行うラムダ項です。

- `algorithm.adv_estimator`: `gae`, `grpo`, `reinforce_plus_plus`, `reinforce_plus_plus_baseline`, `rloo` をサポートします。

## 高度な拡張機能

### KLダイバージェンス制御

ポリシーが参照ポリシーから離れすぎるのを防ぐためのオプションです。KL ペナルティによる報酬 (KL reward penalty) と KL 損失 (KL loss) の 2 つのメカニズムが利用可能です。詳細については、[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) を参照してください。

KL ダイバージェンス制御のために KL 損失を使用するためのオプション:

- `actor_rollout_ref.actor.use_kl_loss`: アクターで KL 損失を使用するかどうかを制御します。これを使用する場合、報酬関数内では KL を適用しません。デフォルトは False です。

- `actor_rollout_ref.actor.kl_loss_coef`: KL 損失の係数です。デフォルトは 0.001 です。

- `actor_rollout_ref.actor.kl_loss_type`: `kl(k1)`, `abs`, `mse(k2)`, `low_var_kl(k3)`, および `full` をサポートします。末尾に `+` を付加する (例: `'k1+'` や `'k3+'`) と、KL 値の推定にかかわらず、勾配推定値を偏りなくするために `k2` を適用するようストレートスルーが適用されます (詳細については https://github.com/volcengine/verl/pull/2953#issuecomment-3162113848 を参照)。アクターポリシーと参照ポリシー間の KL ダイバージェンスの計算方法については、このブログ投稿で詳細な分析を参照してください: http://joschu.net/blog/kl-approx.html

報酬内での KL ペナルティを使用するためのオプション:

- `algorithm.use_kl_in_reward`: 報酬内での KL ペナルティを有効にするかどうかを制御します。デフォルトは False です。

- `algorithm.kl_penalty`: $\text{kl(k1)}$, $\text{abs}$, $\text{mse(k2)}$, $\text{low\_var\_kl(k3)}$、および $\text{full}$ をサポートします。これは、アクターと参照ポリシー間の KL ダイバージェンスを計算する方法を定義します。特定のオプションについては、`core_algos.py` の `kl_penalty` を参照してください。このブログ投稿で詳細な分析を参照してください: http://joschu.net/blog/kl-approx.html

- `algorithm.kl_ctrl.kl_coef`: 報酬内 KL ペナルティの (初期) 係数です。デフォルトは 0.001 です。
- `algorithm.kl_ctrl.type`: FixedKLController の場合は `'fixed'`、AdaptiveKLController の場合は `'adaptive'` です。
- `algorithm.kl_ctrl.horizon`: AdaptiveKLController の詳細についてはソースコードを参照してください。
- `algorithm.kl_ctrl.target_kl`: AdaptiveKLController の詳細についてはソースコードを参照してください。

### Dual-clip PPO (デュアルクリップ PPO)

Dual-Clip PPO は、アドバンテージが負の場合にポリシー比率に下限を適用するアプローチを導入します。これにより、大きな比率が乗算された場合でも、指定された下限を超えることがなくなります。

![image](https://github.com/user-attachments/assets/fc232181-d8b0-4307-8dd2-4dc0a4c1c139)

- `actor_rollout_ref.actor.clip_ratio_c`: Dual-clip PPO の下限値です。デフォルトは 3.0 です。

## 参照例

Qwen2.5 トレーニングログとコマンド: [link](https://github.com/eric-haibin-lin/verl-data/blob/experiments/gsm8k/Qwen2.5-0.5B-bsz256_2-prompt1024-resp512-0.567.log)

```bash
bash run_gemma.sh
  trainer.n_gpus_per_node=1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  trainer.logger=console \
  critic.model.path=Qwen/Qwen2.5-0.5B-Instruct \
  actor_rollout_ref.model.path=Qwen/Qwen2.5-0.5B-Instruct \
  data.train_batch_size=256 \
  actor_rollout_ref.actor.ppo_mini_batch_size=64 \
  actor_rollout_ref.actor.ppo_micro_batch_size=2 \
  critic.ppo_micro_batch_size=2
```

verl v0.2 を使用した参照パフォーマンス:

| モデル                          | 手法          | スコア | リンク                                                                                           |
|-------------------------------|------------------|-------|------------------------------------------------------------------------------------------------|
| Qwen/Qwen2.5-0.5B-Instruct     | 事前学習済みモデル | 36.4  | [Qwen Blog](https://qwenlm.github.io/blog/qwen2.5-llm/)                                        |
| Qwen/Qwen2.5-0.5B-Instruct     | PPO              | 56.7  | [PPO コマンドとログ](https://github.com/eric-haibin-lin/verl-data/blob/experiments/gsm8k/Qwen2.5-0.5B-bsz256_2-prompt1024-resp512-0.567.log) |