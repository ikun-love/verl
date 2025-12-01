# GPG: Group Policy Gradient（グループポリシー勾配）

最終更新日: 07/03/2025.

Group Policy Gradient (GPG) は、教師ありファインチューニングや複雑なテクニックに頼ることなく、大規模言語モデル（LLM）の推論能力を向上させる、ミニマリストな強化学習（RL）手法です。GPG は、従来のポリシー勾配法を見直し、RLの目的関数を直接最適化します。具体的には、サロゲート損失、KLペナルティ、クリティック（価値関数）、参照モデル（リファレンスモデル）を用いません。GRPO（Group Relative Policy Optimization）と比較して、GPGはよりシンプルで効率的であり、多くのタスクでより良い結果を達成します。詳細については、元の論文 [GPG: A Simple and Strong Reinforcement Learning Baseline for Model Reasoning](https://arxiv.org/abs/2504.02546) を参照してください。

## 主要コンポーネント
- 修正されたアドバンテージ関数を使用することで、ポリシー勾配の精度とトレーニング効率を向上させます。
- クリティックモデルと参照モデルを排除し、KLダイバージェンス制約を回避することにより、Group Relative Policy Optimization (GRPO) と比較してトレーニングプロセスが大幅に簡素化されます。

## 設定
フレームワーク内で GPG を設定するには、以下の YAML 設定を使用します。

```yaml
algorithm:
  adv_estimator: gpg 
actor_rollout_ref:
  actor:
    policy_loss:
      loss_mode: "gpg"
```

## 高度な拡張
GPG はモデル推論のためのシンプルかつ強力なベースラインです。元の形式では KL 損失の使用を避けていますが、KL 損失を使用することでパフォーマンスをさらに向上させることが可能です。

```yaml
algorithm:
  adv_estimator: gpg
actor_rollout_ref:
  actor:
    use_kl_loss: True # KL正則化を有効化
    kl_loss_coef: 0.01
    policy_loss:
      loss_mode: "gpg"
```