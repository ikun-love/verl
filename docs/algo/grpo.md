```rst
.. _group_relative_policy_optimization:

グループ相対方策最適化 (GRPO)

最終更新日: 05/31/2025.

強化学習において、PPOのような古典的なアルゴリズムは、アクションの価値を推定するための「クリティック（批判者）」モデルに依存しており、学習プロセスを導きます。しかし、このクリティックモデルの訓練には多くのリソースが必要になる場合があります。

GRPO は、分離されたクリティックモデルを不要にすることで、このプロセスを簡素化します。代わりに、以下のように動作します。
- グループサンプリング: 特定の問題に対し、モデルは複数の可能な解を生成し、「グループ」を形成します。
- 報酬の割り当て: 各解は評価され、その正しさや品質に基づいて報酬が割り当てられます。
- ベースラインの計算: グループの平均報酬がベースラインとして機能します。
- 方策の更新: モデルは、各解の報酬をグループベースラインと比較することでパラメータを更新し、平均を上回る解を強化し、平均を下回る解を抑制します。

このアプローチは、分離された価値推定モデルの訓練を回避することにより、計算オーバーヘッドを削減し、学習プロセスをより効率的にします。詳細については、元の論文 `DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models <https://arxiv.org/pdf/2402.03300>`_ を参照してください。

.. rubric:: 主要コンポーネント

- 価値関数なし (クリティックレス): PPOとは異なり、GRPOは分離された価値ネットワーク (クリティック) を訓練しません。
- グループサンプリング (グループ化されたロールアウト): 入力ごとに1つのロールアウトを評価する代わりに、GRPOは現在の方策から各プロンプトに対して複数の完成形 (応答) を生成します。この一連の完成形がグループとして参照されます。
- 相対報酬: 各グループ内で、完成形はスコアリングされ (例: 正確性に基づく)、報酬はグループに対して正規化されます。

.. rubric:: 設定

`micro_batch_size` を含むすべての設定は、GPU OOM (Out Of Memory) を回避するために、フォワードパスまたはバックワードパスごとの最大サンプル数またはトークン数を設定するために使用され、その値はアルゴリズム/収束の挙動を変更すべきではありません。

多くの設定が `ppo_` プレフィックスで始まりますが、GRPOの訓練ループはPPO (クリティックなし) のループと類似しているため、これらは verl 内の異なる強化学習アルゴリズム全体で機能します。

.. image:: https://github.com/user-attachments/assets/16aebad1-0da6-4eb3-806d-54a74e712c2d

- ``actor_rollout.ref.rollout.n``: プロンプトごとに n 回サンプリングします。デフォルトは 1 です。GRPOの場合、グループサンプリングのためにこれを 1 より大きい値に設定してください。

- ``data.train_batch_size``: サンプルされた一連の軌跡/ロールアウトを生成するために使用されるプロンプトのグローバルバッチサイズです。応答/軌跡の数は ``data.train_batch_size * actor_rollout.ref.rollout.n`` になります。

- ``actor_rollout_ref.actor.ppo_mini_batch_size``: サンプルされた軌跡のセットは、PPOアクター更新のために batch_size が ppo_mini_batch_size の複数のミニバッチに分割されます。この ppo_mini_batch_size は、すべてのワーカーにわたるグローバルサイズです。

- ``actor_rollout_ref.actor.ppo_epochs``: サンプルされた軌跡の1セットに対するGRPO更新のエポック数。

- ``actor_rollout_ref.actor.clip_ratio``: GRPOのクリップ範囲。デフォルトは 0.2 です。

- ``algorithm.adv_estimator``: デフォルトは ``gae`` です。これを ``grpo`` に設定してください。

- ``actor_rollout_ref.actor.loss_agg_mode``: デフォルトは ``"token-mean"`` です。オプションには、``"token-mean"``、``"seq-mean-token-sum"``、``"seq-mean-token-mean"`` が含まれます。元のGRPO論文ではサンプルレベルの損失 (``seq-mean-token-mean``) が採用されていますが、これは長いCoTシナリオでは不安定になる可能性があります。verl で提供されているすべてのGRPOサンプルスクリプトでは、損失集約のデフォルト設定として ``"token-mean"`` が使用されます。

KLペナルティを報酬に加える代わりに、GRPOはKLダイバージェンスを訓練された方策と参照方策との間に直接損失に追加することにより正則化を行います。

- ``actor_rollout_ref.actor.use_kl_loss``: アクターでKL損失を使用する場合に設定します。使用する場合、報酬関数でKLを適用しません。デフォルトは False です。GRPOの場合、これを True に設定してください。

- ``actor_rollout_ref.actor.kl_loss_coef``: KL損失の係数。デフォルトは 0.001 です。

- ``actor_rollout_ref.actor.kl_loss_type``: ``kl(k1)``、``abs``、``mse(k2)``、``low_var_kl(k3)``、および ``full`` をサポートします。末尾に '+' を追加する (例: ``'k1+'`` および ``'k3+'``) と、KL値の推定に関わらず ``k2`` を適用してバイアスのない勾配推定を可能にします (詳細については `https://github.com/volcengine/verl/pull/2953#issuecomment-3162113848` を参照)。アクターと参照方策間のKLダイバージェンスの計算方法については、このブログ投稿で詳細な分析を参照してください: `http://joschu.net/blog/kl-approx.html`

.. _adr_drgrpo:

.. rubric:: 高度な拡張

.. _drgrpo:

### DrGRPO

`Understanding R1-Zero-Like Training: A Critical Perspective <https://arxiv.org/pdf/2503.20783>`_ では、GRPOに最適化バイアスが存在し、特に誤った出力に対して人工的に長い応答につながることが指摘されています。この非効率性は、GRPOがグループベースの報酬正規化を使用してアドバンテージを計算する方法に起因します。代わりに、DrGRPOはトークンレベルの損失を集計し、グローバル定数で正規化することで長さのバイアスを排除します。

DrGRPOを有効にするには、他のすべてのパラメータをGRPOのものと同じにして、以下を設定します。

- ``actor_rollout_ref.actor.loss_agg_mode``: ``"seq-mean-token-sum-norm"`` に設定し、seq次元の平均化を無効にします。
- ``actor_rollout_ref.actor.loss_scale_factor``: (オプション) 訓練全体で一貫した正規化を保証するために、定数値 (例: 最大応答長) に設定します。設定しない場合、現在のバッチの応答長を使用します。
- ``actor_rollout_ref.actor.use_kl_loss``: DrGRPOの場合、False に設定してください。
- ``algorithm.norm_adv_by_std_in_grpo``: False に設定し、標準偏差による正規化を無効にします。

.. rubric:: 参照例

Qwen2.5 GRPO 訓練ログとコマンド: `link <https://github.com/eric-haibin-lin/verl-data/blob/experiments/gsm8k/qwen2-7b-fsdp2.log>`_

::

    bash examples/grpo_trainer/run_qwen3-8b.sh

参照パフォーマンスについては、`https://verl.readthedocs.io/en/latest/algo/baseline.html` を参照してください。
```