Verl LLM ベストプラクティス（DAPO + Qwen3-235B）
===================================================

最終更新日: 2025/11/03。

目的
----

本ガイドでは、DAPO トレーニングと Qwen3-235B を具体的な例として使用します。最適化目的関数に現れるすべてのパラメータを分解し、Verl の設定項目に対応付け、フィールドテスト済みの推奨事項を共有することで、ユーザーが自身のワークロードに適した合理的な設定を導き出せるようにします。

.. note::

   1. 本ガイドでは、ここで議論する DAPO 実験を再現するために必要なパラメータのサブセットのみを扱います。完全なリストについては、Verl のソースツリーにある ``config`` コンポーネントを参照してください: https://github.com/volcengine/verl/tree/main/verl/trainer/config
   2. PPO および GRPO は KL 制約付きポリシーを導入するため、以下の説明にはその設定を含めます。ここで言及するすべての構成は、KL ペナルティで拡張された DAPO パイプラインとして扱うことができます。

最適化目的関数
----------------

DAPO 目的関数
~~~~~~~~~~~~~~

.. math::

   \begin{aligned}
   \mathcal{J}_{\mathrm{DAPO}}(\theta)= & \mathbb{E}_{(q, a) \sim \mathcal{D},\left\{o_i\right\}_{i=1}^G \sim \pi_{\theta_{\text {old }}}(\cdot \mid q)} \
    {\left[\frac{1}{\sum_{i=1}^G\left|o_i\right|} \sum_{i=1}^G \sum_{t=1}^{\left|o_i\right|} \min \left(r_{i, t}(\theta) \hat{A}_{i, t}, \operatorname{clip}\left(r_{i, t}(\theta), 1-\varepsilon_{\text {low }}, 1+\varepsilon_{\text {high }}\right) \hat{A}_{i, t}\right)\right] } \\
   \end{aligned}

.. math::
   \text { s.t. } \quad 0<\mid\left\{o_i \mid \text { is_equivalent }\left(a, o_i\right)\right\} \mid<G,

.. math::

   \text {where} \quad r_{i, t}(\theta)=\frac{\pi_\theta\left(o_{i, t} \mid q, o_{i,<t}\right)}{\pi_{\theta_{\text {old }}}\left(o_{i, t} \mid q, o_{i,<t}\right)}, \quad \hat{A}_{i, t}=\frac{R_i-\operatorname{mean}\left(\left\{R_i\right\}_{i=1}^G\right)}{\operatorname{std}\left(\left\{R_i\right\}_{i=1}^G\right)}

GRPO 目的関数
~~~~~~~~~~~~~~

.. math::

   \begin{aligned}
   \mathcal{J}_{G R P O}(\theta) & =\mathbb{E}_{q \sim P(Q),\left\{o_i\right\}_{i=1}^G \sim \pi_{\theta_{\text {old }}}(O \mid q)} \
   \frac{1}{G} \sum_{i=1}^G \frac{1}{\left|o_i\right|} \sum_{t=1}^{\left|o_i\right|}\left\{\min \left[\frac{\pi_\theta\left(o_{i, t} \mid q, o_{i,<t}\right)}{\pi_{\theta_{\text {old }}}\left(o_{i, t} \mid q, o_{i,<t}\right)} \hat{A}_{i, t}, \operatorname{clip}\left(\frac{\pi_\theta\left(o_{i, t} \mid q, o_{i,<t}\right)}{\pi_{\theta_{\text {old }}}\left(o_{i, t} \mid q, o_{i,<t}\right)}, 1-\varepsilon, 1+\varepsilon\right) \hat{A}_{i, t}\right]-\beta \mathbb{D}_{K L}\left[\pi_\theta \| \pi_{r e f}\right]\right\},
   \end{aligned}

表記法の概要
-------------

:math:`(q,a)\sim D`
  - :math:`D` はトレーニングデータセットを表します。各サンプルについて、:math:`q` は入力プロンプト（数学タスクの場合は質問）であり、:math:`a` は最終的な出力（中間的な推論ステップを含まないことが多い）です。

:math:`G`
  - グループサイズ。プロンプトごとに :math:`G` 個の独立した応答をサンプリングします。

:math:`\theta`
  - アクターモデルのパラメータ。

:math:`\pi`
  - ロールアウトバックエンド（vLLM、sglang など）とすべての生成ハイパーパラメータをまとめたサンプリング戦略。LLM はトークンを自己回帰的に生成するため、ロールアウトが実行時間を支配します。したがって、バックエンド固有のチューニングが重要になります。

:math:`\pi_\theta`
  - パラメータ :math:`\theta` を用いて :math:`\pi` をインスタンス化したアクターポリシー。

:math:`\hat{A}_{i,t}`
  - グループ内の :math:`i` 番目のサンプルにおける、タイムステップ :math:`t` での優位性（Advantage）。

:math:`R_i`
  - グループ内の :math:`i` 番目のサンプルに割り当てられた報酬。

:math:`\mathbb{D}_{KL}`
  - 2 つのポリシー間の KL ダイバージェンス。

:math:`\beta`
  - KL 項の重み付け係数。

:math:`\pi_{old}`
  - フリーズされた「古い」ポリシー。 :math:`\texttt{train_batch_size}` サンプルごとに更新されます。

:math:`\pi_{ref}`
  - KL ダイバージェンスの計算に使用される参照ポリシー。

:math:`o_i, |o_i|`
  - :math:`o_i` は :math:`i` 番目のプロンプトに対する生成された出力シーケンスであり、:math:`|o_i|` はそのトークン長です。

:math:`\pi_\theta(o_{i,t} \mid q_i, o_{i,<t})`
  - パラメータ :math:`\theta` の下で、プロンプト :math:`q_i` とそれ以前に生成されたプレフィックス :math:`o_{i,<t}` が与えられたときに、タイムステップ :math:`t` でトークン :math:`o_{i,t}` を放出する確率。実際には、ロールアウトエンジンはまず完全な応答を生成し、その後、各モデルのプロンプトと出力を連結します。アテンションマスクを使用すると、すべてのトークン確率を 1 回のパスで計算できます。

:math:`\varepsilon_{low}` および :math:`\varepsilon_{high}`
  - 重要度サンプリングの下限および上限クリッピング境界。DAPO はクリップ高戦略を採用しているため、過剰なポリシー更新を防ぐために上限と下限が異なります。

パラメータリファレンス
-------------------

:math:`(q,a)\sim D`
  - ``data.train_files`` / ``data.val_files``:
    トレーニングおよび検証データセット。これらは ``.parquet`` として保存されている必要があります。``examples/data_preprocess`` の下の変換スクリプトを使用し、``data_source`` が対応する報酬関数を実装していることを確認してください。HuggingFace データセット ``BytedTsinghua-SIA/DAPO-Math-17k`` を再利用することもできます。
  - ``data.prompt_key``:
    プロンプトのカラム名。スキーマがより明確でない限り、デフォルトの ``prompt`` を保持します。
  - ``data.max_prompt_length``:
    プロンプト長の論理上限。コーパス内の最長プロンプトをカバーするように設定します。ロングテールサンプルにより値が大きくなりすぎる場合は、値を下げて ``data.truncation`` と組み合わせます。
  - ``data.truncation``:
    長すぎる入力に対するポリシー（左/右を切り捨てる、またはエラーを発生させる）。ほとんどの実行では ``left`` が機能します。トレーニングログで大きな ``clip_ratio`` と低いメトリクスが表示された場合は、``data.max_prompt_length`` を増やすか、データをクリーンアップします。厳密な検証が必要な場合は ``error`` に設定します。

:math:`G`
  - ``actor_rollout_ref.rollout.n``:
    プロンプトごとの生成数。一般的な値: GRPO は 64、DAPO は 16。

:math:`\theta`
  - ``actor_rollout_ref.model.path``:
    HuggingFace 互換形式でのアクターチェックポイントのパス。
  - ``actor_rollout_ref.actor.megatron.use_mbridge``:
    モデルが Megatron でトレーニングされた場合に mbridge 形式変換を有効にします。最新の mbridge リリースを使用してください: https://github.com/ISEEKYAN/mbridge.

:math:`\pi`
  - ``actor_rollout_ref.rollout.name``:
    ロールアウトバックエンド。Verl は現在 ``vllm`` と ``sglang`` をサポートしています。インフラストラクチャに応じてベンチマークとチューニングを行ってください。
  - ``actor_rollout_ref.rollout.response_length`` / ``data.max_response_length``:
    最大生成トークン数（ロールアウト設定が優先されます）。値を大きくすると品質が向上しますが、メモリ消費量とレイテンシが増加します。``clip_ratio`` を監視してください。0.1 を超える値は、過剰に切り捨てていることを示すことがよくあります。
  - ``actor_rollout_ref.rollout.gpu_memory_utilization``:
    ロールアウト中のターゲット GPU メモリ使用率。OOM (Out of Memory) を引き起こさない限り、可能な限り高く設定します。パラメータ/勾配/オプティマイザのオフロードが有効な場合、0.8–0.9 が一般的です。
  - ``actor_rollout_ref.rollout.tensor_model_parallel_size``:
    推論エンジンのテンソル並列度。KV キャッシュ容量を拡大するために TP を徐々に増やし、特に TP > 8 の場合は通信コストに注意してください。(memory\_per\_gpu * gpu\_memory\_utilization * TP) > 2 * model\_parameters (bf16/fp16) を確実に満たしてください。
  - ``actor_rollout_ref.rollout.temperature`` / ``top_p`` / ``top_k``:
    ロールアウトのサンプリングノブ。十分なランダム性を維持します。``temperature=1.0``、``top_p=1.0``、``top_k=-1`` は良いデフォルト値です。
  - ``actor_rollout_ref.rollout.val_kwargs.temperature`` / ``top_p`` / ``top_k`` / ``do_sample`` / ``n``:
    検証用のサンプリングオプション。繰り返し思考の連鎖を防ぐために ``temperature > 0`` を設定します。小規模なテストセット（例: AIME24）の場合、分散を減らすために ``n`` を上げます（64 が一般的な選択肢）。実用的な開始点は ``temperature=1.0``、``top_p=0.7``、``top_k=-1``、``do_sample=True``、``n=1`` であり、その後必要に応じて ``n`` を増やします。
  - ``+actor_rollout_ref.rollout.engine_kwargs.vllm.*`` / ``+actor_rollout_ref.rollout.engine_kwargs.sglang.*``:
    ``+`` 構文を介して注入される追加のバックエンドオプション。正確なセマンティクスについてはバックエンドのドキュメントを参照してください。一部のスイッチ（例: ``pipeline_parallel_size``）はまだサポートされていない場合があります。TP=32 の場合、``enable_expert_parallel=True`` は DeepSeek-V3 のロールアウトを逆に遅くする可能性があるため、注意深くベンチマークしてください。

:math:`\pi_\theta`
  - ``data.train_batch_size``:
    トレーニングイテレーションごとの合計バッチサイズ。各ロールアウトは ``train_batch_size * n`` 個のサンプルを生成します。値を大きくするとロールアウト数が減少しますが、オフポリシーのドリフトが増加します。
  - ``actor_rollout_ref.actor.ppo_mini_batch_size``:
    最適化ステップごとのミニバッチサイズ。標準的なディープラーニングワークロードと同じ方法でチューニングします。
  - ``actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu``:
    1 つの GPU グループでフォワードパスごとに処理されるサンプル数（Megatron グループは TP * PP * CP 個の GPU で構成されます）。``ppo_mini_batch_size`` 以下の値にし、メモリが許す限り大きく保ちます。
  - ``actor_rollout_ref.actor.use_dynamic_bsz``:
    動的バッチサイズ設定を有効にし、シーケンス長に適応させ、スループットを向上させます。
  - ``actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu``:
    動的バッチ処理下で対数確率を計算する際の、GPU ごとの最大トークン数。切り捨てを防ぐために、``max_prompt_length + max_response_length`` の少なくとも倍数に設定します。
  - Megatron 並列パラメータ（``pipeline_model_parallel_size`` / ``tensor_model_parallel_size`` / ``expert_model_parallel_size`` / ``expert_tensor_parallel_size`` / ``context_parallel_size``）:
    メモリとネットワークの制約に合わせて PP/TP/EP/ETP/CP のバランスを取ります。bf16/fp16 では、各パラメータは約 ``2 / TP`` バイトを消費します。FP32 マスターウェイトを保持する場合やオプティマイザのオフロードをスキップする場合は、Adam 用にさらに 4–8 バイトを確保してください。活性化は ``micro_batch_size × sequence_length × hidden_size`` に比例し、勾配チェックポイント、動的バッチ、またはオフロードによって緩和できます。まず TP の増加を優先し、必要に応じて PP を追加し、CP でシーケンス容量を拡張し、MoE モデルの場合は EP/ETP を TP と一致させ、制約の厳しいクラスタではオフロードと組み合わせて DP を最小限に抑えます。常にハードウェアのトポロジーと通信コストに合わせて設定を調整してください。
  - ``actor_rollout_ref.model.use_fused_kernels``:
    サポートされているモデルで Verl の融合カーネルを有効にして、追加のパフォーマンスを引き出します。

:math:`\hat{A}_{i,t}`
  - ``algorithm.adv_estimator``:
    アドバンテージ推定器。DAPO/GRPO の場合は ``grpo`` に設定します。

:math:`R_i`
  - ``reward_model.reward_manager``:
    報酬集約戦略。DAPO の場合は ``dapo``、GRPO の場合は ``naive`` を使用します。

:math:`D_{KL}`
  - ``algorithm.use_kl_in_reward``:
    報酬に KL 項を追加するかどうか。PPO の場合は ``True``、GRPO および DAPO の場合は ``False``。
  - ``actor_rollout_ref.actor.use_kl_loss``:
    KL 損失項を含めるかどうか。PPO の場合は ``False``、GRPO の場合は ``True``、DAPO の場合は ``False``。

:math:`\beta`
  - ``actor_rollout_ref.actor.kl_loss_coef``:
    KL 損失の重み。0.001 程度から開始します。値を大きくすると報酬ハッキングを抑制しますが、探索が減少します。
  - ``algorithm.kl_ctrl.kl_coef``:
    報酬内で適用される KL 係数。発散への許容度に合わせて調整します。

:math:`\pi_{old}`
  - ``actor_rollout_ref.rollout.log_prob_use_dynamic_bsz``:
    古いポリシーが対数確率を計算する際に動的バッチ処理を有効にします。推奨されます。

:math:`\pi_{ref}`
  - ``actor_rollout_ref.ref.log_prob_use_dynamic_bsz``:
    参照ポリシーで動的バッチ処理を有効にします。推奨されます。
  - 参照 Megatron 並列処理:
    アクターのものと ``pipeline_model_parallel_size``、``tensor_model_parallel_size``、``expert_model_parallel_size``、``expert_tensor_parallel_size``、``context_parallel_size`` を同期させて保持します。
  - ``actor_rollout_ref.ref.megatron.param_offload``:
    アクターがパラメータを CPU にオフロードする場合、参照パラメータも CPU にオフロードします。勾配やオプティマイザの状態がなくても、キャパシティプランニングの助けになります。

:math:`o_i` / :math:`|o_i|`
  - ``actor_rollout_ref.actor.loss_agg_mode``:
    損失集約モード。トークンレベルの ``token-mean`` は Dr.GRPO および DAPO の推奨事項と一致します。元の GRPO の動作を再現するには、``seq-mean-token-mean`` を使用します。

:math:`\pi_\theta(o_{i,t} \mid q_i,o_{i,<t})`
  - ``actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu`` / ``actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu``:
    トークン確率を計算するときのバッチサイズ。ロールアウトエンジンは出力を生成してから、各モデルの入力を連結するため、メモリとスループットのバランスを取ります。

:math:`\epsilon_{low}` / :math:`\epsilon_{high}`
  - ``actor_rollout_ref.actor.clip_ratio_low`` / ``actor_rollout_ref.actor.clip_ratio_high``:
    重要度サンプリングのクリッピング境界。DAPO の場合、``clip_ratio_low=0.2`` および ``clip_ratio_high=0.28`` を使用します。

vLLM 推論の最適化
  - ``actor_rollout_ref.rollout.enable_chunked_prefill``:
    GPU 利用率を向上させるためのチャンク化されたプレフィルを有効にします（vLLM のみ）。``max_num_batched_tokens`` と共にチューニングします。
  - ``actor_rollout_ref.rollout.max_num_batched_tokens``:
    バッチあたりの最大トークン数。実用的な経験則は ``max(8192, max_prompt_length + max_response_length, max_model_len)`` です。詳細については vLLM のドキュメントを参照してください。
  - ``actor_rollout_ref.rollout.enforce_eager``:
    CUDA グラフを無効にします。デフォルトでは vLLM は速度のために CUDA グラフを利用しますが、追加のメモリを消費します（``gpu_memory_utilization`` によって制限されません）。メモリが逼迫している場合は ``True`` に設定します。
  - ``actor_rollout_ref.rollout.cudagraph_capture_sizes``:
    CUDA グラフの明示的なキャプチャバッチサイズ。デフォルトは ``null`` です。メモリ制約のあるシステムでは ``[1, 2, 4, 8, 16, 32]`` を試してください。

オプティマイザ設定
  - ``actor_rollout_ref.actor.optim.lr``:
    学習率。``1e-5`` または ``1e-6`` 程度から開始します。
  - ``actor_rollout_ref.actor.optim.lr_warmup_steps``:
    ウォームアップステップ数（例: 10）。
  - ``actor_rollout_ref.actor.optim.weight_decay``:
    重み減衰係数。通常は 0.1。
  - ``actor_rollout_ref.actor.optim.clip_grad``:
    勾配クリッピングのしきい値。一般的に 1。
  - ``+actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction``:
    CPU で実行されるオプティマイザ更新の割合。DeepSeek のような大規模モデルでは、値を 1 にして有効にするとメリットがあります。
  - ``+actor_rollout_ref.actor.optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d`` / ``+...use_precision_aware_optimizer`` / ``+...optimizer_cpu_offload``:
    ハイブリッドオプティマイザの連動スイッチ。CPU オフロードと同時にこれらをオンにします。

Megatron 関連パラメータ
  - ``actor_rollout_ref.actor.megatron.param_offload`` / ``optimizer_offload`` / ``grad_offload``:
    GPU メモリが不足している場合に、パラメータ、オプティマイザの状態、勾配を CPU にオフロードします。
  - ``+actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method`` / ``recompute_granularity`` / ``recompute_num_layers``:
    勾配チェックポイントの制御。計算とメモリのトレードオフを行うために有効化します（例: ``uniform``、``full``、``1``）。
  - ``+actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_dtype`` / ``moe_shared_expert_overlap`` / ``moe_permute_fusion`` / ``moe_enable_deepep`` / ``moe_token_dispatcher_type``:
    安定したパフォーマンスのための推奨される MoE ノブ（サンプル値: ``fp32``、``False``、``True``、``True``、``flex``）。
  - ``+actor_rollout_ref.actor.megatron.override_transformer_config.gradient_accumulation_fusion``:
    追加の高速化のために融合された勾配蓄積を有効にします。
  - ``+actor_rollout_ref.actor.megatron.override_transformer_config.account_for_embedding_in_pipeline_split`` / ``account_for_loss_in_pipeline_split`` / ``num_layers_in_last_pipeline_stage``:
    レイヤー数が割り切れない場合のパイプライン並列調整。埋め込み層と損失層を独立したステージとして扱い、手動で制御したい場合は ``num_layers_in_last_pipeline_stage``（0 または ``${LAST_LAYER}``）を設定します。

トレーナー
  - ``trainer.logger``:
    ロギングバックエンド。``['console', 'wandb']``、または Volcano Engine ML Platform では ``['console', 'vemlp_wandb']`` を使用します。
  - ``trainer.project_name`` / ``trainer.experiment_name``:
    実行を素早く見つけられるように、プロジェクトと実験の階層的な名前付け。
  - ``trainer.n_gpus_per_node`` / ``trainer.nnodes``:
    ノードごとの GPU 数と合計ノード数。クラスタ割り当てと一致させます。
  - ``trainer.test_freq`` / ``trainer.save_freq`` / ``trainer.total_epochs``:
    評価間隔、チェックポイント間隔、および総エポック数。SLA に従って設定します。
  - ``trainer.log_val_generations``:
    ログに保存される検証サンプルの数。10 から開始し、必要に応じて調整します。
  - ``trainer.val_before_train``:
    ベースラインチェックポイントが必要な場合は、トレーニング開始前に検証を実行します。