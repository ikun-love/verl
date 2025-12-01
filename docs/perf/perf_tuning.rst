Performance Tuning Guide
==============================

最終更新日: 2025/07/17

著者: `Guangming Sheng <https://github.com/PeterSH6>`_, `Jiali Zheng <https://github.com/CurryRice233>`_

このセクションでは、verl の全ステージのパフォーマンス調整方法について説明します。これには以下が含まれます:

1. ロールアウト生成のスループット調整。

2. シーケンスパッキング（データパッキングとパディング除去）のための ``use_remove_padding=True`` の有効化。

3. フォワードおよびバックワード計算のためのバッチサイズチューニング。

4. より高いスループットのための ``use_dynamic_bsz=True`` の有効化。

5. 長文コンテキスト学習のための Ulysses Sequence Parallel の活用。

6. SFT パフォーマンス最適化のための LigerKernel。

7. FSDP トレーニングバックエンドにおけるフォワードプリフェッチ。

8. ロジットからのエントロピー計算のためのメモリ最適化。

Rollout Generation Tuning
--------------------------

verl は現在、2つのロールアウトバックエンド（vLLM および TGI（SGLang サポートは近日公開））をサポートしています。

以下は、vLLM ベースのロールアウトを調整するための主要な要因です。調整を行う前に、ロールアウト統計が記録されるように、``actor_rollout_ref.rollout.disable_log_stats=False`` を設定することを推奨します。

- ``gpu_memory_utilization`` の増加。

  - vLLM v0.7.0 以降では、vLLM インスタンスは**全**メモリの `gpu_memory_utilization` の割合のみを使用します。
  - SGLang の場合、これはモデルの重みや KV キャッシュのような**静的**メモリに使用される利用可能な GPU メモリの割合です。ただし、残りの部分（`1-gpu_memory_utilization`）も推論中に使用されます。

  しかし、モデルパラメータとオプティマイザの状態がオフロードされていない場合、高すぎる値を設定すると OOM（Out of Memory）を引き起こす可能性があります。通常、0.5 から 0.7 の間の値は、高いスループットと OOM 回避との間で良好なバランスを取ります。

  注: `gpu_memory_utilization` の定義は推論エンジンによって異なるため、あるエンジンでうまく機能する値が、別のエンジンでは OOM を引き起こす可能性があります。

- ``max_num_seqs`` または ``max_num_batched_tokens`` の調整。
  ログで GPU キャッシュ利用率が比較的低い場合は、``max_num_seqs`` または ``max_num_batched_tokens`` を増やすことで、デコーディングステージでの実効バッチサイズを大きくし、バッチあたりの同時リクエスト数を増やし、スループットを向上させることができます。デコーディングステージでのスループット向上のため、``max_num_batched_tokens > 2048`` に設定することを推奨します。

- より小さい ``tensor_parallel_size`` の使用。
  GPU リソースが許す場合、小さいテンソル並列サイズを使用すると、より多くの vLLM レプリカが起動されます。データ並列（DP）はテンソル並列（TP）よりも高いスループットをもたらす可能性がありますが、KVCache の消費も増加します。レプリカの増加と高いメモリ使用量のトレードオフを注意深くバランスさせる必要があります。
  このトレードオフについては、`HybridFlow paper <https://arxiv.org/pdf/2409.19256v2>`_ のセクション 8.4 で実験を行っています。

- ``cudagraph_capture_sizes`` を使用したパフォーマンスとメモリのバランス。
  `cudagraph_capture_sizes` が設定されている場合、vLLM は異なるバッチサイズに対してモデル実行グラフをキャプチャしようとします。cudagraph のメモリは CPU にオフロードできないため、アクターの更新が実行されている間、メモリは GPU に残ります。より小さいバッチサイズを使用すると OOM を回避できますが、スループットはわずかに低下します。``cudagraph_capture_sizes`` を使用するには、``enforce_eager=False`` を設定する必要があります。

プレエンプションの処理やチャンク化されたプリフィルなど、より詳細な調整については、vLLM 公式のチューニングガイド <https://docs.vllm.ai/en/latest/performance/optimization.html>`_ を参照してください。

最適なパフォーマンスを得るには、vLLM v0.8.3 以降の使用を推奨します。詳細は https://github.com/volcengine/verl/blob/main/docs/README_vllm0.8.md を参照してください。

Enable remove padding (sequence packing)
-----------------------------------------

現在、llama、mistral、gemma1、qwen ベースのモデルでは、`use_remove_padding=True` を有効にすることで、transformers ライブラリが提供するシーケンスパッキング実装を利用できます。

他のモデルについても、transformers ライブラリがサポートしている可能性がありますが、まだテストは行われていません。ユーザーは、目的のモデル設定を `test_transformer.py <https://github.com/volcengine/verl/blob/main/tests/models/test_transformer.py#L24>`_ ファイルに追加できます。そして、以下のコマンドを実行してその機能をテストできます。

.. code-block:: bash

  pytest -s tests/models/test_transformer.py

テストに合格した場合、目的のモデルをモデルの `registry.py <https://github.com/volcengine/verl/blob/main/verl/models/registry.py#L24>`_ ファイルに追加できます。その後、シーケンスパッキングによるパフォーマンス向上を享受でき、テスト済みのモデルを verl に PR することを歓迎します！


Batch Size Tuning
-----------------

エクスペリエンス準備（モデルのフォワードパス）およびモデル更新（アクター/クリティックのフォワード/バックワードパス）におけるスループットを向上させるために、ユーザーは異なる計算に対して ``*micro_batch_size_per_gpu`` を調整する必要があるかもしれません。

verl におけるバッチサイズ設定の基本原則は以下のとおりです。

- **アルゴリズムメトリクス**（トレーニングバッチサイズ、PPO ミニバッチサイズ）は**グローバル**（単一コントローラーの観点から）であり、各ワーカーで正規化されます。`normalization code <https://github.com/volcengine/verl/blob/main/verl/workers/fsdp_workers.py#L120-L122>`_ を参照してください。

- **パフォーマンス関連のパラメータ**（マイクロバッチサイズ、動的バッチサイズ用の最大トークン長）は、GPUごとのデータ割り当てを定義する**ローカル**パラメータです。`normalization code <https://github.com/volcengine/verl/blob/main/verl/workers/fsdp_workers.py#L127>`_ を参照してください。

.. note:: トレーニングスクリプトでは、``micro_batch_size`` の正規化を考慮する必要がなくなり、``micro_batch_size`` は非推奨となるため、``*micro_batch_size_per_gpu`` を ``*micro_batch_size`` の代わりに使用してください。

Batch Size Tuning tips
""""""""""""""""""""""

したがって、ユーザーはトレーニングを高速化するために ``*micro_batch_size_per_gpu`` を調整する必要があるかもしれません。ヒントを以下に示します。

1. **勾配チェックポインティングの有効化**:
   ``actor_rollout_ref.model.enable_gradient_checkpointing=True`` および ``critic.model.enable_gradient_checkpointing=True`` を設定します。これは通常、より大きなマイクロバッチサイズの確保を可能にし、大きなミニバッチトレーニングに有益です。

2. ``*micro_batch_size_per_gpu`` を、正規化された ``mini_batch_size`` と等しくなるまで可能な限り大きくします。

3. **より大きなフォワード専用パラメータの使用**:
   フォワード専用パラメータ（例：``actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu``、``actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu``、``critic.forward_micro_batch_size_per_gpu``）は、トレーニング関連のマイクロバッチサイズ（例：``actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu``、``critic.ppo_micro_batch_size_per_gpu``）よりも大きく（例えば 2 倍）することができます。

4. **クリティックおよび報酬モデルにより大きなマイクロバッチサイズの許可**:
   クリティックおよび報酬モデルのマイクロバッチサイズは、アクターモデルのものよりも大きくすることができます。これは、アクターモデルの最終層の語彙サイズがはるかに大きいためです。

5. **アクティベーションオフロードの有効化**:
   ``actor_rollout_ref.model.enable_activation_offload=True`` および ``critic.model.enable_activation_offload=True`` を設定します。これは通常、勾配チェックポインティングと連携して、より大きなマイクロバッチサイズを実現するために機能し、FSDP バックエンドでのみ利用可能です。

Tuning for Dynamic Batch Size
-----------------------------

動的バッチサイズは、モデルが単一のフォワードパスで同程度の数のトークンを処理できるようにする技術です（バッチサイズは異なります）。これにより、トレーニング効率が大幅に向上し、メモリ使用量を削減できます。

この技術を利用するには、アクター、リファレンス、クリティック、および報酬モデルで ``use_dynamic_bsz=True`` を設定できます。
``use_dynamic_bsz=True`` を設定すると、ユーザーは ``*micro_batch_size_per_gpu`` を調整する必要がなくなります。
代わりに、以下のパラメータを調整する必要があります。

- ``actor_rollout_ref.actor.ppo_max_token_len_per_gpu``、``critic.ppo_max_token_len_per_gpu``:
  ``update_policy`` および ``update_critic`` のフォワードおよびバックワードで処理される最大トークン数。

- ``actor_rollout_ref.ref.log_prob_max_token_len_per_gpu`` および ``actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu``:
  ``compute_log_prob`` および ``compute_ref_log_prob`` のフォワード計算で処理される最大トークン数。

- ``critic.forward_micro_batch_size_per_gpu``、``reward_model.forward_micro_batch_size_per_gpu``:
  ``compute_values``、``compute_rm_score`` のフォワード計算で処理される最大トークン数。

Dynamic Batch Size Tuning tips
""""""""""""""""""""""""""""""

上記パラメータを調整するためのヒントを以下に示します。

1. ``actor_rollout_ref.actor.ppo_max_token_len_per_gpu`` の**増加**
   少なくとも `2 x (max_prompt_length + max_response_length)` 以上に設定します。`run_qwen2-7b_rm_seq_balance.sh <https://github.com/volcengine/verl/blob/main/examples/ppo_trainer/run_qwen2-7b_rm_seq_balance.sh#L25>`_ では 3x に設定しています。スループットを向上させるために、この値を増やすことを試みてください。

2. **フォワード専用パラメータはより大きくできる**:
   非動的バッチシナリオと同様に、フォワード専用トークンリミットはフォワード/バックワード操作で使用されるリミットを超えることができます。

3. **クリティックおよび報酬モデルにより大きなリミットを使用する**:
   クリティックおよび報酬パラメータは、アクターのパラメータよりも少なくとも 2 倍大きく設定できます。例えば、ここでは 4 倍に設定しています:
   `run_qwen2-7b_rm_seq_balance.sh <https://github.com/volcengine/verl/blob/main/examples/ppo_trainer/run_qwen2-7b_rm_seq_balance.sh#L40>`_

.. :math:`\text{critic.ppo_max_token_len_per_gpu}  = 2 \times  \text{actor.ppo_max_token_len_per_gpu})`.

Ulysses Sequence Parallel for Long Context Training
----------------------------------------------------

この技術を利用するには、アクター、リファレンス、クリティック、および報酬モデルで ``ulysses_sequence_parallel_size>1`` を設定できます。

異なるモデルが異なる `ulysses_sequence_parallel_size` サイズを利用することをサポートしています。

長いシーケンス（>32k）を学習する場合、OOM を回避するために ``*micro_batch_size_per_gpu`` および ``*max_token_len_per_gpu`` を減らす必要があるかもしれません。

LigerKernel for SFT
----------------------

LigerKernel は、教師ありファインチューニング（SFT）のための高性能カーネルであり、トレーニング効率を向上させることができます。SFT トレーニングで LigerKernel を有効にするには：

1. ``pip3 install liger-kernel`` を介して liger-kernel をインストールします。SFT 設定ファイル（例：``verl/trainer/config/sft_trainer.yaml``）で、``use_liger`` パラメータを設定します。

   .. code-block:: yaml

      model:
        use_liger: True  # LigerKernel を SFT 用に有効化

2. デフォルト値は ``False`` です。LigerKernel の最適化を使用する場合にのみ有効にしてください。

3. LigerKernel は、SFT シナリオでのトレーニングパフォーマンス向上に特に役立ちます。

Forward prefetch in FSDP training backend
----------------------

トレーニングフェーズ中に、ユーザーは ``fsdp_config.forward_prefetch=True`` を設定することで FSDP でフォワードプリフェッチを有効にできます。例：``actor_rollout_ref.actor.fsdp_config.forward_prefetch=True``。この設定は、現在のフォワード計算が完了する前に次のフォワードパスの all-gather 操作をプリフェッチし、通信と計算をオーバーラップさせ、効率を向上させます。詳細については、`FSDP forward_prefetch <https://docs.pytorch.org/docs/stable/fsdp.html#module-torch.distributed.fsdp>`_ のドキュメントを参照してください。

.. note::
    バックワードプリフェッチはサポートされていません。これは、ネストされたモジュールのケースで ``BACKWARD_POST`` ポリシーが誤ってプリフェッチする可能性があるためです。詳細については、`FSDP documentation <https://github.com/pytorch/torchtitan/blob/main/docs/fsdp.md?plain=1#L70>`_ を参照してください。

Migrating to FSDP2
----------------------

FSDP2 は FSDP1 に比べて顕著な改善をもたらします。`PyTorch TorchTitan benchmarks <https://arxiv.org/abs/2410.06511v1>`_ によると、以下の点が挙げられます。

- 平均 GPU メモリ使用量が 7% 減少
- BF16 トレーニングでのスループットが 1.5% 向上
- DTensor およびパラメータごとのシャーディングとの組み合わせの改善

**VERL での FSDP2 の有効化:**

   .. code-block:: python

    # Actor 設定で FSDP2 を有効化
    actor_rollout_ref.actor.strategy="fsdp2"

.. note::
   FSDP2 は PyTorch 2.1 以降を必要とし、トランスフォーマーアーキテクチャを持つモデルに推奨されます。

Memory optimization for entropy calculation from logits
----------------------

``logits`` テンソル（通常、形状は ``[bsz*seq_len, voc]``）は大幅なメモリを消費する可能性があります。``compute_entropy_from_logits`` を使用する場合、メモリ使用量は約 ``[bsz*seq_len, voc] × (4 バイト (float32) + 2 バイト (softmax+logsumexp のための autocast) + 1 バイト (softmax 出力))`` に達します。

このメモリのピークを削減するために、以下の設定を行い、チャンク計算を有効にします。
``actor_rollout_ref.ref.entropy_from_logits_with_chunking = True``
これにより、モデルのフォワードパス中のみ、テンソルが全シーケンス長ではなく、形状 ``[chunk_size, voc]``（例：2048）のチャンクに処理されます。

さらに、トレーニング中、標準の勾配チェックポインティング（``enable_gradient_checkpointing=True``）はエントロピー計算には適用されません。このコンテキストでメモリピークを削減するには、以下を設定します。
``actor_rollout_ref.actor.entropy_checkpointing = True``
これにより、エントロピー計算専用の再計算が有効になり、トレーニング中のメモリ使用量が削減されます。