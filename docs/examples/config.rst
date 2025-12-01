```rst
.. _config-explain-page:

設定の説明
===================

最終更新: 06/18/2025.

ppo_trainer.yaml (RL FSDP バックエンド用)
-------------------------------------

Data (データ)
~~~~

.. code:: yaml

   data:
     tokenizer: null
     train_files: ~/data/rlhf/gsm8k/train.parquet
     val_files: ~/data/rlhf/gsm8k/test.parquet
     train_max_samples: -1  # フルデータセットを使用する場合は -1 に設定
     val_max_samples: -1  # フルデータセットを使用する場合は -1 に設定
     prompt_key: prompt
     max_prompt_length: 512
     max_response_length: 512
     train_batch_size: 1024
     return_raw_input_ids: False  # ポリシーとRMでtokenizerが異なる場合に True に設定する必要がある
     return_raw_chat: False
     return_full_prompt: False
     shuffle: True
     seed: 42
     filter_overlong_prompts: False
     filter_overlong_prompts_workers: 1
     truncation: error
     image_key: images
     trust_remote_code: True
     custom_cls:
        path: null
        name: null

- ``data.train_files``: トレーニングセットの parquet ファイル。リストまたは単一のファイルを指定できます。プログラムはすべてのファイルをメモリに読み込むため、大きすぎないこと（< 100GB）が必要です。パスはローカルパスまたは HDFS パスのいずれかです。HDFS パスの場合、DRAM にダウンロードして HDFS パスをローカルパスに変換するユーティリティが提供されます。
- ``data.val_files``: 検証用 parquet ファイル。リストまたは単一のファイルを指定できます。
- ``data.train_max_samples``: トレーニングデータセットから使用するサンプル数の最大値。フルデータセットを使用する場合は -1 に設定します。
- ``data.val_max_samples``: 検証データセットから使用するサンプル数の最大値。フルデータセットを使用する場合は -1 に設定します。
- ``data.prompt_key``: データセット内でプロンプトが含まれるフィールド。デフォルトは 'prompt' です。
- ``data.max_prompt_length``: 最大プロンプト長。すべてのプロンプトはこの長さに左パディング（left-padded）されます。長さが長すぎる場合はエラーが報告されます。
- ``data.max_response_length``: 最大レスポンス長。RL アルゴリズム（例: PPO）でのロールアウト生成の最大長です。
- ``data.train_batch_size``: 異なる RL アルゴリズムの 1 回のトレーニングイテレーションでサンプリングされるバッチサイズ。
- ``data.return_raw_input_ids``: チャットテンプレートを追加せずに元の ``input_ids`` を返すかどうか。これは主に、報酬モデル (RM) のチャットテンプレートがポリシーのものと異なる状況に対応するために使用されます。まずデコードし、次に RM のチャットテンプレートを適用する必要があります。モデルベースの RM を使用しており、ポリシーと RM の ``chat_templates`` が異なる場合は、このフラグを True に設定する必要があります。
- ``data.return_raw_chat``: チャットテンプレートを適用せずに、元のチャット（プロンプト）を返すかどうか。
- ``data.return_full_prompt``: チャットテンプレート付きの完全なプロンプトを返すかどうか。
- ``data.shuffle``: データローダーでデータをシャッフルするかどうか。
- ``data.seed``: データをシャッフルする際に使用する整数シード。設定しない、または `null` に設定すると、データシャッフルはシード設定されず、実行ごとに異なるデータ順序になります。
- ``data.filter_overlong_prompts``: デフォルトではフィルタリングしません。
- ``data.filter_overlong_prompts_workers``: 大規模データセットの場合、長すぎるプロンプトのフィルタリングには時間がかかることがあります。``filter_overlong_prompts_workers`` を設定してマルチプロセッシングを利用し、高速化できます。デフォルトは 1 です。
- ``data.truncation``: ``max_prompt_length`` を超えた場合に ``input_ids`` またはプロンプト長を切り詰めます（Truncate）。デフォルトは 'error' であり、``max_prompt_length`` を超えることは許可されません。エラーが発生した場合は、``max_prompt_length`` を増やす必要があります。``left``、``right``、``middle`` も設定できます。``middle`` が選択された場合、ロジックは許可される最大長をほぼ半分に分割し、シーケンスの先頭と末尾を保持し、中間セクションを破棄します。
- ``data.image_key``: マルチモーダルデータセット内で画像が含まれるフィールド。デフォルトは 'images' です。
- ``data.trust_remote_code``: リモートの tokenizer に Python ファイルがある場合、このフィールドを使用してリモート tokenizer の使用を許可できます。例: moonshotai/Moonlight-16B-A3B-Instruct

Customized Dataset (カスタマイズされたデータセット)
~~~~~~~~~~~~~~~~~~~~~~~~~~

カスタマイズされたデータセットの拡張機能は SFT トレーナーで実装されており、同様の変更を他のトレーナーにも適用できます。

.. code:: yaml

   custom_cls:
     path: null
     name: null

- ``data.custom_cls.path``: カスタマイズされたデータセットクラスを含むファイルへのパス。指定しない場合は、事前に実装されたデータセットが使用されます。
- ``data.custom_cls.name``: 指定されたファイル内のデータセットクラスの名前。

Actor/Rollout/Reference Policy (アクター/ロールアウト/参照ポリシー)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: yaml

   actor_rollout_ref:
    hybrid_engine: True
    model:
      path: ~/models/deepseek-llm-7b-chat
      external_lib: null
      override_config:
        attn_implementation: flash_attention_2  # または eager, sdpa - attention 実装の上書き
        model_config: {}
        moe_config:  # Megatron のみ。moe 設定の調整が可能
          freeze_moe_router: False  # Megatron のみ。moe ルーターのフリーズ（勾配なし）が可能
      enable_gradient_checkpointing: False
      enable_activation_offload: False
      trust_remote_code: False
      use_remove_padding: False
    actor:
      strategy: fsdp  # 後方互換性のための設定
      ppo_mini_batch_size: 256
      ppo_micro_batch_size: null # 非推奨、ppo_micro_batch_size_per_gpu を使用
      ppo_micro_batch_size_per_gpu: 8
      use_dynamic_bsz: False
      ppo_max_token_len_per_gpu: 16384 # n * ${data.max_prompt_length} + ${data.max_response_length}
      grad_clip: 1.0
      clip_ratio: 0.2
      entropy_coeff: 0.0
      use_kl_loss: False # GRPO の場合は True
      # Rollout Correction (ロールアウトとトレーニング間の分布の不一致を修正)
      rollout_correction:
        rollout_is: token # IS ウェイト: token/sequence/null
        rollout_is_threshold: 2.0 # IS ウェイトの上限しきい値
        rollout_rs: null # 拒否サンプリング: token/sequence/geometric/null
        rollout_rs_threshold: null # RS 上限しきい値
        rollout_rs_threshold_lower: null # RS 下限しきい値
        rollout_token_veto_threshold: null # トークンごとの拒否 (無効にする場合は null)
      use_torch_compile: True # torch compile を無効にする場合は False
      kl_loss_coef: 0.001 # grpo用
      kl_loss_type: low_var_kl # grpo用
      ppo_epochs: 1
      data_loader_seed: null
      shuffle: False
      ulysses_sequence_parallel_size: 1 # sp size
      optim:
        lr: 1e-6
        lr_warmup_steps: -1 # 優先度高。負の値は lr_warmup_steps_ratio への委任を意味する
        lr_warmup_steps_ratio: 0.  # 総ステップ数は実行時に注入される
        min_lr_ratio: 0.0   # cosine lr スケジューラでのみ使用、デフォルトは 0.0
        num_cycles: 0.5     # cosine lr スケジューラでのみ使用、デフォルトは 0.5
        lr_scheduler_type: constant  # constant/cosine から選択
        total_training_steps: -1  # プログラムによって上書きされる必要がある
      fsdp_config:
        wrap_policy:
          # transformer_layer_cls_to_wrap: None
          min_num_params: 0
        param_offload: False
        optimizer_offload: False
        fsdp_size: -1
      checkpoint:
        # 保存されるチェックポイントに含まれるもの
        # 'hf_model' を使用すると、モデル全体を HF 形式で保存できます。現在は、スペースを節約するために、シャーディングされたモデルチェックポイントのみを使用します
        save_contents: ['model', 'optimizer', 'extra']
        # チェックポイントからのロード内容を柔軟に指定できます。デフォルトでは save_contents と同じです。
        load_contents: ${actor_rollout_ref.actor.checkpoint.save_contents}
    ref:
      fsdp_config:
        param_offload: False
        wrap_policy:
          # transformer_layer_cls_to_wrap: None
          min_num_params: 0
      log_prob_micro_batch_size: null # 非推奨、log_prob_micro_batch_size_per_gpu を使用
      log_prob_micro_batch_size_per_gpu: 16
      log_prob_use_dynamic_bsz: ${actor_rollout_ref.actor.use_dynamic_bsz}
      log_prob_max_token_len_per_gpu: ${actor_rollout_ref.actor.ppo_max_token_len_per_gpu}
      ulysses_sequence_parallel_size: ${actor_rollout_ref.actor.ulysses_sequence_parallel_size} # sp size
    rollout:
      name: vllm
      temperature: 1.0
      top_k: -1 # hf ロールアウトの場合は 0、vllm ロールアウトの場合は -1
      top_p: 1
      prompt_length: ${data.max_prompt_length}  # opensource では使用しない
      response_length: ${data.max_response_length}
      # vllm ロールアウト用
      dtype: bfloat16 # FSDP とアライメントする必要がある
      gpu_memory_utilization: 0.5
      ignore_eos: False
      enforce_eager: True
      free_cache_engine: True
      load_format: dummy_dtensor
      tensor_model_parallel_size: 2
      max_num_batched_tokens: 8192
      max_num_seqs: 1024
      log_prob_micro_batch_size: null # 非推奨、log_prob_micro_batch_size_per_gpu を使用
      log_prob_micro_batch_size_per_gpu: 16
      log_prob_use_dynamic_bsz: ${actor_rollout_ref.actor.use_dynamic_bsz}
      log_prob_max_token_len_per_gpu: ${actor_rollout_ref.actor.ppo_max_token_len_per_gpu}
      # hf ロールアウト用
      do_sample: True
      engine_kwargs: # 推論エンジンパラメータ。詳細は vllm/sglang 公式ドキュメントを参照してください
        vllm: {}
        sglang: {}

      n: 1 # 各プロンプトに対し、n 個のレスポンスをサンプリングする（つまり、サンプリング回数）。grpo, rloo の場合は > 1 に設定
      calculate_log_probs: False # ロールアウト経由で log probs を計算する場合は True に設定
      val_kwargs:
        # 検証のためのサンプリングパラメータ
        top_k: -1 # hf ロールアウトの場合は -1、vllm ロールアウトの場合は 0
        top_p: 1.0
        temperature: 0
        n: 1
        do_sample: False # 検証のデフォルトは eager (決定論的)

      agent:
        custom_async_server: # ロールアウト用のカスタム非同期サーバー実装を使用
          path: null
          name: null

**アクター、ロールアウト、参照モデルの共通設定**

- ``actor_rollout_ref.hybrid_engine``: ハイブリッドエンジンかどうか。現在サポートされているのはハイブリッドエンジンのみです。
- ``actor_rollout_ref.model.path``: Huggingface モデルパス。ローカルパスまたは HDFS パスのいずれかです。HDFS パスの場合は、DRAM にダウンロードして HDFS パスをローカルパスに変換するユーティリティが提供されます。
- ``actor_rollout_ref.model.external_lib``: インポートする必要のある追加の Python パッケージ。モデルや tokenizer を Huggingface システムに登録するために使用されます。
- ``actor_rollout_ref.model.override_config``: モデルの元の構成の一部を上書きするために使用されます。一般的な上書きには以下が含まれます。
  
  - ``attn_implementation``: アテンションの実装を上書きします。デフォルトは ``flash_attention_2`` です。
    サポートされる値: ``flash_attention_2``、``eager``、``sdpa``。デバッグや互換性問題には ``eager`` を使用してください。詳細な使用方法については、:ref:`attention-implementation-override` を参照してください。

- ``actor_rollout_ref.model.enable_gradient_checkpointing``: FSDP のみ。アクターの勾配チェックポイントを有効にするかどうかを決定します。Megatron では、``override_transformer_config`` の recompute オプションを使用してこれを設定します。
- ``actor_rollout_ref.model.enable_activation_offload``: アクターのアクティベーションオフロードを有効にするかどうか。
- ``actor_rollout_ref.model.trust_remote_code``: リモートコードモデルのロードを有効にするかどうか。
- ``actor_rollout_ref.model.use_fused_kernels``: モデルで融合カーネルを使用するかどうか。True に設定すると、以下のパラメータが使用されます。

  - ``actor_rollout_ref.model.fused_kernel_options.impl_backend``: 融合カーネルの実装バックエンド。オプション: "triton" または "torch"。デフォルトは "torch" です。
    Megatron では "triton" のみを実装バックエンドとしてサポートしているため、このオプションを設定する必要はありません。

- ``actor_rollout_ref.model.use_remove_padding``: モデルでパディングの削除を使用するかどうか。True に設定すると、モデルは ``input_ids`` と ``response_ids`` のパディングトークンを削除します。これはモデルの実行効率を大幅に向上させるのに役立ちます。

**Actor model (アクターモデル)**

- ``actor_rollout_ref.actor.strategy``: fsdp または megatron。この例では fsdp バックエンドを使用します。

- ``actor_rollout_ref.actor.ppo_mini_batch_size``: 1 つのサンプルは PPO アップデートのためにバッチサイズが ppo_mini_batch_size の複数のサブバッチに分割されます。ppo_mini_batch_size はすべてのワーカー/GPU を横断するグローバルな数です。

- ``actor_rollout_ref.actor.ppo_micro_batch_size``: [非推奨、ppo_micro_batch_size_per_gpu を使用]
  勾配蓄積と似ており、1回のフォワードパスにおける GPU ごとのマイクロバッチサイズであり、速度と GPU メモリのトレードオフになります。この値はグローバルなビューを表します。

- ``actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu``: 勾配蓄積と似ており、1回のフォワードパスにおける GPU ごとのマイクロバッチサイズであり、速度と GPU メモリのトレードオフになります。この値は GPU ごとのローカルな数を表します。

- ``actor_rollout_ref.actor.grad_clip``: アクターアップデートに対する勾配クリッピング。
- ``actor_rollout_ref.actor.use_kl_loss``: アクターで KL 損失を使用するかどうか。使用する場合、報酬関数では KL は適用されません。

- ``actor_rollout_ref.actor.clip_ratio``: PPO クリップ比率。

- ``actor_rollout_ref.actor.use_torch_compile``: アクターで torch compile を使用するかどうか。

- ``actor_rollout_ref.actor.entropy_coeff``: PPO 損失を計算する際の熵の重み。v0.3.x 以降、デフォルト値は 0.0 に変更されています。

- ``actor_rollout_ref.actor.ppo_epochs``: サンプリングされたデータセットに対する PPO アップデートのエポック数。

- ``actor_rollout_ref.actor.data_loader_seed``: torch 2.6.0 以降、Megatron バックエンドでは PyTorch によって生成されるシード値が誤って（cp ranks 間で）生成され、これらのランク間のデータが不揃いになる可能性があるため、ハングアップの問題を避けるためにシードを手動で設定する必要があります。``actor_rollout_ref.actor.shuffle`` が null でない場合、これは設定する必要があります。

- ``actor_rollout_ref.actor.shuffle``: 複数のエポックがある場合にデータをシャッフルするかどうか。

- ``actor_rollout_ref.actor.optim``: アクターのオプティマイザパラメータ。

- ``actor_rollout_ref.actor.fsdp_config``: アクターの FSDP 設定。

  - ``wrap_policy``: FSDP のラップポリシー。デフォルトでは Huggingface のラップポリシー、つまり DecoderLayer ごとのラッピングを使用します。

    - ``transformer_layer_cls_to_wrap`` を設定する必要がないため、コメントアウトしています。

  - ``*_offload``: パラメータ、勾配、およびオプティマイザのオフロードを有効にするかどうか。

    - 速度と GPU メモリのトレードオフ。

- ``actor_rollout_ref.actor.use_kl_loss``: KL 損失を有効にするかどうか。デフォルトは False です。

- ``actor_rollout_ref.actor.kl_loss_coef``: KL 損失の係数。デフォルトは 0.001 です。 

- ``actor_rollout_ref.actor.kl_loss_type``: ``kl`` (``k1``)、``abs``、``mse`` (``k2``)、``low_var_kl`` (``k3``)、``full`` をサポートします。末尾に ``+`` を付加する (例: ``k1+``、``k3+``) と、勾配推定のバイアスを避けるためにストレートスルーを使用して ``k2`` を適用します（詳細については https://github.com/volcengine/verl/pull/2953#issuecomment-3162113848 を参照）。KL 発散をアクターと参照ポリシーの間で計算する方法。具体的なオプションについては、`core_algos.py <https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/core_algos.py>`_ の `kl_penalty()` を参照してください。詳細な分析については、このブログ投稿を参照してください: http://joschu.net/blog/kl-approx.html

- ``actor_rollout_ref.actor.checkpoint``: アクターのチェックポイント機能の構成。

  - ``save_contents``: チェックポイントに保存する内容。デフォルトでは、モデル、オプティマイザ、および追加情報（現在、Rng 状態、FSDP 対応の lr_scheduler。Megatron の opt_param_scheduler は近日対応予定）を保存します。
    デフォルトではチェックポイントに ``hf_model`` は保存されませんが、``scripts/model_merge.py`` のツールを使用してチェックポイント形式を HF 形式に変換できます。

  - ``load_contents``: チェックポイントからロードする内容。異なるチェックポイントロード内容を指定できます。デフォルトでは ``save_checkpoint`` と同じです。

**Reference Model (参照モデル)**

参照モデルは、``actor.use_kl_loss`` または/および ``algorithm.use_kl_in_reward`` が True の場合に有効になります。

- ``actor_rollout_ref.ref``: アクターと同様の FSDP 設定。**7B より大きなモデルの場合、デフォルトで ref のオフロードをオンにすることが推奨されます**。

- ``actor_rollout_ref.ref.log_prob_micro_batch_size``: [非推奨、log_prob_micro_batch_size_per_gpu を使用]
  ``ref_log_prob`` の計算における 1 回のフォワードパスのバッチサイズ。値はグローバルな数を表します。

- ``actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu``: ``ref_log_prob`` の計算における 1 回のフォワードパスのバッチサイズ（GPU ごとのバッチサイズ）。値は GPU ごとのローカルな数を表します。

**Rollout Model (ロールアウトモデル)**

- ``actor_rollout_ref.rollout.name``: hf/vllm/sglang。

- ロールアウト（自己回帰）パラメータ。キーは vLLM の ``SamplingParams`` のプロパティ名と一致する必要があります。

  - ``temperature``、``top_k``、``top_p`` など: ``SamplingParams`` 内のサンプリングパラメータ。

- ``actor_rollout_ref.rollout.dtype``: ロールアウトモデルのパラメータ型。これは FSDP/Megatron バックエンドにおけるアクターモデルのパラメータ型とアライメントする必要があります。

- ``actor_rollout_ref.rollout.gpu_memory_utilization``:

  - vLLM v0.7.0 以降: vLLM インスタンスに使用される **総** GPU メモリの割合。
  - SGLang の場合: ``mem_fraction_static`` に対応し、モデルの重みや KV キャッシュなどの **静的** メモリに使用される空き GPU メモリの割合。

- ``actor_rollout_ref.rollout.tensor_model_parallel_size``: ロールアウトの TP サイズ。vllm の場合にのみ有効です。

- ``actor_rollout_ref.rollout.log_prob_micro_batch_size``: [非推奨、log_prob_micro_batch_size_per_gpu を使用]
  ``log_prob`` の再計算のために、1 回のフォワードパスで ``log_prob`` を計算する際のバッチサイズ。値はグローバルな数を表します。

- ``actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu``: ``log_prob`` を再計算するためのマイクロバッチサイズ（1 回のフォワードパスのバッチサイズ）。値は GPU ごとのローカルな数を表します。

- ``actor_rollout_ref.rollout.do_sample``: トレーニングロールアウト中にサンプリングを行うかどうか。False に設定すると、ロールアウトモデルは貪欲なサンプリングを実行します。

- ``actor_rollout_ref.rollout.val_kwargs``: 検証時に特に使用されるサンプリングパラメータ。

  - ``top_k``: Top-k サンプリングパラメータ。vLLM ロールアウトの場合はデフォルト -1、HF ロールアウトの場合は 0。
  - ``top_p``: Top-p サンプリングパラメータ。デフォルトは 1.0（無効化）。
  - ``temperature``: サンプリング温度。デフォルトは 0（決定論的な貪欲）。
  - ``n``: 検証中に生成するレスポンスの数。デフォルトは 1。
  - ``do_sample``: 検証中にサンプリングを使用するかどうか。決定論的な出力を得るためにデフォルトは False です。True に設定すると、ロールアウトは ``actor_rollout_ref.rollout.val_kwargs`` パラメータ（top_k、top_p、temperature）を使用してサンプリング動作を制御します。

- ``actor_rollout_ref.rollout.engine_kwargs.vllm``: 追加の vllm エンジン引数。詳細は vllm 公式ドキュメントを参照してください。

- ``actor_rollout_ref.rollout.engine_kwargs.sglang``: 追加の sglang エンジン引数。詳細は sglang 公式ドキュメントを参照してください。

- ``actor_rollout_ref.rollout.ignore_eos``: EOS トークンを無視して、EOS トークンが生成された後もトークン生成を続行するかどうか。

- ``actor_rollout_ref.rollout.free_cache_engine``: ロールアウト生成ステージ後に KV キャッシュをオフロードします。デフォルトは True です。True に設定した場合、vllm v0.5.4 および v0.6.3 では CUDAGraph の使用を無効にする必要があります（``enforce_eager`` を True に設定）。

- ``actor_rollout_ref.rollout.enforce_eager``: vLLM 生成で CUDAGraph を使用するかどうか。デフォルトは True に設定され、CUDAGraph を無効にします。

- ``actor_rollout_ref.rollout.load_format``: アクターモデルの重みをロールアウトモデルにロードするために使用する重みローダー。

  - ``auto``: Megatron の重みローダーを使用します。
  - ``megatron``: Megatron の重みローダーを使用します。Megatron バックエンドと共にデプロイされます。入力モデルの ``state_dict()`` はすでに TP 次元でパーティション化され、PP 次元で収集されています。この重みローダーでは、ロールアウトモデルとアクターモデルのパラメータの形状と名前が同一である必要があります。
  - ``dtensor``: Huggingface の重みローダーを使用する場合のデフォルトのソリューション。FSDP バックエンドと共にデプロイされ、``state_dict_type`` が ``StateDictType.SHARDED_STATE_DICT`` です。この重みローダーの使用を推奨します。
  - ``hf``: Huggingface の重みローダーを使用します。FSDP バックエンドと共にデプロイされ、``state_dict_type`` が ``StateDictType.FULL_STATE_DICT`` です。このソリューションは、vLLM で実装された各モデルに対して重みローダーを書き直す必要はありませんが、ピークメモリ使用量が大きくなります。
  - ``dummy_hf``、``dummy_megatron``、``dummy_dtensor``: 乱数初期化。

.. note:: **注意**: この設定フィールドでは、ロールアウトの初期化のために ``dummy_megatron``、``dummy_dtensor``、``dummy_hf`` のいずれかを選択するだけでよく、ハイブリッドエンジンがアクター/ロールアウトの重み同期中に対応する重みローダー（すなわち ``megatron``、``dtensor``、``hf``）を選択します。


Megatron Optimizer and Optimizer Parameter Scheduler (Megatron オプティマイザとオプティマイザ パラメータ スケジューラ)
____________________________________________________

.. code:: yaml

    optim:
      optimizer: adam
      lr: 1e-6
      clip_grad: 1.0
      total_training_steps: -1  # プログラムによって上書きされる必要がある
      lr_warmup_init: 0.0  # ウォームアップの初期学習率、デフォルトは 0.0
      lr_warmup_steps: -1 # 優先度高。負の値は lr_warmup_steps_ratio への委任を意味する
      lr_warmup_steps_ratio: 0.  # 総ステップ数は実行時に注入される
      lr_decay_steps: null
      lr_decay_style: constant # constant/linear/cosine/inverse_square_root から選択
      min_lr: 0.0 # 最小学習率、デフォルトは 0.0
      weight_decay: 0.01
      weight_decay_incr_style: constant # constant/linear/cosine から選択
      lr_wsd_decay_style: exponential # constant/exponential/cosine から選択
      lr_wsd_decay_steps: null
      use_checkpoint_opt_param_scheduler: False # チェックポイントのオプティマイザ パラメータ スケジューラを使用するかどうか

注意すべき点として、Megatron オプティマイザと FSDP オプティマイザの間には API にいくつかの違いがあります。

- Megatron オプティマイザのスケジューラでは、lr_warmup 後の期間を lr_decay_steps と命名するため、``lr_scheduler_type`` はウォームアップ後の学習率減衰のスタイルを意味します。
- Megatron オプティマイザは、weight decay の減衰メカニズムもサポートしています。
- ``use_checkpoint_opt_param_scheduler`` は、チェックポイントのオプティマイザ パラメータ スケジューラを使用するかどうかを決定します。True に設定すると、オプティマイザ パラメータ スケジューラはチェックポイントに保存され、トレーニング再開時にチェックポイントからロードされます。

学習率減衰に関して、元の Megatron Pretrain のデフォルトオプション ``lr_decay_style`` は ``linear`` であり、学習率は初期学習率から ``min_lr`` まで ``lr_decay_steps`` 内で線形に減衰することを意味します。しかし、vERL では、FSDP のデフォルト動作に合わせるため、デフォルトの ``lr_decay_style`` は ``constant`` に設定されており、ウォームアップ段階後に学習率が一定に保たれることを意味します。


Critic Model (クリティックモデル)
~~~~~~~~~~~~

クリティックのほとんどのパラメータはアクターモデルと似ています。

Reward Model (報酬モデル)
~~~~~~~~~~~~

.. code:: yaml

   reward_model:
     enable: False
     model:
       input_tokenizer: ${actor_rollout_ref.model.path}  # チャットテンプレートが同一の場合は null に設定
       path: ~/models/Anomy-RM-v0.1
       external_lib: ${actor_rollout_ref.model.external_lib}
       trust_remote_code: False
       fsdp_config:
         min_num_params: 0
         param_offload: False
     micro_batch_size_per_gpu: 16
     max_length: null
     reward_manager: naive

- ``reward_model.enable``: 報酬モデルを有効にするかどうか。False の場合、報酬はユーザー定義の報酬関数のみで計算されます。GSM8K および Math の例では、報酬モデルを無効にしています。RLHF アライメントの例（full_hh_rlhf を使用）では、報酬モデルを使用してレスポンスを評価します。False の場合、以下のパラメータは有効ではありません。
- ``reward_model.model``

  - ``input_tokenizer``: 入力 tokenizer。報酬モデルのチャットテンプレートがポリシーのものと矛盾する場合、まず平文にデコードし、次に RM の chat_template を適用する必要があります。その後、RM でスコアリングします。チャットテンプレートが一致する場合は、null に設定できます。
  - ``path``: RM の HDFS パスまたはローカルパス。RM は AutoModelForSequenceClassification のみをサポートすることに注意してください。他のモデルタイプは、独自の RewardModelWorker を定義し、コードから渡す必要があります。
- ``reward_model.reward_manager``: 報酬マネージャー。ルールベースの報酬の計算方法と、さまざまな報酬ソースの処理方法を定義します。デフォルトは ``naive`` です。すべての検証関数がマルチプロセッシングセーフである場合、報酬マネージャーを ``prime`` に設定して並列検証を行うことができます。

Customized Reward Function (カスタマイズされた報酬関数)
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: yaml
  
   custom_reward_function:
     path: null
     name: compute_score

- ``custom_reward_function.path``: カスタマイズされた報酬関数を含むファイルへのパス。指定しない場合は、事前に実装された報酬関数が使用されます。
- ``custom_reward_function.name`` (オプション) : 指定されたファイル内の報酬関数の名前。デフォルトは 'compute_score' です。

Algorithm (アルゴリズム)
~~~~~~~~~

.. code:: yaml

   algorithm:
     gamma: 1.0
     lam: 1.0
     adv_estimator: gae
     use_kl_in_reward: False
     kl_penalty: kl  # kl 発散の推定方法
     kl_ctrl:
       type: fixed
       kl_coef: 0.005
       horizon: 10000
       target_kl: 0.1
     # Rollout Correction
     rollout_correction:
       rollout_is: null  # IS ウェイト: token/sequence/null
       rollout_is_threshold: 2.0  # IS ウェイトの上限しきい値
       rollout_rs: null  # 拒否サンプリング: token/sequence/geometric/null
       rollout_rs_threshold: null  # RS 上限しきい値
       rollout_rs_threshold_lower: null  # RS 下限しきい値
       rollout_token_veto_threshold: null  # トークンごとの拒否 (無効にする場合は null)

- ``gamma``: 割引率 (discount factor)。
- ``lam``: GAE エスティメータにおけるバイアスとバリアンスのトレードオフ。
- ``adv_estimator``: ``gae``、``grpo``、``reinforce_plus_plus``、``reinforce_plus_plus_baseline``、``rloo``、``rloo_vectorized``、``grpo_vectorized`` をサポートします。
- ``use_kl_in_reward``: インリワード KL ペナルティを有効にするかどうか。デフォルトは False です。
- ``kl_penalty``: ``kl``、``abs``、``mse``、``low_var_kl``、``full`` をサポートします。アクターと参照ポリシー間の KL 発散の計算方法。具体的なオプションについては、`core_algos.py <https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/core_algos.py>`_ の `kl_penalty()` を参照してください。
- ``kl_ctrl``: インリワード kl_penalty コントローラーの設定。

  - ``kl_coef``: インリワード kl_penalty の（初期）係数。デフォルトは 0.001 です。
  - ``type``: FixedKLController の場合は 'fixed'、AdaptiveKLController の場合は 'adaptive'。
  - ``horizon`` および ``target_kl``: AdaptiveKLController のソースコードを参照してください。

- ``rollout_correction``: ロールアウト補正の設定（ネストされた辞書）。``null`` に設定すると無効になります。
  有効な場合、以下が含まれます。

  - ``rollout_is``: IS ウェイトの集約レベル: ``token``、``sequence``、または無効にする場合は ``null``。
  - ``rollout_is_threshold``: IS ウェイトの上限しきい値（例: 2.0）。
  - ``rollout_rs``: 拒否サンプリング (RS) モード: ``token``、``sequence``、``geometric``、または無効にする場合は ``null``。
  - ``rollout_rs_threshold``: RS 上限しきい値。
  - ``rollout_rs_threshold_lower``: RS 下限しきい値（null = 自動逆数）。
  - ``rollout_token_veto_threshold``: 壊滅的な外れ値に対するトークンごとの拒否しきい値（null = 無効）。

  注: ロールアウト補正を有効にするには、``actor_rollout_ref.rollout.calculate_log_probs=True`` を設定する必要があります。

Trainer (トレーナー)
~~~~~~~

.. code:: yaml

   trainer:
     total_epochs: 30
     project_name: verl_examples
     experiment_name: gsm8k
     logger: ['console', 'wandb']
     log_val_generations: 0
     nnodes: 1
     n_gpus_per_node: 8
     save_freq: -1
     val_before_train: True
     test_freq: 2
     critic_warmup: 0
     default_hdfs_dir: null # hdfs チェックポイント パス
     default_local_dir: checkpoints/${trainer.project_name}/${trainer.experiment_name} # ローカルチェックポイント パス
     resume_mode: auto # または disable、または resume_from_path が設定されている場合は resume_path
     resume_from_path: null
     remove_previous_ckpt_in_save: False
     del_local_ckpt_after_load: False
     ray_wait_register_center_timeout: 300

- ``trainer.total_epochs``: トレーニングのエポック数。
- ``trainer.project_name``: wandb、swanlab、mlflow 用。
- ``trainer.experiment_name``: wandb、swanlab、mlflow 用。
- ``trainer.logger``: console、wandb、swanlab、mlflow、tensorboard、trackio をサポート。
- ``trainer.log_val_generations``: 検証中に記録される生成の数（デフォルト ``0``）。
- ``trainer.nnodes``: トレーニングに使用されるノード数。
- ``trainer.n_gpus_per_node``: ノードあたりの GPU 数。
- ``trainer.save_freq``: アクターモデルとクリティックモデルのチェックポイントを保存する頻度（イテレーションごと）。
- ``trainer.val_before_train``: トレーニング前に検証を実行するかどうか。
- ``trainer.test_freq``: 検証の頻度（イテレーションごと）。
- ``trainer.critic_warmup``: 実際のポリシー学習の前にクリティックモデルをトレーニングするイテレーション数。
- ``trainer.resume_mode``: トレーニングを再開するモード。``disable``、``auto``、``resume_path`` をサポートします。デフォルトの ``auto`` に設定されている場合、プログラムは ``default_local_dir`` 内の最新のチェックポイントから自動的に再開します。``resume_path`` に設定されている場合、プログラムは ``resume_from_path`` で指定されたパスから再開します。
- ``trainer.resume_from_path``: トレーニングを再開するパス。``resume_mode`` が ``resume_path`` に設定されている場合にのみ有効です。
- ``trainer.remove_previous_ckpt_in_save``: 保存ディレクトリ内の以前のチェックポイントを削除するかどうか。デフォルトは False です。
- ``trainer.del_local_ckpt_after_load``: チェックポイントをロードした後にローカルチェックポイントを削除するかどうか。デフォルトは False です。
- ``trainer.ray_wait_register_center_timeout``: ray register center が準備できるのを待つタイムアウト時間。デフォルトは 300 秒です。


この図は、設定がトレーニングにどのように影響するかを示しています。

https://excalidraw.com/#json=pfhkRmiLm1jnnRli9VFhb,Ut4E8peALlgAUpr7E5pPCA

.. image:: https://github.com/user-attachments/assets/16aebad1-0da6-4eb3-806d-54a74e712c2d


evaluation.yaml
---------------

Data (データ)
~~~~

.. code:: yaml

   data:
     path: /tmp/math_Qwen2-7B-Instruct.parquet
     prompt_key: prompt
     response_key: responses
     data_source_key: data_source
     reward_model_key: reward_model

- ``data.path``: データセットファイル（Parquet 形式）へのパス。
- ``data.prompt_key``: データセット内でプロンプトが含まれるフィールド。デフォルトは 'prompt' です。
- ``data.response_key``: 生成されたレスポンスを保持するキー。これはレスポンスを表す文字列のリストである必要があります。デフォルトは 'responses' です。
- ``data.data_source_key``: これは、異なるデータソースのメトリック計算を分離するために使用され、各ソースに対してメトリックが独立して計算されることを保証します。
- ``data.reward_model_key``: 参照回答を保持するキー。これらの参照回答は通常、タスクのグラウンドトゥルースまたはテストケースとして機能します。

Customized Reward Function (カスタマイズされた報酬関数)
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: yaml
  
   custom_reward_function:
     path: null
     name: compute_score

- ``custom_reward_function.path``: カスタマイズされた報酬関数を含むファイルへのパス。指定しない場合は、事前に実装された報酬関数が使用されます。
- ``custom_reward_function.name`` (オプション) : 指定されたファイル内の報酬関数の名前。デフォルトは 'compute_score' です。

sft_trainer.yaml (SFT FSDP バックエンド用)
--------------------------------------


Optim (最適化)
~~~~~~~

.. code:: yaml

   optim:
     optimizer: AdamW
     optimizer_impl: torch.optim
     lr: 1e-5
     weight_decay: 0.01
     lr_warmup_steps_ratio: 0.1
     clip_grad: 1.0
     lr_scheduler: cosine
     override_optimizer_config: null

- ``optimizer``: オプティマイザークラス名（例: ``"AdamW"``、``"AdamW8bit"``、``"_AdamW"``）。モジュール内に表示されるクラス名。
- ``optimizer_impl``: オプティマイザをインポートするためのモジュールパス（例: ``"torch.optim"``、``"torchao.optim"``、``"bitsandbytes.optim"``）。
- ``optim.lr``: オプティマイザの学習率。
- ``optim.weight_decay``: オプティマイザの Weight decay（重み減衰）。
- ``optim.lr_warmup_steps_ratio``: 総トレーニングステップに対するウォームアップステップの比率。
- ``optim.clip_grad``: 勾配クリッピングの値。
- ``optim.lr_scheduler``: 学習率スケジューラの種類。オプション:

  - ``cosine``: ウォームアップ付きのコサイン学習率スケジューラ（デフォルト）。
  - ``wsd``: ウォームアップ-安定-減衰スケジューラ。ウォームアップと減衰フェーズの間に安定した学習率フェーズを提供します。

- ``override_optimizer_config``: 追加のオプティマイザ固有のキーワード引数の辞書。例として、BF16 確率的丸めを使用して ``torchao.optim`` の ``_AdamW`` を使用する場合: ``{"bf16_stochastic_round": true}``

Model (モデル)
~~~~~~~~~~~~

モデルのほとんどのパラメータは、報酬モデルと似ています。

.. code:: yaml

   model:
     partial_pretrain: ~/models/gemma-1.1-7b-it
     fsdp_config:
       model_dtype: fp32
       wrap_policy:
         min_num_params: 0
       cpu_offload: False
       offload_params: False
     external_lib: null
     enable_gradient_checkpointing: False
     trust_remote_code: False
     lora_rank: 0
     lora_alpha: 16
     target_modules: all-linear
     use_liger: False

- ``partial_pretrain``: 事前学習済みモデルの HDFS パスまたはローカルパス。
- ``fsdp_config``

  - ``model_dtype``: モデルパラメータの型、デフォルトは ``fp32``。
    サポート: ``bf16``、``fp16``、``fp32``。
  - ``cpu_offload``: FSDP のための CPU オフロードを有効にするかどうか。True の場合、``offload_params`` が引数として使用されます。
  - ``offload_params``: 計算に関与していない場合にパラメータを CPU にオフロードするかどうか。True の場合、勾配も CPU にオフロードされるため、オプティマイザステップは CPU で実行されます。

- ``lora_rank``: LoRA モデルのランク、デフォルトは 0 です。``lora_rank`` > 0 の場合、モデル全体をチューニングする代わりに LoRA モジュールをトレーニングします。
- ``lora_alpha``: LoRA スケーリングのアルファパラメータ。デフォルトは 16 です。
- ``target_modules``: アダプターを適用するモジュールの名前。デフォルトは ``all-linear`` です。詳細については `peft docs <https://huggingface.co/docs/peft/v0.15.0/en/package_reference/lora#peft.LoraConfig.target_modules>`_ を参照してください。

- ``use_liger``: Liger カーネルを有効にするかどうか。デフォルトは False です。True の場合、モデルに Liger カーネルを適用します（``liger-kernel`` に依存します）。

https://excalidraw.com/#json=pfhkRmiLm1jnnRli9VFhb,Ut4E8peALlgAUpr7E5pPCA

.. image:: https://github.com/user-attachments/assets/16aebad1-0da6-4eb3-806d-54a74e712c2d
```