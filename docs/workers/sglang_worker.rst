SGLang バックエンド
====================

最終更新日: 2025/05/31。

SGLang RL チームによる執筆（姓のアルファベット順に記載）

`Jingyi Chen <https://github.com/fzyzcjy>`_, `Yitong Guan <https://github.com/minleminzui>`_, `Zhuobin Huang <https://zobinhuang.github.io/sec_about/>`_, `Jiajun Li <https://github.com/guapisolo>`_, `Ji Li <https://github.com/GeLee-Q>`_, `Shenggui Li <https://franklee.xyz/about>`_, `Junrong Lin <https://github.com/ocss884>`_, `Xiang Long <https://github.com/SwordFaith>`_, `Rui Lu <https://scholar.google.com/citations?user=-MGuqDcAAAAJ>`_, `Jin Pan <https://jhinpan.github.io/>`_, `Shuai Shi <https://github.com/shuaills>`_, `Yushen Su <https://yushengsu-thu.github.io/>`_, `Xinyuan Tong <https://github.com/JustinTong0323>`_, `Chendong Wang <https://github.com/cedricbeta>`_, `Hanchen Zhang <https://scholar.google.com/citations?user=pGcJcagAAAAJ>`_, `Haoran Wang <https://ubecc.github.io/about/>`_, `Yongan Xiang <https://github.com/BearBiscuit05>`_, `Chengxing Xie <https://yitianlian.github.io/>`_, `Yuhao Yang <https://github.com/yhyang201>`_, `Jinwei Yao <https://kivi-yao.github.io/>`_, `Qiaolin Yu <https://github.com/Qiaolin-Yu>`_, `Yuzhen Zhou <https://github.com/zyzshishui>`_, `Chenyang Zhao <https://github.com/zhaochenyang20>`_



導入
------------
`SGLang <https://github.com/sgl-project/sglang>`_ は、最先端のオープンソース推論サービスエンジンであり、xAI に完全に採用され、Grok の研究およびサービングのすべての推論ニーズをサポートしています。

現在、verl はロールアウトフェーズ中に SGLang を推論エンジンとして使用することを完全にサポートしています。ロールアウトエンジンとして、SGLang はメモリ節約やマルチノードロールアウト機能など、vLLM と同等の機能カバレッジを提供します。verl と SGLang をインストールした後、起動スクリプトに ``actor_rollout_ref.rollout.name=sglang`` を追加するだけで、2 つの推論フレームワーク間をシームレスに切り替えることができます。

さらに、SGLang チームは、マルチターンエージェント RL、VLM RLHF、サーバーベース RLHF、および部分ロールアウトなどの機能をサポートするために精力的に取り組んでいます。関連する開発進捗は、`Tracking Roadmap <https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/issues/74>`_ で追跡できます。

インストール
------------
verl と共に SGLang をインストールするには、常に以下のコマンドに従ってください。

.. code-block:: bash
    
    pip install --upgrade pip
    # 現在 0.4.8。SGLang のバージョンはいつでも更新される可能性があるため、`setup.py` で指定されている最新バージョンを参照してください
    pip install -e ".[sglang]"

環境内に以下の依存関係が存在することを確認できます。

.. note::

    - **PyTorch**: 2.6.0+cu124
    - **CUDA**: 12.4
    - **flashinfer-python**: 0.2.5+cu124torch2.6
    - **SGLang**: 0.4.6.post5
    - **sgl-kernel**: 0.1.4

シングルマシンでの PPO トレーニングにおける推論バックエンドとしての SGLang の使用
------------------------------------------------------------------------------------
ここでは、簡単なテストのために Qwen/Qwen2-7B-Instruct モデルを gsm8k データセットで使用します。

1. 以下のコマンドを実行して、gsm8k データセットを準備します。

.. code-block:: bash

    python3 examples/data_preprocess/gsm8k.py

2. 以下のスクリプトを実行して、4 つの GPU を使用したシングルマシンで PPO 実験を実施します。

.. code-block:: bash

    export SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK=True
    PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
        data.train_files=$HOME/data/gsm8k/train.parquet \
        data.val_files=$HOME/data/gsm8k/test.parquet \
        data.train_batch_size=4096 \
        data.max_prompt_length=4096 \
        data.max_response_length=4096 \
        actor_rollout_ref.rollout.name=sglang \
        actor_rollout_ref.model.path=Qwen/Qwen2-7B-Instruct \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.actor.ppo_mini_batch_size=64 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
        actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
        critic.optim.lr=1e-5 \
        critic.model.path=Qwen/Qwen2-7B-Instruct \
        critic.ppo_micro_batch_size_per_gpu=4 \
        critic.model.fsdp_config.param_offload=True \
        critic.model.fsdp_config.optimizer_offload=True \
        algorithm.kl_ctrl.kl_coef=0.001 \
        trainer.logger=console \
        trainer.val_before_train=False \
        trainer.n_gpus_per_node=4 \
        trainer.nnodes=1 \
        trainer.save_freq=-1 \
        trainer.test_freq=10 \
        trainer.total_epochs=15 2>&1 | tee verl_demo.log

`SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK` をエクスポートする理由
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. ``verl`` は、サンプルの評価/生成に使用される ``SGLangRollout`` モジュールをロールアウト中に初期化します。

2. ``SGLangRollout`` は ``Engine`` を初期化し、さらにテンソル並列処理 (TP) をサポートするために使用される ``torch.distributed.DeviceMesh`` を初期化します。

3. ``DeviceMesh.init()`` は内部で参加するすべてのデバイスの利用可能な GPU メモリをチェックします。差が大きすぎる場合（約 10% 以上）、初期化の失敗やデッドロックを避けるために、直接エラーを報告します。

GPU メモリに不整合が生じる可能性があるのはなぜか
"""""""""""""""""""""""""""""""""""""""""""""""""

**1. Ray Distributed Actor が異なるタイミングでモデルをロードする**

``verl`` は Ray ベースのマルチプロセス、マルチ GPU 並列トレーニングを使用します。各 ``WorkerDict`` は異なるタイミングで呼び出される可能性があります。

.. code-block:: python

    self.rollout = SGLangRollout(...)

異なるワーカーが異なる時刻にモデルを初期化 → メモリ使用量が異なる。

**2. 初期化の遅延によりメモリのバイアスが発生する**

一部のワーカーは、モデルのロード/推論（例: ``generate_sequences()``、``compute_log_prob()``）を他のワーカーよりも早く開始します。
早期に開始したワーカーはすでに GPU メモリを使用 → 後から開始したワーカーのメモリはまだ空いている → メモリの差が生じる。

**3. SGLang の TP 初期化は「全デバイスブロードキャスト」を使用するが、均一な解放タイミングがない**

``SGLangRollout`` が GPU のサブセットのみに関与する場合でも、$SGLang$ の ``Engine`` 初期化は ``torch.distributed.init_process_group()`` を呼び出して重みをブロードキャストするため、以下のようになります。

- ロールアウトに関与しない GPU も通信に参加します。
- その後、メモリの不整合により ``DeviceMesh`` の初期化が失敗します。

**4. 異なる FSDP/TP ロード動作も不一致につながる**

以下のように使用する場合：

.. code-block:: bash

    actor.fsdp_config.param_offload=True  
    ref.fsdp_config.param_offload=True

一部のワーカーはパラメータを CPU に保持したまま、他の一部のワーカーはすでに GPU にシャーディングされている → 非対称なメモリレイアウトにつながります。

複数マシン間での PPO トレーニングにおける推論バックエンドとしての SGLang の使用
----------------------------------------------------------------------------------
SGLang は、IPv4 環境と IPv6 環境の両方で verl の RAY ベースのクロスノード推論を実行することもサポートしています。以下のスクリプトでは、クロスノード推論のために TP=16 を使用します。ノード IP が 10.94.16.4 の node0 と、ノード IP が 10.94.16.5 の node1 の 2 つの相互接続されたマシンを想定します。

1. node0 で Ray を起動します。

.. code-block:: bash

    ray start --head --dashboard-host=0.0.0.0

以下のプロンプトが表示されます。

.. code-block:: bash

    Usage stats collection is enabled. To disable this, add `--disable-usage-stats` to the command that starts the cluster, or run the following command: `ray disable-usage-stats` before starting the cluster. See https://docs.ray.io/en/master/cluster/usage-stats.html for more details.

    Local node IP: 10.94.16.4

    --------------------
    Ray runtime started.
    --------------------

    Next steps
    To add another node to this Ray cluster, run
        ray start --address='10.94.16.4:6379'

2. node1 を Ray クラスターに参加させます。

node1 で以下のコマンドを実行します。

.. code-block:: bash

    ray start --address='10.94.16.4:6379'

以下のコマンドを実行して、Ray クラスターに 2 つのノードがあることを確認します。

.. code-block:: bash

    ray status

クラスターに 16 基の GPU を持つ 2 つのノードがあることがわかります。

.. code-block:: bash

    ======== Autoscaler status: 2025-04-09 09:25:37.694016 ========
    Node status
    ---------------------------------------------------------------
    Active:
     1 node_ef382ffd687d8f6b060c1b68e63ada7341b936fe5b1901dd04de1027
     1 node_1eb4d7d07e793114c23a89d1a41f1f76acf6ef5b35af844a4ee8e4ba
    Pending:
     (no pending nodes)
    Recent failures:
     (no failures)

    Resources
    ---------------------------------------------------------------
    Usage:
     0.0/360.0 CPU
     0.0/16.0 GPU
     0B/3.39TiB memory
     0B/372.53GiB object_store_memory

3. 16 基の GPU を使用して、2 つのマシン間で TP=16 で meta-llama/Llama-3.1-8B-Instruct をトレーニングするための以下のスクリプトを実行します。

.. code-block:: bash

    DATA_DIR=$HOME/data/gsm8k

    python3 -m verl.trainer.main_ppo \
        actor_rollout_ref.rollout.name=sglang \
        data.train_files=$DATA_DIR/train.parquet \
        data.val_files=$DATA_DIR/test.parquet \
        data.train_batch_size=4096 \
        data.max_prompt_length=4096 \
        data.max_response_length=4096 \
        actor_rollout_ref.model.path=meta-llama/Llama-3.1-8B-Instruct \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.ppo_mini_batch_size=64 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
        actor_rollout_ref.rollout.tensor_model_parallel_size=16 \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
        actor_rollout_ref.rollout.free_cache_engine=True \
        actor_rollout_ref.ref.log_prob_micro_batch_size=16 \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        critic.optim.lr=1e-5 \
        critic.model.use_remove_padding=True \
        critic.model.path=meta-llama/Llama-3.1-8B-Instruct \
        critic.model.enable_gradient_checkpointing=True \
        critic.ppo_micro_batch_size=16 \
        critic.model.fsdp_config.param_offload=True \
        critic.model.fsdp_config.optimizer_offload=True \
        algorithm.kl_ctrl.kl_coef=0.001 \
        trainer.critic_warmup=0 \
        trainer.logger=console \
        trainer.val_before_train=True \
        trainer.n_gpus_per_node=8 \
        trainer.nnodes=2 \
        trainer.save_freq=-1 \
        trainer.test_freq=10 \
        trainer.total_epochs=15 2>&1 | tee verl_demo.log