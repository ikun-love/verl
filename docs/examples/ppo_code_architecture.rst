PPO の例のアーキテクチャ
========================

最終更新日: 02/17/2025.

LLM のポストトレーニングで最も広く使用されているアルゴリズムである、Proximal Policy Optimization (PPO) アルゴリズムから始めましょう。

PPO アルゴリズム例のメインのエントリーポイントは、`main_ppo.py <https://github.com/volcengine/verl/blob/main/verl/trainer/main_ppo.py>`\_ です。このチュートリアルでは、`main_ppo.py <https://github.com/volcengine/verl/blob/main/verl/trainer/main_ppo.py>`\_ のコードアーキテクチャを順を追って説明します。

データの定義
---------------

ユーザーはデータセットを前処理し、Parquet ファイルとして保存する必要があります。
そして、Parquet ファイルをロードおよびトークン化するために `RLHFDataset` を実装します。

``RLHFDataset`` (デフォルトの場合) では、少なくとも 1 つのフィールドが必要です。

- ``prompt``: 文字列のプロンプトを含む

データセットを Parquet ファイルに処理する例は、`data_preprocess directory <https://github.com/volcengine/verl/blob/main/examples/data_preprocess>`\_ で既に提供されています。現在、GSM8k、MATH、Hellasage、Full\_hh\_rlhf データセットの前処理をサポートしています。詳細については、:doc:`../preparation/prepare_data` を参照してください。

異なるデータセットに対する報酬関数の定義
--------------------------------------------------

このメインのエントリーポイントでは、ユーザーは PPO トレーニングで使用されるデータセット (またはアプリケーション) に基づいて独自の報酬関数を定義するだけで済みます。

例えば、``\_select\_rm\_score\_fn`` では、`GSM8k <https://github.com/volcengine/verl/blob/main/verl/utils/reward_score/gsm8k.py>`\_ および `MATH <https://github.com/volcengine/verl/blob/main/verl/utils/reward_score/math.py>`\_ データセットの報酬関数を既に提供しています。``RewardManager`` では、`data_source` に基づいて報酬スコアを計算し、対応する報酬関数を選択します。一部の RLHF データセット (例: full\_hh\_rlhf) では、報酬モデルを使用して、報酬関数なしで応答を評価します。この場合、``RewardManager`` は、報酬モデルによって直接計算された ``rm\_score`` を返します。

詳細な実装については、`reward functions <https://github.com/volcengine/verl/blob/main/verl/utils/reward_score>`\_ を参照してください。

ワーカークラスの定義
---------------------

.. code:: python

   if config.actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"}: # FSDP バックエンドの場合
       assert config.critic.strategy in {"fsdp", "fsdp2"}
       from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker
       from verl.single_controller.ray import RayWorkerGroup
       ray_worker_group_cls = RayWorkerGroup

   elif config.actor_rollout_ref.actor.strategy == 'megatron': # Megatron バックエンドの場合
       assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
       from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker
       from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
       ray_worker_group_cls = NVMegatronRayWorkerGroup # Megatron-LM 用の Ray ワーカークラス

   else:
       raise NotImplementedError

   from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

   role_worker_mapping = {
       Role.ActorRollout: ActorRolloutRefWorker,
       Role.Critic: CriticWorker,
       Role.RefPolicy: ActorRolloutRefWorker
   }

   global_pool_id = 'global_pool'
   resource_pool_spec = {
       global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
   }
   mapping = {
       Role.ActorRollout: global_pool_id,
       Role.Critic: global_pool_id,
       Role.RefPolicy: global_pool_id,
   }

ステップ 1: ロールとワーカー間のマッピングの構築
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

ロールとは、同じプロセス内のワーカーグループを表します。`ray_trainer.py <https://github.com/volcengine/verl/blob/main/verl/trainer/ppo/ray_trainer.py#L38>`\_ でいくつかのロールを事前に定義しています。

.. code:: python

   class Role(Enum):
       """
       To create more roles dynamically, you can subclass Role and add new members
       """
       Actor = 0  # このワーカーは Actor のみを持つ
       Rollout = 1 # このワーカーは Rollout のみを持つ
       ActorRollout = 2 # このワーカーは actor と rollout の両方を持つ、これは HybridEngine
       Critic = 3 # このワーカーは critic のみを持つ
       RefPolicy = 4 # このワーカーは reference policy のみを持つ
       RewardModel = 5 # このワーカーは reward model のみを持つ
       ActorRolloutRef = 6 # このワーカーは actor, rollout, reference policy を同時に含む

ステップ 2: このロールに対応するワーカークラスの定義
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``ActorRolloutRefWorker`` は事前に実装されており、異なる設定により、スタンドアロンの actor、スタンドアロンの rollout、ActorRollout ハイブリッドエンジン、または ActorRolloutRef ハイブリッドエンジンになります。
- PyTorch FSDP と Megatron-LM の 2 つの異なるバックエンドに対して、``Actor``、``Rollout``、``Critic``、``Reward Model``、``Reference model`` のワーカーも事前実装されています。
  詳細については、`FSDP Workers <https://github.com/volcengine/verl/blob/main/verl/workers/fsdp_workers.py>`\_ および `Megatron-LM Workers <https://github.com/volcengine/verl/blob/main/verl/workers/megatron_workers.py>`\_ を参照してください。

ステップ 3: リソースプールの ID とリソースプール仕様の定義
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- リソースプールは、グローバル GPU リソースの分割であり、``resource_pool_spec`` は ID から GPU 数へのマッピング辞書です。

  - 上記の例では、グローバルリソースプール global\_pool\_id を定義し、このポストトレーニングタスクのすべての GPU を使用して、この 1 つのリソースプールにすべてのロールを配置しました。これは、すべてのモデルが同じ GPU セットを共有する**共同配置 (co-locate)** 配置を参照します。

- 高度な使用方法については、リソースプールと配置を参照してください。

報酬モデル/関数の定義
------------------------------

.. code:: python

   # 多ソース報酬関数を採用する必要があります
   # - ルールベースの rm の場合、報酬スコアを直接呼び出します
   # - モデルベースの rm の場合、モデルを呼び出します
   # - コード関連のプロンプトの場合、テストケースがあればサンドボックスに送信します
   # - 最後に、すべての報酬を結合します
   # - 報酬のタイプはデータのタグに依存します
   if config.reward_model.enable:
       from verl.workers.fsdp_workers import RewardModelWorker
       role_worker_mapping[Role.RewardModel] = RewardModelWorker
       mapping[Role.RewardModel] = global_pool_id
    
   reward_fn = RewardManager(tokenizer=tokenizer, num_examine=0)

   # 検証には常に関数ベースの RM を使用することに注意してください
   val_reward_fn = RewardManager(tokenizer=tokenizer, num_examine=1)

   resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

すべてのタスクがモデルベースの RM を使用するわけではないため、ユーザーはここでモデルベースの RM か関数ベースの RM かを定義する必要があります。

- モデルベースの RM の場合、``RewardModel`` ロールをリソースマッピングに直接追加し、リソースプールマッピングに追加します。

  - 事前定義された ``RewardModelWorker`` は、Hugging Face の ``AutoModelForSequenceClassification`` の構造を持つモデルのみをサポートしていることに注意してください。そうでない場合は、`FSDP Workers <https://github.com/volcengine/verl/blob/main/verl/workers/fsdp_workers.py>`\_ および `Megatron-LM Workers <https://github.com/volcengine/verl/blob/main/verl/workers/megatron_workers.py>`\_ で独自の RewardModelWorker を定義する必要があります。

- 関数ベースの RM の場合、ユーザーは各データセットの報酬関数を分類することが求められます。

.. code:: python

   def _select_rm_score_fn(data_source):
       if data_source == 'openai/gsm8k':
           return gsm8k.compute_score
       elif data_source == 'lighteval/MATH':
           return math.compute_score
       else:
           raise NotImplementedError

実装されている報酬関数については、`directory <https://github.com/volcengine/verl/blob/main/verl/utils/reward_score/>`\_ を参照してください。

PPO Trainer の定義、初期化、実行
------------------------------------

.. code:: python

   trainer = RayPPOTrainer(config=config,
                           tokenizer=tokenizer,
                           role_worker_mapping=role_worker_mapping,
                           resource_pool_manager=resource_pool_manager,
                           ray_worker_group_cls=ray_worker_group_cls,
                           reward_fn=reward_fn,
                           val_reward_fn=val_reward_fn)
   trainer.init_workers()
   trainer.fit()

- 最初に、ユーザーの設定、トークナイザー、および上記ですべてのワーカーマッピング、リソースプール、ワーカーグループ、報酬関数を使用して ``RayPPOTrainer`` を初期化します。
- 次に、``trainer.init_workers()`` を呼び出して、割り当てられた GPU (リソースプール内) でモデルを初期化します。
- 実際の PPO トレーニングは ``trainer.fit()`` で実行されます。

verl は、Ray モデルワーカー、リソースプール、報酬関数を再利用することで、他の RL アルゴリズムに容易に拡張できます。詳細については、:doc:`extension<../advance/dpo_extension>` を参照してください。

``RayPPOTrainer`` の詳細は、:doc:`Ray Trainer<../workers/ray_trainer>` で説明されています。