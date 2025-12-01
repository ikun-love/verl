PPO Ray Trainer
===============

最終更新日: 02/12/2025.

ここでは、ドライバープロセス上で、単一の CPU/GPU ノード（デフォルトは CPU）で動作するトレーナーである RayPPOTrainer を実装します。

PPORayTrainer には、データ準備、`WorkerGroup` の初期化、PPO トレーニングループのための 3 つのコア機能が含まれています。

データ準備
----------------

``PPORayTrainer`` は単一のプロセスとして、データセットから完全なサンプルバッチ（プロンプト）をロードし、その後、異なる GPU 上で実行されている複数の `worker_groups` にディスパッチする役割を担います。

データロードを一般化するために、プリプロセスの施された parquet ファイルをロードし、プロンプトにチャットテンプレートを適用し、パディングを追加し、最大プロンプト長を超えるプロンプトを切り捨て、トークン化を行う ``RLHFDataset`` クラスを実装します。

```python
self.train_dataset = RLHFDataset(data_files=self.config.data.train_files,
                                    tokenizer=self.tokenizer,
                                    config=self.config.data)
```

その後、データローダーは PPO のミニバッチサイズでデータセットをイテレートします。

WorkerGroup の初期化
--------------------------

まず、指定された一連の GPU 上でアクターモデルの ``WorkerGroup`` を初期化するための基本的な実装について説明します。

```python
# max_colocate_count は、各 RayResourcePool 内の WorkerGroups の数（すなわちプロセス数）を意味します
# FSDP バックエンドの場合、すべての WorkerGroup を 1 つにマージするために max_colocate_count=1 を推奨します。
# Megatron バックエンドの場合、異なるモデルに対して異なる WorkerGroup を利用できるように、max_colocate_count>1 を推奨します。
resource_pool = RayResourcePool(process_on_nodes=[config.trainer.n_gpus_per_node] * config.trainer.nnodes,
                                use_gpu=True,
                                max_colocate_count=1)
# リモートで初期化されるアクターのロールアウトクラスを定義します
actor_rollout_cls = RayClassWithInitArgs(cls=ActorRolloutWorker)
# アクターロールアウトのワーカーグループを定義します
actor_rollout_worker_group = MegatronRayWorkerGroup(resource_pool=resource_pool,
                                                     ray_cls_with_init=actor_rollout_cls,
                                                     default_megatron_kwargs=config.actor_rollout.megatron)
```

上記の `actor_rollout_worker_group`、``critic_worker_group``、および ``ref_worker_group`` のような異なる WorkerGroup は、上記の実装では独立したプロセス上に存在します。

ドライバープロセスは、``actor_rollout_worker_group`` およびその他の役割内の分散計算関数を呼び出して、RL トレーニングループを構築できます。

同じ GPU セットにコロケートされているモデルについては、異なる役割の ``worker_group`` を同じプロセスにマージすることで、さらにきめ細かな最適化を提供します。この最適化により、異なるプロセス間での冗長な CUDA/分散コンテキストを節約できます。

```python
# WorkerGroup の初期化
# 注意: もし各役割に対して異なるリソースプールを使用したい場合（異なる並列サイズをサポート可能）、
# `create_colocated_worker_cls` を使用すべきではありません。代わりに、異なるリソースプールを異なるワーカーグループに直接渡します。
# 詳細については TODO(url) を参照してください。
all_wg = {}
for resource_pool, class_dict in self.resource_pool_to_cls.items():
    worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
    wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls)
    spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
    all_wg.update(spawn_wg)

if self.use_critic:
    self.critic_wg = all_wg['critic']
    self.critic_wg.init_model()

if self.use_reference_policy:
    self.ref_policy_wg = all_wg['ref']
    self.ref_policy_wg.init_model()

if self.use_rm:
    self.rm_wg = all_wg['rm']
    self.rm_wg.init_model()

# vllm が KV キャッシュメモリについてより良い推定を行えるように、最後にロールアウトを作成する必要があります
self.actor_rollout_wg = all_wg['actor_rollout']
self.actor_rollout_wg.init_model()
```

.. note:: Megatron バックエンドの場合、``worker\_groups`` を同じプロセスにマージすると、すべての役割が同じ 3D 並列サイズを利用することになります。これを最適化するには、同じ分散コンテキスト内で各役割に対して複数の 3D プロセスグループを維持する必要があるかもしれません。異なる役割に対して異なる 3D 並列サイズを使用したい場合は、最初のコードブロックと類似したアーキテクチャに従って、各役割の ``worker\_group`` を初期化してください。


PPO トレーニングループ
-----------------

PPO トレーニングループは、各役割の `worker_group` 内の関数を呼び出すことによって実装されます。各関数の入出力データは、`protocol.py <https://github.com/volcengine/verl/blob/main/verl/protocol.py>`\_ で実装されている ``DataProto`` オブジェクトです。トレーニングループ内では、トレーナーはワーカーの関数のラッパー（ラップされているもの）にラップされた転送プロトコルに従って、データを異なる GPU にディスパッチ/収集します。PPO のマイクロバッチの計算は、``update_actor`` および ``update_critic`` 関数内で処理されます。

DPO や GRPO などの他の RLHF アルゴリズムへの拡張については、:doc:`../advance/dpo_extension` を参照してください。

```python
def fit(self):
    """
    PPO のトレーニングループ。
    ドライバープロセスは、PPO データフローを構築するために RPC を介してワーカーグループの計算関数を呼び出すだけで済みます。
    軽量なアドバンテージ計算はドライバープロセス上で行われます。
    """
    from verl.utils.tracking import Tracking
    from omegaconf import OmegaConf

    logger = Tracking(project_name=self.config.trainer.project_name,
                        experiment_name=self.config.trainer.experiment_name,
                        default_backend=self.config.trainer.logger,
                        config=OmegaConf.to_container(self.config, resolve=True))

    global_steps = 0

    # トレーニング前にバリデーションを実行します
    # 現在、reward_function を使用したバリデーションのみをサポートしています。
    if self.val_reward_fn is not None:
        val_metrics = self._validate()
        pprint(f'初期バリデーションメトリクス: {val_metrics}')

    for epoch in range(self.config.trainer.total_epochs):
        for batch_dict in self.train_dataloader:
            metrics = {}

            batch: DataProto = DataProto.from_single_dict(batch_dict)
            # batch = batch.to('cuda')

            # 生成のためにキーをポップします
            gen_batch = batch.pop(batch_keys=['input_ids', 'attention_mask', 'position_ids'])

            # バッチを生成します
            with Timer(name='gen', logger=None) as timer:
                gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
            metrics['timing/gen'] = timer.last

            batch = batch.union(gen_batch_output)

            if self.use_reference_policy:
                # リファレンスの log_prob を計算します
                with Timer(name='ref', logger=None) as timer:
                    ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                    batch = batch.union(ref_log_prob)
                metrics['timing/ref'] = timer.last

            # 値を計算します
            with Timer(name='values', logger=None) as timer:
                values = self.critic_wg.compute_values(batch)
                batch = batch.union(values)
            metrics['timing/values'] = timer.last

            with Timer(name='adv', logger=None) as timer:
                # スコアを計算します。モデルベースと関数ベースの両方をサポートします。
                # まず報酬モデルを使用してスコアを計算します。その後、reward_fn を呼び出して、
                # 報酬モデルからの結果とルールベースの結果を結合します。
                if self.use_rm:
                    # まず報酬モデルのスコアを計算します
                    reward_tensor = self.rm_wg.compute_rm_score(batch)
                    batch = batch.union(reward_tensor)

                # ルールベースの rm と結合します
                reward_tensor = self.reward_fn(batch)
                batch.batch['token_level_scores'] = reward_tensor

                # 報酬を計算します。kl_penalty が利用可能な場合は適用します
                batch, kl_metrics = apply_kl_penalty(batch,
                                                        kl_ctrl=self.kl_ctrl_in_reward,
                                                        kl_penalty=self.config.algorithm.kl_penalty)
                metrics.update(kl_metrics)

                # アドバンテージを計算します。これはドライバープロセスで実行されます
                batch = compute_advantage(batch,
                                            self.config.algorithm.gamma,
                                            self.config.algorithm.lam,
                                            adv_estimator=self.config.algorithm.adv_estimator)
            metrics['timing/adv'] = timer.last

            # クリティックを更新します
            if self.use_critic:
                with Timer(name='update_critic', logger=None) as timer:
                    critic_output = self.critic_wg.update_critic(batch)
                metrics['timing/update_critic'] = timer.last
                critic_output_metrics = reduce_metrics(critic_output.meta_info['metrics'])
                metrics.update(critic_output_metrics)

            # クリティックのウォームアップを実装します
            if self.config.trainer.critic_warmup <= global_steps:
                # アクターを更新します
                with Timer(name='update_actor', logger=None) as timer:
                    actor_output = self.actor_rollout_wg.update_actor(batch)
                metrics['timing/update_actor'] = timer.last
                actor_output_metrics = reduce_metrics(actor_output.meta_info['metrics'])
                metrics.update(actor_output_metrics)

            # バリデーション
            if self.val_reward_fn is not None and (global_steps + 1) % self.config.trainer.test_freq == 0:
                with Timer(name='testing', logger=None) as timer:
                    val_metrics: dict = self._validate()
                    val_metrics = {f'val/{key}': val for key, val in val_metrics.items()}
                metrics['timing/testing'] = timer.last
                metrics.update(val_metrics)

            # メトリクスを収集します
            data_metrics = compute_data_metrics(batch=batch)
            metrics.update(data_metrics)

            # TODO: さまざまなバックエンドをサポートする標準的なロガーを作成します
            logger.log(data=metrics, step=global_steps)

            if self.config.trainer.save_freq > 0 and (global_steps + 1) % self.config.trainer.save_freq == 0:
                actor_local_path = os.path.join(self.config.trainer.default_local_dir, 'actor',
                                                f'global_step_{global_steps}')
                actor_remote_path = os.path.join(self.config.trainer.default_hdfs_dir, 'actor')
                self.actor_rollout_wg.save_checkpoint(actor_local_path, actor_remote_path)

                if self.use_critic:
                    critic_local_path = os.path.join(self.config.trainer.default_local_dir, 'critic',
                                                        f'global_step_{global_steps}')
                    critic_remote_path = os.path.join(self.config.trainer.default_hdfs_dir, 'critic')
                    self.critic_wg.save_checkpoint(critic_local_path, critic_remote_path)

            global_steps += 1

    # トレーニング後にバリデーションを実行します
    if self.val_reward_fn is not None:
        val_metrics = self._validate()
        pprint(f'最終バリデーションメトリクス: {val_metrics}')