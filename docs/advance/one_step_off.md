# レシピ: One Step Off Policy Async Trainer

**作成者:** `https://github.com/meituan-search`

最終更新日: 07/17/2025.

## 概要 (Introduction)

### 背景 (Background)

現在、verlで実装されている強化学習のトレーニングプロセスは、PPO、GRPO、DAPOといった確立された手法のアルゴリズムワークフローに従い、同期的に動作します。各ステップでは、最新のモデルによってトレーニングサンプルが生成され、トレーニング完了後にモデルが更新されます。このアプローチはオフポリシー強化学習と整合し、RLトレーニングを安定化させますが、深刻な効率性の問題があります。モデルの更新は、生成フェーズにおける最長の出力が完了するまで待機する必要があります。ロングテールサンプル（裾の長いサンプル）の生成中にGPUがアイドル状態になり、著しい未活用が生じます。サンプル生成におけるロングテール問題が深刻であればあるほど、全体のトレーニング効率は低下します。例えば、DAPO 32Bのトレーニングでは、Rolloutフェーズが全時間のおよそ 70% を占めますが、リソースを増やしてもRolloutの期間は短縮されません。

![DAPO 32B Math Performance](
https://raw.githubusercontent.com/eric-haibin-lin/verl-community/refs/heads/main/docs/dapo_32b_math.png)
> ソースデータ: https://wandb.ai/verl-org/DAPO%20Reproduction%20on%20verl/workspace?nw=nwusertongyuxuan361

### 解決策 (Solution)

この問題を緩和するために、**One Step Off Async Trainer** を実装しました。このアプローチは、生成プロセスとトレーニングプロセスを並列化し、**前ステップで生成されたサンプルを現在のトレーニングに使用**します。また、リソースを適切にパーティショニングし、生成専用のリソースを割り当て、残りを自動的にトレーニングに割り当てます。生成フェーズに割り当てるリソースを削減することで、ロングテールサンプル生成中のGPUアイドル時間を軽減します。このプロセス全体を通じて、生成とトレーニングのパラメータは1ステップオフポリシーを維持します。

![One Step Off Policy Diagram](
https://raw.githubusercontent.com/eric-haibin-lin/verl-community/refs/heads/main/docs/one_step_off_policy.png)
> 参照: [AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](
> https://arxiv.org/abs/2505.24298)

我々の主な貢献は以下の通りです:

1. **並列な生成とトレーニング**:
   次のバッチのサンプルは、現在のバッチのトレーニング中に非同期的に生成されます。

2. **リソースの分離 (Resource Isolation)**:
   `hybrid_engine`とは異なり、この手法ではRolloutのために明示的なリソース割り当てが必要となり、残りのリソースは自動的にトレーニングに割り当てられます。

3. **NCCL パラメータ同期**:
   NCCL プリミティブを使用して、生成モジュールとトレーニングモジュール間でシームレスにパラメータ転送を行います。

### 実験結果 (Experimental Results)

- **マシンの構成**: 16 基の H20 GPU を搭載した 2 ノード
   - 生成: 4 GPU
   - トレーニング: 12 GPU
- **モデル**: Qwen2.5-Math-7B
- **Rollout 設定**:
- **最大応答長 (Max Response Length)**: FSDP2: 20,480 トークン; Megatron: 8,192 トークン
- **アルゴリズム**: DAPO
- **Rollout エンジン**: vLLM

| training mode          | engine        | step | gen | wait_prev_gen | generate_sequences | old_log_prob | update_actor | total time    | acc/best@32/mean | acc/maj@32/mean |
|------------------------|---------------|------|-----|---------------|--------------------|--------------|--------------|---------------|------------------|-----------------|
| colocate sync          | VLLM+FSDP2    | 749  | 321 | -             | 247                | 88           | 286          | 19h18m        | 0.5948           | 0.417           |
| one-step-overlap async | VLLM+FSDP2    | 520  | -   | 45            | 458                | 108          | 337          | 15h34m（+23%）  | 0.6165           | 0.494           |
| colocate sync          | VLLM+Megatron | 699  | 207 | -             | 162                | 119          | 344          | 18h21m        | 0.605            | 0.4217          |
| one-step-overlap async | VLLM+Megatron | 566  | -   | 59            | 501                | 120          | 347          | 13h06m (+40%) | 0.6569           | 0.4038          |

* colocate sync: step ≈ gen + old\_log\_prob + update\_actor
* one-step-overlap async: step ≈ wait\_prev\_gen + old\_log\_prob + update\_actor

![One Step Off Megatron Performance](
https://raw.githubusercontent.com/eric-haibin-lin/verl-community/refs/heads/main/docs/one_step_off_megatron.png)

> ソースデータ: https://wandb.ai/hou-zg-meituan/one-step-off-policy?nw=nwuserhouzg

## 実装 (Implementation)

### One Step Off Policy Async Pipeline

我々が実装した **One Step Off Policy Async Pipeline** は、最小限のコストで既存のトレーニングロジックにシームレスに統合され、エポック遷移時の継続的な動作を `create_continuous_iterator` 経由で維持しつつ、追加のサンプルストレージ管理の必要性を排除します。コアメカニズムは、非同期Rollout生成に `async_gen_next_batch` を使用します。

```python
# iterator generator, simplify one-step integration of the training process
def _create_continuous_iterator(self):
   for epoch in range(self.config.trainer.total_epochs):
      iterator = iter(self.train_dataloader)
      for batch_dict in iterator:
         yield epoch, batch_dict


# read next batch samples, parameters sync and launch asyn gen_seq
def _async_gen_next_batch(self, continuous_iterator):
   # read train_data
   try:
      epoch, batch_dict = next(continuous_iterator)
   except StopIteration:
      return None
   batch = DataProto.from_single_dict(batch_dict)
   gen_batch = batch_pocess(batch)
   # sync weights from actor to rollout
   self.sync_rollout_weights()
   # async generation
   gen_batch_output = self.rollout_wg.async_generate_sequences(gen_batch)
   # future encapsulated
   return GenerationBatchFuture(epoch, batch, gen_batch_output)


continuous_iterator = self._create_continuous_iterator()
# run rollout first to achieve one-step-off
batch_data_future = self._async_gen_next_batch(continuous_iterator)

while batch_data_future is not None:
   # wait for the gen_seq result from the previous step
   batch = batch_data_future.get()
   # launch the next async call to generate sequences
   batch_data_future = self._async_gen_next_batch(continuous_iterator)

   # compute advantages
   batch = critic.compute_values(batch)
   batch = reference.compute_log_prob(batch)
   batch = reward.compute_reward(batch)
   batch = compute_advantages(batch)

   # model update
   critic_metrics = critic.update_critic(batch)
   actor_metrics = actor.update_actor(batch)
```

### パラメータ同期 (Parameter Synchronization)

注目すべき点は、我々のncclベースのRolloutモデルの重み更新が優れたパフォーマンスを発揮することです。ほとんどの場合、レイテンシは 300ms 未満であり、RLHF にとっては無視できるレベルです。

> **sync_rollout_weights**: アクターからRolloutへのパラメータ同期にかかる時間は、ncclで実装されているため非常に高速で、ほぼ無視できます。

```python
class ActorRolloutRefWorker:
   # actor acquires the meta-info of model parameters for parameter sync
   @register(dispatch_mode=Dispatch.ONE_TO_ALL)
   def get_actor_weights_info(self):
      params = self._get_actor_params()
      ret = []
      for key, tensor in params.items():
         ret.append((key, tensor.size(), tensor.dtype))
      self._weights_info = ret
      return ret

   # rollout sets the meta-info of model parameters for parameter sync
   @register(dispatch_mode=Dispatch.ONE_TO_ALL)
   def set_actor_weights_info(self, weights_info):
      self._weights_info = weights_info


class AsyncRayPPOTrainer(RayPPOTrainer):
   def init_workers(self):
      ...
      # rollout obtains the meta-info of model parameters from the actor for parameter sync
      weights_info = self.actor_wg.get_actor_weights_info()[0]
      self.rollout_wg.set_actor_weights_info(weights_info)

      # Create an actor-rollout communication group for parameter sync
      self.create_weight_sync_group
```

```python
# The driving process invokes the actor and rollout respectively to create a weight synchronization group based on nccl/hccl.
def create_weight_sync_group(self):
   master_address = ray.get(self.actor_wg.workers[0]._get_node_ip.remote())
   master_port = ray.get(self.actor_wg.workers[0]._get_free_port.remote())
   world_size = len(self.actor_wg.workers + self.rollout_wg.workers)
   self.actor_wg.create_weight_sync_group(
      master_address,
      master_port,
      0,
      world_size,
   )
   ray.get(
      self.rollout_wg.create_weight_sync_group(
            master_address,
            master_port,
            len(self.actor_wg.workers),
            world_size,
      )
   )

# drive process call the actor and rollout respectively to sync parameters by nccl
def sync_rollout_weights(self):
   self.actor_wg.sync_rollout_weights()
   ray.get(self.rollout_wg.sync_rollout_weights())


# fsdp model parameter sync
@register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
def sync_rollout_weights(self):
   params = self._get_actor_params() if self._is_actor else None
   if self._is_rollout:
      inference_model = (
         self.rollout.inference_engine.llm_engine.model_executor.driver_worker.worker.model_runner.model
      )
      from verl.utils.vllm.patch import patch_vllm_moe_model_weight_loader
      patch_vllm_moe_model_weight_loader(inference_model)
   # Model parameters are broadcast tensor-by-tensor from actor to rollout
   for key, shape, dtype in self._weights_info:
      tensor = torch.empty(shape, dtype=dtype, device=get_torch_device().current_device())
      if self._is_actor:
         assert key in params
         origin_data = params[key]
         if hasattr(origin_data, "full_tensor"):
            origin_data = origin_data.full_tensor()
         if torch.distributed.get_rank() == 0:
            tensor.copy_(origin_data)
      from ray.util.collective import collective

      collective.broadcast(tensor, src_rank=0, group_name="actor_rollout")
      if self._is_rollout:
         inference_model.load_weights([(key, tensor)])
```

## 使用方法 (Usage)

### FSDP2 設定例 (FSDP2 Configuration Example)

```shell
python3 -m recipe.one_step_off_policy.async_main_ppo \
    --config-path=config \
    --config-name='one_step_off_ppo_trainer.yaml' \
    actor_rollout_ref.actor.strategy=fsdp2 \
    # actor and rollout are placed separately
    actor_rollout_ref.hybrid_engine=False \
    # actor and rollout resource
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=6 \
    rollout.nnodes=1 \
    rollout.n_gpus_per_node=2
```

### Megatron 設定例 (Megatron Configuration Example)

```shell
python3 -m recipe.one_step_off_policy.async_main_ppo \
    --config-path=config \
    --config-name='one_step_off_ppo_megatron_trainer.yaml' \
    actor_rollout_ref.actor.strategy=megatron \
    # actor and rollout are placed separately
    actor_rollout_ref.hybrid_engine=False \
    # actor and rollout resource
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=6 \
    rollout.nnodes=1 \
    rollout.n_gpus_per_node=2
```

### 設定ガイドライン (Configuration Guidelines)

1. **カード枚数の関係性 (Card Number Relationships)**
   最適なバッチ分配のため、以下の関係性を維持してください。
   - `actor_rollout_ref.rollout.n` は、以下すべての整除数である必要があります。
     `trainer.n_gpus_per_node * trainer.nnodes`
   - `actor_rollout_ref.rollout.n * data.train_batch_size` は、以下によって均等に除算される必要があります。
     `trainer.n_gpus_per_node * trainer.nnodes`

   > 根拠: トレーニングGPU全体にトレーニングサンプルを均等に分散させるために必要となります（Rolloutに部分的なリソースを使用する場合）。

2. **動的なリソースチューニング (Dynamic Resource Tuning)**
   フェーズの期間に基づいて、`trainer.nnodes`、`trainer.n_gpus_per_node`、`rollout.nnodes`、`rollout.n_gpus_per_node` を調整してください。
   - **理想的な状態**: Rolloutフェーズとトレーニングフェーズの期間が同程度になる。
   - **診断メトリクス**:
      - `wait_prev_gen` の期間を監視する
      - `sequence_length` の分布を分析する
   - **調整戦略**:
      - `wait_prev_gen` が高い + シーケンス長が均一である → Rolloutリソースを増やす
      - `wait_prev_gen` が高い + ロングテールシーケンスがある → 停止基準を最適化する（リソース増加は効果がない）
   > **wait_prev_gen**: 前回のRolloutの終了を待機して消費された時間（完全にオーバーラップしなかった部分）。
   **リソース構成戦略:**
   - **リソース制約シナリオ**: GPU割り当て比率を調整することでリソース利用率を最適化し、ノード数を等しく保ち、トレーニングとRolloutがノードを共有できるようにします。
      - `trainer.nnodes = rollout.nnodes` を設定し、`trainer.n_gpus_per_node + rollout.n_gpus_per_node = physical_gpus_per_node` とします。`n_gpus_per_node` を調整してRolloutリソースの割り当てを制御します。
   - **リソース豊富なシナリオ**: ノード数を調整することでパフォーマンスを最適化し、1ノードあたりのGPU数を等しく保ち、トレーニングとRolloutの並列性を独立してスケーリングできるようにします。
      - `trainer.n_gpus_per_node = rollout.n_gpus_per_node` を設定し、最適なパフォーマンスを達成するために `trainer.nnodes` と `rollout.nnodes` を調整してRolloutリソースの割り当てを制御します。
   > **注意**: システム全体で必要なノード数は、単純に `trainer.nnodes + rollout.nnodes` ではありません。実際の計算はGPU容量に依存します。
   > - `trainer.n_gpus_per_node + rollout.n_gpus_per_node <= physical_gpus_per_node` の場合、
       > 必要なノード数は `max(trainer.nnodes, rollout.nnodes)` となります。
   > - `trainer.n_gpus_per_node + rollout.n_gpus_per_node > physical_gpus_per_node` の場合、
       > 必要なノード数は `trainer.nnodes + rollout.nnodes` となります。

## 機能サポート (Functional Support)

| カテゴリ           | サポート状況                                                                                               |
|--------------------|-----------------------------------------------------------------------------------------------------------------|
| train engine       | FSDP2<br/> Megatron                                                                                             |
| rollout engine     | vLLM                                                                                                            |
| AdvantageEstimator | GRPO<br/> GRPO\_PASSK<br/> REINFORCE\_PLUS\_PLUS<br/> RLOO<br/> OPO<br/> REINFORCE\_PLUS\_PLUS\_BASELINE<br/>GPG |
| Reward             | すべて (all)                                                                                                    |