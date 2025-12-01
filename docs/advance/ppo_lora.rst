RL(HF) アルゴリズムと LoRA サポート
===========================================

最終更新日: 06/05/2025.

PPO、GRPO などの強化学習アルゴリズムに対して、LoRA (Low-Rank Adaptation) をサポートしています。

LoRA は、事前学習済みの重み（通常は線形層）に、学習可能な低ランク行列を挿入する、パラメーター効率の良いファインチューニング技術です。これにより、メモリフットプリントと計算コストが削減され、限られたハードウェアで大規模モデルをファインチューニングすることが可能になります。

これにより得られる利点は以下のとおりです。

- 控えめなハードウェア（例: 8x80G GPU）を用いた、非常に大きなモデル（例: 70B 以上）での強化学習の実行
- メモリ使用量の削減による、より大きなバッチサイズの有効化
- モデルの転送とデプロイメントの簡素化（保存が必要なのは LoRA アダプターのみ）
- `SLoRA <https://arxiv.org/abs/2311.03285>`_ や `CCoE <https://arxiv.org/abs/2407.11686>`_ のような技術と組み合わせることで、複数の LoRA アダプターを効率的に提供可能

このガイドでは、RL トレーニングで LoRA を有効にする方法と、関連するパラメーターの設定方法について説明します。

使用ガイド
------------------------
1. LoRA は `verl.trainer.ppo.ray_trainer.RayPPOTrainer` で利用可能です。具体的な例は、`verl.trainer.main_ppo` エントリポイントを通じて提供されています。

2. 現在、LoRA は Hugging Face の PEFT を介してサポートされており、fsdp/fsdp2 および vllm バックエンドでのみ利用可能です（sglang サポートは近日公開予定）。

- `strategy=fsdp` または `strategy=fsdp2`
- `rollout.name=vllm`

3. LoRA に必要な設定:

- `actor_rollout_ref.model.lora_rank`: int 型。0 より大きい適切な値（例: 8、16、32、64）に設定します。
- `actor_rollout_ref.model.lora_alpha`: float 型。LoRA におけるアルファ項です。
- `actor_rollout_ref.rollout.load_format="safetensors"`: 必須です。これにより、vLLM がベースモデルをロードできるようになります。
- `actor_rollout_ref.model.target_modules`: LoRA のターゲットモジュール。通常は `"all-linear"` に設定されます。

4. LoRA のオプション設定:

- `actor_rollout_ref.model.lora_adapter_path`: string 型。事前学習済み LoRA アダプターのディレクトリへのパスです。
  指定された場合、新しいアダプターを作成する代わりに既存のアダプターをロードします。これにより、以前保存されたアダプターからのマルチステージトレーニングが可能になります。
  ディレクトリには `adapter_model.safetensors` と `adapter_config.json` が含まれている必要があります。

5. 推奨されるオプション:

- `actor_rollout_ref.model.use_shm=True`: モデルを `/dev/shm` にプリロードし、モデルのロード速度を向上させます。
- `actor_rollout_ref.rollout.layered_summon=True`: これを有効にすると、vLLM への LoRA アダプターの同期時に、アクターモデルがレイヤーごとに FSDP シャードを収集できるようになり、GPU のピークメモリが削減されます。モデルが非常に大きい（70B 以上）場合や、GPU メモリが限られている場合（48GB 未満）に推奨されます。


ベストプラクティスと注意点
-------------------------

1. **学習率 (Learning rate)**: 学習率の値を 1 桁大きく（10倍に）上げることが推奨されます。

2. **LoRA ランク (LoRA Rank)**:

- ランクが小さすぎると、収束が悪化する可能性があります。
- @thelongestusernameofall からの LoRA ランクに関する推奨事項:

  - 非常に小さい `lora_rank` は、収束の遅延やトレーニングパフォーマンスの悪化を招く可能性があります。`lora_rank` を `>=32` に設定することを推奨します。テストでは、0.5B モデルの場合、`lora_rank=32` であれば、トレーニングの収束速度と最終パフォーマンスが非 LoRA トレーニングとほぼ同等であることが示されています。
  - 32B モデルの場合、`lora_rank=128` であっても、トレーニングの収束速度と最終パフォーマンスは非 LoRA トレーニングとほぼ同等です。
  - より包括的な参照結果は近日公開予定です。

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/f2b80b8b26829124dd393b7a795a0640eff11644/docs/lora.jpg?raw=true

3. 8 x 80GB GPU を使用した Qwen2.5-72B モデルでの RL トレーニングの参照設定（必要に応じて `lora_rank` を増やしてください）:

.. code-block::

    data.train_batch_size=64 \
    actor_rollout_ref.model.use_shm=True \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=32 \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.actor.optim.lr=3e-5 \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=8 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=8 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.rollout.max_num_seqs=64 \
    actor_rollout_ref.rollout.max_model_len=1536 \
    actor_rollout_ref.rollout.max_num_batched_tokens=1536 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \

サンプルスクリプト
-------------------

エンドツーエンドの例については、以下のスクリプトを参照してください。

- スクラッチからの LoRA トレーニング: examples/grpo_trainer/run_qwen2_5-3b_gsm8k_grpo_lora.sh
- アダプターパスからの LoRA トレーニング: examples/grpo_trainer/run_qwen2_5-3b_gsm8k_grpo_lora_from_adapter.sh