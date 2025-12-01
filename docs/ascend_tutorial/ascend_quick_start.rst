Ascend クイックスタート
===================================

最終更新日: 11/14/2025.

verl で Huawei Ascend デバイスのサポートを追加しました。

ハードウェアサポート
-----------------------------------

Atlas 200T A2 Box16

Atlas 900 A2 PODc

Atlas 800T A3


インストール
-----------------------------------

基本環境の準備
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

+-----------+--------------------------+
| software  | version                  |
+-----------+--------------------------+
| Python    | >= 3.10, <3.12           |
+-----------+--------------------------+
| CANN      | == 8.3.RC1               |
+-----------+--------------------------+
| torch     | == 2.7.1                 |
+-----------+--------------------------+
| torch_npu | == 2.7.1                 |
+-----------+--------------------------+

基本環境の準備については、こちらの `ドキュメント <https://gitcode.com/Ascend/pytorch>`_ を参照してください。

vllm & vllm-ascend
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

verl 内で vllm を正常に使用するためには、以下のコマンドで vllm および vllm-ascend をビルドしてインストールする必要があります。マシンの種類に応じてインストール方法を区別してください。

.. code-block:: bash
    
    # vllm
    git clone -b v0.11.0 --depth 1 https://github.com/vllm-project/vllm.git
    cd vllm

    # Atlas 200T A2 Box16 の場合
    VLLM_TARGET_DEVICE=empty pip install -e . --extra-index https://download.pytorch.org/whl/cpu/
    
    # Atlas 900 A2 PODc または Atlas 800T A3 の場合
    VLLM_TARGET_DEVICE=empty pip install -e .

.. code-block:: bash
    
    # vllm-ascend
    git clone -b v0.11.0rc1 --depth 1 https://github.com/vllm-project/vllm-ascend.git
    cd vllm-ascend
    pip install -e .

verl のインストール
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

    git clone https://github.com/volcengine/verl.git
    cd verl
    pip install -r requirements-npu.txt
    pip install -e .

DockerFile イメージのビルド
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Dockerfile を使用してイメージをビルドする必要がある場合は、 `ドキュメント <https://github.com/volcengine/verl/tree/main/docs/ascend_tutorial/dockerfile_build_guidance.rst>`_ を参照してください。

その他のサードパーティライブラリに関する説明
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

+---------------+----------------+
| software      | description    |
+---------------+----------------+
| transformers  | >=v4.57.1      |
+---------------+----------------+
| triton-ascend | 3.2.0rc4       |
+---------------+----------------+
| flash_attn    | not supported  |
+---------------+----------------+
| liger-kernel  | not supported  |
+---------------+----------------+

1. `transformers` を使用して `--flash_attention_2` を有効にできますが、`transformers` バージョンは 4.57.1 以上である必要があります。
2. vLLM の正常な推論を保証するため、`triton-ascend` のインストールが必要です。
3. flash attention の高速化を有効にするために `flash_attn` はサポートされていません。
4. `liger-kernel` による有効化はサポートされていません。
5. x86 サーバーの場合、CPU バージョンの `torchvision` をインストールする必要があります。

.. code-block:: bash

    pip install torchvision==0.20.1+cpu --index-url https://download.pytorch.org/whl/cpu


クイックスタート
-----------------------------------
本番環境での使用前に、Qwen2.5-0.5B GRPO のトレーニングを試行して、環境準備とインストールが正しいことを検証することを推奨します。

1. データセットをダウンロードし、RL報酬計算に必要なフィールドが含まれるようにデータセットを parquet 形式に前処理します。

.. code-block:: bash

    python3 examples/data_preprocess/gsm8k.py --local_save_dir ~/data/gsm8k

2. トレーニングを実行します。

.. code-block:: bash

    set -x

    export VLLM_ATTENTION_BACKEND=XFORMERS

    python3 -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        data.train_files=$HOME/data/gsm8k/train.parquet \
        data.val_files=$HOME/data/gsm8k/test.parquet \
        data.train_batch_size=128 \
        data.max_prompt_length=512 \
        data.max_response_length=128 \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        actor_rollout_ref.model.path=Qwen/Qwen2.5-0.5B-Instruct \
        actor_rollout_ref.actor.optim.lr=5e-7 \
        actor_rollout_ref.model.use_remove_padding=False \
        actor_rollout_ref.actor.entropy_coeff=0.001 \
        actor_rollout_ref.actor.ppo_mini_batch_size=64 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=20 \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.001 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=40 \
        actor_rollout_ref.rollout.enable_chunked_prefill=False \
        actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
        actor_rollout_ref.rollout.n=5 \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=40 \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        algorithm.kl_ctrl.kl_coef=0.001 \
        trainer.critic_warmup=0 \
        trainer.logger=console \
        trainer.project_name='verl_grpo_example_gsm8k' \
        trainer.experiment_name='qwen2_7b_function_rm' \
        trainer.n_gpus_per_node=8 \
        trainer.nnodes=1 \
        trainer.save_freq=-1 \
        trainer.test_freq=5 \
        trainer.total_epochs=1 \
        trainer.device=npu $@

(オプション) MindSpeed トレーニングバックエンドのガイダンス設定
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
1. MindSpeed 加速ライブラリのインストールについては、`MindSpeed README <https://gitcode.com/Ascend/MindSpeed>`_ の説明を参照してください。

2. verl ワーカーモデルの ``strategy`` 設定を ``megatron`` に有効にします。例: ``actor_rollout_ref.actor.strategy=megatron``。

3. MindSpeed のカスタムパラメーターは ``override_transformer_config`` パラーメーターを介して渡すことができます。例えば、アクターモデルで FA 特性を有効にするには、``+actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn=True`` を使用できます。

4. その他の機能情報については、`MindSpeed+verl ドキュメント <https://gitcode.com/Ascend/MindSpeed/blob/master/docs/user-guide/verl.md>`_ を参照してください。

サポート状況
-----------------------------------

**表1** RL系アルゴリズム

+-----------------------+-------------------------+-------------------+-------------------+--------------------------+
| algorithm             |         model           |   actor.strategy  |   rollout.name    |         hardware         |
+-----------------------+-------------------------+-------------------+-------------------+--------------------------+
|   GRPO                | Qwen2.5-7B-instruct     |        FSDP       |    vllm-ascend    |    Atlas 200T A2 Box16   |
+-----------------------+-------------------------+-------------------+-------------------+--------------------------+
|   GRPO                | Qwen2.5-32B-instruct    |        FSDP       |    vllm-ascend    |    Atlas 200T A2 Box16   |
+-----------------------+-------------------------+-------------------+-------------------+--------------------------+
|   GRPO                | Qwen2.5-VL-3B-instruct  |        FSDP       |    vllm-ascend    |    Atlas 200T A2 Box16   |
+-----------------------+-------------------------+-------------------+-------------------+--------------------------+
|   GRPO                | Qwen2.5-VL-7B-instruct  |        FSDP       |    vllm-ascend    |    Atlas 200T A2 Box16   |
+-----------------------+-------------------------+-------------------+-------------------+--------------------------+
|   GRPO                | Qwen2.5-VL-32B-instruct |        FSDP       |    vllm-ascend    |    Atlas 200T A2 Box16   |
+-----------------------+-------------------------+-------------------+-------------------+--------------------------+
|   GRPO                | Qwen3-8B                |        FSDP       |    vllm-ascend    |    Atlas 200T A2 Box16   |
+-----------------------+-------------------------+-------------------+-------------------+--------------------------+
|   GRPO                | Qwen3-32B               |        FSDP       |    vllm-ascend    |    Atlas 200T A2 Box16   |
+-----------------------+-------------------------+-------------------+-------------------+--------------------------+
|   DAPO                | Qwen2.5-7B-instruct     |        FSDP       |    vllm-ascend    |    Atlas 200T A2 Box16   |
+-----------------------+-------------------------+-------------------+-------------------+--------------------------+
|   DAPO                | Qwen2.5-32B             |        FSDP       |    vllm-ascend    |    Atlas 200T A2 Box16   |
+-----------------------+-------------------------+-------------------+-------------------+--------------------------+
|   DAPO                | Qwen3-8B-base           |        FSDP       |    vllm-ascend    |    Atlas 200T A2 Box16   |
+-----------------------+-------------------------+-------------------+-------------------+--------------------------+
|   DAPO                | Qwen3-14B-base          |        FSDP       |    vllm-ascend    |    Atlas 200T A2 Box16   |
+-----------------------+-------------------------+-------------------+-------------------+--------------------------+
|   DAPO                | Qwen3-30B-A3B-base      |        FSDP       |    vllm-ascend    |    Atlas 200T A2 Box16   |
+-----------------------+-------------------------+-------------------+-------------------+--------------------------+
|   DAPO                | Qwen3-30B-A3B           |      megatron     |    vllm-ascend    |    Atlas 800T A3         |
+-----------------------+-------------------------+-------------------+-------------------+--------------------------+
|   PPO                 | Qwen3-8B                |        FSDP       |    vllm-ascend    |    Atlas 900 A2 PODc     |
+-----------------------+-------------------------+-------------------+-------------------+--------------------------+
|   One_Step_Off_Policy | Qwen3-8B                |        FSDP       |    vllm-ascend    |    Atlas 800T A3         |
+-----------------------+-------------------------+-------------------+-------------------+--------------------------+

**表2** SFT系アルゴリズム

+-----------+-------------------------+-------------------+----------------------+
| algorithm |         model           |   actor.strategy  |        hardware      |
+-----------+-------------------------+-------------------+----------------------+
|  SFT-PEFT | Qwen3-8B                |        FSDP       |   Atlas 900 A2 PODc  |
+-----------+-------------------------+-------------------+----------------------+
| ReTool-SFT| Qwen2.5-7B-instruct     |        FSDP       |   Atlas 900 A2 PODc  |
+-----------+-------------------------+-------------------+----------------------+



ロードマップ
-----------------------------------

今後のフィーチャーサポートの進捗状況については、`roadmap <https://github.com/volcengine/verl/discussions/2171>`_ を確認してください。



免責事項
-----------------------------------
verl で提供されている Ascend サポートのコード、Dockerfile、およびイメージは参考例です。本番環境で使用する場合は、必ず公式ルートを通じてお問い合わせください。よろしくお願いいたします。