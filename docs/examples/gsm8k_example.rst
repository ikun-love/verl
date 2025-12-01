GSM8K の例
=============

最終更新日: 2025年3月25日。

はじめに
------------

この例では、LLM をトレーニングして GSM8k タスクに取り組ませます。

論文: https://arxiv.org/pdf/2110.14168

データセット: https://huggingface.co/datasets/gsm8k

元の論文は主に、Best-of-N サンプリングを介して数学の問題を解くための検証器（報酬モデル）のトレーニングに焦点を当てている点に注意してください。この例では、ルールベースの報酬モデルを使用して RLHF エージェントをトレーニングします。

データセットの紹介
--------------------

GSM8k は数学の問題のデータセットです。プロンプトは小学校レベルの問題です。LLM モデルには、その数学の問題に回答することが求められます。

トレーニングセットには 7473 件のサンプルが含まれ、テストセットには 1319 件のサンプルが含まれます。

**一例**

プロンプト

   ケイティは、砂糖を小さじで、水をカップで、7:13 の比率でコーヒーを淹れます。彼女が砂糖と水の合計を 120 テイ​​スプーンとカップを使った場合、彼女が使用した砂糖の小さじの数を計算してください。

解答

   彼女が使用した材料を表す比率の合計は 7+13 = <<7+13=20>>20 です。彼女が使用した量の割合を表す分数が 7/20 なので、彼女は 7/20 * 120 = <<7/20*\ 120=42>>42 を使用しました。#### 42

ステップ 1: データセットの準備
-----------------------

.. code:: bash

   cd examples/data_preprocess
   python3 gsm8k.py --local_save_dir ~/data/gsm8k

ステップ 2: モデルのダウンロード
----------------------

ポストトレーニングのためにモデルチェックポイントを準備するには、3つの方法があります。

- huggingface または modelscope から必要なモデルをダウンロードします。

.. code:: bash

   huggingface-cli download deepseek-ai/deepseek-math-7b-instruct --local-dir ~/models/deepseek-math-7b-instruct --local-dir-use-symlinks False
   # または
   modelscope download --model deepseek-ai/deepseek-math-7b-instruct --local_dir ~/models/deepseek-math-7b-instruct

- すでにローカルディレクトリまたは HDFS パスにモデルを保存している場合。
- または、huggingface のモデル名（例: ``deepseek-ai/deepseek-math-7b-instruct``）を ``actor_rollout_ref.model.path`` および ``critic.model.path`` フィールドを直接使用することもできます。環境変数 ``VERL_USE_MODELSCOPE=True`` を設定することで modelscope からモデルをダウンロードすることもできます。例については、examples/ppo_trainer/run_deepseek7b_llm_modelscope.sh を参照してください。

アクター、クリティック、報酬モデル用にチェックポイントを準備する必要があることに注意してください。

[オプション] ステップ 3: モデルの SFT
---------------------------------

PyTorch FSDP を使用した SFT トレーナーをこちらで提供しています: `fsdp_sft_trainer.py <https://github.com/volcengine/verl/blob/main/verl/trainer/fsdp_sft_trainer.py>`_。 ユーザーは、提供された FSDP SFT トレーナーを使用して独自の SFT スクリプトをカスタマイズできます。

また、GSM8K データセットに対する SFT 用のさまざまなトレーニングスクリプトを `gsm8k sft directory <https://github.com/volcengine/verl/blob/main/examples/sft/gsm8k/>`_ で提供しています。

.. code:: shell

   set -x

   torchrun -m verl.trainer.fsdp_sft_trainer \
       data.train_files=$HOME/data/gsm8k/train.parquet \
       data.val_files=$HOME/data/gsm8k/test.parquet \
       data.prompt_key=question \
       data.response_key=answer \
       data.micro_batch_size_per_gpu=8 \
       model.partial_pretrain=deepseek-ai/deepseek-coder-6.7b-instruct \
       trainer.project_name=gsm8k-sft \
       trainer.experiment_name=gsm8k-sft-deepseek-coder-6.7b-instruct \
       trainer.total_epochs=4 \
       trainer.logger='["console","wandb"]'


AMD GPU（ROCm カーネル）を使用する場合は、実行スクリプトに次の環境変数を追加する必要があります。

    .. code-block:: bash

        export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export ROCR_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES
        export CUDA_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES


ステップ 4: GSM8K データセットでモデルの PPO トレーニングを実行する
-------------------------------------------------------------

- 独自の run.sh スクリプトを準備します。GSM8k データセットと deepseek-llm-7b-chat モデルの例を以下に示します。
- ユーザーは、環境に応じて ``data.train_files``、``data.val_files``、``actor_rollout_ref.model.path``、および ``critic.model.path`` を置き換えることができます。
- 各設定フィールドの詳細な説明については、:doc:`config` を参照してください。

**報酬モデル/関数**

ルールベースの報酬モデルを使用します。モデルが解答の最後にある 4 つの「#」に従って最終的な答えを生成するように強制します。解答とモデルの出力の両方から正規表現マッチングを使用して最終的な答えを抽出します。それらを比較し、正しい答えには 1、間違った答えには 0.1、答えがない場合は 0 の報酬を割り当てます。

**トレーニングスクリプト**

FSDP および Megatron-LM バックエンドのトレーニングスクリプトの例は examples/ppo_trainer ディレクトリに保存されています。

.. code:: bash

   cd ../ppo_trainer
   bash run_deepseek7b_llm.sh

run_deepseek7b_llm.sh スクリプト

.. code:: bash

   set -x

   python3 -m verl.trainer.main_ppo \
      data.train_files=$HOME/data/gsm8k/train.parquet \
      data.val_files=$HOME/data/gsm8k/test.parquet \
      data.train_batch_size=1024 \
      data.max_prompt_length=512 \
      data.max_response_length=512 \
      actor_rollout_ref.model.path=deepseek-ai/deepseek-llm-7b-chat \
      actor_rollout_ref.actor.optim.lr=1e-6 \
      actor_rollout_ref.model.use_remove_padding=True \
      actor_rollout_ref.actor.ppo_mini_batch_size=256 \
      actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
      actor_rollout_ref.actor.fsdp_config.param_offload=False \
      actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
      actor_rollout_ref.model.enable_gradient_checkpointing=True \
      actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
      actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
      actor_rollout_ref.rollout.name=vllm \
      actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
      actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
      actor_rollout_ref.ref.fsdp_config.param_offload=True \
      critic.optim.lr=1e-5 \
      critic.model.use_remove_padding=True \
      critic.model.path=deepseek-ai/deepseek-llm-7b-chat \
      critic.model.enable_gradient_checkpointing=True \
      critic.ppo_micro_batch_size_per_gpu=32 \
      critic.model.fsdp_config.param_offload=False \
      critic.model.fsdp_config.optimizer_offload=False \
      algorithm.kl_ctrl.kl_coef=0.001 \
      trainer.critic_warmup=0 \
      trainer.logger='["console","wandb"]' \
      trainer.project_name='verl_example_gsm8k' \
      trainer.experiment_name='deepseek_llm_7b_function_rm' \
      trainer.n_gpus_per_node=8 \
      trainer.nnodes=1 \
      trainer.save_freq=-1 \
      trainer.test_freq=1 \
      trainer.total_epochs=15 $@


AMD GPU（ROCm カーネル）を使用する場合は、実行スクリプトに次の環境変数を追加する必要があります。

    .. code-block:: bash

        export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export ROCR_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES
        export CUDA_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES

AMD GPU で VeRL の使用中に問題が発生した場合は、お気軽に私（`Yusheng Su <https://yushengsu-thu.github.io/>`_）にご連絡ください。