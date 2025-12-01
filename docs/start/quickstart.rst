これは reStructuredText (.rst) 形式です。インデントとディレクティブ構造を厳密に維持しながら翻訳します。

```rst
.. _quickstart:

=========================================================
クイックスタート: GSM8K データセットでの PPO トレーニング
=========================================================

GSM8K データセットを使用した LLM のポストトレーニング。

導入
------------

.. _hf_dataset_gsm8k: https://huggingface.co/datasets/gsm8k

この例では、関数ベースの報酬を使用して、LLM が `GSM8k <hf_dataset_gsm8k>`_ タスクに取り組むようにトレーニングします。 [1]_

前提条件:

- インストールガイドに従った ``verl`` の最新バージョンとその依存関係のインストール。Docker イメージの使用を推奨します。

- 少なくとも 24 GB の HBM を搭載した GPU


データセットの紹介
--------------------

GSM8k は数学問題のデータセットです。プロンプトは小学校レベルの問題で、LLM モデルはこの数学の問題の解決を求められます。以下に例を示します。

プロンプト

   Katy は、砂糖の小さじと水のカップを 7:13 の比率で使用してコーヒーを作ります。彼女が合計 120 杯の砂糖と水のカップを使用したとすると、彼女が使用した砂糖の小さじの数を計算してください。

解答

   彼女が使用した材料を表す合計比率は 7+13 = <<7+13=20>>20 です。使用した小さじの数の分数が 7/20 であるため、彼女は 7/20 *120 = <<7/20*\ 120=42>>42 #### 42 を使用しました。

ステップ 1: データセットの準備
----------------------------

RL 報酬の計算に必要なフィールドが含まれ、(2) 読み込みが高速になるように、データセットを parquet 形式で前処理します。

.. code-block:: bash

   python3 examples/data_preprocess/gsm8k.py --local_save_dir ~/data/gsm8k

ステップ 2: ポストトレーニング用のモデルのダウンロード
-------------------------------------------

この例では、``Qwen2.5-0.5B-Instruct`` モデルから開始します。

RL の前に SFT (教師ありファインチューニング) を実行したい場合は、詳細について、`:doc:\`完全な GSM8K の例<../examples/gsm8k_example>\`, `sft ディレクトリ <https://github.com/volcengine/verl/blob/main/examples/sft/gsm8k>\`、および `SFT Trainer <https://github.com/volcengine/verl/blob/main/verl/trainer/fsdp_sft_trainer.py>\` を参照してください。

.. code-block:: bash

   python3 -c "import transformers; transformers.pipeline('text-generation', model='Qwen/Qwen2.5-0.5B-Instruct')"

ステップ 3: インストラクトモデルを使用した PPO トレーニングの実行
----------------------------------------------------------------------

**報酬モデル/関数**

定義済みのルールベースの報酬モデルを使用します。モデルに、解答で示されているように 4 つの「#」に続く最終的な答えを生成するように強制します。解答とモデルの出力の両方から、正規表現マッチングを使用して最終的な答えを抽出します。正解には報酬 1、不正解には 0.0、答えなしには 0 を割り当てます。

詳細については、`verl/utils/reward_score/gsm8k.py <https://github.com/volcengine/verl/blob/v0.4.1/verl/utils/reward_score/gsm8k.py>`_ を参照してください。

**トレーニングスクリプト**

それでは、上記のデータセットとモデルを使用して PPO トレーニングを実行しましょう。[2]_


``data.train_files``、``data.val_files``、``actor_rollout_ref.model.path``、および ``critic.model.path`` を、データセット名またはモデル名/パスに基づいて設定します。
``VERL_USE_MODELSCOPE=True`` を設定すると、`huggingface <https://huggingface.co>`_ ではなく `modelscope <https://www.modelscope.cn>`_ からモデルをダウンロードできます。

.. code-block:: bash

   PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    data.train_files=$HOME/data/gsm8k/train.parquet \
    data.val_files=$HOME/data/gsm8k/test.parquet \
    data.train_batch_size=256 \
    data.max_prompt_length=512 \
    data.max_response_length=512 \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-0.5B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    critic.optim.lr=1e-5 \
    critic.model.path=Qwen/Qwen2.5-0.5B-Instruct \
    critic.ppo_micro_batch_size_per_gpu=4 \
    algorithm.kl_ctrl.kl_coef=0.001 \
    trainer.logger=console \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.total_epochs=15 2>&1 | tee verl_demo.log

トレーニングの進行中を示す以下のログが表示されるはずです。主要メトリック ``val/test_score/openai/gsm8k`` は ``trainer.test_freq`` ステップごとに計算されます。

.. code-block:: bash

    step:0 - timing/gen:21.470 - timing/ref:4.360 - timing/values:5.800 - actor/reward_kl_penalty:0.000 - actor/reward_kl_penalty_coeff:0.001 - timing/adv:0.109 - timing/update_critic:15.664 - critic/vf_loss:14.947 - critic/vf_clipfrac:0.000 - critic/vpred_mean:-2.056 - critic/grad_norm:1023.278 - critic/lr(1e-4):0.100 - timing/update_actor:20.314 - actor/entropy_loss:0.433 - actor/pg_loss:-0.005 - actor/pg_clipfrac:0.000 - actor/ppo_kl:0.000 - actor/grad_norm:1.992 - actor/lr(1e-4):0.010 - critic/score/mean:0.004 - critic/score/max:1.000 - critic/score/min:0.000 - critic/rewards/mean:0.004 - critic/rewards/max:1.000 - critic/rewards/min:0.000 - critic/advantages/mean:-0.000 - critic/advantages/max:2.360 - critic/advantages/min:-2.280 - critic/returns/mean:0.003 - critic/returns/max:0.000 - critic/returns/min:0.000 - critic/values/mean:-2.045 - critic/values/max:9.500 - critic/values/min:-14.000 - response_length/mean:239.133 - response_length/max:256.000 - response_length/min:77.000 - prompt_length/mean:104.883 - prompt_length/max:175.000 - prompt_length/min:68.000
    step:1 - timing/gen:23.020 - timing/ref:4.322 - timing/values:5.953 - actor/reward_kl_penalty:0.000 - actor/reward_kl_penalty:0.001 - timing/adv:0.118 - timing/update_critic:15.646 - critic/vf_loss:18.472 - critic/vf_clipfrac:0.384 - critic/vpred_mean:1.038 - critic/grad_norm:942.924 - critic/lr(1e-4):0.100 - timing/update_actor:20.526 - actor/entropy_loss:0.440 - actor/pg_loss:0.000 - actor/pg_clipfrac:0.002 - actor/ppo_kl:0.000 - actor/grad_norm:2.060 - actor/lr(1e-4):0.010 - critic/score/mean:0.000 - critic/score/max:0.000 - critic/score/min:0.000 - critic/rewards/mean:0.000 - critic/rewards/max:0.000 - critic/rewards/min:0.000 - critic/advantages/mean:0.000 - critic/advantages/max:2.702 - critic/advantages/min:-2.616 - critic/returns/mean:0.000 - critic/returns/max:0.000 - critic/returns/min:0.000 - critic/values/mean:-2.280 - critic/values/max:11.000 - critic/values/min:-16.000 - response_length/mean:232.242 - response_length/max:256.000 - response_length/min:91.000 - prompt_length/mean:102.398 - prompt_length/max:185.000 - prompt_length/min:70.000

完全なトレーニングおよび検証ログについては、「Algorithm Baselines (アルゴリズムのベースライン)」ページを確認してください。

チェックポイントはデフォルトで以下のディレクトリに保存されます: ``checkpoints/${trainer.project_name}/${trainer.experiment_name}``。保存されたチェックポイントは、``verl.model_merger`` モジュールを使用して huggingface モデルにマージできます。例:

.. code-block:: bash

    python3 -m verl.model_merger merge \
        --backend fsdp \
        --local_dir checkpoints/${trainer.project_name}/${trainer.experiment_name}/global_step_1/actor \
        --target_dir checkpoints/${trainer.project_name}/${trainer.experiment_name}/global_step_1/actor/huggingface

チェックポイントとモデルのマージに関する詳細については、:ref:`checkpoint-page` を参照してください。

``wandb`` を実験追跡のために有効にするには、以下の設定を設定します。

.. code-block:: bash

    trainer.logger='["console","wandb"]' \
    trainer.project_name=$YOUR_PROJECT_NAME \
    trainer.experiment_name=$YOUR_RUN_NAME \

HBM が 32GB 未満の場合にメモリ不足の問題が発生する場合は、以下の設定を有効にすると役立ちます。

.. code-block:: bash

    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    critic.ppo_micro_batch_size_per_gpu=1 \

設定の全セットについては、詳細な説明とパフォーマンス調整のために :ref:\`config-explain-page\` を参照してください。


.. [1] 元の論文 (https://arxiv.org/pdf/2110.14168) は、主に Best-of-N サンプリングを介して数学の問題を解くための検証器 (報酬モデル) のトレーニングに焦点を当てています。この例では、ルールベースの報酬モデルを使用して RL エージェントをトレーニングします。
.. [2] FSDP および Megatron-LM バックエンドのその他のトレーニングスクリプトの例は、`examples/ppo_trainer <https://github.com/volcengine/verl/tree/main/examples/ppo_trainer>`_ ディレクトリに格納されています。
```