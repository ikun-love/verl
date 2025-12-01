SkyPilot の使用例
====================

最終更新日: 2025/09/04。

このガイドでは、`SkyPilot <https://github.com/skypilot-org/skypilot>`_ を使用して、Kubernetes クラスターまたは GPU ノードを持つクラウドプラットフォーム上で VERL 強化学習トレーニングを実行する例を示します。

インストールと設定
-------------------------------

ステップ 1: SkyPilot のインストール
~~~~~~~~~~~~~~~~~~~~~~~~~

ターゲットプラットフォームに基づいてインストール方法を選択してください。

.. code-block:: bash

   # Kubernetes の場合のみ
   pip install "skypilot[kubernetes]"
   
   # AWS の場合
   pip install "skypilot[aws]"
   
   # Google Cloud Platform の場合
   pip install "skypilot[gcp]"
   
   # Azure の場合
   pip install "skypilot[azure]"
   
   # 複数のプラットフォームの場合
   pip install "skypilot[kubernetes,aws,gcp,azure]"

ステップ 2: プラットフォームの設定
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

https://docs.skypilot.co/en/latest/getting-started/installation.html を参照してください。

ステップ 3: 環境変数の設定
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

実験追跡に必要な API キーをエクスポートします。

.. code-block:: bash

   # Weights & Biases の追跡用
   export WANDB_API_KEY="your-wandb-api-key"
   
   # HuggingFace のゲート付きモデル用（必要な場合）
   export HF_TOKEN="your-huggingface-token"

使用例
--------

すべての設定例は、GitHub の `examples/skypilot/ <https://github.com/volcengine/verl/tree/main/examples/skypilot>`\_ ディレクトリで確認できます。詳細については、`README <https://github.com/volcengine/verl/blob/main/examples/skypilot/README.md>`_ を参照してください。

PPO トレーニング
~~~~~~~~~~~~

.. code-block:: bash

   sky launch -c verl-ppo verl-ppo.yaml --secret WANDB_API_KEY -y

GSM8K データセットを使用し、Qwen2.5-0.5B-Instruct モデルを用いて、H100 GPU を搭載した 2 ノードで PPO トレーニングを実行します。これは ``examples/ppo_trainer/`` 内の例に基づいています。

`GitHub で verl-ppo.yaml を表示 <https://github.com/volcengine/verl/blob/main/examples/skypilot/verl-ppo.yaml>`_

GRPO トレーニング
~~~~~~~~~~~~~

.. code-block:: bash

   sky launch -c verl-grpo verl-grpo.yaml --secret WANDB_API_KEY -y

MATH データセットを使用し、Qwen2.5-7B-Instruct モデルを用いて GRPO (Group Relative Policy Optimization) トレーニングを実行します。2 ノード向けにメモリ最適化された設定です。これは ``examples/grpo_trainer/`` 内の例に基づいています。

`GitHub で verl-grpo.yaml を表示 <https://github.com/volcengine/verl/blob/main/examples/skypilot/verl-grpo.yaml>`_

マルチターンツール使用トレーニング
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   sky launch -c verl-multiturn verl-multiturn-tools.yaml \
     --secret WANDB_API_KEY --secret HF_TOKEN -y

Qwen2.5-3B-Instruct を使用したマルチターンツール使用のための 8xH100 GPU を搭載したシングルノードトレーニングです。GSM8K のツールおよびインタラクション設定が含まれます。これは ``examples/sglang_multiturn/`` 内の例に基づきますが、sglang の代わりに vLLM を使用します。

`GitHub で verl-multiturn-tools.yaml を表示 <https://github.com/volcengine/verl/blob/main/examples/skypilot/verl-multiturn-tools.yaml>`_

設定
-------------

例として示された YAML ファイルには、以下の設定があらかじめ構成されています。

- **インフラストラクチャ**: Kubernetes クラスター (``infra: k8s``) - ``infra: aws`` や ``infra: gcp`` などに変更可能です。
- **Docker イメージ**: CUDA 12.6 をサポートする VERL 公式 Docker イメージ
- **セットアップ**: ソースからの VERL のクローンとインストールを自動実行
- **データセット**: セットアップフェーズ中に必要なデータセットをダウンロード
- **Ray クラスター**: ノード間の分散トレーニングを設定
- **ロギング**: ``--secret WANDB_API_KEY`` を介して Weights & Biases をサポート
- **モデル**: ``--secret HF_TOKEN`` を介してゲート付き HuggingFace モデルをサポート

起動コマンドのオプション
----------------------

- ``-c <name>``: ジョブ管理のためのクラスター名
- ``--secret KEY``: API キーのシークレットを渡す（複数回使用可能）
- ``-y``: 確認プロンプトをスキップする

ジョブの監視
--------------------

クラスターの状態を確認
~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   sky status

ログの表示
~~~~~~~~~

.. code-block:: bash

   sky logs verl-ppo  # PPO ジョブのログを表示

ヘッドノードへの SSH 接続
~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   ssh verl-ppo

Ray ダッシュボードへのアクセス
~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   sky status --endpoint 8265 verl-ppo  # ダッシュボードの URL を取得

クラスターの停止
~~~~~~~~~~~~~~

.. code-block:: bash

   sky down verl-ppo