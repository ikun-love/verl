Sandbox Fusion の例
============================

最終更新日: 2025/06/27。

はじめに
------------

Sandbox Fusion は、大規模言語モデル（LLM）によって生成されたコードを実行および評価するための安全な環境を提供する、リモートコードサンドボックスサービスです。この例では、LLM をトレーニングし、Sandbox Fusion を使用して生成されたコードを検証する方法を示します。これにより、セキュリティとパフォーマンスの両方が向上します。

より多くの CPU リソースを持つリモートコードサンドボックスサービスを活用して並行コード検証を実行することで、生成されたコードの品質に応じて、報酬ステージの時間を 10〜30% 削減できます。

ステップ 1: データセットの準備
---------------------------

トレーニングには、`Eurus-2-RL-Data` データセットを使用します。このデータセットは、数学とコードの問題を組み合わせており、LLM トレーニングタスクに適しています。HuggingFace からダウンロードできます: `Eurus-2-RL-Data Dataset <https://huggingface.co/datasets/PRIME-RL/Eurus-2-RL-Data>`_。

ステップ 2: Sandbox Fusion サービスのセットアップ
-----------------------------------------

Sandbox Fusion は、LLM 生成コードを安全に実行および評価するために設計されたリモートコードサンドボックスサービスです。使用するには：

1. **完全なドキュメントへのアクセス**: 詳細なセットアップ手順については、`Sandbox Fusion Documentation <https://bytedance.github.io/SandboxFusion/>`_ を参照してください。
2. **サービスのデプロイ**: 次のいずれかのデプロイ方法を選択します。

   - **ローカルデプロイ**: `here <https://bytedance.github.io/SandboxFusion/docs/docs/get-started#local-deployment>`_ のガイドに従ってください。
   - **FaaS インスタンス (Volcengine)**: `Volcengine Documentation <https://www.volcengine.com/docs/6662/1539235>`_ を使用してインスタンスを作成します。

デプロイ後、次の形式の API エンドポイントが提供されます: ``https://<ip-address-or-domain-name>/run_code``。

ステップ 3: トレーニングスクリプトの構成
-------------------------------------

トレーニングスクリプトに Sandbox Fusion を統合するには、次のパラメーターを設定します。

**Sandbox Fusion の主要設定**

- ``reward_model.sandbox_fusion.url='<API-endpoint>'``: API エンドポイント（``/run_code`` で終わる必要があります）を指定して、Sandbox Fusion を有効にします。
- ``reward_model.sandbox_fusion.max_concurrent=256``: Sandbox Fusion サービスへの並行 API リクエストの最大数を設定します。
- ``reward_model.sandbox_fusion.memory_limit_mb=1024``: 各サンドボックスインスタンスのメモリ制限（MB 単位）を設定します。指定しない場合のデフォルトは 1024MB です。

**追加の最適化**

コード検証時間をさらに短縮するには、次を使用して並列処理を有効にします。

- ``reward_model.reward_manager=prime``: Prime reward manager は、コードを複数のサブプロセスにわたって並行に検証します。

**スクリプト例**

実際の実装については、次の例のスクリプトを参照してください。

``examples/ppo_trainer/run_deepseek7b_llm_sandbox_fusion.sh``

スクリプト内で API エンドポイントを設定したら、トレーニングジョブを開始できます。