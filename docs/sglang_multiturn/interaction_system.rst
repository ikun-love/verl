Interaction System for Multi-turn RL Training
=============================================

最終更新日: 06/25/2025.

概要
--------

`verl` のインタラクションシステムは、強化学習トレーニング中の動的でマルチターンな対話型フィードバックを可能にします。このシステムにより、モデルは反復的な問題解決シナリオに関与でき、インタラクションエージェントがモデルの応答に基づいて修正フィードバック、ガイダンス、または評価を提供できるようになります。

**マルチインタラクションサポートの新規点**: このシステムは、単一のトレーニングセッション内での複数の名前付きインタラクションをサポートするようになりました。これにより、異なるサンプルが異なるインタラクション戦略を使用できる洗練されたトレーニングシナリオが可能になります。これにより、カリキュラム学習、ドメイン固有のフィードバック、およびサンプルレベルでの柔軟なエージェント切り替えが可能になります。

主な機能:

- **Async ベースのアーキテクチャ**: 分散トレーニングのためのノンブロッキングなインタラクション処理
- **インスタンス管理**: 複数の同時インタラクションを実現するための固有のインスタンスIDを持つステートフルなセッション処理
- **SGLang 統合**: マルチターン対話のための SGLang ロールアウトシステムとのシームレスな統合
- **設定駆動型**: YAML 設定ファイルによる動的なエージェントロード
- **マルチインタラクションサポート**: ロールアウトごとの複数の名前付きインタラクションを可能にするレジストリシステム
- **サンプルレベルの選択**: 各サンプルが設定を介して使用するインタラクションを指定可能
- **報酬統合**: `verl` の報酬システムに統合されたターンレベルのスコアリングメカニズム

アーキテクチャ
------------

インタラクションシステムは、懸念事項の明確な分離を持つプラグインベースのアーキテクチャに従います。

.. code-block::

    インタラクションレジストリシステム
         ↓
    BaseInteraction (抽象インターフェース)
         ↓
    複数の名前付きインタラクション (例: Gsm8kInteraction, CustomInteraction)
         ↓
    SGLang ロールアウト統合 (interaction\_map)
         ↓
    サンプルレベルのインタラクション選択
         ↓
    非同期リクエストのライフサイクル管理

コアコンポーネント
~~~~~~~~~~~~~~~

**インタラクションレジストリシステム**

インタラクションレジストリシステムにより、複数の名前付きインタラクションのロードと管理が可能になります。

.. code-block:: python

    from verl.interactions.utils.interaction_registry import initialize_interactions_from_config
    
    # config から複数のインタラクションをロード
    interaction_map = initialize_interactions_from_config("config.yaml")
    
    # 名前で特定のインタラクションにアクセス
    gsm8k_interaction = interaction_map["gsm8k"]
    custom_interaction = interaction_map["custom_solver"]

**BaseInteraction インターフェース**

すべてのインタラクションエージェントは、``BaseInteraction`` 抽象クラスを実装する必要があります。

.. code-block:: python

    from verl.interactions.base import BaseInteraction
    from typing import Dict, Any, List, Tuple, Optional

    class BaseInteraction:
        def __init__(self, config: Dict[str, Any]):
            self.config = config
            self.name: str = config.get("name", "interaction_agent")
        
        async def start_interaction(self, instance_id: Optional[str] = None, **kwargs) -> str:
            """インタラクションセッションを初期化し、instance_id を返す"""
            
        async def generate_response(self, instance_id: str, messages: List[Dict[str, Any]], **kwargs) -> Tuple[bool, str, float, Dict[str, Any]]:
            """応答を生成し、(終了すべきか, 応答, スコア, メタデータ) を返す"""
            
        async def calculate_score(self, instance_id: str, **kwargs) -> float:
            """RL トレーニングのためのターンレベルのスコアを計算する"""
            
        async def finalize_interaction(self, instance_id: str, **kwargs) -> None:
            """リソースをクリーンアップする"""

**リクエストのライフサイクル**

インタラクションシステムは、状態管理を介して SGLang の非同期ロールアウトと統合されます。

1. ``PENDING`` → ``start_interaction()`` を介してインタラクションを初期化
2. ``GENERATING`` → モデルが応答を生成中
3. ``INTERACTING`` → ``generate_response()`` を介して応答を処理
4. ``GENERATING`` → 終了しない場合は続行、そうでない場合は ``COMPLETED``

設定
-------------

**基本セットアップ**

ロールアウト設定でインタラクションを有効にします。

.. code-block:: yaml

    actor_rollout_ref:
        rollout:
            multi_turn:
                enable: true
                interaction_config_path: "path/to/interaction_config.yaml"
                max_user_turns: 10
                max_assistant_turns: 10

**インタラクション設定ファイル**

インタラクション設定ファイル (例: ``interaction_config.yaml``) を作成します。

**単一インタラクション (レガシー形式)**

.. code-block:: yaml

    interaction:
      - name: "gsm8k"
        class_name: "verl.interactions.gsm8k_interaction.Gsm8kInteraction"
        config: {}

**複数インタラクション (新しい形式)**

.. code-block:: yaml

    interaction:
      - name: "gsm8k"
        class_name: "verl.interactions.gsm8k_interaction.Gsm8kInteraction"
        config: {}
      - name: "custom_solver"
        class_name: "custom.interactions.CustomInteraction"
        config: 
          solver_type: "advanced"
          timeout: 30
      - name: "code_verifier"
        class_name: "verl.interactions.base.BaseInteraction"
        config: 
          verification_mode: "strict"

**自動名前生成**

``name`` フィールドが提供されていない場合、システムはクラス名から自動的に名前を生成します。

.. code-block:: yaml

    interaction:
      - class_name: "verl.interactions.gsm8k_interaction.Gsm8kInteraction"
        config: {}
        # 名前を自動生成: "gsm8k"

システムは指定されたすべてのインタラクションクラスを動的にロードし、名前で利用可能にします。

実装例: GSM8K
-----------------------------

GSM8K インタラクションは、数学の問題解決シナリオの完全な実装を示しています。

.. code-block:: python

    from verl.interactions.base import BaseInteraction
    from verl.utils.reward_score import gsm8k
    from uuid import uuid4

    class Gsm8kInteraction(BaseInteraction):
        def __init__(self, config: dict):
            super().__init__(config)
            self._instance_dict = {}

        async def start_interaction(self, instance_id=None, ground_truth=None, **kwargs):
            if instance_id is None:
                instance_id = str(uuid4())
            self._instance_dict[instance_id] = {
                "response": "",
                "ground_truth": ground_truth,
                "reward": 0.0,
            }
            return instance_id

        async def generate_response(self, instance_id, messages, **kwargs):
            # 最後の assistant メッセージの内容を抽出
            content = ""
            for item in reversed(messages):
                if item.get("role") == "assistant":
                    content = item.get("content", "")
                    break

            # GSM8K 形式 (#### プレフィックス) を保証
            self._instance_dict[instance_id]["response"] = content

            reward = await self.calculate_score(instance_id)
            if reward == 1.0:
                return True, "Your response is correct!", 1.0, {}
            else:
                return False, "Your response is incorrect! You need to reflect on your answer and try again.", 0.0, {}

        async def calculate_score(self, instance_id, **kwargs):
            return gsm8k.compute_score(
                self._instance_dict[instance_id]["response"],
                self._instance_dict[instance_id]["ground_truth"],
                method="strict", format_score=0.0, score=1.0,
            )

        async def finalize_interaction(self, instance_id, **kwargs):
            del self._instance_dict[instance_id]

トレーニング統合
--------------------

**トレーニングスクリプトの設定**

トレーニングコマンドにインタラクション設定を含めます。

.. code-block:: bash

    python3 -m verl.trainer.main_ppo \\
        --config-path="$CONFIG_PATH" \\
        --config-name='gsm8k_multiturn_grpo_w_interaction' \\
        algorithm.adv_estimator=grpo \\
        data.train_batch_size=512 \\
        data.return_raw_chat=True \\
        actor_rollout_ref.rollout.name=sglang \\
        actor_rollout_ref.rollout.multi_turn.interaction_config_path="$PROJECT_DIR/examples/sglang_multiturn/config/interaction_config/gsm8k_interaction_config.yaml" \\
        trainer.total_epochs=15

**データ要件**

データセットに、インタラクション選択のために ``name`` フィールドを含むインタラクションパラメータが含まれていることを確認してください。

.. code-block:: python

    # データセットには、non_tensor_batch 内に interaction_kwargs が含まれている必要があります
    interaction_kwargs = [
        {"name": "gsm8k", "query": "What is 2+2?", "ground_truth": "4"},
        {"name": "custom_solver", "query": "Solve: x^2 + 5x + 6 = 0", "ground_truth": "x = -2, -3"},
        {"name": "gsm8k", "query": "What is 3+3?", "ground_truth": "6"},
    ]

**サンプルレベルのインタラクション選択**

各サンプルは、``name`` フィールドを介して使用するインタラクションを指定できます。これにより、異なるサンプルが異なるインタラクション戦略を使用する柔軟なトレーニングシナリオが可能になります。

.. code-block:: python

    # 例: 数学の問題には GSM8K インタラクションを使用し、コードの問題にはコードベリファイアを使用
    data_samples = [
        {
            "prompt": "What is 15% of 200?",
            "interaction_kwargs": {
                "name": "gsm8k",
                "query": "What is 15% of 200?", 
                "ground_truth": "30"
            }
        },
        {
            "prompt": "Write a function to check if a number is prime",
            "interaction_kwargs": {
                "name": "code_verifier",
                "code_type": "python",
                "expected_behavior": "return True for prime numbers"
            }
        }
    ]

**後方互換性**

``interaction_kwargs`` に ``name`` フィールドが指定されていない場合、後方互換性のためにシステムはデフォルトで ``"gsm8k"`` を使用します。

ベストプラクティス
--------------

**リソース管理**

- ``finalize_interaction()`` で適切なクリーンアップを必ず実装する
- 複数の同時セッションでの競合を避けるために一意のインスタンス ID を使用する
- 空のメッセージや不正な形式のコンテンツなどのエッジケースを処理する

**パフォーマンス最適化**

- トレーニングをブロックしないように、インタラクションロジックを軽量に保つ
- ノンブロッキング動作を維持するために async/await を適切に使用する
- インタンス内でコストの高い計算をキャッシュすることを検討する

**テスト**

インタラクションシステムには包括的なテストが不可欠です。

.. code-block:: python

    import pytest
    from unittest.mock import patch

    @pytest.mark.asyncio
    async def test_interaction_workflow():
        interaction = YourInteraction({})
        
        # 完全なワークフローをテスト
        instance_id = await interaction.start_interaction(ground_truth="expected_answer")
        

        messages = [{"role": "user", "content": "user_content"}, {"role": "assistant", "content": "assistant_content"}]
        should_terminate, response, reward, metadata = await interaction.generate_response(instance_id, messages)
        
        assert should_terminate in [True, False]
        assert isinstance(reward, float)
        
        await interaction.finalize_interaction(instance_id)

高度な使用方法
--------------

**マルチインタラクション トレーニング戦略**

複数のインタラクションを使用して洗練されたトレーニングシナリオを設計できます。

.. code-block:: python

    # 例: 異なるインタラクションエージェントを使用した段階的な難易度
    class MathTrainingPipeline:
        def create_interaction_config(self):
            return {
                "interaction": [
                    {
                        "name": "basic_math",
                        "class_name": "verl.interactions.gsm8k_interaction.Gsm8kInteraction",
                        "config": {"difficulty": "easy"}
                    },
                    {
                        "name": "advanced_math", 
                        "class_name": "custom.interactions.AdvancedMathInteraction",
                        "config": {"difficulty": "hard", "allow_hints": True}
                    },
                    {
                        "name": "competition_math",
                        "class_name": "custom.interactions.CompetitionMathInteraction", 
                        "config": {"time_limit": 300, "show_steps": False}
                    }
                ]
            }
    
        def create_curriculum_data(self, epoch):
            if epoch < 5:
                return [{"name": "basic_math", ...} for _ in samples]
            elif epoch < 10:
                return [{"name": "advanced_math", ...} for _ in samples]
            else:
                return [{"name": "competition_math", ...} for _ in samples]

**カスタム スコアリング関数**

カスタム報酬関数を統合できます。

.. code-block:: python

    async def calculate_score(self, instance_id, **kwargs):
        response = self._instance_dict[instance_id]["response"]
        ground_truth = self._instance_dict[instance_id]["ground_truth"]
        
        # カスタム評価ロジック
        if custom_evaluation_function(response, ground_truth):
            return 1.0
        else:
            return 0.0

**マルチステップ インタラクション**

複数回のフィードバックラウンドが必要な複雑なシナリオ向け:

.. code-block:: python

    async def generate_response(self, instance_id, messages, **kwargs):
        instance = self._instance_dict[instance_id]
        instance["attempts"] += 1
        
        # 現在の応答を評価
        reward = await self.calculate_score(instance_id)
        
        if reward > 0.8:
            return True, "Excellent work!", reward, {}
        elif instance["attempts"] < 3:
            return False, "Good attempt, but try to improve...", reward, {}
        else:
            return True, "Maximum attempts reached.", reward, {}

トラブルシューティング
---------------

**一般的な問題**

1. **インスタンス ID の競合**: 複数の同時セッション間で一意のインスタンス ID があることを確認する
2. **メモリリーク**: 必ず ``finalize_interaction()`` を呼び出してリソースをクリーンアップする
3. **ブロッキング操作**: インタラクションロジックを非同期かつノンブロッキングに保つ
4. **設定エラー**: インタラクション設定パスとクラス名が正しいことを確認する
5. **インタラクション名 の競合**: 設定内のすべてのインタラクションに一意の名前があることを確認する
6. **インタラクションの欠落**: ``interaction_kwargs`` 内の ``name`` フィールドが利用可能なインタラクションと一致することを確認する
7. **後方互換性**: シングルインタラクションからマルチインタラクションへ移行する際は、既存のデータに ``name`` フィールドを追加する

**デバッグ**

デバッグログを有効にしてインタラクションの流れをトレースします。

.. code-block:: bash

    export VERL_LOGGING_LEVEL=DEBUG

**パフォーマンス監視**

トレーニングスループットに対するインタラクションパフォーマンスの影響を監視し、それに応じて調整します。

関連ドキュメント
--------------------

- :doc:`multiturn`: 基本的なマルチターンロールアウト設定
- :doc:`sandbox_fusion`: SGLang とのツール統合
- :doc:`search_tool_example`: 検索ツール実装例