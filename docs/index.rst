verlのドキュメントへようこそ！
================================================

verlは、大規模言語モデル（LLM）のポストトレーニング用に設計された、柔軟性が高く、効率的で、本番環境に対応可能な強化学習（RL）トレーニングフレームワークです。これは、`HybridFlow <https://arxiv.org/pdf/2409.19256>`\_ という論文のオープンソース実装です。

verlの柔軟性と使いやすさは以下の点で優れています:

- **多様なRLアルゴリズムの容易な拡張**: ハイブリッドプログラミングモデルは、単一コントローラパラダイムとマルチコントローラパラダイムの強みを組み合わせることで、複雑なポストトレーニングデータフローの柔軟な表現と効率的な実行を可能にします。ユーザーは数行のコードでRLデータフローを構築できます。

- **既存のLLMインフラストラクチャとのシームレスな統合（モジュラーAPIによる）**: 計算とデータの依存関係を分離し、PyTorch FSDP、Megatron-LM、vLLM、SGLangなどの既存のLLMフレームワークとのシームレスな統合を可能にします。さらに、ユーザーは他のLLMトレーニングおよび推論フレームワークへ容易に拡張できます。

- **柔軟なデバイスマッピングと並列処理**: さまざまなクラスタサイズ間で効率的なリソース利用とスケーラビリティを実現するために、モデルを異なるGPUセットに配置することをサポートします。

- 人気のある HuggingFace モデルとの既製の統合

verlの高速性は以下の点に基づいています:

- **最先端のスループット**: 既存のSOTA LLMトレーニングおよび推論フレームワークとのシームレスな統合により、verlは高い生成およびトレーニングスループットを達成します。

- **3D-HybridEngineによる効率的なアクターモデル再シャーディング**: メモリの冗長性を排除し、トレーニングフェーズと生成フェーズ間の移行中の通信オーバーヘッドを大幅に削減します。

--------------------------------------------

.. _Contents:

.. toctree::
   :maxdepth: 2
   :caption: クイックスタート

   start/install
   start/quickstart
   start/multinode
   start/ray_debug_tutorial
   start/more_resources
   start/agentic_rl

.. toctree::
   :maxdepth: 2
   :caption: プログラミングガイド

   hybrid_flow
   single_controller

.. toctree::
   :maxdepth: 1
   :caption: データ準備

   preparation/prepare_data
   preparation/reward_function

.. toctree::
   :maxdepth: 2
   :caption: 設定

   examples/config

.. toctree::
   :maxdepth: 1
   :caption: PPOの例

   examples/ppo_code_architecture
   examples/gsm8k_example
   examples/multi_modal_example
   examples/skypilot_examples

.. toctree::
   :maxdepth: 1
   :caption: アルゴリズム

   algo/ppo.md
   algo/grpo.md
   algo/collabllm.md
   algo/dapo.md
   algo/spin.md
   algo/sppo.md
   algo/entropy.md
   algo/opo.md
   algo/baseline.md
   algo/gpg.md
   algo/rollout_corr.md
   algo/rollout_corr_math.md

.. toctree::
   :maxdepth: 1
   :caption: PPOトレーナーとワーカー

   workers/ray_trainer
   workers/fsdp_workers
   workers/megatron_workers
   workers/sglang_worker
   workers/model_engine

.. toctree::
   :maxdepth: 1
   :caption: パフォーマンスチューニングガイド

   perf/dpsk.md
   perf/best_practices
   perf/perf_tuning
   README_vllm0.8.md
   perf/device_tuning
   perf/verl_profiler_system.md
   perf/nsight_profiling.md

.. toctree::
   :maxdepth: 1
   :caption: 新しいモデルの追加

   advance/fsdp_extension
   advance/megatron_extension

.. toctree::
   :maxdepth: 1
   :caption: 高度な機能

   advance/checkpoint
   advance/rope
   advance/attention_implementation
   advance/ppo_lora.rst
   sglang_multiturn/multiturn.rst
   sglang_multiturn/interaction_system.rst
   advance/placement
   advance/dpo_extension
   examples/sandbox_fusion_example
   advance/rollout_trace.rst
   advance/rollout_skip.rst
   advance/one_step_off
   advance/agent_loop
   advance/reward_loop
   advance/fully_async
   data/transfer_queue.md
   advance/grafana_prometheus.md
   advance/fp8.md

.. toctree::
   :maxdepth: 1
   :caption: ハードウェアサポート

   amd_tutorial/amd_build_dockerfile_page.rst
   amd_tutorial/amd_vllm_page.rst
   ascend_tutorial/ascend_quick_start.rst
   ascend_tutorial/ascend_consistency.rst
   ascend_tutorial/ascend_profiling_zh.rst
   ascend_tutorial/ascend_profiling_en.rst
   ascend_tutorial/dockerfile_build_guidance.rst
   ascend_tutorial/ascend_sglang_quick_start.rst

.. toctree::
   :maxdepth: 1
   :caption: APIリファレンス

   api/data
   api/single_controller.rst
   api/trainer.rst
   api/utils.rst


.. toctree::
   :maxdepth: 2
   :caption: FAQ

   faq/faq

.. toctree::
   :maxdepth: 1
   :caption: 開発ノート

   sglang_multiturn/sandbox_fusion.rst

コントリビューション
-------------

verlはフリーソフトウェアであり、Apache License 2.0の条件の下で再頒布および/または改変することができます。皆様からのコントリビューションを歓迎します。議論のために、ぜひ `GitHub <https://github.com/volcengine/verl>`_、`Slack <https://join.slack.com/t/verlgroup/shared_invite/zt-2w5p9o4c3-yy0x2Q56s_VlGLsJ93A6vA>`_、および `Wechat <https://raw.githubusercontent.com/eric-haibin-lin/verl-community/refs/heads/main/WeChat.JPG>`_ にご参加ください。

コミュニティからのコントリビューションを歓迎します！私たちの `プロジェクトロードマップ <https://github.com/volcengine/verl/issues/710>`_ と `最初の貢献者向けの課題 (good first issues) <https://github.com/volcengine/verl/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22>`_ を確認し、どこに貢献できるかをご確認ください。

コードのリントとフォーマット
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

コード品質向上のために、pre-commit を使用しています。pre-commit を初期化するには、以下を実行します:

.. code-block:: bash

   pip install pre-commit
   pre-commit install

CIエラーをローカルで解決するには、pre-commit を手動で実行することもできます:

.. code-block:: bash

   pre-commit run

CIテストの追加
^^^^^^^^^^^^^^^^^^^^^^^^

可能であれば、新しい機能に対して1つ以上のCIテストを追加してください:

1. 最も関連性の高いワークフローymlファイルを見つけます。これは通常、``hydra`` のデフォルト設定（例: ``ppo_trainer``、``ppo_megatron_trainer``、``sft_trainer`` など）に対応します。
2. まだ含まれていない場合は、``paths`` セクションに関連するパスパターンを追加します。
3. テストスクリプトのワークロードを最小限に抑えます（例については既存のスクリプトを参照してください）。

採用活動中（We are HIRING!）！MLSys/LLM推論/マルチモーダルアライメント分野でインターンシップまたは常勤の機会にご興味がある方は、こちらに`Eメール <mailto:haibin.lin@bytedance.com>`_ をお送りください。