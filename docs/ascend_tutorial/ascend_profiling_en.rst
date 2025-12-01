Ascend デバイスにおける FSDP バックエンドに基づいたデータ収集
==========================================================================================

最終更新日: 2025/08/14。

これは、Ascend デバイス上の FSDP に基づく GRPO アルゴリズムまたは DAPO アルゴリズムを使用してデータ収集を行うためのチュートリアルです。

設定
-------------

データ収集を制御するために、2つのレベルの設定を利用します。

1. **グローバルプロファイラ制御**: ``ppo_trainer.yaml`` 内のパラメータを使用して、収集モードとステップを制御します。
2. **ロールプロファイル制御**: 各ロールの ``profile`` フィールド内のパラメータを使用して、ロールごとの収集モードを制御します。

グローバルなデータ収集制御
~~~~~~~~~~~~~~~~~~~~~~~~~

ppo\_trainer.yaml 内のパラメータを使用して、収集モードとステップを制御します。

-  global\_profiler: プロファイリングの対象となるランクとモードを制御します。

   -  tool: 使用するプロファイリングツール。オプションは nsys、npu、torch、torch\_memory です。
   -  steps: このパラメータは、[2, 4] のように収集ステップを含むリストとして設定できます。これはステップ 2 と 4 を収集することを意味します。null に設定された場合、収集は実行されません。
   -  save\_path: 収集したデータを保存するパス。デフォルトは "outputs/profile" です。


ロールごとのデータ収集制御
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

各ロールの ``profiler`` フィールドで、そのロールの収集モードを制御できます。

-  enable: このロールでプロファイリングを有効にするかどうか。
-  all\_ranks: すべてのランクからデータを収集するかどうか。
-  ranks: データを収集するランクのリスト。空の場合、データは収集されません。
-  tool\_config: このロールで使用されるプロファイリングツールの設定。

各ロールの ``profiler.tool_config.npu`` 内のパラメータを使用して、npu プロファイラの動作を制御します。

-  level: 収集レベル。オプションは level\_none、level0、level1、および level2 です。

   -  level\_none: レベルベースのデータ収集をすべて無効にします (profiler\_level をオフにします)。
   -  level0: NPU 上の高レベルアプリケーションデータ、基盤となる NPU データ、およびオペレーター実行の詳細を収集します。
   -  level1: level0 に加えて、NPU 上の CANN レイヤー AscendCL データと AI Core パフォーマンスメトリクスを追加します。
   -  level2: level1 に加えて、CANN レイヤーランタイムデータと AI CPU メトリクスを追加します。

-  contents: 収集内容を制御するためのオプションのリスト。例: npu、cpu、memory、shapes、module、stack。
   
   -  npu: デバイス側のパフォーマンスデータを収集するかどうか。
   -  cpu: ホスト側のパフォーマンスデータを収集するかどうか。
   -  memory: メモリ分析を有効にするかどうか。
   -  shapes: テンソルの形状を記録するかどうか。
   -  module: フレームワークレベルの Python コールスタック情報を記録するかどうか。
   -  stack: オペレーターのコールスタック情報を記録するかどうか。

-  analysis: 自動データ解析を有効にします。
-  discrete: 離散モードを有効にするかどうか。


例
--------

収集の無効化
~~~~~~~~~~~~~~~~~~~~

.. code:: yaml

      global_profiler:
         steps: null # プロファイルを無効化

エンドツーエンドの収集
~~~~~~~~~~~~~~~~~~~~~

.. code:: yaml

      global_profiler:
         steps: [1, 2, 5]
      actor_rollout_ref:
         actor:
            profiler:
               enable: True
               all_ranks: True
               tool_config:
                  npu:
                     discrete: False
        # rollout および ref は actor の設定に従います


離散モードの収集
~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: yaml

      global_profiler:
         steps: [1, 2, 5]
      actor_rollout_ref:
         actor:
            profiler:
               enable: True
               all_ranks: True
               tool_config:
                  npu:
                     discrete: True
        # rollout および ref は actor の設定に従います


可視化
-------------

収集されたデータはユーザー定義の save\_path に保存され、`MindStudio Insight <https://www.hiascend.com/document/detail/zh/mindstudio/80RC1/GUI_baseddevelopmenttool/msascendinsightug/Insight_userguide_0002.html>`_ ツールを使用して可視化できます。

analysis パラメータが False に設定されている場合、データ収集後にオフライン解析が必要になります。

.. code:: python

    import torch_npu
    # profiler_path を "localhost.localdomain_<PID>_<timestamp>_ascend_pt" フォルダーの親ディレクトリに設定します
    torch_npu.profiler.profiler.analyse(profiler_path=profiler_path)