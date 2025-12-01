Data collection based on FSDP backend on Ascend devices(zh)
====================================

昇騰（Ascend）デバイス上で FSDP バックエンドを使用したデータ収集

最終更新日: 08/14/2025.

これは、昇騰デバイス上で FSDP バックエンドを使用し、GRPO または DAPO アルゴリズムを用いてデータ収集を行うためのチュートリアルです。

設定
----

データ収集を制御するために、2 段階のプロファイル設定を使用します。

-   グローバル収集制御：`verl/trainer/config/ppo_trainer.yaml` 内の設定項目を使用して、収集のモードとステップ数を制御します。
-   ロールプロファイル制御：各ロールの設定項目を使用して、各種パラメータを制御します。

グローバル収集制御
~~~~~~~~~~~~~~~~~~~~

`ppo_trainer.yaml` 内のパラメータを使用して、収集ステップ数とモードを制御します。

-   `global_profiler`: 収集するランクとモードを制御します。

    -   `tool`: 使用する収集ツール。選択肢は `nsys`、`npu`、`torch`、`torch_memory` です。
    -   `steps`: このパラメータには、収集ステップ数を含むリストを設定できます。例：`[2, 4]` は、ステップ 2 とステップ 4 を収集することを意味します。`null` に設定された場合、収集は行われません。
    -   `save_path`: 収集したデータを保存するパス。デフォルト値は `"outputs/profile"` です。

ロールプロファイラ制御
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

各ロールの ``profiler`` フィールド内で、そのロールの収集モードを制御できます。

-   `enable`: このロールでパフォーマンスプロファイリングを有効にするかどうか。
-   `all_ranks`: すべてのランクからデータを収集するかどうか。
-   `ranks`: データを収集するランクのリスト。空の場合、データは収集されません。
-   `tool_config`: このロールで使用するパフォーマンス分析ツールの設定。

各ロールの ``profiler.tool_config.npu`` 内のパラメータを使用して、具体的な収集動作を制御します。

-   `level`: 収集レベル。選択肢は `level_none`、`level0`、`level1`、`level2` です。

    -   `level_none`: レベルベースのデータ収集をすべて無効にします（`profiler_level` をオフにします）。
    -   `level0`: 高度なアプリケーションデータ、低レベルの NPU データ、および NPU 上の演算子実行の詳細を収集します。
    -   `level1`: `level0` に加えて、CANN 層の AscendCL データと NPU 上の AI Core パフォーマンス指標を収集します。
    -   `level2`: `level1` に加えて、CANN 層の Runtime データと AI CPU 指標を収集します。

-   `contents`: 収集内容を制御するオプションのリスト。例として、`npu`、`cpu`、`memory`、`shapes`、`module`、`stack` が挙げられます。

    -   `npu`: デバイス側のパフォーマンスデータを収集するかどうか。
    -   `cpu`: ホスト側のパフォーマンスデータを収集するかどうか。
    -   `memory`: メモリ分析を有効にするかどうか。
    -   `shapes`: テンソルの形状を記録するかどうか。
    -   `module`: フレームワーク層の Python コールスタック情報を記録するかどうか。
    -   `stack`: 演算子のコールスタック情報を記録するかどうか。

-   `analysis`: 自動データ解析を有効にします。
-   `discrete`: 離散モードを使用します。

例
----

収集の無効化
~~~~~~~~~~~~~~~~~~~~

.. code:: yaml

      global_profiler:
         steps: null # disable profile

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
        # rollout & ref follow actor settings


離散モードでの収集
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
        # rollout & ref follow actor settings


可視化
------

収集されたデータは、ユーザーが設定した `save_path` に保存されます。これを `MindStudio Insight <https://www.hiascend.com/document/detail/zh/mindstudio/80RC1/GUI_baseddevelopmenttool/msascendinsightug/Insight_userguide_0002.html>`_ ツールを使用して可視化できます。

`analysis` パラメータが `False` に設定されている場合、収集後にオフライン解析が必要です。

.. code:: python

    import torch_npu
    # profiler_path には、"localhost.localdomain_<PID>_<timestamp>_ascend_pt" ディレクトリの直上のディレクトリを設定してください
    torch_npu.profiler.profiler.analyse(profiler_path=profiler_path)