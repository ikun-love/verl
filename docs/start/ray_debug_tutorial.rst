Ray デバッグチュートリアル
==========================

最終更新日: 04/23/2025


.. _wuxibin89: https://github.com/wuxibin89
:orphan:

著者: `Ao Shen <https://aoshen524.github.io/>`_.

デバッグ方法
---------------------


Ray Distributed Debugger VSCode 拡張機能 (推奨)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. Ray バージョン 2.39 以降では、Anyscale が `Ray Distributed Debugger <https://docs.ray.io/en/latest/ray-observability/ray-distributed-debugger.html>`_ VSCode 拡張機能を導入しました。拡張機能のインストール手順に従い、先に取得したダッシュボード URL を使用してクラスタを追加します。

   .. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/ray/debugger.png?raw=true
      :alt: Ray Distributed Debugger VSCode 拡張機能のスクリーンショット

2. 前提条件。

   以下がインストールされていることを確認してください（詳細は拡張機能の README を参照）。

   - Visual Studio Code
   - `ray[default]` >= 2.9.1
   - `debugpy` >= 1.8.0

   .. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/ray/readme.png?raw=true
      :alt: Ray の前提条件が設定された VSCode

3. 環境変数。

   ポストモーテムデバッグを有効にするには、以下を設定します。

   .. code-block:: bash

      export RAY_DEBUG_POST_MORTEM=1

   .. admonition:: Note
      :class: important

      Ray を起動する前に、古いフラグをすべて削除してください。

      - `RAY_DEBUG=legacy`
      - `--ray-debugger-external`

4. ブレークポイントの設定コード内に `breakpoint()` を設定し、ジョブをクラスタに送信します。その後、拡張機能によってブレークポイント情報が表示されます。


   1. リモート関数内に `breakpoint()` コールを挿入します。
   2. ジョブをクラスタに送信します。

   拡張機能がアクティブなブレークポイントを検出し、VSCode 上に表示します。

   **注意:** ブレークポイントは `@ray.remote` でデコレートされた関数内部でのみサポートされています。

5. デバッガの起動。

   `launch.json` を使用せず、コマンドラインから直接ジョブを実行します。

   .. code-block:: bash

      python job.py

6. ブレークポイントへのアタッチ。

   プロセスが最初の `breakpoint()` に到達したら、VSCode サイドバーにある Ray Distributed Debugger アイコンをクリックして、デバッガにアタッチします。

   .. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/ray/launch.png?raw=true
      :alt: Ray プロセスへの VSCode デバッガのアタッチ

7. 複数の `breakpoint()` でのデバッグ。

   後続のタスクごとに、まず現在のデバッグセッションを切断し、次に拡張機能アイコンを再度クリックして、次のブレークポイントにアタッチします。

   .. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/ray/disconnect.png?raw=true
      :alt: デバッガの切断と再接続

レガシー Ray デバッガ
~~~~~~~~~~~~~~~~~~~
1. Ray には、分散アプリケーションのデバッグを可能にするビルトインのレガシー `debugger <https://docs.ray.io/en/latest/ray-observability/user-guides/debug-apps/ray-debugging.html>`_ が存在します。デバッガを有効にするには、 ``RAY_DEBUG=legacy`` と ``--ray-debugger-external`` を指定して Ray クラスタを起動します。

.. code-block:: bash

    # head ノードの起動
    RAY_DEBUG=legacy ray start --head --dashboard-host=0.0.0.0 --ray-debugger-external
    # worker ノードの起動
    RAY_DEBUG=legacy ray start --address='10.124.46.192:6379' --ray-debugger-external

2. コード内にブレークポイントを設定し、ジョブをクラスタに送信します。その後、``ray debug`` を実行してブレークポイントを待ち受けます。

.. image:: https://github.com/eric-haibin-lin/verl-community/blob/main/docs/ray/legacy.png?raw=true