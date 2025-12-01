データセットに対する報酬関数の実装
=============================

最終更新日: 06/02/2025.

各データセットについて、生成された応答のスコアを計算するために、報酬関数を実装するか、報酬モデルを利用する必要があります。
`reward_score` ディレクトリ内に、すでにいくつかの報酬関数を事前実装済みです。 こちらも参照してください。
カスタマイズされた報酬関数を利用することも可能です。

現在、GSM8k および MATH データセットに対する報酬関数をサポートしています。RLHF データセット（例: `full_hh_rlhf`）やコード生成（例: APPS）では、それぞれ報酬モデルおよび SandBox（近日中にオープンソース化予定）を評価に使用します。

`RewardManager`
-----------------

PPO 事後学習スクリプト `main_ppo.py` のエントリーポイントにおいて、`RewardManager` は事前実装された報酬関数を利用して、各応答のスコアを計算します。

`RewardManager` 内では、`__call__` 関数を実装して、各応答のスコアを計算します。
すべての報酬関数は `compute_score_fn` によって実行されます。
入力は `DataProto` であり、これには以下が含まれます：

- ``input_ids``, ``attention_mask``: chat\_template 適用後の `input_ids` および `attention_mask`（プロンプトと応答を含む）
- ``responses``: 応答トークン
- ``ground_truth``: 現在のプロンプトの正解（グラウンドトゥルース）文字列。
  `DataProto` の `non_tensor_batch` に格納されており、parquet ファイルで前処理されている必要があります。
- ``data_source``: 現在のプロンプトのデータセット名。
  `DataProto` の `non_tensor_batch` に格納されており、parquet ファイルで前処理されている必要があります。

応答をデトークン化した後、応答文字列と正解文字列が `compute_score_fn` に入力され、各応答のスコアが計算されます。

報酬関数
--------

事前実装済み
~~~~~~~~~~~~~~~

`reward_score` ディレクトリ内に、いくつかの報酬関数を事前実装済みです。

- `GSM8k の例` では、応答が 4 つの `####` の後に最終解答を出力するように強制し、文字列マッチングを使用して正解と比較します。完全に正しければ 1 ポイント、フォーマットが正しければ 0.1 ポイント、フォーマットが不正解であれば 0 ポイントを付与します。
- `MATH の例` では、`lm-evaluation-harness` リポジトリの `lm_eval/tasks/hendrycks_math/utils.py` の実装に従います。

カスタマイズ
~~~~~~~~~~

カスタムの報酬関数を別のファイルで実装し、``custom_reward_function.path`` および ``custom_reward_function.name`` を使用して指定できます。これらの設定一覧については、:ref:`config-explain-page` を参照してください。

報酬関数のパラメータは、``data_source``, ``solution_str``, ``ground_truth``, および ``extra_info`` とする必要があります。
例：

.. code:: python

  def my_reward_fn(data_source, solution_str, ground_truth, extra_info=None):
    return len(solution_str)/100

単一のカスタム報酬関数のみをテストする場合、単に名前を 'compute\_score' とし、``custom_reward_function.name`` を未設定のままにしておくことができます。

異なるカスタム報酬関数で複数のテストを実行するには、試行（trial）ごとに ``custom_reward_function.path`` と ``custom_reward_function.name`` の両方を変更できます。
例えば、単一の `my_reward.py` ファイルを作成し、その中に複数の報酬関数を実装することができます。この方法であれば、異なる試行では ``custom_reward_function.name`` のみを調整するだけでよく、複数のテストをスクリプト内でより便利に実行できます。