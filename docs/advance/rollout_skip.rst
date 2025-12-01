RolloutSkip 機能の使用に関するドキュメント
========================================

最終更新日: 08/01/2025.

適用シナリオ
--------------------

`RolloutSkip` 機能は、以前に生成されたシーケンスをキャッシュして再利用することにより、強化学習トレーニングにおけるロールアウトプロセスを高速化するように設計されています。この機能は、特に以下のような場合に役立ちます。

1. 同じ設定で実験を繰り返し実行する必要がある場合

2. 最適なポリシーに近づくための冗長なシーケンス生成を回避して時間を節約したい場合


APIと使用例
----------------------

2.1 トレーナーの適応
~~~~~~~~~~~~~~~~~~~~~~

`RayDAPOTrainer()` (`verl/recipe/dapo/dapo_ray_trainer.py` 内) と `RayPPOTrainer()` (`verl/trainer/ppo/ray_trainer.py` 内) の両方がすでに適応済みです。

以下は、`RayPPOTrainer` で `rollout_skip` をパッチ適用する方法の例です。

.. code-block:: python

    #* RolloutSkip クラスをインポートします
    from verl.utils.rollout_skip import RolloutSkip

    ...
    class RayPPOTrainer:
        ...
        def fit(self):
            ...

            #* 以下のようにコードを追加します:
            rollout_skip = RolloutSkip(self.config, self.actor_rollout_wg)
            rollout_skip.wrap_generate_sequences()

            ...

            for epoch in range(self.config.trainer.total_epochs):
                for batch_dict in self.train_dataloader:
                    ...

2.2 基本設定
~~~~~~~~~~~~~~~~~~~~~~~

次に、RolloutSkip 機能を有効にするために、設定ファイルに以下のパラメーターを追加する必要があります。

.. code-block:: bash

    actor_rollout_ref.rollout.skip_rollout=True \
    actor_rollout_ref.rollout.skip_dump_dir="/tmp/rollout_dump" \


注意:

1. `skip_dump_dir` は、キャッシュされたシーケンスが保存されるディレクトリです。このディレクトリがトレーニングプロセスから書き込み可能であり、アクセス可能であることを確認してください。また、Ray はデータを `/tmp/ray/session_<session_id>/` に保存するため、相対パスではワーカーから見つけられなくなるため、`skip_dump_dir` は相対パスではないことを確認してください。
2. ダンプされたパスは `{experiment_name}_{project_name}_TrainGBS{train_gbs}__InferGBS{gen_gbs}__N{n}` という命名規則に従います。`experiment_name`、`project_name`、`train_gbs`、`gen_gbs`、または `n` を変更すると、キャッシュされたデータは新しいディレクトリに保存されます。