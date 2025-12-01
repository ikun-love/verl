# PrometheusとGrafanaを使用したロールアウトの監視

**Author:** `https://github.com/meituan-search`

最終更新日: 11/12/2025.

`verl` を使用してシステムの可観測性を高め、さらなるパフォーマンス最適化を促進するために、PrometheusとGrafanaを使用してロールアウト計算プロセスを監視します。

追加のトレーニング監視機能として、PrometheusとGrafanaを活用し、トレーニング中のロールアウト情報を表示し、システムの可観測性を高めることで、さらなるパフォーマンス最適化を促進できるようにします。

システムは、Prometheusがロールアウトサーバーからメトリクスをスクレイピングするように自動的に設定し、手動での設定手順を不要にします。
    
> Note: SGLangとのインテグレーションは現在開発およびデバッグ中です。一部の機能は
> 意図したとおりに動作しない可能性があり、実装は変更される場合があります。本番環境での使用には注意してください。



## 概要

以下の図は、AIME2024データセットに対するQwen235Bのパフォーマンス（応答長 20k）を示しており、ロングテール問題の発生が明確に観察されます。

![fully_async_policy_structure](
https://github.com/ArronHZG/verl-community/blob/main/docs/grafana_validate.png?raw=true)

次の図は、Qwen235Bモデルの完全に非同期なトレーニングを示しています。ここでは、リソースのアイドル時間がはっきりと認識され、ロールアウトリソースを削減できることを示唆しています。

![fully_async_policy_structure](
https://github.com/ArronHZG/verl-community/blob/main/docs/grafana_fully_async_train.png?raw=true)

上記の2つの例を通して、システム可観測性の必要性についても示しています。

## アーキテクチャの概要

全体のワークフローは以下のステップで構成されます。

1. **マルチノードRayクラスターのセットアップ**: マスターノードの環境変数にGrafanaとPrometheusの情報を設定し、複数のノードにわたってRayクラスターを起動します。
2. **Grafanaサービスの起動**: マスターノードでGrafanaを起動し、監視ダッシュボードの可視化を行います。
3. **Prometheusサービスの起動**: マスターノードでPrometheusを起動し、メトリクスの収集と保存を行います。
4. **verl 非同期ロールアウトモード**: verlは非同期ロールアウトモードを使用して、ロールアウトサーバーのポートとIPアドレスを取得します。
5. **Prometheus設定の自動化**: verlはPrometheusの設定を自動的に書き換え、ロールアウトサーバーの監視を追加し、Prometheusに設定の再読み込みを通知します。
6. **メトリクスの収集**: プログラム実行後、Prometheusでメトリクスを確認できます。
7. **ダッシュボードの可視化**: Grafanaダッシュボードに監視メトリクスをアップロードして表示します。

## 詳細な設定手順

### ステップ 1: 環境変数とRayクラスターの起動

まず、必要な環境変数を設定し、Rayサービスを起動します。

> 参考: [configure-manage-dashboard](https://docs.ray.io/en/latest/cluster/configure-manage-dashboard.html)

```bash
# マスターノードの環境変数
export GF_SERVER_HTTP_PORT=3000                     # Grafanaサービスのデフォルトポート (カスタマイズ可能)
export PROMETHEUS_PORT=9090                         # Prometheusサービスのデフォルトポート (カスタマイズ可能)
export RAY_HEAD_PORT=6379                           # Rayマスターノードのポート (カスタマイズ可能)
export RAY_DASHBOARD_PORT=8265                      # Rayダッシュボードのデフォルトポート (カスタマイズ可能)
export GRAFANA_PATHS_DATA=/tmp/grafana              # Grafanaデータ保存ディレクトリ (カスタマイズ可能)
export RAY_GRAFANA_HOST="http://${master_ip}:${GF_SERVER_HTTP_PORT}"        # Ray関連のGrafanaアドレス
export RAY_PROMETHEUS_HOST="http://${master_ip}:${PROMETHEUS_PORT}"         # Ray関連のPrometheusアドレス

# マスターノードでRayを起動
ray start --head --port=${RAY_HEAD_PORT} --dashboard-port=${RAY_DASHBOARD_PORT}

# ワーカーノードでRayを起動
ray start --address={master_addr}:${RAY_HEAD_PORT}
```

**検証:** `http://master_ip:8265` にアクセスして、Rayが正常に起動したことを確認してください。

### ステップ 2: Grafanaの起動（可視化ダッシュボード）

Grafanaは、Prometheusによって収集されたメトリクス（キャッシュヒット率、スループットなど）を表示するために使用されます。

```bash
# マスターノード
nohup grafana-server \
  --config /tmp/ray/session_latest/metrics/grafana/grafana.ini \
  --homepath /usr/share/grafana \
  web > grafana.log 2>&1 &
```

**検証:** `http://master_ip:3000` にアクセスして、Grafanaが正常に起動したことを確認してください（デフォルトの認証情報: `admin/admin`）。

ポートを変更する必要がある場合は、`GF_SERVER_HTTP_PORT` 環境変数を変更すると、grafana-serverが自動的にそれを認識します。

### ステップ 3: Prometheusの起動（メトリクス収集）

Prometheusは、vLLMサービスからメトリクスをスクレイピングし、時系列データとして保存する役割を担います。

```bash
# マスターノード
nohup prometheus \
  --config.file /tmp/ray/session_latest/metrics/prometheus/prometheus.yml \
  --web.enable-lifecycle \
  --web.listen-address=:${PROMETHEUS_PORT} \
  > prometheus.log 2>&1 &
```

**検証:** `http://master_ip:9090` にアクセスして、Prometheusサービスが正常に起動したことを確認してください。

### ステップ 4 および 5: verlトレーニングの起動

以下のパラメータを設定して、verlトレーニングを開始します。

**必須設定:**

* `actor_rollout_ref.rollout.mode="async"`
* `actor_rollout_ref.rollout.disable_log_stats=False`
* `actor_rollout_ref.rollout.prometheus.enable=True`

デフォルトポートを使用する場合、このパラメータは省略可能です。
* `actor_rollout_ref.rollout.prometheus.port=9090`

デフォルトパスを使用する場合、このパラメータは省略可能です。
* `actor_rollout_ref.rollout.prometheus.file="/tmp/ray/session_latest/metrics/prometheus/prometheus.yml"`

`served_model_name` はデフォルトでデータ統計のために `model_path.split("/")[-1]` を使用します。
ユーザーは他のエイリアスをカスタマイズすることも可能です。

* `actor_rollout_ref.rollout.prometheus.served_model_name="Qwen3-235B"`

**シェルスクリプトの例:**

```bash
WORKING_DIR=${WORKING_DIR:-"${PWD}"}
RUNTIME_ENV=${RUNTIME_ENV:-"${WORKING_DIR}/verl/trainer/runtime_env.yaml"}

rollout_mode="async"
rollout_name="vllm"  # 選択肢: sglang または vllm
if [ "$rollout_mode" = "async" ]; then
    export VLLM_USE_V1=1
    return_raw_chat="True"
fi

# 同期トレーニング
ray job submit --no-wait --runtime-env="${RUNTIME_ENV}" \
    --working-dir "${WORKING_DIR}" \
    -- python3 -m verl.trainer.main_ppo \
    data.return_raw_chat=${return_raw_chat} \
    actor_rollout_ref.rollout.name=${rollout_name} \
    actor_rollout_ref.rollout.mode=${rollout_mode} \
    actor_rollout_ref.rollout.disable_log_stats=False \
    actor_rollout_ref.rollout.prometheus.enable=True
    ...
    
# 非同期トレーニング
ray job submit --no-wait --runtime-env="${RUNTIME_ENV}" \
    --working-dir "${WORKING_DIR}" \
    -- python3 recipe.fully_async_policy.fully_async_main \
    data.return_raw_chat=${return_raw_chat} \
    actor_rollout_ref.rollout.name=${rollout_name} \
    actor_rollout_ref.rollout.mode=${rollout_mode} \
    actor_rollout_ref.rollout.disable_log_stats=False \
    actor_rollout_ref.rollout.prometheus.enable=True
    ...
```

### ステップ 6: Prometheusでメトリクスを表示

タスク実行後、Prometheusが正しくメトリクスを収集しているか確認します。

**検証:** Prometheusインターフェース `http://master_ip:9090` にアクセスし、`vllm:` または `sglang:` で検索して、メトリクスが正しく報告されていることを確認します。

**トラブルシューティング:**

メトリクスが表示されない場合:
1. `AgentLoopManager` のログを確認し、サーバーポートを見つけます。
2. サーバーメトリクスが利用可能であることを確認するために、`http://master_ip:server_port/metrics` にアクセスします。
3. `actor_rollout_ref.rollout.disable_log_stats=False` が設定されていることを確認します。

### ステップ 7: Grafanaでメトリクスを表示

タスク実行後、Grafanaにログインして監視ダッシュボードを表示およびカスタマイズします。

**ログイン:** `http://master_ip:3000` にアクセスします（デフォルトの認証情報: `admin/admin`）

**ダッシュボードのインポート:**

1. `Dashboards` → `New` → `Import` → `Upload dashboard JSON file` を選択
2. 事前にビルドされたダッシュボード JSON ファイルをアップロードします。

**利用可能なダッシュボード:**
* [vLLM Grafana Dashboard style 1](https://github.com/ArronHZG/verl-community/blob/main/docs/grafana/vllm_grafana.json)
* [vLLM Grafana Dashboard style 2](https://github.com/vllm-project/vllm/blob/main/examples/online_serving/dashboards/grafana/performance_statistics.json)
* [vLLM Grafana Dashboard style 2](https://github.com/vllm-project/vllm/blob/main/examples/online_serving/dashboards/grafana/query_statistics.json)
* [SGLang Grafana Dashboard](https://github.com/sgl-project/sglang/blob/main/examples/monitoring/grafana/dashboards/json/sglang-dashboard.json)

## 追加リソース

- [Ray Monitoring Documentation](https://docs.ray.io/en/latest/cluster/configure-manage-dashboard.html)
- [Prometheus Documentation](https://prometheus.io/docs/)
- [Grafana Documentation](https://grafana.com/docs/)
- [vLLM GitHub Repository](https://github.com/vllm-project/vllm)
- [SGLang GitHub Repository](https://github.com/sgl-project/sglang)