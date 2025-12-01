Ascend Dockerfile ビルド手順
===================================

最終更新日: 11/14/2025.

Verl で Huawei Ascend イメージビルドサポートを追加しました。

ハードウェアサポート
-----------------------------------

Atlas 200T A2 Box16

Atlas 900 A2 PODc

Atlas 800T A3

コンポーネントバージョン情報
--------------------------------

================= ============
コンポーネント        バージョン
================= ============
ベースイメージ            Ubuntu 22.04
Python             3.11
CANN               8.3.RC1
torch              2.7.1
torch_npu          2.7.1
vLLM               0.11.0
vLLM-ascend        0.11.0rc1
Megatron-LM        v0.12.1
MindSpeed          (f2b0977e)
triton-ascend      3.2.0rc4
================= ============

Dockerfileビルドスクリプト
---------------------------

============== ============== ==============
デバイスタイプ         ベースイメージバージョン     参照ファイル
============== ============== ==============
A2              8.2.RC1       `Dockerfile.ascend_8.2.rc1_a2 <https://github.com/volcengine/verl/blob/main/docker/ascend/Dockerfile.ascend_8.2.rc1_a2>`_
A2              8.3.RC1       `Dockerfile.ascend_8.3.rc1_a2 <https://github.com/volcengine/verl/blob/main/docker/ascend/Dockerfile.ascend_8.3.rc1_a2>`_
A3              8.2.RC1       `Dockerfile.ascend_8.2.rc1_a3 <https://github.com/volcengine/verl/blob/main/docker/ascend/Dockerfile.ascend_8.2.rc1_a3>`_
A3              8.3.RC1       `Dockerfile.ascend_8.3.rc1_a3 <https://github.com/volcengine/verl/blob/main/docker/ascend/Dockerfile.ascend_8.3.rc1_a3>`_
============== ============== ==============

イメージビルドコマンド例
--------------------

.. code:: bash

   # Dockerfile が存在するディレクトリに移動します
   cd {verl-root-path}/docker/ascend
   # イメージをビルドします
   docker build -f Dockerfile.ascend_8.2.rc1_a2 -t verl-ascend:8.2.rc1-a2 .


免責事項
--------------------
Verl で提供される Ascend 関連の Dockerfile およびイメージは、参考サンプルであり、試用目的で利用できます。本番環境での利用を希望される場合は、公式ルートを通じて別途お問い合わせをお願いいたします。よろしくお願いいたします。