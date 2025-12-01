Megatron-LM バックエンドを使用したモデルの追加
========================================================

最終更新日: 04/25/2025.

モデル
-----------


最新バージョンの Verl を使用する場合、Megatron バックエンドに対して ``GPTModel`` の直接サポートがあります。以前の Megatron と同様の方法でカスタムモデルの事前学習を行うことができます。手順を以下に示します。

1. アドレス `model_initializer.py <https://github.com/volcengine/verl/blob/main/verl/models/mcore/model_initializer.py>`_ を見つけます。
2. モデルが ``TransformerLayerSpec`` によって設定可能（configurable）な場合、``GPTModel`` を直接使用できます。そうでない場合は、ここで新しい ``ModelLayerSpec`` と ``ModelLayer`` を実装してください。
3. ``LayerSpec`` 、 ``TransformerConfig`` 、および ``HuggingfaceConfig`` を引数として正しく使用し、GPTModel を初期化します。
4. 最後にモデルを返します。