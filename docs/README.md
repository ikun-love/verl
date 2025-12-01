# verl ドキュメンテーション

## ドキュメントのビルド

```bash
# 自動生成されたAPIドキュメント文字列を表示したい場合は、verl が Python パスで利用可能であることを確認してください。
# たとえば、次のように verl をインストールします：
# pip install .. -e[test]

# ドキュメントのビルドに必要な依存関係をインストールします。
pip install -r requirements-docs.txt

# ドキュメントをビルドします。
make clean
make html
```

## ブラウザでドキュメントを開く

```bash
python -m http.server -d _build/html/
```
ブラウザを起動し、http://localhost:8000 にアクセスしてドキュメントを表示します。または、`_build/html/index.html` ファイルをローカルブラウザにドラッグ＆ドロップして直接表示することもできます。