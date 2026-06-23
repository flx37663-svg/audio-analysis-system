# 加载已保存模型时 model_type 被覆盖

## 影响模型
`model/harmful_detection/detector.py` — HandwrittenDetector

## Bug 描述
训练脚本传 `--model_type transformer`，但日志输出
`model_type=ffn`。已训练的 FFN 模型被加载后，
即使用户请求 Transformer，实际仍用 FFN 架构训练。

## 根因
`HandwrittenDetector.__init__()` 的执行顺序：

```python
def __init__(self, ..., model_type='transformer'):
    self.model_type = model_type          # ① 设为 'transformer'
    ...
    self._try_load()                       # ② 加载已保存模型
```

`_try_load()` 调用 `load()`，后者从 meta.pkl 恢复类型：

```python
def load(self):
    meta = self._load_pickle(self.meta_path)
    self.model_type = meta.get('model_type', 'transformer')  # ③ 覆盖为 'ffn'
```

步骤 ③ 用磁盘上保存的 model_type（如 'ffn'）覆盖了
用户传入的 model_type（如 'transformer'）。
后续 `train()` 用 `self.model_type` 决定创建哪种架构，
结果创建的是 FFN 而非 Transformer。

## 修复
训练脚本 `scripts/harmful_detection/train_detector.py`
在 `__init__` 之后检查并强制修正：

```python
detector = HandwrittenDetector(model_type=args.model_type)

if detector.model_type != args.model_type:
    detector.model_type = args.model_type
    if args.model_type == "ffn":
        detector.vectorizer = NgramVectorizer(...)
    else:
        detector.vectorizer = CharTokenizer(...)
    detector._trained = False
    detector.nn = None
```

切换 model_type 时同时重建对应的 vectorizer
（FFN 用 NgramVectorizer，Transformer 用 CharTokenizer），
否则 `fit_transform` 会用错误的向量器。

## 备注
- `load()` 覆盖 model_type 的设计本身是合理的（推理时需要恢复正确架构）
- 问题仅出现在「加载旧模型 → 用新架构重新训练」场景
