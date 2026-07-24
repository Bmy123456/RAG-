"""
数据处理工具函数 — 共享的 metadata 转换等逻辑。

供 vector_store.py、retrieval.py、reranker.py 统一使用。
"""

from __future__ import annotations

from typing import Any


def metadata_to_dict(meta: Any) -> dict:
    """将 metadata 对象转为 dict，过滤 None 值。

    支持：
    - dataclass 对象（通过 __dict__）
    - 普通 dict
    - 其他对象（通过 __dict__ 或 vars()）
    """
    if meta is None:
        return {}

    if isinstance(meta, dict):
        return {k: v for k, v in meta.items() if v is not None}

    if hasattr(meta, "__dataclass_fields__"):
        return {k: v for k, v in meta.__dict__.items() if v is not None}

    if hasattr(meta, "__dict__"):
        return {k: v for k, v in meta.__dict__.items() if v is not None}

    return {}
