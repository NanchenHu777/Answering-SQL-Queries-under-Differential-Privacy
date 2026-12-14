"""pytest 公共配置。

职责只有两件事：
1. 把项目根目录加入 sys.path，使 `import r2t.*` / `import db.*` 可用；
2. 提供跨文件复用的 fixture（小规模三表 JOIN 数据）。

测试文件本身不再各自 `sys.path.insert`，避免路径逻辑散落各处。
"""

import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))


@pytest.fixture
def triangle_connections():
    """三表 JOIN 的 entity 连接关系：3 条记录、3 个 entity。"""
    return [[0, 1], [0, 2], [1, 2]]


@pytest.fixture
def triangle_values():
    """与 triangle_connections 对应的聚合值。"""
    return [100.0, 150.0, 200.0]


@pytest.fixture
def triangle_gs():
    """对应的全局敏感性（大于最大值即可）。"""
    return 400.0
