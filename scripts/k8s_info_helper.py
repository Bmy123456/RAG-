"""K8s 构建脚本的辅助工具，用于显示状态信息。"""

import sys
from pathlib import Path

# 确保从项目根目录运行
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

def show_chromadb():
    from backend.core.vector_store import create_vector_store
    from backend.config.settings import VECTOR_STORE_CONFIG
    vs = create_vector_store(VECTOR_STORE_CONFIG["provider"], VECTOR_STORE_CONFIG)
    client = vs._get_client()
    for c in client.list_collections():
        name = c.name if hasattr(c, "name") else str(c)
        count = client.get_collection(name).count()
        print(f"  {name}: {count} chunks")

def show_sqlite():
    from backend.db.session import SessionLocal
    from backend.db.crud import list_kbs
    db = SessionLocal()
    for kb in list_kbs(db, user_id=None, include_public=True):
        print(f"  ID={kb.id} | {kb.name} | public={kb.is_public}")
    db.close()

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "chromadb":
        show_chromadb()
    elif cmd == "sqlite":
        show_sqlite()
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)
