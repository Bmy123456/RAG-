<#
.SYNOPSIS
    K8s 知识库一键构建脚本

.DESCRIPTION
    将 K8s 官方文档解析、分块、向量化入库，并验证质量。
    K8s 版本更新时，修改参数后一键执行即可。

.EXAMPLE
    # 完整流程
    .\k8s-build.ps1 all

    # 指定版本名
    .\k8s-build.ps1 all -KBName "K8s-v1.35"

    # 仅入库（不更新文档）
    .\k8s-build.ps1 ingest

    # 中英文前 50 个文件
    .\k8s-build.ps1 ingest -Lang "en zh-cn" -MaxFiles 50

    # 清理 + 重建
    .\k8s-build.ps1 rebuild -KBName "K8s-v1.35"

    # 查看状态
    .\k8s-build.ps1 info
#>

param(
    [Parameter(Position=0)]
    [ValidateSet("all", "update", "ingest", "post-db", "verify", "clean", "rebuild", "vacuum", "info")]
    [string]$Action = "info",

    # ── 入库参数 ──
    [string]$K8sRepoDir  = "data/k8s/website",
    [string]$K8sBranch   = "main",
    [string]$Lang        = "en",
    [string]$Categories  = "concepts tasks tutorials reference",
    [int]$MaxFiles       = 0,          # 0 = 不限
    [int]$SplitLevel     = 3,
    [int]$BatchSize      = 32,
    [int]$KBId           = 6,
    [string]$KBName      = "K8s-latest",
    [string]$KBDescription = "Kubernetes official documentation",
    [string]$ChromaDir   = "data/chroma_db"
)

$ErrorActionPreference = "Stop"

# ── 辅助函数 ──────────────────────────────────────────────

function Write-Step($msg) { Write-Host "`n[$msg]" -ForegroundColor Yellow }
function Write-Ok($msg)   { Write-Host $msg -ForegroundColor Green }
function Write-Err($msg)  { Write-Host $msg -ForegroundColor Red }

function Get-K8sVersion {
    if (Test-Path "$K8sRepoDir\.git") {
        $commit = (git -C $K8sRepoDir log --oneline -1) 2>$null
        $branch = (git -C $K8sRepoDir branch --show-current) 2>$null
        return "branch=$branch, commit=$commit"
    }
    return "not a git repo"
}

# ── 操作定义 ──────────────────────────────────────────────

function Do-Update {
    Write-Step "1/4 拉取 K8s 最新文档"
    if (-not (Test-Path "$K8sRepoDir\.git")) {
        Write-Err "  错误: $K8sRepoDir 不是 Git 仓库"
        Write-Host "  请先克隆: git clone https://github.com/kubernetes/website.git $K8sRepoDir"
        return
    }
    Push-Location $K8sRepoDir
    git fetch --all
    git checkout $K8sBranch
    git pull origin $K8sBranch
    Pop-Location
    Write-Ok "  已更新: $(Get-K8sVersion)"
}

function Do-Ingest {
    Write-Step "2/4 解析并入库"
    Write-Host "  参数: lang=$Lang categories=$Categories split=h$SplitLevel max=$MaxFiles"

    $args = @(
        "scripts\ingest_k8s.py",
        "--lang"
    ) + $Lang.Split(" ") + @(
        "--category"
    ) + $Categories.Split(" ") + @(
        "--max-files", $MaxFiles,
        "--split-level", $SplitLevel,
        "--kb-id", $KBId,
        "--kb-name", $KBName,
        "--kb-desc", $KBDescription,
        "--batch-size", $BatchSize,
        "--kb-public"
    )

    & python @args
    if ($LASTEXITCODE -ne 0) { Write-Err "  入库失败"; exit 1 }
}

function Do-PostDb {
    Write-Step "3/4 补建文档记录"
    python -c @"
import asyncio
from backend.db.session import SessionLocal
from backend.db.crud import list_documents, create_document, update_document_status
from backend.core.vector_store import create_vector_store
from backend.config.settings import VECTOR_STORE_CONFIG
from pathlib import Path
from collections import Counter

async def main():
    db = SessionLocal()
    old_docs = list_documents(db, $KBId)
    for d in old_docs: db.delete(d)
    db.commit()
    print(f'  Deleted {len(old_docs)} old records')

    vs = create_vector_store(VECTOR_STORE_CONFIG['provider'], VECTOR_STORE_CONFIG)
    coll = vs._get_client().get_collection('kb_$KBId')
    all_data = coll.get(include=['metadatas'])
    files = Counter()
    for m in all_data['metadatas']:
        fn = m.get('filename', '')
        if fn: files[fn] += 1

    content_root = Path('$($K8sRepoDir -replace '\\', '/')') / 'content'
    created = 0
    for filename, chunk_count in files.items():
        ft = filename.rsplit('.', 1)[-1] if '.' in filename else 'md'
        full_path = content_root / Path(filename)
        size = full_path.stat().st_size if full_path.exists() else 0
        doc = create_document(db, kb_id=$KBId, filename=filename, file_type=ft, file_size=size, file_path=str(full_path))
        update_document_status(db, doc.id, 'completed', chunk_count=chunk_count, progress=100)
        created += 1
    db.commit()
    print(f'  Created {created} document records')
    db.close()

asyncio.run(main())
"@
    if ($LASTEXITCODE -ne 0) { Write-Err "  补建记录失败"; exit 1 }
}

function Do-Verify {
    Write-Step "4/4 验证入库质量"
    python scripts\verify_k8s_quality.py --kb-id $KBId
}

function Do-Clean {
    Write-Step "清理 kb_$KBId"
    python -c @"
import chromadb
client = chromadb.PersistentClient(path='$ChromaDir')
collections = [c.name if hasattr(c, 'name') else str(c) for c in client.list_collections()]
name = 'kb_$KBId'
if name in collections:
    count = client.get_collection(name).count()
    client.delete_collection(name)
    print(f'  Deleted {name}: {count} chunks')
else:
    print(f'  {name} not found')
"@
}

function Do-Vacuum {
    Write-Step "压缩 ChromaDB"
    python -c @"
import sqlite3, os
db_path = '$ChromaDir/chroma.sqlite3'
before = os.path.getsize(db_path)
conn = sqlite3.connect(db_path)
conn.execute('VACUUM')
conn.close()
after = os.path.getsize(db_path)
print(f'  {before/1024/1024:.1f} MB -> {after/1024/1024:.1f} MB (freed {(before-after)/1024/1024:.1f} MB)')
"@
}

function Do-Info {
    Write-Host "`n当前配置:" -ForegroundColor Cyan
    Write-Host "  K8sRepoDir  = $K8sRepoDir"
    Write-Host "  K8sBranch   = $K8sBranch"
    Write-Host "  Lang        = $Lang"
    Write-Host "  Categories  = $Categories"
    Write-Host "  MaxFiles    = $MaxFiles (0=不限)"
    Write-Host "  SplitLevel  = $SplitLevel"
    Write-Host "  BatchSize   = $BatchSize"
    Write-Host "  KBId        = $KBId"
    Write-Host "  KBName      = $KBName"

    Write-Host "`nK8s 文档版本:" -ForegroundColor Cyan
    Write-Host "  $(Get-K8sVersion)"

    Write-Host "`nSQLite 知识库:" -ForegroundColor Cyan
    python scripts/k8s_info_helper.py sqlite

    Write-Host "`nChromaDB: 请运行 'python scripts/k8s_info_helper.py chromadb' 查看" -ForegroundColor Cyan
}

# ── 执行 ──────────────────────────────────────────────────

switch ($Action) {
    "all" {
        Do-Update
        Do-Ingest
        Do-PostDb
        Do-Verify
        Write-Host ""
        Write-Ok "========================================="
        Write-Ok " K8s 知识库构建完成: $KBName"
        Write-Ok "========================================="
    }
    "update"   { Do-Update }
    "ingest"   { Do-Ingest }
    "post-db"  { Do-PostDb }
    "verify"   { Do-Verify }
    "clean"    { Do-Clean }
    "vacuum"   { Do-Vacuum }
    "rebuild"  {
        Do-Clean
        Do-Ingest
        Do-PostDb
        Do-Verify
        Write-Ok "`n全量重建完成: $KBName"
    }
    "info"     { Do-Info }
}
