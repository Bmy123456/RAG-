"""
Kubernetes 官方文档结构化解析器。

将 data/k8s/website/content/ 下的原始 Markdown 转化为带丰富元数据的 Chunk，
供 RAG 系统的 ingestion 管线使用。

特性：
- 解析 YAML front matter 提取结构化元数据
- 清洗 Hugo shortcode 和特殊语法
- 按语义边界（标题层级）分块
- 每个 Chunk 携带完整上下文元数据（标题路径、文档类型、语言、标签等）
- 支持中英文双语
- 按标题层级构建 parent-child 关系（层级分块）

用法：
    from data_processing.k8s_parser import K8sMarkdownParser

    parser = K8sMarkdownParser("data/k8s/website/content")
    chunks = parser.parse_all(languages=["en", "zh-cn"])
    chunks = parser.parse_file("path/to/file.md")
"""

from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------

@dataclass
class K8sChunkMetadata:
    """K8s 文档 Chunk 的丰富元数据。"""

    # ── 文档级元数据（来自 front matter）──
    title: str = ""                     # 文档标题
    description: str = ""               # 文档描述
    content_type: str = ""              # concept / task / tutorial / reference / blog / glossary
    weight: int = 0                     # Hugo 排序权重
    reviewers: list[str] = field(default_factory=list)    # 审阅者
    approvers: list[str] = field(default_factory=list)     # 批准者
    tags: list[str] = field(default_factory=list)          # 标签
    aliases: list[str] = field(default_factory=list)       # 别名
    date: str = ""                      # 发布日期（博客）
    author: str = ""                    # 作者（博客）
    slug: str = ""                      # URL slug（博客）

    # ── 路径级元数据 ──
    language: str = "en"                # 语言代码
    doc_category: str = ""              # docs 子分类: concepts/tasks/tutorials/reference/setup/contribute
    filepath: str = ""                  # 相对路径（相对于 content/{lang}/）
    url_path: str = ""                  # 推算的 URL 路径

    # ── Chunk 级元数据 ──
    chunk_id: str = ""                  # 唯一 ID
    chunk_type: str = "child"           # parent / child / intro
    heading_path: str = ""              # 标题路径（如 "概念 > 架构 > cgroup v2 > Requirements"）
    heading_level: int = 0              # 当前块的标题层级
    section_title: str = ""             # 当前块的标题文本
    has_code_block: bool = False        # 是否包含代码块
    has_table: bool = False             # 是否包含表格
    code_languages: list[str] = field(default_factory=list)  # 代码块语言列表
    chunk_index: int = 0                # 在文档中的块序号
    total_chunks: int = 0               # 文档总块数

    def to_dict(self) -> dict:
        """转为 dict（用于 Chunk.metadata）。"""
        return {k: v for k, v in self.__dict__.items() if v is not None and v != "" and v != [] and v != 0 and v != False}


@dataclass
class K8sChunk:
    """解析后的 K8s 文档 Chunk。"""
    chunk_id: str
    text: str
    metadata: K8sChunkMetadata


# ---------------------------------------------------------------------------
# Hugo 清洗器
# ---------------------------------------------------------------------------

class HugoCleaner:
    """清洗 Hugo shortcode 和特殊语法，保留纯 Markdown 内容。"""

    # Hugo shortcode 模式
    # {{< shortcode param1 param2 >}}  或  {{% shortcode param1 param2 %}}
    _SHORTCODE_INLINE = re.compile(
        r"\{\{[<%]\s*([\w-]+)(.*?)\s*[>%]\}\}",
        re.DOTALL,
    )

    # {{< shortcode >}}...{{< /shortcode >}} 包围的块
    _SHORTCODE_BLOCK = re.compile(
        r"\{\{[<%]\s*([\w-]+)(.*?)\s*[>%]\}\}(.*?)\{\{[<%]\s*/\1\s*[>%]\}\}",
        re.DOTALL,
    )

    # Hugo 特殊标记
    _HUGO_MARKERS = re.compile(
        r"<!--\s*(overview|body|steps|whatsnext|options|synopsis|discussion|caution|warning|note|prerequisites)\s*-->",
        re.IGNORECASE,
    )

    # HTML 注释（保留内容，去掉注释标记）
    _HTML_COMMENT = re.compile(r"<!--(.*?)-->", re.DOTALL)

    # 自定义锚点标题: ## Title {#anchor}
    _ANCHOR_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*\{#[\w-]+\}\s*$", re.MULTILINE)

    # 多余空行
    _MULTI_BLANK = re.compile(r"\n{3,}")

    @classmethod
    def clean(cls, text: str) -> str:
        """清洗 Hugo 特有语法，保留纯 Markdown 内容。"""
        # 1. 处理包围型 shortcode（保留内部内容）
        text = cls._SHORTCODE_BLOCK.sub(r"\3", text)

        # 2. 处理引用外部文件的 shortcode（如 include、code_sample）
        text = re.sub(
            r"\{\{[<%]\s*(?:include|code_sample)\s+[^>]*[>%]\}\}",
            "",
            text,
        )

        # 3. 处理行内 shortcode：提取可读文本
        text = cls._process_inline_shortcodes(text)

        # 4. 处理 Hugo 段落标记（保留标记后的文本）
        text = cls._HUGO_MARKERS.sub("", text)

        # 5. 处理 HTML 注释（中文文档中英文原文的注释）
        text = cls._strip_html_comments(text)

        # 6. 处理自定义锚点标题
        text = cls._ANCHOR_HEADING.sub(r"\1 \2", text)

        # 7. 清理多余空行
        text = cls._MULTI_BLANK.sub("\n\n", text)

        return text.strip()

    @classmethod
    def _process_inline_shortcodes(cls, text: str) -> str:
        """处理行内 shortcode，提取可读文本。"""

        def _replace(m: re.Match) -> str:
            name = m.group(1)
            params = m.group(2).strip()

            # glossary_tooltip: 提取 text 参数
            if name == "glossary_tooltip":
                text_match = re.search(r'text="([^"]*)"', params)
                return text_match.group(1) if text_match else ""

            # feature-state: 提取版本和状态
            if name == "feature-state":
                version_match = re.search(r'for_k8s_version="([^"]*)"', params)
                state_match = re.search(r'state="([^"]*)"', params)
                parts = []
                if state_match:
                    parts.append(state_match.group(1).capitalize())
                if version_match:
                    parts.append(f"(v{version_match.group(1).lstrip('v')})")
                return " ".join(parts) if parts else ""

            # heading: 提取文本
            if name == "heading":
                text_match = re.search(r'"([^"]*)"', params)
                return text_match.group(1).capitalize() if text_match else ""

            # version-check
            if name == "version-check":
                return ""

            # tab / tab name=: 保留 tab 名称
            if name == "tab":
                name_match = re.search(r'name="([^"]*)"', params)
                return f"**{name_match.group(1)}:**" if name_match else ""

            # 其他 shortcode：尝试提取引号中的文本
            quoted = re.findall(r'"([^"]*)"', params)
            return " ".join(quoted) if quoted else ""

        return cls._SHORTCODE_INLINE.sub(_replace, text)

    @classmethod
    def _strip_html_comments(cls, text: str) -> str:
        """处理 HTML 注释。

        对于中文文档中包含英文原文的注释块（多行），直接删除整个注释。
        对于单行空注释标记（如 <!-- overview -->），已经在 _HUGO_MARKERS 中处理。
        """
        def _replace(m: re.Match) -> str:
            content = m.group(1).strip()
            # 如果注释内容很短（小于 50 字符），可能是标记，删除
            # 如果注释内容很长（中文文档中的英文原文），也删除
            return ""

        return cls._HTML_COMMENT.sub(_replace, text)


# ---------------------------------------------------------------------------
# YAML Front Matter 解析
# ---------------------------------------------------------------------------

def parse_front_matter(text: str) -> tuple[dict, str]:
    """解析 YAML front matter，返回 (metadata_dict, body_text)。"""
    if not text.startswith("---"):
        return {}, text

    # 找到第二个 ---
    end_idx = text.find("---", 3)
    if end_idx == -1:
        return {}, text

    yaml_str = text[3:end_idx].strip()
    body = text[end_idx + 3:].strip()

    # 手动解析 YAML（避免引入 PyYAML 依赖）
    metadata = _simple_yaml_parse(yaml_str)
    return metadata, body


def _simple_yaml_parse(yaml_str: str) -> dict:
    """简单 YAML 解析（处理 K8s 文档中常见的 front matter 格式）。

    支持：
    - key: value
    - key: >\n  multi-line text
    - key: |\n  multi-line text
    - key:\n- item1\n- item2  (列表)
    - 嵌套 key:\n  subkey: value
    """
    result: dict[str, Any] = {}
    lines = yaml_str.split("\n")
    i = 0
    current_key = None
    current_list: list[str] = []
    multiline_buf: list[str] = []
    multiline_mode = None  # '>' 或 '|'

    while i < len(lines):
        line = lines[i]

        # 检查是否是列表项（以 - 开头，且当前有 key）
        if line.strip().startswith("- ") and current_key and multiline_mode is None:
            item = line.strip()[2:].strip().strip('"').strip("'")
            if current_key not in result:
                result[current_key] = []
            result[current_key].append(item)
            i += 1
            continue

        # 检查是否是 key: value 行
        colon_idx = line.find(":")
        if colon_idx > 0 and not line.startswith(" ") and not line.startswith("\t"):
            # 保存之前的多行缓冲
            if multiline_mode and current_key:
                result[current_key] = "\n".join(multiline_buf).strip()
                multiline_buf = []
                multiline_mode = None

            key = line[:colon_idx].strip()
            value = line[colon_idx + 1:].strip()

            # 检查多行标记
            if value in (">", "|"):
                multiline_mode = value
                current_key = key
                multiline_buf = []
            elif value:
                # 单行值
                value = value.strip('"').strip("'")
                # 处理布尔值
                if value.lower() in ("true", "yes"):
                    value = True
                elif value.lower() in ("false", "no"):
                    value = False
                # 处理数字
                elif value.isdigit():
                    value = int(value)
                result[key] = value
                current_key = key
            else:
                # key: 后面可能是列表或多行
                current_key = key
        elif multiline_mode and current_key:
            # 多行内容
            multiline_buf.append(line)

        i += 1

    # 保存最后的多行缓冲
    if multiline_mode and current_key and multiline_buf:
        result[current_key] = "\n".join(multiline_buf).strip()

    return result


# ---------------------------------------------------------------------------
# Markdown 分块器
# ---------------------------------------------------------------------------

@dataclass
class _Section:
    """Markdown 文档的一个语义段落。"""
    level: int              # 标题层级（0 = front matter 前的文本）
    title: str              # 标题文本
    heading_path: str       # 完整标题路径
    content: str            # 段落内容（含子标题）
    parent_titles: list[str]  # 父标题列表
    chunk_type: str = "child"   # parent / child / intro


def split_hierarchical(body: str, parent_level: int = 2, child_level: int = 3,
                        max_parent_tokens: int = 2048, max_child_tokens: int = 512) -> list[_Section]:
    """层级分块：parent (h2) + child (h3)，超长块用固定大小兜底。

    返回的 _Section 列表中：
    - chunk_type="parent": h2 级大块（含所有子节全文）
    - chunk_type="child":  h3 级小块（仅当前子节）
    - chunk_type="intro":  h2 前的介绍文本

    参数:
        body:            Markdown 正文
        parent_level:    父级标题层级（默认 h2）
        child_level:     子级标题层级（默认 h3）
        max_parent_tokens: parent 块最大 token 数（超长则拆分）
        max_child_tokens:  child 块最大 token 数（超长则用固定大小兜底）
    """
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")

    def _count_tokens(text: str) -> int:
        return len(enc.encode(text))

    def _split_oversized(text: str, max_tokens: int) -> list[str]:
        """固定大小兜底拆分。"""
        tokens = enc.encode(text)
        if len(tokens) <= max_tokens:
            return [text]
        chunks = []
        overlap = 64
        start = 0
        while start < len(tokens):
            end = min(start + max_tokens, len(tokens))
            chunk_tokens = tokens[start:end]
            chunks.append(enc.decode(chunk_tokens))
            start = end - overlap if end < len(tokens) else end
        return chunks

    lines = body.split("\n")
    heading_pattern = re.compile(r"^(#{1,6})\s+(.+)$")

    # 第一遍：收集所有标题及其位置
    headings = []
    for i, line in enumerate(lines):
        m = heading_pattern.match(line)
        if m:
            headings.append((i, len(m.group(1)), m.group(2).strip()))

    # 检测文档中实际存在的标题层级
    levels_present = set(h[1] for h in headings)
    if parent_level not in levels_present:
        parent_level = min(levels_present) if levels_present else 0
    if child_level not in levels_present or child_level <= parent_level:
        child_level = parent_level + 1 if parent_level < 6 else parent_level

    sections: list[_Section] = []
    parent_stack: list[tuple[int, str]] = []

    # 当前 parent 块的累积内容
    current_parent_lines: list[str] = []
    current_parent_title = ""
    current_parent_start = 0

    # 当前 child 块
    current_child_lines: list[str] = []
    current_child_title = ""

    def _flush_child():
        """保存当前 child 块。"""
        if not current_child_lines:
            return
        content = "\n".join(current_child_lines).strip()
        if not content:
            return

        path_parts = [t for _, t in parent_stack]
        heading_path = " > ".join(path_parts) if path_parts else ""

        # 超长 child 用固定大小兜底
        if _count_tokens(content) > max_child_tokens:
            for j, sub_text in enumerate(_split_oversized(content, max_child_tokens)):
                sections.append(_Section(
                    level=child_level,
                    title=current_child_title,
                    heading_path=heading_path,
                    content=sub_text,
                    parent_titles=[t for _, t in parent_stack],
                    chunk_type="child",
                ))
        else:
            sections.append(_Section(
                level=child_level,
                title=current_child_title,
                heading_path=heading_path,
                content=content,
                parent_titles=[t for _, t in parent_stack],
                chunk_type="child",
            ))

    def _flush_parent():
        """保存当前 parent 块。"""
        _flush_child()
        if not current_parent_lines:
            return
        content = "\n".join(current_parent_lines).strip()
        if not content:
            return

        path_parts = [t for _, t in parent_stack[:-1]] if parent_stack else []
        heading_path = " > ".join(path_parts) if path_parts else ""

        # 超长 parent 用固定大小兜底
        if _count_tokens(content) > max_parent_tokens:
            for j, sub_text in enumerate(_split_oversized(content, max_parent_tokens)):
                sections.append(_Section(
                    level=parent_level,
                    title=current_parent_title,
                    heading_path=heading_path,
                    content=sub_text,
                    parent_titles=[t for _, t in parent_stack[:-1]] if parent_stack else [],
                    chunk_type="parent",
                ))
        else:
            sections.append(_Section(
                level=parent_level,
                title=current_parent_title,
                heading_path=heading_path,
                content=content,
                parent_titles=[t for _, t in parent_stack[:-1]] if parent_stack else [],
                chunk_type="parent",
            ))

    # 遍历所有行
    intro_lines: list[str] = []
    in_parent = False

    for i, line in enumerate(lines):
        m = heading_pattern.match(line)
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()

            # 更新父标题栈
            while parent_stack and parent_stack[-1][0] >= level:
                parent_stack.pop()

            if level == parent_level:
                # 遇到新的 parent 标题
                _flush_parent()
                parent_stack.append((level, title))
                current_parent_lines = [line]
                current_parent_title = title
                current_parent_start = i
                current_child_lines = []
                current_child_title = ""
                in_parent = True

                # 保存 intro（h2 前的内容）
                if not sections and intro_lines:
                    intro_content = "\n".join(intro_lines).strip()
                    if intro_content:
                        sections.append(_Section(
                            level=0,
                            title="",
                            heading_path="",
                            content=intro_content,
                            parent_titles=[],
                            chunk_type="intro",
                        ))
                    intro_lines = []

            elif level == child_level and in_parent:
                # 遇到新的 child 标题
                _flush_child()
                parent_stack.append((level, title))
                current_child_lines = [line]
                current_child_title = title

            else:
                # 其他层级的标题或普通文本
                if in_parent:
                    current_parent_lines.append(line)
                    current_child_lines.append(line)
                else:
                    intro_lines.append(line)
        else:
            if in_parent:
                current_parent_lines.append(line)
                current_child_lines.append(line)
            else:
                intro_lines.append(line)

    # 保存最后的块
    _flush_parent()

    # 保存 intro（如果整个文档没有 h2 标题）
    if not in_parent and intro_lines:
        intro_content = "\n".join(intro_lines).strip()
        if intro_content:
            sections.append(_Section(
                level=0,
                title="",
                heading_path="",
                content=intro_content,
                parent_titles=[],
                chunk_type="intro",
            ))

    return sections


def inject_heading_context(sections: list[_Section]) -> list[_Section]:
    """为每个 chunk 注入标题上下文（策略 3）。

    将 heading_path 作为前缀注入到 content 中，使 embedding 时包含语义上下文。
    仅对 child 块注入，parent 块和 intro 块保持不变。
    """
    result = []
    for s in sections:
        if s.chunk_type == "child" and s.heading_path:
            # 注入标题路径前缀
            prefix = f"{s.heading_path}\n"
            new_content = prefix + s.content.lstrip()
            result.append(_Section(
                level=s.level,
                title=s.title,
                heading_path=s.heading_path,
                content=new_content,
                parent_titles=s.parent_titles,
                chunk_type=s.chunk_type,
            ))
        else:
            result.append(s)
    return result


# ---------------------------------------------------------------------------
# 内容增强：缩写展开
# ---------------------------------------------------------------------------

# K8s 常见缩写表
K8S_ABBREVIATIONS: dict[str, str] = {
    # 核心资源
    "Pod": "Pod（容器组，K8s 最小可部署单元）",
    "Svc": "Service（服务，提供网络访问抽象）",
    "PVC": "PersistentVolumeClaim（持久卷声明）",
    "PV": "PersistentVolume（持久卷）",
    "SC": "StorageClass（存储类）",
    "CM": "ConfigMap（配置映射）",
    "Secret": "Secret（敏感信息存储）",
    "NS": "Namespace（命名空间）",
    "SA": "ServiceAccount（服务账户）",
    "EP": "Endpoint（端点）",
    "RS": "ReplicaSet（副本集）",
    "DS": "DaemonSet（守护进程集）",
    "STS": "StatefulSet（有状态副本集）",
    "DP": "Deployment（部署）",
    "CJ": "CronJob（定时任务）",
    "HPA": "HorizontalPodAutoscaler（水平自动伸缩器）",
    "PDB": "PodDisruptionBudget（Pod 干扰预算）",
    "RBAC": "Role-Based Access Control（基于角色的访问控制）",
    "CRD": "CustomResourceDefinition（自定义资源定义）",
    "CR": "Custom Resource（自定义资源）",
    "API": "Application Programming Interface（应用程序编程接口）",
    # 控制面组件
    "API Server": "kube-apiserver（API 服务器，集群入口）",
    "etcd": "etcd（分布式键值存储，保存集群状态）",
    "CM": "kube-controller-manager（控制器管理器）",
    "Scheduler": "kube-scheduler（调度器，决定 Pod 运行在哪个节点）",
    "Kubelet": "kubelet（节点代理，管理 Pod 生命周期）",
    "K-proxy": "kube-proxy（网络代理，实现 Service 负载均衡）",
    # 网络
    "CNI": "Container Network Interface（容器网络接口）",
    "DNS": "Domain Name System（域名系统）",
    "Ingress": "Ingress（入口，管理外部对集群服务的 HTTP/HTTPS 访问）",
    "LB": "LoadBalancer（负载均衡器）",
    "NP": "NetworkPolicy（网络策略）",
    # 存储
    "CSI": "Container Storage Interface（容器存储接口）",
    "EBS": "Elastic Block Store（弹性块存储）",
    # 配置
    "OOM": "Out of Memory（内存溢出）",
    "QoS": "Quality of Service（服务质量）",
    "SLA": "Service Level Agreement（服务级别协议）",
    "TLS": "Transport Layer Security（传输层安全）",
    "mTLS": "mutual TLS（双向 TLS 认证）",
    "OIDC": "OpenID Connect（开放身份认证）",
    "Webhook": "Webhook（HTTP 回调，用于准入控制等）",
    "Mutating": "Mutating（变更型，可修改请求对象）",
    "Validating": "Validating（验证型，只能接受或拒绝请求）",
    # 部署
    "CI/CD": "Continuous Integration/Continuous Delivery（持续集成/持续交付）",
    "GitOps": "GitOps（以 Git 仓库为单一事实来源的运维模式）",
    "Canary": "Canary Release（金丝雀发布，逐步灰度）",
    "Blue-Green": "Blue-Green Deployment（蓝绿部署）",
    "Rolling Update": "Rolling Update（滚动更新）",
}


def expand_abbreviations(text: str) -> str:
    """展开 K8s 常见缩写。

    在文本中首次出现缩写时，展开为完整说明。
    仅处理独立出现的缩写（避免误匹配）。
    """
    if not text:
        return text

    expanded = text
    for abbr, full in K8S_ABBREVIATIONS.items():
        # 仅匹配独立出现的缩写（避免嵌套展开）
        # 使用 word boundary，但对包含特殊字符的缩写做转义
        escaped = re.escape(abbr)
        pattern = r'(?<!\w)' + escaped + r'(?!\w)'
        # 仅首次出现时展开
        match = re.search(pattern, expanded)
        if match:
            expanded = expanded[:match.start()] + full + expanded[match.end():]

    return expanded


# ---------------------------------------------------------------------------
# 内容增强：相对链接解析为绝对标题
# ---------------------------------------------------------------------------

def resolve_relative_links(text: str, k8s_content_root: str | Path | None = None) -> str:
    """将 K8s 文档中的相对链接解析为绝对标题。

    将 [链接文本](/docs/concepts/architecture/nodes/) 转换为
    [链接文本（Kubernetes > 概念 > 架构 > 节点）](完整 URL)

    参数:
        text:             Markdown 文本
        k8s_content_root: K8s 内容根目录，用于读取目标文件标题
    """
    if not text:
        return text

    if k8s_content_root is None:
        k8s_content_root = Path(__file__).parent.parent / "data" / "k8s" / "website" / "content"
    content_root = Path(k8s_content_root)

    # 匹配 Markdown 链接：[text](/docs/...) 或 [text](docs/...)
    link_pattern = re.compile(r'\[([^\]]+)\]\((/docs/[^)]+|docs/[^)]+)\)')

    def _resolve_link(m: re.Match) -> str:
        link_text = m.group(1)
        link_path = m.group(2)

        # 尝试多种路径格式
        clean_path = link_path.strip("/")
        candidates = []

        if clean_path.endswith(".md"):
            candidates.append(clean_path)
        else:
            # 尝试 目录/_index.md 和 直接.md 两种
            candidates.append(clean_path + "/_index.md")
            candidates.append(clean_path + ".md")

        target_title = None
        for candidate in candidates:
            target_title = _get_file_title(content_root / "en" / candidate)
            if target_title:
                break

        if target_title and target_title != link_text:
            return f"[{link_text}（{target_title}）]({link_path})"
        return m.group(0)

    return link_pattern.sub(_resolve_link, text)


def _get_file_title(file_path: Path) -> str | None:
    """从 Markdown 文件的 front matter 中读取 title。"""
    try:
        if not file_path.exists():
            return None
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        if not content.startswith("---"):
            return None
        end_idx = content.find("---", 3)
        if end_idx == -1:
            return None
        yaml_str = content[3:end_idx].strip()
        # 简单提取 title
        for line in yaml_str.split("\n"):
            if line.strip().startswith("title:"):
                title = line.split(":", 1)[1].strip().strip('"').strip("'")
                return title
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# 内容增强：LLM 生成 QA 对（Task 文档专用）
# ---------------------------------------------------------------------------

async def generate_qa_pairs(text: str, title: str, num_pairs: int = 3) -> list[dict[str, str]]:
    """用 LLM 为 Task 文档生成 QA 对。

    参数:
        text:      文档文本
        title:     文档标题
        num_pairs: 生成 QA 对数量（3-5）

    返回:
        [{"question": "...", "answer": "..."}, ...]
    """
    try:
        import json as _json
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import SystemMessage, HumanMessage
        from backend.config.settings import LLM_CONFIG

        llm = ChatOpenAI(
            model=LLM_CONFIG.get("model", "mimo-chat"),
            api_key=LLM_CONFIG.get("api_key", ""),
            base_url=LLM_CONFIG.get("base_url", ""),
            temperature=0.3,
            max_tokens=1024,
        )

        prompt = f"""根据以下 Task 文档生成 {num_pairs} 个 QA 对。JSON 数组格式。

文档标题：{title}
文档内容：
{text[:3000]}

输出格式：[{{"question": "...", "answer": "..."}}]"""

        response = await llm.ainvoke([
            SystemMessage(content="只输出 JSON 数组，不要输出其他内容。"),
            HumanMessage(content=prompt),
        ])

        # 处理 response.content 可能是 str 或 list 的情况
        raw_content = response.content
        if isinstance(raw_content, list):
            # list 类型：提取文本拼接
            parts = []
            for item in raw_content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(item.get("text", str(item)))
            content = "".join(parts).strip()
        else:
            content = str(raw_content).strip()

        # 尝试直接解析
        try:
            qa_pairs = _json.loads(content)
            if isinstance(qa_pairs, list):
                return qa_pairs[:num_pairs]
        except _json.JSONDecodeError:
            pass

        # 提取 JSON 部分（处理 LLM 可能添加的额外文本）
        json_match = re.search(r'\[[\s\S]*\]', content)
        if json_match:
            try:
                qa_pairs = _json.loads(json_match.group())
                if isinstance(qa_pairs, list):
                    return qa_pairs[:num_pairs]
            except _json.JSONDecodeError:
                pass

    except Exception as e:
        import sys
        print(f"[generate_qa_pairs] Error: {e}", file=sys.stderr)

    return []


def split_by_headings(body: str, split_level: int = 2) -> list[_Section]:
    """按标题层级将 Markdown body 拆分为语义段落。

    参数:
        body:        Markdown 正文（不含 front matter）
        split_level: 分割标题层级（2=按 ## 分，3=按 ### 分）

    规则：
    - 每个 split_level 级标题开始一个新段落
    - 更低层级的标题保留在同一段落内
    - split_level 之前的内容作为独立段落
    - 如果整个文档没有该层级标题，则回退到更低层级
    - 如果没有任何标题，整个文档作为一个段落
    """
    lines = body.split("\n")
    sections: list[_Section] = []
    current_lines: list[str] = []
    current_title = ""
    current_level = 0
    parent_stack: list[tuple[int, str]] = []  # (level, title)

    # 检测使用的最低标题层级
    heading_pattern = re.compile(r"^(#{1,6})\s+(.+)$")
    min_heading_level = 7
    for line in lines:
        m = heading_pattern.match(line)
        if m:
            min_heading_level = min(min_heading_level, len(m.group(1)))

    # 如果没有标题，整个文档作为一个段落
    if min_heading_level > 6:
        return [_Section(
            level=0,
            title="",
            heading_path="",
            content=body.strip(),
            parent_titles=[],
        )]

    # 分割层级：优先使用用户指定的层级
    # 仅当文档中没有该层级标题时，才回退到文档最低标题层级
    has_split_level = any(len(m.group(1)) == split_level for m in (heading_pattern.match(l) for l in lines) if m)
    if not has_split_level:
        split_level = min_heading_level

    for line in lines:
        m = heading_pattern.match(line)
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()

            # 更新父标题栈
            while parent_stack and parent_stack[-1][0] >= level:
                parent_stack.pop()

            if level <= split_level:
                # 保存当前段落
                if current_lines:
                    sections.append(_Section(
                        level=current_level,
                        title=current_title,
                        heading_path=" > ".join(t for _, t in parent_stack[:-1]) if len(parent_stack) > 1 else "",
                        content="\n".join(current_lines).strip(),
                        parent_titles=[t for _, t in parent_stack[:-1]],
                    ))
                current_lines = [line]
                current_title = title
                current_level = level
                parent_stack.append((level, title))
            else:
                current_lines.append(line)
                parent_stack.append((level, title))
                # 立即弹出（不作为分割点）
                parent_stack.pop()
        else:
            current_lines.append(line)

    # 保存最后一个段落
    if current_lines:
        sections.append(_Section(
            level=current_level,
            title=current_title,
            heading_path=" > ".join(t for _, t in parent_stack) if parent_stack else "",
            content="\n".join(current_lines).strip(),
            parent_titles=[t for _, t in parent_stack],
        ))

    return sections


# ---------------------------------------------------------------------------
# 主解析器
# ---------------------------------------------------------------------------

class K8sMarkdownParser:
    """Kubernetes Markdown 文档结构化解析器。"""

    # 文档类型 → 目录映射
    _DOC_CATEGORIES = {
        "concepts": "概念",
        "tasks": "任务",
        "tutorials": "教程",
        "reference": "参考",
        "setup": "安装",
        "contribute": "贡献",
        "blog": "博客",
        "case-studies": "案例研究",
        "community": "社区",
        "releases": "发布",
        "training": "培训",
    }

    # 忽略的目录
    _IGNORE_DIRS = {
        "_common-resources",
        "includes",
        "partners",
        "images",
    }

    # 忽略的文件
    _IGNORE_FILES = {
        "_index.md",
    }

    def __init__(self, content_root: str | Path | None = None):
        """
        参数:
            content_root: k8s 内容根目录，默认 data/k8s/website/content
        """
        if content_root is None:
            content_root = Path(__file__).parent.parent / "data" / "k8s" / "website" / "content"
        self._root = Path(content_root)

    # ── 公开方法 ──────────────────────────────────────────

    def parse_file(self, file_path: str | Path, split_level: int = 2) -> list[K8sChunk]:
        """解析单个 Markdown 文件，返回 Chunk 列表。"""
        file_path = Path(file_path)
        if not file_path.exists() or not file_path.suffix == ".md":
            return []

        try:
            text = file_path.read_text(encoding="utf-8")
        except Exception:
            return []

        return self._parse_text(text, str(file_path), split_level=split_level)

    def parse_all(
        self,
        languages: list[str] | None = None,
        categories: list[str] | None = None,
        max_files: int | None = None,
        split_level: int = 2,
    ) -> list[K8sChunk]:
        """解析所有文档。

        参数:
            languages:    语言列表，默认 ["en"]。设为 None 解析所有语言
            categories:   文档类别列表，默认 ["concepts", "tasks", "tutorials", "reference"]
            max_files:    最大文件数（用于调试）
            split_level:  分割标题层级（2=按 ## 分，3=按 ### 分）
        """
        if languages is None:
            languages = [d.name for d in self._root.iterdir() if d.is_dir() and not d.name.startswith(".")]
        if categories is None:
            categories = ["concepts", "tasks", "tutorials", "reference"]

        all_chunks: list[K8sChunk] = []
        file_count = 0

        for lang in languages:
            lang_dir = self._root / lang
            if not lang_dir.exists():
                continue

            for md_file in self._walk_markdown(lang_dir, categories):
                if max_files and file_count >= max_files:
                    return all_chunks

                chunks = self._parse_text(md_file.read_text(encoding="utf-8"), str(md_file), split_level=split_level)
                all_chunks.extend(chunks)
                file_count += 1

        return all_chunks

    def parse_directory(
        self,
        directory: str | Path,
        languages: list[str] | None = None,
    ) -> list[K8sChunk]:
        """解析指定目录下的所有 Markdown 文件。"""
        directory = Path(directory)
        if not directory.exists():
            return []

        all_chunks: list[K8sChunk] = []
        for md_file in self._walk_markdown(directory):
            chunks = self._parse_text(md_file.read_text(encoding="utf-8"), str(md_file))
            all_chunks.extend(chunks)

        return all_chunks

    # ── 内部方法 ──────────────────────────────────────────

    def _parse_text(self, text: str, file_path: str, split_level: int = 3) -> list[K8sChunk]:
        """解析单个文件的文本内容。

        策略：
        1. 层级分块：parent (h2) + child (h3)
        2. 上下文注入：为 child 块注入标题路径前缀
        3. 固定大小兜底：超长块用 token 数限制拆分
        4. 内容增强：缩写展开、相对链接解析
        5. QA 生成：Task 文档自动生成 QA 对
        """
        # 1. 解析 front matter
        fm, body = parse_front_matter(text)

        # 2. 清洗 Hugo 语法
        cleaned_body = HugoCleaner.clean(body)

        if not cleaned_body.strip():
            return []

        # 3. 提取路径级元数据
        lang, doc_category, rel_path, url_path = self._extract_path_info(file_path)

        # 4. 层级分块（parent h2 + child h3）
        sections = split_hierarchical(
            cleaned_body,
            parent_level=2,
            child_level=split_level,
            max_parent_tokens=2048,
            max_child_tokens=512,
        )

        if not sections:
            return []

        # 5. 上下文注入（为 child 块注入标题路径）
        sections = inject_heading_context(sections)

        # 6. 内容增强：缩写展开 + 相对链接解析
        for s in sections:
            s.content = expand_abbreviations(s.content)
            s.content = resolve_relative_links(s.content, self._root)

        # 7. 构建 Chunk 列表
        chunks: list[K8sChunk] = []
        total = len(sections)

        for i, section in enumerate(sections):
            if not section.content.strip():
                continue

            chunk_id = str(uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"k8s:{rel_path}:{i}:{section.title}"
            ))

            # 构建标题路径
            heading_path_parts = section.parent_titles.copy()
            if section.title:
                heading_path_parts.append(section.title)
            heading_path = " > ".join(heading_path_parts) if heading_path_parts else ""

            # 检测代码块和表格
            has_code = "```" in section.content
            code_langs = list(set(re.findall(r"```(\w+)", section.content)))
            has_table = "|" in section.content and re.search(r"\|.*\|.*\|", section.content) is not None

            # 构建元数据
            metadata = K8sChunkMetadata(
                # 文档级
                title=fm.get("title", ""),
                description=self._extract_description(fm),
                content_type=fm.get("content_type", ""),
                weight=fm.get("weight", 0),
                reviewers=self._ensure_list(fm.get("reviewers", [])),
                approvers=self._ensure_list(fm.get("approvers", [])),
                tags=self._ensure_list(fm.get("tags", [])),
                aliases=self._ensure_list(fm.get("aliases", [])),
                date=str(fm.get("date", "")),
                author=self._extract_author(fm),
                slug=fm.get("slug", ""),
                # 路径级
                language=lang,
                doc_category=doc_category,
                filepath=rel_path,
                url_path=url_path,
                # Chunk 级
                chunk_id=chunk_id,
                chunk_type=section.chunk_type,
                heading_path=heading_path,
                heading_level=section.level,
                section_title=section.title,
                has_code_block=has_code,
                has_table=has_table,
                code_languages=code_langs,
                chunk_index=i,
                total_chunks=total,
            )

            chunks.append(K8sChunk(
                chunk_id=chunk_id,
                text=section.content,
                metadata=metadata,
            ))

        return chunks

    async def enrich_with_qa(
        self,
        chunks: list[K8sChunk],
        content_type: str = "task",
        num_pairs: int = 3,
    ) -> list[K8sChunk]:
        """为指定类型的文档生成 QA 对并追加为新 Chunk。

        仅对 content_type 匹配的文档生效。QA 对作为独立 Chunk 追加，
        chunk_type="qa"，不干扰原有分块。

        参数:
            chunks:       已解析的 Chunk 列表
            content_type: 目标文档类型（默认 "task"）
            num_pairs:    每个文档生成的 QA 对数量

        返回:
            追加了 QA Chunk 的完整列表
        """
        # 按文件分组
        files: dict[str, list[K8sChunk]] = {}
        for c in chunks:
            key = c.metadata.filepath
            if key not in files:
                files[key] = []
            files[key].append(c)

        result = list(chunks)
        qa_count = 0

        for filepath, file_chunks in files.items():
            # 检查文档类型
            if not file_chunks:
                continue
            meta = file_chunks[0].metadata
            if meta.content_type != content_type:
                continue

            # 合并文档全文（用于生成 QA）
            full_text = "\n\n".join(c.text for c in file_chunks[:5])  # 取前 5 块避免过长
            title = meta.title or meta.section_title or filepath

            # 调用 LLM 生成 QA 对
            qa_pairs = await generate_qa_pairs(full_text, title, num_pairs)

            for qa in qa_pairs:
                question = qa.get("question", "")
                answer = qa.get("answer", "")
                if not question or not answer:
                    continue

                # 构建 QA Chunk
                qa_text = f"问：{question}\n答：{answer}"
                qa_id = str(uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"k8s:{filepath}:qa:{qa_count}"
                ))

                qa_meta = K8sChunkMetadata(
                    title=meta.title,
                    description=f"QA pair generated from {meta.title}",
                    content_type="qa",
                    language=meta.language,
                    doc_category=meta.doc_category,
                    filepath=meta.filepath,
                    url_path=meta.url_path,
                    chunk_id=qa_id,
                    chunk_type="qa",
                    heading_path=f"QA > {question[:30]}",
                    heading_level=0,
                    section_title=question,
                    chunk_index=len(file_chunks) + qa_count,
                    total_chunks=len(file_chunks) + num_pairs,
                )

                result.append(K8sChunk(
                    chunk_id=qa_id,
                    text=qa_text,
                    metadata=qa_meta,
                ))
                qa_count += 1

        return result

    def _extract_path_info(self, file_path: str) -> tuple[str, str, str, str]:
        """从文件路径提取语言、文档类别、相对路径、URL 路径。"""
        p = Path(file_path).resolve()
        root = self._root.resolve()
        try:
            rel = p.relative_to(root)
        except ValueError:
            # 如果无法计算相对路径，使用原始路径
            rel = Path(file_path)

        parts = rel.parts
        lang = parts[0] if len(parts) > 0 else "en"
        doc_category = ""
        rel_path = str(rel)
        url_path = ""

        # 识别文档类别
        if len(parts) >= 3 and parts[1] == "docs":
            candidate = parts[2] if len(parts) > 2 else ""
            # 排除文件名（如 test.md），只取目录名作为类别
            if candidate and not candidate.endswith(".md"):
                doc_category = candidate

        # 构建 URL 路径（去掉 .md 后缀，index 文件用目录名）
        url_path = "/" + rel_path
        if url_path.endswith("/_index.md"):
            url_path = url_path[:-len("/_index.md")]
        elif url_path.endswith(".md"):
            url_path = url_path[:-len(".md")]

        return lang, doc_category, rel_path, url_path

    def _walk_markdown(self, directory: Path, categories: list[str] | None = None) -> list[Path]:
        """遍历目录下的所有 Markdown 文件。"""
        results: list[Path] = []
        for root, dirs, files in os.walk(directory):
            root_path = Path(root)

            # 跳过忽略的目录
            dirs[:] = [d for d in dirs if d not in self._IGNORE_DIRS and not d.startswith(".")]

            # 如果指定了类别，只扫描 docs/{category} 目录
            if categories:
                try:
                    rel = root_path.relative_to(directory)
                except ValueError:
                    continue
                parts = rel.parts
                # 目录层级：{lang}/docs/{category}/...
                # 当在 {lang}/ 层级时，只保留 docs 目录
                if len(parts) == 1 and parts[0] != "docs":
                    dirs.clear()
                    continue
                # 当在 {lang}/docs/ 层级时，只保留指定类别
                if len(parts) == 2 and parts[0] == "docs" and parts[1] not in categories:
                    dirs.clear()
                    continue
                # 当在 {lang}/docs/{not_category}/ 层级时，跳过
                if len(parts) >= 2 and parts[0] == "docs" and parts[1] not in categories:
                    dirs.clear()
                    continue

            for f in files:
                if f.endswith(".md") and f not in self._IGNORE_FILES:
                    results.append(root_path / f)

        return results

    @staticmethod
    def _extract_description(fm: dict) -> str:
        """从 front matter 提取描述。"""
        desc = fm.get("description", "")
        if isinstance(desc, str):
            return desc.strip()
        return str(desc).strip() if desc else ""

    @staticmethod
    def _extract_author(fm: dict) -> str:
        """从 front matter 提取作者。"""
        author = fm.get("author", "")
        if isinstance(author, str):
            return author.strip()
        # 有时 author 是嵌套结构
        if isinstance(author, dict):
            return author.get("name", str(author))
        return str(author).strip() if author else ""

    @staticmethod
    def _ensure_list(value) -> list[str]:
        """确保值为字符串列表。"""
        if isinstance(value, list):
            return [str(v).strip() for v in value if v]
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        return []


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------

def parse_k8s_docs(
    content_root: str | Path | None = None,
    languages: list[str] | None = None,
    categories: list[str] | None = None,
    max_files: int | None = None,
) -> list[K8sChunk]:
    """解析 K8s 文档的便捷函数。

    参数:
        content_root: 内容根目录
        languages:    语言列表，默认 ["en"]
        categories:   文档类别，默认 ["concepts", "tasks", "tutorials", "reference"]
        max_files:    最大文件数（调试用）

    返回:
        K8sChunk 列表
    """
    parser = K8sMarkdownParser(content_root)
    return parser.parse_all(languages=languages, categories=categories, max_files=max_files)


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# JSONL 标准化导出
# ---------------------------------------------------------------------------

@dataclass
class ChunkOutputSchema:
    """JSONL 输出标准 Schema。

    每行格式：
    {
        "id": "chunk-uuid",
        "text": "chunk 文本内容",
        "metadata": {
            "source": "k8s",
            "version": "v1.34",
            "component": "concepts/architecture/nodes",
            "doc_type": "concept",
            "title": "Nodes",
            "parent_section": "Architecture > Nodes",
            "code_languages": ["yaml", "shell"],
            "line_range": [1, 45]
        }
    }
    """
    id: str
    text: str
    metadata: dict


# K8s 文档 URL 前缀
_K8S_DOCS_BASE_URL = "https://kubernetes.io/docs"


def _extract_component(filepath: str) -> str:
    """从文件路径提取组件路径。

    例: "en/docs/concepts/architecture/nodes.md" → "concepts/architecture/nodes"
    """
    parts = Path(filepath).parts
    # 找到 docs/ 后面的部分
    try:
        docs_idx = parts.index("docs")
        component_parts = parts[docs_idx + 1:]
        # 去掉文件名后缀
        if component_parts:
            last = component_parts[-1]
            if last.endswith(".md"):
                last = last[:-3]
            if last == "_index":
                last = ""
            component_parts = component_parts[:-1] + (last,) if last else component_parts[:-1]
        return "/".join(component_parts)
    except (ValueError, IndexError):
        return filepath


def _estimate_line_range(text: str) -> tuple[int, int]:
    """估算文本在原文中的行范围（基于文本长度估算）。"""
    lines = text.count("\n") + 1
    return (1, lines)


def chunk_to_output_schema(chunk: K8sChunk, version: str = "v1.34") -> ChunkOutputSchema:
    """将 K8sChunk 转换为标准输出格式。

    参数:
        chunk:   K8sChunk 对象
        version: K8s 版本号

    返回:
        ChunkOutputSchema 实例
    """
    meta = chunk.metadata
    component = _extract_component(meta.filepath)
    line_start, line_end = _estimate_line_range(chunk.text)

    # 构建 parent_section
    parent_section = meta.heading_path or ""
    if not parent_section and meta.section_title:
        parent_section = meta.section_title

    output_meta = {
        "source": "k8s",
        "version": version,
        "component": component,
        "doc_type": meta.content_type or meta.doc_category or "unknown",
        "title": meta.title or meta.section_title or "",
        "parent_section": parent_section,
        "code_languages": meta.code_languages or [],
        "line_range": [line_start, line_end],
    }

    # 添加可选字段
    if meta.url_path:
        output_meta["url"] = f"https://kubernetes.io{meta.url_path}"
    if meta.chunk_type:
        output_meta["chunk_type"] = meta.chunk_type
    if meta.has_code_block:
        output_meta["has_code_block"] = True
    if meta.has_table:
        output_meta["has_table"] = True
    if meta.language:
        output_meta["language"] = meta.language

    return ChunkOutputSchema(
        id=chunk.chunk_id,
        text=chunk.text,
        metadata=output_meta,
    )


def export_chunks_to_jsonl(
    chunks: list[K8sChunk],
    output_path: str | Path,
    version: str = "v1.34",
) -> int:
    """将 Chunk 列表导出为 JSONL 文件。

    参数:
        chunks:      K8sChunk 列表
        output_path: 输出文件路径
        version:     K8s 版本号

    返回:
        导出的 Chunk 数量
    """
    import json as _json

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            if not chunk.text.strip():
                continue
            schema = chunk_to_output_schema(chunk, version)
            line = _json.dumps(
                {"id": schema.id, "text": schema.text, "metadata": schema.metadata},
                ensure_ascii=False,
            )
            f.write(line + "\n")
            count += 1

    return count


if __name__ == "__main__":
    import sys
    import json

    # 默认参数
    lang = sys.argv[1] if len(sys.argv) > 1 else "en"
    cat = sys.argv[2] if len(sys.argv) > 2 else "concepts"
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 5

    print(f"解析语言={lang}, 类别={cat}, 限制={limit} 个文件")
    print("=" * 60)

    chunks = parse_k8s_docs(languages=[lang], categories=[cat], max_files=limit)

    print(f"\n总共生成 {len(chunks)} 个 Chunk\n")

    for i, chunk in enumerate(chunks[:10]):
        meta = chunk.metadata
        print(f"--- Chunk {i+1}/{min(len(chunks), 10)} ---")
        print(f"  标题路径: {meta.heading_path or '(无)'}")
        print(f"  标题: {meta.section_title or '(无)'}")
        print(f"  类型: {meta.content_type}")
        print(f"  文件: {meta.filepath}")
        print(f"  语言: {meta.language}")
        print(f"  代码块: {meta.has_code_block} ({', '.join(meta.code_languages) if meta.code_languages else '无'})")
        print(f"  表格: {meta.has_table}")
        print(f"  文本长度: {len(chunk.text)} 字符")
        print(f"  文本前 200 字: {chunk.text[:200]}...")
        print()
