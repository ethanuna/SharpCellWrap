"""SharpCellWrap 仓库规范与合规统一自动化门禁。

校验范围：
1. 长期文档规范（禁加粗、禁日期与版本号、禁人工章节编号、禁待办章节、禁本机绝对路径、命令路径双引号、断链检查、固定骨架检查）
2. 图示与视觉证据规范（仅存 assets/、纯 ASCII snake_case、禁日期/版本词、体积上限 1500 KB、零孤立图、零断链）
3. C++ 源码与头文件规范（UTF-8 无 BOM、首行 /// @brief、公开头零三方/平台依赖、公开头保护宏、核心代码禁 stdout/stderr）
4. 许可证与数据安全红线（严禁 GPL/AGPL/LGPL/NC 依赖、严禁私有数据集路径或禁用公开集、可选检查 CMakeCache.txt）
5. Git 提交规范（`<type>(<scope>): <中文摘要>`、7 类白名单、汉字数 1 至 30、末尾不加句号）
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote


REPO_ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {
    ".git",
    "build",
    "artifacts",
    "data",
    "private_data",
    "tmp",
    "__pycache__",
    ".pytest_cache",
    "third_party",
}

EXEMPT_DOC_FILES = {
    "THIRD_PARTY_LICENSES.md",
    "LICENSE",
}

# 文档规则正则
FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
BOLD_RE = re.compile(r"(?<!\\)(?:\*\*[^*\n]+\*\*|__[^_\n]+__|</?(?:b|strong)\b)", re.I)
DATE_OR_VER_RE = re.compile(
    r"(?:19|20)\d{2}(?:\s*[-/.]\s*\d{1,2}\s*[-/.]\s*\d{1,2}|\s*年(?:\s*\d{1,2}\s*月)?)|文档(?:版本|版次)\s*[:：]|\bV\d+\.\d+\b"
)
PROGRESS_LOG_RE = re.compile(r"本轮已完成|下个版本|下一版|待实测|待补充")
BARE_DRIVE_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Z]:(?![A-Za-z0-9_\\/:])")
MANUAL_SEC_NUM_RE = re.compile(r"^(?:\d+(?:\.\d+)*[.、]\s+|第[一二三四五六七八九十\d]+[章节步]\s*)")
TODO_HEADING_RE = re.compile(r"待办|未办|TODO|to-?do", re.I)
LOCAL_ABS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:(?:/|\\{1,2})(?![nrt0](?![A-Za-z0-9_.-]))[A-Za-z0-9_.\u4e00-\u9fff<>-]+|/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+"
)
LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\((<[^>]+>|[^)\n]+)\)")
IMAGE_RE = re.compile(r"!\[[^\]]*\]\((<[^>]+>|[^)\n]+)\)")

CMD_LANGS = {"powershell", "ps1", "pwsh", "bash", "sh", "shell", "console", "cmd", "bat", "batch"}
PATH_TOKEN_RE = re.compile(
    r"^(?:\.{1,2}[\\/]|[A-Za-z0-9_.-]+[\\/][A-Za-z0-9_./\\-]+\.[A-Za-z0-9]+|[A-Za-z0-9_.-]+[\\/][A-Za-z0-9_./\\-]+)$"
)

# 骨架约束
CALLER_REQUIRED_HEADINGS = ("模块用途", "接入方式", "使用示例")
TOPIC_REQUIRED_HEADINGS = {
    "需求说明.md": ("目标与边界", "输入与场景", "处理要求", "交付要求", "验收要求"),
    "算法说明.md": ("流程总览", "机制说明"),
    "验证说明.md": ("验证地图", "执行方法", "诊断方法"),
    "命令行说明.md": ("程序用途", "运行示例", "命令参数", "退出状态", "输入输出"),
}
RESEARCH_REQUIRED_HEADINGS = {
    "README.md": ("研究问题", "需求对应", "研究状态", "资料索引"),
    "方案比较.md": ("比较对象", "候选方案"),
    "实验说明.md": ("实验输入", "度量口径", "执行入口", "实验声明", "实验结果"),
}

# 图示规范约束
IMAGE_EXTS = {".png", ".svg"}
FORBIDDEN_IMAGE_EXTS = {".bmp", ".tif", ".tiff", ".mp4", ".webm", ".avi", ".mov"}
IMAGE_NAME_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)+\.(?:png|svg)$")
IMAGE_FORBIDDEN_TOKENS_RE = re.compile(r"(?:^|_)(?:v\d+|final|new|old|tmp|temp|copy|\d{6,8})(?:_|\.)")
MAX_IMAGE_BYTES = 1500 * 1024

# 公开头纯净度（严禁三方库或系统头泄漏）
FORBIDDEN_PUBLIC_INCLUDES = (
    "geogram/",
    "Eigen/",
    "igl/",
    "embree",
    "verdict.h",
    "nanobind/",
    "windows.h",
    "Windows.h",
    "Standard_Version.hxx",
)

# 许可证与数据红线（源码及构建配置）
FORBIDDEN_LICENSE_INCLUDE_PATTERNS = [
    (re.compile(r'#\s*include\s*[<"](?:CGAL|igl/copyleft|tetgen|triangle\.h|gmp\.h|mpfr\.h|gmsh|gco|maxflow|BKMaxFlow|hipr)', re.I),
     "禁止在源码中引入 GPL/AGPL/LGPL/NC 依赖头"),
]
FORBIDDEN_DATA_TOKENS = [
    "all_files_stl",
    "all_files_pjf",
    "private_data",
    "SimJEB",
    "DrivAerNet++",
    "luminary-shift",
    "nvidia-open-model-license",
]
FORBIDDEN_CMAKE_FLAGS = [
    "GEOGRAM_WITH_TETGEN:BOOL=ON",
    "GEOGRAM_WITH_TRIANGLE:BOOL=ON",
    "GEOGRAM_WITH_VORPALINE:BOOL=ON",
]

# Git 中文常规提交规范正则（见 docs/common/代码与命名规范.md）
COMMIT_SUBJECT_RE = re.compile(
    r"^(feat|fix|perf|refactor|docs|test|chore)\(([a-z0-9][a-z0-9._/-]*)\): (.+)$"
)
HAN_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
MAX_COMMIT_HAN_CHARS = 30


@dataclass
class Issue:
    category: str
    path: str
    line: int
    message: str


def should_skip(path: Path) -> bool:
    for part in path.relative_to(REPO_ROOT).parts:
        if part in SKIP_DIRS or part.startswith("build_"):
            return True
    return False


def strip_inline_code(line: str) -> str:
    return re.sub(r"`[^`]*`", "", line)


def check_markdown_files(issues: list[Issue]) -> set[Path]:
    referenced_images: set[Path] = set()
    md_files = sorted(p for p in REPO_ROOT.rglob("*.md") if not should_skip(p))

    for md in md_files:
        rel = md.relative_to(REPO_ROOT).as_posix()
        if md.name in EXEMPT_DOC_FILES:
            continue

        raw_bytes = md.read_bytes()
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            issues.append(Issue("doc", rel, 1, "文件包含 UTF-8 BOM，必须使用无 BOM UTF-8"))
        text = raw_bytes.decode("utf-8")
        lines = text.splitlines()

        in_fence = False
        fence_char = ""
        fence_lang = ""
        h2_titles: list[tuple[int, str]] = []

        for idx, line in enumerate(lines, start=1):
            m_fence = FENCE_RE.match(line)
            if m_fence:
                marker = m_fence.group(1)
                info = m_fence.group(2).strip().split()[0].lower() if m_fence.group(2).strip() else ""
                if not in_fence:
                    in_fence = True
                    fence_char = marker[0]
                    fence_lang = info
                elif marker[0] == fence_char:
                    in_fence = False
                    fence_char = ""
                    fence_lang = ""
                continue

            if in_fence:
                if fence_lang in CMD_LANGS:
                    check_command_line_quoting(rel, idx, line, issues)
                if LOCAL_ABS_PATH_RE.search(line):
                    issues.append(Issue("doc", rel, idx, "代码块中禁止出现本机绝对路径"))
                continue

            # 标题检查
            m_head = HEADING_RE.match(line)
            if m_head:
                level = len(m_head.group(1))
                title = m_head.group(2).strip()
                if MANUAL_SEC_NUM_RE.match(title):
                    issues.append(Issue("doc", rel, idx, f"标题禁止包含人工数字编号: {title}"))
                if TODO_HEADING_RE.search(title):
                    issues.append(Issue("doc", rel, idx, f"禁止设立待办章节: {title}"))
                if level == 2:
                    h2_titles.append((idx, title))

            # 可见文本规则（去除行内反引号代码后检查）
            prose = strip_inline_code(line)
            if BOLD_RE.search(prose):
                issues.append(Issue("doc", rel, idx, "长期文档正文禁止使用加粗标记 (** / __ / <b>)"))
            if DATE_OR_VER_RE.search(prose):
                issues.append(Issue("doc", rel, idx, "长期文档禁止出现具体日期或文档版本号"))
            if not rel.startswith("docs/common/") and PROGRESS_LOG_RE.search(prose):
                issues.append(Issue("doc", rel, idx, "长期文档禁止出现阶段进度流水或待办占位措辞"))
            if LOCAL_ABS_PATH_RE.search(line) or BARE_DRIVE_RE.search(line):
                issues.append(Issue("doc", rel, idx, "长期文档禁止出现本机绝对路径或裸盘符"))

            # 私有数据词汇检查（通用规范说明文档自身免检规则举例句）
            if not rel.startswith("docs/common/"):
                for tok in FORBIDDEN_DATA_TOKENS:
                    if tok in line:
                        issues.append(Issue("data", rel, idx, f"文档命中禁用/私有数据词: {tok}"))

            # 本地链接与图片链接检查
            for m_img in IMAGE_RE.finditer(line):
                target = unquote(m_img.group(1).strip("<>").split("#", 1)[0].split("?", 1)[0])
                if target.startswith(("http://", "https://", "data:")):
                    continue
                resolved = (md.parent / target).resolve()
                if not resolved.exists():
                    issues.append(Issue("image", rel, idx, f"图片链接断链: {target}"))
                else:
                    referenced_images.add(resolved)

            for m_lnk in LINK_RE.finditer(line):
                target = unquote(m_lnk.group(1).strip("<>").split("#", 1)[0].split("?", 1)[0])
                if not target or target.startswith(("http://", "https://", "mailto:", "file:")):
                    continue
                resolved = (md.parent / target).resolve()
                if not resolved.exists():
                    issues.append(Issue("doc", rel, idx, f"本地文档链接断链: {target}"))

        # 骨架检查
        h2_set = {t for _, t in h2_titles}
        if rel == "README.md":
            for req in CALLER_REQUIRED_HEADINGS:
                if req not in h2_set:
                    issues.append(Issue("doc", rel, 1, f"根 README.md 缺少调用说明必备二级标题: {req}"))
        elif md.name in TOPIC_REQUIRED_HEADINGS and rel.startswith("docs/modules/"):
            for req in TOPIC_REQUIRED_HEADINGS[md.name]:
                if req not in h2_set:
                    issues.append(Issue("doc", rel, 1, f"{md.name} 缺少必备二级标题: {req}"))
        elif rel.startswith("docs/research/") and len(Path(rel).parts) == 4 and md.name in RESEARCH_REQUIRED_HEADINGS:
            for req in RESEARCH_REQUIRED_HEADINGS[md.name]:
                if req not in h2_set:
                    issues.append(Issue("doc", rel, 1, f"研究课题文档 {md.name} 缺少必备二级标题: {req}"))

    return referenced_images


def check_command_line_quoting(rel: str, line_no: int, line: str, issues: list[Issue]) -> None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return
    # 移除引号内部再检查裸路径参数
    cleaned = re.sub(r'"[^"]*"|\'[^\']*\'', "", stripped)
    tokens = cleaned.split()
    for i, tok in enumerate(tokens):
        if i == 0:
            continue
        if tok.startswith(("-", "$", "|", ">", "<", "&", ";", "http://", "https://")):
            continue
        if "=" in tok:
            val = tok.split("=", 1)[1]
            if PATH_TOKEN_RE.match(val):
                issues.append(Issue("doc", rel, line_no, f"命令行路径参数缺少双引号包裹: {tok}"))
            continue
        if PATH_TOKEN_RE.match(tok):
            issues.append(Issue("doc", rel, line_no, f"命令行路径参数缺少双引号包裹: {tok}"))


def check_images(referenced_images: set[Path], issues: list[Issue]) -> None:
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file() or should_skip(p):
            continue
        ext = p.suffix.lower()
        rel = p.relative_to(REPO_ROOT).as_posix()
        if ext in FORBIDDEN_IMAGE_EXTS:
            issues.append(Issue("image", rel, 1, f"禁止提交未压缩位图或视频素材: {ext}"))
            continue
        if ext not in IMAGE_EXTS:
            continue
        if p.parent.name != "assets":
            issues.append(Issue("image", rel, 1, "所有长期图像必须存放在所属文档同级 assets/ 目录中"))
        if not IMAGE_NAME_RE.match(p.name):
            issues.append(Issue("image", rel, 1, f"图像命名必须为纯 ASCII snake_case (<对象>_<维度>_<类型>.png/svg): {p.name}"))
        if IMAGE_FORBIDDEN_TOKENS_RE.search(p.name):
            issues.append(Issue("image", rel, 1, f"图像命名禁止包含版本号或日期词: {p.name}"))
        size = p.stat().st_size
        if size > MAX_IMAGE_BYTES:
            issues.append(Issue("image", rel, 1, f"图像体积超限 ({size // 1024} KB > {MAX_IMAGE_BYTES // 1024} KB)"))
        if p.resolve() not in referenced_images:
            issues.append(Issue("image", rel, 1, "存在未被任何长期文档引用的孤立图像，请补充引用或删除"))


def check_cpp_and_licenses(issues: list[Issue], build_dir: Path | None) -> None:
    cpp_exts = {".h", ".hpp", ".cpp", ".cc", ".cxx"}
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file() or should_skip(p):
            continue
        if p.suffix.lower() not in cpp_exts:
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        raw = p.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            issues.append(Issue("code", rel, 1, "C++ 源码禁止包含 UTF-8 BOM"))
        text = raw.decode("utf-8")
        lines = text.splitlines()
        if not lines or not lines[0].startswith("/// @brief "):
            issues.append(Issue("code", rel, 1, "C++ 文件首行必须为单行 `/// @brief ...`"))

        is_public_header = rel.startswith("include/scw/") and p.suffix == ".h"
        is_core_lib = rel.startswith(("src/model/", "src/io/", "src/core/"))
        is_step_tool = rel.startswith("tools/step_tess/")

        if is_public_header:
            parts = Path(rel).relative_to("include/scw").with_suffix("").parts
            expected_guard = "SCW_" + "_".join(s.upper() for s in parts) + "_H_"
            if f"#ifndef {expected_guard}" not in text or f"#define {expected_guard}" not in text:
                issues.append(Issue("code", rel, 2, f"公开头文件保护宏不规范，应为 {expected_guard}"))

        for idx, line in enumerate(lines, start=1):
            if is_public_header:
                if line.strip().startswith("#include"):
                    for bad in FORBIDDEN_PUBLIC_INCLUDES:
                        if bad in line:
                            issues.append(Issue("arch", rel, idx, f"公开头文件泄漏私有或平台依赖: {bad}"))
                if re.search(r"^\s*using\s+namespace\b", line):
                    issues.append(Issue("code", rel, idx, "公开头文件禁止使用 using namespace"))

            if is_core_lib and re.search(r"\bstd::(?:cout|cerr|clog)\b|\bprintf\s*\(", line):
                issues.append(Issue("code", rel, idx, "核心库代码严禁向 stdout/stderr 打印输出"))

            if re.search(r"\bstd::vector\s*<\s*bool\s*>", line):
                issues.append(Issue("code", rel, idx, "禁止使用 std::vector<bool>，请使用 std::vector<uint8_t>"))

            if not is_step_tool:
                for pat, msg in FORBIDDEN_LICENSE_INCLUDE_PATTERNS:
                    if pat.search(line):
                        issues.append(Issue("license", rel, idx, msg))

            for tok in FORBIDDEN_DATA_TOKENS:
                if tok in line:
                    issues.append(Issue("data", rel, idx, f"源码命中禁用/私有数据词: {tok}"))

    # 校验 CMakeLists.txt 与可选 build_dir/CMakeCache.txt
    cmake_root = REPO_ROOT / "CMakeLists.txt"
    if cmake_root.exists():
        cmake_text = cmake_root.read_text(encoding="utf-8")
        for req in ("GEOGRAM_WITH_TETGEN OFF", "GEOGRAM_WITH_TRIANGLE OFF", "GEOGRAM_WITH_VORPALINE OFF"):
            if req not in cmake_text:
                issues.append(Issue("license", "CMakeLists.txt", 1, f"CMakeLists.txt 缺少强制关闭项: {req}"))
        for req_flag in ("/fp:precise", "-ffp-contract=off"):
            if req_flag not in cmake_text:
                issues.append(Issue("code", "CMakeLists.txt", 1, f"CMakeLists.txt 缺少精确谓词防 FMA 编译选项: {req_flag}"))

    if build_dir is not None:
        cache_file = build_dir / "CMakeCache.txt"
        if not cache_file.exists():
            issues.append(Issue("license", str(cache_file), 1, "指定的构建目录中未找到 CMakeCache.txt"))
        else:
            cache_text = cache_file.read_text(encoding="utf-8", errors="ignore")
            for bad_flag in FORBIDDEN_CMAKE_FLAGS:
                if bad_flag in cache_text:
                    issues.append(Issue("license", str(cache_file), 1, f"构建缓存命中禁止启用的 Geogram 选项: {bad_flag}"))


def validate_commit_subject(subject: str) -> list[str]:
    """按 docs/common/代码与命名规范.md 校验单条 Git 提交首行，返回违例说明列表。"""
    s = subject.strip()
    if not s:
        return ["提交首行不能为空"]
    if s.startswith(("Merge pull request ", "Merge branch ", "Revert \"")):
        return []
    m = COMMIT_SUBJECT_RE.match(s)
    if not m:
        return [
            f"提交首行不符合 `<type>(<scope>): <中文摘要>`（type 仅允许 feat/fix/perf/refactor/docs/test/chore，scope 须小写）: {s}"
        ]
    summary = m.group(3).strip()
    errs: list[str] = []
    han_count = len(HAN_CHAR_RE.findall(summary))
    if han_count == 0:
        errs.append(f"提交摘要必须使用中文描述（当前不含汉字）: {s}")
    elif han_count > MAX_COMMIT_HAN_CHARS:
        errs.append(f"提交摘要超过 {MAX_COMMIT_HAN_CHARS} 个汉字（当前 {han_count} 个）: {s}")
    if summary.endswith(("。", ".")):
        errs.append(f"提交摘要末尾禁止添加句号: {s}")
    return errs


def check_git_commits(issues: list[Issue], commit_range: str | None) -> None:
    """校验指定 Git 提交范围（默认检查 HEAD）的首行是否符合中文常规提交规范。"""
    if not (REPO_ROOT / ".git").exists():
        return
    rev = commit_range or "HEAD"
    cmd = ["git", "-C", str(REPO_ROOT), "log", "--format=%h\x1f%s"]
    if ".." in rev:
        cmd.append(rev)
    else:
        cmd.extend(["-n", "1", rev])
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        issues.append(Issue("git", ".git", 1, f"无法读取 Git 提交范围 `{rev}`: {proc.stderr.strip()}"))
        return
    for line in proc.stdout.splitlines():
        if "\x1f" not in line:
            continue
        sha, subject = line.split("\x1f", 1)
        for err in validate_commit_subject(subject):
            issues.append(Issue("git", f"commit:{sha}", 1, err))


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="SharpCellWrap 仓库规范、图示、提交与许可证统一门禁")
    parser.add_argument("--strict", action="store_true", help="开启全部严格校验并在任一违例时返回非零退出码")
    parser.add_argument("--build-dir", type=Path, default=None, help="可选构建目录，附加审计 CMakeCache.txt")
    parser.add_argument("--commit-range", type=str, default=None, help="校验指定 Git 提交范围（如 HEAD 或 81402aa..HEAD）")
    parser.add_argument("--skip-commit-check", action="store_true", help="跳过 Git 提交首行规范校验")
    args = parser.parse_args()

    issues: list[Issue] = []
    ref_images = check_markdown_files(issues)
    check_images(ref_images, issues)
    check_cpp_and_licenses(issues, args.build_dir)
    if not args.skip_commit_check and (args.commit_range is not None or args.strict):
        check_git_commits(issues, args.commit_range)

    if issues:
        for it in issues:
            print(f"[{it.category.upper()}] {it.path}:{it.line}: {it.message}")
        print(f"FAILED: 共发现 {len(issues)} 处规范或合规违例。")
        return 1 if args.strict else 0

    print("PASS: 文档、图示、代码结构、公开头纯净度、数据安全、Git 提交与许可证审计全部 0 违例。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
