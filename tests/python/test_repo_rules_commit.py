"""验证 tools/check_repo_rules.py 的 Git 中文常规提交首行校验门禁。"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from check_repo_rules import validate_commit_subject


def test_valid_chinese_conventional_commits() -> None:
    valid_subjects = [
        "feat(v2): 落地Warp加速、自适应剖切与物理AI及开源VLM消融",
        "chore(tools): 补齐Git中文提交规范自动门禁校验",
        "fix(ci): 修复 OpenFOAM 严格 shell 环境加载并改用预编译 Embree 4 加速 Windows 构建",
        "docs(common): 对齐体系总规范 v1.4 四区三域数据边界与子实验隔离纪律",
        "Merge pull request #1 from ethanuna/main",
        "Merge branch 'main' of https://github.com/ethanuna/SharpCellWrap",
    ]
    for subj in valid_subjects:
        assert validate_commit_subject(subj) == [], f"合法提交被误判: {subj}"


def test_reject_invalid_commit_subjects() -> None:
    # 纯英文提交必须拒绝
    errs_en = validate_commit_subject("feat(v2): add optional Apache-2.0 Warp GPU accel")
    assert errs_en and any("中文" in e for e in errs_en)

    # 非白名单 type 必须拒绝
    errs_type = validate_commit_subject("style(assets): 重绘中文配图")
    assert errs_type and any("type" in e for e in errs_type)

    # 末尾句号必须拒绝
    errs_dot = validate_commit_subject("chore(tools): 补齐提交门禁校验。")
    assert errs_dot and any("句号" in e for e in errs_dot)
    errs_ascii_dot = validate_commit_subject("chore(tools): 补齐提交门禁校验.")
    assert errs_ascii_dot and any("句号" in e for e in errs_ascii_dot)

    # 超过 30 个汉字必须拒绝
    over_30 = "docs(core): " + "汉" * 31
    errs_len = validate_commit_subject(over_30)
    assert errs_len and any("30" in e for e in errs_len)
