#!/usr/bin/env python3
"""按【角色】重建 models-active/ 下的模型软链（⚠ 不写死卷名）。

为什么要有这个:
  models-active/ 里的 30 条 git 跟踪软链默认指向 /Volumes/Model/LMStudio/**
  （在 MBP 上成立）。换一块盘、改一次卷名、换一台机, 它们就全断 ——
  2026-11-10 的 /Volumes/Lex => /Volumes/Data 原地改名当场证明了这一点。

规则:
  - 目标盘【永远】按 fleet-ops 台账的 models 角色解析（真源 inventory/hosts.toml
    的 [[volume]] 段; 解析实现在 fleet-ops tools/volume_resolve.py, 本脚本只定位+转接）。
  - 解析不到 ⇒ 退出码 2（不可判）, 不猜路径。
  - 目标实体不在本机 models 盘上 ⇒ 跳过该条并报告（⚠ 不建新的断链）, 退出码 3。
  - 默认 dry-run 只打印计划; --write 才真的 ln -sfn（git 可 diff 可回退）。

用法:
  python3 scripts/rebuild-model-links.py            # dry-run
  python3 scripts/rebuild-model-links.py --write    # 重建
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINKS_DIR = ROOT / "models-active"
SEGMENT = "/LMStudio/"  # 卷内布局约定: <models 卷>/LMStudio/<publisher>/<model>

FLEET_OPS_CANDIDATES = (
    "~/Project/fleet-ops",
    "~/dotfiles/../fleet-ops",
)
RESOLVER_REL = Path("tools") / "volume_resolve.py"


def _resolver():
    env = os.environ.get("FLEET_OPS_DIR")
    bases = [env] if env else list(FLEET_OPS_CANDIDATES)
    for raw in bases:
        base = Path(os.path.expanduser(raw)).resolve()
        path = base / RESOLVER_REL
        if path.is_file():
            spec = importlib.util.spec_from_file_location("fleet_volume_resolve", path)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


def collect_links():
    """[(link_path, tail, old_target, kind)] —— tail = 原目标里 LMStudio/ 之后的段; kind: abs/rel/odd。"""
    out = []
    for link in sorted(LINKS_DIR.rglob("*")):
        if not link.is_symlink():
            continue
        target = os.readlink(link)
        if not target.startswith("/"):
            out.append((link, None, target, "rel"))
            continue
        idx = target.find(SEGMENT)
        if idx < 0:
            out.append((link, None, target, "odd"))
        else:
            out.append((link, target[idx + len(SEGMENT):].strip("/"), target, "abs"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="按 models 角色重建 models-active 软链（默认 dry-run）")
    ap.add_argument("--write", action="store_true", help="真的 ln -sfn（默认只打印计划）")
    ap.add_argument("--role", default="models", help="卷角色（默认 models）")
    args = ap.parse_args(argv)

    mod = _resolver()
    if mod is None:
        print("找不到 fleet-ops 解析器（设 FLEET_OPS_DIR 或把 fleet-ops 放在 ~/Project/fleet-ops）", file=sys.stderr)
        return 2
    try:
        mount, why, detail = mod.resolve(args.role, verify=False)
    except Exception as exc:  # 不可判要照实报, 不许折成空
        print(f"解析 {args.role} 角色失败: {exc}", file=sys.stderr)
        return 2
    if not mount:
        if detail.get("unavailable"):
            print(f"{args.role} 角色在册但此刻不可用: {why}", file=sys.stderr)
        else:
            print(f"{args.role} 角色解析不到（{why}）", file=sys.stderr)
        return 2

    print(f"{args.role} 角色挂载点: {mount}")
    changed = missing = skipped = relative = 0
    for link, tail, old_target, kind in collect_links():
        if kind == "rel":
            print(f"  · 相对链, 跟随同目录目标, 无需重建: {link.relative_to(ROOT)} -> {old_target}")
            relative += 1
            continue
        if kind == "odd":
            print(f"  ? 跳过 {link.relative_to(ROOT)} —— 目标不含 {SEGMENT} 段: {old_target}")
            skipped += 1
            continue
        new_target = f"{mount}{SEGMENT}{tail}"
        entity = Path(new_target)
        if not entity.is_dir():
            print(f"  ✗ 实体不在本机 {args.role} 盘, 不建断链: {link.relative_to(ROOT)} -> {new_target}")
            missing += 1
            continue
        if os.readlink(link) == new_target:
            continue
        print(f"  {'重建' if args.write else '将重建'} {link.relative_to(ROOT)}\n      {old_target}\n   -> {new_target}")
        if args.write:
            link.unlink()
            link.symlink_to(new_target)
        changed += 1

    print(f"\n重建 {changed} · 实体缺失 {missing} · 相对链 {relative} · 无 LMStudio 段跳过 {skipped}（{'--write 已执行' if args.write else 'dry-run, 加 --write 执行'}）")
    if missing:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
