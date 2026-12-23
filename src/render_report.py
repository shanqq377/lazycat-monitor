"""生成 Obsidian Markdown 体检简报与静态看板 JSON 快照。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DATA_DIR = PROJECT_ROOT / "docs" / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"


LIGHT_ICON = {
    "green": "🟢",
    "yellow": "🟡",
    "red": "🔴",
    "blue": "🔵",
    "purple": "🟣",
    "neutral": "⚪",
}


def _esc(text: Any) -> str:
    """将半角竖线转为全角，防止破坏 Markdown 表格列。"""
    return str(text or "").replace("|", "｜")


def write_snapshot_json(snapshot: dict[str, Any], out_path: Path | None = None) -> Path:
    path = out_path or (DOCS_DATA_DIR / "latest_snapshot.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_indicator_series_json(series_map: dict[str, Any], out_path: Path | None = None) -> Path:
    """将各指标历史走势曲线单独写入轻量 JSON，供前端点击弹窗按需加载。"""
    path = out_path or (DOCS_DATA_DIR / "indicator_series.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(series_map, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return path


def render_obsidian_markdown(snapshot: dict[str, Any], out_dir: Path | None = None) -> Path:
    rdir = out_dir or REPORTS_DIR
    rdir.mkdir(parents=True, exist_ok=True)

    cal = snapshot["calendar"]
    td = cal["trade_date"]
    temp = snapshot["funnel"]["temperature"]
    alerts = snapshot["funnel"]["alerts"]
    sla = snapshot["sla"]

    red_cnt = sum(1 for a in alerts if a["light"] == "red")
    yellow_cnt = sum(1 for a in alerts if a["light"] == "yellow")
    green_cnt = sum(1 for a in alerts if a["light"] == "green")

    mode_tag = "正式月末调仓日（请于次月首个交易日收盘前执行）" if cal["is_month_end"] else f"月中预演（距下次正式调仓还剩 {cal['trade_days_to_month_end']} 个交易日）"

    lines: list[str] = [
        "---",
        f"date: {td}",
        f"temp_4f: {temp.get('temp_4f')}",
        f"temp_3f_ex_erp: {temp.get('temp_3f_ex_erp')}",
        f"zone: {temp.get('zone')}",
        f"is_month_end: {str(cal['is_month_end']).lower()}",
        f"alerts_red: {red_cnt}",
        f"alerts_yellow: {yellow_cnt}",
        f"alerts_green: {green_cnt}",
        f"t0_all_fresh: {str(sla['t0_all_fresh']).lower()}",
        "tags: [lazycat-monitor, daily-report]",
        "---",
        "",
        f"# 懒猫指标监控体检简报 · {td}",
        "",
        f"> **调仓状态**：{mode_tag}  ",
        f"> **大周期综合水温**：**`{temp.get('temp_4f')}°`**（{temp.get('zone')}）｜ 去 ERP 3 因子对照：**`{temp.get('temp_3f_ex_erp')}°`**  ",
        f"> **红绿灯摘要**：🔴 警戒 `{red_cnt}` 项 ｜ 🟡 提醒 `{yellow_cnt}` 项 ｜ 🟢 机会 `{green_cnt}` 项  ",
        f"> **数据健康度**：{'✅ T+0 核心数据全部最新' if sla['t0_all_fresh'] else '⚠️ 部分数据滞后/失败：' + ', '.join(sla['t0_lagging_keys'] + sla['failed_keys'])}",
        "",
    ]

    if temp.get("deposit_days_ago") is not None and temp["deposit_days_ago"] > 65:
        lines.append(
            f"> [!WARNING] 住户存款数据最新月份为 `{temp['deposit_last_month']}`（距今 {temp['deposit_days_ago']} 天），请抽空在 `data/manual_household_deposit.csv` 追加最新一行。"
        )
        lines.append("")

    # --- 1. 红绿灯触发摘要 ---
    lines.append("## 一、今日红绿灯触发摘要")
    lines.append("")
    if alerts:
        lines.append("| 层级 | 指标 | 当前值 | 状态 | 判定规则 |")
        lines.append("| :---: | :--- | :--- | :---: | :--- |")
        for a in alerts:
            st_lbl = f"{LIGHT_ICON.get(a['light'], '⚪')} {_esc(a.get('status_text', ''))}".strip()
            lines.append(f"| {a['layer']} | **{_esc(a['name'])}** | `{_esc(a['value'])}` | {st_lbl} | {_esc(a['rule'])} |")
    else:
        lines.append("今日无红绿灯触发，市场处于均衡震荡区间。")
    lines.append("")

    # --- 2. 五大独立策略目标仓位一览 ---
    lines.append("## 二、五大独立量化策略目标仓位一览")
    lines.append("")
    lines.append("| 策略名称 | 状态 | 当前目标仓位（含实盘 ETF 标签） | 相对上期变动 Δ | 核心判定因子 |")
    lines.append("| :--- | :---: | :--- | :--- | :--- |")
    for st in snapshot["strategies"]:
        lines.append(
            f"| **{_esc(st['name'])}** | `{_esc(st['status_label'])}` | {_esc(st['target_summary'])} | {_esc(st['delta_summary'])} | {_esc(st['factor_summary'])} |"
        )
    lines.append("")

    # --- 3. 四层过滤漏斗明细 ---
    for sec_title, key in [
        ("## 三、L1 大周期定水位（四大金刚）", "l1"),
        ("## 四、L2 中短期管节奏（出清 / 右侧 / 回撤）", "l2"),
        ("## 五、L3 风格切换与申万行业拥挤度", "l3"),
        ("## 六、跨资产与情绪辅佐", "cross_asset"),
    ]:
        lines.append(sec_title)
        lines.append("")
        lines.append("| 状态 / 风格 | 指标名称 | 当前读数 | 阈值规则 | 备注 |")
        lines.append("| :---: | :--- | :--- | :--- | :--- |")
        for item in snapshot["funnel"].get(key, []):
            st_lbl = f"{LIGHT_ICON.get(item['light'], '⚪')} {_esc(item.get('status_text', ''))}".strip()
            lines.append(
                f"| {st_lbl} | {_esc(item['name'])} | `{_esc(item['value'])}` | {_esc(item['rule'])} | {_esc(item.get('detail', ''))} |"
            )
        lines.append("")

    # --- 4. 数据新鲜度与 SLA 审计 ---
    lines.append("## 七、分级数据新鲜度与 SLA 审计")
    lines.append("")
    lines.append("| 数据名称与用途 | 代码标识 | 数据源 | SLA | 状态 | 最新日期 | 记录数 |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
    for h in sla["items"]:
        icon = "✅" if h["status"] == "OK" else ("⚠️" if h["status"] == "LAGGING" else "❌")
        lines.append(
            f"| {_esc(h.get('label') or h['key'])} | `{h['key']}` | {h['source']} | `{h['sla']}` | {icon} {h['status']} | `{h['last_date'] or '-'}` | {h['rows']} |"
        )
    lines.append("")

    out_path = rdir / f"{td}.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
