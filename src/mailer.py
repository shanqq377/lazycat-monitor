"""
SMTP HTML 邮件推送与崩溃兜底告警模块。
所有敏感凭证（SMTP_HOST / SMTP_PORT / SMTP_USER / SMTP_PASS / MAIL_TO / DASHBOARD_URL）
全部通过环境变量或 GitHub Repository Secrets 注入，严禁硬编码入库。
"""

from __future__ import annotations

import argparse
import os
import smtplib
import sys
from datetime import date
from email.header import Header
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


LIGHT_STYLE = {
    "green": ("#dcfce7", "#15803d", "🟢"),
    "yellow": ("#fef3c7", "#b45309", "🟡"),
    "red": ("#fee2e2", "#b91c1c", "🔴"),
    "blue": ("#dbeafe", "#1d4ed8", "🔵"),
    "purple": ("#f3e8ff", "#7e22ce", "🟣"),
    "neutral": ("#f2f4f7", "#475467", "⚪"),
}


def _fmt_badge(light: str, status_text: str = "") -> str:
    bg, fg, icon = LIGHT_STYLE.get(light, ("#f2f4f7", "#475467", "⚪"))
    label = status_text or {"green": "机会", "yellow": "提醒", "red": "警戒", "neutral": "中性"}.get(light, "中性")
    return f'<span style="background:{bg};color:{fg};padding:2px 8px;border-radius:10px;font-size:12px;white-space:nowrap;">{icon} {label}</span>'


def should_send_mail(snapshot: dict[str, Any], mail_mode: str = "daily", is_retry_fix: bool = False) -> tuple[bool, str]:
    """根据推送模式（daily / smart）判定本次是否需要发邮件。"""
    if is_retry_fix:
        return True, "补跑修正"
    if mail_mode == "daily":
        return True, "每日推送模式"

    cal = snapshot["calendar"]
    sla = snapshot["sla"]
    alerts = snapshot["funnel"]["alerts"]
    td = date.fromisoformat(cal["trade_date"])

    if cal.get("is_month_end") or cal.get("is_quarter_end"):
        return True, "月末/季末调仓日"
    if not sla.get("t0_all_fresh", True):
        return True, "T+0核心数据滞后告警"
    if any(a["light"] in ("red", "green") for a in alerts):
        return True, "触发红/绿灯告警"
    if td.weekday() == 4:
        return True, "周五周报"
    return False, "smart模式今日无关键事件，跳过发送"


def build_subject(snapshot: dict[str, Any], is_retry_fix: bool = False) -> str:
    cal = snapshot["calendar"]
    td = cal["trade_date"]
    temp = snapshot["funnel"]["temperature"]
    sla = snapshot["sla"]
    alerts = snapshot["funnel"]["alerts"]
    t4 = temp.get("temp_4f", "-")
    t3 = temp.get("temp_3f_ex_erp", "-")

    if not sla.get("t0_all_fresh", True):
        bad_cnt = len(sla.get("t0_lagging_keys", [])) + len(sla.get("failed_keys", []))
        return f"[数据滞后告警] {td} | {bad_cnt}项T+0核心数据待次日08:30补跑"

    prefix = "[补跑修正] " if is_retry_fix else ""
    if cal.get("is_month_end"):
        gpt = next((s for s in snapshot["strategies"] if s["key"] == "rotation_gpt"), None)
        hint = gpt["delta_summary"] if gpt else "请查看调仓表"
        return f"{prefix}[月末调仓 · 明日收盘前执行] {td} | 水温{t4}°(去ERP {t3}°) | {hint}"

    red_cnt = sum(1 for a in alerts if a["light"] == "red")
    return f"{prefix}[懒猫监控] {td} | 水温{t4}°(去ERP {t3}°) | {len(alerts)}项提示(红{red_cnt})"


def render_email_html(snapshot: dict[str, Any], dashboard_url: str = "") -> str:
    cal = snapshot["calendar"]
    temp = snapshot["funnel"]["temperature"]
    sla = snapshot["sla"]
    alerts = snapshot["funnel"]["alerts"]

    link_block = (
        f'<p style="margin:10px 0 0;"><a href="{dashboard_url}" style="display:inline-block;background:#1d4ed8;color:#fff;text-decoration:none;padding:8px 16px;border-radius:8px;font-size:13px;font-weight:600;">打开交互看板（GitHub Pages）</a></p>'
        if dashboard_url
        else ""
    )

    deposit_warn = ""
    if temp.get("deposit_days_ago") is not None and temp["deposit_days_ago"] > 65:
        deposit_warn = (
            f'<div style="background:#fef3c7;border:1px solid #f59e0b;color:#92400e;padding:10px 14px;border-radius:8px;margin:14px 0;font-size:13px;">'
            f'⚠️ 住户存款数据最新月份为 <b>{temp["deposit_last_month"]}</b>（距今 {temp["deposit_days_ago"]} 天），请抽空在 GitHub 网页更新 <code>data/manual_household_deposit.csv</code>。'
            f"</div>"
        )

    alert_rows = ""
    if alerts:
        for a in alerts:
            alert_rows += (
                f"<tr>"
                f'<td style="padding:7px 8px;border-bottom:1px solid #e4e7ec;">{a["layer"]}</td>'
                f'<td style="padding:7px 8px;border-bottom:1px solid #e4e7ec;"><b>{a["name"]}</b></td>'
                f'<td style="padding:7px 8px;border-bottom:1px solid #e4e7ec;font-family:monospace;">{a["value"]}</td>'
                f'<td style="padding:7px 8px;border-bottom:1px solid #e4e7ec;">{_fmt_badge(a["light"], a.get("status_text", ""))}</td>'
                f"</tr>"
            )
    else:
        alert_rows = '<tr><td colspan="4" style="padding:10px;color:#667085;">今日无红绿灯触发，市场处于均衡震荡区间。</td></tr>'

    strat_rows = ""
    for st in snapshot["strategies"]:
        strat_rows += (
            f"<tr>"
            f'<td style="padding:8px;border-bottom:1px solid #e4e7ec;"><b>{st["name"]}</b><br/><span style="font-size:11px;color:#667085;">{st["status_label"]}</span></td>'
            f'<td style="padding:8px;border-bottom:1px solid #e4e7ec;font-size:12px;">{st["target_summary"]}</td>'
            f'<td style="padding:8px;border-bottom:1px solid #e4e7ec;font-size:12px;color:#1d4ed8;">{st["delta_summary"]}</td>'
            f"</tr>"
        )

    sla_banner = (
        "✅ T+0 核心数据全部最新"
        if sla.get("t0_all_fresh")
        else f"⚠️ 存在滞后/失败项：{', '.join(sla.get('t0_lagging_keys', []) + sla.get('failed_keys', []))}"
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="UTF-8" /></head>
<body style="margin:0;padding:16px;background:#f6f8fb;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif;color:#182230;">
  <div style="max-width:720px;margin:0 auto;background:#ffffff;border:1px solid #e4e7ec;border-radius:12px;padding:20px 22px;">
    <h2 style="margin:0 0 6px;font-size:18px;">懒猫指标监控体检简报 · {cal['trade_date']}</h2>
    <p style="margin:0;font-size:13px;color:#667085;">
      {'📌 正式月末调仓日（请于次月首日收盘前执行）' if cal['is_month_end'] else f"⏳ 月中预演（距下次调仓 {cal['trade_days_to_month_end']} 交易日）"} ｜ {sla_banner}
    </p>
    {link_block}
    {deposit_warn}

    <div style="display:flex;gap:12px;margin:16px 0;">
      <div style="flex:1;background:#f8fafc;border:1px solid #e4e7ec;border-radius:10px;padding:12px;">
        <div style="font-size:12px;color:#667085;">大周期综合水温 (4因子)</div>
        <div style="font-size:22px;font-weight:700;margin-top:4px;">{temp.get('temp_4f')}° <span style="font-size:13px;font-weight:500;color:#475467;">{temp.get('zone')}</span></div>
      </div>
      <div style="flex:1;background:#f8fafc;border:1px solid #e4e7ec;border-radius:10px;padding:12px;">
        <div style="font-size:12px;color:#667085;">去 ERP 对照水温 (3因子)</div>
        <div style="font-size:22px;font-weight:700;margin-top:4px;">{temp.get('temp_3f_ex_erp')}°</div>
      </div>
    </div>

    <h3 style="margin:18px 0 8px;font-size:15px;">一、五大独立策略目标仓位</h3>
    <table style="width:100%;border-collapse:collapse;font-size:13px;">
      <thead>
        <tr style="background:#f9fafb;color:#667085;text-align:left;">
          <th style="padding:7px 8px;border-bottom:1px solid #e4e7ec;">策略</th>
          <th style="padding:7px 8px;border-bottom:1px solid #e4e7ec;">目标仓位（含 ETF 标签）</th>
          <th style="padding:7px 8px;border-bottom:1px solid #e4e7ec;">相对上期 Δ</th>
        </tr>
      </thead>
      <tbody>{strat_rows}</tbody>
    </table>

    <h3 style="margin:18px 0 8px;font-size:15px;">二、今日红绿灯触发摘要</h3>
    <table style="width:100%;border-collapse:collapse;font-size:13px;">
      <thead>
        <tr style="background:#f9fafb;color:#667085;text-align:left;">
          <th style="padding:7px 8px;border-bottom:1px solid #e4e7ec;">层级</th>
          <th style="padding:7px 8px;border-bottom:1px solid #e4e7ec;">指标</th>
          <th style="padding:7px 8px;border-bottom:1px solid #e4e7ec;">当前读数</th>
          <th style="padding:7px 8px;border-bottom:1px solid #e4e7ec;">状态</th>
        </tr>
      </thead>
      <tbody>{alert_rows}</tbody>
    </table>

    <p style="margin:20px 0 0;font-size:11px;color:#98a2b3;text-align:center;">
      数据仅供个人量化复盘，不构成投资建议 · 由 GitHub Actions 自动生成
    </p>
  </div>
</body>
</html>"""


def send_smtp_html(subject: str, html_body: str) -> None:
    host = os.environ.get("SMTP_HOST", "").strip()
    port = int(os.environ.get("SMTP_PORT", "465").strip() or "465")
    user = os.environ.get("SMTP_USER", "").strip()
    password = os.environ.get("SMTP_PASS", "").strip()
    mail_to = os.environ.get("MAIL_TO", "").strip()

    if not all([host, user, password, mail_to]):
        raise RuntimeError("缺少 SMTP 环境变量（需配置 SMTP_HOST / SMTP_PORT / SMTP_USER / SMTP_PASS / MAIL_TO）")

    recipients = [x.strip() for x in mail_to.split(",") if x.strip()]
    msg = MIMEMultipart("alternative")
    msg["Subject"] = Header(subject, "utf-8")
    msg["From"] = user
    msg["To"] = ", ".join(recipients)
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=20) as server:
            server.login(user, password)
            server.sendmail(user, recipients, msg.as_string())
    else:
        with smtplib.SMTP(host, port, timeout=20) as server:
            server.starttls()
            server.login(user, password)
            server.sendmail(user, recipients, msg.as_string())


def send_failure_alert(error_summary: str, run_url: str = "") -> None:
    today_str = date.today().isoformat()
    subject = f"[系统运行失败] {today_str} | GitHub Actions 任务异常退出"
    link = f'<p><a href="{run_url}">点击查看 GitHub Actions 运行日志</a></p>' if run_url else ""
    html = (
        f"<html><body style='font-family:sans-serif;padding:16px;'>"
        f"<h2 style='color:#b91c1c;'>懒猫指标监控系统运行异常</h2>"
        f"<p>日期：{today_str}</p>"
        f"<p>错误摘要：<code>{error_summary}</code></p>"
        f"{link}"
        f"<p style='color:#667085;font-size:12px;'>可在本地运行 <code>uv run python -m src.main --mode local --refresh</code> 接力更新。</p>"
        f"</body></html>"
    )
    send_smtp_html(subject, html)


def main() -> None:
    parser = argparse.ArgumentParser(description="SMTP 邮件发送与崩溃告警工具")
    parser.add_argument("--failure", action="store_true", help="发送 GitHub Actions 崩溃兜底告警邮件")
    parser.add_argument("--error", default="Workflow step exited with non-zero status", help="错误摘要")
    parser.add_argument("--run-url", default="", help="GitHub Actions 运行链接")
    parser.add_argument("--dry-run-html", default="", help="基于最新快照渲染 HTML 到指定路径（不发送邮件）")
    args = parser.parse_args()

    if args.failure:
        send_failure_alert(args.error, args.run_url)
        print("[OK] 已发送崩溃兜底告警邮件")
        return

    if args.dry_run_html:
        import json

        snap_path = Path(__file__).resolve().parent.parent / "docs" / "data" / "latest_snapshot.json"
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        subj = build_subject(snap)
        html = render_email_html(snap, dashboard_url=os.environ.get("DASHBOARD_URL", "https://yourname.github.io/lazycat_monitor/"))
        out = Path(args.dry_run_html)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
        print(f"[DRY-RUN] Subject: {subj}")
        print(f"[DRY-RUN] HTML saved to: {out}")


if __name__ == "__main__":
    main()
