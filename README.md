# lazycat指标监控与策略信号系统（lazycat_monitor）

基于《lazycat的丰收日》2020–2026 投研体系构建的零服务器成本、全自动低频监控与策略信号系统。

## 核心能力

- **四层过滤漏斗 + 跨资产辅佐**：
  - **L1 大周期定水位**：股债性价比 ERP、偏股基金 3 年滚动年化（`930950`）、居民储蓄存款 / A 股总市值、宽基绝对 PE-TTM，输出 **0–100° 双口径综合水温**（4 因子 + 去 ERP 3 因子对照）。
  - **L2 中短期管节奏**：两融平均维持担保比例、融资交易占比、全 A 日换手率、MA60 连续 3 日右侧确认 + 日线 MACD DIF、250 日年线与上证月线 MACD（月中预警 / 月末确认）、中证红利回撤交易尺子（叠加股息率 > 4%）。
  - **L3 风格与拥挤度**：大小盘比值、成长/价值双比值交叉校验、申万 31 个一级行业成交额占比（红利五行业 & 科技虹吸组）。
  - **跨资产**：10 年期美债收益率 2 年 Z-score、恒生科技年线乖离与 RSI14、国内金银比 `(Au99.99 × 1000) / Ag(T+D)`。
- **五大独立量化策略**（全部经 2014/2016–2026 历史回测对账通过）：
  1. `创/红 (WB)`：250 日动量 + 20 日波动率目标 18%
  2. `创/红 (GPT)`：季末 12 月动量定方向 + 月末双 30% 波动闸门 + 红利走弱半仓保护
  3. `红利 N5`：ERP 5 年分位 + 120 日偏离度 5 年分位 + 估值折扣 `E`
  4. `红利 V2`：纯 120 日半年线偏离度 5 年分位波段
  5. `MARP 40:40:20`：四资产风险平价（沪深300:中证500:债:金 = 20:20:40:20）+ 多倍率输出（`1x / 2x / 3x / 5x`）
- **自动化运维**：GitHub Actions 21:30 主跑 + 次日 08:30 缺漏补跑、4 级新鲜度 SLA 防误报、月末数据缺失硬保护、GitHub Pages 静态看板、Obsidian 日报归档与 SMTP 邮件推送。

---

## 本地运行（Windows PowerShell + uv）

```powershell
# 1. 安装锁定依赖
uv sync

# 2. 本地复用缓存快速运行（生成 reports/YYYY-MM-DD.md 与 docs/data/latest_snapshot.json）
uv run python -m src.main --mode local

# 3. 强制联网增量刷新数据（本地接力更新后 git push）
uv run python -m src.main --mode local --refresh

# 4. 运行 5 大策略历史回测对账
uv run python -m src.backtest_verify

# 5. 本地预览邮件 HTML（不发送）
uv run python -m src.mailer --dry-run-html data/preview_email.html
```

---

## GitHub Actions + Pages 零成本部署指南

1. **新建 GitHub 仓库**（免费 GitHub Pages 需设为 Public；本仓库 `config.yaml` 不含任何隐私或密码，可安全公开）。将 `lazycat_monitor/` 目录内容推送为仓库根目录。
2. **开启 GitHub Pages**：
   - 进入仓库 `Settings → Pages → Build and deployment`
   - Source 选择 `Deploy from a branch`，Branch 选择 `main`，目录选择 `/docs`，保存即可获得看板地址 `https://<你的用户名>.github.io/<仓库名>/`。
3. **配置 Repository Secrets**（`Settings → Secrets and variables → Actions → New repository secret`）：
   - `SMTP_HOST`：SMTP 服务器（如 QQ 邮箱 `smtp.qq.com`、网易 `smtp.163.com`）
   - `SMTP_PORT`：SSL 端口（通常 `465`）
   - `SMTP_USER`：发件邮箱账号
   - `SMTP_PASS`：邮箱 SMTP 授权码（非登录密码）
   - `MAIL_TO`：收件邮箱（多个用英文逗号分隔）
   - `DASHBOARD_URL`：你的 GitHub Pages 看板完整 URL
4. **手动试跑联调**：进入 `Actions → Daily LazyCat Monitor → Run workflow`，勾选 `send_mail=true`，确认看板更新与邮箱收信正常。

---

## 日常低维护动作（每 1–2 个月一次）

在 GitHub 网页直接编辑 `data/manual_household_deposit.csv`，在末尾追加最新一期央行住户存款余额（单位：万亿元）：

```csv
2026-12,179.20
```

若超过 **65 天**未更新，系统会自动在简报与邮件顶部温和提醒。
