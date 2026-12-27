# EthBot 开发与审查

1. 从最新 origin/main 创建独立任务分支。工作区有无关改动时使用 git worktree 隔离。先明确验收标准，提交实现和回归测试。
2. 提交前在根目录用 Python 3.11 安装 requirements-dev.txt 并运行 `python -m pytest -q`。在 frontier 下用 Node 24 依次运行 `npm ci`、`npm test`、`npm run build`。只提交任务文件。
3. 推送任务分支，创建目标为 main 的 PR。跟踪当前提交的 GitHub Actions。检查失败时读取日志，补测试、修复、重跑本地检查并推送同一分支，禁止绕过失败的检查。
4. 仅当 Python tests 和 Frontier tests and build 都通过后，才交给用户确认并手动合并。无法完成检查时说明阻塞原因。AI 不合并、不强推、不触发生产部署。

# 维护说明

- 在 GitHub 的 main 分支规则中要求通过 PR 合并，并将以上两项检查列为必需。个人仓库由所有者手动合并。禁止提交凭证或私密数据。
- 推送到 main 将触发生产部署。部署配置、服务身份和健康检查见 [README 的发布流程](README.md#从-pr-到生产部署)。核实部署时按提交 SHA 查看 Deploy EthBot 的生产作业结果，PR 检查通过只说明审查完成。
- 仅允许可信人员向本仓库推送分支，外部贡献请使用 fork。

## 外部贡献的审批边界

本个人仓库仅所有者有写权限。GitHub Actions 的 fork 审批策略已设为 all_external_contributors，所有外部贡献都需维护者批准才能运行。保持此设置。工作流本身随 PR 变化，必需检查的名称不能证明工作流内容可信。

- 不批准 fork 的工作流运行，不直接合并 fork PR。维护者先核对完整差异，特别是 .github/workflows/、脚本和依赖清单，再把确认过的改动转入本仓库分支重新开 PR。
- 所有者在推送 AI 生成的工作流变更前，必须核对变更是否会跳过检查或泄露密钥。授权新协作者前重新评估此信任边界。
- 合并前由唯一有写权限的所有者手动审阅完整差异，尤其是工作流、脚本、依赖清单。
