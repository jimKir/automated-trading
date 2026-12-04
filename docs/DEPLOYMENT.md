# Deployment (AWS ECS Fargate)

Single source of truth for running the bot on AWS. Replaces `AWS_DEPLOYMENT_GUIDE.md`,
`DEPLOY_AWS.md`, `DEPLOY_EC2.md`, `MAC_DEPLOYMENT_CHECKLIST.md` and `deploy/aws_setup.md`
(see git history for those; the EC2 and Lambda options were never the deployed path).

## What runs

| Item | Value |
|---|---|
| Region / account | `eu-north-1` / `380277571671` |
| Infra as code | `infra/terraform/aws/` (workspaces `paper`, `production`; vars in `envs/*.tfvars`) |
| Image | ECR `trading-bot` (`latest` = production, `paper-latest` = paper) |
| Service | `trading-bot-<env>-service` in cluster `trading-bot-<env>-cluster` |
| Command | `python main.py paper --loop-interval 60` |
| Secrets | Secrets Manager `trading/alpaca_api_key`, `trading/alpaca_api_secret` |
| Data + state bucket | `trading-data-380277571671-eu-north-1-an` (`S3_DATA_BUCKET`) |
| Logs | CloudWatch `/ecs/trading-bot-<env>` |
| Schedules | EventBridge Scheduler `trading-bot-<env>-start` 13:25 UTC, `-stop` 21:05 UTC, Mon–Fri |
| Monitoring | GitHub Actions `health-check.yml`, `paper-monitor.yml`, `daily-summary.yml` |

> **Run only one environment per Alpaca account.** `paper` and `production` both default to
> the same Alpaca secrets and `TRADING_MODE=paper`. Until 2026-12 both ran at once, doubling
> Fargate cost and letting each bot cancel the other's orders on startup. The bot now takes an
> S3 lock per account (`bot_state/<hash>/instance.lock`); a second instance exits at startup.

## State and locking

`LiveEngine` persists `last_rebalance.json`, `daily_turnover.json` and `reentry_start.json`
via `execution/state_store.py`: written locally and mirrored to
`s3://$S3_DATA_BUCKET/bot_state/<account-hash>/`, read back from S3 at startup, so the
rebalance cadence survives the daily Fargate stop/start. Without `S3_DATA_BUCKET` (local
runs) it falls back to `/tmp/trading_bot_state`.

The lock heartbeat is refreshed every loop; a lock older than 10 minutes is treated as stale
and taken over. If an instance finds on its heartbeat that another instance now owns the lock,
it stops its loop instead of overwriting it. The task role already has `s3:GetObject/PutObject/DeleteObject` on the bucket.

## Deploy

- **Production:** push to `main` → `ci.yml` runs lint → test → docker → Terraform apply.
- **Paper:** Actions → *CI / CD* → *Run workflow* → environment `paper`, action `deploy | start | stop`.
- **Manual image push:** `./deploy/deploy_aws.sh` (idempotent; builds, pushes, registers task def).

⚠️ Terraform ignores `desired_count` drift, but a Terraform apply re-creates/re-enables the
schedules whenever `enable_schedules = true` in `envs/<env>.tfvars`, and the next 13:25 UTC
start brings the bot back. To keep an environment paused, set `enable_schedules = false`.

**Current state (2026-12-04): both environments paused** — `desired_count 0`, schedules disabled,
`enable_schedules = false` in both tfvars. The health check reports a paused env as ⚠️ WARN,
not ❌ FAIL. To resume one environment only: set its `enable_schedules = true` and deploy.

## Operate

```bash
R=eu-north-1; E=paper   # or production

# Pause / resume
aws ecs update-service --region $R --cluster trading-bot-$E-cluster \
  --service trading-bot-$E-service --desired-count 0      # 1 to resume

# Status
aws ecs describe-services --region $R --cluster trading-bot-$E-cluster \
  --services trading-bot-$E-service --query 'services[].[desiredCount,runningCount,taskDefinition]'

# Schedules (ENABLED / DISABLED)
for A in start stop; do aws scheduler get-schedule --region $R --name trading-bot-$E-$A --query State; done

# Logs
aws logs tail /ecs/trading-bot-$E --region $R --follow

# Who holds the lock
aws s3 ls s3://trading-data-380277571671-eu-north-1-an/bot_state/ --recursive | grep instance.lock
```

Disabling a schedule with `aws scheduler update-schedule` requires re-sending the full
definition (expression, flexible window, target) plus `--state DISABLED`.

## Cost

Fargate is billed per vCPU-hour and GB-hour. At market hours only (~7.7 h × 21 days):

| Task size | ≈ per month |
|---|---|
| 0.5 vCPU / 1 GB | ~$4–5 |
| 1 vCPU / 2 GB | ~$8–10 |

Running 24/7 costs about 4.4× that. In Nov 2026 the stop schedule failed (Nov 4–23) and both
services ran around the clock, which made ECS spend go from ~$0.6/day to ~$2/day.

## Troubleshooting

| Symptom | Check |
|---|---|
| Task won't start, "account is currently blocked" | AWS account restriction — billing/support console |
| `[LOCK] Held by …` then exit | Another bot on the same Alpaca keys is running; stop it or wait 10 min after it died |
| Scheduler `TargetErrorCount` > 0 | Role `trading-bot-<env>-eventbridge` needs `ecs:UpdateService`; account not blocked |
| Health Check workflow red | `.github/workflows/health-check.yml` output: ECS desired vs running, schedules, log freshness, Alpaca |
