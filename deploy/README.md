# deploy/

AWS deployment scripts and guides.

## Deployment guide

Merged into [docs/DEPLOYMENT.md](../docs/DEPLOYMENT.md).

## `deploy_aws.sh`

Automated deployment script. Runs these 8 steps in sequence:
1. Get AWS account ID
2. Create ECR repository
3. Build and push Docker image
4. Set up Secrets Manager entries (reads from `.env`)
5. Create ECS cluster
6. Create IAM roles (execution + task)
7. Register task definition
8. Create ECS service

Idempotent -- checks if resources exist before creating.

## `run_diagnostic.sh`

Runs a one-shot diagnostic task on AWS (e.g., Databento signal validation). Launches a separate ECS task using the existing cluster and image. ~20-30 minute duration, output to CloudWatch logs.

See [docs/DEPLOYMENT.md](../docs/DEPLOYMENT.md) for the full deployment and operations guide.
