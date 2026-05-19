# Deployment

## Prerequisites
- Azure subscription with quota for OpenAI, AI Search, Container Apps
- A service principal with Contributor on the target resource group
- Following GitHub repo secrets:
  - `AZURE_CREDENTIALS` (output of `az ad sp create-for-rbac --sdk-auth`)
  - `AZURE_RG`
  - `ACR_LOGIN_SERVER`, `ACR_USERNAME`, `ACR_PASSWORD`

## Provision (one-time)
```bash
cd infra
terraform init
terraform plan -out=tfplan
terraform apply tfplan
```

Terraform provisions:
- Azure OpenAI resource + deployments
- AI Search service + index
- Storage account (Blob + Data Lake Gen2)
- Azure SQL Server + DB
- Container Apps environment
- Application Insights workspace

## Deploy
Push to `main`. GitHub Actions:
1. Runs linting + tests
2. Builds the Docker image and pushes to ACR
3. Updates the Container Apps revision (zero-downtime)

## Rollback
```bash
az containerapp revision set-mode -n doc-intel -g <rg> --mode single
az containerapp revision activate -n doc-intel -g <rg> --revision <previous>
```

## Smoke test post-deploy
```bash
curl https://doc-intel.<region>.azurecontainerapps.io/health
```
