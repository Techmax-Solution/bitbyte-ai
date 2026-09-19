# Deploying the AI service to Azure

Written for someone who knows AWS. The services map cleanly; the **authentication
model does not**, and that is the part worth reading first.

## The one big difference from AWS

**You do not create access keys.**

In AWS you make an IAM user, download an access key ID and secret, and put them
in `~/.aws/credentials`. Azure's equivalent exists but is the option of last
resort. The normal paths are:

| Who is authenticating | How |
| --- | --- |
| You, at a terminal | `az login` — opens a browser, issues a short-lived token |
| A container calling another Azure service | **Managed identity** — no credential exists at all |
| CI/CD | Service principal, or OIDC federation with no stored secret |

A **managed identity** is the same idea as an IAM role attached to an EC2
instance: the platform vouches for the workload, so there is nothing to leak,
rotate or accidentally commit. Use it for pulling images from the registry.

The only long-lived secrets you will actually handle are the ones your
application needs — the Azure OpenAI key, the Document Intelligence key, your
own internal API key, and the database password.

## Service translation

| AWS | Azure |
| --- | --- |
| ECR | Azure Container Registry (ACR) |
| ECS Fargate / App Runner | **Azure Container Apps** |
| RDS Postgres | Azure Database for PostgreSQL Flexible Server |
| ElastiCache Redis | Azure Cache for Redis |
| Secrets Manager / SSM Parameter Store | Key Vault, or Container Apps secrets |
| IAM role for a workload | Managed identity |
| CloudWatch Logs | Log Analytics workspace |
| AWS account | Subscription |
| *(no equivalent)* | **Resource group** — a container for related resources |
| `aws configure` | `az login` |
| `aws ecr get-login-password` | `az acr login` |

The resource group is the one concept with no AWS counterpart. Everything lives
in exactly one, and deleting it deletes everything inside — which makes tearing
down a failed experiment a single command.

## What you are deploying

One image, two processes. They share all their code and differ only in how they
start, so they share an image; building them separately would mean two things to
keep in step and a real chance of running a worker whose handlers no longer match
the API enqueueing for them.

```
API     uvicorn app.main:app     external ingress, scales on HTTP
Worker  python -m app.jobs       no ingress, scales on queue depth
```

---

# Setup

## 0. Install and sign in

```bash
# winget install Microsoft.AzureCLI
az login
az account show --output table          # confirm the right subscription
```

## 1. Variables

```bash
RG=bitbyte-rg
LOC=westeurope
ACR=bitbyteacr                          # must be globally unique, lowercase
ENV=bitbyte-env
PG=bitbyte-pg                           # must be globally unique
REDIS=bitbyte-redis                     # must be globally unique
PGPASS='<a strong password>'
```

## 2. Resource group

```bash
az group create --name $RG --location $LOC
```

## 3. Container registry

```bash
az acr create --resource-group $RG --name $ACR --sku Basic
```

## 4. Postgres with pgvector

```bash
az postgres flexible-server create \
  --resource-group $RG --name $PG --location $LOC \
  --tier Burstable --sku-name Standard_B1ms \
  --version 16 --storage-size 32 \
  --admin-user bitbyte --admin-password "$PGPASS" \
  --public-access 0.0.0.0 \
  --yes

az postgres flexible-server db create \
  --resource-group $RG --server-name $PG --database-name bitbyte_ai
```

**Then allowlist the extension — this step is not optional and not obvious:**

```bash
az postgres flexible-server parameter set \
  --resource-group $RG --server-name $PG \
  --name azure.extensions --value VECTOR

az postgres flexible-server restart --resource-group $RG --name $PG
```

Azure Postgres ships pgvector but refuses `CREATE EXTENSION` until the extension
is allowlisted on the server. Skip this and indexing fails with a permissions
error that reads like a bug in the application.

`--public-access 0.0.0.0` allows other Azure services through the firewall. Once
everything works, move the database into a VNet and remove public access.

## 5. Redis

```bash
az redis create --resource-group $RG --name $REDIS --location $LOC \
  --sku Basic --vm-size c0
```

## 6. Build and push the image

ACR builds it server-side, so you do not need a local Docker daemon or to push
hundreds of megabytes over your connection:

```bash
cd ai-service
az acr build --registry $ACR --image bitbyte-ai:v1 .
```

## 7. Container Apps environment

```bash
az extension add --name containerapp --upgrade
az provider register --namespace Microsoft.App --wait
az provider register --namespace Microsoft.OperationalInsights --wait

az containerapp env create --name $ENV --resource-group $RG --location $LOC
```

## 8. Collect the connection strings

```bash
REDIS_KEY=$(az redis list-keys -g $RG -n $REDIS --query primaryKey -o tsv)
REDIS_URL="rediss://:${REDIS_KEY}@${REDIS}.redis.cache.windows.net:6380/0"

DB_URL="postgresql+psycopg://bitbyte:${PGPASS}@${PG}.postgres.database.azure.com:5432/bitbyte_ai?sslmode=require"

API_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
echo "Give this to the backend team: $API_KEY"
```

Note `rediss://` with two s's — Azure Cache for Redis is TLS-only on port 6380.

## 9. Deploy the API

```bash
az containerapp create \
  --name bitbyte-ai-api --resource-group $RG --environment $ENV \
  --image $ACR.azurecr.io/bitbyte-ai:v1 \
  --registry-server $ACR.azurecr.io --registry-identity system \
  --target-port 8000 --ingress external \
  --min-replicas 1 --max-replicas 5 \
  --cpu 1 --memory 2Gi \
  --secrets \
    db-url="$DB_URL" \
    redis-url="$REDIS_URL" \
    api-key="$API_KEY" \
    openai-key="<your AZURE_OPENAI_KEY>" \
    docint-key="<your AZURE_DOCINT_KEY>" \
  --env-vars \
    ENVIRONMENT=production \
    DATABASE_URL=secretref:db-url \
    REDIS_URL=secretref:redis-url \
    INTERNAL_API_KEY=secretref:api-key \
    AZURE_OPENAI_KEY=secretref:openai-key \
    AZURE_OPENAI_ENDPOINT="<your endpoint>" \
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT="<your deployment name>" \
    AZURE_DOCINT_KEY=secretref:docint-key \
    AZURE_DOCINT_ENDPOINT="<your endpoint>"
```

`--registry-identity system` is the managed identity doing its job: the app pulls
its own image with no registry credentials stored anywhere.

`ENVIRONMENT=production` matters. The service refuses to start on the default
internal key outside a local environment, which is deliberate — the default is
published in this repository.

## 10. Deploy the worker

Same image, different command, no ingress:

```bash
az containerapp create \
  --name bitbyte-ai-worker --resource-group $RG --environment $ENV \
  --image $ACR.azurecr.io/bitbyte-ai:v1 \
  --registry-server $ACR.azurecr.io --registry-identity system \
  --ingress internal --min-replicas 1 --max-replicas 3 \
  --cpu 1 --memory 2Gi \
  --command "python" --args "-m,app.jobs" \
  --secrets <same as above> \
  --env-vars <same as above>
```

The worker polls, so `--min-replicas 1`: scaling it to zero means queued work
sits untouched until something wakes it.

## 11. Health probes

Point liveness at `/health` and readiness at `/ready`. They answer different
questions, and using one for both gets it wrong in both directions.

`/health` says the process is up and checks nothing else — a liveness probe that
failed during a brief database blip would restart a container that was working
fine. `/ready` checks the database and the embedding configuration and returns
503 when either is missing, so the platform holds traffic back rather than
routing to an instance that will refuse everything.

## 12. Verify

```bash
FQDN=$(az containerapp show -g $RG -n bitbyte-ai-api --query properties.configuration.ingress.fqdn -o tsv)
echo "https://$FQDN"

curl "https://$FQDN/health"
curl "https://$FQDN/ready"
curl -H "X-Internal-Key: $API_KEY" "https://$FQDN/api/v1/mastery/policy"
```

---

# What the backend team needs

| | |
| --- | --- |
| Base URL | `https://<fqdn>` (from step 12) |
| Auth header | `X-Internal-Key: <the generated key>` |
| Interactive docs | `https://<fqdn>/docs` |

No code change from local testing — only the base URL differs. The rest of the
contract is in [integration-contract.md](integration-contract.md) and
[local-network-testing.md](local-network-testing.md).

## Locking it down later

The endpoint is public with a shared-secret header. That is acceptable over HTTPS
for an internal service and is not where you want to stay. Two improvements, in
order of effort:

1. **IP restrictions** on the ingress, allowing only the backend's egress
   address. One command, no architecture change.
2. **VNet integration** with the ingress set to internal, once Laravel is also on
   Azure. The service then has no public surface at all.

---

# Costs, roughly

| | |
| --- | --- |
| Container Apps (2 apps, low traffic) | $20–40 |
| Postgres Flexible B1ms | $12–15 |
| Redis Basic C0 | $16 |
| ACR Basic | $5 |
| **Total** | **~$55–75/month** |

Azure OpenAI and Document Intelligence are billed separately on usage.

---

# Before real users

**There are no database migrations.** The schema is created with SQLAlchemy's
`create_all`, which builds tables from nothing but cannot evolve a database that
already holds data. That is fine today — this database is empty. The first schema
change after students exist means downtime or data loss, so Alembic belongs in
the work before launch, not after.

**`mock_generation` has no handler.** It fails cleanly and permanently with
`no_handler_registered`; the backend should not enqueue it yet.

**Verify embeddings first.** Without a working deployment nothing is indexed, so
retrieval returns nothing and every later phase honestly reports "not enough
evidence" — four phases from the cause. `/ready` returns 503 when it is
unconfigured, which is the fastest way to catch it.

# Teardown

```bash
az group delete --name $RG --yes --no-wait
```

One command removes everything in the group. This is the main practical benefit
of resource groups over AWS's flat account model.
