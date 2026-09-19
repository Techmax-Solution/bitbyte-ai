# The deployed integration environment

Live as of 2026-09-19. Disposable: this runs on an Azure for Students
subscription with finite credit and is meant for backend integration and demos,
not for real student data.

## What the backend team needs

| | |
| --- | --- |
| Base URL | `https://bitbyte-ai-api.bluecliff-755e93ee.polandcentral.azurecontainerapps.io` |
| Auth header | `X-Internal-Key: <see below>` |
| Interactive docs | `https://bitbyte-ai-api.bluecliff-755e93ee.polandcentral.azurecontainerapps.io/docs` |
| Liveness | `https://bitbyte-ai-api.bluecliff-755e93ee.polandcentral.azurecontainerapps.io/health` (no key needed) |
| Readiness | `https://bitbyte-ai-api.bluecliff-755e93ee.polandcentral.azurecontainerapps.io/ready` (no key needed) |

The key is in `ai-service/.apikey.local` on the machine that ran the deploy.
It is gitignored. Send it over something other than the channel carrying this
document.

## What is running

| Resource | Name | Region | Notes |
| --- | --- | --- | --- |
| Resource group | `bitbyte-rg` | westeurope | holds everything |
| Registry | `bitbyteacr` | germanywestcentral | Basic |
| Postgres 16 | `bitbyte-pg` | polandcentral | B1ms, pgvector allowlisted |
| Container Apps env | `bitbyte-env` | polandcentral | |
| API | `bitbyte-ai-api` | polandcentral | external ingress, 1-3 replicas |
| Worker | `bitbyte-ai-worker` | polandcentral | no ingress, 1-2 replicas |
| Redis | `bitbyte-redis` | polandcentral | container, internal TCP 6379 |

Regions differ because an Azure for Students subscription only permits a subset,
and the permitted set is different per service. `list-locations` shows every
physical region, not the ones the subscription may actually use, so the only
reliable way to find them was to try.

## Redis is a container, not Azure Cache

A deliberate trade: it saves about $16/month and it is **not durable**. There is
no persistence and no replication, so a restart loses anything queued. That is
acceptable for a job queue in an integration environment and is not acceptable in
production - move to Azure Cache for Redis before real users.

It is pinned to exactly one replica. Scaling Redis horizontally would give each
replica its own separate state, and jobs would vanish depending on which one a
request reached.

## Redeploying after a code change

ACR Tasks (server-side builds) are blocked on student subscriptions, so the image
has to be built locally and pushed:

```bash
cd ai-service
docker build -t bitbyteacr.azurecr.io/bitbyte-ai:v2 .
az acr login --name bitbyteacr
docker push bitbyteacr.azurecr.io/bitbyte-ai:v2

az containerapp update -g bitbyte-rg -n bitbyte-ai-api --image bitbyteacr.azurecr.io/bitbyte-ai:v2
az containerapp update -g bitbyte-rg -n bitbyte-ai-worker --image bitbyteacr.azurecr.io/bitbyte-ai:v2
```

Use a new tag each time. Re-pushing `v1` leaves running revisions on the old
image and produces a deployment that looks updated and is not.

## Logs

```bash
az containerapp logs show -g bitbyte-rg -n bitbyte-ai-api --follow
az containerapp logs show -g bitbyte-rg -n bitbyte-ai-worker --follow
```

## Cost

Roughly $40-55/month against the $100 student credit - about eight weeks.
Postgres is the largest single item. To pause spending without losing the setup:

```bash
az containerapp update -g bitbyte-rg -n bitbyte-ai-api --min-replicas 0
az containerapp update -g bitbyte-rg -n bitbyte-ai-worker --min-replicas 0
az postgres flexible-server stop -g bitbyte-rg -n bitbyte-pg
```

## Teardown

```bash
az group delete --name bitbyte-rg --yes --no-wait
```

## Before this becomes production

- **Migrations.** The schema is built with `create_all`, which cannot evolve a
  database holding data. The first schema change after real students exist means
  downtime or data loss.
- **Redis durability.** See above.
- **Subscription ownership.** This is a personal student subscription. A product
  going to market should not run on one.
- **Azure OpenAI lives elsewhere.** The embedding resource is in a different
  subscription, reached by API key. If that key is revoked, indexing stops.
