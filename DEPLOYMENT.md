# Deployment

## 1. Technology watch: continuous delivery and deployment

**Continuous integration (CI)** checks every change. **Continuous delivery** produces a version that is ready to deploy. **Continuous deployment** puts it online automatically.

### Deployment strategies

| Strategy | How it works | Strength | Weakness |
|---|---|---|---|
| Platform builds from Git | The host watches the branch and builds the `Dockerfile` | Very simple | The image is built twice (CI and host) |
| Deploy a registry image | CI publishes an image, the server pulls it | What was tested is what runs | Needs a trigger and registry access |
| Self-hosted platform | Same ideas, on your own server | Control, open source | A server to pay for and maintain |
| Kubernetes with GitOps (for example Argo CD) | A cluster follows a description stored in Git | Scales, auditable | Far too complex for this project |

### Open source hosting solutions

| Tool | License | Interface | Notes |
|---|---|---|---|
| [Coolify](https://github.com/coollabsio/coolify) | Apache 2.0 | Web dashboard | Deploys from Git or Docker images |
| [Dokku](https://github.com/dokku/dokku) | MIT | Command line | Small, deploys with `git push` |
| [CapRover](https://github.com/caprover/caprover) | Apache 2.0 | Web dashboard | Based on Docker Swarm |

All three are free software but need a server.

### Choice

The project is deployed on **Render**. Render is **not open source**: it was chosen because it needs no server to administer and runs the `Dockerfile` as it is. To meet a strict open source requirement, the same image can run on a server with Coolify or Dokku.

### Pipeline of this project

```
Pull Request -> lint and tests -> build and test the image
Merge to main -> same checks -> publish the image (GHCR) -> Render deploys
```

Render builds its own image from the `Dockerfile`. The image published on GHCR is what a self-hosted solution would pull.

## 2. Deploy on Render

Dashboard labels may change. Check the [Render documentation](https://render.com/docs).

Automatic deployment needs Render to have access to the GitHub repository. If the repository belongs to someone else, its owner must grant this access.

### Database

1. **New** > **Postgres**. Name it, choose a region and the free plan.
2. When it is available, copy the **Internal Database URL**. It is a secret: never commit it.

### Web service

1. **New** > **Web Service**, then select the repository.
2. Runtime **Docker**, branch `main`, **same region** as the database.
3. Environment variable: `DATABASE_URL` = the internal URL.
4. Health check path: `/health`.
5. Auto-deploy: **After CI Checks Pass**.
6. Create the service.

The application reads the port from `PORT` and creates the database tables at startup.

### Check the deployment

Replace `URL` with the address of the service.

```bash
curl URL/health
```

Then open `URL/docs`, run `/predict_premium` with the example, and open `URL/gradio/` to see the prediction in the history.

### Limits of the free plan

- The free database [expires 30 days after its creation](https://render.com/changelog/free-postgresql-instances-now-expire-after-30-days-previously-90), has 1 GB, no backup, and only one is allowed ([free plan](https://render.com/docs/free)).
- The free web service sleeps after 15 minutes without traffic, so the first request is slow ([free plan](https://render.com/docs/free)).
- Memory is limited to about [512 MB](https://render.com/hosting/java). The application used about 200 to 250 MB after startup in local tests.

### What does not work online

- Retraining: the training data is not deployed. The interface says so.
- There is no authentication: anyone with the address can read the history and reset the monitoring. Use fictitious contracts only.

## 3. Rollback

In Render, redeploy a previous successful deployment. In Git, `git revert` the faulty commit through a Pull Request.

## Sources

- [Render: free plan](https://render.com/docs/free)
- [Render: Postgres](https://render.com/docs/postgresql-creating-connecting)
- [Render: deploys](https://render.com/docs/deploys)
- [Render: health checks](https://render.com/docs/health-checks)
- [Render: Docker](https://render.com/hosting/docker)
- License files of the Coolify, Dokku and CapRover repositories
