# Deploying the detection app to Azure

The app runs on **Azure Container Apps with a serverless NVIDIA T4 GPU in Australia East**.

- **Scales to zero.** The GPU is billed per second while a replica is up and nothing while idle, and images stay in Australia.
- **Sign-in.** Microsoft sign-in, through Container Apps' built-in authentication, against your own directory. Your supervisor is invited as a guest, and nobody else can sign in.
- **Address.** A free `https://<name>.<region>.azurecontainerapps.io` address. No domain needed.

```
browser ──HTTPS──> Container Apps ingress ──> Easy Auth (Microsoft sign-in, assigned users only)
                                               └─> app container: React page + API (allow-list again)
                                                    ├─ image from Azure Container Registry (managed identity)
                                                    └─ DINOv3 code + weights from a private file share, read-only
```

## Cost

| What | When | About |
| --- | --- | --- |
| T4 replica (GPU, 8 vCPU, 56 GiB) | only while a replica is up, it stops 5 min after the last request | US$1.6 per hour |
| A 10-minute session with your supervisor | | US$0.30 |
| Container registry, Basic | always | US$5 per month |
| File share (2 GB), logs | always | cents |

The first request after the app has gone idle waits for a GPU and the image, about 1 to 3
minutes. The page shows "Waking up the GPU" while it waits. `terraform destroy` stops every charge.

## One-time setup (you)

1. **Get a Pay-As-You-Go subscription on a personal Microsoft account.**
   - Sign in at https://azure.microsoft.com with a personal account (outlook.com or similar, or create one), not your university account.
   - Create a Pay-As-You-Go subscription. It needs a card, and this app costs about US$9 a month.
   - The personal account gives you your own directory, where you are an administrator. That is what lets Terraform register the sign-in app and invite your supervisor.
   - Don't use these:
     - **"Virtual Desktops"** or any other subscription the university gives your student account. It is billed to the university, and you cannot register apps or invite guests in it.
     - **Azure for Students or a free trial.** They are credit-only: they reportedly get no GPU quota, and image builds in Azure (ACR Tasks) are paused on them.
2. **Set a spending alert.** In the portal, open Cost Management, then Budgets, and add one at US$20/month with an email alert.
3. **Install the tools.** `brew install azure-cli terraform`, then `az login` with the personal account.
4. **Pick the subscription and switch on the services.** Don't create anything in the portal: Terraform makes every resource.

   ```bash
   az account list -o table                 # copy the Pay-As-You-Go subscription Id into terraform.tfvars
   az account set -s <subscription-id>
   az role assignment list --assignee "$(az ad signed-in-user show --query id -o tsv)" --all \
     --query "[].roleDefinitionName" -o tsv   # should say Owner
   for p in Microsoft.App Microsoft.ContainerRegistry Microsoft.OperationalInsights Microsoft.Storage
   do
     az provider register -n "$p"
   done
   ```

## Deploy

It goes live on CPU first, because GPU quota is requested on the environment Terraform creates. On CPU a tile takes about 1 s and a full drone photo 2 to 3 minutes. Switching to the GPU is one setting.

```bash
cd infra/azure
cp terraform.tfvars.example terraform.tfvars      # subscription Id, your email, your supervisor's
terraform init

# 1. The registry and file share first, because the app needs an image and the weights before it can start
terraform apply -target=azurerm_container_registry.acr -target=azurerm_storage_share.dinov3 \
                -target=azurerm_role_assignment.pull

# 2. Fill them
./upload_dinov3.sh                 # DINOv3 code + ViT-B/16 weights into the private share
./build_push.sh                    # the image, built in Azure (add --local if that is refused)

# 3. Everything else: environment, the app on CPU, sign-in, the supervisor's invitation
terraform apply
terraform output app_url
```

**Then switch on the GPU.**

1. In the portal, open the Container Apps environment `chinee-env`, then **Quota**, and request T4 GPU quota (Consumption-GPU-NC8as-T4) for Australia East. If it isn't listed there, open a support request for "Container Apps serverless GPU quota". Microsoft's guide: https://learn.microsoft.com/azure/container-apps/gpu-serverless-overview
2. Once it is approved, set `enable_gpu = true` in `terraform.tfvars` and run `terraform apply`. The same image runs on the GPU, with no rebuild.

Your supervisor receives an invitation email from Microsoft. Once they accept it, they open `app_url` and sign in.

## Updating

- **New code.** Bump `image_tag` in `terraform.tfvars`, run `./build_push.sh`, then `terraform apply`.
- **Another person.** Add them to `supervisor_emails`, then `terraform apply`. They get an invitation, an assignment, and a place on the allow-list.
- **New probes** (from `app/fit_probes.py`). These are part of the image, so treat them as new code.

## Checking it

- Open `app_url` in a private window. You should be sent to Microsoft sign-in.
- Sign in with an account that isn't invited. Entra refuses it.
- As your supervisor, detect on a full drone photo. The first run includes the cold start.
- Run `az containerapp replica list -n chinee-detect -g chinee-rg -o table` 5 to 10 minutes later. It shows no replicas.

## Security notes

- **The Terraform state holds secrets**: the storage key and the sign-in client secret. It stays local and gitignored. Don't commit it or share it.
- **Weights.** The DINOv3 weights are only on the private share. Never bake them into an image, because Meta's licence restricts redistribution.
- **Two separate gates.** Sign-in is limited to assigned users by Entra, and the API checks the allow-list again with `DETECT_AUTH=easyauth`. Either one alone keeps strangers out.
- **Client secret.** It is valid for one year. Rotate it with `terraform apply -replace=azuread_application_password.login`.
