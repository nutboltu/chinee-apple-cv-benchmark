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

Prices are for Australia East, checked on 18 Dec 2026 against Microsoft's price list
(prices.azure.com). GPU apps are billed at the full rate for every second a replica is up,
including the cooldown before it scales to zero. A scaled-to-zero app costs nothing.

| What | When | About (US$) |
| --- | --- | --- |
| T4 replica: GPU $0.38/h, 8 vCPU $0.98/h, 56 GiB $0.81/h | only while a replica is up | **$2.17 per hour** |
| One session: ~2 min start + 15 min use + 5 min cooldown | | **$0.80** |
| CPU replica, before GPU quota: 4 vCPU and 8 GiB | while up; the monthly free allowance likely covers it | $0.60 per hour |
| Container registry, Basic | always | $5.00 per month |
| Logs (first 5 GB free), file share (~0.4 GB) | always | cents |
| **10 sessions a month on the GPU** | | **about $13 per month** |
| The same on CPU only | | about $5 per month |

To spend less, set `cooldown_seconds = 120` in `terraform.tfvars`, which comes to about
$11.5 a month. A session that pauses longer than that waits for a cold start again.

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
   for p in Microsoft.App Microsoft.ContainerRegistry Microsoft.ManagedIdentity Microsoft.OperationalInsights Microsoft.Storage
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

**On a Free Trial.** Everything except the GPU works on a trial. Two adjustments:
- Image builds in Azure are paused on trials. Build on your Mac instead, as the smaller CPU image:
  `TORCH_INDEX=cpu ./build_push.sh --local`, with `image_tag = "cpu-1"` in `terraform.tfvars`.
- The trial ends after 30 days. Azure then disables the subscription unless you upgrade it to Pay-As-You-Go
  (Subscriptions, then Upgrade). Upgrading keeps everything deployed.

**Testing alone first.** Leave `supervisor_emails = []`. Only `owner_email` can sign in. Add the
supervisor's address later and run `terraform apply`, which sends the invitation.

**Then switch on the GPU.**

1. In the portal, open the Container Apps environment `chinee-env`, then **Quota**, and request T4 GPU quota (Consumption-GPU-NC8as-T4) for Australia East. If it isn't listed there, open a support request for "Container Apps serverless GPU quota". Microsoft's guide: https://learn.microsoft.com/azure/container-apps/gpu-serverless-overview
2. Once it is approved, set `enable_gpu = true` in `terraform.tfvars` and run `terraform apply`. A `cu126` image runs on the GPU as it is. If you deployed the `cpu-1` image on a trial, first rebuild with `./build_push.sh` and set `image_tag = "gpu-1"`.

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
