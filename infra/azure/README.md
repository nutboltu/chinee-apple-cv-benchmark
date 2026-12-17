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

1. **Use a personal Azure subscription.** Pay-as-you-go works, or Azure for Students for its US$100 credit. It must have its own default directory, where you are an administrator. A university directory usually blocks students from registering apps and inviting guests.
2. **Request GPU quota.** Ask for serverless T4 GPU quota for Container Apps in Australia East. Search "Quotas" in the portal and filter to Container Apps, or open a support request for "Container Apps serverless GPU quota". Approval can take a few days, and `terraform apply` fails on the GPU profile until it comes through. Microsoft's guide: https://learn.microsoft.com/azure/container-apps/gpu-serverless-overview
3. **Install the tools.** `brew install azure-cli terraform`, then `az login`.
4. **Pick the subscription and switch on the services.** Don't create anything in the portal: Terraform makes every resource.

   ```bash
   az account list -o table                 # copy the Id of the subscription to use into terraform.tfvars
   az account set -s <subscription-id>
   az role assignment list --assignee "$(az ad signed-in-user show --query id -o tsv)" --all \
     --query "[].roleDefinitionName" -o tsv   # needs Owner (it grants the image-pull role)
   for p in Microsoft.App Microsoft.ContainerRegistry Microsoft.OperationalInsights Microsoft.Storage, do
     az provider register -n $p, done
   ```

## Deploy

```bash
cd infra/azure
cp terraform.tfvars.example terraform.tfvars      # put in your email and your supervisor's
terraform init

# 1. The registry and file share first, because the app needs an image and the weights before it can start
terraform apply -target=azurerm_container_registry.acr -target=azurerm_storage_share.dinov3 \
                -target=azurerm_role_assignment.pull

# 2. Fill them
./upload_dinov3.sh                 # DINOv3 code + ViT-B/16 weights into the private share
./build_push.sh                    # GPU image, built in Azure (add --local if ACR Tasks is unavailable)

# 3. Everything else: GPU environment, the app, sign-in, the supervisor's invitation
terraform apply
terraform output app_url
```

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
