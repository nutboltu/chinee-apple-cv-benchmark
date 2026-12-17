data "azuread_client_config" "me" {}

resource "random_string" "suffix" {
  length  = 6
  lower   = true
  upper   = false
  numeric = true
  special = false
}

locals {
  name     = var.name_prefix
  unique   = "${var.name_prefix}${random_string.suffix.result}" # for globally unique names
  app_name = "${var.name_prefix}-detect"
  # The app's address is known before the app exists, which breaks the cycle
  # app -> login secret -> app registration -> redirect URI -> app.
  fqdn         = "${local.app_name}.${azurerm_container_app_environment.env.default_domain}"
  allowed      = distinct([for e in concat([var.owner_email], var.supervisor_emails) : lower(trimspace(e))])
  auth_secret  = "microsoft-provider-authentication-secret"
  dinov3_mount = "/opt/share"
  weights_file = "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
  tags         = { app = "chinee-apple-detection" }
}

resource "azurerm_resource_group" "rg" {
  name     = "${local.name}-rg"
  location = var.location
  tags     = local.tags
}

resource "azurerm_log_analytics_workspace" "logs" {
  name                = "${local.name}-logs"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  sku                 = "PerGB2018"
  retention_in_days   = 30
  tags                = local.tags
}

# ---------------------------------------------------------------------------
# Image registry, pulled by a managed identity (no registry passwords)
# ---------------------------------------------------------------------------
resource "azurerm_container_registry" "acr" {
  name                = "${local.unique}acr"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  sku                 = "Basic"
  admin_enabled       = false
  tags                = local.tags
}

resource "azurerm_user_assigned_identity" "app" {
  name                = "${local.name}-app-id"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  tags                = local.tags
}

resource "azurerm_role_assignment" "pull" {
  scope                = azurerm_container_registry.acr.id
  role_definition_name = "AcrPull"
  principal_id         = azurerm_user_assigned_identity.app.principal_id
}

# ---------------------------------------------------------------------------
# Private file share for the DINOv3 code and weights. Meta's licence gates the
# weights, so they live here, mounted read-only, never in the image.
# ---------------------------------------------------------------------------
resource "azurerm_storage_account" "files" {
  name                            = "${local.unique}files"
  location                        = azurerm_resource_group.rg.location
  resource_group_name             = azurerm_resource_group.rg.name
  account_tier                    = "Standard"
  account_replication_type        = "LRS"
  min_tls_version                 = "TLS1_2"
  https_traffic_only_enabled      = true
  allow_nested_items_to_be_public = false
  tags                            = local.tags
}

resource "azurerm_storage_share" "dinov3" {
  name               = "dinov3"
  storage_account_id = azurerm_storage_account.files.id
  quota              = 2 # GB: the ViT-B/16 weights are 0.3 GB, the code a few MB
}

# ---------------------------------------------------------------------------
# Container Apps environment with the serverless T4 GPU profile
# ---------------------------------------------------------------------------
resource "azurerm_container_app_environment" "env" {
  name                       = "${local.name}-env"
  location                   = azurerm_resource_group.rg.location
  resource_group_name        = azurerm_resource_group.rg.name
  logs_destination           = "log-analytics"
  log_analytics_workspace_id = azurerm_log_analytics_workspace.logs.id
  tags                       = local.tags

  workload_profile {
    name                  = "Consumption"
    workload_profile_type = "Consumption"
  }
  # Added once the T4 quota is approved (enable_gpu = true). Adding a profile later is
  # allowed because the environment was created with the Consumption one.
  dynamic "workload_profile" {
    for_each = var.enable_gpu ? [1] : []
    content {
      name                  = "gpu-t4"
      workload_profile_type = "Consumption-GPU-NC8as-T4"
    }
  }
}

resource "azurerm_container_app_environment_storage" "dinov3" {
  name                         = "dinov3"
  container_app_environment_id = azurerm_container_app_environment.env.id
  account_name                 = azurerm_storage_account.files.name
  share_name                   = azurerm_storage_share.dinov3.name
  access_key                   = azurerm_storage_account.files.primary_access_key
  access_mode                  = "ReadOnly"
}

# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------
resource "azurerm_container_app" "app" {
  name                         = local.app_name
  container_app_environment_id = azurerm_container_app_environment.env.id
  resource_group_name          = azurerm_resource_group.rg.name
  revision_mode                = "Single"
  workload_profile_name        = var.enable_gpu ? "gpu-t4" : "Consumption"
  tags                         = local.tags

  identity {
    type         = "UserAssigned"
    identity_ids = [azurerm_user_assigned_identity.app.id]
  }

  registry {
    server   = azurerm_container_registry.acr.login_server
    identity = azurerm_user_assigned_identity.app.id
  }

  secret {
    name  = local.auth_secret
    value = azuread_application_password.login.value
  }

  ingress {
    external_enabled           = true
    target_port                = 8000
    transport                  = "auto"
    allow_insecure_connections = false
    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }

  template {
    min_replicas               = 0 # scale to zero: no GPU charge while idle
    max_replicas               = var.max_replicas
    cooldown_period_in_seconds = var.cooldown_seconds

    container {
      name   = "detect"
      image  = "${azurerm_container_registry.acr.login_server}/chinee-detect:${var.image_tag}"
      cpu    = var.enable_gpu ? 8 : 4
      memory = var.enable_gpu ? "56Gi" : "8Gi"

      env {
        name  = "DETECT_AUTH"
        value = "easyauth"
      }
      env {
        name  = "DETECT_ALLOWED_EMAILS"
        value = join(",", local.allowed)
      }
      env {
        name = "DETECT_DEVICE"
        # On the GPU profile, fail at start-up rather than run silently on CPU.
        value = var.enable_gpu ? "cuda" : "cpu"
      }
      env {
        name  = "DINOV3_REPO"
        value = "${local.dinov3_mount}/dinov3"
      }
      env {
        name  = "DINOV3_WEIGHTS"
        value = "${local.dinov3_mount}/weights/${local.weights_file}"
      }

      volume_mounts {
        name = "dinov3"
        path = local.dinov3_mount
      }

      # The model loads before the server listens, so allow a slow first start.
      startup_probe {
        transport               = "TCP"
        port                    = 8000
        interval_seconds        = 10
        failure_count_threshold = 30
      }
      liveness_probe {
        transport        = "HTTP"
        port             = 8000
        path             = "/v1/health"
        interval_seconds = 30
      }
    }

    volume {
      name         = "dinov3"
      storage_type = "AzureFile"
      storage_name = azurerm_container_app_environment_storage.dinov3.name
    }
  }

  depends_on = [azurerm_role_assignment.pull]
}
