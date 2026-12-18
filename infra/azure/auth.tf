# Sign-in with Container Apps' built-in authentication (Easy Auth) against your
# own Microsoft Entra directory. The supervisor is invited as a guest, and the
# app registration only issues sign-ins to people assigned to it, so Entra turns
# everyone else away before they reach the app. The API's own allow-list
# (DETECT_ALLOWED_EMAILS) is a second, independent lock.

resource "azuread_application" "login" {
  display_name     = "Chinee apple detection"
  sign_in_audience = "AzureADMyOrg"
  owners           = [data.azuread_client_config.me.object_id]

  web {
    redirect_uris = ["https://${local.fqdn}/.auth/login/aad/callback"]
    implicit_grant {
      id_token_issuance_enabled = true
    }
  }
}

resource "azuread_application_password" "login" {
  application_id = azuread_application.login.id
  display_name   = "container-apps-easy-auth"
  end_date       = timeadd(plantimestamp(), "8760h") # one year; re-apply to rotate
  lifecycle {
    ignore_changes = [end_date]
  }
}

resource "azuread_service_principal" "login" {
  client_id                    = azuread_application.login.client_id
  app_role_assignment_required = true # only assigned users can sign in
  owners                       = [data.azuread_client_config.me.object_id]
}

# Sign-in asks Microsoft Graph for the user's basic profile (openid, profile,
# email). Guests can't consent to that themselves in this directory, so they get
# "Need admin approval". Grant it once, as the directory admin, for everyone.
# It only covers sign-in scopes and still only lets in assigned users.
data "azuread_service_principal" "msgraph" {
  client_id = "00000003-0000-0000-c000-000000000000"
}

resource "azuread_service_principal_delegated_permission_grant" "login" {
  service_principal_object_id          = azuread_service_principal.login.object_id
  resource_service_principal_object_id = data.azuread_service_principal.msgraph.object_id
  claim_values                         = ["openid", "profile", "email", "offline_access", "User.Read"]
}

resource "azuread_invitation" "supervisor" {
  for_each           = toset([for e in var.supervisor_emails : lower(trimspace(e))])
  user_email_address = each.value
  redirect_url       = "https://${local.fqdn}"
  message {
    body = "You have been invited to the chinee apple detection app. Accept, then sign in at the link."
  }
}

# The built-in "default access" role, id all zeros
resource "azuread_app_role_assignment" "owner" {
  app_role_id         = "00000000-0000-0000-0000-000000000000"
  principal_object_id = data.azuread_client_config.me.object_id
  resource_object_id  = azuread_service_principal.login.object_id
}

resource "azuread_app_role_assignment" "supervisor" {
  for_each            = azuread_invitation.supervisor
  app_role_id         = "00000000-0000-0000-0000-000000000000"
  principal_object_id = each.value.user_id
  resource_object_id  = azuread_service_principal.login.object_id
}

resource "azapi_resource" "easy_auth" {
  type      = "Microsoft.App/containerApps/authConfigs@2024-03-01"
  name      = "current"
  parent_id = azurerm_container_app.app.id

  body = {
    properties = {
      platform = { enabled = true }
      globalValidation = {
        unauthenticatedClientAction = "RedirectToLoginPage"
        redirectToProvider          = "azureactivedirectory"
      }
      httpSettings = { requireHttps = true }
      identityProviders = {
        azureActiveDirectory = {
          enabled = true
          registration = {
            clientId                = azuread_application.login.client_id
            clientSecretSettingName = local.auth_secret
            openIdIssuer            = "https://login.microsoftonline.com/${data.azuread_client_config.me.tenant_id}/v2.0"
          }
          validation = {
            allowedAudiences = ["api://${azuread_application.login.client_id}", azuread_application.login.client_id]
          }
        }
      }
      login = {
        tokenStore = { enabled = false }
      }
    }
  }
}
