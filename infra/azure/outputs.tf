output "app_url" {
  description = "Send this to your supervisor once they have accepted the invitation."
  value       = "https://${local.fqdn}"
}
output "resource_group" { value = azurerm_resource_group.rg.name }
output "acr_name" { value = azurerm_container_registry.acr.name }
output "acr_login_server" { value = azurerm_container_registry.acr.login_server }
output "storage_account" { value = azurerm_storage_account.files.name }
output "share_name" { value = azurerm_storage_share.dinov3.name }
output "container_app" { value = azurerm_container_app.app.name }
output "image" { value = "${azurerm_container_registry.acr.login_server}/chinee-detect:${var.image_tag}" }
