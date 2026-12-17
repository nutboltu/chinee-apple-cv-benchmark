terraform {
  required_version = ">= 1.9"
  required_providers {
    azurerm = {
      source = "hashicorp/azurerm"
      # 5.14.0 fixed creating the serverless T4 GPU workload profile (#32242)
      version = "~> 5.14"
    }
    azapi = {
      source  = "Azure/azapi"
      version = "~> 2.14"
    }
    azuread = {
      source  = "hashicorp/azuread"
      version = "~> 3.10"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.7"
    }
  }
}

provider "azurerm" {
  # azurerm 4+ no longer guesses the subscription; deploy into the one you name.
  subscription_id = var.subscription_id
  features {}
}
provider "azapi" {}
provider "azuread" {}
