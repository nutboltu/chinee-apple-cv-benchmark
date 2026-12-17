variable "subscription_id" {
  description = "The Azure subscription to deploy into: az account list -o table"
  type        = string
}

variable "owner_email" {
  description = "Your own sign-in address. You are always allowed into the app."
  type        = string
}

variable "supervisor_emails" {
  description = "People to invite as guests and allow into the app."
  type        = list(string)
}

variable "location" {
  description = "Azure region. Australia East has the serverless T4 GPU and keeps the data in Australia."
  type        = string
  default     = "australiaeast"
}

variable "name_prefix" {
  description = "Short lowercase prefix for resource names."
  type        = string
  default     = "chinee"
  validation {
    condition     = can(regex("^[a-z][a-z0-9]{2,11}$", var.name_prefix))
    error_message = "3 to 12 lowercase letters or digits, starting with a letter."
  }
}

variable "image_tag" {
  description = "Tag of the image pushed by build_push.sh."
  type        = string
  default     = "gpu-1"
}

variable "enable_gpu" {
  description = <<-EOT
    false: run on CPU (4 vCPU, 8 GiB). Works with no GPU quota; a tile takes ~1 s,
    a full drone photo ~2 to 3 min. true: the serverless T4, ~10 s per photo, once
    the environment's T4 quota is approved.
  EOT
  type        = bool
  default     = false
}

variable "max_replicas" {
  description = "GPU replicas at most. 1 keeps the cost bounded; requests queue in the app."
  type        = number
  default     = 1
}
