variable "project" {
  type    = string
  default = "docpilot"
}

variable "environment" {
  type    = string
  default = "dev"
}

variable "region" {
  type    = string
  default = "eu-west-2"
}

variable "vpc_cidr" {
  type    = string
  default = "10.20.0.0/16"
}

variable "image_tag" {
  description = "Container image tag to deploy (CI sets this to the git SHA)"
  type        = string
  default     = "latest"
}

variable "desired_count" {
  type    = number
  default = 1
}

variable "max_count" {
  type    = number
  default = 4
}

variable "task_cpu" {
  type    = number
  default = 512
}

variable "task_memory" {
  type    = number
  default = 1024
}

variable "db_instance_class" {
  type    = string
  default = "db.t4g.micro"
}

variable "db_allocated_storage" {
  type    = number
  default = 20
}

variable "llm_provider" {
  type    = string
  default = "openai"
}

variable "llm_model" {
  type    = string
  default = "gpt-4.1-mini"
}

variable "embedding_provider" {
  type    = string
  default = "openai"
}

variable "alarm_email" {
  description = "Email address for CloudWatch alarm notifications (empty = no subscription)"
  type        = string
  default     = ""
}

variable "github_repository" {
  description = "owner/repo allowed to deploy via GitHub Actions OIDC (empty = skip)"
  type        = string
  default     = ""
}
