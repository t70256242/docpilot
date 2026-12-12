# ---------------------------------------------------------------- ECR
resource "aws_ecr_repository" "api" {
  name                 = local.name
  image_tag_mutability = "MUTABLE"
  force_delete         = true

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "api" {
  repository = aws_ecr_repository.api.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the last 20 images"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 20 }
      action       = { type = "expire" }
    }]
  })
}

# ---------------------------------------------------------------- RDS Postgres (+ pgvector)
# pgvector ships with RDS for PostgreSQL; the app's first migration runs CREATE EXTENSION vector.
resource "aws_db_subnet_group" "db" {
  name       = local.name
  subnet_ids = module.vpc.private_subnets
}

resource "aws_db_instance" "postgres" {
  identifier                  = local.name
  engine                      = "postgres"
  engine_version              = "16"
  instance_class              = var.db_instance_class
  allocated_storage           = var.db_allocated_storage
  max_allocated_storage       = var.db_allocated_storage * 5
  storage_type                = "gp3"
  storage_encrypted           = true
  db_name                     = "docpilot"
  username                    = "docpilot"
  manage_master_user_password = true # password lives in Secrets Manager, rotated by RDS
  db_subnet_group_name        = aws_db_subnet_group.db.name
  vpc_security_group_ids      = [aws_security_group.db.id]
  publicly_accessible         = false
  backup_retention_period     = 7
  deletion_protection         = var.environment == "prod"
  skip_final_snapshot         = var.environment != "prod"
  final_snapshot_identifier   = "${local.name}-final"
  apply_immediately           = true
}

# ---------------------------------------------------------------- app secrets (LLM API keys)
resource "aws_secretsmanager_secret" "llm" {
  name                    = "${local.name}/llm"
  description             = "LLM provider API keys: JSON with OPENAI_API_KEY / ANTHROPIC_API_KEY"
  recovery_window_in_days = 0
}

# Placeholder value; set the real keys once with:
#   aws secretsmanager put-secret-value --secret-id <name> \
#     --secret-string '{"OPENAI_API_KEY":"sk-...","ANTHROPIC_API_KEY":""}'
resource "aws_secretsmanager_secret_version" "llm" {
  secret_id     = aws_secretsmanager_secret.llm.id
  secret_string = jsonencode({ OPENAI_API_KEY = "", ANTHROPIC_API_KEY = "", API_KEY = "" })
  lifecycle {
    ignore_changes = [secret_string]
  }
}
