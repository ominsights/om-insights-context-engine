# Langfuse Observability
export LANGFUSE_PUBLIC_KEY="${LANGFUSE_PUBLIC_KEY:-}"
export LANGFUSE_SECRET_KEY="${LANGFUSE_SECRET_KEY:-}"
export LANGFUSE_HOST="${LANGFUSE_HOST:-https://us.cloud.langfuse.com}"

# OpenAI API
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"

# AWS Configuration
# Uncomment and set these after running ./scripts/aws_setup.sh
# export AWS_ACCOUNT_ID="491269583535"
# export AWS_REGION="us-east-1"
# export AWS_ACCESS_KEY_ID="<your-access-key>"
# export AWS_SECRET_ACCESS_KEY="<your-secret-key>"

# AWS Services (set after running setup scripts)
# export S3_BUCKET="context-engine-resources-491269583535"
# export DYNAMODB_TABLE_PREFIX="context-engine"
# export AOSS_ENDPOINT="<your-aoss-endpoint>"
# export REDIS_URL="redis://localhost:6379/0"
