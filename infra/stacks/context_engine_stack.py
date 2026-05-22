import os
from pathlib import Path

from aws_cdk import (
    DockerBuildSecret,
    Duration,
    Fn,
    Stack,
    aws_apigatewayv2 as apigwv2,
    aws_ec2 as ec2,
    aws_ecs as ecs,
    aws_elasticloadbalancingv2 as elbv2,
    aws_iam as iam,
    aws_secretsmanager as secretsmanager,
    aws_servicediscovery as sd,
    aws_ssm as ssm,
)
from constructs import Construct

SHARED_LAYER_VERSION = "0.6.7"


class ContextEngineStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs):
        super().__init__(scope, construct_id, **kwargs)

        workspace_root = Path(__file__).resolve().parents[3]
        shared_build_secret = os.environ.get("PIP_INDEX_URL_SECRET_FILE")
        docker_asset_defaults = {
            "build_args": {
                "OMINSIGHTS_SHARED_VERSION": os.environ.get(
                    "OMINSIGHTS_SHARED_VERSION", SHARED_LAYER_VERSION
                ),
            },
            "exclude": ["**/cdk.out", "**/cdk.out/**", "**/cdk.out.*", "**/cdk.out.*/**"],
        }
        if shared_build_secret:
            docker_asset_defaults["build_secrets"] = {
                "pip_index_url": DockerBuildSecret.from_src(shared_build_secret),
            }

        vpc_id = ssm.StringParameter.value_for_string_parameter(self, "/ominsights/prod/infra/vpc-id")
        private_subnet_ids = Fn.split(
            ",",
            ssm.StringParameter.value_for_string_parameter(self, "/ominsights/prod/infra/private-subnet-ids"),
        )
        api_id = ssm.StringParameter.value_for_string_parameter(self, "/ominsights/prod/infra/api-gateway-id")
        vpc_link_id = ssm.StringParameter.value_for_string_parameter(self, "/ominsights/prod/infra/api-vpc-link-id")
        alb_listener_arn = ssm.StringParameter.value_for_string_parameter(self, "/ominsights/prod/infra/alb-listener-arn")
        alb_sg_id = ssm.StringParameter.value_for_string_parameter(self, "/ominsights/prod/infra/alb-sg-id")
        cloudmap_id = ssm.StringParameter.value_for_string_parameter(self, "/ominsights/prod/infra/cloudmap-namespace-id")
        redis_endpoint = ssm.StringParameter.value_for_string_parameter(self, "/ominsights/prod/infra/redis-endpoint")
        api_url = ssm.StringParameter.value_for_string_parameter(self, "/ominsights/prod/infra/api-gateway-url")
        ecs_sg_id = ssm.StringParameter.value_for_string_parameter(self, "/ominsights/prod/infra/ecs-sg-id")
        ce_llm_provider = ssm.StringParameter.value_for_string_parameter(
            self, "/ominsights/prod/context-engine/llm-provider"
        )
        ce_openai_model = ssm.StringParameter.value_for_string_parameter(
            self, "/ominsights/prod/context-engine/openai-model"
        )
        ce_bedrock_model = ssm.StringParameter.value_for_string_parameter(
            self, "/ominsights/prod/context-engine/bedrock-model-id"
        )
        mcp_llm_provider = ssm.StringParameter.value_for_string_parameter(
            self, "/ominsights/prod/context-engine/mcp-llm-provider"
        )
        mcp_openai_model = ssm.StringParameter.value_for_string_parameter(
            self, "/ominsights/prod/context-engine/mcp-openai-model"
        )
        mcp_embedding_provider = ssm.StringParameter.value_for_string_parameter(
            self, "/ominsights/prod/context-engine/mcp-embedding-provider"
        )
        mcp_embedding_model = ssm.StringParameter.value_for_string_parameter(
            self, "/ominsights/prod/file-processing/embedding-model-id"
        )
        mcp_embedding_dimensions = ssm.StringParameter.value_for_string_parameter(
            self, "/ominsights/prod/file-processing/embedding-dimensions"
        )

        mongodb_secret = secretsmanager.Secret.from_secret_name_v2(self, "MongoDbSecret", "ominsights/prod/mongodb-uri")
        openai_secret = secretsmanager.Secret.from_secret_name_v2(
            self, "OpenAiSecret", "ominsights/prod/openai-api-key"
        )
        ce_api_key_secret = secretsmanager.Secret.from_secret_name_v2(
            self, "CeApiKeySecret", "ominsights/prod/ce-api-key"
        )
        internal_service_api_key_secret = secretsmanager.Secret.from_secret_name_v2(
            self, "InternalServiceApiKeySecret", "ominsights/prod/internal-service-api-key"
        )
        indian_kanoon_api_token_secret = secretsmanager.Secret.from_secret_name_v2(
            self, "IndianKanoonApiTokenSecret", "ominsights/prod/legal/indian-kanoon-api-token"
        )

        vpc = ec2.Vpc.from_vpc_attributes(
            self,
            "Vpc",
            vpc_id=vpc_id,
            availability_zones=Fn.get_azs(),
            private_subnet_ids=private_subnet_ids,
        )
        ecs_sg = ec2.SecurityGroup.from_security_group_id(self, "EcsSecurityGroup", ecs_sg_id)
        alb_sg = ec2.SecurityGroup.from_security_group_id(self, "AlbSecurityGroup", alb_sg_id)
        listener = elbv2.ApplicationListener.from_application_listener_attributes(
            self,
            "AlbListener",
            listener_arn=alb_listener_arn,
            security_group=alb_sg,
        )
        namespace = sd.PrivateDnsNamespace.from_private_dns_namespace_attributes(
            self,
            "Namespace",
            namespace_id=cloudmap_id,
            namespace_arn=f"arn:aws:servicediscovery:{self.region}:{self.account}:namespace/{cloudmap_id}",
            namespace_name="ominsights.local",
        )

        cluster = ecs.Cluster(self, "OmInsightsCluster", vpc=vpc, cluster_name="ominsights-cluster-prod")

        task_role = iam.Role(
            self,
            "TaskRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        )
        bedrock_model_resources = [
            f"arn:{self.partition}:bedrock:{self.region}::foundation-model/*",
            f"arn:{self.partition}:bedrock:{self.region}:{self.account}:custom-model-deployment/*",
            f"arn:{self.partition}:bedrock:{self.region}:{self.account}:inference-profile/*",
            f"arn:{self.partition}:bedrock:{self.region}:{self.account}:provisioned-model/*",
        ]
        task_role.add_to_policy(
            iam.PolicyStatement(
                actions=["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
                resources=bedrock_model_resources,
            )
        )

        execution_role = iam.Role(
            self,
            "ExecutionRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        )
        execution_role.add_managed_policy(
            iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AmazonECSTaskExecutionRolePolicy")
        )
        for secret in (
            mongodb_secret,
            openai_secret,
            ce_api_key_secret,
            internal_service_api_key_secret,
            indian_kanoon_api_token_secret,
        ):
            secret.grant_read(execution_role)

        task_def = ecs.FargateTaskDefinition(
            self,
            "TaskDef",
            cpu=512,
            memory_limit_mib=1024,
            task_role=task_role,
            execution_role=execution_role,
            runtime_platform=ecs.RuntimePlatform(
                cpu_architecture=ecs.CpuArchitecture.ARM64,
                operating_system_family=ecs.OperatingSystemFamily.LINUX,
            ),
        )

        ce_container = task_def.add_container(
            "ContextEngine",
            image=ecs.ContainerImage.from_asset(
                str(workspace_root),
                file="om-insights-context-engine/Dockerfile",
                **docker_asset_defaults,
            ),
            cpu=256,
            memory_limit_mib=512,
            environment={
                "ENVIRONMENT": "prod",
                "AWS_REGION": self.region,
                "LLM_PROVIDER": ce_llm_provider,
                "CONTEXT_ENGINE_MODEL": ce_openai_model,
                "BEDROCK_MODEL_ID": ce_bedrock_model,
                "BEDROCK_REGION": self.region,
                "MONGODB_DATABASE": "context-engine",
                "BUSINESS_SERVICE_URL": api_url,
                # MCP sidecar serves Streamable HTTP at /mcp.
                "MCP_SERVER_URL": "http://localhost:8001/mcp",
                "MCP_TRANSPORT": "http",
                "REDIS_URL": f"rediss://{redis_endpoint}:6379",
                "CORS_ALLOWED_ORIGINS": "",
                "CORS_ALLOWED_HEADERS": "authorization,content-type,x-api-key",
                "CORS_ALLOWED_METHODS": "GET,POST,PUT,PATCH,DELETE,OPTIONS",
                "CORS_EXPOSE_HEADERS": "x-trace-id",
                "CORS_ALLOW_CREDENTIALS": "false",
            },
            secrets={
                "MONGODB_URI": ecs.Secret.from_secrets_manager(mongodb_secret, field="value"),
                "OPENAI_API_KEY": ecs.Secret.from_secrets_manager(openai_secret, field="value"),
                "CE_API_KEY": ecs.Secret.from_secrets_manager(ce_api_key_secret, field="value"),
                "INTERNAL_SERVICE_API_KEY": ecs.Secret.from_secrets_manager(
                    internal_service_api_key_secret, field="value"
                ),
            },
            logging=ecs.LogDrivers.aws_logs(stream_prefix="ce"),
            health_check=ecs.HealthCheck(
                command=["CMD-SHELL", "python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ping', timeout=3)\""],
                interval=Duration.seconds(30),
                timeout=Duration.seconds(5),
                retries=3,
                start_period=Duration.seconds(30),
            ),
        )
        ce_container.add_port_mappings(ecs.PortMapping(container_port=8000))

        mcp_container = task_def.add_container(
            "McpServer",
            image=ecs.ContainerImage.from_asset(
                str(workspace_root),
                file="om-insights-mcp-servers/Dockerfile",
                **docker_asset_defaults,
            ),
            cpu=256,
            memory_limit_mib=512,
            environment={
                "ENVIRONMENT": "prod",
                "AWS_REGION": self.region,
                "MCP_TRANSPORT": "streamable-http",
                "MCP_PORT": "8001",
                "MCP_LLM_PROVIDER": mcp_llm_provider,
                "MCP_OPENAI_MODEL": mcp_openai_model,
                "MCP_LEGAL_AUTHORITY_PROVIDER": "indian_kanoon",
                "EMBEDDING_PROVIDER": mcp_embedding_provider,
                "OPENAI_EMBEDDING_MODEL": mcp_embedding_model,
                "EMBEDDING_MODEL_ID": mcp_embedding_model,
                "EMBEDDING_DIMENSIONS": mcp_embedding_dimensions,
                "REQUIRED_EMBEDDING_PROVIDER": mcp_embedding_provider,
                "REQUIRED_EMBEDDING_MODEL": mcp_embedding_model,
                "REQUIRED_EMBEDDING_DIMENSIONS": mcp_embedding_dimensions,
                "REDIS_URL": f"rediss://{redis_endpoint}:6379",
            },
            secrets={
                "MONGODB_URI": ecs.Secret.from_secrets_manager(mongodb_secret, field="value"),
                "OPENAI_API_KEY": ecs.Secret.from_secrets_manager(openai_secret, field="value"),
                "INTERNAL_SERVICE_API_KEY": ecs.Secret.from_secrets_manager(
                    internal_service_api_key_secret, field="value"
                ),
                "MCP_INDIAN_KANOON_API_TOKEN": ecs.Secret.from_secrets_manager(
                    indian_kanoon_api_token_secret, field="value"
                ),
            },
            logging=ecs.LogDrivers.aws_logs(stream_prefix="mcp"),
            health_check=ecs.HealthCheck(
                command=["CMD-SHELL", "python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/ping', timeout=3)\""],
                interval=Duration.seconds(30),
                timeout=Duration.seconds(5),
                retries=3,
                start_period=Duration.seconds(30),
            ),
        )
        mcp_container.add_port_mappings(ecs.PortMapping(container_port=8001))

        service = ecs.FargateService(
            self,
            "CeService",
            cluster=cluster,
            task_definition=task_def,
            desired_count=1,
            security_groups=[ecs_sg],
            vpc_subnets=ec2.SubnetSelection(subnets=vpc.private_subnets),
            cloud_map_options=ecs.CloudMapOptions(
                name="context-engine",
                cloud_map_namespace=namespace,
                dns_record_type=sd.DnsRecordType.A,
                dns_ttl=Duration.seconds(60),
            ),
        )

        ce_target_group = elbv2.ApplicationTargetGroup(
            self,
            "CeTargetGroup",
            vpc=vpc,
            port=8000,
            protocol=elbv2.ApplicationProtocol.HTTP,
            target_type=elbv2.TargetType.IP,
            health_check=elbv2.HealthCheck(
                path="/ping",
                healthy_threshold_count=2,
                unhealthy_threshold_count=3,
                timeout=Duration.seconds(5),
                interval=Duration.seconds(15),
            ),
        )
        ce_target_group.add_target(service.load_balancer_target(container_name="ContextEngine", container_port=8000))

        mcp_target_group = elbv2.ApplicationTargetGroup(
            self,
            "McpTargetGroup",
            vpc=vpc,
            port=8001,
            protocol=elbv2.ApplicationProtocol.HTTP,
            target_type=elbv2.TargetType.IP,
            health_check=elbv2.HealthCheck(
                path="/ping",
                healthy_threshold_count=2,
                unhealthy_threshold_count=3,
                timeout=Duration.seconds(5),
                interval=Duration.seconds(15),
            ),
        )
        mcp_target_group.add_target(service.load_balancer_target(container_name="McpServer", container_port=8001))

        listener.add_target_groups(
            "CeRoutes",
            priority=100,
            conditions=[elbv2.ListenerCondition.path_patterns(["/v1/context-engine", "/v1/context-engine/*"])],
            target_groups=[ce_target_group],
        )
        listener.add_target_groups(
            "McpInvalidateRoute",
            priority=110,
            conditions=[elbv2.ListenerCondition.path_patterns(["/internal/cache/invalidate-tools"])],
            target_groups=[mcp_target_group],
        )

        scaling = service.auto_scale_task_count(min_capacity=1, max_capacity=4)
        scaling.scale_on_cpu_utilization(
            "CpuScaling",
            target_utilization_percent=70,
            scale_in_cooldown=Duration.seconds(600),
            scale_out_cooldown=Duration.seconds(300),
        )
        scaling.scale_on_memory_utilization(
            "MemoryScaling",
            target_utilization_percent=80,
            scale_in_cooldown=Duration.seconds(600),
            scale_out_cooldown=Duration.seconds(300),
        )

        integration = apigwv2.CfnIntegration(
            self,
            "CeAlbIntegration",
            api_id=api_id,
            connection_id=vpc_link_id,
            connection_type="VPC_LINK",
            integration_method="ANY",
            integration_type="HTTP_PROXY",
            integration_uri=listener.listener_arn,
            payload_format_version="1.0",
        )

        for route_id, route_key in {
            "ContextEngineRoute": "ANY /v1/context-engine",
            "ContextEngineProxyRoute": "ANY /v1/context-engine/{proxy+}",
        }.items():
            apigwv2.CfnRoute(
                self,
                route_id,
                api_id=api_id,
                route_key=route_key,
                target=f"integrations/{integration.ref}",
            )
